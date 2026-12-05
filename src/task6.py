"""Task 6: synthetic-only bucket training, baseline comparison, and held-out evaluation."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import pathlib
import subprocess
import time
from functools import partial

import numpy as np
import torch

import eval as ev
import qaia_infer as qi
import qaia_models as qm
import synth_data as sd
from train_full import ValPoint, choose_perturbation, count_errors, eval_hard, eval_model, score, train_one

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUN = ROOT / 'weights/task6'
V2_PARAMS = ROOT / 'weights/params_v2.json'
WARM_GATE = .875
SELECTION_SEED = 620261128
HOLDOUT_SEED = 620261129
TRAIN_SEED = 620263000
# Nominal information degree, actual row irregularity, mean offset, SNR lane.
DESIGN = {
    (0.5, 'low'): ((4, False, 0., 0), (5, False, 0., 2), (4, True, .35, 1), (5, True, 0., 1)),
    (0.5, 'mid'): ((6, False, 0., 0), (6, True, 0., 2), (7, True, -.65, 1), (6, False, 0., 1)),
    (0.5, 'high'): ((7, False, 0., 2), (8, False, 0., 0), (8, True, -.30, 1), (7, True, 0., 1)),
    (2/3, 'low'): ((2, False, 0., 0), (2, False, 0., 2), (2, True, .40, 1), (2, True, .20, 1)),
    (2/3, 'mid'): ((3, False, 0., 0), (3, True, 0., 2), (3, True, 0., 1), (3, False, 0., 1)),
    (2/3, 'high'): ((4, False, 0., 0), (4, False, 0., 2), (4, True, -.40, 1), (4, True, -.20, 1)),
    (0.75, 'all'): ((2, False, 0., 0), (2, True, 0., 2), (2, False, 0., 1), (2, True, 0., 1)),
}
# Frozen order and thresholds of the historical Task 7/8 synthesis protocol.
LEGACY_KEYS = tuple((n, round(n * rate), band) for n in qi.LENGTHS for rate, band in DESIGN)


def legacy_band(rate, mean_rw):
    if rate == .75:
        return 'all'
    lo, hi = (6.2, 7.6) if rate == .5 else (5.8, 7.8)
    return 'low' if mean_rw <= lo else 'mid' if mean_rw <= hi else 'high'


SNRS = {0.5: (6.0, 6.8, 7.6), 2/3: (9.0, 9.8, 10.6), 0.75: (10.5, 11.2, 12.0)}
GRID = ((.10, .03, .4), (.25, .10, .4), (.55, .18, .4), (.55, .18, .8),
        (.9, .35, .4), (.9, .60, .8), (1.6, .60, .4), (1.6, .60, .8),
        (1.6, .35, .4), (1.6, .35, .8), (.9, .60, .4), (.9, .35, .8),
        (2.2, .75, .25), (2.2, .85, .65), (1.15, .45, 1.1), (1.8, .45, 1.2))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def draw(rate, band, rng):
    lo, hi = (5.8, 8.0) if (rate, band) == (.5, 'high') else sd.SNR_RANGES[rate]
    snr = lo + float(rng.random()) ** 1.15 * (hi - lo)
    irregular = bool(rng.random() < .5)
    delta = 0.
    if rate == .5:
        if band == 'low':
            d = int(rng.choice((4, 5)))
            if d == 4 and irregular:
                delta = float(rng.uniform(.12, .65))
        elif band == 'mid':
            d = 7 if irregular and rng.random() < .30 else 6
            if d == 7:
                delta = float(rng.uniform(-.85, -.48))
        else:
            d = 8 if rng.random() < .7 else 7
            if d == 8 and irregular:
                delta = float(rng.uniform(-.48, -.10))
    elif rate == 2/3:
        d = {'low': 2, 'mid': 3, 'high': 4}[band]
        if irregular and band != 'mid':
            delta = float(rng.uniform(.10, .66)) * (1 if band == 'low' else -1)
    else:
        d = 2
    return d, irregular, delta, snr


def make_panel(key, seed, B, device):
    n, k, band = key
    rate = k / n
    cfg_index = LEGACY_KEYS.index(key)
    for i, (d, irregular, delta, lane) in enumerate(DESIGN[rate, band]):
        rng = np.random.default_rng(np.random.SeedSequence([seed, cfg_index, i]))
        snr = SNRS[rate][lane]
        data = sd.sample_batch(n, rate, B, snr, rng, d_info=d, irregular=irregular, row_mean_delta=delta)
        H, rows = data['H'], data['h_row_adj']
        w = np.asarray(list(map(len, rows)))
        if w.min() < 5 or w.max() > 9 or bool(np.ptp(w)) != irregular or legacy_band(rate, float(w.mean())) != band:
            raise RuntimeError(f'incorrect synthetic point: {key}, {d}, {irregular}, {w.min()}..{w.max()}, {w.mean()}')
        # Exactly representable at binary32 after roundtrip via .9g for the frozen Rust decoders.
        llr = torch.as_tensor(data['llr'], dtype=torch.float32, device=device)
        yield ValPoint(n, k, rate, snr, irregular, d, qm.SparseParityGraph.from_row_adj(rows, n, device),
                       llr, data['codewords'], hashlib.sha256(H.tobytes()).hexdigest(),
                       (int(w.min()), int(w.max())), float(w.mean()), delta, H)


def encode_h_llr(n, k, snr, H, llr):
    B = len(llr)
    dense = np.empty((len(H), 2*n), dtype=np.uint8)
    dense[:, ::2] = H + ord('0')
    dense[:, 1::2] = ord(' ')
    dense[:, -1] = ord('\n')
    llr_text = io.BytesIO()
    np.savetxt(llr_text, llr, fmt='%.9g')
    return f'{n} {k} {B} {snr}\n'.encode() + dense.tobytes() + llr_text.getvalue()


def result(errors, bits):
    return {'errors': errors, 'bits': bits, 'ber': errors / bits, 'score': score(errors / bits)}


def legacy_predictions(raw, run, version, B, n):
    proc = subprocess.run([run / f'{version}.exe'], input=raw, capture_output=True, check=True, timeout=120)
    if proc.stderr:
        raise RuntimeError(proc.stderr.decode(errors='replace'))
    return ev.parse_bits_text(proc.stdout.decode('ascii'), B, n)


def eval_legacy(points, run, versions):
    results = {ver: [] for ver in versions}
    for p in points:
        B = len(p.codewords)
        raw = encode_h_llr(p.N, p.K, p.snr, p.h, p.llr.cpu().numpy())
        for ver in versions:
            pred = legacy_predictions(raw, run, ver, B, p.N)
            results[ver].append(result(count_errors(pred, p), B * p.K))
    return results


def summarize(rows):
    return dict(errors=sum(x['errors'] for x in rows), score=sum(x['score'] for x in rows),
                bits=sum(x['bits'] for x in rows))


def merit(rows):
    return sum(x['score'] for x in rows), -sum(x['errors'] for x in rows)


def tag(key):
    return f'N{key[0]}_K{key[1]}_{key[2]}'


def load_v2():
    doc = qi.loads_params(V2_PARAMS.read_text(encoding='utf-8'))
    if tuple(doc.get(name) for name in qi.SCHEMA_FIELDS) != (2, *qi.SCHEMA[1:]):
        raise ValueError('expected frozen schema v2')
    return {(c['N'], c['K']): c['params'] for c in doc['configs']}


def warm_v2(params, device, gate=WARM_GATE):
    model = qm.DULQALogBarrier(**{x: params[x] for x in ('sigma_x0', 'sigma_y0', 'kappa0')}).to(device)
    with torch.no_grad():
        for name, dst in model.named_parameters():
            if name == 'kappa_gate_raw':
                dst.fill_(qm._logit(gate / .95))
                continue  # independent gates initialized with a nonzero saturation pass-through
            field = name.removesuffix('_raw')
            x = torch.tensor(params[field], dtype=torch.float32, device=device)
            if field in ('beta', 'Gamma', 'rho'):
                x = x[:, None].expand(-1, 2)
            if field in ('dt', 'alpha', 'xi', 'lambda0', 'beta'):
                x = x + (-torch.expm1(-x)).log()
            if field in ('mu', 'rho', 'tau'):
                x = torch.logit(x / .99 if field == 'tau' else x, eps=1e-6)
            dst.copy_(x)
    return model


def perturb(model):
    return tuple(x.item() for x in model.initial_perturbation())


def ablate_initial(args, device):
    """Reproduce the short, matched-step cold vs .75-gate warm trial."""
    totals = dict.fromkeys(('v2', 'cold', 'warm'), 0.)
    configs = {}
    v2 = load_v2()
    for i, key in enumerate(k for k in qi.CONFIG_KEYS if k[0] == 648):
        n, k, band = key
        rate = k/n
        name = tag(key)
        print(f'INITIAL ABLATION {name}', flush=True)
        points = list(make_panel(key, SELECTION_SEED, args.batch, device))
        row = {'v2': summarize(eval_legacy(points, args.run, ('v2',))['v2'])}
        totals['v2'] += row['v2']['score']
        models = {'cold': qm.DULQALogBarrier().to(device), 'warm': warm_v2(v2[n, k], device, .75)}
        for kind, model in models.items():
            ckpt = args.run / 'ablation' / f'{name}_{kind}.pt'
            _, row[kind] = train_one(n, rate, 220, model, device, TRAIN_SEED-100+i, points,
                                     ckpt, args.run / 'ablation_steps.jsonl', band, partial(draw, rate, band))
            totals[kind] += row[kind]['val_score_sum']
        configs[name] = row
    selected = max(('cold', 'warm'), key=totals.get)
    receipt = {'seed': SELECTION_SEED, 'B': args.batch, 'totals': totals, 'selected': selected, 'configs': configs}
    save(args.run / 'ablation_gate075.json', receipt)
    print(f'INITIAL ABLATION {totals}', flush=True)
    return receipt


def ablate(args, device):
    first_path = args.run / 'ablation_gate075.json'
    first = json.loads(first_path.read_text()) if first_path.exists() else ablate_initial(args, device)
    if first['B'] != args.batch or first['seed'] != SELECTION_SEED:
        raise ValueError('ablation protocol changed')
    totals = dict(first['totals'])
    totals['warm'] = 0.
    outcome = {}
    for i, key in enumerate(k for k in qi.CONFIG_KEYS if k[0] == 648):
        n, k, band = key
        rate = k/n
        print(f'ABLATION {tag(key)}', flush=True)
        points = list(make_panel(key, SELECTION_SEED, args.batch, device))
        v2 = load_v2()[n, k]
        row = {'v2': first['configs'][tag(key)]['v2'], 'cold': first['configs'][tag(key)]['cold']}
        model = warm_v2(v2, device)
        ckpt = args.run / 'ablation' / (tag(key) + '_warm_refined.pt')
        model, info = train_one(n, rate, args.ablation_steps, model, device, TRAIN_SEED-100+i, points,
                                ckpt, args.run / 'ablation_refined_steps.jsonl',
                                band, partial(draw, rate, band))
        settings, grid = choose_perturbation(model, points, tuple(dict.fromkeys((perturb(model), *GRID))))
        state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        torch.save({'state_dict': state, 'perturbation': settings}, ckpt)
        row['warm'] = dict(info, gate_init=WARM_GATE, grid=grid)
        totals['warm'] += grid['score_sum']
        outcome[tag(key)] = row
    selected = max(('cold', 'warm'), key=totals.get)
    receipt = {'seed': SELECTION_SEED, 'B': args.batch, 'totals': totals, 'selected': selected, 'configs': outcome}
    save(args.run / 'ablation.json', receipt)
    print(f'ABLATION {totals}, selected={selected}', flush=True)
    if totals[selected] <= totals['v2']:
        raise RuntimeError('ablation gate failed: neither v3 initialization beat frozen v2')
    return receipt


def config_document(configs):
    return dict(zip(qi.SCHEMA_FIELDS, qi.SCHEMA), selection='equation_1_energy', configs=configs)


def run_train(args, device):
    run = args.run
    ablation_path = run / 'ablation.json'
    ab = json.loads(ablation_path.read_text()) if ablation_path.exists() else ablate(args, device)
    if ab['totals'][ab['selected']] <= ab['totals']['v2'] or ab['B'] != args.batch:
        raise ValueError('invalid ablation gate receipt')
    weights = load_v2()
    states = {}
    exported = []
    training = {}
    seen = set()
    started = time.perf_counter()
    for i, key in enumerate(qi.CONFIG_KEYS):
        n, k, band = key
        rate = k/n
        name = tag(key)
        p_ckpt = run / 'checkpoints' / (name + '.pt')
        p_result = run / 'buckets' / (name + '.json')
        p_result.parent.mkdir(exist_ok=True)
        model = warm_v2(weights[n, k], device)
        points = list(make_panel(key, SELECTION_SEED, args.batch, device))
        for point in points:
            if point.h_sha256 in seen:
                raise RuntimeError('duplicate selection graph')
            seen.add(point.h_sha256)
        if n == 648 and ab['selected'] == 'cold':
            model = qm.DULQALogBarrier().to(device)
        source = f"v2_gate{WARM_GATE}"
        if n == 648 and ab['selected'] == 'warm':
            trial = torch.load(run / 'ablation' / (name + '_warm_refined.pt'), weights_only=True, map_location=device)
            model.load_state_dict(trial['state_dict'])
            model.set_initial_perturbation(*trial['perturbation'])
            source = f'ablation_v2_gate{WARM_GATE}' 
        if (rate, band) in states:
            prior, state, settings = states[rate, band]
            # Keep the best valid v3 start (same-bin previous length vs. corresponding v2 migration).
            transferred = qm.DULQALogBarrier(**dict(zip(('sigma_x0', 'sigma_y0', 'kappa0'), settings))).to(device)
            transferred.load_state_dict(state)
            if merit(eval_model(transferred, points, 6)[2]) >= merit(eval_model(model, points, 6)[2]):
                model, source = transferred, prior
        steps = args.steps_small if n == 648 else args.steps_large
        if p_result.exists():
            tinfo = json.loads(p_result.read_text())
            if tinfo['steps'] != steps or tinfo['train_seed'] != TRAIN_SEED+i or tinfo['validation_B'] != args.batch:
                raise ValueError(f'resume configuration changed: {name}')
            model.load_state_dict(torch.load(p_ckpt, weights_only=True, map_location=device)['state_dict'])
            model.set_initial_perturbation(*tinfo['perturbation'])
        else:
            print(f'TRAIN {i+1}/28 {name} warm_start={source} steps={steps}', flush=True)
            init = perturb(model)
            base = eval_legacy(points, run, ('v2',))['v2']
            model, tinfo = train_one(n, rate, steps, model, device, TRAIN_SEED+i, points, p_ckpt,
                                     run / 'steps.jsonl', band, partial(draw, rate, band))
            settings, grid = choose_perturbation(model, points, tuple(dict.fromkeys((init, *GRID))))
            tinfo.update(warm_start=source, validation_B=args.batch, baseline_v2=summarize(base),
                         grid=grid, perturbation=settings, selection_sha256=[p.h_sha256 for p in points],
                         delta_vs_v2=grid['score_sum'] - summarize(base)['score'])
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        states[rate, band] = (name, state, perturb(model))
        config = {'N': n, 'K': k, 'R': rate, 'band': band, 'params': qi.params_from_model(model)}
        reread = qi.normalize_config(qi.loads_params(qi.dumps_compact(config)))
        # Ordered accumulation during the numerical equivalence assertion. CUDA
        # atomics used in training can change a borderline state between runs even
        # with exactly the same parameters and code, so do not compare two such runs.
        deterministic = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            with torch.inference_mode():
                for point in points:
                    for S in (1, 6):
                        expected = model(point.llr, point.graph, S=S, delta_snr=qm.snr_offset(point.snr, qm.snr_reference(rate)))
                        actual = qi.decode(point.llr, point.graph, reread, S=S, snr=point.snr)
                        if not torch.equal(expected, actual):
                            raise RuntimeError(f'weight reload bit drift: {name}, S={S}')
        finally:
            torch.use_deterministic_algorithms(deterministic)
        tinfo['reload_checks'] = 2 * len(points)
        if not p_result.exists():
            torch.save({'state_dict': state, 'key': key, 'perturbation': perturb(model)}, p_ckpt)
            save(p_result, tinfo)
        exported.append(config)
        training[name] = tinfo
        print(f"DONE {i+1}/28 {name}: step={tinfo['best_step']} delta={tinfo['delta_vs_v2']:+.5f}", flush=True)
    params = run / 'params.json'
    params.write_text(qi.dumps_compact(config_document(exported)), encoding='utf-8')
    save(run / 'training.json', {'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
                                'training_seconds': time.perf_counter()-started, 'seed': TRAIN_SEED,
                                'selection_seed': SELECTION_SEED, 'weights_sha256': sha(params),
                                'v2_sha256': sha(V2_PARAMS), 'configs': training})


def run_holdout(args, device):
    torch.use_deterministic_algorithms(True)
    params_path = args.run / 'params.json'
    before = sha(params_path)
    training = json.loads((args.run / 'training.json').read_text())
    seen = {h for c in training['configs'].values() for h in c['selection_sha256']}
    rows = []
    for key in qi.CONFIG_KEYS:
        points = list(make_panel(key, HOLDOUT_SEED, 150, device))
        previous = eval_legacy(points, args.run, ('v1', 'v2'))
        p = qi.load_config(params_path, key[0], key[1], points[0].mean_rw)
        for j, point in enumerate(points):
            if point.h_sha256 in seen:
                raise RuntimeError('holdout H coincides with selection or another holdout H')
            seen.add(point.h_sha256)
            row = {'N': point.N, 'K': point.K, 'R': point.R, 'band': key[2], 'snr': point.snr, 'd_info': point.d_info,
                   'mean_rw': point.mean_rw, 'irregular': point.irregular, 'row_weight_range': point.row_weight_range,
                   'sha256': point.h_sha256, 'Hard': eval_hard([point])[0],
                   **{ver: measurements[j] for ver, measurements in previous.items()}}
            for S in (1, 6):
                pred = qi.decode(point.llr, point.graph, p, S=S, snr=point.snr).cpu().numpy()
                row[f'v3s{S}'] = result(count_errors(pred, point), 150 * point.K)
            rows.append(row)
        print('HOLDOUT', tag(key), flush=True)
    if before != sha(params_path) or before != training['weights_sha256']:
        raise RuntimeError('holdout requires frozen parameters')
    save(args.run / 'holdout.json', {'seed': HOLDOUT_SEED, 'B': 150, 'weights_sha256': before, 'rows': rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=pathlib.Path, default=RUN)
    parser.add_argument('--stage', choices=('ablation-initial', 'ablation', 'train', 'holdout'), default='train')
    parser.add_argument('--ablation-steps', type=int, default=650)
    parser.add_argument('--steps-small', type=int, default=2000)
    parser.add_argument('--steps-large', type=int, default=1200)
    parser.add_argument('--batch', type=int, default=150)
    args = parser.parse_args()
    args.run = args.run.resolve()
    args.run.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError('Task 6 requires CUDA')
    torch.set_num_threads(4)
    torch.manual_seed(TRAIN_SEED)
    device = torch.device('cuda')
    print(f'GPU={torch.cuda.get_device_name()} torch={torch.__version__} stage={args.stage}', flush=True)
    {'ablation-initial': ablate_initial, 'ablation': ablate, 'train': run_train, 'holdout': run_holdout}[args.stage](args, device)


if __name__ == '__main__':
    main()

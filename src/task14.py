"""Task 14: train v11 on synthetic H, with a same-panel strict frozen-v10 floor."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import math
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

import qaia_infer as qi
import qaia_models as qm
import synth_data as sd
from export_rust import CLASS_WORDS, SHARED_WORDS, WORDS
from task10 import LowFour, ROOT, WEIGHTS, tensor_graph
from task11 import B_PANEL, map_plan, prepare, stack_plans, warm, write_json
from train_full import clip_grad_norm_graph_safe, score

BATCH = {648: 64, 1296: 48, 1944: 32, 3888: 24}
STEPS = {648: 260, 1296: 220, 1944: 180, 3888: 140}
TOPOLOGIES, IRREGULAR = 48, 12
TRAIN_SEED, SELECT_SEED = 1720261129, 1820261129
PROGRESS = WEIGHTS / 'task14_progress.json'


def key_of(c):
    return c['N'], c['K'], c['band'], c['snr_band']


def stratified_loss(margin, weights, half):
    t, b, k = margin.shape
    cw_ber = torch.sigmoid(-12. * margin).mean(dim=-1)
    floor = .5 / ((b//4) * k)
    if half == 'high':
        cw_ber = cw_ber.clamp_max(.08)
    else:
        floor = min(1e-5, floor)
    strat_ber = cw_ber.reshape(t, 4, b//4).mean(dim=2)
    log_ber = torch.log(floor + strat_ber).mean(dim=1)
    return (weights * (log_ber + .10 * F.softplus(-4. * margin).mean(dim=(1, 2)))).sum()


class PanelKernel:
    """Both panel backends score the same synthetic cases with their own dynamics."""

    def __init__(self, directory):
        directory = Path(directory)
        old = (ROOT / 'submission/main_v10.rs').read_text(encoding='utf-8')
        v10, sep, _ = old.partition('\nconst CLASS_WORDS: usize = 1400;')
        if not sep:
            raise ValueError('expected the archived v10 decoder and weight layout')
        self.v10_fields = tuple(f for f in (*qi.PARAM_FIELDS, *qi.SCALAR_FIELDS)
                                if f not in ('kappa_opp', 'sigma_r'))
        bridge = (ROOT / 'src/qaia_panel.rs').read_text(encoding='utf-8')
        self.run = {}
        for version, source, fields in (
            (10, v10, (1400, SHARED_WORDS, WORDS-101)),
            (11, (ROOT / 'src/qaia_decoder.rs').read_text(encoding='utf-8'), (CLASS_WORDS, SHARED_WORDS, WORDS)),
        ):
            class_words, shared_words, words = fields
            src, dll = (directory / f'panel{version}.{ext}' for ext in ('rs', 'dll'))
            src.write_text(f'{source}\n{bridge}\nconst CLASS_WORDS:usize={class_words};'
                           f'const SHARED_WORDS:usize={shared_words};const WORDS:usize={words};'
                           'const LENGTHS:[usize;0]=[];const RATES:[f64;0]=[];static CONFIGS:[Config;0]=[];\n',
                           encoding='utf-8')
            subprocess.run(['rustc', '--edition=2024', '--crate-type=cdylib', '-O', '-Dwarnings',
                            '-A', 'dead_code', '-A', 'linker_messages', src, '-o', dll], check=True)
            self.run[version] = func = ct.CDLL(str(dll)).qaia_panel
            func.argtypes = [ct.c_size_t] * 4 + [ct.c_float, ct.c_uint8, ct.c_bool] + [ct.c_void_p] * 6
            func.restype = None

    def evaluate(self, cases, p, executor, *, variants=False, low=None, version=11):
        fields = (*qi.PARAM_FIELDS, *qi.SCALAR_FIELDS) if version == 11 else self.v10_fields
        def raw(bank):
            return np.concatenate([np.ravel(bank[f]) for f in fields]).astype(np.float32)
        values = raw(p)
        rescue = raw(low) if low is not None and p['ensemble_mode'] == 2 else None
        mode = int(p['ensemble_mode'])
        assert mode != 2 or rescue is not None
        def case(case_values):
            idx, _, _, _, snr, llr, info = case_values
            batch, n = llr.shape
            result = np.empty(4, dtype=np.uint32)
            self.run[version](n, info.shape[1], batch, idx.shape[1], snr, mode, variants,
                              idx.ctypes.data, llr.ctypes.data, info.ctypes.data, values.ctypes.data,
                              rescue.ctypes.data if rescue is not None else None, result.ctypes.data)
            return result
        counts = np.stack(list(executor.map(case, cases))).T.tolist()
        den = B_PANEL * cases[0][-1].shape[1]
        return [(sum(score(e/den) for e in count), count) for count in counts[:4 if variants else 1]]

    def grid(self, cases, p, executor, low, *, modes=None):
        modes = range(3 if low is not None else 2) if modes is None else modes
        for sigma in (0., .12):
            for mode in modes:
                q = qi.quantize_params(dict(p, sigma_r=sigma, ensemble_mode=float(mode)))
                if q['n_info_blocks'] and not (q['qam_lsb'].any() or q['qam_msb'].any()):
                    # qam_sel can change the rounded check-product ordering when the QAM schedule is zero.
                    cols = [self.evaluate(cases, dict(q, qam_sel=float(sel)), executor, variants=True, low=low)
                            for sel in range(2)]
                    metrics = [cols[i%2][i] for i in range(4)]
                else:
                    metrics = self.evaluate(cases, q, executor, variants=True, low=low)
                for i, (points, errors) in enumerate(metrics):
                    yield points, errors, dict(q, qam_sel=np.float32(i%2), cons_alpha=np.float32(.25*(i//2)))


def train_candidate(index, key, bank, train_plans, start, design, lr0, device, *, noisy_warmup=False):
    n, k, _, half = key
    b, rate, steps = BATCH[n], k/n, STEPS[n]
    # Only the exact step-0 reference may retain a small v10 initialization.
    min_noise = .85 if noisy_warmup else .90
    start = dict(start, sigma_x0=max(float(start['sigma_x0']), float(np.float16(min_noise))))
    model = warm(start, device, design)
    if noisy_warmup:
        # Sample one of the inference initializations per training word. This
        # augments only the synthetic training path, not runtime QAIA.
        deterministic = model._init_states
        ladder = torch.tensor((0., *(qm.LADDER if model.use_ladder else (1.,)*5)), device=device)
        def mixed_init(r, **kw):
            x, y = deterministic(r, **kw)
            lane = ladder.index_select(0, torch.randint(6, (len(r),), device=r.device))[:, None]
            sx, sy, kappa = model.initial_perturbation()
            q = qm.phi_pade(kappa * r)
            conf = model.pert_floor + (1. - model.pert_floor) * (1. - q*q)
            eps, mom = torch.rand_like(r)*2.-1., torch.rand_like(r)*2.-1.
            return x + sx * conf * (eps * lane), y + sy * (mom * lane)
        model._init_states = mixed_init
    with torch.no_grad():
        for name, scale in (('qam_lsb', 1.), ('qam_msb', .35)):
            vals = torch.as_tensor(start[name], device=device)
            getattr(model, name+'_raw').copy_((vals/scale).clamp(1e-6, 1.-1e-6).logit())
        if not np.array_equal(start['kappa_opp'], start['kappa_gate']):
            model.kappa_opp_raw.copy_((torch.as_tensor(start['kappa_opp'], device=device)/.95).clamp(1e-6, 1.-1e-6).logit())
    torch.cuda.manual_seed(TRAIN_SEED + index)
    tensors = tuple(torch.as_tensor(np.stack(v), dtype=dt, device=device)
                    for v, dt in zip(zip(*(x[:3] for x in bank), strict=True),
                                      (torch.long, torch.float32, torch.float32), strict=True))
    plans = stack_plans(train_plans, device) if design else None
    levels = torch.as_tensor(sd._PAM4_LEVELS, dtype=torch.float32, device=device)
    groups = tuple(torch.as_tensor(getattr(sd, f'_PAM4_B{j}_{sign}'), device=device)
                   for j in range(2) for sign in ('ZERO', 'ONE'))
    lr = torch.tensor(lr0, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, capturable=True, fused=True, weight_decay=1e-4)
    weights = torch.linspace(.2, 1., 25, device=device)
    weights[-1] += 1.
    weights /= weights.sum()
    lo, hi = sd.SNR_RANGES[rate]
    mid = qm.snr_reference(rate)
    lo, hi = (lo, mid+.15) if half == 'low' else (mid-.20, hi)
    strata = torch.arange(b, device=device, dtype=torch.float32).div(b//4).floor().view(b, 1, 1)

    def update():
        optimizer.zero_grad(set_to_none=False)
        pick = torch.randint(TOPOLOGIES, (1,), device=device)
        def select(x):
            return x.index_select(0, pick).squeeze(0)
        idx, rw, deg = map(select, tensors)
        graph = tensor_graph(n, idx, rw, deg)
        info = torch.randint(2, (b, k), device=device)
        parity = F.pad(info, (0, n-k+1))[:, torch.where(idx < k, idx, n)].sum(-1) & 1
        code = torch.cat((info, parity), dim=1).reshape(b, n//4, 2, 2)
        symbols = levels[(code[..., 0] << 1) | code[..., 1]]
        snr = lo + (.25 * (hi-lo)) * (strata + torch.rand((b, 1, 1), device=device))
        var = .5 * torch.exp((-math.log(10.) / 10.) * snr)
        received = symbols + torch.randn_like(symbols) * torch.sqrt(var)
        metric = (received[..., None] - levels).square() * (-.5 / var[..., None])
        llr = torch.stack(tuple(torch.logsumexp(metric.index_select(-1, groups[2*j]), -1) -
                                torch.logsumexp(metric.index_select(-1, groups[2*j+1]), -1)
                                for j in range(2)), dim=-1).reshape(b, n)
        delta = ((snr.reshape(b) - mid) * .5).clamp(-2., 2.)
        plan = map_plan(select, plans) if plans is not None else None
        traj, _ = model(llr, graph, S=1, return_traj=True, delta_snr=delta, block_plan=plan, snr=snr.reshape(b))
        loss = stratified_loss(traj[..., :k] * (1.-2.*info)[None], weights, half)
        loss.backward()
        clip_grad_norm_graph_safe(model.parameters())
        optimizer.step()
        with torch.no_grad():
            model.omega.clamp_(0., .98)
            model.theta_q.clamp_(-.5, .90)
            model.eta_nag.clamp_(0., 1.)
            model.nu.clamp_(0., .999)
        return loss.detach()

    update()  # First optimizer update establishes all gradient/state buffers.
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        loss = update()
    checkpoints = []
    for step in range(2, steps + 1):
        lr.fill_(lr0 * .5 * (1. + math.cos(math.pi * (step-1)/steps)))
        cg.replay()
        if step in (steps//2, steps):
            checkpoints.append((step, qi.quantize_params(qi.params_from_model(model, qam=True)), loss.item()))
    assert int(optimizer.state[model.dt_raw]['step'].item()) == steps
    return checkpoints


def fit(index, key, prepared, base, trained, selected, device, panel, executor):
    started = time.perf_counter()
    n, k, band, half = key
    bank, cases, plans, _ = prepared
    design = int(band[2:])-1
    low_key = n, k, band, 'low'
    low = selected[low_key] if half == 'high' else None
    frozen_score, frozen_errors = panel.evaluate(cases, base[key], executor, version=10,
                                                low=base[low_key] if low is not None else None)[0]
    initial = base[key]
    checkpoints = [('v10-step0', 0, initial, None)]
    if initial['sigma_x0'] < .85:
        safe = qi.quantize_params(dict(initial, sigma_x0=.90))
        checkpoints.append(('v10-step0-safe', 0, safe, None))
    if not initial['n_info_blocks']:
        paths = [('v10-jacobi', initial, 0, .0009),
                 ('v10-colored', dict(initial, dt=.85 * initial['dt']), design, .0016)]
        warm_scores = {}
    else:
        seeds = [('v10', initial)]
        if low is not None:
            seeds.append(('same-low', trained[low_key]))
        if n != qi.LENGTHS[0]:
            prev = qi.LENGTHS[qi.LENGTHS.index(n)-1]
            seeds.append(('previous-length', trained[prev, round(prev*k/n), band, half]))
        seeds = [(name, qi.quantize_params(dict(p, n_info_blocks=float(design), ensemble_mode=0.,
                                               sigma_r=0., cons_alpha=0., sigma_x0=max(.90, float(p['sigma_x0'])))))
                 for name, p in seeds]
        warm_scores = {name: panel.evaluate(cases, p, executor)[0][0] for name, p in seeds}
        name, p = max(seeds, key=lambda v: warm_scores[v[0]])
        paths = [(name, p, design, .0009)]
    losses = []
    for name, p, blocks, lr in paths:
        tick = time.perf_counter()
        for step, values, loss in train_candidate(index, key, bank, plans, p, blocks, lr, device):
            checkpoints.append((name, step, values, loss))
        elapsed = time.perf_counter() - tick
        losses.append(dict(seed=name, blocks=blocks, lr0=lr, seconds=elapsed))
        print(f'TRAINED {key} {name} blocks={blocks} updates={STEPS[n]} elapsed={elapsed:.2f}s', flush=True)

    trials = []
    for name, step, p, loss in checkpoints:
        for points, errors, params in panel.grid(cases, p, executor, low):
            options = dict(seed=name, step=step, loss=loss, **{f: params[f] for f in
                           ('ensemble_mode', 'qam_sel', 'cons_alpha', 'sigma_r', 'sigma_x0', 'n_info_blocks')})
            trials.append((points, errors, params, options))
    eligible = (t for t in trials if t[2]['sigma_x0'] >= .85)
    win, errors, candidate, options = max(eligible, key=lambda row: row[0])
    passing = win >= frozen_score
    carry = max((t for t in trials if t[3]['step'] and t[2]['ensemble_mode'] == 0.), key=lambda t:t[0])[2]
    row = dict(key=key, steps=STEPS[n], batch=BATCH[n], warm_scores=warm_scores, training=losses,
               frozen_score=frozen_score, frozen_errors=frozen_errors, selected_score=win, selected_errors=errors,
               passing=passing, won=win > frozen_score, selected=options,
               grid=[dict(score=s, errors=e, options=o) for s,e,_,o in trials],
               panel_four_cycles=[c[3] for c in cases], train_four_cycles=[c[3] for c in bank],
               snrs=[c[4] for c in cases], seconds=time.perf_counter()-started)
    saved = [dict(seed=name, step=step, params=p) for name, step, p, _ in checkpoints if step]
    return candidate, carry, row, saved


def train(builder, panel):
    started = time.perf_counter()
    device = torch.device('cuda')
    print(f'Task 14 v11 | {torch.cuda.get_device_name(device)}', flush=True)
    source = qi.loads_params((WEIGHTS / 'params_v10.json').read_text(encoding='utf-8'))
    if tuple(source.get(f) for f in qi.SCHEMA_FIELDS) != (10, *qi.SCHEMA[1:]):
        raise ValueError('expected frozen v10 schedule bank')
    base = {key_of(c): qi.normalize_config(c) for c in source['configs']}
    assert set(base) == set(qi.CONFIG_KEYS) and sum(not p['n_info_blocks'] for p in base.values()) == 12
    state = (qi.loads_params(PROGRESS.read_text(encoding='utf-8')) if PROGRESS.exists()
             else dict(seconds=0., configs=[], trained=[], rows=[]))
    configs, training, rows = state['configs'], state['trained'], state['rows']
    prefix = len(rows)
    saved_checkpoints = state.get('checkpoints', [None] * prefix)
    assert len(saved_checkpoints) == prefix
    assert [key_of(c) for c in configs] == [key_of(c) for c in training] == list(qi.CONFIG_KEYS[:prefix])
    selected = {key_of(c): qi.normalize_config(c) for c in configs}
    assert all(p['sigma_x0'] >= .85 for p in selected.values()), 'ineligible small-noise schedule in progress'
    trained = {key_of(c): qi.normalize_config(c) for c in training}
    def build(i):
        return prepare(i, qi.CONFIG_KEYS[i], builder, train_seed=TRAIN_SEED, select_seed=SELECT_SEED,
                       fast=True, topologies=TOPOLOGIES, irregular=IRREGULAR, panel_plans=False)
    with ThreadPoolExecutor(max_workers=1) as builder_pool, ThreadPoolExecutor(max_workers=3) as cases_pool:
        future = builder_pool.submit(build, prefix) if prefix < 64 else None
        for index, key in enumerate(qi.CONFIG_KEYS[prefix:], prefix):
            print('START', index+1, key, flush=True)
            prepared = future.result()
            if index+1 < 64:
                future = builder_pool.submit(build, index+1)
            selected[key], trained[key], row, saved = fit(index, key, prepared, base, trained, selected,
                                                         device, panel, cases_pool)
            n, k, band, half = key
            config = dict(N=n, K=k, R=k/n, band=band, snr_band=half)
            configs.append(dict(config, params=selected[key]))
            training.append(dict(config, params=trained[key]))
            rows.append(row)
            saved_checkpoints.append(saved)
            elapsed = state['seconds'] + time.perf_counter()-started
            write_json(PROGRESS, dict(seconds=elapsed, configs=configs, trained=training, rows=rows,
                                       checkpoints=saved_checkpoints))
            print(f"DONE {index+1}/64 {key} {'PASS' if row['passing'] else 'BELOW-V10'} "
                  f"{row['frozen_score']:.5f}->{row['selected_score']:.5f} bucket={row['seconds']:.1f}s total={elapsed:.1f}s", flush=True)
    failures = [row['key'] for row in rows if not row['passing']]
    write_json(WEIGHTS / 'task14_training.json', dict(seconds=state['seconds'] + time.perf_counter()-started,
               train_seed=TRAIN_SEED, select_seed=SELECT_SEED, train_topologies=TOPOLOGIES,
               train_irregular=IRREGULAR, panel_size=B_PANEL, failures=failures, configs=rows))
    if failures:
        raise RuntimeError(f'v11 strict frozen-v10 floor missed in {len(failures)} buckets; active bank unchanged: {failures}')
    doc = dict(zip(qi.SCHEMA_FIELDS, qi.SCHEMA, strict=True), configs=configs)
    write_json(WEIGHTS / 'params_v11.json', doc)
    # verify_task14.py activates params.json together with the verified Rust source.


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as path:
        train(LowFour(path), PanelKernel(path))

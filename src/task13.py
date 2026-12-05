"""Task 13 v10: train on synthetic codewords and gate all 64 schedules on 6×200 panels."""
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
from task11 import B_PANEL, IRREGULAR, TOPOLOGIES, map_plan, prepare, stack_plans, warm, write_json
from train_full import clip_grad_norm_graph_safe, score

# The v9 timings were 35–85 s/bucket at 180–300 updates. Prioritize training all
# buckets in budget, and spend selection exclusively on full 6×200 panels.
STEPS = {648: 120, 1296: 100, 1944: 90, 3888: 72}
BATCH = {648: 32, 1296: 24, 1944: 16, 3888: 12}
TRAIN_SEED, SELECT_SEED = 1520261129, 1620261129
PROGRESS = WEIGHTS / 'task13_progress.json'


def key_of(c):
    return c['N'], c['K'], c['band'], c['snr_band']


def stratified_loss(margin, weights, half):
    t, b, _ = margin.shape
    cw_ber = torch.sigmoid(-12. * margin).mean(dim=-1)
    if half == 'high':
        cw_ber = cw_ber.clamp_max(.08)
    strat_ber = cw_ber.view(t, 2, b//2).mean(dim=2)
    log_ber = torch.log((1e-6 if half == 'high' else 1e-7) + strat_ber).mean(dim=1)
    return (weights * (log_ber + .10 * F.softplus(-4. * margin).mean(dim=(1, 2)))).sum()


class PanelKernel:
    """Eager, exact f32 panel inference using the native fast single-slot loop; no graph capture."""

    def __init__(self, path):
        path = Path(path)
        source = path / 'panel.rs'
        text = ''.join((ROOT / 'src' / f).read_text(encoding='utf-8') + '\n'
                       for f in ('qaia_decoder.rs', 'qaia_panel.rs'))
        source.write_text(text + f'\nconst CLASS_WORDS:usize={CLASS_WORDS};const SHARED_WORDS:usize={SHARED_WORDS};'
                          f'const WORDS:usize={WORDS};const LENGTHS:[usize;0]=[];const RATES:[f64;0]=[];'
                          'static CONFIGS:[Config;0]=[];\n', encoding='utf-8')
        dll = path / 'qaia_panel.dll'
        subprocess.run(['rustc', '--edition=2024', '--crate-type=cdylib', '-O', '-Dwarnings',
                        '-A', 'dead_code', '-A', 'linker_messages', source, '-o', dll], check=True)
        self.run = ct.CDLL(str(dll)).qaia_panel
        self.run.argtypes = [ct.c_size_t] * 4 + [ct.c_float, ct.c_uint8, ct.c_bool] + [ct.c_void_p] * 6
        self.run.restype = None

    @staticmethod
    def raw(p):
        return np.concatenate([np.ravel(p[f]) for f in (*qi.PARAM_FIELDS, *qi.SCALAR_FIELDS)]).astype(np.float32)

    @torch.inference_mode()
    def evaluate(self, cases, p, executor, *, mode=0, variants=False, low=None):
        raw = self.raw(p)
        low = self.raw(low) if low is not None else None
        def case(data):
            idx, _, _, _, snr, llr, info = data
            batch, n = llr.shape
            result = np.empty(4, dtype=np.uint32)
            self.run(n, info.shape[1], batch, idx.shape[1], snr, mode, variants,
                     idx.ctypes.data, llr.ctypes.data, info.ctypes.data, raw.ctypes.data,
                     low.ctypes.data if low is not None else None, result.ctypes.data)
            return result
        counts = np.stack(list(executor.map(case, cases))).T.tolist()
        den = B_PANEL * cases[0][-1].shape[1]
        return [(sum(score(e/den) for e in count), count) for count in counts[:4 if variants else 1]]


def seeds(key, base, trained):
    n, k, band, half = key
    yield 'v9', base
    if not base['n_info_blocks']:
        yield 'v9-colored', qi.quantize_params(dict(base, n_info_blocks=int(band[2:])-1,
                                                    dt=.85 * base['dt'], c_pre=np.maximum(base['c_pre'], .04)))
    if half == 'high':
        yield 'same-low', trained[n,k,band,'low']
    i = qi.LENGTHS.index(n)
    if i:
        prev = qi.LENGTHS[i-1]
        yield 'previous-length', trained[prev, round(prev*k/n), band, half]


def fit(index, key, prepared, base, trained, selected, device, panel, executor):
    started = time.perf_counter()
    n, k, band, half = key
    b, rate, steps = BATCH[n], k/n, STEPS[n]
    design = int(band[2:]) - 1
    bank, cases, train_plans, _ = prepared
    def merit(params):
        return panel.evaluate(cases, params, executor)[0]
    assessed = [(name, params, *merit(params)) for name, params in seeds(key, base, trained)]
    frozen_score, frozen_errors = assessed[0][2:]
    source, start, _, _ = max(assessed, key=lambda row: row[2])
    model = warm(start, device, design)
    with torch.no_grad():
        model.qam_lsb_raw.copy_(torch.as_tensor(start['qam_lsb'], device=device).clamp(1e-6, 1.-1e-6).logit())
        model.qam_msb_raw.copy_((torch.as_tensor(start['qam_msb'], device=device)/.35).clamp(1e-6, 1.-1e-6).logit())
    lr0 = .0018 if source == 'v9-colored' else .0009
    torch.cuda.manual_seed(TRAIN_SEED + index)
    tensors = tuple(torch.as_tensor(np.stack(v), dtype=dt, device=device)
                    for v, dt in zip(zip(*(x[:3] for x in bank), strict=True),
                                      (torch.long, torch.float32, torch.float32), strict=True))
    plans = stack_plans(train_plans, device)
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
    lo, hi = (lo, mid+.15) if half == 'low' else (mid-.30, hi-.15)
    strata = torch.arange(b, device=device, dtype=torch.float32).div(b//2).floor().view(b, 1, 1)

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
        snr = lo + (.5 * (hi-lo)) * (strata + torch.rand((b, 1, 1), device=device))
        var = .5 * torch.exp((-math.log(10.) / 10.) * snr)
        received = symbols + torch.randn_like(symbols) * torch.sqrt(var)
        metric = (received[..., None] - levels).square() * (-.5 / var[..., None])
        llr = torch.stack(tuple(torch.logsumexp(metric.index_select(-1, groups[2*j]), -1) -
                                torch.logsumexp(metric.index_select(-1, groups[2*j+1]), -1)
                                for j in range(2)), dim=-1).reshape(b, n)
        delta = ((snr.reshape(b) - mid) * .5).clamp(-2., 2.)
        traj, _ = model(llr, graph, S=1, return_traj=True, delta_snr=delta, block_plan=map_plan(select, plans), snr=snr.reshape(b))
        margin = traj[..., :k] * (1.-2.*info)[None]
        loss = stratified_loss(margin, weights, half)
        loss.backward()
        clip_grad_norm_graph_safe(model.parameters())
        optimizer.step()
        with torch.no_grad():
            model.omega.clamp_(0., .98)
            model.theta_q.clamp_(-.5, .90)
            model.eta_nag.clamp_(0., 1.)
            model.nu.clamp_(0., .999)
        return loss.detach()

    update()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        loss = update()
    for step in range(2, steps + 1):
        lr.fill_(lr0 * .5 * (1. + math.cos(math.pi * (step-1)/steps)))
        cg.replay()
    last_loss = loss.item()
    dynamics = qi.quantize_params(qi.params_from_model(model, qam=True))
    del cg, loss
    trained_seconds = time.perf_counter() - started
    print(f'TRAINED {key} updates={steps} loss={last_loss:.5f} elapsed={trained_seconds:.2f}s', flush=True)

    low = selected.get((n,k,band,'low')) if half == 'high' else None
    initial_fields = ('sigma_x0', 'sigma_y0', 'kappa0', 'pert_floor', 'use_ladder')
    # Two complete initialization presets, crossed with all applicable modes;
    # selector and consensus readouts share the same six terminal trajectories.
    initial = tuple(float(dynamics[x]) for x in initial_fields)
    alternate = (.90, .35, .8, .18, 1.) if initial[0] < .8 else (.55, .18, .4, 0., 0.)
    trials = []
    for noise in (initial, alternate):
        p = qi.quantize_params(dict(dynamics, **dict(zip(initial_fields, noise, strict=True))))
        for mode in range(3 if low is not None else 2):
            for i, (merit_score, errors) in enumerate(panel.evaluate(cases, p, executor, mode=mode, variants=True, low=low)):
                options = dict(qam_sel=float(i % 2), cons_alpha=.25 * (i//2), ensemble_mode=float(mode))
                trials.append((merit_score, errors, dict(p, **options), dict(zip(initial_fields, noise, strict=True)) | options))
    win, errors, candidate, options = max(trials, key=lambda row: row[0])
    won = win > frozen_score
    result = candidate if won else base
    row = dict(key=key, steps=steps, batch=b, warm_start=source, lr0=lr0, loss=last_loss,
               warm_scores={name: s for name, _, s, _ in assessed},
               frozen_score=frozen_score, frozen_errors=frozen_errors, candidate_score=win,
               selected_score=max(win, frozen_score), selected_errors=errors if won else frozen_errors, won=won,
               grid=[dict(score=s, errors=e, options=o) for s,e,_,o in trials], best_options=options,
               panel_four_cycles=[c[3] for c in cases], train_four_cycles=[c[3] for c in bank],
               snrs=[c[4] for c in cases], trained_seconds=trained_seconds, seconds=time.perf_counter()-started)
    carry = max((trial for trial in trials if trial[3]['ensemble_mode'] == 0.), key=lambda t:t[0])[2]
    return result, dict(carry, cons_alpha=np.float32(0.)), row


def train(builder, panel):
    started = time.perf_counter()
    device = torch.device('cuda')
    print(f'Task 13 v10 | {torch.cuda.get_device_name(device)}', flush=True)
    source = qi.loads_params((WEIGHTS / 'params_v9.json').read_text(encoding='utf-8'))
    if tuple(source.get(k) for k in qi.SCHEMA_FIELDS) != (9, *qi.SCHEMA[1:]):
        raise ValueError('expected frozen v9 schedule bank')
    bases = {key_of(c): qi.normalize_config(c) for c in source['configs']}
    state = (qi.loads_params(PROGRESS.read_text(encoding='utf-8')) if PROGRESS.exists()
             else dict(seconds=0., configs=[], trained=[], rows=[]))
    configs, training, rows = state['configs'], state['trained'], state['rows']
    prefix = len(rows)
    assert [key_of(c) for c in configs] == [key_of(c) for c in training] == list(qi.CONFIG_KEYS[:prefix])
    selected = {key_of(c): qi.normalize_config(c) for c in configs}
    trained = {key_of(c): qi.normalize_config(c) for c in training}
    def build(i):
        return prepare(i, qi.CONFIG_KEYS[i], builder, train_seed=TRAIN_SEED, select_seed=SELECT_SEED, fast=True)
    with ThreadPoolExecutor(max_workers=1) as builder_pool, ThreadPoolExecutor(max_workers=3) as cases_pool:
        future = builder_pool.submit(build, prefix) if prefix < 64 else None
        for index, key in enumerate(qi.CONFIG_KEYS[prefix:], prefix):
            print('START', index+1, key, flush=True)
            prepared = future.result()
            if index+1 < 64:
                future = builder_pool.submit(build, index+1)
            selected[key], trained[key], row = fit(index, key, prepared, bases[key], trained, selected,
                                                   device, panel, cases_pool)
            n, k, band, half = key
            config = dict(N=n, K=k, R=k/n, band=band, snr_band=half)
            configs.append(dict(config, params=selected[key]))
            training.append(dict(config, params=trained[key]))
            rows.append(row)
            elapsed = state['seconds'] + time.perf_counter()-started
            write_json(PROGRESS, dict(seconds=elapsed, configs=configs, trained=training, rows=rows))
            print(f"DONE {index+1}/64 {key} {'v10' if row['won'] else 'v9'} "
                  f"{row['frozen_score']:.5f}->{row['selected_score']:.5f} bucket={row['seconds']:.1f}s total={elapsed:.1f}s", flush=True)
    doc = dict(zip(qi.SCHEMA_FIELDS, qi.SCHEMA, strict=True), configs=configs)
    write_json(WEIGHTS / 'task13_training.json', dict(seconds=state['seconds'] + time.perf_counter()-started,
               train_seed=TRAIN_SEED, select_seed=SELECT_SEED, train_topologies=TOPOLOGIES,
               train_irregular=IRREGULAR, panel_size=B_PANEL, configs=rows))
    write_json(WEIGHTS / 'params_v10.json', doc)
    write_json(WEIGHTS / 'params.json', doc)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as path:
        train(LowFour(path), PanelKernel(path))

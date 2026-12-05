"""Task 12: synthetic-only QAM-aware QAIA training and independent v8 gate."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

import qaia_infer as qi
import qaia_models as qm
import synth_data as sd
from task10 import LowFour, WEIGHTS, tensor_graph
from task11 import (B_PANEL, IRREGULAR, TOPOLOGIES, Selection, map_plan, packed_plans,
                    prepare, stack_plans, warm, write_json)
from train_full import clip_grad_norm_graph_safe

STEPS = {648: 300, 1296: 240, 1944: 210, 3888: 180}
BATCH = {648: 64, 1296: 48, 1944: 32, 3888: 24}
TRAIN_SEED, SELECT_SEED = 1320261129, 1420261129
FAST_CASES = {"low": (2, 4), "high": (0, 2)}
FAST_BATCH = 64
PROGRESS = WEIGHTS / 'task12_progress.json'


def key_of(config):
    return config['N'], config['K'], config['band'], config['snr_band']


def frozen_v8():
    doc = qi.loads_params((WEIGHTS / 'params_v8.json').read_text(encoding='utf-8'))
    assert tuple(doc.get(k) for k in qi.SCHEMA_FIELDS) == (8, *qi.SCHEMA[1:])
    banks = {key_of(c): qi.quantize_params(qi.migrate_v8(c['params'])) for c in doc['configs']}
    assert tuple(banks) == qi.CONFIG_KEYS
    return banks


def seed_pool(key, base, colored):
    n, k, band, half = key
    design = int(band[2:]) - 1
    names = ('qam_lsb', 'qam_msb')
    fresh = {name: np.full(50, value, np.float32) for name, value in
             zip(names, (1. / (1. + math.exp(2.8)), .35 / (1. + math.exp(3.5))), strict=True)}
    jacobi = not base['n_info_blocks']
    local = dict(base, **fresh, n_info_blocks=float(design))
    if jacobi:
        local['dt'] = .85 * local['dt']
        local['c_pre'] = np.maximum(local['c_pre'], .04)
    yield 'v7-colored' if jacobi else 'v8-colored', qi.quantize_params(local)
    if half == 'high':
        yield 'same-low', colored[(n, k, band, 'low')]
    pos = qi.LENGTHS.index(n)
    if pos:
        prev_n = qi.LENGTHS[pos-1]
        for side in dict.fromkeys((half, 'low')):
            yield f'previous-{side}', colored[(prev_n, round(prev_n*k/n), band, side)]


def fit(index, key, prepared, base, colored, device):
    started = time.perf_counter()
    n, k, band, half = key
    b, rate, steps = BATCH[n], k/n, STEPS[n]
    checks = {i * steps // 6 for i in range(1, 7)}
    design = int(band[2:]) - 1
    bank, cases, train_plans, panel_plans = prepared
    legacy = packed_plans(n, design, cases)  # exact v8 association for frozen colored buckets
    fast = Selection(key, cases, panel_plans, base, device, batch=FAST_BATCH, legacy_plans=legacy)
    quick = FAST_CASES[half]
    seeds = [(fast.evaluate(params, quick)[0], name, params) for name, params in seed_pool(key, base, colored)]
    seed_score, source, start = max(seeds, key=lambda x: x[0])
    model = warm(start, device, design)
    with torch.no_grad():
        model.qam_lsb_raw.copy_(torch.as_tensor(start['qam_lsb'], device=device).clamp(1e-6, 1.-1e-6).logit())
        model.qam_msb_raw.copy_((torch.as_tensor(start['qam_msb'], device=device)/.35).clamp(1e-6, 1.-1e-6).logit())
    best = seed_score, start, 0
    lr0 = .0018 if source == 'v7-colored' else .0009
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
        soft = torch.sigmoid(-12. * margin)
        if half == 'high':
            log_ber = torch.log(2.e-4 + soft.mean(dim=-1)).mean(dim=-1)
        else:
            log_ber = torch.log(1.e-7 + soft.view(25, 2, b//2, k).mean(dim=(2, 3))).mean(dim=1)
        bce = F.softplus(-4. * margin).mean(dim=(1, 2))
        loss = (weights * (log_ber + .12*bce)).sum()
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
    evaluated = []
    for step in range(2, steps+1):
        lr.fill_(lr0 * .5 * (1. + math.cos(math.pi * (step-1)/steps)))
        cg.replay()
        if step in checks:
            params = qi.quantize_params(qi.params_from_model(model, qam=True))
            merit, errors = fast.evaluate(params, quick)
            evaluated.append(dict(step=step, score=merit, errors=errors, loss=loss.item()))
            if merit >= best[0]:
                best = merit, params, step
            print(f'CHECK {key} {step} {merit:.5f} loss={loss.item():.4f} elapsed={time.perf_counter()-started:.1f}s', flush=True)
    del cg
    _, dynamics, step = best
    init_names = 'sigma_x0', 'sigma_y0', 'kappa0'
    init = tuple(float(dynamics[name]) for name in init_names)
    representatives = tuple(dict.fromkeys((init, (.55, .18, .4), (.90, .35, .8))))
    grid = []
    for floor in (0., .18):
        for ladder in (0., 1.):
            for qam in (0., 1.):
                for noise in representatives:
                    initial = dict(zip(init_names, noise, strict=True), pert_floor=floor, use_ladder=ladder, qam_sel=qam)
                    p = qi.quantize_params(dict(dynamics, **initial))
                    merit, errors = fast.evaluate(p, quick)
                    grid.append((merit, initial, errors, p))
    top = sorted(grid, key=lambda item: item[0], reverse=True)[:2]
    del fast
    full = Selection(key, cases, panel_plans, base, device, legacy_plans=legacy)
    frozen_score, frozen_errors = full.evaluate(base)
    final = [(full.evaluate(p), initial, p) for _, initial, _, p in top]
    (candidate_score, _), chosen, best_params = max(final, key=lambda x: x[0][0])
    won = candidate_score > frozen_score
    row = dict(key=key, steps=steps, batch=b, lr0=lr0, warm_start=source,
               warm_scores={name: s for s, name, _ in seeds}, checks=evaluated, best_step=step,
               fast_cases=quick, fast_batch=FAST_BATCH,
               grid=[dict(initial=i, score=s, errors=e) for s, i, e, _ in grid],
               finalists=[dict(initial=i, score=s, errors=e) for (s, e), i, _ in final], best_initial=chosen,
               frozen_blocks=int(base['n_info_blocks']), frozen_score=frozen_score, frozen_errors=frozen_errors,
               candidate_score=candidate_score, selected_score=max(candidate_score, frozen_score),
               won=won, seconds=time.perf_counter()-started, snrs=[c[4] for c in cases],
               panel_four_cycles=[c[3] for c in cases], train_four_cycles=[c[3] for c in bank])
    return (best_params if won else base), best_params, row


def train(builder):
    started = time.perf_counter()
    device = torch.device('cuda')
    print(f'Task 12 v9 | {torch.cuda.get_device_name(device)}', flush=True)
    bases = frozen_v8()
    state = dict(seconds=0., configs=[], colored=[], rows=[])
    if PROGRESS.exists():
        state = qi.loads_params(PROGRESS.read_text(encoding='utf-8'))
    configs, colored_configs, rows = state['configs'], state['colored'], state['rows']
    prefix = len(rows)
    assert [key_of(c) for c in configs] == [key_of(c) for c in colored_configs] == list(qi.CONFIG_KEYS[:prefix])
    colored = {key_of(c): qi.normalize_config(c) for c in colored_configs}

    def build(index):
        return prepare(index, qi.CONFIG_KEYS[index], builder, train_seed=TRAIN_SEED, select_seed=SELECT_SEED, fast=True)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(build, prefix) if prefix < len(qi.CONFIG_KEYS) else None
        for index in range(prefix, len(qi.CONFIG_KEYS)):
            key = qi.CONFIG_KEYS[index]
            print('START', index+1, key, flush=True)
            prepared = future.result()
            if index+1 < len(qi.CONFIG_KEYS):
                future = pool.submit(build, index+1)
            params, colored[key], row = fit(index, key, prepared, bases[key], colored, device)
            n, k, band, half = key
            config = dict(N=n, K=k, R=k/n, band=band, snr_band=half)
            configs.append(dict(config, params=params))
            colored_configs.append(dict(config, params=colored[key]))
            rows.append(row)
            elapsed = state['seconds'] + time.perf_counter()-started
            write_json(PROGRESS, dict(seconds=elapsed, configs=configs, colored=colored_configs, rows=rows))
            print(f"DONE {index+1}/64 {key} {'v9' if row['won'] else 'v8'} "
                  f"{row['frozen_score']:.5f}->{row['selected_score']:.5f} bucket={row['seconds']:.1f}s total={elapsed:.1f}s", flush=True)
    write_json(WEIGHTS / 'task12_training.json', dict(seconds=state['seconds'] + time.perf_counter()-started,
               train_seed=TRAIN_SEED, select_seed=SELECT_SEED, train_topologies=TOPOLOGIES,
               train_irregular=IRREGULAR, panel_size=B_PANEL, configs=rows))
    doc = dict(zip(qi.SCHEMA_FIELDS, qi.SCHEMA, strict=True), configs=configs)
    write_json(WEIGHTS / 'params_v9.json', doc)
    write_json(WEIGHTS / 'params.json', doc)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        train(LowFour(directory))

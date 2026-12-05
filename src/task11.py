"""Task 11: train four lengths in order, with one atomic checkpoint per completed bucket."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

import qaia_infer as qi
import qaia_models as qm
import synth_data as sd
from task10 import LowFour, ROOT, WEIGHTS, tensor_graph, topology
from task7 import warm_v4
from train_full import clip_grad_norm_graph_safe, score

BATCH = {648: 64, 1296: 40, 1944: 24, 3888: 16}
STEPS = {648: 240, 1296: 150, 1944: 120, 3888: 90}
TRAIN_SEED, SELECT_SEED = 1120261129, 1220261129
TOPOLOGIES, IRREGULAR, B_PANEL = 48, 5, 200
PROGRESS = WEIGHTS / 'task11_progress.json'


def write_json(path: Path, payload):
    temp = path.with_suffix('.tmp')
    temp.write_text(qi.dumps_compact(payload) + '\n', encoding='utf-8')
    temp.replace(path)


def frozen_v7():
    doc = qi.loads_params((WEIGHTS / 'params_v7.json').read_text(encoding='utf-8'))
    assert tuple(doc.get(name) for name in qi.SCHEMA_FIELDS) == (7, *qi.SCHEMA[1:-1], 'float32')
    banks = {(c['N'], c['K'], c['band']): qi.normalize_config(dict(params=qi.migrate_v8(dict(c['params'], n_info_blocks=0., pert_floor=0.))))
             for c in doc['configs']}
    assert set(banks) == set(qi.BASE_CONFIG_KEYS)
    return banks


def prepare(index, key, builder, *, train_seed=TRAIN_SEED, select_seed=SELECT_SEED, fast=False,
            topologies=TOPOLOGIES, irregular=IRREGULAR, panel_plans=True):
    n, _, band, _ = key
    geom = key[:3]
    rng = np.random.default_rng(np.random.SeedSequence([train_seed, index]))
    bank = [topology(geom, rng, builder, i >= topologies - irregular) for i in range(topologies)]
    cases = selection_cases(index, key, builder, select_seed)
    blocks = int(band[2:]) - 1
    return (bank, cases, packed_plans(n, blocks, bank, fast=fast),
            packed_plans(n, blocks, cases, fast=fast) if panel_plans else None)


def selection_cases(index, key, builder, select_seed):
    n, k, _, half = key
    geom = key[:3]
    lo, hi = sd.SNR_RANGES[k/n]
    mid = qm.snr_reference(k/n)
    limits = (lo, mid) if half == 'low' else (float(np.nextafter(np.float32(mid), np.float32(np.inf))), hi)
    cases = []
    for i, snr in enumerate([*np.linspace(*limits, 5), sum(limits)*.5]):
        graph_rng, word_rng = (np.random.default_rng(s) for s in
                               np.random.SeedSequence([select_seed, index, i]).spawn(2))
        idx, rw, deg, cycles = topology(geom, graph_rng, builder, i == 5)
        info = word_rng.integers(0, 2, (B_PANEL, k), dtype=np.uint8)
        parity = (np.pad(info, ((0, 0), (0, n-k+1)))[:, np.where(idx < k, idx, n)].sum(-1) & 1).astype(np.uint8)
        word = np.concatenate((info, parity), axis=1)
        snr = float(np.float32(snr))
        llr = sd.modulate_awgn_llr_16qam(word, snr, word_rng).astype(np.float32)
        cases.append((idx, rw, deg, cycles, snr, llr, info))
    return cases


def packed_plans(n, blocks, cases, *, fast=False):
    layouts = [qm.block_layout(case[0], n, blocks, fast=fast) for case in cases]
    caps = [tuple(max(map(len, values)) for values in zip(*group, strict=True))
            for group in zip(*layouts, strict=True)]
    return [qm.pack_layout(case[0], n, layout, caps) for case, layout in zip(cases, layouts, strict=True)]


def stack_plans(plans, device):
    def stack(*xs):
        return torch.as_tensor(np.stack(xs), device=device)
    inverses, plans = zip(*plans, strict=True)
    return stack(*inverses), tuple(tuple(stack(*xs) for xs in zip(*blocks, strict=True))
                                    for blocks in zip(*plans, strict=True))


def map_plan(fn, plan):
    inv, blocks = plan
    return fn(inv), tuple(tuple(fn(x) for x in block) for block in blocks)


class Selection:
    def __init__(self, key, cases, plans, base, device, *, batch=B_PANEL, legacy_plans=None):
        self.n, self.k = key[:2]
        self.batch = batch
        self.data = [tuple(torch.as_tensor(v, dtype=dt, device=device)
                           for v, dt in zip((idx, rw, deg, snr, llr[:batch], info[:batch]),
                                           (torch.long, torch.float32, torch.float32, torch.float32,
                                            torch.float32, torch.uint8), strict=True))
                     for idx, rw, deg, _, snr, llr, info in cases]
        self.static = tuple(x.clone() for x in self.data[0])
        self.plans = {legacy_plans is not None: stack_plans(plans, device)}
        if legacy_plans is not None:
            self.plans[False] = stack_plans(legacy_plans, device)
        self.plan = {k: map_plan(lambda x: x[0].clone(), p) for k, p in self.plans.items()}
        self.noise = qm.xorshift64_noise(batch, 6, self.n, device=device)
        ladder = torch.tensor(qm.LADDER, device=device)[None, :, None]
        self.ladder = tuple(v * ladder for v in self.noise)
        self.active_noise = tuple(v.clone() for v in self.noise)
        self.p = qi._tensor_params(base, device)
        self.captured = {}

    def infer(self, colored, qam):
        idx, rw, deg, snr, llr, info = self.static
        bits = qi.decode_tensors(llr, tensor_graph(self.n, idx, rw, deg), self.p, S=6, snr=snr,
                                 noise=self.active_noise, block_plan=self.plan[qam] if colored else None, qam_enabled=qam)
        return (bits[:, :self.k] != info).sum()

    def evaluate(self, p, cases=None):
        colored = bool(p['n_info_blocks'])
        qam = qi.qam_enabled(p)
        mode = colored, qam
        for name, dst in self.p.items():
            dst.copy_(torch.as_tensor(p[name], device=dst.device))
        for dst, src in zip(self.active_noise, self.ladder if p['use_ladder'] else self.noise, strict=True):
            dst.copy_(src)
        if mode not in self.captured:
            self.infer(colored, qam)
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                errors = self.infer(colored, qam)
            self.captured[mode] = cg, errors
        cg, errors = self.captured[mode]
        counts = []
        for i in range(len(self.data)) if cases is None else cases:
            case = self.data[i]
            for dst, src in zip(self.static, case, strict=True):
                dst.copy_(src)
            if colored:
                self.plan[qam][0].copy_(self.plans[qam][0][i])
                for dest, src in zip(self.plan[qam][1], self.plans[qam][1], strict=True):
                    for d, s in zip(dest, src, strict=True):
                        d.copy_(s[i])
            cg.replay()
            counts.append(errors.clone())
        counts = torch.stack(counts).tolist()
        return sum(score(e/(self.batch*self.k)) for e in counts), counts


@torch.no_grad()
def warm(p, device, design):
    model = warm_v4(p, device).train()
    cp = torch.as_tensor(p['c_pre'], device=device).clamp_min(.04)
    model.c_pre_raw.copy_(cp + torch.log(-torch.expm1(-cp)))
    model.c_curv.copy_(torch.as_tensor(p['c_curv'], device=device))
    model.gamma_ema_raw.copy_(torch.as_tensor(p['gamma_ema'], device=device).clamp(1e-6, 1.-1e-6).logit())
    model.use_ladder = bool(p['use_ladder'])
    model.n_info_blocks = design
    model.pert_floor = float(p['pert_floor'])
    return model


def fit(index, key, prepared, base, previous, device):
    started = time.perf_counter()
    n, k, band, half = key
    b, rate, steps = BATCH[n], k/n, STEPS[n]
    checks = (steps//3, 2*steps//3, steps)
    design = int(band[2:]) - 1
    bank, cases, train_plans, panel_plans = prepared
    selection = Selection(key, cases, panel_plans, base, device)
    frozen_score, frozen_errors = selection.evaluate(base)
    local = qi.quantize_params(dict(base, n_info_blocks=float(design), pert_floor=.18,
                                    c_pre=np.maximum(base['c_pre'], .04)))
    start, source = local, 'v7-colored'
    warm_scores = None
    if previous is not None:
        local_score, _ = selection.evaluate(local)
        prior_score, _ = selection.evaluate(previous)
        warm_scores = [local_score, prior_score]
        if prior_score > local_score:
            start, source = previous, 'previous-v8'
    model = warm(start, device, design)
    torch.cuda.manual_seed(TRAIN_SEED + index)
    tensors = tuple(torch.as_tensor(np.stack(v), dtype=dt, device=device)
                    for v, dt in zip(zip(*(x[:3] for x in bank), strict=True),
                                      (torch.long, torch.float32, torch.float32), strict=True))
    plans = stack_plans(train_plans, device)
    levels = torch.as_tensor(sd._PAM4_LEVELS, dtype=torch.float32, device=device)
    groups = tuple(torch.as_tensor(getattr(sd, f'_PAM4_B{j}_{sign}'), device=device)
                   for j in range(2) for sign in ('ZERO', 'ONE'))
    lr0 = .0018
    lr = torch.tensor(lr0, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, capturable=True, fused=True, weight_decay=1e-4)
    weights = torch.linspace(.2, 1., 25, device=device)
    weights[-1] += 1.
    weights /= weights.sum()
    lo, hi = sd.SNR_RANGES[rate]
    mid = qm.snr_reference(rate)
    lo, hi = (lo, mid+.15) if half == 'low' else (mid-.15, hi)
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
        traj, _ = model(llr, graph, S=1, return_traj=True, delta_snr=delta, block_plan=map_plan(select, plans))
        margin = traj[..., :k] * (1.-2.*info)[None]
        soft = torch.sigmoid(-12. * margin).view(25, 2, b//2, k).mean(dim=(2, 3))
        bce = F.softplus(-4. * margin).mean(dim=(1, 2))
        loss = (weights * (torch.log(1.e-7 + soft).mean(dim=1) + .12*bce)).sum()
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
    best = None
    evaluated = []
    for step in range(2, steps+1):
        lr.fill_(lr0 * .5 * (1. + math.cos(math.pi * (step-1)/steps)))
        cg.replay()
        if step in checks:
            params = qi.quantize_params(qi.params_from_model(model))
            merit, errors = selection.evaluate(params)
            evaluated.append(dict(step=step, score=merit, errors=errors, loss=loss.item()))
            if best is None or merit > best[0]:
                best = merit, params, step
            print(f'CHECK {key} {step} {merit:.5f} v7-f16={frozen_score:.5f} elapsed={time.perf_counter()-started:.1f}s', flush=True)
    del cg
    _, dynamics, step = best
    grid, best_init = [], None
    init = tuple(float(base[name]) for name in ('sigma_x0', 'sigma_y0', 'kappa0'))
    representatives = [init]
    representatives.extend(x for x in ((.25, .10, .4), (.55, .18, .4), (.90, .35, .8), (1.60, .60, .4))
                           if not np.allclose(x, init, atol=.001, rtol=0))
    best_score, best_params = -math.inf, None
    for floor in (0., .18):
        for ladder in (0., 1.):
            for sx, sy, kap in representatives[:4]:
                initial = dict(pert_floor=floor, use_ladder=ladder, sigma_x0=sx, sigma_y0=sy, kappa0=kap)
                p = qi.quantize_params(dict(dynamics, **initial))
                merit, errors = selection.evaluate(p)
                grid.append(dict(initial=initial, score=merit, errors=errors))
                if merit > best_score:
                    best_score, best_params, best_init = merit, p, initial
    won = best_score > frozen_score
    row = dict(key=key, steps=steps, batch=b, warm_start=source, warm_scores=warm_scores,
               checks=evaluated, best_step=step, grid=grid, best_initial=best_init,
               frozen_score=frozen_score, frozen_errors=frozen_errors, candidate_score=best_score,
               selected_score=max(best_score, frozen_score), won=won, seconds=time.perf_counter()-started,
               snrs=[c[4] for c in cases], panel_four_cycles=[c[3] for c in cases],
               train_four_cycles=[c[3] for c in bank])
    return (best_params if won else base), row


def train(builder):
    started = time.perf_counter()
    device = torch.device('cuda')
    print(f'Task 11 v8 | {torch.cuda.get_device_name(device)}', flush=True)
    bases = frozen_v7()
    state = dict(seconds=0., configs=[], rows=[])
    if PROGRESS.exists():
        state = qi.loads_params(PROGRESS.read_text(encoding='utf-8'))
    configs, rows = state['configs'], state['rows']
    seen = {tuple(r['key']): qi.normalize_config(c) for c, r in zip(configs, rows, strict=True)}
    assert list(seen) == list(qi.CONFIG_KEYS[:len(rows)])
    prefix = len(rows)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(prepare, prefix, qi.CONFIG_KEYS[prefix], builder) if prefix < len(qi.CONFIG_KEYS) else None
        for index in range(prefix, len(qi.CONFIG_KEYS)):
            key = qi.CONFIG_KEYS[index]
            print('START', index+1, key, flush=True)
            prepared = future.result()
            if index+1 < len(qi.CONFIG_KEYS):
                future = pool.submit(prepare, index+1, qi.CONFIG_KEYS[index+1], builder)
            n, k, band, half = key
            li = qi.LENGTHS.index(n)
            prev_n = qi.LENGTHS[li-1] if li else n
            prev_k = round(prev_n * (k / n))
            params, row = fit(index, key, prepared, bases[key[:3]], seen.get((prev_n, prev_k, band, half)), device)
            seen[key] = params
            configs.append(dict(N=n, K=k, R=k/n, band=band, snr_band=half, params=params))
            rows.append(row)
            elapsed = state['seconds'] + time.perf_counter()-started
            write_json(PROGRESS, dict(seconds=elapsed, configs=configs, rows=rows))
            print(f"DONE {index+1}/64 {key} {'v8' if row['won'] else 'v7-f16'} "
                  f"{row['frozen_score']:.5f}->{row['selected_score']:.5f} bucket={row['seconds']:.1f}s total={elapsed:.1f}s", flush=True)
    write_json(WEIGHTS / 'task11_training.json', dict(seconds=state['seconds'] + time.perf_counter()-started,
               train_seed=TRAIN_SEED, select_seed=SELECT_SEED, train_topologies=TOPOLOGIES,
               train_irregular=IRREGULAR, panel_size=B_PANEL, configs=rows))
    write_json(WEIGHTS / 'params.json', dict(zip(qi.SCHEMA_FIELDS, qi.SCHEMA, strict=True), configs=configs))


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        train(LowFour(directory))

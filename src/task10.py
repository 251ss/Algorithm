"""Task 10 v7: train pure-node curvature schedules and select on independent synthetic H."""
from __future__ import annotations

import ctypes
import math
import pathlib
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

import qaia_infer as qi
import qaia_models as qm
import synth_data as sd
from task7 import warm_v4
from train_full import clip_grad_norm_graph_safe, score

ROOT = pathlib.Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / 'weights'
TRAIN_SEED, SELECT_SEED, HOLDOUT_SEED, ALIGN_SEED = 1020263000, 1020261128, 1020261129, 1020261130
BATCH = {648: 64, 1296: 48, 1944: 32, 3888: 20}
B_PANEL, TOPOLOGIES, IRREGULAR = 200, 96, 10
CHECKPOINTS = (150, 300, 500, 750)
GRID = ((.10, .03, .4), (.25, .10, .4), (.55, .18, .4), (.55, .18, .8),
        (.9, .35, .4), (.9, .60, .8), (1.6, .60, .4), (1.6, .60, .8),
        (1.6, .35, .4), (1.6, .35, .8), (.9, .60, .4), (.9, .35, .8))
V5_MAP = dict(zip(qi.BANDS[0], ('low', 'mid', 'high', 'high'), strict=True))


def frozen_v5():
    doc = qi.loads_params((WEIGHTS / 'params_v5.json').read_text(encoding='utf-8'))
    assert tuple(doc.get(name) for name in qi.SCHEMA_FIELDS) == (5, *qi.SCHEMA[1:])
    bank = {(c['N'], c['K'], c['band']): c['params'] for c in doc['configs']}
    assert len(bank) == 28
    out = {}
    zeros = np.zeros((50, 2), dtype=np.float32)
    for key in qi.CONFIG_KEYS:
        n, k, band = key
        old = V5_MAP[band] if 2*k == n else dict(zip(qi.BANDS[1], ('low', 'mid', 'high')))[band] if 3*k == 2*n else 'all'
        # Preserve the on-disk binary32 values, without an inverse/forward transform.
        out[key] = qi.normalize_config({'params': dict(bank[n, k, old], c_curv=zeros, c_pre=zeros,
                                                        gamma_ema=zeros + .5, use_ladder=0.)})
    return out


class LowFour:
    def __init__(self, directory):
        path = pathlib.Path(directory) / 'low_four.dll'
        subprocess.run(['rustc', '--edition=2024', '-O', '--crate-type', 'cdylib', '--emit=link',
                        '-A', 'linker_messages', ROOT / 'src/low_four.rs', '-o', path], check=True)
        self.build = ctypes.CDLL(str(path)).qaia_low_four
        self.build.argtypes = [ctypes.c_size_t] * 4 + [ctypes.c_uint64, ctypes.POINTER(ctypes.c_int32)]
        self.build.restype = ctypes.c_int32

    def __call__(self, m, k, degree, row_weight, rng):
        packed = np.empty((m, row_weight), dtype=np.int32)
        cycles = self.build(m, k, degree, row_weight, int(rng.bit_generator.random_raw()),
                            packed.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
        if cycles < 0:
            raise RuntimeError(f'low-four builder exhausted retries: {(m, k, degree, row_weight)}')
        return packed, cycles


def topology(key, rng, builder, irregular):
    n, k, band = key
    m = n - k
    rw = int(band[2:])
    degree = (rw - 1)*m//k
    if irregular:
        # A one-socket transfer in disjoint row/column pairs preserves the target mean.
        row_deg = np.full(m, rw-1, dtype=np.int64)
        col_deg = np.full(k, degree, dtype=np.int64)
        for profile in ((row_deg, col_deg) if degree > 2 else (row_deg,)):
            pairs = rng.permutation(len(profile))[:2*(len(profile)//8)].reshape(-1, 2)
            profile[pairs[:, 0]] -= 1
            profile[pairs[:, 1]] += 1
        _, rows = sd.generate_sparse_p(m, k, row_deg, col_deg, rng)
        cycles = None
    else:
        rows, cycles = builder(m, k, degree, rw-1, rng)
        row_deg = np.full(m, rw-1, dtype=np.int64)
        col_deg = np.full(k, degree, dtype=np.int64)
    # Full H=[P|I], with the parity node last in each sorted row.
    weights = row_deg + 1
    packed = np.full((m, rw + 1), n, dtype=np.int64)
    packed[np.arange(rw+1) < row_deg[:, None]] = np.concatenate(rows)
    packed[np.arange(m), row_deg] = np.arange(k, n)
    return packed, weights, np.concatenate((col_deg, np.ones(m, dtype=np.int64))), cycles


def bank_cpu(key, index, builder):
    rng = np.random.default_rng(np.random.SeedSequence([TRAIN_SEED, index]))
    cases = [topology(key, rng, builder, i >= TOPOLOGIES - IRREGULAR) for i in range(TOPOLOGIES)]
    grid, rw, deg, cycles = zip(*cases, strict=True)
    return (np.stack(grid), np.stack(rw), np.stack(deg)), sum(c for c in cycles if c is not None)


def panel(key, index, seed, regular, irregular, b, builder):
    n, k, _ = key
    lo, hi = sd.SNR_RANGES[k/n]
    for i, value in enumerate([*np.linspace(lo, hi, regular), *([hi-.75] if irregular else [])]):
        graph_rng, word_rng = [np.random.default_rng(s) for s in
                               np.random.SeedSequence([seed, index, i]).spawn(2)]
        idx, rw, deg, cycles = topology(key, graph_rng, builder, i >= regular)
        info = word_rng.integers(0, 2, size=(b, k), dtype=np.uint8)
        parity = (np.pad(info, ((0, 0), (0, n-k+1)))[:, np.where(idx < k, idx, n)].sum(-1) & 1).astype(np.uint8)
        truth = np.concatenate((info, parity), axis=1)
        snr = float(np.float32(value))
        llr = sd.modulate_awgn_llr_16qam(truth, snr, word_rng).astype(np.float32)
        yield idx, rw, deg, cycles, snr, llr, truth


def tensor_graph(n, idx, rw, deg):
    m, width = idx.shape
    return qm.SparseParityGraph(n, m, width, idx, idx.flatten(), rw, deg, (deg > 1).long())


class SelectionPanel:
    def __init__(self, key, cases, device, base):
        self.k = key[1]
        n = key[0]
        first = cases[0]
        self.idx = torch.empty_like(torch.as_tensor(first[0], device=device))
        self.rw = torch.empty(len(first[1]), device=device)
        self.deg = torch.empty(n, device=device)
        self.llr = torch.empty_like(torch.as_tensor(first[-2], device=device))
        self.truth = torch.empty_like(torch.as_tensor(first[-1][:, :self.k], device=device))
        self.snr = torch.zeros((), device=device)
        self.noise = qm.xorshift64_noise(B_PANEL, 6, n, device=device)
        self.active_noise = tuple(v.clone() for v in self.noise)
        ladder = torch.tensor(qm.LADDER, device=device)[None, :, None]
        self.ladder = tuple(v * ladder for v in self.noise)
        self.p = qi._tensor_params(base, device)
        self.cases = [tuple(torch.as_tensor(v, device=device) for v in (idx, rw, deg, snr, llr, truth[:, :self.k]))
                      for idx, rw, deg, _, snr, llr, truth in cases]
        self.load(self.cases[0])

        def infer():
            graph = tensor_graph(n, self.idx, self.rw, self.deg)
            bits = qi.decode_tensors(self.llr, graph, self.p, S=6, snr=self.snr, noise=self.active_noise)
            return (bits[:, :self.k] != self.truth).sum()

        infer()
        self.cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.cg):
            self.errors = infer()

    def load(self, case):
        for dst, src in zip((self.idx, self.rw, self.deg, self.snr, self.llr, self.truth), case, strict=True):
            dst.copy_(src)

    def evaluate(self, p):
        for name, dst in self.p.items():
            dst.copy_(torch.as_tensor(p[name], device=dst.device))
        for dst, src in zip(self.active_noise, self.ladder if p['use_ladder'] > .5 else self.noise, strict=True):
            dst.copy_(src)
        counts = []
        for case in self.cases:
            self.load(case)
            self.cg.replay()
            counts.append(self.errors.clone())
        errors = torch.stack(counts).tolist()
        return sum(score(e/(B_PANEL*self.k)) for e in errors), errors


def fit(key, index, device, cpu_bank, base, cases):
    n, k, _ = key
    b, rate = BATCH[n], k/n
    started = time.perf_counter()
    torch.cuda.manual_seed(TRAIN_SEED + index)
    model = warm_v4(base, device).train()
    row_idx, row_w, col_deg = (torch.as_tensor(v, dtype=dtype, device=device)
                               for v, dtype in zip(cpu_bank, (torch.long, torch.float32, torch.float32), strict=True))
    levels = torch.as_tensor(sd._PAM4_LEVELS, dtype=torch.float32, device=device)
    groups = tuple(torch.as_tensor(getattr(sd, f'_PAM4_B{j}_{sign}'), device=device)
                   for j in range(2) for sign in ('ZERO', 'ONE'))
    lr0, lr1 = .0015, .006
    lr = torch.tensor(lr0, device=device)
    lr_curv = torch.tensor(lr1, device=device)
    special = {'c_curv', 'c_pre_raw', 'gamma_ema_raw'}
    optimizer = torch.optim.AdamW([
        {'params': [p for name, p in model.named_parameters() if name not in special], 'lr': lr},
        {'params': [p for name, p in model.named_parameters() if name in special], 'lr': lr_curv},
    ], capturable=True, fused=True, weight_decay=1e-4)
    weights = torch.linspace(.2, 1., 25, device=device)
    weights[-1] += 1.0
    weights /= weights.sum()
    lo, hi = sd.SNR_RANGES[rate]

    def update():
        optimizer.zero_grad(set_to_none=False)
        pick = torch.randint(TOPOLOGIES, (1,), device=device)
        idx, rw, deg = (v.index_select(0, pick).squeeze(0) for v in (row_idx, row_w, col_deg))
        graph = tensor_graph(n, idx, rw, deg)
        info = torch.randint(2, (b, k), device=device)
        parity = F.pad(info, (0, n-k+1))[:, torch.where(idx < k, idx, n)].sum(-1) & 1
        code = torch.cat((info, parity), dim=1).reshape(b, n//4, 2, 2)
        symbols = levels[(code[..., 0] << 1) | code[..., 1]]
        snr = lo + (hi - lo) * torch.rand((), device=device)
        var = .5 * torch.exp((-math.log(10.) / 10.) * snr)
        received = symbols + torch.randn_like(symbols) * torch.sqrt(var)
        metric = (received[..., None] - levels).square() * (-.5 / var)
        llr = torch.stack(tuple(torch.logsumexp(metric.index_select(-1, groups[2*j]), -1) -
                                torch.logsumexp(metric.index_select(-1, groups[2*j+1]), -1)
                                for j in range(2)), dim=-1).reshape(b, n)
        delta = ((snr - qm.snr_reference(rate)) * .5).clamp(-2., 2.)
        traj, _ = model(llr, graph, S=1, return_traj=True, delta_snr=delta)
        margin = traj[..., :k] * (1.-2.*info)[None]
        soft_ber = torch.sigmoid(-12. * margin).mean(dim=(1, 2))
        bce = F.softplus(-4. * margin).mean(dim=(1, 2))
        loss = (weights * (torch.log(1.e-7 + soft_ber) + .15 * bce)).sum()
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

    # Capture the panel once. Device inputs and schedule are overwritten between replays.
    selection = SelectionPanel(key, cases, device, base)
    frozen_score, frozen_errors = selection.evaluate(base)
    best = None
    checks = []
    for step in range(2, CHECKPOINTS[-1]+1):
        factor = .5 * (1. + math.cos(math.pi * (step-1)/CHECKPOINTS[-1]))
        lr.fill_(lr0 * factor)
        lr_curv.fill_(lr1 * factor)
        cg.replay()
        if step in CHECKPOINTS:
            p = qi.params_from_model(model)
            p.update({name: base[name] for name in ('sigma_x0', 'sigma_y0', 'kappa0')})
            merit, errors = selection.evaluate(p)
            checks.append({'step': step, 'score': merit, 'errors': errors, 'loss': loss.item()})
            if best is None or merit > best[0]:
                best = merit, p, step
            print(f'CHECK {key} {step} {merit:.5f} v5={frozen_score:.5f} elapsed={time.perf_counter()-started:.1f}s', flush=True)

    _, dynamics, step = best
    best_score, best_params, best_initial = -math.inf, None, None
    grid = []
    for ladder in (0., 1.):
        for sx, sy, kap in GRID:
            initial = dict(sigma_x0=np.float32(sx), sigma_y0=np.float32(sy), kappa0=np.float32(kap),
                           use_ladder=np.float32(ladder))
            p = dict(dynamics, **initial)
            merit, errors = selection.evaluate(p)
            grid.append({'initial': [ladder, sx, sy, kap], 'score': merit, 'errors': errors})
            if merit > best_score:
                best_score, best_params, best_initial = merit, p, [ladder, sx, sy, kap]
    won = best_score > frozen_score
    data = dict(key=key, steps=CHECKPOINTS[-1], batch=b, checks=checks, best_step=step, grid=grid,
                best_initial=best_initial, v5_score=frozen_score, v5_errors=frozen_errors,
                candidate_score=best_score, selected_score=max(best_score, frozen_score), won=won,
                seconds=time.perf_counter()-started, cycles=[c[3] for c in cases])
    return best_params if won else base, data


def train(builder):
    started = time.perf_counter()
    device = torch.device('cuda')
    print(f'Task 10 v7 | {torch.cuda.get_device_name(device)}', flush=True)
    base = frozen_v5()
    configs, rows = [], []
    with ThreadPoolExecutor(max_workers=1) as pool:
        def prepare(index, key):
            return bank_cpu(key, index, builder), list(panel(key, index, SELECT_SEED, 7, True, B_PANEL, builder))

        future = pool.submit(prepare, 0, qi.CONFIG_KEYS[0])
        for i, key in enumerate(qi.CONFIG_KEYS):
            (bank, cycles), cases = future.result()
            if i+1 < len(qi.CONFIG_KEYS):
                future = pool.submit(prepare, i+1, qi.CONFIG_KEYS[i+1])
            print('START', i+1, key, 'training cycles', cycles, flush=True)
            params, row = fit(key, i, device, bank, base[key], cases)
            n, k, band = key
            configs.append(dict(N=n, K=k, R=k/n, band=band, params=params))
            rows.append(dict(row, training_four_cycles=cycles))
            print(f"DONE {i+1}/32 {key} {'v7' if row['won'] else 'v5'} "
                  f"{row['v5_score']:.5f}->{row['selected_score']:.5f} bucket={row['seconds']:.1f}s total={time.perf_counter()-started:.1f}s", flush=True)
    receipt = dict(seconds=time.perf_counter()-started, train_seed=TRAIN_SEED, select_seed=SELECT_SEED,
                   train_topologies=TOPOLOGIES, train_irregular=IRREGULAR, panel_size=B_PANEL, configs=rows)
    (WEIGHTS / 'task10_training.json').write_text(qi.dumps_compact(receipt)+'\n', encoding='utf-8')
    doc = dict(zip(qi.SCHEMA_FIELDS, qi.SCHEMA, strict=True), configs=configs)
    (WEIGHTS / 'params.json').write_text(qi.dumps_compact(doc)+'\n', encoding='utf-8')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        builder = LowFour(directory)
        train(builder)

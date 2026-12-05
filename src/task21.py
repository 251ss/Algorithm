"""Task 21 v12: node-state DU-TAP-LQA.

Synthetic training on CUDA, selection on the Rust kernel, and gates against the
frozen v10 archive on the same synthetic inputs. Public data is never read here.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import gc
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

import qaia_infer as qi
import qaia_models as qm
import synth_data as sd
import tap_lqa as tl
from task10 import LowFour, ROOT, WEIGHTS, topology, HOLDOUT_SEED
from task11 import write_json as _write_json


def dumps(value):
    """Make 0-d numpy scalars serializable by the project's compact JSON writer."""
    if isinstance(value, np.ndarray) and value.ndim == 0:
        return value.dtype.type(value)
    if isinstance(value, dict):
        return {k: dumps(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(dumps(v) for v in value)
    return value


def write_json(path, payload):
    _write_json(path, dumps(payload))
from task13 import PanelKernel, key_of
from train_full import clip_grad_norm_graph_safe, score
import eval as ev
from task6 import LEGACY_KEYS, encode_h_llr
from task7 import HOLDOUT_SEED as HIST_SEED
from task7 import panel as historical_panel
from task10 import panel as task10_panel
from test_export_rust import SAMPLE, SAMPLE_ANS
from verify_task6 import run_rust
from verify_task10 import dense_bits, full_h

TOPOLOGIES, IRREGULAR = 48, 12
PILOT = ((1296, 648, 'rw7'), (1296, 648, 'rw8'), (1296, 648, 'rw9'), (1296, 864, 'rw9'))
BATCH = {648: 64, 1296: 48, 1944: 32, 3888: 24}
STEPS = {648: 320, 1296: 260, 1944: 220, 3888: 180}
PILOT_BATCH, COLLECT, SELECT_B = 48, 20, 500   # selection panel: 500 frames per SNR point (at 250 the init search fit noise)
HIGH_BAND_OVERLAP = 0.   # optional extension of the high training band below the midpoint
SNAPSHOT, TRAIN_LR, REPEATS = 100, 5e-3, 2   # a scored snapshot every 100 updates; two topologies per update
PILOT_LR, PILOT_STEPS, PILOT_REPEATS = TRAIN_LR, 2400, REPEATS   # round 3: 2400 updates, two topologies each, best snapshot
PILOT_LOW_START = 1200   # second training of every high bucket, started from the trained low schedule of the same band
PILOT_KBLOCKS = 0   # round 2 locked synchronous Jacobi; round 3 re-checked it with paired seeds
TRAIN_SEED, SELECT_SEED, UNSEEN_SEED = 21261129, 21261130, 21261131
PROGRESS = WEIGHTS / 'task21_progress.json'
PREVIOUS = WEIGHTS / 'task21_pilot_round2_trained.json'   # earlier pilot weights: floor candidates for the gate fields
RUST = ('rustc', '--edition=2024', '--crate-type=cdylib', '-O', '-Dwarnings', '-A', 'dead_code',
        '-A', 'linker_messages')
OFFSETS = tl.LANE_OFFSET


def blocks_of(band: str) -> int:
    return min(8, round(int(band[2:]) - 1))


def p_rows_of(packed: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """P adjacency (rows sorted, padded with K) and full H row weights from the task10 packing."""
    mask = packed < k
    return np.sort(np.where(mask, packed, k), axis=1), mask.sum(axis=1) + 1


class TapPanel:
    """Rust kernel as a cdylib: errors of the selected word and of each trajectory alone.
    trace() dumps the last 20 node states for offline diagnostics (Task 23)."""

    def __init__(self, path):
        source = Path(path) / 'panel.rs'
        consts = (f'\nconst STEP_WORDS:usize={tl.STEP_WORDS};const WORDS:usize={tl.WORDS};'
                  'const LENGTHS:[usize;4]=[648,1296,1944,3888];const RATES:[f64;3]=[0.5,0.6666666666666666,0.75];'
                  'static CONFIGS:[Config;0]=[];\n')
        source.write_text((ROOT / 'src/tap_lqa_decoder.rs').read_text(encoding='utf-8').rstrip() + '\n' + consts,
                          encoding='utf-8')
        dll = source.with_name('tap_panel.dll')
        subprocess.run([*RUST, str(source), '-o', str(dll)], check=True)
        self._lib = ct.CDLL(str(dll))
        self.run = self._lib.tap_panel
        self.run.argtypes = [ct.c_size_t] * 4 + [ct.c_float, ct.c_uint8, ct.c_float] + [ct.c_void_p] * 9
        self.run.restype = None
        self.dll = dll

    @staticmethod
    def raw(p):
        return np.ascontiguousarray(tl.raw_words(p), dtype=np.float32)

    @staticmethod
    def pack(case):
        """Rust panel arguments of one case: (n, k, b, stride, snr, packed rows, llr, truth)."""
        idx, rw, _, _, snr, llr, info = case
        batch, n = llr.shape
        k, m = info.shape[1], n - info.shape[1]
        p_rows, w = p_rows_of(idx, k)
        stride = p_rows.shape[1] + 1
        packed = np.full((m, stride), n, dtype=np.int64)
        for r in range(m):
            row = p_rows[r]
            row = row[row < k]
            packed[r, :len(row)] = row
            packed[r, len(row)] = k + r
        return n, k, batch, stride, snr, packed, np.ascontiguousarray(llr, np.float32), np.ascontiguousarray(info, np.uint8)

    def evaluate(self, cases, high, low, mode, spread, executor):
        """Six-case panel score (max 600) and the per-case error counts of the selected word."""
        high, low = self.raw(high), None if low is None else self.raw(low)

        def case(data):
            n, k, batch, stride, snr, packed, llr, truth = self.pack(data)
            out = np.zeros(8, np.uint32)
            self.run(n, k, batch, stride, snr, mode, spread, packed.ctypes.data, llr.ctypes.data, truth.ctypes.data,
                     high.ctypes.data, None if low is None else low.ctypes.data, out.ctypes.data, None, None, None)
            return out

        counts = np.stack(list(executor.map(case, cases))).T.tolist()
        k, b = cases[0][-1].shape[1], cases[0][-1].shape[0]
        return [(sum(score(e / (b * k)) for e in count), count) for count in counts]

    def trace(self, data, high, low, mode, spread):
        """(STATES, B, 20, K) node states of the last 20 steps, per-case error counts and winners."""
        n, k, batch, stride, snr, packed, llr, truth = self.pack(data)
        out, winners = np.zeros(8, np.uint32), np.zeros(batch, np.uint8)
        states = np.zeros((batch, tl.STATES, tl.HISTORY, k), np.float32)
        high, low = self.raw(high), None if low is None else self.raw(low)
        self.run(n, k, batch, stride, snr, mode, spread, packed.ctypes.data, llr.ctypes.data, truth.ctypes.data,
                 high.ctypes.data, None if low is None else low.ctypes.data, out.ctypes.data, None, winners.ctypes.data,
                 states.ctypes.data)
        return states.transpose(1, 0, 2, 3).copy(), out, winners


def selection_cases(index, key, builder, seed, b=SELECT_B):
    """Six synthetic H per bucket: five SNR points over the bucket range plus its middle."""
    n, k, _, half = key
    geom = key[:3]
    lo, hi = sd.SNR_RANGES[k / n]
    mid = qm.snr_reference(k / n)
    limits = (lo, mid) if half == 'low' else (float(np.nextafter(np.float32(mid), np.float32(np.inf))), hi)
    cases = []
    for i, snr in enumerate([*np.linspace(*limits, 5), sum(limits) * .5]):
        graph_rng, word_rng = (np.random.default_rng(s) for s in np.random.SeedSequence([seed, index, i]).spawn(2))
        idx, rw, deg, cycles = topology(geom, graph_rng, builder, i == 5)
        info = word_rng.integers(0, 2, (b, k), dtype=np.uint8)
        parity = (np.pad(info, ((0, 0), (0, n - k + 1)))[:, np.where(idx < k, idx, n)].sum(-1) & 1).astype(np.uint8)
        word = np.concatenate((info, parity), axis=1)
        snr = float(np.float32(snr))
        llr = sd.modulate_awgn_llr_16qam(word, snr, word_rng).astype(np.float32)
        cases.append((idx, rw, deg, cycles, snr, llr, info))
    return cases


def geometry_bank(geom, k_blocks, index, builder, device):
    """48 topologies with packed plans, P rows, row weights and column degrees on the device."""
    n, k, _ = geom
    rng = np.random.default_rng(np.random.SeedSequence([TRAIN_SEED, index]))
    cases = [topology(geom, rng, builder, i >= TOPOLOGIES - IRREGULAR) for i in range(TOPOLOGIES)]
    idx, rw, deg = (np.stack(v) for v in zip(*(c[:3] for c in cases), strict=True))
    rows, weights = zip(*(p_rows_of(c[0], k) for c in cases), strict=True)
    plans = [tl.build_plan(r, k, k_blocks, 0, fast=False) for r in rows]
    bank, cuts = tl.pack_bank(plans)
    degree = rows[0].shape[1]
    column = np.stack([np.bincount(r[r < k], minlength=k) for r in rows])
    log_d = np.log(np.maximum(column, 1).astype(np.float32))
    as_tensor = lambda x, dtype=torch.int64: torch.as_tensor(np.asarray(x), dtype=dtype, device=device)
    return dict(idx=as_tensor(idx), bank=as_tensor(bank), cuts=cuts, k=k, n=n, m=n - k, degree=degree,
                rowcols=as_tensor(np.stack([r.ravel() for r in rows])),
                w7=as_tensor(np.stack([np.r_[w - 7, 0] for w in weights]), torch.float32),
                log_d=as_tensor(np.stack([np.r_[d, 0.] for d in log_d]), torch.float32),
                cycles=[c[3] for c in cases])


def training_plan(geo, pick):
    """One topology of the bank selected on the device: plan for run_dynamics plus idx for encoding."""
    sel = lambda x: x.index_select(0, pick).squeeze(0)
    flat = sel(geo['bank'])
    plan = dict(k=geo['k'], m1=geo['m'] + 1, degree=geo['degree'], refresh=len(geo['cuts']) > 1,
                rowcols=sel(geo['rowcols']),
                blocks=[{name: flat[cut[name][0] if name == 'mrow4' else cut[name]] for name in tl.BANK_KEYS}
                        for cut in geo['cuts']])
    return sel(geo['idx']), plan, sel(geo['w7']), sel(geo['log_d'])


def stratified_loss(margin, weights, half, k):
    """4 SNR strata, half-bit floor log-BER on the supervised steps, plus a soft-margin term."""
    steps, b, _ = margin.shape
    cw_ber = torch.sigmoid(-4. * margin).mean(dim=-1)
    strat_ber = cw_ber.view(steps, 4, b // 4).mean(dim=2)
    floor = .15 if half == 'high' else .5
    log_ber = torch.log(floor / (b // 4 * k) + strat_ber).mean(dim=1)
    return (weights * (log_ber + .10 * F.softplus(-4. * margin).mean(dim=(1, 2)))).sum()


def make_step(geo, model, half, b, device, steps=None, loss_fn=None):
    """One training sample: random topology, codewords, 16-QAM AWGN, mixed lane roles; returns the loss.

    loss_fn(traj, info, ell, idx, weights, half) replaces the v12 stratified loss (Task 23)."""
    n, k = geo['n'], geo['k']
    rate = k / n
    lo, hi = sd.SNR_RANGES[rate]
    mid = qm.snr_reference(rate)
    # Four SNR strata tile the bucket up to its full upper edge (8.0 / 11.0 / 12.5 dB).
    lo, hi = (lo, mid) if half == 'low' else (mid - HIGH_BAND_OVERLAP, hi)
    levels = torch.as_tensor(sd._PAM4_LEVELS, dtype=torch.float32, device=device)
    groups = tuple(torch.as_tensor(getattr(sd, f'_PAM4_B{j}_{sign}'), device=device)
                   for j in range(2) for sign in ('ZERO', 'ONE'))
    strata = torch.arange(b, device=device, dtype=torch.float32).div(b // 4).floor().view(b, 1, 1)
    supervised = COLLECT if steps is None else min(COLLECT, steps)
    weights = torch.linspace(.2, 1., supervised, device=device)
    weights[-1] += 1.
    weights /= weights.sum()
    info_pos, par_pos = torch.arange(k, device=device), torch.arange(k, n, device=device)
    offsets = torch.as_tensor(OFFSETS, device=device)
    uniform = lambda *shape: torch.rand(shape, device=device) * 2. - 1.

    def forward():
        pick = torch.randint(TOPOLOGIES, (1,), device=device)
        idx, plan, w7, log_d = training_plan(geo, pick)
        info = torch.randint(2, (b, k), device=device)
        parity = F.pad(info, (0, n - k + 1))[:, torch.where(idx < k, idx, n)].sum(-1) & 1
        code = torch.cat((info, parity), dim=1).reshape(b, n // 4, 2, 2)
        symbols = levels[(code[..., 0] << 1) | code[..., 1]]
        snr = lo + (.25 * (hi - lo)) * (strata + torch.rand((b, 1, 1), device=device))
        var = .5 * torch.exp((-math.log(10.) / 10.) * snr)
        received = symbols + torch.randn_like(symbols) * torch.sqrt(var)
        metric = (received[..., None] - levels).square() * (-.5 / var[..., None])
        llr = torch.stack(tuple(torch.logsumexp(metric.index_select(-1, groups[2 * j]), -1)
                                - torch.logsumexp(metric.index_select(-1, groups[2 * j + 1]), -1)
                                for j in range(2)), dim=-1).reshape(b, n)
        snr = snr.reshape(b, 1)
        with torch.no_grad():
            ell = tl.channel_terms(llr, snr)
            rms = (tl.tree_sum(llr * llr) / n + 1e-6).sqrt()[:, None]
            frame = dict(L=llr, ell=[ell[..., i] for i in range(4)], info=info_pos, par=par_pos,
                         Linfo=llr[:, :k], rms=rms)
        p = model.effective()
        lanes = torch.randint(tl.STATES, (b,), device=device)
        bracket = offsets[lanes][:, None]
        sch = tl.schedule(p, ((snr - mid) * .5).clamp(-2., 2.), 1. + bracket, 1. - bracket, w7, log_d, tl.NATIVE,
                          sfc=1. + model.sfc_spread * bracket)
        init = tl.initial_mixed(frame, p, lanes, (uniform(b, k), uniform(b, k)), tl.NATIVE)
        traj = tl.run_dynamics(frame, plan, sch, init, exact=False, collect=COLLECT, steps=steps, checkpoint=True)[1]
        if loss_fn is None:
            return stratified_loss(traj * (1. - 2. * info)[None], weights, half, k)
        return loss_fn(traj, info, ell, idx, weights, half)

    return forward


def train_bucket(geo, params, half, steps, device, lr0=5e-3, log=None, snapshots=0, repeats=1, loss_fn=None, frozen=()):
    """AdamW on the raw layer parameters inside one CUDA graph; returns the trained params.

    With snapshots > 0, the effective parameters are also recorded every `snapshots` updates
    (info['snapshots']: (step, params)), so a bucket that degrades late can keep its best state.
    repeats > 1 averages the loss over that many random topologies per update (a larger batch).
    `frozen` names scalar parameters that stay at their start value."""
    model = tl.warm(params, device).train()
    for name in frozen:
        getattr(model, name).requires_grad_(False)
    forward = make_step(geo, model, half, geo['batch'], device, loss_fn=loss_fn)
    lr = torch.tensor(lr0, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, capturable=True, fused=True, weight_decay=1e-4)

    def update():
        optimizer.zero_grad(set_to_none=False)
        loss = sum(forward() for _ in range(repeats)) / repeats
        loss.backward()
        clip_grad_norm_graph_safe(model.parameters())
        optimizer.step()
        return loss.detach()

    update()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss = update()
    started = time.perf_counter()
    checkpoints = []
    for step in range(2, steps + 1):
        lr.fill_(lr0 * .5 * (1. + math.cos(math.pi * (step - 1) / steps)))
        graph.replay()
        if snapshots and step % snapshots == 0:
            with torch.no_grad():
                e = model.effective()
                current = {name: e[name].detach().cpu().numpy().astype(np.float32).reshape(-1) for name in tl.STEP_FIELDS}
                current.update({name: np.float32(e[name].item()) for name in tl.SCALAR_NAMES})
                current.update(k_blocks=np.float32(model.k_blocks), ensemble_mode=np.float32(model.ensemble_mode),
                               sfc_spread=np.float32(model.sfc_spread))
            checkpoints.append((step, current))
    final = float(loss.item())
    seconds = time.perf_counter() - started
    params = tl.params_from_model(model.eval())
    # Release the graph pool, optimizer state and model before the next bucket.
    del graph, loss, optimizer, model, forward, update
    gc.collect()
    torch.cuda.empty_cache()
    if log:
        log(f'{geo["key"]} {half}: {steps} updates, loss {final:.4f}, {seconds:.1f}s')
    return params, dict(loss=final, seconds=seconds, lr0=lr0, steps=steps, snapshots=checkpoints)


GATE_FIELDS = ('kappa_gate', 'kappa_opp', 'omega', 'tau', 'eta_tr', 'rho_ch')


def upgrade(params):
    """Add the gate fields (zero, no effect) to a parameter set written before they existed."""
    if 'kappa_gate' in params:
        return params
    return dict(params, **{name: np.zeros(tl.STEPS, np.float32) for name in GATE_FIELDS}, theta_q=0.)


def train_select(tap, cases, geo, start, half, steps, device, lr0=TRAIN_LR, repeats=REPEATS, executor=None, floor=None, log=None,
                 loss_fn=None):
    """Train one bucket and keep the state with the highest selection-panel score.

    Late updates can degrade a bucket, so every snapshot and the final state are scored on the
    Rust kernel with the default initialisation; `floor` is an optional earlier parameter set."""
    params, info = train_bucket(geo, start, half, steps, device, lr0=lr0, log=log, snapshots=SNAPSHOT, repeats=repeats,
                                loss_fn=loss_fn)
    scored = []
    for step, state in [*info['snapshots'], (steps, params)]:
        try:
            scored.append((tap.evaluate(cases, with_init(state, dict(INIT_DEFAULT)), None, 0, 1., executor)[0][0], step, state))
        except ValueError:
            continue
    if floor is not None:
        scored.append((tap.evaluate(cases, with_init(floor, dict(INIT_DEFAULT)), None, 0, 1., executor)[0][0], 0, floor))
    merit, step, best = max(scored, key=lambda r: r[0])
    info.update(score=merit, best_step=step, snapshots=[(s, m) for m, s, _ in scored])
    return best, info




# ------------------------------------------------------------------ stage 1: pilot
AXES = ('c0', 'lambda0', 'beta_hi', 'dt', 'mu', 'gamma_tap', 'gamma_deg', 'c_ch')
AXIS_VALUES = dict(c0=(.05, .15, .3), lambda0=(.25, .5, 1.), beta_hi=(.3, .6, 1.2), dt=(.15, .35, .6),
                   mu=(.5, .8, .95), gamma_tap=(0., .5, 2.), gamma_deg=(0., .3, .8), c_ch=(.5, 1., 2.))
ZERO_SHOT = (((3888, 1944, 'rw8'), 6.75), ((3888, 1944, 'rw9'), 7.25))


def shaped_baseline(k_blocks, choice):
    """Hand-set schedule from one value per axis (LLR units: u settles near c_ch*L plus the check sum)."""
    full = lambda v: np.full(tl.STEPS, v, np.float32)
    return tl.baseline(k_blocks=k_blocks, c0=choice['c0'], lambda0=full(choice['lambda0']), dt=full(choice['dt']),
                       mu=full(choice['mu']), gamma_tap=full(choice['gamma_tap']), gamma_deg=full(choice['gamma_deg']),
                       c_ch=full(choice['c_ch']),
                       beta=np.linspace(.5 * choice['beta_hi'], choice['beta_hi'], tl.STEPS).astype(np.float32))


def calibrate(panel, cases, k_blocks, executor, rounds=2):
    """Coordinate-wise sweep of the hand-set baseline on a reduced panel, run on the Rust kernel."""
    mid = {axis: AXIS_VALUES[axis][len(AXIS_VALUES[axis]) // 2] for axis in AXES}
    scores = {}
    for _ in range(rounds):
        for axis in AXES:
            for value in AXIS_VALUES[axis]:
                if (axis, value) not in scores:
                    params = tl.quantize_params(shaped_baseline(k_blocks, mid | {axis: value}))
                    scores[(axis, value)] = panel.evaluate(cases, params, None, 0, 1., executor)[0]
            mid[axis] = max(AXIS_VALUES[axis], key=lambda v: (scores[(axis, v)], -v))
    return tl.quantize_params(shaped_baseline(k_blocks, mid)), mid, {f'{a}:{v}': s for (a, v), s in scores.items()}


def reduced_cases(cases, b=125):
    return [tuple(c[:4]) + (c[4], c[5][:b], c[6][:b]) for c in cases[2:5:2]]


def v10_banks():
    doc = qi.loads_params((WEIGHTS / 'params_v10.json').read_text(encoding='utf-8'))
    return {key_of(c): qi.normalize_config(c) for c in doc['configs']}


def v10_evaluate(v10, banks, key, cases, executor):
    """Frozen v10 with its own selected readout (lane binding and consensus included)."""
    p = banks[key]
    low = banks[key[:3] + ('low',)] if p['ensemble_mode'] == 2. else None
    # The archived kernel normalizes by its own panel size; rescore from its error counts.
    _, counts = v10.evaluate(cases, p, executor, mode=int(p['ensemble_mode']), low=low)[0]
    k, b = cases[0][-1].shape[1], cases[0][-1].shape[0]
    return sum(score(e / (b * k)) for e in counts), counts


def synthetic_case(geom, snr, seed, builder, irregular, b):
    """One synthetic H with B codewords at a fixed SNR (never used for training or selection)."""
    n, k, _ = geom
    graph_rng, word_rng = (np.random.default_rng(s) for s in np.random.SeedSequence([seed]).spawn(2))
    idx, rw, deg, cycles = topology(geom, graph_rng, builder, irregular)
    info = word_rng.integers(0, 2, (b, k), dtype=np.uint8)
    parity = (np.pad(info, ((0, 0), (0, n - k + 1)))[:, np.where(idx < k, idx, n)].sum(-1) & 1).astype(np.uint8)
    word = np.concatenate((info, parity), axis=1)
    snr = float(np.float32(snr))
    llr = sd.modulate_awgn_llr_16qam(word, snr, word_rng).astype(np.float32)
    return idx, rw, deg, cycles, snr, llr, info


def unseen_panel(builder, seed, b=500):
    """Mid/high SNR of the four N=1296 geometries plus the two prespecified N=3888 zero-shot points."""
    panel = []
    for index, geom in enumerate(PILOT):
        n, k, _ = geom
        lo, hi = sd.SNR_RANGES[k / n]
        mid = qm.snr_reference(k / n)
        for j, snr in enumerate((mid - .25, mid + .25, hi - .25)):
            data = synthetic_case(geom, snr, seed + 10 * index + j, builder, j == 1, b)
            panel.append(dict(geom=geom, snr=data[4], route=qi.choose_config(n, k, float(data[1].mean()), data[4]), data=data))
    for index, (geom, snr) in enumerate(ZERO_SHOT):
        data = synthetic_case(geom, snr, seed + 900 + index, builder, False, b)
        panel.append(dict(geom=geom, snr=data[4], route=qi.choose_config(geom[0], geom[0] // 2, float(data[1].mean()), data[4]),
                          data=data, zero_shot=True))
    return panel


def case_score(errors, k, b):
    return score(errors / (b * k))


def pilot(directory):
    started = time.perf_counter()
    device = torch.device('cuda')
    print(f'Task 21 pilot | {torch.cuda.get_device_name(device)}', flush=True)
    builder = LowFour(directory)
    (Path(directory) / 'tap').mkdir()
    (Path(directory) / 'v10').mkdir()
    tap = TapPanel(Path(directory) / 'tap')
    v10 = PanelKernel(Path(directory) / 'v10')
    banks = v10_banks()
    out = {}
    calibration_cache = qi.loads_params(CALIBRATION.read_text(encoding='utf-8')) if CALIBRATION.exists() else {}
    keys = [(*geom, half) for geom in PILOT for half in ('low', 'high')]
    with ThreadPoolExecutor(max_workers=3) as executor:
        # 1. Baseline calibration per bucket on a reduced selection panel.
        prepared, calibration = {}, {}
        for key in keys:
            cases = selection_cases(qi.CONFIG_KEYS.index(key), key, builder, SELECT_SEED)
            k_blocks = blocks_of(key[2])
            cached = calibration_cache.get(str(key))
            params, current = (tl.quantize_params(shaped_baseline(k_blocks, cached)), cached) if cached else calibrate(tap, reduced_cases(cases), k_blocks, executor)[:2]
            calibration_cache[str(key)] = current
            write_json(CALIBRATION, calibration_cache)
            prepared[key] = dict(cases=cases, k_blocks=k_blocks, base=params,
                                 base_score=tap.evaluate(cases, params, None, 0, 1., executor)[0][0],
                                 default_score=tap.evaluate(cases, tl.baseline(k_blocks=k_blocks), None, 0, 1., executor)[0][0])
            calibration[str(key)] = dict(current=current, score=prepared[key]['base_score'], default=prepared[key]['default_score'])
            print(f'CAL {key}: {current} | panel {prepared[key]["base_score"]:.3f} (hand-set {prepared[key]["default_score"]:.3f})',
                  flush=True)
        out['calibration'] = calibration
        # 2. Train: 300 updates per bucket for the conflict-free coloring and for synchronous Jacobi.
        trained = (qi.loads_params(TRAINED.read_text(encoding='utf-8')) if TRAINED.exists() else {})
        # Earlier pilot weights compete with the new snapshots (the gate fields are zero in them).
        earlier = ({name: upgrade(p) for name, p in qi.loads_params(PREVIOUS.read_text(encoding='utf-8')).items()}
                   if PREVIOUS.exists() else {})
        for key in keys:
            for k_blocks in ([prepared[key]['k_blocks'], 0] if PILOT_KBLOCKS is None else [PILOT_KBLOCKS]):
                if f'{key}:{k_blocks}' in trained:
                    continue
                geo = geometry_bank(key[:3], k_blocks, qi.CONFIG_KEYS.index(key), builder, device)
                geo['key'], geo['batch'] = key, PILOT_BATCH
                start = prepared[key]['base'] if k_blocks else tl.baseline(k_blocks=0)
                params, info = train_select(tap, prepared[key]['cases'], geo, start, key[3], PILOT_STEPS, device, lr0=PILOT_LR,
                                            repeats=PILOT_REPEATS, executor=executor, floor=earlier.get(f'{key}:{k_blocks}'), log=print)
                trained[f'{key}:{k_blocks}'] = params
                out.setdefault('training', []).append(dict(key=key, k_blocks=k_blocks, **info))
                write_json(TRAINED, trained)
                print(f"TRAINED {key} k_blocks={k_blocks}: snapshot {info['best_step']} scores {[(s, round(m, 2)) for s, m in info['snapshots']]}", flush=True)
        # 3. Architecture choice on rw8: colored block GS versus synchronous Jacobi (sum over low and high).
        arch, default = {}, None
        for key in keys:
            arch[str(key)] = {str(kb): tap.evaluate(prepared[key]['cases'], trained[f'{key}:{kb}'], None, 0, 1., executor)[0][0]
                                for kb in (prepared[key]['k_blocks'], 0) if f'{key}:{kb}' in trained}
            print(f'ARCH {key}: ' + ', '.join(f'k_blocks={kb}: {s:.3f}' for kb, s in arch[str(key)].items()), flush=True)
        control = (PILOT[1] + ('low',), PILOT[1] + ('high',))
        available = [kb for kb in (blocks_of(PILOT[1][2]), 0) if all(str(kb) in arch[str(k)] for k in control)]
        default = max(available, key=lambda kb: sum(arch[str(k)][str(kb)] for k in control))
        out['architecture'], out['default_k_blocks'] = arch, default
        out['recipe'] = dict(lr0=PILOT_LR, steps=PILOT_STEPS, batch=PILOT_BATCH, repeats=PILOT_REPEATS, k_blocks_trained=PILOT_KBLOCKS)
        print(f'ARCH locked default k_blocks={default} on {PILOT[1]} (sum low+high: '
              + ', '.join(f'k_blocks={kb}: {sum(arch[str(k)][str(kb)] for k in control):.3f}' for kb in available) + ')', flush=True)
        # 3b. High buckets train once more from the trained low schedule of the same band: a fresh
        #     start from the hand-set baseline is unstable for them (few wrong frames, large gradient variance).
        for key in keys:
            if key[3] != 'high' or f'{key}:{default}:low-start' in trained:
                continue
            geo = geometry_bank(key[:3], default, qi.CONFIG_KEYS.index(key), builder, device)
            geo['key'], geo['batch'] = key, PILOT_BATCH
            params, info = train_select(tap, prepared[key]['cases'], geo, trained[f'{key[:3] + ("low",)}:{default}'], key[3],
                                        PILOT_LOW_START, device, lr0=3e-3, repeats=PILOT_REPEATS, executor=executor,
                                        floor=trained[f'{key}:{default}'], log=print)
            trained[f'{key}:{default}'], trained[f'{key}:{default}:low-start'] = params, params
            out['training'].append(dict(key=key, k_blocks=default, low_start=True, **info))
            write_json(TRAINED, trained)
            print(f"LOW-START {key}: snapshot {info['best_step']} score {info['score']:.3f}", flush=True)
        # 4. Selection per bucket: the stage-2 coordinate search of the initial perturbation and
        #    bracket spread over the trained dynamics, including the lane-5 low pairing for high buckets.
        selected, rows = {}, []
        for key in keys:
            cases, k_blocks = prepared[key]['cases'], default
            low = trained[f'{key[:3] + ("low",)}:{k_blocks}']
            win = select_bucket(tap, cases, [trained[f'{key}:{k_blocks}']], low if key[3] == 'high' else None, executor)
            spread, mode, params = win['spread'], win['mode'], win['params']
            counts = tap.evaluate(cases, params, low if mode == 2 else None, mode, spread, executor)[0][1]
            selected[key] = dict(params=params, spread=spread, mode=mode, low=low if mode == 2 else None)
            v10_score, v10_counts = v10_evaluate(v10, banks, key, cases, executor)
            rows.append(dict(key=key, score=win['score'], spread=spread, mode=mode, init=win['init'], counts=counts,
                             calibrated=prepared[key]['base_score'], v10=v10_score, v10_counts=v10_counts))
            print(f'SELECT {key}: v12 {win["score"]:.3f} (spread {spread}, mode {mode}, init {win["init"]}) | '
                  f'calibrated {prepared[key]["base_score"]:.3f} | v10 {v10_score:.3f}', flush=True)
        out['selection'] = rows
        # 5. Unseen B=500 panel against frozen v10 on identical inputs.
        unseen = []
        for i, case in enumerate(unseen_panel(builder, UNSEEN_SEED)):
            route = tuple(case['route'])
            k = route[1]
            # The N=3888 points run the N=1296 schedules of the same band: zero-shot transfer.
            source = ((1296, 648, route[2], route[3]) if route[0] == 3888 else route)
            pick = selected[source]
            v12_errors = tap.evaluate([case['data']], pick['params'], pick['low'], pick['mode'], pick['spread'], executor)[0][1][0]
            v10_score, v10_errors = v10_evaluate(v10, banks, route, [case['data']], executor)
            v10_errors = v10_errors[0]
            v12_score = case_score(v12_errors, k, 500)
            unseen.append(dict(geom=case['geom'], snr=case['snr'], route=route, zero_shot=bool(case.get('zero_shot')),
                               v12=v12_score, v10=v10_score, delta=v12_score - v10_score, v12_errors=v12_errors, v10_errors=v10_errors))
            print(f'UNSEEN {i + 1} {case["geom"]} {case["snr"]:.2f} dB -> {route}: v12 {v12_score:.3f} v10 {v10_score:.3f} '
                  f'delta {v12_score - v10_score:+.3f}', flush=True)
        out['unseen'] = unseen
    deltas = [r['delta'] for r in unseen]
    zero = [r['delta'] for r in unseen if r['zero_shot']]
    out['gate'] = dict(mean_delta=float(np.mean(deltas)), zero_shot=[float(d) for d in zero],
                       passed=bool(np.mean(deltas) >= 1.5 and all(d > 0 for d in zero)))
    out['seconds'] = time.perf_counter() - started
    return out


# ------------------------------------------------------------------ stage 2: all 64 buckets
# Strongly perturbed lanes carry most of the gain over v10, so the position noise reaches far.
INIT_AXES = dict(sigma_u0=(.15, .3, .45, .6, .9, 1.2, 1.6, 2.2, 3.), sigma_v0=(0., .03, .05, .1, .15, .3),
                 kappa0=(.15, .25, .4, .5, .8, 1.2, 1.6), spread=(0., .5, 1., 1.5, 2.))
INIT_DEFAULT = dict(sigma_u0=.3, sigma_v0=.1, kappa0=.4, spread=1.)
HAND_SET = dict(c0=.05, lambda0=1., beta_hi=.6, dt=.15, mu=.8, gamma_tap=.5, gamma_deg=0., c_ch=1.)


def chain_keys():
    """The 64 buckets as 16 warm-start chains: (R, band, snr_band) fixed, code length ascending."""
    keys = [(n, round(n * rate), band, half) for rate, bands in zip(qi.RATES, qi.BANDS, strict=True)
            for band in bands for half in ('low', 'high') for n in tl.LENGTHS]
    assert set(keys) == set(qi.CONFIG_KEYS) and len(keys) == 64
    return keys


def variants_of(key):
    """Block counts to train: the conflict-free coloring, plus synchronous Jacobi when d_info = 2."""
    n, k, band, _ = key
    colored = blocks_of(band)
    jacobi = round((int(band[2:]) - 1) * (n - k) / k) == 2
    return [colored, 0] if jacobi else [colored]


def with_init(params, choice):
    return tl.quantize_params(dict(params, sigma_u0=np.float32(choice['sigma_u0']), sigma_v0=np.float32(choice['sigma_v0']),
                                   kappa0=np.float32(choice['kappa0']),
                                   sfc_spread=np.float32(choice.get('sfc_spread', params['sfc_spread']))))


def select_bucket(tap, cases, dynamics, low, executor):
    """Coordinate-wise search of the initial perturbation, bracket spread and lane-5 pairing.

    dynamics: trained parameter sets (the block count is read from each); low: the paired low
    schedule for lane 5 (or None). Every trial is scored on the Rust kernel over the whole
    selection panel, so a warm start that beats the trained sets is kept (the floor)."""
    best = None
    for params in dynamics:
        k_blocks = int(params['k_blocks'])
        for mode in ((0, 2) if low is not None else (0,)):
            choice, cache = dict(INIT_DEFAULT), {}

            def value(current):
                key = tuple(sorted(current.items()))
                if key not in cache:
                    cache[key] = tap.evaluate(cases, with_init(params, current), low, mode, current['spread'], executor)[0][0]
                return cache[key]

            current = value(choice)
            for axis, values in INIT_AXES.items():
                for v in values:
                    trial = choice | {axis: v}
                    merit = value(trial)
                    if merit > current:
                        choice, current = trial, merit
            row = dict(score=current, k_blocks=k_blocks, mode=mode, init=dict(choice), spread=choice['spread'],
                       params=with_init(params, choice), low=low)
            best = row if best is None or row['score'] > best['score'] else best
    return best


def bucket_job(tap, v10, banks, key, cases, dynamics, low, warm, training, executor):
    """Selection on the Rust kernel: init search over the trained and warm sets, frozen v10."""
    row = select_bucket(tap, cases, [*dynamics.values(), *(p for _, p in warm.values())], low, executor)
    row['floors'] = {name: tap.evaluate(cases, with_init(p, INIT_DEFAULT), None, 0, 1., executor)[0][0]
                     for name, (_, p) in warm.items()}
    row['floor'] = max(row['floors'].values())
    row['v10'], row['v10_counts'] = v10_evaluate(v10, banks, key, cases, executor)
    row['gain'] = row['score'] - row['v10']
    row['counts'] = tap.evaluate(cases, row['params'], row['low'], row['mode'], row['spread'], executor)[0][1]
    row.update(key=key, training=training)
    return row


def encode_bank(bank):
    return {':'.join(map(str, key)): {str(kb): p for kb, p in variants.items()} for key, variants in bank.items()}


def decode_bank(doc):
    return {tuple(int(x) for x in key.split(':')): {int(kb): p for kb, p in variants.items()}
            for key, variants in doc.items()}


def config_of(key, row):
    n, k, band, half = key
    return dict(N=n, K=k, R=k / n, band=band, snr_band=half, params=row['params'])


def full(directory):
    started = time.perf_counter()
    device = torch.device('cuda')
    print(f'Task 21 full | {torch.cuda.get_device_name(device)}', flush=True)
    builder = LowFour(directory)
    (Path(directory) / 'tap').mkdir()
    (Path(directory) / 'v10').mkdir()
    tap = TapPanel(Path(directory) / 'tap')
    v10 = PanelKernel(Path(directory) / 'v10')
    banks = v10_banks()
    state = (qi.loads_params(PROGRESS.read_text(encoding='utf-8')) if PROGRESS.exists()
             else dict(seconds=0., trained={}, rows={}, seconds_by_bucket={}))
    trained = decode_bank(state['trained'])
    rows = {tuple(r['key']): r for r in state['rows'].values()}
    seconds = state['seconds']
    executor = ThreadPoolExecutor(max_workers=3)
    selector = ThreadPoolExecutor(max_workers=1)
    in_flight = None

    def save():
        write_json(PROGRESS, dict(seconds=seconds + time.perf_counter() - started, trained=encode_bank(trained),
                                  rows={':'.join(map(str, k)): v for k, v in rows.items()},
                                  seconds_by_bucket=state['seconds_by_bucket']))

    def collect():
        nonlocal in_flight
        if in_flight is None:
            return
        key, future = in_flight
        rows[key] = future.result()
        in_flight = None
        row = rows[key]
        print(f"SELECT {key}: k_blocks={row['k_blocks']} mode={row['mode']} spread={row['spread']} init={row['init']} | "
              f"v12 {row['score']:.3f} | floor {row['floor']:.3f} | v10 {row['v10']:.3f} | gain {row['gain']:+.3f}", flush=True)
        save()

    for key in chain_keys():
        if key in rows:
            continue
        collect()
        n, k, band, half = key
        index = qi.CONFIG_KEYS.index(key)
        cases = selection_cases(index, key, builder, SELECT_SEED)
        variants = variants_of(key)
        bucket_start = time.perf_counter()
        # Warm starts: previous length, same-low, and the hand-set baseline (calibrated at N=648).
        warm = {}
        i = tl.LENGTHS.index(n)
        if i:
            for kb, p in trained.get((tl.LENGTHS[i - 1], round(tl.LENGTHS[i - 1] * k / n), band, half), {}).items():
                warm[f'previous-length:{kb}'] = (kb, p)
        if half == 'high':
            for kb, p in trained.get((n, k, band, 'low'), {}).items():
                warm[f'same-low:{kb}'] = (kb, p)
        if key not in trained:
            for kb in variants:
                if n == 648:
                    warm[f'calibrated:{kb}'] = (kb, calibrate(tap, reduced_cases(cases), kb, executor, rounds=1)[0])
                else:
                    warm[f'calibrated:{kb}'] = (kb, tl.quantize_params(shaped_baseline(kb, HAND_SET)))
            assessed = {name: tap.evaluate(cases, with_init(p, INIT_DEFAULT), None, 0, 1., executor)[0][0]
                        for name, (_, p) in warm.items()}
            dynamics, training = {}, []
            for kb in variants:
                source = max((name for name in warm if warm[name][0] == kb), key=lambda name: assessed[name])
                geo = geometry_bank(key[:3], kb, index, builder, device)
                geo['key'], geo['batch'] = key, BATCH[n]
                dynamics[kb], info = train_select(tap, cases, geo, warm[source][1], half, STEPS[n], device, executor=executor,
                                                  floor=warm[source][1], log=print)
                info.update(k_blocks=kb, warm_start=source, warm_score=assessed[source])
                training.append(info)
                print(f"TRAINED {key} k_blocks={kb} from {source} ({assessed[source]:.3f}) loss {info['loss']:.4f} "
                      f"snapshot {info['best_step']} {info['score']:.3f}", flush=True)
            trained[key] = dynamics
            state['seconds_by_bucket'][':'.join(map(str, key))] = time.perf_counter() - bucket_start
            save()
        else:
            training = []
        # The selection panel runs on the CPU while the GPU trains the next bucket.
        low_row = rows.get((n, k, band, 'low')) if half == 'high' else None
        in_flight = (key, selector.submit(bucket_job, tap, v10, banks, key, cases, trained[key],
                                           low_row['params'] if low_row else None, warm, training, executor))
    collect()
    executor.shutdown()
    selector.shutdown()
    configs = [config_of(key, rows[key]) for key in qi.CONFIG_KEYS if key in rows]
    if len(configs) == 64:
        (WEIGHTS / 'params_v12.json').write_text(tl.document(configs), encoding='utf-8')
    gains = np.array([r['gain'] for r in rows.values()])
    print(f'FULL {len(rows)}/64 buckets | gain vs v10 on selection panels: mean {gains.mean():+.3f}, '
          f'min {gains.min():+.3f}, positive {int((gains > 0).sum())}/{len(gains)} | '
          f'{(seconds + time.perf_counter() - started) / 60:.1f} min', flush=True)
    return state


# ------------------------------------------------------------------ stage 3: export and one-shot acceptance
SUB = ROOT / 'submission'
PARAMS_V12 = WEIGHTS / 'params_v12.json'
ACCEPTANCE = WEIGHTS / 'task21_acceptance.json'
PUBLIC = WEIGHTS / 'task21_public37.json'
CALIBRATION = WEIGHTS / 'task21_pilot_calibration.json'
TRAINED = WEIGHTS / 'task21_pilot_trained.json'
RUST_FLAGS = ('--edition=2024', '-O', '-Dwarnings')


def export():
    source = tl.render(PARAMS_V12)
    if len(source) >= 524_288:
        raise ValueError(f'generated source exceeds the submission limit: {len(source)} bytes')
    (SUB / 'main_v12.rs').write_bytes(source)
    return len(source)


def compile_all(directory):
    """Export v12, then build the frozen v10 archive and v12 with the submission flags."""
    size = export()
    exes = {}
    for version in ('v10', 'v12'):
        exe = Path(directory) / f'{version}.exe'
        subprocess.run(['rustc', *RUST_FLAGS, str(SUB / f'main_{version}.rs'), '-o', str(exe)], check=True)
        exes[version] = exe
    return size, exes


def raw_input(n, k, snr, h, llr):
    """Header, H, LLR and the dense generator G=[I|P^T] of a systematic code."""
    g = np.concatenate((np.eye(k, dtype=np.uint8), h[:, :k].T), axis=1)
    return encode_h_llr(n, k, snr, h, llr) + dense_bits(g)


def compare(raw, n, k, truth, exes):
    values = {}
    for version, exe in exes.items():
        bits, seconds = ev.run_decoder_cmd(str(exe), raw, len(truth), n)
        _, merit, errors = ev.compute_ber_and_score(bits, truth, k)
        values[version] = dict(errors=errors, score=merit, seconds=seconds)
    return values


def alignment(builder, exes):
    """Sample 1 from the statement and the largest case: Rust versus the Python reference, bit for bit."""
    rows = []
    sample = SAMPLE
    result, seconds, peak = run_rust(exes['v12'], sample)
    assert result.strip() == SAMPLE_ANS, result
    cpu = subprocess.run([sys.executable, tl.__file__, '--main', str(PARAMS_V12)], input=SAMPLE, capture_output=True,
                         check=True, cwd=tl.__file__.rsplit(os.sep, 1)[0])
    assert cpu.stdout.strip() == SAMPLE_ANS
    rows.append(dict(name='Sample 1', bits=len(result.split()), mismatches=0, rust_seconds=seconds, rust_peak_bytes=peak,
                     route=[14, 7, 'rw7', False], mode=0, python_seconds=0.))
    key = (3888, 1944, 'rw9', 'high')
    n, k = key[:2]
    rng = np.random.default_rng(UNSEEN_SEED)
    idx, rw, _, _ = topology(key[:3], rng, builder, False)
    h = full_h(n, idx)
    snr = 7.25
    assert qi.choose_config(n, k, float(rw.mean()), snr) == key
    info = rng.integers(0, 2, size=(500, k), dtype=np.uint8)
    words = np.concatenate((info, (info[:, idx[:, :8]].sum(-1) & 1).astype(np.uint8)), axis=1)
    llr = sd.modulate_awgn_llr_16qam(words, snr, rng).astype(np.float32)
    raw = raw_input(n, k, snr, h, llr)
    result, seconds, peak = run_rust(exes['v12'], raw)
    start = time.perf_counter()
    cpu = subprocess.run([sys.executable, tl.__file__, '--main', str(PARAMS_V12)], input=raw, capture_output=True,
                         check=True, cwd=tl.__file__.rsplit(os.sep, 1)[0], timeout=3600)
    python_seconds = time.perf_counter() - start
    mismatches = sum(a != b for a, b in zip(result.split(), cpu.stdout.split(), strict=True))
    bits = np.fromstring(result.decode(), dtype=np.uint8, sep=' ').reshape(500, n)
    unsat = int(((bits[:, :k].astype(np.int64) @ h[:, :k].T.astype(np.int64)) % 2 != bits[:, k:]).sum())
    rows.append(dict(name='largest 3888/1944/B=500', route=list(key), bits=500 * n, mismatches=mismatches,
                     rust_seconds=seconds, rust_peak_bytes=peak, python_seconds=python_seconds, unsat=unsat))
    return rows


def holdouts(builder, exes):
    """The 240 synthetic holdout cases of Task 13 (128 regular low-four, 112 historical), both decoders."""
    regular, history = [], []
    for i, key in enumerate(qi.BASE_CONFIG_KEYS):
        n, k, _ = key
        for j, (idx, rw, deg, cycles, snr, llr, truth) in enumerate(task10_panel(key, i, HOLDOUT_SEED, 4, False, 200, builder), 1):
            raw = raw_input(n, k, snr, full_h(n, idx), llr)
            regular.append(dict(key=list(key), case=j, snr=snr, **compare(raw, n, k, truth, exes)))
    for key in LEGACY_KEYS:
        n, k, _ = key
        for j, data in enumerate(historical_panel(key, HIST_SEED), 1):
            raw = raw_input(n, k, data['snr'], data['H'], data['llr'])
            history.append(dict(key=list(key), case=j, snr=data['snr'], **compare(raw, n, k, data['codewords'], exes)))
    return regular, history


def zero_error(builder, exes):
    """Top SNR edge of every geometry at B=500: how many cases decode without error."""
    rows = []
    for i, key in enumerate(qi.BASE_CONFIG_KEYS):
        n, k, band = key
        snr = sd.SNR_RANGES[k / n][1]
        idx, rw, deg, cycles, snr, llr, info = synthetic_case(key[:3], snr, UNSEEN_SEED + 7 + i, builder, False, 500)
        # synthetic_case returns information bits only; the scorer compares complete codewords.
        parity = (np.pad(info, ((0, 0), (0, n - k + 1)))[:, np.where(idx < k, idx, n)].sum(-1) & 1).astype(np.uint8)
        truth = np.concatenate((info, parity), axis=1)
        raw = raw_input(n, k, snr, full_h(n, idx), llr)
        rows.append(dict(key=list(key), snr=snr, band=band, **compare(raw, n, k, truth, exes)))
    return rows


def public_once(exes):
    """One read-only pass over public37 after the weights are frozen."""
    if PUBLIC.exists():
        raise FileExistsError(f'public37 result already exists: {PUBLIC}')
    rows = []
    for name, raw, parsed, truth in ev.iter_public37():
        n, k, b = parsed[:3]
        rows.append(dict(name=name, n=n, k=k, b=b, snr=parsed[3], **compare(raw, n, k, truth, exes)))
        print(f'PUBLIC {name}: v12 {rows[-1]["v12"]["score"]:.3f} v10 {rows[-1]["v10"]["score"]:.3f} '
              f'(errors {rows[-1]["v12"]["errors"]} vs {rows[-1]["v10"]["errors"]})', flush=True)
    assert len(rows) == 37
    return rows


def totals(rows):
    return {v: sum(r[v]['score'] for r in rows) for v in ('v10', 'v12')}


def grouped(rows, field):
    return {str(value): totals([r for r in rows if r[field] == value]) for value in sorted({r[field] for r in rows}, key=str)}


def accept(directory):
    started = time.perf_counter()
    if ACCEPTANCE.exists() or PUBLIC.exists():
        raise FileExistsError('Task 21 acceptance already sealed; do not repeat it')
    size, exes = compile_all(Path(directory))
    print(f'EXPORT main_v12.rs {size:,} bytes; compiled v10 and v12 with {RUST_FLAGS}', flush=True)
    builder = LowFour(Path(directory))
    receipt = dict(source_bytes=size, alignment=alignment(builder, exes))
    for row in receipt['alignment']:
        print('ALIGN', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    regular, history = holdouts(builder, exes)
    receipt.update(regular=regular, history=history, zero_error=zero_error(builder, exes))
    write_json(ACCEPTANCE, receipt)
    print('FROZEN: begin single read-only public37 pass', flush=True)
    receipt['public37'] = public_once(exes)
    write_json(ACCEPTANCE, receipt)
    receipt['seconds'] = time.perf_counter() - started
    return receipt


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'pilot'
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as path:
        if mode == 'full':
            full(path)
        elif mode == 'accept':
            receipt = accept(path)
        else:
            result = pilot(path)
            write_json(WEIGHTS / 'task21_pilot.json', result)
            print('GATE', result['gate'], f'{result["seconds"] / 60:.1f} min', flush=True)

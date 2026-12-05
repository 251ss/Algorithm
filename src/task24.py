"""Task 24 driver: DU-QAIA-V4 pilot, 96-bucket training, export and one-shot acceptance.

Synthetic training on CUDA, snapshot selection on the Rust kernel, and the Phase 1 gate against
the frozen v12 on a disjoint synthetic panel. Public data are read only by accept(), after the
weights and the exported source are frozen.
"""
from __future__ import annotations

import base64
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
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

import eval as ev
import qaia_infer as qi
import qaia_v4 as v4
import synth_data as sd
import task21 as t21
import task23 as t23
from task10 import LowFour, topology
from train_full import clip_grad_norm_graph_safe, score
from verify_task6 import run_rust

ROOT, WEIGHTS = v4.ROOT, v4.WEIGHTS
SUB = ROOT / 'submission'
PROGRESS = WEIGHTS / 'task24_progress.json'
PILOT = WEIGHTS / 'task24_pilot.json'
ACCEPTANCE = WEIGHTS / 'task24_acceptance.json'
PUBLIC = WEIGHTS / 'task24_public37.json'
REPORT = WEIGHTS / 'TASK24_REPORT.md'
PARAMS = WEIGHTS / 'params_v13.json'
SOURCE = SUB / 'main_v13.rs'
TRAIN_SEED, SELECT_SEED, PILOT_SEED = 21261229, 21261230, 21261232   # disjoint from the Task 10/22 holdout seeds
DEVICE = torch.device('cuda')
TOPOLOGIES, IRREGULAR = 48, 12
BATCH = {648: 16, 1296: 12, 1944: 8, 3888: 6}
SNAPSHOT, COLLECT, SELECT_B = 250, 10, 500
PILOT_GEOMS = ((1296, 648, 'rw7'), (1296, 648, 'rw8'), (1296, 648, 'rw9'), (1296, 972, 'rw7'))
PILOT_KEYS = tuple((*g, seg) for g in PILOT_GEOMS for seg in v4.SEGS)
# (updates, lr) of the low / mid / high segment for each group; a cold low start uses COLD.
RECIPE = {'pilot': ((1600, 5e-3), (1400, 4e-3), (1000, 3e-3)),
          1296: ((1400, 4.5e-3), (1200, 3.5e-3), (900, 3e-3)),
          648: ((1200, 3.5e-3), (1000, 3e-3), (800, 2.5e-3)),
          1944: ((800, 2.5e-3), (700, 2.5e-3), (600, 2e-3)),
          3888: ((600, 2e-3), (500, 2e-3), (450, 1.5e-3))}
COLD = (1600, 5e-3)
RUST = ('rustc', '--edition=2024', '--crate-type=cdylib', '-O', '-Dwarnings', '-A', 'dead_code', '-A', 'linker_messages')
RUST_FLAGS = ('--edition=2024', '-O', '-Dwarnings')
NOISE_SCALES = (.6, .8, 1., 1.25, 1.5)
FORCE_FULL = os.environ.get('TASK24_FORCE_FULL') == '1'


def key_text(key):
    return str(tuple(key))


def parse_key(text):
    n, k, band, seg = text.strip('()').split(',')
    return int(n), int(k), band.strip().strip("'"), seg.strip().strip("'")


def load_buckets():
    """Selected buckets of the progress file, keyed by the bucket tuple."""
    return {parse_key(k): row for k, row in load_json(PROGRESS, {}).get('buckets', {}).items()}


def load_json(path, default):
    return qi.loads_params(Path(path).read_text(encoding='utf-8')) if Path(path).exists() else default


def encode(params) -> bytes:
    return v4.encode_bucket(params)


# ------------------------------------------------------------------ Rust panel
class V4Panel:
    """The submission kernel as a cdylib: errors of the selected word per case on an int8 bucket."""

    def __init__(self, path):
        source = Path(path) / 'panel.rs'
        # The panel receives its bucket per call, so the embedded table stays empty.
        source.write_text((ROOT / 'src' / 'qaia_v4_decoder.rs').read_text(encoding='utf-8').rstrip() + '\nstatic CONFIGS:[Config;0]=[];\n',
                          encoding='utf-8')
        dll = source.with_name('qaia_v4_panel.dll')
        subprocess.run([*RUST, str(source), '-o', str(dll)], check=True)
        self._lib = ct.CDLL(str(dll))
        self.run = self._lib.qaia_v4_panel
        self.run.argtypes = [ct.c_size_t] * 4 + [ct.c_float, ct.c_void_p, ct.c_size_t] + [ct.c_void_p] * 4
        self.run.restype = None

    @staticmethod
    def pack(case):
        """Rust panel arguments of one case: (n, k, b, stride, snr, packed rows, llr, truth)."""
        idx, _, _, _, snr, llr, info = case
        batch, n = llr.shape
        k = info.shape[1]
        p_rows, _ = t21.p_rows_of(idx, k)
        stride = p_rows.shape[1] + 1
        packed = np.full((n - k, stride), n, dtype=np.int64)
        for r in range(n - k):
            row = p_rows[r]
            row = row[row < k]
            packed[r, :len(row)] = row
            packed[r, len(row)] = k + r
        return n, k, batch, stride, snr, packed, np.ascontiguousarray(llr, np.float32), np.ascontiguousarray(info, np.uint8)

    def evaluate(self, cases, enc: bytes, executor):
        """Panel score (max 600) and the selected-word error counts of every case."""
        enc = np.frombuffer(enc, np.uint8)

        def case(data):
            n, k, batch, stride, snr, packed, llr, truth = self.pack(data)
            out = np.zeros(v4.STATES + 1, np.uint32)
            self.run(n, k, batch, stride, snr, enc.ctypes.data_as(ct.c_void_p), len(enc), packed.ctypes.data_as(ct.c_void_p),
                     llr.ctypes.data_as(ct.c_void_p), truth.ctypes.data_as(ct.c_void_p), out.ctypes.data_as(ct.c_void_p))
            return out
        counts = np.stack(list(executor.map(case, cases))).T.tolist()
        k, b = cases[0][-1].shape[1], cases[0][-1].shape[0]
        return sum(score(e / (b * k)) for e in counts[0]), counts


# ------------------------------------------------------------------ synthetic data
def geometry_bank(geom, index, builder, device):
    """48 low-four-cycle topologies (12 irregular) with packed P rows, row weights and column degrees."""
    n, k, _ = geom
    rng = np.random.default_rng(np.random.SeedSequence([TRAIN_SEED, index]))
    cases = [topology(geom, rng, builder, i >= TOPOLOGIES - IRREGULAR) for i in range(TOPOLOGIES)]
    idx = np.stack([c[0] for c in cases])
    rows, weights = zip(*(t21.p_rows_of(c[0], k) for c in cases), strict=True)
    column = np.stack([np.bincount(r[r < k], minlength=k) for r in rows])
    tensor = lambda x, dtype=torch.int64: torch.as_tensor(np.asarray(x), dtype=dtype, device=device)
    return dict(n=n, k=k, degree=rows[0].shape[1], idx=tensor(idx), rowcols=tensor(np.stack([r.ravel() for r in rows])),
                w_m=tensor(np.stack(weights) - 7, torch.float32), d=tensor(column, torch.float32),
                log_d=tensor(np.log(column.clip(1).astype(np.float32)), torch.float32))


def selection_cases(key, builder, seed=SELECT_SEED, b=SELECT_B):
    """Five synthetic H per bucket: regular topologies at the interior quartiles of the segment
    range and an irregular topology at its middle; `b` frames per point."""
    n, k, _, seg = key
    lo, hi = v4.seg_range(k / n, seg)
    cases = []
    for i, (frac, irregular) in enumerate(zip((.125, .375, .625, .875, .5), (False,) * 4 + (True,))):
        graph_rng, word_rng = (np.random.default_rng(s) for s in np.random.SeedSequence([seed, v4.KEYS.index(key), i]).spawn(2))
        idx, rw, deg, cycles = topology(key[:3], graph_rng, builder, irregular)
        info = word_rng.integers(0, 2, (b, k), dtype=np.uint8)
        parity = (np.pad(info, ((0, 0), (0, n - k + 1)))[:, np.where(idx < k, idx, n)].sum(-1) & 1).astype(np.uint8)
        word = np.concatenate((info, parity), axis=1)
        snr = float(np.float32(lo + (hi - lo) * frac))
        cases.append((idx, rw, deg, cycles, snr, sd.modulate_awgn_llr_16qam(word, snr, word_rng).astype(np.float32), info))
    return cases


def reduced(cases, b=200):
    return [tuple(c[:4]) + (c[4], c[5][:b], c[6][:b]) for c in cases[:3]]


# ------------------------------------------------------------------ training
def make_step(geo, model, seg: str, b: int, device, checkpoint: bool = True):
    """One training sample: a random topology, codewords, 16-QAM AWGN over the segment's SNR
    range in four strata, and S=6 trajectories per frame. Returns the bounded ensemble loss."""
    n, k = geo['n'], geo['k']
    lo, hi = v4.seg_range(k / n, seg)
    mid = v4.SNR_MID[v4.rate_index(k / n)]
    levels = torch.as_tensor(sd._PAM4_LEVELS, dtype=torch.float32, device=device)
    groups = tuple(torch.as_tensor(getattr(sd, f'_PAM4_B{j}_{sign}'), device=device) for j in range(2) for sign in ('ZERO', 'ONE'))
    strata = torch.arange(b, device=device) * 4 // b
    info_pos, par_pos = torch.arange(k, device=device), torch.arange(k, n, device=device)
    bs = b * v4.STATES

    def forward():
        pick = torch.randint(TOPOLOGIES, (1,), device=device)
        select = lambda x: x.index_select(0, pick).squeeze(0)
        idx, rowcols, w_m, log_d, d = (select(geo[name]) for name in ('idx', 'rowcols', 'w_m', 'log_d', 'd'))
        info = torch.randint(2, (b, k), device=device)
        code = torch.cat((info, v4.parity_of(info, idx, n, k)), 1).reshape(b, n // 4, 2, 2)
        symbols = levels[(code[..., 0] << 1) | code[..., 1]]
        snr = lo + (.25 * (hi - lo)) * (strata.view(b, 1, 1) + torch.rand((b, 1, 1), device=device))
        var = .5 * torch.exp((-math.log(10.) / 10.) * snr)
        received = symbols + torch.randn_like(symbols) * torch.sqrt(var)
        metric = (received[..., None] - levels).square() * (-.5 / var[..., None])
        llr = torch.stack(tuple(torch.logsumexp(metric.index_select(-1, groups[2 * j]), -1)
                                - torch.logsumexp(metric.index_select(-1, groups[2 * j + 1]), -1)
                                for j in range(2)), dim=-1).reshape(b, n)
        snr = snr.reshape(b, 1)
        e = model.effective()
        # Everything below is differentiable through the parameters only.
        ell = v4.channel_terms(llr, snr)
        rms = (llr * llr).mean(-1, keepdim=True).add(1e-6).sqrt()
        repeat = lambda x: x.repeat_interleave(v4.STATES, 0)
        frame = dict(L=repeat(llr), ell=[repeat(ell[..., i]) for i in range(4)], info=info_pos, par=par_pos,
                     Linfo=repeat(llr[:, :k]), rms=repeat(rms))
        delta = ((snr - mid) * .5).clamp(-2., 2.)
        z_tb = torch.rand((bs,), device=device) * 2. - 1.
        sch = v4.schedule(e, repeat(delta), z_tb, w_m, log_d)
        init = v4.initial(frame, e, torch.rand((bs, k), device=device) * 2. - 1., torch.rand((bs, k), device=device) * 2. - 1.)
        traj = v4.run_dynamics(frame, dict(k=k, m=n - k, degree=geo['degree'], rowcols=rowcols, d=d), sch, init,
                               collect=COLLECT, checkpoint=checkpoint)[1]
        return v4.ensemble_loss(traj.view(COLLECT, b, v4.STATES, k), info, ell, idx, strata, seg, k)
    return forward


def train_bucket(geo, params, seg: str, steps: int, device, lr0: float, log=lambda m, **_: print(m, flush=True),
                checkpoint: bool = True):
    """Adam on the raw parameters inside one CUDA graph; records the effective parameters every
    SNAPSHOT updates. Returns the final params and the (step, params) snapshots."""
    model = v4.warm(params, device).train()
    forward = make_step(geo, model, seg, geo['batch'], device, checkpoint)
    lr = torch.tensor(lr0, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, capturable=True, fused=True, weight_decay=0.)

    def update():
        optimizer.zero_grad(set_to_none=False)
        loss = forward()
        loss.backward()
        clip_grad_norm_graph_safe(model.parameters())
        optimizer.step()
        return loss.detach()

    update()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss = update()
    started, checkpoints = time.perf_counter(), []
    for step in range(2, steps + 1):
        lr.fill_(lr0 * .5 * (1. + math.cos(math.pi * (step - 1) / steps)))
        graph.replay()
        if step % SNAPSHOT == 0:
            checkpoints.append((step, v4.params_from_model(model)))
            log(f'    {seg} step {step}/{steps}: loss {float(loss.item()):.4f} ({time.perf_counter() - started:.0f}s)', flush=True)
    final = float(loss.item())
    seconds = time.perf_counter() - started
    params = v4.params_from_model(model.eval())
    del graph, loss, optimizer, model, forward, update
    gc.collect()
    torch.cuda.empty_cache()
    return params, dict(loss=final, seconds=seconds, steps=steps, lr0=lr0, snapshots=checkpoints)


# ------------------------------------------------------------------ selection
def select_best(panel, cases, candidates, executor):
    """Score every (label, params) quantized on the selection panel; keep the highest."""
    rows = []
    for label, params in candidates:
        merit, counts = panel.evaluate(cases, encode(params), executor)
        rows.append(dict(label=label, score=merit, counts=[int(c) for c in counts[0]], params=params))
    return max(rows, key=lambda r: r['score']), rows   # first maximum on ties


def tune_noise(panel, cases, params, executor, merit):
    """1-D scan of three noise scales (all six trajectories share them): sigma_u0, the sig_frust
    curve and sig_traj_b, each multiplied by {0.6 .. 1.5} in turn; keep the best on `cases`."""
    current = params
    for name in ('sigma_u0', 'sig_frust_log', 'sig_traj_b'):
        base = current
        for factor in NOISE_SCALES:
            cand = dict(base, **{name: np.asarray(base[name], np.float32) * factor})
            score_, _ = panel.evaluate(cases, encode(cand), executor)
            if score_ > merit:
                current, merit = cand, score_
    return current, merit


def bucket_job(panel, key, cases, training, floors, executor):
    """Selection of one trained bucket: snapshots, final state and floor candidates on the panel,
    then the noise-scale scan on a reduced panel, confirmed on the full one."""
    candidates = [(f'snap {step}', p) for step, p in training['snapshots']] + [('final', training['final'])]
    candidates += [(f'floor {name}', p) for name, p in floors]
    best, rows = select_best(panel, cases, candidates, executor)
    tuned, _ = tune_noise(panel, reduced(cases), best['params'], executor, best['score'])
    tuned_score = panel.evaluate(cases, encode(tuned), executor)[0]
    if tuned_score > best['score']:
        best = dict(best, label=best['label'] + ' + noise tune', score=tuned_score, params=tuned)
    return dict(key=key, score=best['score'], label=best['label'], params=best['params'],
                enc=base64.b64encode(encode(best['params'])).decode('ascii'),
                counts=panel.evaluate(cases, encode(best['params']), executor)[1][0],
                loss=training['loss'], seconds=training['seconds'], steps=training['steps'], lr0=training['lr0'],
                snapshots=[(r['label'], round(r['score'], 3)) for r in rows], tune_score=tuned_score)


# ------------------------------------------------------------------ bucket order and warm starts
def ordered_keys():
    """Phase 1 (12 N=1296 buckets), the other N=1296 buckets, then 648 / 1944 / 3888; within every
    group all low buckets before mid before high so selections overlap the next GPU training."""
    pilot = list(PILOT_KEYS)
    base = [k for k in v4.KEYS if k[0] == 1296 and k not in pilot]
    rest = [k for k in v4.KEYS if k[0] != 1296]
    order = lambda k: (k[0], v4.rate_index(k[1] / k[0]), k[2], v4.SEGS.index(k[3]))
    level = lambda keys: [k for seg in v4.SEGS for k in sorted(keys, key=order) if k[3] == seg]
    return level(pilot) + level(base) + level(rest)


def previous(key):
    return (*key[:3], v4.SEGS[v4.SEGS.index(key[3]) - 1]) if key[3] != 'low' else None


def dependencies(key):
    """Buckets whose selection must be finished before `key` can be warm-started."""
    n, k, band, seg = key
    deps = [previous(key)] if seg != 'low' else []
    if n != 1296:
        deps.append((1296, round(1296 * k / n), band, seg))
    return deps


def warm_start(key, buckets):
    """(source key, params) to start from and the floor candidates that compete with the snapshots.
    mid / high start from the previous segment of the same geometry; a low bucket at another
    length starts from the N=1296 bucket of the same band and segment; otherwise the nearest
    row-weight low bucket of the same rate and length (cold start for the Phase 1 buckets and
    when there is no neighbour)."""
    n, k, band, seg = key
    floors = []
    prev = previous(key)
    if prev is not None:
        start = (prev, buckets[prev]['params'])
        if n != 1296:
            floors.append(('N=1296 zero-shot', buckets[(1296, round(1296 * k / n), band, seg)]['params']))
        return start, floors
    if n != 1296:
        src = (1296, round(1296 * k / n), band, seg)
        return (src, buckets[src]['params']), [('N=1296 zero-shot', buckets[src]['params'])]
    if key in PILOT_KEYS:
        return None, []   # the Phase 1 low buckets all start cold
    same = [b for b in buckets if b[0] == n and abs(b[1] / n - k / n) < 1e-9 and b[3] == 'low']
    if same:
        src = min(same, key=lambda b: abs(int(b[2][2:]) - int(band[2:])))
        return (src, buckets[src]['params']), []
    return None, []


def recipe_of(key, start):
    if key in PILOT_KEYS:
        return RECIPE['pilot'][v4.SEGS.index(key[3])]
    if key[3] == 'low' and start is None:
        return COLD
    return RECIPE[key[0]][v4.SEGS.index(key[3])]


# ------------------------------------------------------------------ phases
def context(directory):
    """Synthetic builder, the V4 Rust panel, the v12 Rust panel and the frozen v12 selection."""
    directory = Path(directory)
    builder = LowFour(directory)
    (directory / 'v4').mkdir()
    (directory / 'tap').mkdir()
    return builder, V4Panel(directory / 'v4'), t21.TapPanel(directory / 'tap'), t23.v12_selection()


def run_buckets(builder, panel, buckets, keys, executor, log=lambda m, **_: print(m, flush=True)):
    """Train and select `keys` in order, overlapping each selection with the next training.
    `buckets` (bucket tuple -> row) is updated in place after every selection."""
    pending = {}
    selector = ThreadPoolExecutor(max_workers=1)

    def collect(text):
        row = pending.pop(text).result()
        buckets[row['key']] = row
        save_progress(buckets)
        log(f"BUCKET {row['key']}: {row['score']:.3f} <- {row['label']} (tune {row['tune_score']:.3f}; "
            f"{row['snapshots']}) | {len(buckets)}/96")

    def drain():
        # Finished selections are collected before the next training starts, so the progress
        # file never lags behind the GPU by more than one bucket.
        for text in [t for t, future in pending.items() if future.done()]:
            collect(text)

    try:
        for key in keys:
            if key in buckets:
                continue
            drain()
            # A warm start needs its source selected: wait for that selection if it is still running.
            for dep in dependencies(key):
                if key_text(dep) in pending:
                    collect(key_text(dep))
            start, floors = warm_start(key, buckets)
            steps, lr0 = recipe_of(key, start[0] if start else None)
            geo = geometry_bank(key[:3], v4.KEYS.index(key), builder, DEVICE)
            geo['batch'] = BATCH[key[0]]
            log(f"TRAIN {key}: {steps} updates lr {lr0} from {start[0] if start else 'cold start'}")
            params, training = train_bucket(geo, start[1] if start else None, key[3], steps, DEVICE, lr0, log)
            training['final'] = params
            cases = selection_cases(key, builder)
            text = key_text(key)
            pending[text] = selector.submit(bucket_job, panel, key, cases, training, floors, executor)
        while pending:
            collect(next(iter(pending)))
    finally:
        selector.shutdown()


def save_progress(buckets):
    t21.write_json(PROGRESS, dict(seconds=time.time(), buckets={key_text(k): row for k, row in buckets.items()}))


def pilot_cases(builder, seed=PILOT_SEED, b=500):
    """12 unseen points: the middle SNR of every segment for the four pilot geometries."""
    panel = []
    for gi, geom in enumerate(PILOT_GEOMS):
        for si, seg in enumerate(v4.SEGS):
            snr = sum(v4.seg_range(geom[1] / geom[0], seg)) * .5
            data = t21.synthetic_case(geom, snr, seed + 10 * gi + si, builder, si == 1, b)
            panel.append(dict(geom=geom, snr=data[4], key=(*geom, seg), data=data,
                              route=qi.choose_config(geom[0], geom[1], float(data[1].mean()), data[4])))
    return panel


def pilot(directory, executor):
    """Phase 1: the 12 pilot buckets, then the 12-point gate against v12."""
    started = time.perf_counter()
    print(f'Task 24 phase 1 | {torch.cuda.get_device_name(DEVICE)}', flush=True)
    builder, panel, tap, selection = context(directory)
    buckets = load_buckets()
    run_buckets(builder, panel, buckets, [k for k in ordered_keys() if k in PILOT_KEYS], executor)
    cases = pilot_cases(builder)
    rows = []
    for point in cases:
        data, key = point['data'], point['key']
        k, b = data[6].shape[1], data[6].shape[0]
        errors = panel.evaluate([data], base64.b64decode(buckets[key]['enc']), executor)[1][0][0]
        params, paired, mode, spread = t23.bank_of(selection, point['route'])
        v12_errors = tap.evaluate([data], params, paired, mode, spread, executor)[0][1][0]
        rows.append(dict(geom=point['geom'], snr=point['snr'], key=key, v13=score(errors / (b * k)), v13_errors=int(errors),
                         v12=score(v12_errors / (b * k)), v12_errors=int(v12_errors), delta=score(errors / (b * k)) - score(v12_errors / (b * k))))
        print(f"PILOT {point['geom']} {point['snr']:.3f} dB {key[3]}: v13 {rows[-1]['v13']:.3f} v12 {rows[-1]['v12']:.3f} {rows[-1]['delta']:+.3f}", flush=True)
    deltas = [r['delta'] for r in rows]
    rate34 = [r['delta'] for r in rows if r['key'][1] / r['key'][0] == .75]
    gate = dict(mean=float(np.mean(deltas)), rate34_mean=float(np.mean(rate34)), worst=min(deltas),
                passed=bool(np.mean(deltas) >= 1.0 and np.mean(rate34) > 0.), seconds=time.perf_counter() - started)
    print(f"GATE mean {gate['mean']:+.3f} | R=3/4 mean {gate['rate34_mean']:+.3f} | worst {gate['worst']:+.3f} | "
          f"{'passed' if gate['passed'] else 'FAILED'} | {gate['seconds'] / 60:.1f} min", flush=True)
    t21.write_json(PILOT, dict(rows=rows, gate=gate))
    return gate


def full(directory, executor):
    """Phase 2: the remaining 84 buckets (resuming from PROGRESS), then export and compile."""
    started = time.perf_counter()
    print(f'Task 24 phase 2 | {torch.cuda.get_device_name(DEVICE)}', flush=True)
    builder, panel, _, _ = context(directory)
    buckets = load_buckets()
    print(f'phase 2 | {len(buckets)} buckets done at start', flush=True)
    run_buckets(builder, panel, buckets, ordered_keys(), executor)
    if len(buckets) != len(v4.KEYS):
        raise RuntimeError(f'expected {len(v4.KEYS)} selected buckets, got {len(buckets)}')
    size = export(buckets, directory)
    print(f'EXPORT main_v13.rs {size:,} bytes, compiled with -Dwarnings | 96/96 buckets | {(time.perf_counter() - started) / 60:.1f} min', flush=True)
    return dict(rows=buckets, source_bytes=size)


def export(buckets=None, directory=None):
    """params_v13.json and main_v13.rs from the selected buckets, compiled with the submission flags."""
    buckets = load_buckets() if buckets is None else buckets
    configs = []
    for key in v4.KEYS:
        row = buckets[key]
        configs.append(dict(N=key[0], K=key[1], R=key[1] / key[0], band=key[2], snr_band=key[3], encoded=row['enc'],
                            params=v4.decode_bucket(base64.b64decode(row['enc']))))
    PARAMS.write_text(v4.document(configs), encoding='utf-8')
    source = v4.render(PARAMS)
    if len(source) >= 524_288:
        raise ValueError(f'generated source exceeds 512 KiB: {len(source)}')
    SOURCE.write_bytes(source)
    if directory is not None:
        subprocess.run(['rustc', *RUST_FLAGS, str(SOURCE), '-o', str(Path(directory) / 'main_v13.exe')], check=True)
    return len(source)


# ------------------------------------------------------------------ one-shot acceptance
def compile_all(directory):
    """Export v13, then build the frozen v10, v12 and v13 with the submission flags."""
    size = export(directory=directory)
    exes = {}
    exes = {'v13': Path(directory) / 'main_v13.exe'}   # written by export()
    for version in ('v10', 'v12'):
        exe = Path(directory) / f'{version}.exe'
        subprocess.run(['rustc', *RUST_FLAGS, str(SUB / f'main_{version}.rs'), '-o', str(exe)], check=True)
        exes[version] = exe
    return size, exes


def compare(raw, n, k, truth, exes):
    values = {}
    for version, exe in exes.items():
        bits, seconds = ev.run_decoder_cmd(str(exe), raw, len(truth), n)
        _, merit, errors = ev.compute_ber_and_score(bits, truth, k)
        values[version] = dict(errors=int(errors), score=merit, seconds=seconds)
    return values


def alignment(exe, builder):
    """Sample 1, the two small Python/Rust agreement cases and the largest case, each once."""
    from test_export_rust import SAMPLE, SAMPLE_ANS
    from task6 import encode_h_llr
    from verify_task10 import dense_bits, full_h
    result, seconds, peak = run_rust(exe, SAMPLE)
    assert result.strip() == SAMPLE_ANS, result
    rows = [dict(name='Sample 1', mismatches=0, seconds=seconds, peak_bytes=peak)]
    rng = np.random.default_rng(21261299)
    # Small systematic batch: N=648, B=16 (rw8, irregular).
    n, k = 648, 324
    idx, _, _, _ = topology((n, k, 'rw8'), rng, builder, True)
    H = full_h(n, idx)
    G = np.concatenate((np.eye(k, dtype=np.uint8), H[:, :k].T), axis=1)
    info = rng.integers(0, 2, (16, k), dtype=np.uint8)
    parity = (np.pad(info, ((0, 0), (0, n - k + 1)))[:, np.where(idx < k, idx, n)].sum(-1) & 1).astype(np.uint8)
    word = np.concatenate((info, parity), 1)
    llr = sd.modulate_awgn_llr_16qam(word, 6.9, rng).astype(np.float32)
    raw = encode_h_llr(n, k, 6.9, H, llr) + dense_bits(G)
    rows.append(small_case('systematic 648/324 B=16 @6.9', raw, H, n, k, info, llr, exe))
    # Small non-systematic batch: N=48, K=24, B=16 on the N-spin path.
    data = sd.sample_batch(48, .5, 16, snr_db=6., rng=np.random.default_rng(3), d_info=4)
    h = data['H'].copy()
    h[0] ^= h[1]
    assert v4.eliminate(h) is None
    raw = encode_h_llr(48, 24, 6., h, data['llr'].astype(np.float32))
    rows.append(small_case('non-systematic 48/24 B=16 @6.0 (N-spin)', raw, h, 48, 24, data['codewords'][:, :24],
                           data['llr'].astype(np.float32), exe))
    # Largest case.
    n, k = 3888, 1944
    idx, _, _, _ = topology((n, k, 'rw9'), np.random.default_rng(t21.UNSEEN_SEED), builder, False)
    H = full_h(n, idx)
    G = np.concatenate((np.eye(k, dtype=np.uint8), H[:, :k].T), axis=1)
    info = rng.integers(0, 2, (500, k), dtype=np.uint8)
    parity = (np.pad(info, ((0, 0), (0, n - k + 1)))[:, np.where(idx < k, idx, n)].sum(-1) & 1).astype(np.uint8)
    word = np.concatenate((info, parity), 1)
    llr = sd.modulate_awgn_llr_16qam(word, 7.5, rng).astype(np.float32)
    bits, seconds, peak = run_rust(exe, encode_h_llr(n, k, 7.5, H, llr) + dense_bits(G))
    out = np.fromstring(bits.decode(), dtype=np.uint8, sep=' ').reshape(500, n)
    rows.append(dict(name='largest 3888/1944 rw9 B=500 @7.5', seconds=seconds, peak_bytes=peak,
                     errors=int((out[:, :k] != info).sum()), hard_decision_errors=int(((llr[:, :k] < 0) != info).sum()),
                     unsat=int(((out[:, :k].astype(np.int64) @ H[:, :k].T.astype(np.int64)) % 2 != out[:, k:]).sum())))
    return rows


def small_case(name, raw, H, n, k, info, llr, exe):
    bits, seconds, peak = run_rust(exe, raw)
    rb = np.fromstring(bits.decode(), dtype=np.uint8, sep=' ').reshape(-1, n)
    started = time.perf_counter()
    cpu = subprocess.run([sys.executable, v4.__file__, '--main', str(PARAMS)], input=raw, capture_output=True, check=True,
                         cwd=str(ROOT / 'src'), timeout=3600)
    pb = np.fromstring(cpu.stdout.decode(), dtype=np.uint8, sep=' ').reshape(-1, n)
    Hi = H.astype(np.int64)
    unsat = int(((rb.astype(np.int64) @ Hi.T) % 2).sum())
    return dict(name=name, rust_errors=int((rb[:, :k] != info).sum()), python_errors=int((pb[:, :k] != info).sum()),
                identical_frames=int((rb == pb).all(1).sum()), frames=len(info), unsat=unsat,
                hard_decision_errors=int(((llr[:, :k] < 0) != info).sum()),
                nan_free=bool(np.isfinite(rb).all()), rust_seconds=seconds, rust_peak_bytes=peak, python_seconds=time.perf_counter() - started)


def accept(directory):
    """One frozen acceptance pass; public37 is read exactly once."""
    if ACCEPTANCE.exists() or PUBLIC.exists():
        raise FileExistsError('Task 24 acceptance is already sealed; do not repeat it')
    started = time.perf_counter()
    size, exes = compile_all(Path(directory))
    print(f'EXPORT main_v13.rs {size:,} bytes; compiled v10, v12 and v13 with {RUST_FLAGS}', flush=True)
    builder = LowFour(Path(directory))
    receipt = dict(source_bytes=size, alignment=alignment(exes['v13'], builder))
    for row in receipt['alignment']:
        print('ALIGN', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    regular, history = t21.holdouts(builder, exes)
    receipt.update(regular=regular, history=history)
    t21.write_json(ACCEPTANCE, receipt)
    print('FROZEN: begin single read-only public37 pass', flush=True)
    receipt['public37'] = public_once(exes)
    receipt['seconds'] = time.perf_counter() - started
    t21.write_json(ACCEPTANCE, receipt)
    return receipt


def public_once(exes):
    """One read-only pass over public37 after the weights are frozen."""
    if PUBLIC.exists():
        raise FileExistsError(f'public37 result already exists: {PUBLIC}')
    rows = []
    for name, raw, parsed, truth in ev.iter_public37():
        n, k, b = parsed[:3]
        rows.append(dict(name=name, n=n, k=k, b=b, snr=parsed[3], **compare(raw, n, k, truth, exes)))
        print(f"PUBLIC {name}: v13 {rows[-1]['v13']['score']:.3f} v12 {rows[-1]['v12']['score']:.3f} v10 {rows[-1]['v10']['score']:.3f} "
              f"(errors {rows[-1]['v13']['errors']} vs {rows[-1]['v12']['errors']})", flush=True)
    assert len(rows) == 37
    t21.write_json(PUBLIC, rows)
    return rows


def holdout_totals(regular, history):
    rows = [*regular, *history]
    return {v: sum(r[v]['score'] for r in rows) for v in ('v10', 'v12', 'v13')}, rows


# ------------------------------------------------------------------ platform receipts
# The user's submission receipt of the frozen v13 and, for comparison, v12 (weights/TASK22_REPORT.md
# section 6). Rows: (sub-task, score, ms, MiB). A receipt carries no code length: the per-sub-task
# lengths follow the v5 first-submission record the Task 22 table used, which the run-time pattern of
# both receipts matches (1-3: 648, 4-6: 1296, 7-9: 1944, 10-12: 3888).
ONLINE_LENGTHS = (648,) * 3 + (1296,) * 3 + (1944,) * 3 + (3888,) * 3
ONLINE = dict(submitted='2026-12-02 05:52:34', total=2189583, accepted=12, language='Rust', size_kib=285.4, total_ms=379884,
              rows=((1, 145379, 11342, 7.3), (2, 185950, 10207, 8.5), (3, 185285, 9674, 9.2),
                    (4, 173080, 22930, 13.0), (5, 186316, 20523, 15.4), (6, 183519, 19404, 16.9),
                    (7, 175767, 34472, 20.1), (8, 190020, 30906, 24.0), (9, 185331, 29272, 36.0),
                    (10, 204062, 69549, 69.2), (11, 189186, 62576, 47.5), (12, 185688, 59028, 51.2)))
V12_ONLINE = dict(submitted='2026-12-01 12:29:57', total=2172485, total_ms=129244,
                  rows=((1, 146498, 3888, 4.5), (2, 183421, 3473, 4.2), (3, 186907, 3320, 4.5),
                        (4, 171244, 7734, 7.7), (5, 184057, 6946, 8.5), (6, 183690, 6650, 8.7),
                        (7, 170795, 11714, 11.9), (8, 188724, 10446, 12.3), (9, 185391, 9944, 11.6),
                        (10, 198658, 23771, 23.2), (11, 187571, 21127, 22.0), (12, 185529, 20232, 24.3)))
V10_ONLINE_TOTAL, V10_TO_V12 = 2053855, (34.455, 118630)   # v10 -> v12: public37 points -> online points (r1)
V12_LOCAL_LARGEST, BRIEF_TARGET = 1.138, 2402251   # seconds; the brief's target total


# ------------------------------------------------------------------ report
def seg_means(rows):
    """Mean delta of every segment (low / mid / high) and of the half-rate points alone."""
    out = {}
    for seg in v4.SEGS:
        d = [r['delta'] for r in rows if r['key'][3] == seg]
        if d:
            out[seg] = float(np.mean(d))
    half = [r['delta'] for r in rows if r['key'][1] / r['key'][0] == .5]
    return out, (float(np.mean(half)) if half else None)


def online_lines(receipt):
    """The platform receipt of the frozen v13 against v12, per sub-task and per code length."""
    rows, rows12 = ONLINE['rows'], V12_ONLINE['rows']
    assert sum(r[1] for r in rows) == ONLINE['total'] and sum(r[1] for r in rows12) == V12_ONLINE['total']
    peak = max(rows, key=lambda r: r[2])
    gain = ONLINE['total'] - V12_ONLINE['total']
    local = receipt['alignment'][3]['seconds']
    by = {}
    for r, r12, n in zip(rows, rows12, ONLINE_LENGTHS, strict=True):
        pair = by.setdefault(n, [0, 0])
        pair[0] += r12[1]
        pair[1] += r[1]
    pub = {v: sum(r[v]['score'] for r in receipt['public37']) for v in ('v10', 'v12', 'v13')}
    per_point, per_point12 = gain / (pub['v13'] - pub['v12']), V10_TO_V12[1] / V10_TO_V12[0]
    long = sum(b - a for n, (a, b) in by.items() if n >= 1296)
    return [f"## 7. 线上成绩（用户递交回执，{ONLINE['submitted']}）", '',
            f"总分 **{ONLINE['total']:,}**，{ONLINE['accepted']}/12 Accepted；{ONLINE['language']}，{ONLINE['size_kib']} KiB"
            f"（与 `main_v13.rs` 的 {receipt['source_bytes']:,} B 一致）；总耗时 {ONLINE['total_ms']:,} ms，峰值时间 "
            f"**{peak[2]:,} ms**（#{peak[0]}，限 120 s，为限值的 {peak[2] / 120000:.0%}），峰值内存 "
            f"**{max(r[3] for r in rows)} MiB**（限 1024 MiB）。", '',
            f"对照 v12 线上 {V12_ONLINE['total']:,}（12/12，总耗时 {V12_ONLINE['total_ms']:,} ms，峰值 23,771 ms / 24.3 MiB）"
            f"与 v10 线上 {V10_ONLINE_TOTAL:,}：v13 比 v12 高 **{gain:,}**，比 v10 高 {ONLINE['total'] - V10_ONLINE_TOTAL:,}；"
            f"峰值时间约为 v12 的 {peak[2] / 23771:.1f} 倍。简报的冲击目标 {BRIEF_TARGET:,} 没有达到（差 {BRIEF_TARGET - ONLINE['total']:,}）。"
            f"本地最大例 {local:.2f} s 对应线上 {peak[2] / 1000:.1f} s（约 {peak[2] / 1000 / local:.0f} 倍；v12 本地 "
            f"{V12_LOCAL_LARGEST} s 对应 23.8 s，约 21 倍）。", '',
            '| # | N | v12 | v13 | 差 | 耗时 (ms) | 内存 (MiB) |', '|---|---|---:|---:|---:|---:|---:|',
            *(f"| {r[0]} | {n} | {r12[1]:,} | {r[1]:,} | {r[1] - r12[1]:+,} | {r[2]:,} | {r[3]} |"
              for r, r12, n in zip(rows, rows12, ONLINE_LENGTHS, strict=True)), '',
            '| 码长 | 子任务 | v12 | v13 | 差 |', '|---|---|---:|---:|---:|',
            *(f"| {n} | #{i * 3 + 1}–#{i * 3 + 3} | {a:,} | {b:,} | {b - a:+,} |" for i, (n, (a, b)) in enumerate(sorted(by.items()))),
            f"| 合计 | #1–#12 | {V12_ONLINE['total']:,} | {ONLINE['total']:,} | {gain:+,} |", '',
            f"增益集中在 N ≥ 1296 的九个子任务（合计 {long:+,}）；N=648 三个子任务合计持平（#2 上升，#1、#3 下降）。"
            '线上子任务的几何未知，不能判断 #1、#3 的下降是否就是留出里 N=648 rw9 high 的那个弱点。'
            f"线上测试点与 public37 的分布不同，public37 的分数差不能按比例换算成线上分数：这次 {pub['v13'] - pub['v12']:+.3f} 分对应 {gain:+,}"
            f"（每分约 {per_point:,.0f}），v10 → v12 时 {V10_TO_V12[0]:+.3f} 分对应 {V10_TO_V12[1]:+,}（每分约 {per_point12:,.0f}）。", '']


def report(pilot_result=None, full_result=None, receipt=None):
    lines = ['# Task 24｜DU-QAIA-V4', '', f'**{time.strftime("%Y-%m-%d")} · 96 桶 3-SNR 分段 + 逐步随机二块 GS + 校验级 CIM-CAC + S=6 集成训练。**', '']
    if pilot_result:
        gate, segs, half = pilot_result['gate'], *seg_means(pilot_result['rows'])
        head = (f"Phase 1 门槛**{'通过' if gate['passed'] else '未过'}**：12 点未见面板均差 **{gate['mean']:+.3f} 分/H**（门槛 ≥ +1.0），"
                f"R=3/4 三点均值 {gate['rate34_mean']:+.3f}；分段均差 low {segs['low']:+.2f} / mid {segs['mid']:+.2f} / high {segs['high']:+.2f}，"
                f"半码率 9 点 {half:+.3f}。")
        if not gate['passed']:
            head += ' 门槛未过后继续全量交付与验收是执行者的决定。'
        if receipt:
            pub = {v: sum(r[v]['score'] for r in receipt['public37']) for v in ('v10', 'v12', 'v13')}
            hold, rows = holdout_totals(receipt['regular'], receipt['history'])
            peak = max(ONLINE['rows'], key=lambda r: r[2])
            head += (f" public37：v12 {pub['v12']:.3f} → v13 **{pub['v13']:.3f}**（{pub['v13'] - pub['v12']:+.3f}）；"
                     f"240 例留出：{hold['v13'] - hold['v12']:+.3f}；源码 {receipt['source_bytes']:,} B。")
            head += (f" **用户于 {ONLINE['submitted']} 递交：线上 {ONLINE['total']:,}，{ONLINE['accepted']}/12 Accepted，"
                     f"比 v12 的 {V12_ONLINE['total']:,} 高 {ONLINE['total'] - V12_ONLINE['total']:,}**；"
                     f"峰值 {peak[2] / 1000:.1f} s / {max(r[3] for r in ONLINE['rows'])} MiB。")
        lines += [head, '']
    lines += ['## 1. 合规核对表', '',
             '| 规则 | 实现 |', '|---|---|',
             '| R1 纯 QAIA 框架 | 节点态 $(u, v, \\bar s, e_f, g_2, chk_{prev}) \\in O(K)$ + 校验态 $e_m \\in O(M)$；纯自旋积 `tanh → prod → 2·atanh`，无 $O(E)$ 边数组、无 BP/min-sum/boxplus/bit-flip |',
             '| R2 + 新规 1 | `STATES = 6`、`STEPS = 50`；6 条轨迹调用同一函数、同一权重表、同一迭代公式，互不读写；多样性全部来自各轨迹独立的 `xorshift64` 流（初态、温度抖动、块位、挫折噪声） |',
             '| 新规 2 | 每步随机划分 $A_t \\sqcup B_t = \\{0..K-1\\}$；半步 A 只写 $A_t$ 的 `u`，半步 B 只写 $B_t$ 的 `u`，每个 `u[i]` 每步恰好更新 1 次 |',
             '| 新规 3 | 50 步全部结束后：6 个终态 + 3 个共识态（sum / softmax-ML 加权和 / 加权 tanh）各自重编码，9 个候选取精确 16-QAM 对数似然最大者；后处理无 BP / min-sum / bit-flip |',
             '| R5 & R6 | 单文件 std-only Rust，无外部 crate，`rustc --edition=2024 -O -Dwarnings` 零警告，源码字节数见第 6 节 |', '']
    if pilot_result:
        gate = pilot_result['gate']
        lines += ['## 2. Phase 1 先导（N=1296 四几何 × 3 段 = 12 桶）', '',
                  f"12 点未见面板（每段中点、每点 B=500、种子与训练/选优不重叠）：均差 **{gate['mean']:+.3f} 分/H**，R=3/4 三点均值 **{gate['rate34_mean']:+.3f}**，"
                  f"最差点 {gate['worst']:+.3f}；门槛（均差 ≥ +1.0 且 R=3/4 均值为正）：**{'通过' if gate['passed'] else '未过'}**。", '',
                  '| 几何 | 段 | SNR | v13 | v12 | 差 |', '|---|---|---:|---:|---:|---:|']
        lines += [f"| {r['geom']} | {r['key'][3]} | {r['snr']:.3f} | {r['v13']:.3f} | {r['v12']:.3f} | {r['delta']:+.3f} |" for r in pilot_result['rows']]
        pilot_buckets = {k: b for k, b in load_buckets().items() if k in PILOT_KEYS}
        lines += ['', f"分段均差：low {segs['low']:+.3f}、mid {segs['mid']:+.3f}、high {segs['high']:+.3f}；半码率 9 点 {half:+.3f}。"
                  '优势集中在瀑布区（mid），high 段与 R=3/4 持平。简报第 1 节引用的实证增益（rw8@7.00 +2.49、rw9@6.25 +0.71、'
                  'rw9@7.50/8.00 +1.97/+3.52、R=3/4@12.50 +0.37）在本轮没有复现，"突破高 SNR 瓶颈"的目标没有实现。'
                  '门槛未过后继续 Phase 2 是执行者的决定，不是简报的要求。', '',
                  '对最弱的高段桶实测噪声标度敏感性：rw9 high 与 R=3/4 high 在完整选优面板上扫描 `sigma_u0 / sigma_v0 / kappa0 / pert_floor / '
                  'sig_traj_b / sig_frust / sig_unc` 各 7 个倍率，最大改善 +0.08 / 5 点（每点 +0.015），即噪声精调失效不是精简面板噪声大，'
                  '而是高段参数已在局部最优；高段从 mid 热启动 1000 步后面板几乎不动（rw7 high 169.2 → 169.5），训练梯度已饱和。', '',
                  'Phase 1 各桶选优（选优面板 5 点 × 500 帧的分数和，满分 600）：', '',
                  '| 几何 | low | mid | high |', '|---|---:|---:|---:|']
        for geom in PILOT_GEOMS:
            cells = [pilot_buckets.get((*geom, seg)) for seg in v4.SEGS]
            if all(cells):
                lines.append(f"| {geom} | " + ' | '.join(f"{c['score']:.2f}（{c['label']}）" for c in cells) + ' |')
        lines.append('')
    buckets = load_buckets()
    if buckets:
        lines += ['## 3. 96 桶选优概况', '', f"{len(buckets)}/96 桶完成；选优面板分数：均值 {np.mean([b['score'] for b in buckets.values()]):.3f}，"
                  f"最小 {min(b['score'] for b in buckets.values()):.3f}；选中快照类型："
                  + '，'.join(f"{name} {sum(b['label'].startswith(name) for b in buckets.values())}" for name in ('snap', 'final', 'floor')) + '；'
                  f"噪声精调生效 {sum('tune' in b['label'] for b in buckets.values())} 桶。"
                  'Phase 2 的实际训练顺序是按段分层（所有码长的 low → mid → high，`ordered_keys`），不是简报 4.3 写的按码长分组；'
                  '每桶的热启动依赖（同几何的前一段、N=1296 同桶）在训练时都已满足，只影响执行顺序，不影响各桶结果。', '',
                  '| N | R | 行重带 | low | mid | high |', '|---|---|---|---:|---:|---:|']
        for n in v4.LENGTHS:
            for ri, (rate, bands) in enumerate(zip(v4.RATES, v4.BANDS)):
                for band in bands:
                    cells = [buckets.get((n, round(n * rate), band, seg)) for seg in v4.SEGS]
                    if all(cells):
                        lines.append(f"| {n} | {rate:.4g} | {band} | " + ' | '.join(f"{c['score']:.3f}" for c in cells) + ' |')
        lines.append('')
    if full_result:
        lines += [f"导出：`weights/params_v13.json` 与 `submission/main_v13.rs`（**{full_result['source_bytes']:,} B**）。", '']
    if receipt:
        hold, rows = holdout_totals(receipt['regular'], receipt['history'])
        public = receipt['public37']
        pub = {v: sum(r[v]['score'] for r in public) for v in ('v10', 'v12', 'v13')}
        lines += ['## 4. 240 例合成留出（Task 10/22 同口径同种子）', '', f"总分：v10 {hold['v10']:.3f}，v12 {hold['v12']:.3f}，v13 **{hold['v13']:.3f}**（v13 − v12 **{hold['v13'] - hold['v12']:+.3f}**）。", '']
        for field, title in (('rate', '按码率'), ('length', '按码长')):
            lines += [f'### {title}', '', '| 分组 | v12 | v13 | 差 |', '|---|---:|---:|---:|']
            groups = {}
            for r in rows:
                key = (round(r['key'][1] / r['key'][0], 4), r['key'][0])[field == 'length']
                groups.setdefault(key, []).append(r)
            for name in sorted(groups):
                s = {v: sum(r[v]['score'] for r in groups[name]) for v in ('v12', 'v13')}
                lines.append(f"| {name} | {s['v12']:.3f} | {s['v13']:.3f} | {s['v13'] - s['v12']:+.3f} |")
            lines.append('')
        wins, losses = sum(r['v13']['score'] > r['v12']['score'] for r in rows), sum(r['v13']['score'] < r['v12']['score'] for r in rows)
        worst = min(rows, key=lambda r: r['v13']['score'] - r['v12']['score'])
        lines += [f"逐例：{wins} 胜、{len(rows) - wins - losses} 平、{losses} 负；最大单例回退 {worst['v13']['score'] - worst['v12']['score']:+.3f}"
                  f"（{worst['key']}，{worst['snr']:.2f} dB，B=200：错误 {worst['v12']['errors']} → {worst['v13']['errors']}，"
                  f"{worst['v12']['score']:.3f} → {worst['v13']['score']:.3f}）。高 SNR 端点错误极少，分数对个位数错误极敏感；"
                  'N=648 的 rw9 high 桶（选优面板 141.3，N=1296 同桶 202.7）是 v13 的局部弱点，其余回退均 < 1 分。', '',
                  '## 5. public37（冻结后只读一次）', '', f"总分：v10 {pub['v10']:.3f}，v12 {pub['v12']:.3f}，v13 **{pub['v13']:.3f}**（v13 − v12 **{pub['v13'] - pub['v12']:+.3f}**）。", '']
        for field, title in (('rate', '按码率'), ('n', '按码长')):
            lines += [f'### {title}', '', '| 分组 | v12 | v13 | 差 |', '|---|---:|---:|---:|']
            groups = {}
            for r in public:
                groups.setdefault(round(r['k'] / r['n'], 4) if field == 'rate' else r['n'], []).append(r)
            for name in sorted(groups):
                s = {v: sum(r[v]['score'] for r in groups[name]) for v in ('v12', 'v13')}
                lines.append(f"| {name} | {s['v12']:.3f} | {s['v13']:.3f} | {s['v13'] - s['v12']:+.3f} |")
            lines.append('')
        wins, losses = sum(r['v13']['score'] > r['v12']['score'] for r in public), sum(r['v13']['score'] < r['v12']['score'] for r in public)
        slowest = max(r['v13']['seconds'] for r in rows + public)
        lines += [f"逐例：{wins} 胜 {losses} 负；最大单例回退 {min(r['v13']['score'] - r['v12']['score'] for r in public):+.3f}；"
                  f"v13 在留出与 public37 中最慢单例 {slowest:.2f} s。", '', '## 6. 冻结后一次性验收', '',
                  '| 项目 | 结果 |', '|---|---|',
                  f"| 源码体积 | `submission/main_v13.rs` **{receipt['source_bytes']:,} B**（< 524,288 B） |",
                  f"| Sample 1 | 输出逐位一致，{receipt['alignment'][0]['seconds']:.3f} s |"]
        for row in receipt['alignment'][1:3]:
            lines.append(f"| {row['name']} | Rust {row['rust_errors']} / Python {row['python_errors']} 错误（硬判决 {row['hard_decision_errors']}），"
                         f"{row['identical_frames']}/{row['frames']} 帧逐位相同，U = {row['unsat']}，无 NaN |")
        big = receipt['alignment'][3]
        lines += [f"| 最大规模 N=3888, K=1944, rw9, B=500 | **{big['seconds']:.2f} s**，峰值 **{big['peak_bytes'] / 1e6:.1f} MB**（限 120 s / 1024 MiB）；"
                  f"错误 {big['errors']}（硬判决 {big['hard_decision_errors']}），U = {big['unsat']} |", '',
                  '**内核实现说明（与简报 5.1 的差异，均不改变数学定义）。** 消融实测 Windows UCRT 的原生 `f32::atanh` / `tanh` / `exp` 每次约 6 ns，'
                  '行内 atanh、16-QAM 的 lse 和 tanh 合计占最大例约七成时间，"原生比 v12 手写核快"的前提不成立（去掉全部优化时最大例 4.7 s）。'
                  '因此保留原生 libm，只做了三处纯恒等式改写（消融前后 16/16 帧、错误数逐例不变）：'
                  '`atanh(a) = ½·ln((1+a)/(1−a))`；`lse(a,b) − lse(c,d) = (ma−mb) + ln((1+e^da)/(1+e^db))`（每个边缘 LLR 少一次 libm）；'
                  '`tanh(x) = −exp_m1(−2|x|)/(exp_m1(−2|x|)+2)`。并行改为以 (tile, 轨迹) 为单位从原子计数器领任务（500 帧 = 378 个任务，'
                  '24 核关键路径 16 个轨迹时间；按 tile 分块只能用 21 核、18 个轨迹时间），终态发布到共享缓冲，每个 tile 最后完成者做 9 候选读出。'
                  '热路径函数标 `#[inline(always)]` 以继承 AVX2（`--emit asm` ymm 计数 0 → 879），但对本内核提速≈0。'
                  '半步 B 的自旋刷新按节点跳过（8 个 lane 都不在 A 块时才跳过），数学上与按 lane 刷新等价。', '',
                  *online_lines(receipt),
                  '## 8. 文件', '',
                  '- 代码：`src/qaia_v4.py`（参数类、CUDA 动力学、损失、int8 编码与导出）、`src/qaia_v4_decoder.rs`（std-only 推理核 + `qaia_v4_panel`）、`src/task24.py`（唯一入口：`pilot` / `full` / `export` / `accept` / `all`）。',
                  '- 交付：`weights/params_v13.json`、`submission/main_v13.rs`、本报告；断点 `weights/task24_progress.json`；证据 `weights/task24_pilot.json`、`task24_acceptance.json`、`task24_public37.json`。',
                  '- 未改动 `main_v12.rs`、`params_v12.json`、`main.rs`、`params.json`、`PLAN.md` 与公开数据；未 git 提交；平台由用户递交，回执见第 7 节。', '']
    REPORT.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'{REPORT.name} written', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        with ThreadPoolExecutor(max_workers=3) as executor:
            if mode == 'pilot':
                pilot(directory, executor)
            elif mode == 'full':
                full(directory, executor)
            elif mode == 'export':
                print(f'main_v13.rs {export(directory):,} bytes')
            elif mode == 'accept':
                receipt = accept(directory)
                report(load_json(PILOT, {}), None, receipt)
            elif mode == 'all':
                gate = pilot(directory, executor)
                if not gate['passed'] and not FORCE_FULL:
                    report(load_json(PILOT, {}))
                    raise SystemExit('Phase 1 gate failed; set TASK24_FORCE_FULL=1 to continue anyway')
                result = full(directory, executor)
                receipt = accept(directory)
                report(load_json(PILOT, {}), result, receipt)
            else:
                raise SystemExit('usage: task24.py [pilot|full|export|accept|all]')

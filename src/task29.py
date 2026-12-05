"""Task 29 phases. The pilot uses the Task 25 synthetic panel and frozen baselines."""
from __future__ import annotations

import argparse
import base64
import ctypes as ct
import gc
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

import qaia_v6 as v6
import task25 as t25
from probe_t28 import CLIFF_POINTS, low_cycle
from task6 import encode_h_llr
from verify_task10 import dense_bits

v5, v4, t24, t21, ev = v6.v5, v6.v4, t25.t24, t25.t21, t25.ev
DEVICE, PILOT_KEYS = t25.DEVICE, t25.PILOT_KEYS
W = v6.WEIGHTS
PROGRESS, PILOT, PARAMS = (W / n for n in ('task29_progress.json', 'task29_pilot.json', 'params_v15.json'))
REPORT = W / 'TASK29_PILOT_REPORT.md'
SOURCE = v6.ROOT / 'submission/main_v15.rs'
ACCEPT, PUBLIC, FINAL_REPORT = (W / n for n in ('task29_acceptance.json', 'task29_public37.json', 'TASK29_REPORT.md'))
TRAIN_SEED, SELECT_SEED = 29261201, 29261202
FRAMES, REFRESH, TAU = 500, 8, .015
LIMIT = 524_288
MAX_FIXTURE = '3888 rw9 B=500 maximum'
SELECTION_FRAMES = 500
RUST = ('rustc', *t24.RUST_FLAGS)
say, SAMPLE, SAMPLE_ANS = t25.say, t25.SAMPLE, t25.SAMPLE_ANS


def load(path, default=None):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default


def save(path, data):
    atomic_bytes(path, (json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode('utf-8'))


def atomic_bytes(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + '.', suffix='.tmp', delete=False) as f:
        f.write(content)
    Path(f.name).replace(path)


@contextmanager
def phase_lock():
    """Prevent two invocations from writing the same phase receipts."""
    kernel = ct.WinDLL('kernel32', use_last_error=True)
    kernel.CreateMutexW.argtypes = [ct.c_void_p, ct.c_int, ct.c_wchar_p]
    kernel.CreateMutexW.restype = ct.c_void_p
    kernel.WaitForSingleObject.argtypes = [ct.c_void_p, ct.c_ulong]
    kernel.WaitForSingleObject.restype = ct.c_ulong
    kernel.ReleaseMutex.argtypes = kernel.CloseHandle.argtypes = [ct.c_void_p]
    lock = kernel.CreateMutexW(None, 0, r'Local\UC26WC1.Task29')
    if not lock:
        raise ct.WinError(ct.get_last_error())
    owned = False
    try:
        owned = kernel.WaitForSingleObject(lock, 0) in (0, 0x80)
        if not owned:
            raise RuntimeError('another Task 29 invocation is active')
        yield
    finally:
        if owned:
            kernel.ReleaseMutex(lock)
        kernel.CloseHandle(lock)


def encode(params):
    return base64.b64encode(v6.encode_bucket(params)).decode('ascii')


def bank_of(doc):
    bank = {(c['N'], c['K'], c['band'], c['snr_band']): c['encoded'] for c in doc['configs']}
    if bank.keys() != set(v6.KEYS):
        raise ValueError('expected the 96 canonical buckets')
    return bank


def carrier_bank():
    doc = v5.loads(W / 'params_v14.json')
    if doc['use_post']:
        raise ValueError('frozen v14 must use the original ten candidates')
    return {key: encode(v6.upgrade_from_v5(base64.b64decode(value))) for key, value in bank_of(doc).items()}


def cuts_for(n, k, seg):
    if 2*k == n:
        return (120, 240, 360, 480) if seg in ('mid', 'high') else (120, 240, 360)
    if 3*k == 2*n:
        return (120, 240)
    return (90, 180)


def training_pool(key, builder):
    n, k, band, _ = key
    width = int(band[2:])  # one pad column on regular rows, filled by the widest irregular row
    rng = np.random.default_rng(np.random.SeedSequence([TRAIN_SEED, v4.KEYS.index(key)]))
    pool, cycles = [], {'LowFour': [], 'greedy': [], 'irregular': []}

    def greedy(m, k, degree, width, rng):
        return low_cycle(m, k, degree, width, rng, candidates=2)

    for i in range(8):
        families = [('LowFour', builder), ('greedy', greedy)]
        if i % 2 == 1:
            families.append(('irregular', builder))
        for family, build in families:
            idx, _, _, c4 = t24.topology(key[:3], rng, build, family == 'irregular')
            rows, weights = t21.p_rows_of(idx, k)
            degree = np.bincount(rows[rows < k], minlength=k).astype(np.float32)
            rows = np.ascontiguousarray(rows[:, :width])
            geo = tuple(torch.as_tensor(x, device=DEVICE) for x in (rows, weights, degree))
            pool.append((family, geo))
            cycles[family].append(c4)
    return pool, cycles


@torch.no_grad()
def capture_miner(inputs, geo, params, draws):
    buffers = tuple(tuple(x.clone() for x in group) for group in (inputs, geo, draws))
    static_params = {k: x.detach().clone() for k, x in params.items()}
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        u, _ = v6.dynamics(*buffers[0], *buffers[1], static_params, buffers[2])

    def replay(inputs, geo, params, draws):
        for old, new in zip(buffers, (inputs, geo, draws), strict=True):
            for dst, src in zip(old, new, strict=True):
                dst.copy_(src)
        if params is not None:
            for k, x in params.items():
                static_params[k].copy_(x)
        graph.replay()
        return u.clone()

    return replay


def train_bucket(key, builder, carrier):
    started = time.perf_counter()
    n, k, _, seg = key
    m = n - k
    pool_size = 512 if seg == 'high' else 256
    batch = min(24 if seg == 'high' else 20, t25.BATCH[n] if n >= 1944 else 24)
    chunk = min(64, 64 * 1296 // n)
    chunk = max(d for d in (8, 16, 32, 64) if d <= chunk)
    cuts = cuts_for(n, k, seg)
    steps = cuts[-1]
    seed = TRAIN_SEED + v4.KEYS.index(key)
    pool, cycles = training_pool(key, builder)
    rate = v4.rate_index(k / n)
    levels = torch.as_tensor(v4.sd._PAM4_LEVELS, dtype=torch.float32, device=DEVICE)
    info = torch.arange(k, device=DEVICE)
    par = torch.arange(k, n, device=DEVICE)
    stats = torch.zeros(4, dtype=torch.int64, device=DEVICE)
    updates_by_family = Counter()
    model = v6.Model(v6.decode_bucket(base64.b64decode(carrier)), device=DEVICE)
    rates = ((.001, .0001), (.003, .0003))
    lr = [torch.tensor(lo, device=DEVICE) for lo, _ in rates]
    opt = torch.optim.Adam([dict(params=group.parameters(), lr=x) for group, x in zip((model.raw, model.added), lr)],
                           fused=True, capturable=True)
    infer = None

    @torch.no_grad()
    def replenish(step):
        nonlocal infer
        block = step // REFRESH
        frame_seed = seed + 20_000 + block * 1000
        torch.manual_seed(frame_seed)
        gen = torch.Generator(device=DEVICE).manual_seed(frame_seed + 17)
        family, support = pool[block % len(pool)]
        updates_by_family[family] += min(REFRESH, steps - step)
        L, ell, truth, snr = t25.generate_pool(pool_size, n, k, support[0], v4.seg_range(k/n, seg), levels)
        delta = ((snr - v4.SNR_MID[rate]) * .5).clamp(-2., 2.)
        geo = (*support, info, par)
        draws = v6.random_draws(L, k, m, gen)
        params = model.effective()
        terminal = []
        for i in range(0, pool_size, chunk):
            sl = slice(i, i+chunk)
            tracks = slice(i*v6.STATES, (i+chunk)*v6.STATES)
            noise = tuple(x[tracks] if x.ndim == 2 else x[:, tracks] for x in draws)
            inputs = L[sl], ell[sl], delta[sl]
            if infer is None:
                infer = capture_miner(inputs, geo, params, noise)
            terminal.append(infer(inputs, geo, params if i == 0 else None, noise))
        pick, valid, counts = t25.mining(torch.cat(terminal), truth, ell, geo[0], batch)
        stats.add_(counts)
        tracks = (pick[:, None] * v6.STATES + torch.arange(v6.STATES, device=DEVICE)).flatten()
        chosen = tuple(x.index_select(0 if x.ndim == 2 else 1, tracks) for x in draws)
        return (L[pick], ell[pick], delta[pick], truth[pick], valid), geo, chosen

    data, geo, draws = replenish(0)
    static = data, tuple(x.clone() for x in geo), draws

    def update():
        (L, ell, delta, truth, valid), geo, draws = static
        opt.zero_grad(set_to_none=False)
        _, trace = v6.dynamics(L, ell, delta, *geo, model.effective(), draws,
                               collect=tuple(range(v6.STEPS-4, v6.STEPS)), checkpoint=True)
        winner = 0.
        for weight, u in zip((.04, .06, .10, .80), trace, strict=True):
            signed = u * (1. - 2. * truth[:, None])
            ber = (.75 * torch.sigmoid(-4. * signed) + .25 * torch.sigmoid(-1.5 * signed)).mean(-1)
            winner = winner + weight * TAU * (math.log(v6.STATES) - torch.logsumexp(-ber / TAU, dim=1))
        loss = (1e-4 + (winner * valid).sum() / valid.sum().clamp_min(1)).log()
        loss.backward()
        t24.clip_grad_norm_graph_safe(model.parameters(), max_norm=5.)
        opt.step()
        model.project()
        return loss.detach()

    # Warmup counts as the first Adam step. Capture records the operations for subsequent replays.
    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        first = update()
    torch.cuda.current_stream().wait_stream(warm)
    first = float(first)
    if not math.isfinite(first):
        raise RuntimeError(f'nonfinite initial loss for {key}')
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss = update()
    snapshots = {}
    say(f'  CUDA Graph Adam captured in {time.perf_counter()-started:.1f}s, {steps} updates')
    for i in range(1, steps):
        if i % REFRESH == 0:
            for old, new in zip(static, replenish(i), strict=True):
                for dst, src in zip(old, new, strict=True):
                    dst.copy_(src)
        for value, (lo, hi) in zip(lr, rates, strict=True):
            value.fill_(hi + .5 * (lo - hi) * (1 + math.cos(math.pi * i / (steps - 1))))
        graph.replay()
        count = i + 1
        if count in cuts:
            final = float(loss)
            snapshot = model.snapshot()
            if not math.isfinite(final) or any(not np.isfinite(x).all() for x in snapshot.values()):
                raise RuntimeError(f'nonfinite checkpoint at {key} update {count}')
            snapshots[f'step_{count}'] = encode(snapshot)
            say(f'  {count}/{steps} loss {final:.5f}, {time.perf_counter()-started:.1f}s')
    if {int(s['step']) for s in opt.state.values()} != {steps}:
        raise RuntimeError(f'incorrect Adam update count for {key}')
    names = ('positive_gap_failures', 'correct_low_margin_fill', 'excluded_negative_gap', 'masked_slots')
    meta = dict(updates=steps, snapshots=list(cuts), graph_adam=True, tau=TAU, lr=rates, batch=batch,
                pool_frames=pool_size, refresh=REFRESH, training_seed=seed, training_c4=cycles,
                updates_by_family=dict(updates_by_family), initial_loss=first, final_loss=final,
                ohfm=dict(zip(names, stats.tolist(), strict=True)), seconds=time.perf_counter()-started)
    del graph, infer, opt, update, model
    gc.collect()
    torch.cuda.empty_cache()
    return snapshots, meta


class Panel:
    """Same native kernel as the submission, with an offline input for one encoded bucket."""

    def __init__(self, directory):
        path = directory / 'qaia_v6.dll'
        template = v6.ROOT / 'src/qaia_v6_decoder.rs'
        subprocess.run([*t24.RUST, template, '-o', path], check=True)
        self.lib = ct.CDLL(str(path))
        self.run = self.lib.qaia_v6_panel
        self.run.argtypes = [ct.c_size_t]*4 + [ct.c_float] + [ct.c_void_p]*4
        self.run.restype = None

    def predict(self, n, k, b, stride, snr, packed, llr, encoded):
        data = np.frombuffer(base64.b64decode(encoded, validate=True), np.uint8)
        if len(data) != v6.BUCKET_BYTES:
            raise ValueError('invalid bucket size')
        output = np.empty((b, n), dtype=np.uint8)
        self.run(n, k, b, stride, snr, data.ctypes.data, packed.ctypes.data, llr.ctypes.data, output.ctypes.data)
        return output

    def score(self, case, encoded):
        *args, truth = t24.V4Panel.pack(case)
        start = time.perf_counter()
        pred = self.predict(*args, encoded)
        errors = int(np.count_nonzero(pred[:, :truth.shape[1]] != truth))
        return dict(errors=errors, score=t24.score(errors / truth.size), seconds=time.perf_counter()-start)


def run_buckets(keys, builder, panel, carriers):
    doc = load(PROGRESS, {'schema': list(v6.SCHEMA), 'buckets': {}})
    if doc['schema'] != list(v6.SCHEMA):
        raise ValueError('incompatible task29 progress schema')
    buckets = doc['buckets']
    for key in keys:
        text = t24.key_text(key)
        if text in buckets:
            continue
        say(f'TRAIN {len(buckets)+1}/96 {key}')
        pending = doc.get('pending', {}).get(text)
        if pending is None:
            snapshots, training = train_bucket(key, builder, carriers[key])
            pending = dict(candidates={'step_0': carriers[key], **snapshots}, training=training)
            doc.setdefault('pending', {})[text] = pending
            save(PROGRESS, doc)
        candidates = pending['candidates']
        cases = t24.selection_cases(key, builder, seed=SELECT_SEED, b=SELECTION_FRAMES)
        scores = {tag: [panel.score(case, blob)['score'] for case in cases] for tag, blob in candidates.items()}
        means = {tag: sum(values) / len(values) for tag, values in scores.items()}
        chosen = max(means, key=means.get)  # step_0 comes first and retains any exact tie
        gap = means[chosen] - means['step_0']
        buckets[text] = dict(encoded=candidates[chosen], chosen=chosen, training=pending['training'], selection=scores,
                             selection_mean=means, selection_gap_vs_v14=gap)
        del doc['pending'][text]
        save(PROGRESS, doc)
        say(f'SELECT {key} {chosen} {gap:+.5f} points/H vs Step-0')
    return buckets


def compile_bank(directory, name, bank):
    source = directory / f'{name}.rs'
    payload = v6.render(bank)
    if len(payload) >= LIMIT:
        raise ValueError(f'oversized V6 source ({len(payload)} B)')
    source.write_bytes(payload)
    exe = source.with_suffix('.exe')
    subprocess.run([*RUST, source, '-o', exe], check=True)
    return exe, len(payload)


def raw_fixture(case, *, generator=False):
    n, k, H, data = t25.raw_case(case)
    if generator:
        G = np.concatenate((np.eye(k, dtype=np.uint8), H[:, :k].T), axis=1)
        data += dense_bits(G)
    return k, H, case[5], case[4], data


def fixtures(builder):
    _, k, _, snr, h, llr, _ = ev.parse_input_text(SAMPLE.decode())
    yield 'Sample 1', k, h, llr.astype(np.float32), snr, SAMPLE
    case = t21.synthetic_case((648, 324, 'rw8'), 6.9, 21261299, builder, True, 16)
    yield '648 rw8 B=16 systematic', *raw_fixture(case)
    data = v4.sd.sample_batch(48, .5, 16, snr_db=6., rng=np.random.default_rng(3), d_info=4)
    h = data['H'].copy()
    h[0] ^= h[1]
    if v4.eliminate(h) is not None:
        raise RuntimeError('fixture must use N-spin fallback')
    llr = data['llr'].astype(np.float32)
    yield '48 B=16 non-systematic', 24, h, llr, 6., encode_h_llr(48, 24, 6., h, llr)
    case = t21.synthetic_case((3888, 1944, 'rw9'), 7.5, t21.UNSEEN_SEED, builder, False, 500)
    yield MAX_FIXTURE, *raw_fixture(case, generator=True)


def fixture_key(H, k, snr):
    return v4.choose_config(H.shape[1], k, float(H.sum() / len(H)), snr)


def bits(output, shape):
    out = np.fromstring(output.decode('ascii'), dtype=np.uint8, sep=' ').reshape(shape)
    if np.any(out > 1):
        raise ValueError('nonbinary decoder output')
    return out


def parity_failures(H, decoded):
    failed = np.zeros(len(decoded), dtype=bool)
    for row in H:
        failed |= np.bitwise_xor.reduce(decoded[:, np.flatnonzero(row)], axis=1).astype(bool)
    return int(failed.sum())


@torch.no_grad()
def step0_states(H, L, snr, before, after):
    geo = v4.geometry(H)
    L = torch.from_numpy(L[:8])
    ell = v4.channel_terms(L, snr)
    n, m, k = H.shape[1], len(H), geo['k']
    delta = np.clip((float(np.float32(snr)) - v4.SNR_MID[v4.rate_index((n-m)/n)]) * .5, -2., 2.)
    rows, weights, degree, info = map(torch.as_tensor, (geo['p_rows'], geo['w'], geo['d'], geo['info']))
    par = None if geo['par'] is None else torch.as_tensor(geo['par'])
    inputs = L, ell, L.new_full((len(L), 1), delta), rows, weights, degree, info, par
    params = lambda p: {name: torch.as_tensor(val, dtype=torch.float32) for name, val in p.items()}
    draws = v5.xorshift_draws(0, len(L), k, m)
    old, trace_old = v5.dynamics(*inputs, params(before), draws, collect=v5.STEPS)
    new, trace_new = v6.dynamics(*inputs, params(after), draws, collect=(0,))
    return dict(frames=len(L), first_step_max_abs=float((trace_old[0] - trace_new[0]).abs().max()),
                terminal_max_abs=float((old - new).abs().max()))


def activation_bank(bank, keys):
    out = dict(bank)
    gains = dict(eta_hvp=.032, c_f=.97, c_v=.24, eps_hvp=.021, gamma_hvp_echo=.29,
                 inv_ucap=.012, w_fe=.021, eps_fe=.17, p_chi=1.03, g_nl=.021, c_nl=.94)
    for key in keys:
        data = base64.b64decode(bank[key])
        base = v6.upgrade_from_v5(data[:v6.V5_CURVE_BYTES] + data[len(v6.CURVES)*v6.STRIDE:])
        base.update({name: np.full(v6.STEPS, value, np.float32) for name, value in gains.items()})
        out[key] = encode(base)
    return out


def native_verification(directory, builder, carriers, v14):
    torch.set_num_threads(4)
    zero, size = compile_bank(directory, 'task29_carrier', carriers)
    active_bank = activation_bank(carriers, v6.KEYS)
    active, _ = compile_bank(directory, 'task29_active', active_bank)
    original = bank_of(v5.loads(W / 'params_v14.json'))
    for key in v6.KEYS:
        raw = base64.b64decode(carriers[key])
        assert raw[:v6.V5_CURVE_BYTES] + raw[len(v6.CURVES)*v6.STRIDE:] == base64.b64decode(original[key])
    checks = []
    for name, k, H, llr, snr, raw in fixtures(builder):
        key = fixture_key(H, k, snr)
        old = v5.decode_bucket(base64.b64decode(original[key]))
        zero_params = v6.decode_bucket(base64.b64decode(carriers[key]))
        active_params = v6.decode_bucket(base64.b64decode(active_bank[key]))
        zero_states = step0_states(H, llr, snr, old, zero_params)
        old_out, old_secs, _ = t24.run_rust(v14, raw)
        old_bits = bits(old_out, llr.shape)
        # Time the native executables in isolation. Wall time includes process and dense stdin/stdout.
        with patch.dict(os.environ, {'QAIA_THREADS': '1'}):
            zero_out, zero_secs, zero_mem = t24.run_rust(zero, raw)
            active_out, active_secs, active_mem = t24.run_rust(active, raw)
        device = DEVICE if len(llr) >= 500 and torch.cuda.is_available() else 'cpu'
        checks_for = dict(name=name, bucket=list(key), frames=len(llr), n=llr.shape[1], reference_device=str(device),
                          step_0=zero_states, v14_seconds_default_threads=old_secs)
        # CUDA index_add otherwise can accumulate in a different order on each invocation.
        deterministic = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            for variant, params, out, secs, mem in (('carrier', zero_params, zero_out, zero_secs, zero_mem),
                                                     ('active', active_params, active_out, active_secs, active_mem)):
                rust = bits(out, llr.shape)
                ref = v6.reference(H, llr, snr, params, device=device, chunk=32 if len(llr) >= 500 else 8)
                result = dict(python_mismatches=int((rust != ref).sum()),
                              mismatch_frames=int(np.any(rust != ref, axis=1).sum()),
                              parity_failed_frames=parity_failures(H, rust), wall_seconds=secs, peak_rss_bytes=mem)
                if variant == 'carrier':
                    result['frozen_v14_mismatches'] = int((rust != old_bits).sum())
                if name == 'Sample 1':
                    result['sample_mismatches'] = int((rust != bits(SAMPLE_ANS, llr.shape)).sum())
                checks_for[variant] = result
        finally:
            torch.use_deterministic_algorithms(deterministic)
        checks.append(checks_for)
        say('ALIGN', checks_for)
    return dict(source_bytes=size, buckets=len(carriers), bucket_bytes=v6.BUCKET_BYTES, rust_flags=list(RUST[1:]),
                rust_version=subprocess.check_output(['rustc', '--version'], text=True).strip(),
                cpu=platform.processor(), rust_threads=1, rss='Windows PeakWorkingSetSize', fixtures=checks)


def gate_for(rows, native):
    groups = {'overall': rows, 'high': [r for r in rows if r['key'][3] == 'high'],
              'rate34': [r for r in rows if 4*r['key'][1] == 3*r['key'][0]]}
    means = {name: {v: float(np.mean([r['v6']['score'] - r[v]['score'] for r in g])) for v in ('v14', 'v12')}
             for name, g in groups.items()}
    thresholds = dict(overall=.40, high=0.0, rate34=-.02)
    passed = {name: means[name]['v14'] >= threshold for name, threshold in thresholds.items()}
    wall = native['fixtures'][-1]['carrier']['wall_seconds']
    passed['single_thread_wall'] = wall <= 2.5
    passed['source_bytes'] = native['source_bytes'] < LIMIT
    passed['alignment'] = all(
        item['step_0']['first_step_max_abs'] == item['step_0']['terminal_max_abs'] == 0
        and item['carrier']['frozen_v14_mismatches'] == 0
        and all(item[v]['python_mismatches'] == item[v].get('sample_mismatches', 0) == 0
                for v in ('carrier', 'active'))
        and (item['name'] == '48 B=16 non-systematic'
             or all(item[v]['parity_failed_frames'] == 0 for v in ('carrier', 'active')))
        for item in native['fixtures'])
    return dict(passed=all(passed.values()), checks=passed, mean_delta=means, minimum_vs_v14=thresholds,
                max_wall_seconds=2.5, source_limit_exclusive=LIMIT)


def pilot_report(doc):
    native, gate = doc['native'], doc['gate']
    state = 'GO' if gate['passed'] else 'NO-GO'
    if gate.get('planner_override'):
        state = 'GO TO PHASE 2 (planner override)'
    lines = ['# Task 29A Phase 1 pilot', '', f'**{state}**', '',
             '## Synthetic Task 25 pilot panel', '',
             f'Each point used {doc["frames_per_point"]} paired synthetic frames and the frozen V14 and V12 executables. '
             f'The independent selection panel used five synthetic matrices per bucket, {SELECTION_FRAMES} frames each. '
             'A quantized candidate needed a strictly higher selection mean than the exact V14 Step-0 carrier.', '',
             '| N/K | Row band | Segment | SNR (dB) | Checkpoint | V6 | V14 | V12 | ΔV14 | ΔV12 |',
             '|---|---|---|---:|---|---:|---:|---:|---:|---:|']
    for row in doc['rows']:
        n, k, band, seg = row['key']
        a, b, c = (row[v]['score'] for v in ('v6', 'v14', 'v12'))
        lines.append(f'| {n}/{k} | {band} | {seg} | {row["snr"]:.3f} | {row["chosen"]} | '
                     f'{a:.3f} | {b:.3f} | {c:.3f} | {a-b:+.3f} | {a-c:+.3f} |')
    m34 = gate['mean_delta']['rate34']
    half_high = [r for r in doc['rows'] if r['key'][3] == 'high' and 2*r['key'][1] == r['key'][0]]
    high_gap = lambda v: float(np.mean([r['v6']['score'] - r[v]['score'] for r in half_high]))
    lines += ['', f'Across 12 points, V6 averaged {gate["mean_delta"]["overall"]["v12"]:+.3f} points/H vs V12. '
              f'The three rate-1/2 high-SNR points averaged {high_gap("v14"):+.3f} vs V14 and {high_gap("v12"):+.3f} vs V12. '
              f'The rate-3/4 points averaged {m34["v14"]:+.3f} vs V14 and {m34["v12"]:+.3f} vs V12.']
    lines.extend(['', 'Scores and differences are Eq. (8) points/H. The R=3/4 regular training graphs have information degree 2. '
                  'CUDA Graph Adam used the sharp Best-of-6 loss at τ=0.015 and refreshed OHFM every 8 updates. '
                  'Each bucket trained on eight LowFour and eight greedy regular graphs, plus four irregular graphs. '
                  'The progress receipt records the exact update counts and independent selection scores.', '',
                  '## Native Rust verification', '',
                  f'The 96-bucket source measured **{native["source_bytes"]:,} B** with {v6.BUCKET_BYTES:,} B per bucket. '
                  f'It compiled with `rustc {" ".join(native["rust_flags"])}` and zero warnings. '
                  'Wall time covers process startup and stdin/stdout. Peak RSS is Windows peak working set. '
                  'Each Rust run used one decoding thread. The active fixture schedules use fixed synthetic, nonzero M3 gains.', '',
                  '| Fixture | Schedule | Python bit mismatches | Frozen V14 bit mismatches | Parity failures (frames) | Wall (s) | Peak RSS (MiB) |',
                  '|---|---|---:|---:|---:|---:|---:|'])
    for item in native['fixtures']:
        for v in ('carrier', 'active'):
            r = item[v]
            lines.append(f'| {item["name"]} | {v} | {r["python_mismatches"]} | {r.get("frozen_v14_mismatches", "–")} | '
                         f'{r["parity_failed_frames"]} | {r["wall_seconds"]:.6f} | {r["peak_rss_bytes"]/2**20:.3f} |')
    step0_max = max(max(item['step_0'][key] for key in ('first_step_max_abs', 'terminal_max_abs')) for item in native['fixtures'])
    sample = native['fixtures'][0]
    lines += ['', f'Sample 1 answer mismatches were {sample["carrier"]["sample_mismatches"]} for the carrier and '
              f'{sample["active"]["sample_mismatches"]} for the active schedule. The maximum Step-0 absolute difference '
              f'across first-step and terminal state checks was {step0_max:.9g}. '
              'Those checks covered up to eight frames per fixture, and the frozen V14 hard-output comparison covered every frame.', '',
              '## Phase 1 gate', '', '| Check | Measured | Threshold | Result |', '|---|---:|---:|---|']
    verdict = lambda check: 'PASS' if gate['checks'][check] else 'FAIL'
    for group, label in (('overall', 'All 12 points ΔV14'), ('high', 'High SNR ΔV14'), ('rate34', 'R=3/4 ΔV14')):
        lines.append(f'| {label} | {gate["mean_delta"][group]["v14"]:+.4f} | '
                     f'≥ {gate["minimum_vs_v14"][group]:+.2f} | {verdict(group)} |')
    lines += [f'| 3888 rw9 B=500 carrier single-thread wall | {native["fixtures"][-1]["carrier"]["wall_seconds"]:.6f} s | ≤ 2.5 s | {verdict("single_thread_wall")} |',
              f'| 96-bucket source | {native["source_bytes"]:,} B | < {LIMIT:,} B | {verdict("source_bytes")} |',
              f'| Native alignment and Step-0 identity | {verdict("alignment")} | Exact | {verdict("alignment")} |', '']
    if gate.get('planner_override'):
        lines += ['## Planner override', '',
                  'The original gate checks and measured values are retained above.', '',
                  *[f'- {reason}' for reason in gate['planner_override_rationale']], '']
    atomic_bytes(REPORT, ('\n'.join(lines) + '\n').encode('utf-8'))


def pilot(directory, builder, panel, carriers):
    partial = load(PILOT, {})
    if 'gate' in partial:
        pilot_report(partial)
        say('PILOT', partial['gate'])
        return
    buckets = run_buckets(PILOT_KEYS, builder, panel, carriers)
    exes = {v: t25.compile_decoder(directory, v) for v in ('v12', 'v14')}
    if 'native' not in partial:
        partial['native'] = native_verification(directory, builder, carriers, exes['v14'])
        save(PILOT, partial)
    rows = partial.setdefault('rows', [])
    seen = {tuple(row['key']) for row in rows}
    for point in t24.pilot_cases(builder, b=FRAMES):
        key, case = point['key'], point['data']
        if key in seen:
            continue
        selected = buckets[t24.key_text(key)]
        frozen = t25.compare_systematic(case, exes)
        row = dict(key=list(key), snr=point['snr'], chosen=selected['chosen'],
                   v6=panel.score(case, selected['encoded']), **frozen)
        rows.append(row)
        save(PILOT, partial)
        say('PILOT', key, {v: round(row[v]['score'], 5) for v in ('v6', 'v14', 'v12')})
    if len(rows) != len(PILOT_KEYS):
        raise RuntimeError('incomplete 12-point pilot panel')
    partial.update(schema=list(v6.SCHEMA), frames_per_point=FRAMES, pilot_seed=t24.PILOT_SEED,
                   training_seed=TRAIN_SEED, selection_seed=SELECT_SEED, gpu=torch.cuda.get_device_name(DEVICE),
                   torch_version=torch.__version__, gate=gate_for(rows, partial['native']))
    save(PILOT, partial)
    pilot_report(partial)
    say('PILOT GATE', partial['gate'])


def require_go():
    if not load(PILOT, {}).get('gate', {}).get('passed'):
        raise RuntimeError('this phase requires a Phase 1 GO')


def export(directory):
    progress = load(PROGRESS, {}).get('buckets', {})
    bank = {key: progress[t24.key_text(key)]['encoded'] for key in v6.KEYS if t24.key_text(key) in progress}
    _, size = compile_bank(directory, 'main_v15', bank)
    doc = dict(zip(v4.SCHEMA_FIELDS, v6.SCHEMA, strict=True), use_post=False, configs=[
        dict(N=n, K=k, R=k/n, band=band, snr_band=seg, encoded=bank[n, k, band, seg]) for n, k, band, seg in v6.KEYS])
    source = v6.render(bank)
    if (SOURCE.exists() and SOURCE.read_bytes() != source) or (PARAMS.exists() and load(PARAMS) != doc):
        raise FileExistsError('existing V15 freeze differs from the selected buckets')
    if not PARAMS.exists():
        save(PARAMS, doc)
    if not SOURCE.exists():
        atomic_bytes(SOURCE, source)
    say(f'EXPORT {size:,} B, zero warnings')


def accept(directory, builder):
    params = v6.loads(PARAMS)
    if params['use_post']:
        raise ValueError('frozen V15 must use the original ten candidates')
    bank = bank_of(params)
    source = SOURCE.read_bytes()
    if source != v6.render(bank):
        raise ValueError('frozen weights and source disagree')
    if len(source) >= LIMIT:
        raise ValueError(f'oversized V6 source ({len(source)} B)')
    report = load(ACCEPT, {})
    report['source_bytes'] = len(source)
    if PUBLIC.exists() and report.get('public_started'):
        public = load(PUBLIC)
        if len(public) != 37:
            raise RuntimeError('incomplete saved public37 receipt')
    elif report.get('public_started') or PUBLIC.exists():
        raise RuntimeError('public37 was already started or has an existing receipt')
    else:
        exes = {v: t25.compile_decoder(directory, v) for v in ('v12', 'v14', 'v15')}
        if 'synthetic' not in report:
            checks = []
            for name, k, H, llr, snr, raw in fixtures(builder):
                p = v6.decode_bucket(base64.b64decode(bank[fixture_key(H, k, snr)]))
                with patch.dict(os.environ, {'QAIA_THREADS': '1'}):
                    final, seconds, peak = t24.run_rust(exes['v15'], raw)
                pred = bits(final, llr.shape)
                ref = v6.reference(H, llr, snr, p, device=DEVICE if torch.cuda.is_available() else 'cpu')
                mismatches = int((ref != pred).sum())
                parity = parity_failures(H, pred)
                if mismatches or (parity and name != '48 B=16 non-systematic') or (
                        name == 'Sample 1' and (pred != bits(SAMPLE_ANS, llr.shape)).any()):
                    raise RuntimeError(f'frozen V15 alignment failed for {name}')
                check = dict(name=name, bits_compared=pred.size, mismatches=mismatches, parity_failed_frames=parity,
                             seconds=seconds, peak_rss=peak)
                if name == MAX_FIXTURE:
                    with patch.dict(os.environ):
                        os.environ.pop('QAIA_THREADS', None)
                        _, default_seconds, default_peak = t24.run_rust(exes['v15'], raw)
                    check.update(seconds_default_threads=default_seconds, peak_rss_default_threads=default_peak)
                checks.append(check)
            regular, historical = t21.holdouts(builder, exes)
            if (len(regular), len(historical)) != (128, 112):
                raise RuntimeError('incomplete Task 25 holdout panel')
            cliff = []
            for i, (n, k, rw, snr, _) in enumerate(CLIFF_POINTS[:3]):
                for j in range(4):
                    case = t21.synthetic_case((n, k, f'rw{rw}'), snr, 29261250 + 4*i+j, low_cycle, False, FRAMES)
                    cliff.append(dict(n=n, k=k, rw=rw, snr=case[4], c4=case[3], **t25.compare_systematic(case, exes)))
            if len(cliff) != 12:
                raise RuntimeError('incomplete low-four cliff holdout panel')
            report['synthetic'] = dict(alignment=checks, regular=regular, historical=historical, cliff=cliff)
            save(ACCEPT, report)
        report['public_started'] = True
        save(ACCEPT, report)
        public = []
        for name, raw, parsed, truth in ev.iter_public37():
            n, k, b, snr = parsed[:4]
            public.append(dict(name=name, n=n, k=k, b=b, snr=snr, **t24.compare(raw, n, k, truth, exes)))
        if len(public) != 37:
            raise RuntimeError('public37 did not return all 37 cases')
        save(PUBLIC, public)
    report['public_complete'] = True
    save(ACCEPT, report)
    acceptance_report(report, public)


def acceptance_report(report, public):
    versions = ('v12', 'v14', 'v15')
    synthetic = report['synthetic']
    lines = [
        '# Task 29 acceptance', '', '## Decoder compliance', '',
        '1. Six independent trajectories use shared bucket parameters and equations with separate initial states and '
        '`xorshift64` streams. Readout combines their terminal states after the last update.',
        '2. Each trajectory uses 50 synchronous full-vector updates with one write to `u` per step. The '
        'first-order parity force and analytic second-order HVP are separate terms in the same update.',
        '3. Persistent dynamics state is limited to nodes and checks.',
        '4. With `USE_POST=false`, readout ranks six hard outputs and four soft averages in one pass. '
        'The objective uses exact paired 16-QAM likelihood, with systematic re-encoding on the systematic path '
        'and an unsatisfied-check penalty on the non-systematic N-spin path.', '',
        '## Native alignment, timing and size', '',
        f'The 96-bucket frozen source uses **{report["source_bytes"]:,} B** of the {LIMIT:,} B limit. '
        f'It compiled with `rustc {" ".join(RUST[1:])}` and zero warnings. Wall times include process startup '
        'and stdin/stdout. RSS is Windows peak working set. The default-thread run uses the same maximum fixture '
        'with `QAIA_THREADS` unset.', '',
        '| Fixture | Bits compared | Python bit mismatches | Parity-failed frames | 1-thread wall (s) | '
        '1-thread RSS (MiB) | Default wall (s) | Default RSS (MiB) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for check in synthetic['alignment']:
        default_wall = default_rss = '\u2013'
        if 'seconds_default_threads' in check:
            default_wall = f'{check["seconds_default_threads"]:.6f}'
            default_rss = f'{check["peak_rss_default_threads"]/2**20:.3f}'
        lines.append(f'| {check["name"]} | {check.get("bits_compared", "–")} | {check["mismatches"]} | '
                     f'{check["parity_failed_frames"]} | {check["seconds"]:.6f} | {check["peak_rss"]/2**20:.3f} | '
                     f'{default_wall} | {default_rss} |')
    lines += ['', '## Synthetic holdouts', '', 'Totals are sums of per-case Eq. (8) points/H.', '',
              '| Panel | Cases | V12 total | V14 total | V15 total | V15 \u2212 V14 |',
              '|---|---:|---:|---:|---:|---:|']
    regular, historical = synthetic['regular'], synthetic['historical']
    for name, rows in (('Task 25 holdout', regular + historical), ('Regular subset', regular),
                       ('Historical subset', historical), ('Low-four high-SNR cliff holdout', synthetic['cliff'])):
        v12, v14, v15 = (sum(row[v]['score'] for row in rows) for v in versions)
        lines.append(f'| {name} | {len(rows)} | {v12:.3f} | {v14:.3f} | {v15:.3f} | {v15-v14:+.3f} |')
    lines += ['', '## Post-freeze public37', '',
              'The frozen decoders were evaluated in one read-only pass. Scores are Eq. (8) points/H.', '',
              '| Case | N/K | Frames | SNR (dB) | V12 | V14 | V15 |', '|---|---|---:|---:|---:|---:|---:|']
    for row in public:
        scores = ' | '.join(f'{row[v]["score"]:.3f}' for v in versions)
        lines.append(f'| {row["name"]} | {row["n"]}/{row["k"]} | {row["b"]} | {row["snr"]:.3f} | {scores} |')
    totals = ' | '.join(f'{sum(row[v]["score"] for row in public):.3f}' for v in versions)
    lines.append(f'| **Total ({len(public)} cases)** | | | | {totals} |')
    atomic_bytes(FINAL_REPORT, ('\n'.join(lines) + '\n').encode('utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', required=True, choices=('pilot', 'train', 'export', 'accept'))
    parser.add_argument('--start', type=int, help='inclusive zero-based index in the 96-bucket bank')
    parser.add_argument('--end', type=int, help='exclusive index in the 96-bucket bank')
    args = parser.parse_args()
    if args.phase != 'train' and (args.start is not None or args.end is not None):
        parser.error('--start/--end are for --phase train')
    start = 0 if args.start is None else args.start
    end = len(v6.KEYS) if args.end is None else args.end
    if not 0 <= start <= end <= len(v6.KEYS):
        parser.error('expected 0 <= start <= end <= 96')
    if args.phase != 'pilot':
        require_go()
    if args.phase in ('pilot', 'train') and not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the Task 29 training phases')
    with phase_lock(), tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
        directory = Path(temporary)
        if args.phase == 'export':
            export(directory)
        else:
            builder = t24.LowFour(directory)
            if args.phase == 'accept':
                accept(directory, builder)
            else:
                panel, carriers = Panel(directory), carrier_bank()
                if args.phase == 'pilot':
                    pilot(directory, builder, panel, carriers)
                else:
                    run_buckets(v6.KEYS[start:end], builder, panel, carriers)


if __name__ == '__main__':
    main()

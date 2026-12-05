"""Task 22 driver: DU-TAP-LQA v2 pilot, all-bucket training and one-shot acceptance.

Reuses the synthetic data, CUDA training loop and Rust panel from task21.py. The
pilot must clear its unseen-panel gate before the 64-bucket run; public data are
read only by accept(), after the weights and exported source are frozen.
"""
from __future__ import annotations

import math
import os
import pathlib
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

import eval as ev
import qaia_infer as qi
import tap_lqa as tl
import task21 as t21
from task10 import LowFour
from task13 import PanelKernel

ROOT = tl.ROOT
WEIGHTS = tl.WEIGHTS
SUB = ROOT / 'submission'
PILOT_GEOMS = t21.PILOT
PILOT_KEYS = [(*geom, half) for geom in PILOT_GEOMS for half in ('low', 'high')]
TRAINED = WEIGHTS / 'task22_pilot_trained.json'
TRAIN_LOG = WEIGHTS / 'task22_training.json'
CALIBRATION = WEIGHTS / 'task22_calibration.json'
PILOT_RESULT = WEIGHTS / 'task22_pilot.json'
PROGRESS = WEIGHTS / 'task22_progress.json'
ACCEPTANCE = WEIGHTS / 'task22_acceptance.json'
PUBLIC = WEIGHTS / 'task22_public37.json'
REPORT = WEIGHTS / 'TASK22_REPORT.md'
SELECT_SEED, UNSEEN_SEED = t21.SELECT_SEED, t21.UNSEEN_SEED
INIT_AXES = dict(t21.INIT_AXES, sfc_spread=(0., .5, 1., 1.5, 2., 2.5, 3.))
INIT_DEFAULT = dict(t21.INIT_DEFAULT, sfc_spread=0.)
DEVICE = torch.device('cuda')
# Resuming beyond the Phase 1 gate is an explicit decision: TASK22_RESTART=1 forces the
# weak-bucket restart, TASK22_FORCE_FULL=1 continues to Phase 2 even when the gate fails.
FORCE_RESTART = os.environ.get('TASK22_RESTART') == '1'
FORCE_FULL = os.environ.get('TASK22_FORCE_FULL') == '1'


def key_text(key):
    return str(tuple(key))


def opposite(key):
    return (*key[:3], 'high' if key[3] == 'low' else 'low')


def load_json(path, default):
    return qi.loads_params(path.read_text(encoding='utf-8')) if path.exists() else default


def save_progress(trained, rows, seconds):
    # `trained` and `rows` are keyed by the textual bucket name already.
    t21.write_json(PROGRESS, dict(seconds=seconds, trained=trained, rows=rows))


def load_progress(path):
    """Progress file; row keys written by an earlier driver version are tuples of characters."""
    doc = load_json(path, {})
    rows = {}
    for name, row in doc.get('rows', {}).items():
        # Older drivers applied str(tuple(key)) to textual keys, once or twice: undo every layer.
        for _ in range(4):
            try:
                parsed = eval(name)
            except (SyntaxError, NameError):
                break
            if isinstance(parsed, tuple) and len(parsed) == 4 and isinstance(parsed[0], int):
                rows[name] = row
                break
            if isinstance(parsed, tuple) and parsed and all(isinstance(c, str) and len(c) == 1 for c in parsed):
                name = ''.join(parsed)
    doc['rows'] = rows
    return doc


def evaluate_unseen(builder, tap, v10, banks, trained, selected, executor):
    """The same 14 synthetic points as Task 21; zero-shot points use N=1296 weights."""
    rows = []
    for case in t21.unseen_panel(builder, UNSEEN_SEED):
        route = tuple(case['route'])
        source = (1296, 648, route[2], route[3]) if route[0] == 3888 else route
        row = selected[source]
        paired = trained[key_text(opposite(source))] if row['mode'] else None
        errors = tap.evaluate([case['data']], row['params'], paired, row['mode'], row['spread'], executor)[0][1][0]
        v12 = t21.case_score(errors, route[1], 500)
        v10_score, v10_errors = t21.v10_evaluate(v10, banks, route, [case['data']], executor)
        rows.append(dict(geom=case['geom'], snr=case['snr'], route=route, zero_shot=bool(case.get('zero_shot')),
                         v12=v12, v10=v10_score, delta=v12 - v10_score,
                         v12_errors=errors, v10_errors=v10_errors[0], mode=row['mode'], spread=row['spread']))
    return rows


def gate_of(unseen):
    zero = [r['delta'] for r in unseen if r['zero_shot']]
    mean = float(np.mean([r['delta'] for r in unseen]))
    return dict(mean_delta=mean, zero_shot=zero,
                passed=bool(mean >= 2.0 and all(d >= 1.2 for d in zero)))


def select_bucket(tap, cases, dynamics, paired, executor, high):
    """Search of the six-lane initialization, brackets and cross-band count.

    The initialization is tuned with the unpaired lanes; the other cross-band counts
    are then compared at that initialization, and the winning count is refined once."""
    modes = ((0, 2, 3, 4) if high else (0, 2)) if paired is not None else (0,)
    best = None
    for params in dynamics:
        def score_of(mode, choice):
            return tap.evaluate(cases, t21.with_init(params, choice), paired, mode, choice['spread'], executor)[0][0]

        def search(mode, start):
            choice, cache = dict(start), {}

            def value(current):
                cache_key = tuple(sorted(current.items()))
                if cache_key not in cache:
                    cache[cache_key] = score_of(mode, current)
                return cache[cache_key]

            current = value(choice)
            for axis, values in INIT_AXES.items():
                for v in values:
                    trial = choice | {axis: v}
                    merit = value(trial)
                    if merit > current:
                        choice, current = trial, merit
            return current, choice

        current, choice = search(modes[0], INIT_DEFAULT)
        scores = {mode: score_of(mode, choice) for mode in modes[1:]}
        scores[modes[0]] = current
        mode = max(scores, key=lambda m: scores[m])
        refined = -math.inf
        if mode != modes[0]:
            refined, choice2 = search(mode, choice)
            if refined >= scores[mode]:
                choice = choice2
        final = tl.quantize_params(dict(t21.with_init(params, choice), ensemble_mode=float(mode), k_blocks=0.))
        row = dict(score=max(scores[mode], refined), k_blocks=0, mode=mode,
                   spread=choice['spread'], init=choice, params=final)
        if best is None or row['score'] > best['score']:
            best = row
    return best


def train_one(tap, cases, key, start, steps, lr0, device, builder, executor, floor=None):
    geo = t21.geometry_bank(key[:3], 0, qi.CONFIG_KEYS.index(key), builder, device)
    geo['key'], geo['batch'] = key, t21.BATCH[key[0]]
    return t21.train_select(tap, cases, geo, start, key[3], steps, device, lr0=lr0, repeats=2,
                            executor=executor, floor=floor, log=print)


def pilot(directory):
    """Eight N=1296 buckets, one weak-bucket restart if needed, and the hard gate."""
    started = time.perf_counter()
    print(f'Task 22 phase 1 | {torch.cuda.get_device_name(DEVICE)}', flush=True)
    builder = LowFour(directory)
    (Path(directory) / 'tap').mkdir()
    (Path(directory) / 'v10').mkdir()
    tap = t21.TapPanel(Path(directory) / 'tap')
    v10 = PanelKernel(Path(directory) / 'v10')
    banks = t21.v10_banks()
    trained = load_json(TRAINED, {})
    training = load_json(TRAIN_LOG, {})
    calibration = load_json(CALIBRATION, {})
    prepared, selection = {}, {}
    t21.SNAPSHOT = 200
    with ThreadPoolExecutor(max_workers=3) as executor:
        for key in PILOT_KEYS:
            cases = t21.selection_cases(qi.CONFIG_KEYS.index(key), key, builder, SELECT_SEED)
            prepared[key] = cases
            if str(key) not in calibration:
                params, choice = t21.calibrate(tap, t21.reduced_cases(cases), 0, executor, rounds=2)[:2]
                calibration[str(key)] = dict(choice=choice, params=params)
                t21.write_json(CALIBRATION, calibration)
            if f'{key}' not in trained:
                start = calibration[str(key)]['params']
                params, info = train_one(tap, cases, key, start, 1600, 5e-3, DEVICE, builder, executor, floor=start)
                trained[f'{key}'] = params
                training[f'{key}'] = info
                t21.write_json(TRAINED, trained)
                t21.write_json(TRAIN_LOG, training)
                print(f'TRAINED {key}: best snapshot {info["best_step"]}, score {info["score"]:.3f}', flush=True)
            if key[3] == 'high' and f'{key}:low-start' not in training:
                start = trained[f'{key[:3] + ("low",)}']
                params, info = train_one(tap, cases, key, start, 1000, 3e-3, DEVICE, builder, executor,
                                         floor=trained[f'{key}'])
                trained[f'{key}'] = params
                training[f'{key}:low-start'] = info
                t21.write_json(TRAINED, trained)
                t21.write_json(TRAIN_LOG, training)
                print(f'LOW-START {key}: best snapshot {info["best_step"]}, score {info["score"]:.3f}', flush=True)

        restarted = any(f'{key}:restart' in training for key in PILOT_KEYS)
        previous = load_json(PILOT_RESULT, {})
        if previous.get('gate') and (not FORCE_RESTART or restarted):
            # Same weights, same restart state: keep the recorded assessment.
            print(f'REUSE Phase 1 result {previous["gate"]}', flush=True)
            return previous, (builder, tap, v10, banks), trained, prepared

        def assess(keys=None):
            for key in (PILOT_KEYS if keys is None else keys):
                cases = prepared[key]
                params = trained[f'{key}']
                paired = trained[key_text(opposite(key))]
                selection[key] = select_bucket(tap, cases, [params, calibration[str(key)]['params']], paired, executor,
                                               key[3] == 'high')
                row = selection[key]
                paired_params = paired if row['mode'] else None
                row['counts'] = tap.evaluate(cases, row['params'], paired_params, row['mode'], row['spread'], executor)[0][1]
                row['v10'], row['v10_counts'] = t21.v10_evaluate(v10, banks, key, cases, executor)
                row['gain'] = row['score'] - row['v10']
                row.update(key=key)
                print(f'SELECT {key}: {row["score"]:.3f} vs v10 {row["v10"]:.3f} | mode {row["mode"]} '
                      f'spread {row["spread"]} sfc {row["init"]["sfc_spread"]}', flush=True)
            unseen = evaluate_unseen(builder, tap, v10, banks, trained, selection, executor)
            gate = gate_of(unseen)
            print(f'GATE {gate}', flush=True)
            return unseen, gate

        unseen, gate = assess()
        restart = []
        if not restarted and (FORCE_RESTART or 1.6 <= gate['mean_delta'] < 2.0):
            # One and only one weak-bucket restart: last-25-step supervision, lr 2e-3.
            per_bucket = {key: [] for key in PILOT_KEYS}
            for row in unseen:
                route = tuple(row['route'])
                source = (1296, 648, route[2], route[3]) if route[0] == 3888 else route
                per_bucket[source].append(row['delta'])
            weakest = sorted(PILOT_KEYS, key=lambda k: float(np.mean(per_bucket[k])))[:2]
            print(f'RESTART weakest buckets {weakest}', flush=True)
            t21.COLLECT = 25
            for key in weakest:
                params, info = train_one(tap, prepared[key], key, trained[f'{key}'], 1200, 2e-3, DEVICE, builder,
                                         executor, floor=trained[f'{key}'])
                trained[f'{key}'] = params
                training[f'{key}:restart'] = info
                restart.append(dict(key=key, **info))
                t21.write_json(TRAINED, trained)
                t21.write_json(TRAIN_LOG, training)
            unseen, gate = assess(weakest)
            t21.COLLECT = 20
        out = dict(recipe=dict(updates=1600, high_low_start=1000, batch=48, repeats=2, snapshot=200,
                               selection_frames=500, collect=20),
                   calibration=calibration, training=training, restart=restart,
                   selection=list(selection.values()), unseen=unseen, gate=gate,
                   seconds=time.perf_counter() - started)
    t21.write_json(PILOT_RESULT, out)
    return out, (builder, tap, v10, banks), trained, prepared


def ordered_full_keys():
    """N=1296 first (low before high), then the three cross-length transfers."""
    pilot_set = set(PILOT_KEYS)
    base = [k for k in qi.CONFIG_KEYS if k[0] == 1296 and k not in pilot_set]
    base.sort(key=lambda k: (qi.RATES.index(k[1] / k[0]), k[2], 0 if k[3] == 'low' else 1))
    rest = [k for n in (648, 1944, 3888) for k in qi.CONFIG_KEYS if k[0] == n]
    rest.sort(key=lambda k: (k[0], qi.RATES.index(k[1] / k[0]), k[2], 0 if k[3] == 'low' else 1))
    return base + rest


def full(directory, context=None, trained=None):
    """Fill the other eight N=1296 buckets, then transfer to 648/1944/3888."""
    if context is None:
        builder = LowFour(directory)
        (Path(directory) / 'tap').mkdir()
        (Path(directory) / 'v10').mkdir()
        tap = t21.TapPanel(Path(directory) / 'tap')
        v10 = PanelKernel(Path(directory) / 'v10')
        banks = t21.v10_banks()
    else:
        builder, tap, v10, banks = context
    trained = dict(load_json(TRAINED, {}) if trained is None else trained)
    progress = load_progress(PROGRESS)
    pilot_doc = load_json(PILOT_RESULT, {})
    rows = {key_text(row['key']): row for row in pilot_doc.get('selection', [])}
    if progress:
        trained.update(progress.get('trained', {}))
        rows.update(progress.get('rows', {}))
    started = time.perf_counter()
    seconds0 = float(progress.get('seconds', 0.))
    print(f'Task 22 phase 2 | {len(trained)} trained buckets, {len(rows)} selected at start', flush=True)
    with ThreadPoolExecutor(max_workers=3) as executor, ThreadPoolExecutor(max_workers=1) as selector:
        in_flight = []

        def finish(text, future):
            rows[text] = future.result()
            row = rows[text]
            print(f'BUCKET {row["key"]}: {row["score"]:.3f} vs v10 {row["v10"]:.3f} | mode {row["mode"]} '
                  f'spread {row["spread"]} sfc {row["init"]["sfc_spread"]} | {len(rows)}/64', flush=True)
            save_progress(trained, rows, seconds0 + time.perf_counter() - started)

        def flush(limit):
            # Keep at most `limit` selections running while the GPU trains the next buckets.
            while len(in_flight) > limit:
                finish(*in_flight.pop(0))

        def bucket_job(key, cases, candidates, paired, info):
            row = select_bucket(tap, cases, candidates, paired, executor, key[3] == 'high')
            row['counts'] = tap.evaluate(cases, row['params'], paired if row['mode'] else None,
                                         row['mode'], row['spread'], executor)[0][1]
            row['v10'], row['v10_counts'] = t21.v10_evaluate(v10, banks, key, cases, executor)
            row['gain'] = row['score'] - row['v10']
            row.update(key=key, training=info)
            return row

        # A low bucket's selection needs its paired high schedule, so each geometry trains
        # low then high before both selections are queued; selections overlap the next training.
        geometries = []
        for key in ordered_full_keys():
            if not geometries or geometries[-1] != key[:3]:
                geometries.append(key[:3])
        for geom in geometries:
            pending = {}
            for half in ('low', 'high'):
                key = (*geom, half)
                text = key_text(key)
                if text in rows:
                    continue
                n, k, band = geom
                cases = t21.selection_cases(qi.CONFIG_KEYS.index(key), key, builder, SELECT_SEED)
                if text in trained:
                    start = trained[text]
                elif n == 1296:
                    candidates = []
                    for name, params in trained.items():
                        try:
                            other = eval(name)
                        except (SyntaxError, NameError):
                            continue
                        if len(other) == 4 and other[0] == 1296 and other[1] == k and other[3] == half:
                            candidates.append((abs(int(other[2][2:]) - int(band[2:])), params))
                    if candidates:
                        start = min(candidates, key=lambda x: x[0])[1]
                    else:
                        start = t21.calibrate(tap, t21.reduced_cases(cases), 0, executor, rounds=1)[0]
                else:
                    # Cross-length transfer: the N=1296 bucket of the same rate, band and half.
                    start = trained[key_text((1296, round(1296 * k / n), band, half))]
                if n == 1296:
                    steps, lr0 = (700 if k / n == .75 else 1200), 5e-3
                else:
                    steps, lr0 = {648: (600, 3e-3), 1944: (500, 2.5e-3), 3888: (450, 2e-3)}[n]
                floor = start if n != 3888 else trained[key_text((1296, round(1296 * k / n), band, half))]
                if text in progress.get('trained', {}):
                    params, info = trained[text], dict(reused=True, snapshots=[])
                else:
                    params, info = train_one(tap, cases, key, start, steps, lr0, DEVICE, builder, executor, floor=floor)
                trained[text] = params
                save_progress(trained, rows, seconds0 + time.perf_counter() - started)
                pending[text] = (key, cases, [params] if start is params else [params, start], info)
            for text, (key, cases, candidates, info) in pending.items():
                paired = trained[key_text(opposite(key))]
                flush(1)
                in_flight.append((text, selector.submit(bucket_job, key, cases, candidates, paired, info)))
        flush(0)
    if len(rows) != 64:
        raise RuntimeError(f'expected 64 selected buckets, got {len(rows)}')
    configs = [dict(N=key[0], K=key[1], R=key[1] / key[0], band=key[2], snr_band=key[3],
                    params=rows[key_text(key)]['params']) for key in qi.CONFIG_KEYS]
    (WEIGHTS / 'params_v12.json').write_text(tl.document(configs), encoding='utf-8')
    source = tl.render(WEIGHTS / 'params_v12.json')
    if len(source) >= 524288:
        raise ValueError(f'generated source exceeds 512 KiB: {len(source)}')
    (SUB / 'main_v12.rs').write_bytes(source)
    subprocess = __import__('subprocess')
    exe = Path(directory) / 'main_v12.exe'
    subprocess.run(['rustc', '--edition=2024', '-O', '-Dwarnings', str(SUB / 'main_v12.rs'), '-o', str(exe)], check=True)
    print(f'EXPORT main_v12.rs {len(source):,} bytes, -Dwarnings passed; 64/64 buckets', flush=True)
    return dict(rows=rows, source_bytes=len(source))


def export_and_compile(directory, rows):
    """params_v12.json + main_v12.rs from the selected rows, built with the submission flags."""
    configs = [dict(N=key[0], K=key[1], R=key[1] / key[0], band=key[2], snr_band=key[3],
                    params=rows[key_text(key)]['params']) for key in qi.CONFIG_KEYS]
    (WEIGHTS / 'params_v12.json').write_text(tl.document(configs), encoding='utf-8')
    source = tl.render(WEIGHTS / 'params_v12.json')
    if len(source) >= 524288:
        raise ValueError(f'generated source exceeds 512 KiB: {len(source)}')
    (SUB / 'main_v12.rs').write_bytes(source)
    exe = Path(directory) / 'main_v12.exe'
    __import__('subprocess').run(['rustc', '--edition=2024', '-O', '-Dwarnings', str(SUB / 'main_v12.rs'), '-o', str(exe)], check=True)
    return len(source)


def strengthen(directory):
    """Re-train the eight R=3/4 buckets with the Phase 1 recipe, re-export, and re-run the
    synthetic 240-case holdout. Every trained bucket keeps its current weights as the floor;
    public37 is not read."""
    builder = LowFour(directory)
    (Path(directory) / 'tap').mkdir()
    (Path(directory) / 'v10').mkdir()
    tap = t21.TapPanel(Path(directory) / 'tap')
    v10 = PanelKernel(Path(directory) / 'v10')
    banks = t21.v10_banks()
    progress = load_progress(PROGRESS)
    trained, rows = progress['trained'], progress['rows']
    calibration = load_json(CALIBRATION, {})
    t21.SNAPSHOT, t21.COLLECT = 200, 20
    base = (1296, 972, 'rw7')
    keys = [(*base, half) for half in ('low', 'high')]
    keys += [(n, round(n * .75), 'rw7', half) for n in (648, 1944, 3888) for half in ('low', 'high')]
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=3) as executor:
        cases = {key: t21.selection_cases(qi.CONFIG_KEYS.index(key), key, builder, SELECT_SEED) for key in keys}
        for half in ('low', 'high'):
            key = (*base, half)
            if str(key) not in calibration:
                params, choice = t21.calibrate(tap, t21.reduced_cases(cases[key]), 0, executor, rounds=2)[:2]
                calibration[str(key)] = dict(choice=choice, params=params)
                t21.write_json(CALIBRATION, calibration)
            params, info = train_one(tap, cases[key], key, calibration[str(key)]['params'], 1600, 5e-3, DEVICE, builder,
                                     executor, floor=trained[key_text(key)])
            trained[key_text(key)] = params
            if half == 'high':
                params, info = train_one(tap, cases[key], key, trained[key_text((*base, 'low'))], 1000, 3e-3, DEVICE,
                                         builder, executor, floor=trained[key_text(key)])
                trained[key_text(key)] = params
            print(f'STRONG {key}: score {info["score"]:.3f} (snapshot {info["best_step"]})', flush=True)
        for n in (648, 1944, 3888):
            for half in ('low', 'high'):
                key = (n, round(n * .75), 'rw7', half)
                steps, lr0 = {648: (600, 3e-3), 1944: (500, 2.5e-3), 3888: (450, 2e-3)}[n]
                params, info = train_one(tap, cases[key], key, trained[key_text((*base, half))], steps, lr0, DEVICE, builder,
                                         executor, floor=trained[key_text(key)])
                trained[key_text(key)] = params
                print(f'STRONG {key}: score {info["score"]:.3f} (snapshot {info["best_step"]})', flush=True)
        for key in keys:
            paired = trained[key_text(opposite(key))]
            row = select_bucket(tap, cases[key], [trained[key_text(key)]], paired, executor, key[3] == 'high')
            row['counts'] = tap.evaluate(cases[key], row['params'], paired if row['mode'] else None,
                                         row['mode'], row['spread'], executor)[0][1]
            row['v10'], row['v10_counts'] = t21.v10_evaluate(v10, banks, key, cases[key], executor)
            row['gain'] = row['score'] - row['v10']
            row.update(key=key, training=dict(reinforced=True))
            rows[key_text(key)] = row
            print(f'STRONG SELECT {key}: {row["score"]:.3f} vs v10 {row["v10"]:.3f} | mode {row["mode"]} '
                  f'spread {row["spread"]} sfc {row["init"]["sfc_spread"]}', flush=True)
        save_progress(trained, rows, float(progress.get('seconds', 0.)) + time.perf_counter() - started)
    size = export_and_compile(directory, rows)
    print(f'EXPORT main_v12.rs {size:,} bytes, -Dwarnings passed', flush=True)
    size, exes = t21.compile_all(Path(directory))
    regular, history = t21.holdouts(builder, exes)
    return dict(source_bytes=size, regular=regular, history=history, seconds=time.perf_counter() - started)


def nspin_acceptance(exe):
    """One generic non-systematic matrix through the actual executable and Python reference."""
    import synth_data as sd
    data = sd.sample_batch(48, .5, 16, snr_db=6., rng=np.random.default_rng(3), d_info=4)
    h = data['H'].copy()
    h[0] ^= h[1]
    assert tl.eliminate(h) is None
    raw = t21.raw_input(48, 24, 6., h, data['llr'].astype(np.float32))
    result, seconds, peak = t21.run_rust(exe, raw)
    cpu = __import__('subprocess').run([sys.executable, tl.__file__, '--main', str(WEIGHTS / 'params_v12.json')],
                                      input=raw, capture_output=True, check=True, cwd=str(ROOT / 'src'), timeout=3600)
    mismatch = sum(a != b for a, b in zip(result.split(), cpu.stdout.split(), strict=True))
    return dict(name='non-systematic 48/24/B=16', bits=len(result.split()), mismatches=mismatch,
                rust_seconds=seconds, rust_peak_bytes=peak)


def group_totals(rows, field):
    groups = {}
    for row in rows:
        value = row[field] if field == 'key' else row.get(field)
        if field == 'rate':
            value = round(row['key'][1] / row['key'][0], 4) if 'key' in row else round(row['k'] / row['n'], 4)
        if field == 'length':
            value = row['key'][0] if 'key' in row else row['n']
        groups.setdefault(str(value), []).append(row)
    return {name: {v: sum(r[v]['score'] for r in group) for v in ('v10', 'v12')} for name, group in sorted(groups.items())}


def accept(directory, builder=None):
    """One frozen acceptance pass; public37 is read only once."""
    if ACCEPTANCE.exists() or PUBLIC.exists():
        raise FileExistsError('Task 22 acceptance is already sealed')
    t21.PUBLIC = PUBLIC
    size, exes = t21.compile_all(Path(directory))
    builder = LowFour(Path(directory)) if builder is None else builder
    receipt = dict(source_bytes=size, alignment=t21.alignment(builder, exes), nspin=nspin_acceptance(exes['v12']))
    regular, history = t21.holdouts(builder, exes)
    receipt.update(regular=regular, history=history, zero_error=t21.zero_error(builder, exes))
    t21.write_json(ACCEPTANCE, receipt)
    print('FROZEN: one read-only public37 pass', flush=True)
    receipt['public37'] = t21.public_once(exes)
    t21.write_json(ACCEPTANCE, receipt)
    return receipt


def report(pilot_result=None, full_result=None, receipt=None):
    """One concise report covering the bug fixes, gates and any frozen acceptance results."""
    lines = ['# Task 22｜DU-TAP-LQA v2', '', '## Bug 修复与实现', '',
             '- PAM-4 反演：`expm1(y) + 3` 改为 `expm1(y) + 4`（Python 与 Rust 同步）。',
             '- 训练 SNR 四分层：每层宽度改为 `(hi-lo)/4`，不再覆盖到桶外。',
             '- 16-QAM 外信息：`h_i = clamp(c_ext_qam*(u-ch_prev), ±18)`，`ch_prev` 是上一步实际信道项。',
             '- high 桶去掉 `cw_ber.clamp_max(0.08)`，log-BER 地板改为 `0.15/(b_s*K)`。',
             '- v2 新增 7 组步场与 `e_f/g2/ch_prev` 状态；27×50+11=1361 个 fp16 字/桶，固定同步 Jacobi。',
             '- 一次 K/N-spin 一致性检查：终态 384/384 与 4608/4608 字相同，输出与错误数一致。', '']
    if pilot_result:
        gate = pilot_result['gate']
        lines += ['## Phase 1', '', f"未见面板均分差 **{gate['mean_delta']:+.4f} 分/H**，零样本 "
                  f"{gate['zero_shot'][0]:+.4f} / {gate['zero_shot'][1]:+.4f}；"
                  f"门槛（均分 ≥ +2.00 且零样本均 ≥ +1.2）：**{'通过' if gate['passed'] else '未过'}**。", '',
                  '| 点 | SNR | v12 | v10 | 差 |', '|---|---:|---:|---:|---:|']
        for r in pilot_result['unseen']:
            lines.append(f"| {r['geom']} | {r['snr']:.2f} | {r['v12']:.3f} | {r['v10']:.3f} | {r['delta']:+.3f} |")
        lines += ['', '阶段 2/3 ' + ('已继续执行。' if gate['passed'] else '未执行。'), '']
    if full_result is None and receipt and PROGRESS.exists():
        full_result = dict(rows=load_progress(PROGRESS)['rows'], source_bytes=receipt['source_bytes'])
    if full_result:
        rows = list(full_result['rows'].values())
        gains = [r['gain'] for r in rows]
        lines += ['## Phase 2', '', f"64/64 桶完成；选优面板增益均值 {np.mean(gains):+.3f}，最小 {np.min(gains):+.3f}；"
                  f"导出源码 {full_result['source_bytes']:,} B。", '']
    if receipt:
        public = receipt['public37']
        holdout = [*receipt['regular'], *receipt['history']]
        total = {v: sum(r[v]['score'] for r in public) for v in ('v10', 'v12')}
        zero = {v: sum(r[v]['score'] >= 99.999 for r in receipt['zero_error']) for v in ('v10', 'v12')}
        holdout_total = {v: sum(r[v]['score'] for r in holdout) for v in ('v10', 'v12')}
        lines += ['## 验收', '', f"240-case holdout 总分：v10 {holdout_total['v10']:.3f}，v12 {holdout_total['v12']:.3f}；"
                  f"public37 总分：v10 {total['v10']:.3f}，v12 {total['v12']:.3f}；"
                  f"高 SNR 零误码 case 数：v10 {zero['v10']}，v12 {zero['v12']}。", '',
                  '### 240-case holdout 按码率', '', '| R | v10 | v12 | 差 |', '|---|---:|---:|---:|']
        for name, values in group_totals(holdout, 'rate').items():
            lines.append(f"| {name} | {values['v10']:.3f} | {values['v12']:.3f} | {values['v12']-values['v10']:+.3f} |")
        lines += ['', '### 240-case holdout 按码长', '', '| N | v10 | v12 | 差 |', '|---|---:|---:|---:|']
        for name, values in group_totals(holdout, 'length').items():
            lines.append(f"| {name} | {values['v10']:.3f} | {values['v12']:.3f} | {values['v12']-values['v10']:+.3f} |")
        lines += ['', '### 按码率（public37）', '', '| R | v10 | v12 | 差 |', '|---|---:|---:|---:|']
        for name, values in group_totals(public, 'rate').items():
            lines.append(f"| {name} | {values['v10']:.3f} | {values['v12']:.3f} | {values['v12']-values['v10']:+.3f} |")
        lines += ['', '### 最大规模与通用回退', '']
        for row in [*receipt['alignment'], receipt['nspin']]:
            lines.append(f"- {row}")
    REPORT.write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'pilot'
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        if mode == 'pilot':
            result, context, trained, _ = pilot(directory)
            if result['gate']['passed'] or FORCE_FULL:
                full_result = full(directory, context, trained)
                receipt = accept(directory, context[0])
                report(result, full_result, receipt)
            else:
                report(result)
        elif mode == 'full':
            pilot_result = load_json(PILOT_RESULT, {})
            if not pilot_result.get('gate', {}).get('passed'):
                raise RuntimeError('Phase 1 gate has not passed')
            full_result = full(directory)
            report(pilot_result, full_result)
        elif mode == 'accept':
            receipt = accept(directory)
            report(load_json(PILOT_RESULT, {}), None, receipt)
        elif mode == 'strengthen':
            result = strengthen(directory)
            t21.write_json(WEIGHTS / 'task22_holdout_r2.json', result)
            print(f'STRENGTHEN done in {result["seconds"] / 60:.1f} min', flush=True)
        elif mode == 'report':
            report(load_json(PILOT_RESULT, {}))
        else:
            raise SystemExit('usage: task22.py [pilot|full|accept|report]')

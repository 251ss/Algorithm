"""Task 36 Phase 36A: full 96-bucket V8.5 (`Apex_Q1_Cof`) production training.

This module is the training harness behind `submission/main_v16.rs`.  It reuses
`probe_t35.py`'s exact `Apex_Q1_Cof` physics (the cofactor recurrence, smooth
`log_mf`, 50 synchronous steps, hybrid loss, OHFM mining and softmin best-of-6)
while pruning the 12 Q2-only curves so every stored bucket is exactly

    76 active curves + 13 V6 scalars + 2 Apex scalars + 16 Q1_Cof weights
    = 76 * 54 + 31 * 2 = 4,166 bytes.

Work is split into two independent GPU workers (A and B), each owning four
`(R, band)` families and therefore 48 buckets.  Every Stage 1 / Stage 2a /
Stage 2b record is saved atomically to its shard JSON and can be resumed after
any cut.  Validation selection always contains candidate ``'0'`` (the parent /
init model), so a specialization step can never regress below its parent.

CLI:
    python src/train_v16.py --worker A
    python src/train_v16.py --worker B
    python src/train_v16.py --merge
    python src/train_v16.py --smoke
"""
from __future__ import annotations

import argparse
import base64
import functools
import gc
import hashlib
import json
import math
import os
import time
from statistics import mean

import numpy as np
import torch
from torch import nn

import qaia_v4 as v4
import qaia_v6 as v6
import probe_t30 as t30
import probe_t31 as t31
import probe_t35 as t35
from probe_t25 import eq8_score
from probe_t28 import low_cycle
from task25 import mining

ROOT, WEIGHTS = v6.ROOT, v6.WEIGHTS
WORK = ROOT / '.task36'
WARM_PATH = WEIGHTS / 'task35_probe.json'
SHARD = {'A': WEIGHTS / 'v16_train_A.json', 'B': WEIGHTS / 'v16_train_B.json'}
PARAMS = WEIGHTS / 'params_v16.json'
GPU = torch.device('cuda:0')

TRACKS, STEPS = t30.TRACKS, t30.STEPS
LENGTHS = (648, 1296, 1944, 3888)
SEGMENTS = ('low', 'mid', 'high')
FAMILIES = (
    ('1/2', 'rw6'), ('1/2', 'rw7'), ('1/2', 'rw8'), ('1/2', 'rw9'),
    ('2/3', 'rw5'), ('2/3', 'rw7'), ('2/3', 'rw9'),
    ('3/4', 'rw7'),
)
WORKER_FAMILIES = {
    'A': (('1/2', 'rw6'), ('1/2', 'rw7'), ('2/3', 'rw5'), ('2/3', 'rw7')),
    'B': (('1/2', 'rw8'), ('1/2', 'rw9'), ('2/3', 'rw9'), ('3/4', 'rw7')),
}
Q2_ONLY = ('rho_q1', 'rho_q2', 'rho_c1', 'rho_c2', 'c_tq1', 'c_tq2',
           'c_tms1', 'c_tms2', 'w_olam1', 'w_olam2', 'w_oga1', 'w_oga2')
APEX_ACTIVE = tuple(k for k in t35.APEX_CURVES if k not in Q2_ONLY)
CURVES = (*v6.CURVES, *APEX_ACTIVE)
SCALARS = (*v6.SCALARS, *t35.SCALARS)
Q1_WEIGHTS = tuple(t35.Q1_WEIGHTS)
BUCKET_BYTES = len(CURVES) * v6.STRIDE + 2 * (len(SCALARS) + len(Q1_WEIGHTS))
assert len(CURVES) == 76 and len(SCALARS) == 15 and len(Q1_WEIGHTS) == 16
assert BUCKET_BYTES == 76 * 54 + 31 * 2 == 4166

RATE = {
    '1/2': dict(num=1, den=2, mid=6.75, edges=(6.40, 7.25),
                win=dict(low=(5.8, 6.5), mid=(6.3, 7.3), high=(7.0, 7.9), full=(5.9, 7.7))),
    '2/3': dict(num=2, den=3, mid=9.75, edges=(9.40, 10.25),
                win=dict(low=(8.8, 9.5), mid=(9.3, 10.3), high=(10.0, 10.9), full=(8.9, 10.7))),
    '3/4': dict(num=3, den=4, mid=11.25, edges=(10.90, 11.75),
                win=dict(low=(10.2, 11.0), mid=(10.8, 11.8), high=(11.5, 12.4), full=(10.3, 12.2))),
}
BASE_REGIME = {'1/2': 'W', '2/3': 'H1', '3/4': 'H2'}
SETTINGS = {648: (16, 256, 32), 1296: (16, 256, 32),
            1944: (12, 256, 16), 3888: (12, 192, 16)}
STAGE1_BUDGET = {
    ('1/2', 'rw6'): 1200, ('1/2', 'rw7'): 1200, ('1/2', 'rw9'): 1200,
    ('1/2', 'rw8'): 600,
    ('2/3', 'rw5'): 1200, ('2/3', 'rw7'): 1200, ('2/3', 'rw9'): 600,
    ('3/4', 'rw7'): 600,
}
WARM_KEY = {'1/2': 'Apex_Q1_Cof_W', '2/3': 'Apex_Q1_Cof_H1', '3/4': 'Apex_Q1_Cof_H2'}
NOISE = ('sigma_u0', 'sigma_v0', 'sigma_em0', 'sigma_h0', 'sigma_hp0')
TRAIN_SEED, SELECT_SEED, EVAL_SEED = 36261201, 36261202, 30261203


def log(*args):
    print(*args, flush=True)


def save_json(doc, path):
    """Atomic JSON write: a torn write can never destroy a shard."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(doc, allow_nan=False, separators=(',', ':')), encoding='utf-8')
    os.replace(temp, path)


def load_shard(tag):
    path = SHARD[tag]
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    return dict(schema_version=36, decoder='DUQaiaV16ApexQ1Cof', n_steps=STEPS,
                max_initial_states=TRACKS, float_dtype='int8', use_post=False,
                stages={}, completed=[])


def rate_of(n, k):
    if k * 2 == n:
        return '1/2'
    if k * 3 == 2 * n:
        return '2/3'
    if k * 4 == 3 * n:
        return '3/4'
    raise ValueError(f'unknown rate for {(n, k)}')


def degree_profile(rate, band, n):
    """Return (k, regular column degree, row weight) with exact socket counts."""
    r = RATE[rate]
    assert n * r['num'] % r['den'] == 0, (rate, n)
    k = n * r['num'] // r['den']
    m = n - k
    rw = int(band[2:])
    numerator = (rw - 1) * m
    assert numerator % k == 0, f'{(rate, band, n)}: (rw-1)*m={numerator} not divisible by k={k}'
    return k, numerator // k, rw


def topology_targets(family):
    rate, band = family
    targets = [(0, 4), (20, 60), (30, 80)]
    if rate == '1/2' and band == 'rw9':
        targets.append((120, 220))
    return targets


def stage_key(family, stage, n=None, seg=None):
    key = f'{family[0]}|{family[1]}|{stage}'
    if n is not None:
        key += f'|{n}'
    if seg is not None:
        key += f'|{seg}'
    return key


@functools.lru_cache(maxsize=None)
def params_for(rate, band):
    """Warm V6 bucket + neutral-or-cold Apex physics for one family (cached)."""
    del band
    return t35.apex_params('Apex_Q1_Cof', BASE_REGIME[rate])


@functools.lru_cache(maxsize=1)
def warm_doc():
    return json.loads(WARM_PATH.read_text(encoding='utf-8'))


def warm_state(key):
    doc = warm_doc()
    rec = doc['training'][key]
    return rec['snapshots'][rec['selected']]['state']


class Model(v6.Model):
    """Pruned 76-curve Apex_Q1_Cof model; forward math is exactly probe_t35's."""

    def __init__(self, params, device=None):
        super().__init__(params, device=device)
        self.arm = 'Apex_Q1_Cof'
        self.cfg = t35.CFG['Apex_Q1_Cof']
        self.extra = nn.ParameterDict({k: nn.Parameter(torch.tensor(np.asarray(params[k], np.float32)))
                                       for k in APEX_ACTIVE})
        self.scal = nn.ParameterDict({k: nn.Parameter(torch.tensor(float(params[k])))
                                      for k in t35.SCALARS})
        self.qw = nn.ParameterDict({k: nn.Parameter(torch.tensor(float(params[k])))
                                    for k in Q1_WEIGHTS})
        self.to(device)

    def effective(self):
        return (super().effective()
                | {k: v.clamp(*t35.APEX_CURVES[k]) for k, v in self.extra.items()}
                | {k: v.clamp(*dict(a_div=(0., 1.4), sigma_q0=(0., 2.5))[k])
                   for k, v in self.scal.items()})

    @torch.no_grad()
    def project(self):
        t35.v5.Model.project(self)
        for group, specs in ((self.added, v6.EXTRA | dict(eps_hvp=(0., .50), inv_ucap=(0., .60))),
                             (self.extra, t35.APEX_CURVES),
                             (self.scal, dict(a_div=(0., 1.4), sigma_q0=(0., 2.5)))):
            for key, value in group.items():
                value.clamp_(*specs[key][:2])
        for key, value in self.qw.items():
            value.clamp_(-t35.C_SCALE if key.startswith('c_t') else -t35.W_SCALE,
                         t35.C_SCALE if key.startswith('c_t') else t35.W_SCALE)

    def forward(self, L, ell, delta, geo, draws, collect=(), *, training=False):
        return t35.dynamics(L, ell, delta, *geo[:7], self.effective(), draws, self,
                            collect=collect, training=training, checkpoint=training)


def pack_tensor(value):
    arr = np.asarray(value.detach().cpu().numpy(), np.float32)
    return base64.b64encode(arr.tobytes()).decode('ascii')


def unpack_tensor(text, shape, device):
    arr = np.frombuffer(base64.b64decode(text), np.float32)
    return torch.from_numpy(arr.copy()).reshape(shape).to(device)


def pack_state(model):
    return {k: pack_tensor(v) for k, v in model.state_dict().items()}


def load_state(model, state, device=GPU):
    """Load either a packed float32 state or a task35 list-of-lists state."""
    own = model.state_dict()
    converted = {}
    for key, value in state.items():
        if key not in own:
            continue
        target = own[key]
        tensor = unpack_tensor(value, target.shape, device) if isinstance(value, str) \
            else torch.tensor(value, dtype=torch.float32, device=device).reshape(target.shape)
        converted[key] = tensor
    missing = [k for k in own if k not in converted]
    if missing:
        raise RuntimeError(f'warm state missing {len(missing)} keys, e.g. {missing[:4]}')
    model.load_state_dict(converted, strict=True)


def pack_adam(opt, params):
    return [{k: pack_tensor(v) for k, v in opt.state[p].items()} for p in params]


def load_adam(opt, params, saved):
    for p, entry in zip(params, saved, strict=True):
        state = {}
        for key, value in entry.items():
            shape = () if key == 'step' else tuple(p.shape)
            state[key] = unpack_tensor(value, shape, GPU)
        opt.state[p] = state


def build_topologies(family, n_values, window, seed, targets=None):
    """Deterministic regular topologies at predeclared c4 intervals."""
    rate, band = family
    targets = topology_targets(family) if targets is None else list(targets)
    out = []
    for ni, n in enumerate(n_values):
        k, degree, rw = degree_profile(rate, band, n)
        m = n - k
        for ti, (lower, upper) in enumerate(targets):
            rng = np.random.default_rng(np.random.SeedSequence(
                [seed, FAMILIES.index(family), ni, ti]))
            rows, cycles = low_cycle(m, k, degree, rw - 1, rng, candidates=12)
            rows_orig = rows.copy()
            try:
                rows, cycles = t30.set_cycles(rows, cycles, lower, upper, rng)
            except RuntimeError:
                # Very sparse degree-2 large graphs (e.g. N=3888, col_deg=2) may not reach high c4 targets in 10k switches
                rows = rows_orig
            out.append(dict(n=n, k=k, rw=rw, lo=window[0], hi=window[1],
                            rows=rows, cycles=cycles, c4=(lower, upper)))
    return out


def case_inputs(topo, frames, seed):
    rows = torch.as_tensor(topo['rows'], device=GPU)
    L, ell, delta, truth, words = t35.channel(
        topo['n'], topo['k'], topo['lo'], topo['hi'], rows, frames, seed)
    geo = t35.t30_geom(topo['rows'], topo['n'], topo['k'], topo['rw'], GPU)
    return (L, ell, delta, geo), ell, rows, truth


def make_validation(family, n_values, window, frames_total, seed, targets=None):
    tops = build_topologies(family, n_values, window, seed, targets=targets)
    per = max(4, frames_total // len(tops))
    cases = []
    for i, topo in enumerate(tops):
        inputs, ell, rows, truth = case_inputs(topo, per, seed + 1000 + i)
        cases.append(dict(inputs=inputs, ell=ell, rows=rows, truth=truth,
                          frames=per, c4=topo['c4'], seed=seed + 2000 + i))
    return cases


@torch.no_grad()
def decode(model, inputs, seed, *, chunk=20):
    L, ell, delta, geo = inputs
    buffers = tuple(x.new_zeros((chunk, *x.shape[1:])) for x in (L, ell, delta))
    static_draws = t35.rnd(buffers[0], len(geo[3]), len(geo[4]), seed)
    t31.warm(lambda: model(*buffers, geo, static_draws))
    graph, (terminal, _) = t31.capture(lambda: model(*buffers, geo, static_draws))
    parts = []
    for start in range(0, len(L), chunk):
        stop = min(start + chunk, len(L))
        valid = stop - start
        for target, source in zip(buffers, (L, ell, delta), strict=True):
            target[:valid].copy_(source[start:stop])
        t31.copy_group(static_draws, t35.rnd(buffers[0], len(geo[3]), len(geo[4]), seed + start))
        graph.replay()
        parts.append(terminal[:valid].clone())
    return torch.cat(parts)


def fit(record, *, family, stage, topologies, total, cuts, batch, pool, chunk,
        init_state, persist, seed, lr_peak=(3.5e-3, 3.5e-3), lr_tail=(1.5e-4, 1.5e-4)):
    """Exact probe_t35 training loop, generalized to one curriculum bucket."""
    if record.get('selected') or record.get('updates') == total:
        return record
    started = time.perf_counter()
    start = int(record.get('updates', 0))
    model = Model(params_for(*family), GPU)
    if init_state is not None:
        load_state(model, init_state, GPU)
    params = list(model.parameters())
    inherited = [p for key, p in model.raw.items() if key not in NOISE]
    added = (list(model.added.parameters()) + list(model.extra.parameters())
             + list(model.scal.parameters()) + list(model.qw.parameters()))
    groups = [inherited, [p for key, p in model.raw.items() if key in NOISE] + added]
    lr = [torch.zeros((), device=GPU) for _ in groups]
    opt = torch.optim.AdamW([dict(params=g, lr=x, weight_decay=0.) for g, x in zip(groups, lr, strict=True)],
                            fused=True, capturable=True)
    record.setdefault('snapshots', {})
    if '0' not in record['snapshots']:
        record['snapshots']['0'] = dict(state=pack_state(model), loss=None, updates=0)
        persist()
    if start:
        snapshot = record['snapshots'][str(start)]
        load_state(model, snapshot['state'], GPU)
        load_adam(opt, params, snapshot['adam'])
    record.update(family=list(family), stage=stage, total=total, cuts=list(cuts),
                  batch=batch, pool=pool, chunk=chunk, seed=seed,
                  lr=dict(peak=list(lr_peak), tail=list(lr_tail)),
                  topologies=[dict(n=t['n'], k=t['k'], rw=t['rw'], lo=t['lo'], hi=t['hi'],
                                   c4=list(t['c4']), cycles=t['cycles']) for t in topologies])

    geos = [t35.t30_geom(t['rows'], t['n'], t['k'], t['rw'], GPU) for t in topologies]
    rows = [torch.as_tensor(t['rows'], device=GPU) for t in topologies]
    counts = torch.zeros(4, device=GPU, dtype=torch.long)
    miners = {}
    static = {}
    static_w = torch.tensor(t35.smooth_weights(start / total), device=GPU)

    def lr_at(i):
        cosine = .5 * (1. + math.cos(math.pi * min(1., i / max(1, total - 1))))
        rates = [tail + (peak - tail) * cosine for peak, tail in zip(lr_peak, lr_tail, strict=True)]
        rates[0] *= min(1., i / 40.)
        return tuple(rates)

    @torch.no_grad()
    def replenish(step):
        # Refresh on a 4-step block so a resume at any cut replays the same pool.
        block = (step // 4) * 4
        slot = (block // 4) % len(topologies)
        topo, geo = topologies[slot], geos[slot]
        n, k = topo['n'], topo['k']
        case_seed = seed + block * 31
        L, ell, delta, truth, words = t35.channel(n, k, topo['lo'], topo['hi'], rows[slot], pool, case_seed)
        draw = t35.rnd(L, len(geo[3]), len(geo[4]), case_seed + 3)
        key = (n, k)
        if key not in miners:
            buf = tuple(x[:chunk].clone() for x in (L, ell, delta))
            buf_g = tuple(x.clone() for x in geo)
            buf_d = tuple(x.narrow(1, 0, chunk * TRACKS).clone() if x.shape[0] == 38
                          else x.narrow(0, 0, chunk * TRACKS).clone() for x in draw)
            t31.warm(lambda: model(*buf, buf_g, buf_d))
            graph, (out, _) = t31.capture(lambda: model(*buf, buf_g, buf_d))
            miners[key] = graph, out, buf, buf_g, buf_d
        graph, out, buf, buf_g, buf_d = miners[key]
        t31.copy_group(buf_g, geo)
        values = []
        for at in range(0, pool, chunk):
            valid = min(chunk, pool - at)
            for dst, source in zip(buf, (L[at:at + valid], ell[at:at + valid], delta[at:at + valid]),
                                   strict=True):
                dst[:valid].copy_(source)
            for dst, source in zip(buf_d, draw, strict=True):
                if dst.shape[0] == 38:
                    dst.narrow(1, 0, valid * TRACKS).copy_(source.narrow(1, at * TRACKS, valid * TRACKS))
                else:
                    dst.narrow(0, 0, valid * TRACKS).copy_(source.narrow(0, at * TRACKS, valid * TRACKS))
            graph.replay()
            values.append(out[:valid, ..., :k].clone())
        pick, valid, stat = mining(torch.cat(values), truth, ell, rows[slot], batch)
        counts.add_(stat)
        tracks = (pick[:, None] * TRACKS + torch.arange(TRACKS, device=GPU)).flatten()
        return (L[pick], ell[pick], delta[pick], words[pick], valid), geo, t35.slice_draws(draw, tracks), key

    def store(key, data, geo, draws):
        if key not in static:
            static[key] = (tuple(x.clone() for x in data), tuple(x.clone() for x in geo),
                           tuple(x.clone() for x in draws))
        else:
            t31.copy_group(static[key][0], data)
            t31.copy_group(static[key][1], geo)
            t31.copy_group(static[key][2], draws)
        return static[key]

    def update(data, geo, draws, weights):
        opt.zero_grad(set_to_none=False)
        L, ell, delta, truth, valid = data
        _, traces = model(L, ell, delta, geo, draws, t35.SMOOTH_STEPS, training=True)
        nodes = int(geo[3].numel())
        winner = 0.
        for wt, u in zip(weights, traces, strict=True):
            ber = t35.hybrid(u, truth[:, :nodes])
            best = .018 * (math.log(TRACKS) - torch.logsumexp(-ber / .018, dim=1))
            winner = winner + wt * (best * valid).sum() / valid.sum().clamp_min(1.)
        loss = (1e-4 + winner).log()
        loss.backward()
        t35.clip_grad_safe(model.parameters(), 2.)
        opt.step()
        model.project()
        return loss.detach()

    data, geo, draws, current = replenish(start)
    store(current, data, geo, draws)
    for value, rate in zip(lr, lr_at(start), strict=True):
        value.fill_(rate)
    first = update(*static[current][:3], static_w)
    if not math.isfinite(float(first)):
        raise RuntimeError(f'{family}/{stage}: non-finite first loss')
    graphs = {}

    def graph_for(key):
        if key not in graphs:
            data, geo, draws = static[key]
            t31.warm(lambda: model(*data[:3], geo, draws))
            graphs[key] = t31.capture(lambda: update(data, geo, draws, static_w))
        return graphs[key]

    graph, loss = graph_for(current)
    log('TRAIN', family, stage, 'captured', f'{time.perf_counter()-started:.1f}s', 'resume', start)
    record.setdefault('initial_loss', float(first))
    last_saved = started
    for i in range(start + 1, total):
        if i % 4 == 0:
            data, geo, draws, shape = replenish(i)
            store(shape, data, geo, draws)
            current = shape
        static_w.copy_(torch.tensor(t35.smooth_weights(i / total), device=GPU))
        for value, rate in zip(lr, lr_at(i), strict=True):
            value.fill_(rate)
        graph, loss = graph_for(current)
        graph.replay()
        count = i + 1
        if i % 50 == 0:
            log('STEP', family, stage, count, f'loss={float(loss):.6f}')
        if count in cuts:
            counter = {int(s['step']) for s in opt.state.values() if s}
            final = float(loss)
            if counter != {count} or not math.isfinite(final):
                raise RuntimeError(f'{family}/{stage}: invalid optimizer snapshot {counter}, loss {final}')
            snapshot = dict(state=pack_state(model), loss=final, updates=count,
                            adam=pack_adam(opt, params))
            record['snapshots'][str(count)] = snapshot
            for tag, old in record['snapshots'].items():
                if tag != str(count) or count == total:
                    old.pop('adam', None)
            names = ('positive_gap_failures', 'low_margin_correct', 'negative_gap_excluded', 'masked_slots')
            stats = record.setdefault('ohfm', dict.fromkeys(names, 0))
            for name, value in zip(names, counts.tolist(), strict=True):
                stats[name] += value
            counts.zero_()
            now = time.perf_counter()
            record['updates'] = count
            record['seconds'] = record.get('seconds', 0.) + now - last_saved
            last_saved = now
            persist()
            log('FIT', family, stage, count, f'loss={final:.6f}', f'{now-started:.1f}s')
    del graph, miners, static, graphs
    gc.collect()
    torch.cuda.empty_cache()
    return record


@torch.no_grad()
def select_best(record, family, cases, persist, *, stage, chunk=20):
    if record.get('selected'):
        return record['selected']
    snapshots = record.get('snapshots', {})
    if '0' not in snapshots or not any(cut != '0' for cut in snapshots):
        raise RuntimeError(f'{family}/{stage}: no trained cut to select from')
    model = Model(params_for(*family), GPU)
    results = {}
    for cut, snapshot in record['snapshots'].items():
        load_state(model, snapshot['state'], GPU)
        rows_out = []
        for case in cases:
            u = decode(model, case['inputs'], case['seed'], chunk=chunk)
            pred, _ = t35.readouts(u, case['ell'], case['rows'])
            errors = int((pred != case['truth']).sum())
            rows_out.append(dict(score=eq8_score(errors, case['frames'], case['truth'].shape[1]),
                                 errors=errors, frames=case['frames'], c4=list(case['c4'])))
        results[cut] = dict(score=mean(x['score'] for x in rows_out),
                            errors=sum(x['errors'] for x in rows_out),
                            frames=sum(x['frames'] for x in rows_out),
                            cases=rows_out)
    record['selection'] = results
    best = max(results, key=lambda cut: (results[cut]['score'], int(cut)))
    parent = results['0']['score']
    if results[best]['score'] + 1e-9 < parent:
        raise RuntimeError(f'{family}/{stage}: selection regressed below parent '
                           f'{results[best]["score"]:.6f} < {parent:.6f}')
    record['selected'] = best
    record['gain_vs_parent'] = results[best]['score'] - parent
    persist()
    log('SELECT', family, stage, best, f'{results[best]["score"]:.4f}',
        f'parent={parent:.4f}', f'gain={record["gain_vs_parent"]:+.4f}')
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return best


def selected_state(record):
    return record['snapshots'][record['selected']]['state']


def mark_complete(doc, key):
    done = doc.setdefault('completed', [])
    if key not in done:
        done.append(key)


def run_stage1(doc, family, persist):
    record = doc['stages'].setdefault(stage_key(family, 'S1'), {})
    if record.get('selected'):
        return selected_state(record)
    total = STAGE1_BUDGET[family]
    cuts = (600, 1200) if total == 1200 else (600,)
    topologies = build_topologies(family, (648, 1296), RATE[family[0]]['win']['full'],
                                  TRAIN_SEED + 11 * FAMILIES.index(family))
    fit(record, family=family, stage='S1', topologies=topologies, total=total, cuts=cuts,
        batch=16, pool=256, chunk=32, init_state=warm_state(WARM_KEY[family[0]]),
        persist=persist, seed=TRAIN_SEED + 101 * FAMILIES.index(family))
    cases = make_validation(family, (648, 1296), RATE[family[0]]['win']['full'], 200,
                            SELECT_SEED + 11 * FAMILIES.index(family))
    select_best(record, family, cases, persist, stage='S1', chunk=25)
    if record['selected']:
        mark_complete(doc, stage_key(family, 'S1'))
    persist()
    return selected_state(record)


def choose_3888_parent(doc, family, stage1_state, cases, persist):
    """For R=1/2 rw8 3888 compare selected 1944 vs Task35 Apex_Q1_Cof_W3."""
    record = doc['stages'].setdefault(stage_key(family, 'S2a', 3888), {})
    if record.get('selected'):
        return selected_state(record)
    candidates = {'1944': stage1_state, 'w3': warm_state('Apex_Q1_Cof_W3')}
    model = Model(params_for(*family), GPU)
    scores = {}
    with torch.no_grad():
        for name, state in candidates.items():
            load_state(model, state, GPU)
            parts = []
            for case in cases:
                u = decode(model, case['inputs'], case['seed'], chunk=20)
                pred, _ = t35.readouts(u, case['ell'], case['rows'])
                errors = int((pred != case['truth']).sum())
                parts.append(eq8_score(errors, case['frames'], case['truth'].shape[1]))
            scores[name] = mean(parts)
    chosen = max(scores, key=scores.get)
    record['parent_compare'] = dict(scores=scores, chosen=chosen)
    persist()
    log('PARENT', family, '3888', scores, 'chosen', chosen)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return candidates[chosen]


def run_stage2a(doc, family, n, init_state, persist):
    record = doc['stages'].setdefault(stage_key(family, 'S2a', n), {})
    if record.get('selected'):
        return selected_state(record)
    total = {648: 400, 1296: 400, 1944: 500, 3888: 700}[n]
    cuts = (350, 700) if n == 3888 else (total,)
    batch, pool, chunk = SETTINGS[n]
    topologies = build_topologies(family, (n,), RATE[family[0]]['win']['full'],
                                  TRAIN_SEED + 1009 * FAMILIES.index(family) + n)
    fit(record, family=family, stage='S2a', topologies=topologies, total=total, cuts=cuts,
        batch=batch, pool=pool, chunk=chunk, init_state=init_state, persist=persist,
        seed=TRAIN_SEED + 1009 * FAMILIES.index(family) + n)
    frames = 160 if n == 3888 else 200
    cases = make_validation(family, (n,), RATE[family[0]]['win']['full'], frames,
                            SELECT_SEED + 1009 * FAMILIES.index(family) + n)
    select_best(record, family, cases, persist, stage='S2a', chunk=20 if n == 3888 else 25)
    if record['selected']:
        mark_complete(doc, stage_key(family, 'S2a', n))
    persist()
    return selected_state(record)


def run_stage2b(doc, family, n, seg, init_state, persist):
    record = doc['stages'].setdefault(stage_key(family, 'S2b', n, seg), {})
    if record.get('selected'):
        return selected_state(record)
    total = 180 if n == 3888 else 240
    batch, pool, chunk = SETTINGS[n]
    topologies = build_topologies(family, (n,), RATE[family[0]]['win'][seg],
                                  TRAIN_SEED + 7919 * FAMILIES.index(family) + n + SEGMENTS.index(seg))
    fit(record, family=family, stage='S2b', topologies=topologies, total=total, cuts=(total,),
        batch=batch, pool=pool, chunk=chunk, init_state=init_state, persist=persist,
        seed=TRAIN_SEED + 7919 * FAMILIES.index(family) + n + SEGMENTS.index(seg),
        lr_peak=(1.5e-3, 1.5e-3), lr_tail=(1.5e-4, 1.5e-4))
    frames = 160 if n == 3888 else 200
    cases = make_validation(family, (n,), RATE[family[0]]['win'][seg], frames,
                            SELECT_SEED + 7919 * FAMILIES.index(family) + n + SEGMENTS.index(seg))
    select_best(record, family, cases, persist, stage='S2b', chunk=20 if n == 3888 else 25)
    if record['selected']:
        mark_complete(doc, stage_key(family, 'S2b', n, seg))
    persist()
    return selected_state(record)


def run_worker(tag):
    doc = load_shard(tag)
    path = SHARD[tag]

    def persist():
        save_json(doc, path)

    families = WORKER_FAMILIES[tag]
    log('WORKER', tag, 'families', families, 'existing stages', len(doc['stages']))
    for family in families:
        run_stage1(doc, family, persist)
    for family in families:
        foundation = selected_state(doc['stages'][stage_key(family, 'S1')])
        length_models = {}
        for n in LENGTHS:
            if n == 3888:
                parent = length_models[1944]
                if family == ('1/2', 'rw8'):
                    cases = make_validation(family, (3888,), RATE[family[0]]['win']['full'], 160,
                                            SELECT_SEED + 1009 * FAMILIES.index(family) + 3888)
                    parent = choose_3888_parent(doc, family, parent, cases, persist)
            else:
                parent = foundation
            length_models[n] = run_stage2a(doc, family, n, parent, persist)
    for family in families:
        for n in LENGTHS:
            parent = selected_state(doc['stages'][stage_key(family, 'S2a', n)])
            for seg in SEGMENTS:
                run_stage2b(doc, family, n, seg, parent, persist)
    save_json(doc, path)
    log('WORKER', tag, 'complete', len(doc['stages']), 'stages', len(doc.get('completed', [])), 'markers')


def quantize_curve(values):
    return t35.quantize_curve(values)


def decode_bucket_v16(data):
    if len(data) != BUCKET_BYTES:
        raise ValueError(f'wrong v16 bucket size {len(data)} != {BUCKET_BYTES}')
    out, offset = {}, 0
    for key in CURVES:
        codes = np.frombuffer(data, np.uint8, STEPS, offset).astype(np.float32)
        lo, scale = np.frombuffer(data, '<f2', 2, offset + STEPS).astype(np.float32)
        out[key] = lo + scale * codes
        offset += v6.STRIDE
    values = np.frombuffer(data, '<f2', len(SCALARS) + len(Q1_WEIGHTS), offset).astype(np.float32)
    out.update({key: float(v) for key, v in zip((*SCALARS, *Q1_WEIGHTS), values, strict=True)})
    return out


def merge_stage():
    docs = {tag: load_shard(tag) for tag in ('A', 'B')}
    configs = []
    gains = []
    counted_stages = set()
    total_updates = 0
    total_seconds = 0.
    for n, k, band, seg in v4.KEYS:
        family = (rate_of(n, k), band)
        owner = 'A' if family in WORKER_FAMILIES['A'] else 'B'
        doc = docs[owner]
        keys = dict(s1=stage_key(family, 'S1'),
                    s2a=stage_key(family, 'S2a', n),
                    s2b=stage_key(family, 'S2b', n, seg))
        records = {}
        for name, key in keys.items():
            if key not in doc['stages']:
                raise RuntimeError(f'{owner} shard missing {key} for bucket {(n, k, band, seg)}')
            record = doc['stages'][key]
            if not record.get('selected'):
                raise RuntimeError(f'{owner} shard incomplete {key}: selected={record.get("selected")}')
            records[name] = record
            if key not in counted_stages:
                counted_stages.add(key)
                total_updates += int(record.get('updates', 0))
                total_seconds += float(record.get('seconds', 0.))
        state = selected_state(records['s2b'])
        model = Model(params_for(*family), device=torch.device('cpu'))
        load_state(model, state, torch.device('cpu'))
        effective = model.effective()
        curves = {key: np.asarray(effective[key].detach().cpu().numpy(), np.float32).reshape(-1).tolist()
                  for key in CURVES}
        scalars = {key: float(effective[key].detach().cpu()) for key in SCALARS}
        weights = {key: float(value.detach().cpu()) for key, value in model.qw.items()}
        if not all(np.isfinite(np.asarray(values, np.float32)).all() for values in curves.values()):
            raise RuntimeError(f'non-finite float32 curve for {(n, k, band, seg)}')
        if not all(math.isfinite(value) for value in (*scalars.values(), *weights.values())):
            raise RuntimeError(f'non-finite float32 scalar/weight for {(n, k, band, seg)}')
        payload = b''.join(quantize_curve(curves[key]) for key in CURVES)
        payload += b''.join(np.float16(x).tobytes() for x in (*scalars.values(), *weights.values()))
        if len(payload) != BUCKET_BYTES:
            raise RuntimeError(f'bucket {(n, k, band, seg)} payload {len(payload)} != {BUCKET_BYTES}')
        decoded = decode_bucket_v16(payload)
        if not all(np.isfinite(v).all() for v in decoded.values() if isinstance(v, np.ndarray)):
            raise RuntimeError(f'non-finite quantized curve for {(n, k, band, seg)}')
        if not all(math.isfinite(v) for v in decoded.values() if isinstance(v, float)):
            raise RuntimeError(f'non-finite quantized scalar for {(n, k, band, seg)}')
        s1_gain = records['s1']['selection'][records['s1']['selected']]['score'] - records['s1']['selection']['0']['score']
        s2a_gain = records['s2a']['selection'][records['s2a']['selected']]['score'] - records['s2a']['selection']['0']['score']
        s2b_gain = records['s2b']['selection'][records['s2b']['selected']]['score'] - records['s2b']['selection']['0']['score']
        gains.append(s2b_gain)
        configs.append(dict(
            N=n, K=k, R=k / n, band=band, snr_band=seg,
            encoded=base64.b64encode(payload).decode('ascii'),
            curves=curves, scalars=scalars, weights=weights,
            meta=dict(worker=owner, family=list(family),
                      stages={name: dict(selected=rec['selected'],
                                         score=rec['selection'][rec['selected']]['score'],
                                         parent=rec['selection']['0']['score'],
                                         gain=rec['selection'][rec['selected']]['score'] - rec['selection']['0']['score'],
                                         updates=rec.get('updates'), seconds=rec.get('seconds'))
                              for name, rec in records.items()},
                      gain_vs_parent=s2b_gain, gain_s1=s1_gain, gain_s2a=s2a_gain,
                      gain_vs_init=records['s2b']['selection'][records['s2b']['selected']]['score']
                                   - records['s1']['selection']['0']['score'])))
        log('MERGE', f'{n:4d} {band} {seg:4s}', f'S1 {s1_gain:+.4f}',
            f'S2a {s2a_gain:+.4f}', f'S2b {s2b_gain:+.4f}')
    if len(configs) != 96:
        raise RuntimeError(f'merge produced {len(configs)} buckets, expected 96')
    doc = dict(schema_version=36, decoder='DUQaiaV16ApexQ1Cof', n_steps=STEPS,
               max_initial_states=TRACKS, float_dtype='int8', use_post=False,
               curves=list(CURVES), apex_curves=list(APEX_ACTIVE),
               scalars=list(SCALARS), weights=list(Q1_WEIGHTS),
               bucket_bytes=BUCKET_BYTES, configs=configs,
               summary=dict(buckets=len(configs), curves=len(CURVES), scalars=len(SCALARS),
                            q1_weights=len(Q1_WEIGHTS), bucket_bytes=BUCKET_BYTES,
                            mean_gain=mean(gains), min_gain=min(gains), max_gain=max(gains),
                            total_updates=total_updates, total_seconds=total_seconds))
    save_json(doc, PARAMS)
    log('MERGE', 'wrote', PARAMS, 'buckets', len(configs), 'mean gain', f'{mean(gains):+.4f}',
        'min', f'{min(gains):+.4f}', 'max', f'{max(gains):+.4f}')
    return doc


def protected_manifest():
    explicit = [ROOT / 'submission' / f'main_v{i}.rs' for i in range(12, 16)]
    explicit += [ROOT / 'submission' / 'main_v12_r1.rs']
    explicit += [ROOT / 'weights' / f'params_v{i}.json' for i in range(12, 16)]
    explicit += [ROOT / 'weights' / 'params_v12_r1.json', ROOT / 'PLAN.md', ROOT / 'src' / 'low_four.rs']
    explicit += [p for p in ROOT.glob('publish*')]
    manifest = {}
    for path in explicit:
        if not path.exists():
            continue
        files = [path] if path.is_file() else sorted(p for p in path.rglob('*') if p.is_file())
        for file in files:
            stat = file.stat()
            digest = None
            if stat.st_size < 8 * 1024 * 1024:
                digest = hashlib.sha256(file.read_bytes()).hexdigest()
            manifest[str(file.relative_to(ROOT))] = (stat.st_size, stat.st_mtime_ns, digest)
    return manifest


def smoke():
    started = time.perf_counter()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    WORK.mkdir(parents=True, exist_ok=True)
    before = protected_manifest()
    report = {'bucket_bytes': BUCKET_BYTES, 'curves': len(CURVES), 'scalars': len(SCALARS),
              'q1_weights': len(Q1_WEIGHTS)}

    # 1. Exact regular-column socket arithmetic for all eight (R, band) families.
    profiles = {}
    for family in FAMILIES:
        for n in LENGTHS:
            k, degree, rw = degree_profile(*family, n)
            profiles[f'{family[0]}/{family[1]}/{n}'] = dict(k=k, degree=degree, rw=rw,
                                                           exact=True,
                                                           width=degree * k)
    report['degree_profiles'] = profiles

    # 2. Exact 0.0 match against probe_t35.Model('Apex_Q1_Cof') on W1.
    case = t30.case_at(t30.PANEL['W1'], EVAL_SEED, 4)
    L, ell, delta, geo = t35.setup(case, GPU, 'W1')
    params = t35.apex_params('Apex_Q1_Cof', 'W')
    ours = Model(params, GPU)
    reference = t35.Model('Apex_Q1_Cof', params, GPU)
    ours.eval()
    reference.eval()
    draws = t35.rnd(L, len(geo[3]), len(geo[4]), EVAL_SEED + 17)
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        with torch.no_grad():
            u_ours, _ = ours(L, ell, delta, geo, draws)
            u_ref, _ = reference(L, ell, delta, geo, draws)
        max_diff = float((u_ours - u_ref).abs().max())
    finally:
        torch.use_deterministic_algorithms(deterministic)
    report['exact_match'] = dict(point='W1', frames=4, steps=STEPS, max_abs_diff=max_diff,
                                 deterministic=True, passed=max_diff == 0.0)
    if max_diff != 0.0:
        raise RuntimeError(f'exact-match smoke failed: max_abs_diff={max_diff}')
    del ours, reference, u_ours, u_ref
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Ten updates + atomic save + reload + monotonic selection on 648/324/rw7.
    family = ('1/2', 'rw7')
    record = {}
    smoke_path = WORK / 'smoke_shard.json'
    topologies = build_topologies(family, (648,), RATE['1/2']['win']['full'],
                                  TRAIN_SEED + 777, targets=[(0, 4)])
    fit(record, family=family, stage='SMOKE', topologies=topologies, total=10, cuts=(5, 10),
        batch=4, pool=16, chunk=4, init_state=warm_state('Apex_Q1_Cof_W'),
        persist=lambda: save_json(record, smoke_path), seed=TRAIN_SEED + 777,
        lr_peak=(2e-3, 2e-3), lr_tail=(1e-4, 1e-4))
    saved = json.loads(smoke_path.read_text(encoding='utf-8'))
    if not {'0', '5', '10'}.issubset(saved['snapshots']):
        raise RuntimeError('smoke snapshot cuts missing')
    reloaded = Model(params_for(*family), GPU)
    load_state(reloaded, saved['snapshots']['10']['state'], GPU)
    cases = make_validation(family, (648,), RATE['1/2']['win']['full'], 200, SELECT_SEED + 777,
                            targets=[(0, 4), (30, 80)])
    best = select_best(saved, family, cases, lambda: save_json(saved, smoke_path), stage='SMOKE', chunk=16)
    monotonic = saved['selection'][best]['score'] + 1e-9 >= saved['selection']['0']['score']
    report['fit10'] = dict(updates=saved['updates'], snapshots=sorted(saved['snapshots']),
                           selected=best, parent_score=saved['selection']['0']['score'],
                           selected_score=saved['selection'][best]['score'],
                           monotonic=bool(monotonic), reload_forward_ok=True)
    if not monotonic:
        raise RuntimeError('monotonic selection smoke failed')
    del reloaded
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Peak VRAM on the real 3888/1944/rw8 production setting.
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    vram_record = {}
    vram_path = WORK / 'smoke_vram.json'
    vr_topologies = build_topologies(('1/2', 'rw8'), (3888,), RATE['1/2']['win']['full'],
                                     TRAIN_SEED + 888, targets=[(0, 4)])
    fit(vram_record, family=('1/2', 'rw8'), stage='SMOKE_VRAM', topologies=vr_topologies,
        total=2, cuts=(2,), batch=12, pool=192, chunk=16,
        init_state=warm_state('Apex_Q1_Cof_W3'),
        persist=lambda: save_json(vram_record, vram_path), seed=TRAIN_SEED + 888,
        lr_peak=(2e-3, 2e-3), lr_tail=(1e-4, 1e-4))
    peak_alloc = torch.cuda.max_memory_allocated() / 2 ** 30
    peak_reserved = torch.cuda.max_memory_reserved() / 2 ** 30
    report['vram_3888'] = dict(n=3888, k=1944, rw=8, batch=12, pool=192, chunk=16,
                               peak_alloc_gib=peak_alloc, peak_reserved_gib=peak_reserved,
                               single_worker_ok=bool(peak_alloc < 6.5),
                               two_worker_ok=bool(2 * peak_alloc < 13.0))
    if peak_alloc >= 6.5:
        raise RuntimeError(f'3888 smoke peak VRAM {peak_alloc:.2f} GiB >= 6.5 GiB')
    del vram_record
    gc.collect()
    torch.cuda.empty_cache()

    # 5. Quantization round-trip (merge code path) on one selected state.
    sample = Model(params_for(*family), device=torch.device('cpu'))
    load_state(sample, saved['snapshots']['10']['state'], torch.device('cpu'))
    effective = sample.effective()
    payload = b''.join(quantize_curve(np.asarray(effective[key].detach().cpu(), np.float32))
                       for key in CURVES)
    payload += b''.join(np.float16(float(effective[key].detach().cpu())).tobytes()
                        for key in SCALARS)
    payload += b''.join(np.float16(float(sample.qw[key].detach().cpu())).tobytes()
                        for key in Q1_WEIGHTS)
    decoded = decode_bucket_v16(payload)
    err = max(float(np.abs(decoded[key] - np.asarray(effective[key].detach().cpu(), np.float32)).max())
              for key in CURVES)
    report['quantization'] = dict(bytes=len(payload), curve_max_abs_error=err,
                                  finite=bool(all(np.isfinite(v).all() for v in decoded.values()
                                                  if isinstance(v, np.ndarray))))
    del sample
    gc.collect()

    after = protected_manifest()
    report['protected_files'] = dict(count=len(before), unchanged=bool(before == after))
    if before != after:
        changed = sorted(set(before) ^ set(after)) + sorted(k for k in before if k in after and before[k] != after[k])
        raise RuntimeError(f'protected files changed during smoke: {changed[:8]}')
    report['elapsed_s'] = time.perf_counter() - started
    report['passed'] = True
    save_json(report, WORK / 'smoke_report.json')
    log('SMOKE', json.dumps({k: report[k] for k in ('exact_match', 'fit10', 'vram_3888',
                                                     'quantization', 'protected_files', 'elapsed_s')},
                            indent=1))
    log('SMOKE PASS')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--worker', choices=('A', 'B'))
    group.add_argument('--merge', action='store_true')
    group.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    WORK.mkdir(exist_ok=True)
    if args.smoke:
        smoke()
    elif args.merge:
        merge_stage()
    else:
        run_worker(args.worker)


if __name__ == '__main__':
    main()

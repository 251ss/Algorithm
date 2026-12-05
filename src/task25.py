"""Task 25 entry point. `all` stops on a failed synthetic pilot, before export or public I/O."""
from __future__ import annotations

import argparse
import base64
import ctypes as ct
import gc
import math
from pathlib import Path
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

import eval as ev
import qaia_v5 as v5
import task21 as t21
import task24 as t24
from test_export_rust import SAMPLE, SAMPLE_ANS

v4, qi, sd = v5.v4, t24.qi, t24.sd
W = v5.WEIGHTS
PROGRESS, PILOT, PARAMS = (W / name for name in ('task25_progress.json', 'task25_pilot.json', 'params_v14.json'))
PUBLIC, ACCEPT, REPORT = (W / name for name in ('task25_public37.json', 'task25_acceptance.json', 'TASK25_REPORT.md'))
SOURCE = v5.ROOT / 'submission/main_v14.rs'
DEVICE = torch.device('cuda:0')
TRAIN_SEED, SELECT_SEED = 25261202, 25261203
BATCH = {648: 24, 1296: 20, 1944: 12, 3888: 8}
STEPS = {1296: 300, 648: 300, 1944: 220, 3888: 180}
PILOT_KEYS = t24.PILOT_KEYS
ORIGINAL_PILOT_MIN_V12 = .70
PILOT_MIN_V12 = .60  # Approved Phase 2 release threshold; original result remains in the pilot receipt.
VERSIONS = ('v10', 'v12', 'v13', 'v14')


def say(*args):
    print(*args, flush=True)


def enc(params):
    return base64.b64encode(v5.encode_bucket(params)).decode('ascii')


def checkpoint_doc():
    return t24.load_json(PROGRESS, {'buckets': {}})


def rows_for(geom, builder):
    n, k, _ = geom
    rng = np.random.default_rng(np.random.SeedSequence([TRAIN_SEED, v4.GEOMS.index(geom)]))
    packed = [t24.topology(geom, rng, builder, i >= 36)[0] for i in range(48)]
    rows, weights = zip(*(t21.p_rows_of(x, k) for x in packed))
    degree = [np.bincount(r[r < k], minlength=k) for r in rows]
    return (torch.as_tensor(np.stack(rows), device=DEVICE),
            torch.as_tensor(np.stack(weights), dtype=torch.float32, device=DEVICE),
            torch.as_tensor(np.stack(degree), dtype=torch.float32, device=DEVICE))


def generate_pool(b, n, k, rows, bounds, levels):
    info = torch.randint(2, (b, k), device=DEVICE)
    words = codewords(info, rows)
    snr = bounds[0] + (bounds[1] - bounds[0]) * torch.rand((b, 1), device=DEVICE)
    var = .5 * torch.exp(-math.log(10.) / 10. * snr)
    rx = levels[2*words[:, 0::2]+words[:, 1::2]] + var.sqrt() * torch.randn((b, n//2), device=DEVICE)
    a, b1, c, d = (-(rx[..., None] - levels).square() / (2 * var[..., None])).unbind(-1)
    L = torch.stack((torch.logaddexp(a, b1) - torch.logaddexp(c, d),
                     torch.logaddexp(a, c) - torch.logaddexp(b1, d)), -1).flatten(1)
    return L, v4.channel_terms(L, snr), info, snr


def codewords(info, rows):
    return torch.cat((info, v4.parity_of(info, rows, info.shape[-1] + len(rows), info.shape[-1])), -1)


def mining(u, info, ell, rows, b):
    """Static B gather for CUDA graph. A masked slot, if needed, has zero loss/gradient."""
    hard = (u < 0).long()
    best_err, track = (hard != info[:, None]).sum(-1).min(1)
    ell64 = ell.double()
    gap = v4.pair_metric(codewords(info[:, None], rows), ell64)[:, 0] - v4.pair_metric(codewords(hard, rows), ell64).amax(1)
    trap = (best_err > 0) & (gap > 0)
    edge = (best_err == 0) & (gap >= 0)
    pos = torch.arange(len(info), device=u.device)
    margin = u[pos, track].abs().amin(1)
    rank = torch.where(trap, 1. + 1. / (1. + gap.clamp_min(0)),
                       torch.where(edge, .5 / (1. + margin), -1.))
    picked = rank.topk(b).indices
    mask = (trap | edge)[picked]
    stats = torch.stack((trap[picked].sum(), edge[picked].sum(), (gap < 0).sum(), (~mask).sum()))
    return picked, mask, stats


def train(key, bank, start):
    """Train one complete bucket, capturing its fixed-size pool/reverse pass once."""
    n, k, band, seg = key
    high = seg == 'high'
    steps = (300 if high else 350) if key in PILOT_KEYS else STEPS[n]
    pool = (320 if band in ('rw8', 'rw9') else 256) if high else 192
    b, m = BATCH[n], n-k
    lo, hi = (5e-4, 5e-5) if high else (1e-3, 8e-5)
    bounds = v4.seg_range(k/n, seg)
    mid = v4.SNR_MID[v4.rate_index(k/n)]
    model = v5.Model(start).to(DEVICE)
    lr = torch.tensor(lo, device=DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, fused=True, capturable=True)
    info_pos, par = torch.arange(k, device=DEVICE), torch.arange(k, n, device=DEVICE)
    levels = torch.as_tensor(sd._PAM4_LEVELS, dtype=torch.float32, device=DEVICE)
    selected_stats = torch.zeros(4, dtype=torch.int64, device=DEVICE)
    torch.manual_seed(TRAIN_SEED + v4.KEYS.index(key))

    def update():
        opt.zero_grad(set_to_none=False)
        choice = torch.randint(len(bank[0]), (1,), device=DEVICE)
        rows, weights, degree = (x.index_select(0, choice).squeeze(0) for x in bank)
        with torch.no_grad():
            L, ell, info, snr = generate_pool(pool, n, k, rows, bounds, levels)
            delta = ((snr-mid)*.5).clamp(-2., 2.)
            noise = v5.random_draws(L, k, m, None)
            u, _ = v5.dynamics(L, ell, delta, rows, weights, degree, info_pos, par, model.effective(), noise)
            pick, valid, stats = mining(u, info, ell, rows, b)
            selected_stats.add_(stats)
            # Keep the very same initial conditions and noise when differentiating mined failures.
            tracks = (pick[:, None] * v5.STATES + torch.arange(v5.STATES, device=DEVICE)).flatten()
            noise = tuple(z.index_select(0 if i < 5 else 1, tracks) for i, z in enumerate(noise))
            L, ell, delta, info = (z.index_select(0, pick) for z in (L, ell, delta, info))
        _, trace = v5.dynamics(L, ell, delta, rows, weights, degree, info_pos, par, model.effective(), noise, collect=4, checkpoint=True)
        winner = 0.
        for weight, u in zip((.04, .07, .14, .75), trace):
            signed = u * (1 - 2 * info[:, None])
            ber = (.75 * torch.sigmoid(-4 * signed) + .25 * torch.sigmoid(-1.5 * signed)).mean(-1)
            winner = winner + weight * (.08 * (math.log(v5.STATES) - torch.logsumexp(-ber / .08, dim=1)))
        loss = (1e-4 + (winner * valid).sum() / valid.sum().clamp_min(1)).log()
        loss.backward()
        t24.clip_grad_norm_graph_safe(model.parameters(), max_norm=5.)
        opt.step()
        model.project()
        return loss.detach()

    started = time.perf_counter()
    # Initialize optimizer state before capture; count this as update 1, not a replay.
    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        loss = update()
    torch.cuda.current_stream().wait_stream(warm)
    first = float(loss)
    if not math.isfinite(first):
        raise RuntimeError(f'nonfinite initial loss for {key}: {first}')
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss = update()
    snapshots = {}
    cuts = {round(steps * i / 5) for i in range(1, 5)}
    for i in range(1, steps):
        lr.fill_(hi + .5 * (lo - hi) * (1 + math.cos(math.pi * i / (steps - 1))))
        graph.replay()
        step = i + 1
        if step in cuts or step in (10, steps):
            value = float(loss)
            if not math.isfinite(value):
                raise RuntimeError(f'nonfinite loss for {key} at update {step}: {value}')
            say(f'  {step}/{steps} loss {value:.5f} | {time.perf_counter()-started:.1f}s')
            if step in cuts:
                snapshots[f'snap_{step}'] = enc(model.snapshot())
    snapshots['final'] = enc(model.snapshot())
    training = dict(updates=steps, lr=[lo, hi], pool=pool, batch=b, initial_loss=first, final_loss=float(loss),
                    ohfm=dict(zip(('positive_gap_failures', 'correct_low_margin_fill', 'excluded_negative_gap', 'masked_slots'),
                                  selected_stats.tolist())), seconds=time.perf_counter()-started)
    del graph, loss, opt, model, update
    gc.collect()
    torch.cuda.empty_cache()
    return snapshots, training


class Panel:
    def __init__(self, directory):
        source = directory / 'v5_panel.rs'
        template = (v5.ROOT / 'src/qaia_v5_decoder.rs').read_text(encoding='utf-8')
        source.write_text(template + '\nconst USE_POST:bool=false;\nstatic CONFIGS:[Config;0]=[];\n', encoding='utf-8')
        dll = source.with_suffix('.dll')
        subprocess.run([*t24.RUST, str(source), '-o', str(dll)], check=True)
        self.lib = ct.CDLL(str(dll))
        self.run = self.lib.qaia_v5_panel
        self.run.argtypes = [ct.c_size_t]*4 + [ct.c_float, ct.c_void_p, ct.c_size_t] + [ct.c_void_p]*4 + [ct.c_uint8]
        self.run.restype = None

    def errors(self, case, encoded, post=False):
        n, k, b, stride, snr, packed, llr, truth = t24.V4Panel.pack(case)
        args = np.frombuffer(base64.b64decode(encoded), np.uint8)
        out = np.zeros(2, np.uint32)
        self.run(n, k, b, stride, snr, args.ctypes.data, len(args), packed.ctypes.data, llr.ctypes.data,
                 truth.ctypes.data, out.ctypes.data, post)
        return out.tolist()


def compile_decoder(path, version):
    exe = path / f'{version}.exe'
    subprocess.run(['rustc', *t24.RUST_FLAGS, str(v5.ROOT / f'submission/main_{version}.rs'), '-o', str(exe)], check=True)
    return exe


def raw_case(case):
    idx, _, _, _, snr, llr, info = case
    n, k = llr.shape[1], info.shape[1]
    H = t21.full_h(n, idx)
    return n, k, H, t21.raw_input(n, k, snr, H, llr)


def compare_systematic(case, exes):
    n, k, _, raw = raw_case(case)
    info = case[-1]
    out = {}
    for tag, exe in exes.items():
        decoded, seconds = ev.run_decoder_cmd(str(exe), raw, len(info), n)
        errors = int(np.count_nonzero(decoded[:, :k] != info))
        out[tag] = dict(errors=errors, score=t24.score(errors / info.size), seconds=seconds)
    return out


def v12_cases(cases, v12):
    return [compare_systematic(case, {'v12': v12})['v12']['score'] for case in cases]


def run_buckets(builder, panel, v12, keys, use_post):
    doc = checkpoint_doc()
    rows = doc['buckets']
    v13 = t24.load_json(W / 'params_v13.json', None)
    original = {(c['N'], c['K'], c['band'], c['snr_band']): c['encoded'] for c in v13['configs']}
    old12 = t24.t23.v12_selection()
    bank, last = None, None
    for key in keys:
        text = t24.key_text(key)
        if text in rows:
            continue
        n, k, band, seg = key
        say(f'TRAIN {len(rows)+1}/96: {key}')
        zero = None
        if n == 1296:
            start = v5.upgrade(v4.decode_bucket(base64.b64decode(original[key])), seg)
        else:
            zero = rows[t24.key_text((1296, round(1296*k/n), band, seg))]['encoded']
            start = v5.decode_bucket(base64.b64decode(zero))
        pending = doc.get('pending')
        if pending is not None and pending['key'] == text:
            candidates, training = pending['candidates'], pending['training']
            say(f'RESUME selection: {key}')
        else:
            if last != key[:3]:
                bank, last = rows_for(key[:3], builder), key[:3]
            candidates, training = train(key, bank, start)
            doc['pending'] = dict(key=text, candidates=candidates, training=training)
            t21.write_json(PROGRESS, doc)
        lo, hi = v4.seg_range(k/n, seg)
        v12_key = qi.choose_config(n, k, float(band[2:]), (lo+hi)*.5)
        v12_init = old12[v12_key]['params']
        candidates = {'v12_sync_transfer': enc(v5.v12_floor(v12_init, seg)), 'warm_start': enc(start), **candidates}
        if zero is not None:
            del candidates['warm_start']  # same decoded schedule; evaluate original bytes directly
            candidates['1296_zero_shot'] = zero
        cases = t24.selection_cases(key, builder, seed=SELECT_SEED, b=500)
        scores = {}
        with ThreadPoolExecutor(max_workers=1) as workers:
            old_scores = workers.submit(v12_cases, cases, v12)
            for tag, encoded in candidates.items():
                scores[tag] = [t24.score(panel.errors(case, encoded, use_post)[int(use_post)] / (500 * k)) for case in cases]
            baseline = old_scores.result()
        winner = max(scores, key=lambda tag: sum(scores[tag]))
        gap = sum(scores[winner]) - sum(baseline)
        say(f'SELECT {key}: {winner} {sum(scores[winner]):.3f} | frozen v12 {sum(baseline):.3f} | {gap:+.3f}')
        rows[text] = dict(encoded=candidates[winner], chosen=winner, training=training, panel=scores,
                          frozen_v12=baseline, selection_gap_vs_frozen_v12=gap)
        del doc['pending']
        t21.write_json(PROGRESS, doc)
    return rows


def pilot_passed(means, min_v12=PILOT_MIN_V12):
    return (means['overall']['v12'] >= min_v12 and means['overall']['v13'] >= 0
            and min(*means['high'].values(), *means['rate34'].values()) >= 0)


def pilot(builder, panel, exes):
    if PILOT.exists():
        return t24.load_json(PILOT, None)
    buckets = run_buckets(builder, panel, exes['v12'], PILOT_KEYS, False)
    rows = []
    for p in t24.pilot_cases(builder):
        key, data = p['key'], p['data']
        k = data[-1].shape[1]
        baselines = compare_systematic(data, exes)
        errors = panel.errors(data, buckets[t24.key_text(key)]['encoded'], True)
        scores = [t24.score(e/(500*k)) for e in errors]
        rows.append(dict(key=list(key), snr=p['snr'], **baselines,
                         base=dict(errors=errors[0], score=scores[0]), post=dict(errors=errors[1], score=scores[1])))
        say(f'PILOT {key} {p["snr"]:.3f}: v12 {baselines["v12"]["score"]:.3f}, v13 {baselines["v13"]["score"]:.3f}, v14 {scores[0]:.3f}, +M5 {scores[1]:.3f}')
    high = [r for r in rows if r['key'][3] == 'high']
    rate34 = [r for r in rows if r['key'][1] / r['key'][0] == .75]
    mean = lambda subset, a, b: float(np.mean([r[a]['score'] - r[b]['score'] for r in subset]))
    use_post = mean(rows, 'post', 'base') > 0 and all(r['post']['score'] >= r['base']['score'] for r in high)
    chosen = 'post' if use_post else 'base'
    meds = {name: {v: mean(subset, chosen, v) for v in ('v12', 'v13')}
            for name, subset in (('overall', rows), ('high', high), ('rate34', rate34))}
    # Conservative interpretation of "no clear regression": neither subgroup mean may be negative.
    doc = dict(rows=rows, use_post=use_post, gate=dict(passed=pilot_passed(meds), mean_delta=meds,
               overall_min_v12=PILOT_MIN_V12, post_mean=mean(rows, 'post', 'base'), subgroup_minimum=0.))
    t21.write_json(PILOT, doc)
    report(doc)
    say(f'PILOT GATE: {doc["gate"]} | M5={use_post}')
    return doc


def export(directory, gate):
    if not gate['gate']['passed']:
        raise RuntimeError('Phase 1 failed; export is not allowed')
    if PARAMS.exists() or SOURCE.exists():
        if not (PARAMS.exists() and SOURCE.exists()):
            raise FileExistsError('only one freeze artifact exists; refusing to overwrite')
        v5.loads(PARAMS)
        return SOURCE.stat().st_size
    rows = checkpoint_doc()['buckets']
    banks = {t24.parse_key(text): row['encoded'] for text, row in rows.items()}
    source = v5.render(banks, gate['use_post'])
    if len(source) >= 524_288:
        raise ValueError(f'oversized v14 source: {len(source)} B')
    check = directory / 'main_v14.rs'
    check.write_bytes(source)
    subprocess.run(['rustc', *t24.RUST_FLAGS, str(check), '-o', str(directory / 'export_v14.exe')], check=True)
    configs = [dict(N=n, K=k, R=k/n, band=band, snr_band=seg, encoded=banks[n,k,band,seg]) for n,k,band,seg in v5.KEYS]
    t21.write_json(PARAMS, dict(zip(v4.SCHEMA_FIELDS, v5.SCHEMA, strict=True), use_post=gate['use_post'], configs=configs))
    with SOURCE.open('xb') as f:
        f.write(source)
    say(f'FROZEN: {len(source):,} bytes, 96 buckets')
    return len(source)


def alignment(exe, builder, bank):
    from task6 import encode_h_llr
    from verify_task10 import dense_bits
    torch.set_num_threads(4)
    result, seconds, peak = t24.run_rust(exe, SAMPLE)
    rows = [dict(name='Sample 1', mismatches=sum(a != b for a, b in zip(result.split(), SAMPLE_ANS.split(), strict=True)),
                 seconds=seconds, peak_bytes=peak)]
    def small(name, raw, H, L, snr, k):
        mean = float(H.sum()/len(H))
        key = v4.choose_config(H.shape[1], k, mean, snr)
        params = v5.decode_bucket(base64.b64decode(bank['encoded'][key]))
        py = v5.reference(H, L, snr, params, post=bank['use_post'])
        result, elapsed, peak_mem = t24.run_rust(exe, raw)
        rs = np.fromstring(result.decode(), dtype=np.uint8, sep=' ').reshape(py.shape)
        return dict(name=name, mismatches=int((py != rs).sum()), seconds=elapsed, peak_bytes=peak_mem)
    case = t21.synthetic_case((648, 324, 'rw8'), 6.9, 21261299, builder, True, 16)
    _, k, h, raw = raw_case(case)
    rows.append(small('648 rw8 B=16, systematic', raw, h, case[5], case[4], k))
    data = sd.sample_batch(48, .5, 16, snr_db=6., rng=np.random.default_rng(3), d_info=4)
    h = data['H'].copy()
    h[0] ^= h[1]
    if v4.eliminate(h) is not None:
        raise RuntimeError('N-spin fixture unexpectedly systematic')
    L = data['llr'].astype(np.float32)
    rows.append(small('48 B=16, non-systematic N-spin', encode_h_llr(48, 24, 6., h, L), h, L, 6., 24))
    case = t21.synthetic_case((3888, 1944, 'rw9'), 7.5, t21.UNSEEN_SEED, builder, False, 500)
    n, k, h, _ = raw_case(case)
    g = np.concatenate((np.eye(k, dtype=np.uint8), h[:, :k].T), axis=1)
    raw = encode_h_llr(n, k, case[4], h, case[5]) + dense_bits(g)
    result, elapsed, peak_mem = t24.run_rust(exe, raw)
    rs = np.fromstring(result.decode(), dtype=np.uint8, sep=' ').reshape(500, n)
    expected = v4.systematic_words(torch.as_tensor(rs[:, :k].copy()), v4.geometry(h), h).numpy()
    rows.append(dict(name='3888 rw9 B=500, maximum fixture', unsatisfied=int((rs != expected).sum()),
                     seconds=elapsed, peak_bytes=peak_mem, meets_local_time_target=elapsed < 2.))
    return rows


def accept(directory, builder, gate):
    if not gate['gate']['passed'] or not (SOURCE.exists() and PARAMS.exists()):
        raise RuntimeError('accept requires a passing pilot and both already-frozen v14 artifacts')
    receipt = t24.load_json(ACCEPT, {})
    if PUBLIC.exists() or receipt.get('public_started'):
        raise FileExistsError('public37 was already started; no repeat allowed')
    exes = {v: compile_decoder(directory, v) for v in VERSIONS}
    size = SOURCE.stat().st_size
    if size >= 524_288:
        raise ValueError(f'oversized frozen source: {size} B')
    bank = v5.loads(PARAMS)
    bank['encoded'] = {(x['N'], x['K'], x['band'], x['snr_band']): x['encoded'] for x in bank['configs']}
    checks = alignment(exes['v14'], builder, bank)
    receipt = dict(source_bytes=size, rustc_zero_warnings=True, alignment=checks, public_started=False)
    t21.write_json(ACCEPT, receipt)
    for check in checks:
        say('ALIGN', check)
    if any(r.get('mismatches', 0) or r.get('unsatisfied', 0) for r in checks):
        report(gate, receipt)
        raise RuntimeError('synthetic alignment failed; public37 not opened')
    regular, historical = t21.holdouts(builder, exes)
    if (len(regular), len(historical)) != (128, 112):
        raise RuntimeError('incomplete 240-case holdout')
    receipt.update(regular=regular, historical=historical, public_started=True)
    t21.write_json(ACCEPT, receipt)
    say('SYNTHETIC ACCEPTANCE COMPLETE; starting the one read-only public37 pass')
    results = []
    for name, raw, parsed, truth in ev.iter_public37():
        n, k, b, snr = parsed[:4]
        results.append(dict(name=name, n=n, k=k, b=b, snr=snr, **t24.compare(raw, n, k, truth, exes)))
    if len(results) != 37:
        raise RuntimeError(f'public37 incomplete: {len(results)} cases; do not reread')
    t21.write_json(PUBLIC, results)
    receipt['public_complete'] = True
    t21.write_json(ACCEPT, receipt)
    report(gate, receipt, results)


def report(pilot_result, receipt=None, public=None):
    gate = pilot_result['gate']
    status = '通过' if gate['passed'] else '未通过，未扩训、冻结或读取公开数据'
    lines = ['# Task 25｜DU-QAIA-V5 训练与验收', '', f'**Phase 1：{status}。**', '',
             '## 四条细则核对（按本任务给出的口径）', '', '| 项 | 实现 |', '|---|---|',
             '| 1 | 六轨同公式同桶表，随机多样性由各自初始状态/PRNG 种子产生；轨间在 50 步内不交换数据。 |',
             '| 2 | 50 次全向量同步迭代；先从旧状态聚合，再写一次全部节点。无分块或 `kb=2`。 |',
             '| 3 | 仅节点/校验态持久化，边仅描述拓扑并参与行内计算；无 BP、Min-Sum 或每边消息状态。 |',
             f'| 4 | 6 原始 + 4 共识候选；M5 {"启用一次" if pilot_result["use_post"] else "不纳入"}。用成对似然择优，系统码候选重编码。 |',
             '', 'OU 与早期信道门控在第 38 步（从 0 起）清零，终段关闭随机驱动；确定性校验反馈仍在运行。',
             '', '## 12 点先导（500 帧/点）', '', '| 桶 | SNR | v12 | v13 | V5 | V5+M5 |', '|---|---:|---:|---:|---:|---:|']
    for r in pilot_result['rows']:
        n, k, band, seg = r['key']
        lines.append(f'| {n}/{k} {band} {seg} | {r["snr"]:.3f} | ' + ' | '.join(f'{r[v]["score"]:.3f}' for v in ('v12', 'v13', 'base', 'post')) + ' |')
    lines += ['', '| 分组 | 较 v12 分/H | 较 v13 分/H |', '|---|---:|---:|']
    for group, d in gate['mean_delta'].items():
        lines.append(f'| {group} | {d["v12"]:+.3f} | {d["v13"]:+.3f} |')
    wins = sum(r['base']['score'] > r['v12']['score'] for r in pilot_result['rows'])
    rw9_high = next(r for r in pilot_result['rows'] if r['key'] == [1296, 648, 'rw9', 'high'])
    lines.extend(['', f'关闭 M5 时，V5 对 v12 的点胜数为 {wins}/{len(pilot_result["rows"])}；'
                  f'1296 rw9 high 较 v13 {rw9_high["base"]["score"] - rw9_high["v13"]["score"]:+.3f} 分。',
                  f'M5 先导均差 {gate["post_mean"]:+.3f} 分/H；要求严格为正且 high 各点不降。',
                  f'当前门槛：整体 vs v12 ≥ +{gate["overall_min_v12"]:.2f}，vs v13 ≥ 0；'
                  'high 与 R=3/4 各自对两基线的分组均差均 ≥ 0。'])
    if release := pilot_result.get('phase2_approval'):
        original = release['original_gate']
        before = '通过' if original['passed'] else '未通过'
        lines.extend(['', f'原先导按 +{original["overall_min_v12"]:.2f} 分/H 的旧门槛判定为**{before}**。'
                      f'规划方于 {release["date"]} 正式批准将门槛改为 +{gate["overall_min_v12"]:.2f} 分/H 并放行 Phase 2；'
                      '其余门槛不变。该决定基于同一批 12 点实测，未修改数据、未重训先导桶，M5 仍关闭。'])
    if receipt is not None:
        lines.extend(['', '## 冻结后工程验收', '', f'源码 {receipt["source_bytes"]:,} B；`rustc --edition=2024 -O -Dwarnings` 通过。'])
        for a in receipt['alignment']:
            errs = a.get('mismatches', a.get('unsatisfied'))
            lines.append(f'- {a["name"]}：{errs} 差异/校验失败，{a["seconds"]:.3f} s，峰值 {a["peak_bytes"]/2**20:.2f} MiB。')
    if public is not None:
        lines.extend(['', '## 240 例合成留出及一次 public37', '', '| 集合 | v10 | v12 | v13 | v14 |', '|---|---:|---:|---:|---:|'])
        for label, cases in (('240 合成留出', receipt['regular'] + receipt['historical']), ('public37', public)):
            lines.append(f'| {label} | ' + ' | '.join(f'{sum(r[v]["score"] for r in cases):.3f}' for v in VERSIONS) + ' |')
        gaps = [r['selection_gap_vs_frozen_v12'] for r in checkpoint_doc()['buckets'].values()]
        lines.extend(['', f'96 桶均在本桶合成面板上比较可导出的 V5 载体，另实测原版 v12；{sum(g<0 for g in gaps)} 桶低于原版 v12。'
                      '选优不等价于对未见数据零退步。未自动提交平台。', '',
                      '文件：`weights/params_v14.json`、`submission/main_v14.rs`、`weights/task25_pilot.json`、'
                      '`weights/task25_progress.json`、`weights/task25_acceptance.json`、`weights/task25_public37.json`。'])
    elif not gate['passed']:
        lines += ['', '记录：`weights/task25_pilot.json`、`weights/task25_progress.json`；无正式 v14 冻结产物。']
    REPORT.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('pilot', 'full', 'export', 'accept', 'all'))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='qaia_task25_', ignore_cleanup_errors=True) as tmp:
        path = Path(tmp)
        gate = t24.load_json(PILOT, None)
        if args.phase in ('full', 'export', 'accept') and (not gate or not gate['gate']['passed']):
            parser.error('Phase 1 must pass before Phase 2 or 3')
        if args.phase in ('pilot', 'full', 'all'):
            if args.phase == 'pilot' and gate is not None:
                say('Pilot exists:', gate['gate'])
                return 0 if gate['gate']['passed'] else 2
            if not torch.cuda.is_available():
                parser.error('training requires CUDA')
            say('TASK25', args.phase, '|', torch.cuda.get_device_name(DEVICE))
            builder = t24.LowFour(path)
            panel = Panel(path)
            v12 = compile_decoder(path, 'v12')
            if gate is None:
                gate = pilot(builder, panel, {'v12': v12, 'v13': compile_decoder(path, 'v13')})
            if not gate['gate']['passed']:
                return 2
            if args.phase == 'pilot':
                return 0
            ordered = [k for n in (1296, 648, 1944, 3888) for k in v5.KEYS if k[0] == n and k not in PILOT_KEYS]
            run_buckets(builder, panel, v12, ordered, gate['use_post'])
        if args.phase in ('full', 'export', 'all'):
            export(path, gate)
        if args.phase in ('accept', 'all'):
            accept(path, builder if args.phase == 'all' else t24.LowFour(path), gate)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())


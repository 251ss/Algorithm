"""Single Task 14 acceptance: compiled builds, CPU parity, fixed synthetic, blind public."""
from __future__ import annotations

from collections import Counter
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
import qaia_models as qm
import synth_data as sd
from task6 import encode_h_llr
from task10 import ALIGN_SEED, LowFour, ROOT, WEIGHTS, topology
from task11 import write_json
from task14 import B_PANEL, key_of
from train_full import score
from test_export_rust import SAMPLE, SAMPLE_ANS
from verify_task6 import peak_working_set, run_rust
from verify_task10 import dense_bits, full_h
from verify_task13 import compare, fixed_holdouts

SUB = ROOT / 'submission'
V10, V11 = (WEIGHTS / f'params_v{v}.json' for v in (10, 11))
PUBLIC = WEIGHTS / 'task14_public37.json'
RECEIPT = WEIGHTS / 'task14_acceptance.json'
ENGINEERING = WEIGHTS / 'task14_engineering.json'
SYNTH_CANDIDATE = WEIGHTS / 'task14_synthetic_candidate.json'
REPORT = WEIGHTS / 'TASK14_REPORT.md'
RECOVERY = WEIGHTS / 'task14_floor_recovery.json'
RUST = ('--edition=2024', '-O', '-Dwarnings')


def read_json(path):
    return qi.loads_params(path.read_text(encoding='utf-8'))


def export(weights, source):
    subprocess.run([sys.executable, str(ROOT / 'src/export_rust.py'), '--weights', str(weights),
                    '--out', str(source)], check=True)
    data = source.read_bytes()
    assert len(data) < 524_288
    return data


def rust_compile(source, directory, name):
    exe = directory / f'{name}.exe'
    subprocess.run(['rustc', *RUST, source, '-o', exe], check=True)
    return exe


def wsl_compile(data):
    target = f'/tmp/qaia_task14_{os.getpid()}'
    subprocess.run(['wsl', '--', '/usr/bin/rustc', '--crate-name', 'qaia_v11', *RUST,
                    '-o', target, '-'], input=data, check=True)
    subprocess.run(['wsl', '--', 'rm', '-f', '--', target], check=True)


def cpu(weights):
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    stream = sys.stdin.buffer
    n, k, b, snr = stream.readline().split()
    n, k, b, snr = int(n), int(k), int(b), float(snr)
    h = np.stack([np.fromstring(stream.readline(), dtype=np.uint8, sep=' ') for _ in range(n-k)])
    llr = np.stack([np.fromstring(stream.readline(), dtype=np.float32, sep=' ') for _ in range(b)])
    while stream.read(1 << 16):
        pass
    assert h.shape == (n-k, n) and llr.shape == (b, n)
    graph = qm.SparseParityGraph.from_H(h, torch.device('cpu'))
    p = qi.load_config(weights, n, k, np.count_nonzero(h)/(n-k), snr)
    counts = []
    select = qi.select_ensemble
    def counted(x, unsat, bicm, joint, qam_sel, cons_alpha, valid):
        mask = unsat.amin(dim=1) > 0
        if cons_alpha:
            counts.append(int(mask.sum()))
        return select(x, unsat, bicm, joint, qam_sel, cons_alpha, valid)
    qi.select_ensemble = counted
    out = qi.decode(torch.from_numpy(llr), graph, p, snr=snr).numpy()
    sys.stdout.buffer.write(dense_bits(out))
    print(peak_working_set(), sum(counts), file=sys.stderr, flush=True)


def align(raw, n, b, weights, exe, *, sample=False):
    rust, elapsed, peak = run_rust(exe, raw)
    start = time.perf_counter()
    process = subprocess.run([sys.executable, __file__, '--python-cpu', str(weights)], input=raw,
                             capture_output=True, check=True, timeout=240)
    cpu_elapsed = time.perf_counter() - start
    cpu_peak, consensus = map(int, process.stderr.split())
    pred = np.frombuffer(rust, dtype=np.uint8)
    ref = np.frombuffer(process.stdout, dtype=np.uint8)
    assert pred.shape == ref.shape
    mismatches = int(np.count_nonzero(pred != ref))
    if sample:
        assert rust.strip() == SAMPLE_ANS, rust
    row = dict(bits=b*n, mismatches=mismatches, rust_seconds=elapsed, rust_peak_bytes=peak,
               python_seconds=cpu_elapsed, python_peak_bytes=cpu_peak, all_failed_consensus=consensus)
    print('ALIGN', row, flush=True)
    assert mismatches == 0, row
    return row


def migrated_v10():
    doc = read_json(V10)
    for c in doc['configs']:
        c['params'] = qi.normalize_config(c)
    doc['schema_version'] = qi.SCHEMA[0]
    return doc


def maximum(directory, builder, exes, doc, weights, *, saved_fixture=None, v10_reference=None):
    def valid(c):
        p = qi.normalize_config(c)
        return (key_of(c)[:2] == (3888, 1944) and p['ensemble_mode'] == 2 and p['cons_alpha'] == .25
                and p['sigma_r'] > 0. and p['n_info_blocks'] and (p['qam_lsb'].any() or p['qam_msb'].any())
                and not np.array_equal(p['kappa_gate'], p['kappa_opp']))
    natural = next((c for c in reversed(doc['configs']) if valid(c)), None)
    if natural is None and saved_fixture is not None:
        return saved_fixture
    if natural is None:
        key = (3888, 1944, 'rw9', 'high')
        c = next(c for c in doc['configs'] if key_of(c) == key)
        p = qi.normalize_config(c)
        c['params'] = qi.quantize_params(dict(p, kappa_opp=.55*p['kappa_gate'], ensemble_mode=2.,
                                             qam_sel=1., cons_alpha=.25, sigma_r=.12, n_info_blocks=8.))
        assert valid(c)
        weights, fixture = (directory / f'branch_fixture.{ext}' for ext in ('json', 'rs'))
        write_json(weights, doc)
        export(weights, fixture)
        exe = rust_compile(fixture, directory, 'branch_fixture')
    else:
        key = key_of(natural)
        exe = exes['v11']
    n, k, band, _ = key
    rng = np.random.default_rng(ALIGN_SEED)
    idx, rw, _, _ = topology(key[:3], rng, builder, False)
    h = full_h(n, idx)
    b, snr = 500, qm.snr_reference(k/n) + .45
    assert qi.choose_config(n, k, float(rw.mean()), snr) == key
    info = rng.integers(0, 2, size=(b,k), dtype=np.uint8)
    parity = (info[:, idx[:, :int(band[2:])-1]].sum(-1) & 1).astype(np.uint8)
    llr = sd.modulate_awgn_llr_16qam(np.concatenate((info, parity), axis=1), snr, rng).astype(np.float32)
    raw = encode_h_llr(n, k, snr, h, llr) + dense_bits(np.concatenate((np.eye(k, dtype=np.uint8), h[:, :k].T), axis=1))
    metrics = align(raw, n, b, weights, exe)
    metrics.update(route=key, branch_fixture=natural is None, mode=2, sigma_r=.12, cons_alpha=.25,
                   directional_gate=True, blocks=int((natural or c)['params']['n_info_blocks']))
    for version in ('v9', 'v10'):
        if version in exes:
            _, sec, rss = run_rust(exes[version], raw)
            metrics[version] = dict(seconds=sec, peak_bytes=rss)
    if v10_reference is not None:
        metrics['v10'] = v10_reference
    metrics['under_1_5s'] = metrics['rust_seconds'] < 1.5
    metrics['peak_drop_percent'] = 100. * (1. - metrics['rust_peak_bytes'] / metrics['v10']['peak_bytes'])
    assert metrics['all_failed_consensus'] > 0, metrics
    print('MAXIMUM', metrics, flush=True)
    return metrics


def public_once(exes):
    with PUBLIC.open('x', encoding='utf-8') as out:
        out.write('{"state":"started"}\n')
    rows = []
    for name, raw, (n, k, b, snr, *_), truth in ev.iter_public37():
        rows.append(dict(name=name, n=n, k=k, b=b, snr=snr, **compare(raw, n, k, truth, exes)))
    assert len(rows) == 37
    write_json(PUBLIC, rows)
    return rows


def report(training, receipt=None, engineering=None, *, candidate=None):
    rows = training['rows'] if 'rows' in training else training['configs']
    passed = sum(r['selected_score'] >= r['frozen_score'] for r in rows)
    wins = sum(r['selected_score'] > r['frozen_score'] for r in rows)
    bad = [r for r in rows if r['selected_score'] < r['frozen_score']]
    lines = ['# Task 14（v11）QAIA 训练与验收', '',
             f'- 全预算完成 {len(rows)}/64 桶、{sum(len(r["training"])*r["steps"] for r in rows):,} 次优化更新；'
             f'其中 {sum(len(r["training"]) == 2 for r in rows)}/12 桶跑完 Jacobi / Colored 两条路径。累计 {training["seconds"]/60:.2f} 分钟。',
             f'- 原版 v10 同面板保底：{passed}/{len(rows)} 桶不退化，{wins} 桶严格提升。'
             'v11 第 0 步采用 v10 原始参数和新动力学；它不是原版 v10 保底分。',
             '- 训练：48 拓扑/桶（12 非规则）、4 个 SNR 分层、半比特 BER 地板；200 帧 × 6 点独立合成选优。'
             '原始 v10 第 0 步正常计分，但 σₓ₀ < 0.85 不允许入选。',
             '- 推理：50 次节点更新，每码字最多 6 条独立轨迹；块内先更新节点状态、再整体刷新自旋；终态选优使用未倾斜信道。',
             '', '| N | 已训练 | 逐桶保底通过 | v10 选优总分 | v11 选优总分 |', '|---:|---:|---:|---:|---:|']
    for n in qi.LENGTHS:
        group = [r for r in rows if r['key'][0] == n]
        lines.append(f'| {n} | {len(group)}/16 | {sum(r["passing"] for r in group)}/{len(group)} | '
                     f'{sum(r["frozen_score"] for r in group):.4f} | {sum(r["selected_score"] for r in group):.4f} |')
    repaired = sum(r.get('eligibility_reselected', False) for r in rows)
    if repaired:
        lines += ['', f'- {repaired} 个早期桶用已保存的参数及面板证据重新选优，未重训。受 low 更新影响的 mode 2 候选重新计分；原分数单列保留。']
    targeted = [r for r in rows if 'pre_floor_recovery' in r]
    if targeted:
        lines += ['', f'- {len(targeted)} 桶经同一合成面板补选或修正 low 救援依赖；'
                  '冻结前的对照分数与逐点 BER 证据见 `task14_floor_recovery.json`。']
    elif bad and RECOVERY.exists():
        lines += ['', '- 已有单桶补选证据 `task14_floor_recovery.json`，将在 64 桶训练完成后统一复核。']
    if bad:
        lines += ['', '低于原版 v10 保底的桶：']
        for r in bad:
            index = qi.CONFIG_KEYS.index(tuple(r['key'])) + 1
            probes = [read_json(f) for f in WEIGHTS.glob(f'task14_floor_probe_{index}*.json')]
            best = max([r['selected_score'], *(entry['score'] for entry in probes)])
            extra = f'；补选最高 {best:.5f}' if best > r['selected_score'] else ''
            lines.append(f'- `{tuple(r["key"])}`：v10 {r["frozen_score"]:.5f}，原网格 {r["selected_score"]:.5f}{extra}。')
        if candidate:
            lines += ['', '- 对未通过桶，留出候选保留原网格已评分的 low/high 组合；未把仍未过线的补选 low 写入救援路径。']
    tested = receipt or candidate or engineering
    if tested:
        build_label = "冻结版" if receipt else "冻结候选（未激活）" if candidate else "工程测试件（非最终训练权重）"
        lines += ['', f'- {build_label}源码 {tested["source_bytes"]:,} B；'
                  'Windows、WSL `/usr/bin/rustc --edition=2024 -O -Dwarnings` 均通过。', '',
                  '| 用例 | Python CPU / Rust 一致位数 | v11 Rust 耗时 | v11/v10 峰值工作集 |',
                  '|---|---:|---:|---:|']
        for name, r in zip(('Sample 1', '3888/1944/B=500'), tested['alignment'], strict=True):
            v10_peak = f' / {r["v10"]["peak_bytes"]/2**20:.1f} MiB' if 'v10' in r else ''
            lines.append(f'| {name} | {r["bits"]-r["mismatches"]:,}/{r["bits"]:,} | '
                         f'{r["rust_seconds"]:.3f} s | {r["rust_peak_bytes"]/2**20:.1f} MiB{v10_peak} |')
        mx = tested['alignment'][-1]
        lines += ['', f'- 最大点{"使用强制分支测试参数（非最终参数）" if mx["branch_fixture"] else "使用已冻结参数"}；'
                  f'`kappa_opp != kappa_gate`、mode=2、σᵣ=0.12、α=0.25，实测 {mx["all_failed_consensus"]} 帧进入共识；'
                  f'同输入 v10 耗时 {mx["v10"]["seconds"]:.3f} s，峰值工作集下降 {mx["peak_drop_percent"]:.1f}%。']
    results = receipt or candidate
    if results:
        counts = Counter(int(row['selected']['ensemble_mode']) for row in rows)
        lines += ['', f'- 入选 mode 0/1/2：{counts[0]}/{counts[1]}/{counts[2]}；'
                  f'σᵣ=0.12：{sum(float(r["selected"]["sigma_r"]) > 0 for r in rows)}/64。',
                  '- 240 例沿用 Task 13 固定合成留出；' +
                  ('public37 在冻结后只读一次，不用于选优。' if receipt else
                   'v11 候选未达到 64 桶保底，未读取 public37，未改动正式提交。'), '',
                  '| 同输入数据 | v9 得分 / 总耗时 | v10 得分 / 总耗时 | v11 得分 / 总耗时 | v11−v10 |',
                  '|---|---:|---:|---:|---:|']
        datasets = [('合成规则留出', results['regular']), ('合成历史留出', results['history']),
                    ('合成合计', results['regular'] + results['history'])]
        if receipt:
            datasets.append(('public37', receipt['public37']))
        for label, vals in datasets:
            scores = [sum(r[v]['score'] for r in vals) for v in ('v9', 'v10', 'v11')]
            times = [sum(r[v]['seconds'] for r in vals) for v in ('v9', 'v10', 'v11')]
            cells = ' | '.join(f'{s:.4f} / {t:.3f}s' for s, t in zip(scores, times, strict=True))
            lines.append(f'| {label}（{len(vals)}） | {cells} | {scores[-1]-scores[-2]:+.4f} |')
        lines += ['', '- 逐例证据：' + ('`task14_acceptance.json`' if receipt else '`task14_synthetic_candidate.json`') +
                  '；只读本地评估，未联网提交。']
    else:
        lines += ['', '- 最终验收未完成；未读取 public37，未把部分候选分数当作留出或公开成绩。']
    lines += ['', '- 逐桶进度与全网格分数：`task14_progress.json`；全训练完成后生成 `task14_training.json`。', '']
    REPORT.write_text('\n'.join(lines), encoding='utf-8')


def apply_floor_recovery(training_path, training):
    if not RECOVERY.exists() or not training['failures']:
        return training
    progress_path = WEIGHTS / 'task14_progress.json'
    progress = read_json(progress_path)
    transforms = {tuple(t['key']): t for t in read_json(RECOVERY)['changes']}
    assert all(key in qi.CONFIG_KEYS for key in transforms)
    assert all((*key[:3], 'high') in transforms for key in transforms if key[-1] == 'low')
    for i, key in enumerate(qi.CONFIG_KEYS):
        if key not in transforms:
            continue
        replacement = transforms[key]
        row = training['configs'][i]
        assert tuple(row['key']) == key
        if 'pre_floor_recovery' in row:
            assert row['pre_floor_recovery'] == replacement['before'] and row['selected_score'] == replacement['score']
            continue
        assert replacement['before'] == row['selected_score']
        assert replacement['frozen'] == row['frozen_score']
        params = qi.quantize_params(replacement['params'])
        assert params['sigma_x0'] >= .85
        errors = replacement['errors']
        den = B_PANEL * key[1]
        assert len(errors) == 6 and all(0 <= e <= den and isinstance(e, int) for e in errors)
        merit = sum(score(e/den) for e in errors)
        assert merit == replacement['score'] and merit >= row['frozen_score']
        row.update(pre_floor_recovery=row['selected_score'], selected_score=merit, selected_errors=errors,
                   selected=replacement['options'], passing=True, won=merit > row['frozen_score'])
        if 'grid' in replacement:
            row['before_low_repair_mode2'] = [t for t in row['grid'] if t['options']['ensemble_mode'] == 2.]
            row['grid'] = replacement['grid']
        progress['rows'][i] = row
        progress['configs'][i]['params'] = params
    training['failures'] = [r['key'] for r in training['configs'] if not r['passing']]
    write_json(progress_path, progress)
    if not training['failures']:
        doc = dict(zip(qi.SCHEMA_FIELDS, qi.SCHEMA, strict=True), configs=progress['configs'])
        write_json(V11, doc)
    write_json(training_path, training)
    return training


def replace_bytes(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_bytes(data)
    temp.replace(path)


def main(*, engineering=False):
    if not engineering and (PUBLIC.exists() or RECEIPT.exists()):
        raise FileExistsError('Task 14 blind test already started; do not repeat')
    if engineering and ENGINEERING.exists():
        raise FileExistsError('engineering alignment already exists')
    training_path = WEIGHTS / ('task14_progress.json' if engineering else 'task14_training.json')
    training = read_json(training_path)
    if not engineering:
        assert [tuple(r['key']) for r in training['configs']] == list(qi.CONFIG_KEYS)
        training = apply_floor_recovery(training_path, training)
        if any(r['selected_score'] < r['frozen_score'] for r in training['configs']):
            report(training, engineering=read_json(ENGINEERING) if ENGINEERING.exists() else None)
            raise RuntimeError('v11 missed the same-panel frozen-v10 floor; no public read or activation')
    prior = read_json(ENGINEERING) if ENGINEERING.exists() else None
    if not engineering:
        # Keep live v10 source/weights paired through final synthetic acceptance.
        active = WEIGHTS / 'params.json'
        original = V10.read_bytes()
        assert active.read_bytes() == original, 'expected the active v10 bank before verification'
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        directory = Path(tmp)
        doc = migrated_v10() if engineering else read_json(V11)
        if not engineering:
            assert doc['configs'] == read_json(WEIGHTS / 'task14_progress.json')['configs']
            assert all(c['params']['sigma_x0'] >= .85 for c in doc['configs'])
        weights = directory / 'fixture_base.json' if engineering else V11
        if engineering:
            write_json(weights, doc)
        source = directory / 'main.rs'
        data = export(weights, source)
        exes = {v: rust_compile(SUB / f'main_{v}.rs', directory, v) for v in ('v9', 'v10') if not engineering or v == 'v10'}
        exes['v11'] = rust_compile(source, directory, 'v11')
        wsl_compile(data)
        sample = align(SAMPLE, 14, 1, weights, exes['v11'], sample=True)
        builder = LowFour(directory)
        large = maximum(directory, builder, exes, doc, weights,
                        saved_fixture=prior['alignment'][-1] if prior else None)
        result = dict(source_bytes=len(data), alignment=[sample, large])
        if engineering:
            write_json(ENGINEERING, result)
            report(read_json(WEIGHTS / 'task14_progress.json'), engineering=result)
            return
        assert large['under_1_5s'], ('maximum runtime exceeds acceptance budget', large)
        regular, history = fixed_holdouts(builder, exes, set())
        assert len(regular) + len(history) == 240
        # Freeze final code before reading any public evaluation data.
        for filename in ('main.rs', 'main_v11.rs'):
            replace_bytes(SUB / filename, data)
        replace_bytes(WEIGHTS / 'params.json', V11.read_bytes())
        replace_bytes(SUB / 'main.exe', exes['v11'].read_bytes())
        print('FROZEN: one read-only public37 pass', flush=True)
        result.update(regular=regular, history=history, public37=public_once(exes))
    write_json(RECEIPT, result)
    report(training, result)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--python-cpu':
        cpu(Path(sys.argv[2]))
    elif sys.argv[1:] == ['--progress']:
        if RECEIPT.exists():
            report(read_json(WEIGHTS / 'task14_training.json'), read_json(RECEIPT))
        elif SYNTH_CANDIDATE.exists():
            report(read_json(WEIGHTS / 'task14_training.json'), candidate=read_json(SYNTH_CANDIDATE))
        else:
            training = read_json(WEIGHTS / 'task14_progress.json')
            report(training, engineering=read_json(ENGINEERING) if ENGINEERING.exists() else None)
    else:
        engineering = sys.argv[1:] == ['--engineering']
        try:
            main(engineering=engineering)
        except Exception as exc:
            progress = WEIGHTS / 'task14_progress.json'
            if not PUBLIC.exists() and progress.exists():
                report(read_json(progress), engineering=read_json(ENGINEERING) if ENGINEERING.exists() else None)
                with REPORT.open('a', encoding='utf-8') as out:
                    out.write(f'\n- 验收未通过：`{type(exc).__name__}: {exc}`。\n')
            raise

"""Task 11: one native v7/v8 pass on each fixed holdout, then two CPU/native alignment cases."""
from __future__ import annotations

import re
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
from task6 import LEGACY_KEYS, encode_h_llr
from task7 import B_PANEL as HIST_B, HOLDOUT_SEED as HIST_SEED, panel as historical_panel
from task10 import ALIGN_SEED, B_PANEL, HOLDOUT_SEED, LowFour, ROOT, WEIGHTS, panel, topology
from task11 import write_json
from test_export_rust import SAMPLE, SAMPLE_ANS
from verify_task6 import peak_working_set, run_rust
from verify_task10 import dense_bits, full_h

PARAMS = WEIGHTS / 'params.json'
SOURCE = ROOT / 'submission/main.rs'
V7 = ROOT / 'submission/main_v7.exe'
V8 = ROOT / 'submission/main.exe'
RATE_NAMES = dict(zip(qi.RATES, ('1/2', '2/3', '3/4'), strict=True))


def compare(raw, n, k, truth, versions):
    scores = {}
    for version, exe in versions:
        result = subprocess.run([exe], input=raw, capture_output=True, check=True, timeout=120)
        assert not result.stderr, result.stderr
        bits = ev.parse_bits_text(result.stdout.decode('ascii'), len(truth), n)
        ber, score, errors = ev.compute_ber_and_score(bits, truth, k)
        scores[version] = dict(errors=errors, ber=ber, score=score)
    return scores


def holdouts(builder, reference, versions=(('v7', V7), ('v8', V8))):
    baseline = versions[0][0]
    low_four, historical = [], []
    for i, key in enumerate(qi.BASE_CONFIG_KEYS):
        n, k, _ = key
        for j, (idx, rw, _, cycles, snr, llr, truth) in enumerate(panel(key, i, HOLDOUT_SEED, 4, False, B_PANEL, builder), 1):
            route = qi.choose_config(n, k, float(rw.mean()), snr)
            assert route[:3] == key
            raw = encode_h_llr(n, k, snr, full_h(n, idx), llr)
            low_four.append(dict(key=key, case=j, route=route, snr=snr, four_cycles=cycles,
                                 **compare(raw, n, k, truth, versions)))
        print(f'LOW4 {i+1}/32 {key}', flush=True)
    for i, key in enumerate(LEGACY_KEYS):
        n, k, _ = key
        for j, data in enumerate(historical_panel(key, HIST_SEED), 1):
            snr, h = data['snr'], data['H']
            route = qi.choose_config(n, k, np.count_nonzero(h)/(n-k), snr)
            raw = encode_h_llr(n, k, snr, h, data['llr'])
            historical.append(dict(key=key, case=j, route=route, snr=snr,
                                   **compare(raw, n, k, data['codewords'], versions)))
        print(f'HISTORY {i+1}/28 {key}', flush=True)
    for group, new, old in (('low_four', low_four, reference['low_four']),
                            ('historical', historical, reference.get('historical', reference.get('history')))):
        assert len(new) == len(old), group
        for a, b in zip(new, old, strict=True):
            assert (tuple(a['key']), a['case'], a['snr'], a[baseline]['errors']) == \
                   (tuple(b['key']), b['case'], b['snr'], b[baseline]['errors']), (group, a, b)
    return low_four, historical


def python_cpu():
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    stream = sys.stdin.buffer
    n, k, b, snr = stream.readline().split()
    n, k, b, snr = int(n), int(k), int(b), float(snr)
    h = np.stack([np.fromstring(stream.readline(), dtype=np.uint8, sep=' ') for _ in range(n-k)])
    llr = np.stack([np.fromstring(stream.readline(), dtype=np.float32, sep=' ') for _ in range(b)])
    assert h.shape == (n-k, n) and llr.shape == (b, n)
    while stream.read(1 << 16):
        pass
    graph = qm.SparseParityGraph.from_H(h, torch.device('cpu'))
    p = qi.load_config(PARAMS, n, k, np.count_nonzero(h)/(n-k), snr)
    result = qi.decode(torch.from_numpy(llr), graph, p, snr=snr).numpy()
    sys.stdout.buffer.write(dense_bits(result))
    sys.stdout.buffer.flush()
    print(peak_working_set(), file=sys.stderr, flush=True)


def align_case(raw, n, k, b, route, name, blocks, baseline=None):
    rust, seconds, peak = run_rust(V8, raw)
    start = time.perf_counter()
    cpu = subprocess.run([sys.executable, __file__, '--python-cpu'], input=raw,
                         capture_output=True, check=True, timeout=240)
    wall = time.perf_counter() - start
    assert cpu.stderr.strip().isdigit(), cpu.stderr
    p, r = (ev.parse_bits_text(s.decode('ascii'), b, n) for s in (cpu.stdout, rust))
    row = dict(name=name, n=n, k=k, b=b, route=route, n_info_blocks=blocks, bits=b*n,
               mismatches=int(np.count_nonzero(p != r)), stdin_bytes=len(raw),
               python_seconds=wall, python_peak_bytes=int(cpu.stderr), rust_seconds=seconds, rust_peak_bytes=peak)
    if baseline is not None:
        _, old_seconds, old_peak = run_rust(baseline, raw)
        row.update(v8_seconds=old_seconds, v8_peak_bytes=old_peak)
    if name == 'Sample 1':
        row.update(output=rust.strip().decode('ascii'), expected=SAMPLE_ANS.decode('ascii'))
    print('ALIGN', row, flush=True)
    return row


def alignment(builder, configs, baseline=None):
    banks = {(x['N'], x['K'], x['band'], x['snr_band']): int(x['params']['n_info_blocks']) for x in configs}
    sample_route = qi.choose_config(14, 7, 7., 6.)
    sample = align_case(SAMPLE, 14, 7, 1, sample_route, 'Sample 1', banks[sample_route], baseline)
    preferred = (3888, 1944, 'rw9', 'low')
    routes = [key for key, blocks in banks.items() if key[:2] == (3888, 1944) and blocks]
    assert routes, 'No N=3888, K=1944 bank selected Colored Block-GS on the independent selection panels'
    if baseline is not None:
        by_key = {(x['N'], x['K'], x['band'], x['snr_band']): x['params'] for x in configs}
        qam_routes = [key for key, blocks in banks.items()
                      if key[0] == 3888 and blocks and qi.qam_enabled(by_key[key])]
        old_configs = qi.loads_params((WEIGHTS / 'params_v8.json').read_text(encoding='utf-8'))['configs']
        old_blocks = {(c['N'], c['K'], c['band'], c['snr_band']): c['params']['n_info_blocks'] for c in old_configs}
        # Time the same block count whenever possible, so acceleration is not
        # confounded by comparing newly colored v9 against synchronous v8.
        matching = [k for k in qam_routes if banks[k] == old_blocks[k]]
        routes = matching or qam_routes or routes
        preferred = max(routes, key=lambda k: (k[1] == 1944, banks[k]))
    key = preferred if preferred in routes else routes[0]
    n, k, band, half = key
    mid = qm.snr_reference(k/n)
    b, snr = 500, mid + (-.05 if half == 'low' else .45)
    rng = np.random.default_rng(ALIGN_SEED)
    idx, _, _, _ = topology(key[:3], rng, builder, False)
    h = full_h(n, idx)
    generator = np.concatenate((np.eye(k, dtype=np.uint8), h[:, :k].T), axis=1)
    info = rng.integers(0, 2, size=(b, k), dtype=np.uint8)
    word = np.concatenate((info, (info[:, idx[:, :int(band[2:])-1]].sum(-1) & 1).astype(np.uint8)), axis=1)
    llr = sd.modulate_awgn_llr_16qam(word, snr, rng).astype(np.float32)
    raw = encode_h_llr(n, k, snr, h, llr) + dense_bits(generator)
    return [sample, align_case(raw, n, k, b, key, '最大规模', banks[key], baseline)]


def report(training, receipt):
    buckets = training['configs']
    improved = sum(x['won'] for x in buckets)
    before = sum(x['frozen_score'] for x in buckets)
    after = sum(x['selected_score'] for x in buckets)
    runtime_note = '，超过 15–20 分钟目标' if training['seconds'] > 1200 else ''
    lines = ['# Task 11（v8）Colored Block-GS Hessian-LQA', '',
             '- 64 个半区专桶；50 步、6 路纯节点态。权重 binary16 内嵌，动力学使用 f32。',
             f"- RTX 5080：{sum(x['steps'] for x in buckets):,} 次更新，训练与选优 {training['seconds']/60:.2f} 分钟{runtime_note}。",
             f'- 独立选优面板：{improved}/64 桶严格超过量化冻结 v7，其余保留；式(8)合计 {before:.6f} → {after:.6f}。',
             f"- Rust 单文件 {receipt['source_bytes']:,} 字节，`rustc --edition=2024 -O -Dwarnings` 通过。", '',
             '| Rust 固定留出 | H 数 | 原始 v7 式(8) | v8 式(8) | Δ |', '|---|---:|---:|---:|---:|']
    groups = (('低四环', receipt['low_four']), ('历史', receipt['history']),
              ('合计', receipt['low_four'] + receipt['history']))
    for label, rows in groups:
        for rate, name in (*RATE_NAMES.items(), (None, '总分')):
            subset = [x for x in rows if rate is None or x['key'][1]/x['key'][0] == rate]
            a, b = (sum(x[v]['score'] for x in subset) for v in ('v7', 'v8'))
            lines.append(f'| {label} {name} | {len(subset)} | {a:.6f} | {b:.6f} | {b-a:+.6f} |')
    lines.extend(['', f'- 低四环 seed `{HOLDOUT_SEED}`（B={B_PANEL}），历史 seed `{HIST_SEED}`（B={HIST_B}）；均不参与训练和选优。', '',
                  '| Python CPU / Rust | 输出一致 | Python 端到端 / 峰值 RSS | Rust 端到端 / 峰值 RSS |',
                  '|---|---:|---:|---:|'])
    for a in receipt['alignment']:
        lines.append(f"| {a['name']}（{a['n_info_blocks']} 个信息块） | {a['bits']-a['mismatches']:,}/{a['bits']:,} | "
                     f"{a['python_seconds']:.3f} s / {a['python_peak_bytes']/2**20:.1f} MiB | "
                     f"{a['rust_seconds']:.3f} s / {a['rust_peak_bytes']/2**20:.1f} MiB |")
    sample = receipt['alignment'][0]
    lines.extend(['', f"- Sample 1 输出 `{sample['output']}`；与题面{'一致' if sample['output'] == sample['expected'] else '不一致'}。",
                  '- 分桶、留出及逐项对齐明细：`task11_training.json`、`task11_acceptance.json`。'])
    assert len(lines) <= 40
    (WEIGHTS / 'TASK11_REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    training = qi.loads_params((WEIGHTS / 'task11_training.json').read_text(encoding='utf-8'))
    reference = qi.loads_params((WEIGHTS / 'task10_acceptance.json').read_text(encoding='utf-8'))
    assert (HOLDOUT_SEED, HIST_SEED) == (1020261129, 720261129)
    assert tuple(training['configs'][-1]['key']) == qi.CONFIG_KEYS[-1] and len(training['configs']) == 64
    configs = qi.loads_params(PARAMS.read_text(encoding='utf-8'))['configs']
    size = SOURCE.stat().st_size
    assert size < 512_000 and V8.is_file()
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        builder = LowFour(directory)
        low, hist = holdouts(builder, reference)
        aligned = alignment(builder, configs)
    receipt = dict(source_bytes=size, low_four=low, history=hist, alignment=aligned,
                   seconds=time.perf_counter()-started)
    write_json(WEIGHTS / 'task11_acceptance.json', receipt)
    report(training, receipt)
    assert len(low) == 128 and len(hist) == 112
    assert all(x['mismatches'] == 0 and max(x['rust_seconds'], x['python_seconds']) < 120 for x in aligned)
    assert aligned[0]['output'] == aligned[0]['expected']



def selection_timing(builder, configs, route):
    """One hot 6×200 timing per layout; hold model and channel fields fixed."""
    from task11 import Selection, packed_plans, prepare
    from task12 import SELECT_SEED, TRAIN_SEED

    key = tuple(route)
    config = next(c for c in configs if (c['N'], c['K'], c['band'], c['snr_band']) == key)
    p = qi.normalize_config(config)
    _, cases, _, fast = prepare(qi.CONFIG_KEYS.index(key), key, builder,
                                train_seed=TRAIN_SEED, select_seed=SELECT_SEED, fast=True)
    legacy = packed_plans(key[0], int(key[2][2:]) - 1, cases)
    times = {}
    for name, plans in (('prefix_suffix', legacy), ('single_slot', fast)):
        test = Selection(key, cases, plans, p, torch.device('cuda'), legacy_plans=legacy)
        test.evaluate(p)  # build/warm the graph outside the measurement
        started = time.perf_counter()
        test.evaluate(p)
        times[name] = time.perf_counter() - started
        del test
    return times

def task12_report(training, receipt):
    rows = training['configs']
    merged = receipt['low_four'] + receipt['history']
    public = receipt['public37']
    won = sum(r['won'] for r in rows)
    converted = sum(r['won'] and not r['frozen_blocks'] for r in rows)
    jacobi = sum(not r['frozen_blocks'] for r in rows)
    train_time = training['seconds'] / 60
    time_note = '达到' if train_time <= 22 else '未达'
    lines = ['# Task 12（v9）Gray 16-QAM QAIA', '',
             '- 50 个串行步、6 条独立轨迹；信息块在前、度 1 校验块在后。权重 binary16，动力学 f32。',
             '- 单槽行只连乘非活跃列；多槽行维持前缀/后缀积。冻结 v8 桶保留原乘积结合顺序与 BICM，不重新训练。',
             f'- RTX 5080：{sum(r["steps"] for r in rows):,} 次优化更新，训练和选优 {train_time:.2f} 分钟（{time_note} 22 分钟上限）。',
             f'- 合成选优面板：64/64 不退化；{won}/64 严格提升；v8 Jacobi 桶转为着色 {converted}/{jacobi}。',
             '- 选优面板每桶 6×200；含规则与不规则矩阵的同 SNR 中点案例，快筛只用 2 个边界点各 64 帧。上述不退化只针对选优面板，不是留出或线上保证。',
             f'- 单文件 {receipt["source_bytes"]:,} B；Windows 与 WSL `/usr/bin/rustc --edition=2024 -O -Dwarnings` 均通过。', '',
             '| N | 严格胜出 | Jacobi→着色 | 选优面板 v8 → v9 | 固定留出 v8 → v9（Δ） |',
             '|---:|---:|---:|---:|---:|']
    for length in (*qi.LENGTHS, None):
        group = [r for r in rows if length is None or r['key'][0] == length]
        hold = [r for r in merged if length is None or r['key'][0] == length]
        a, b = (sum(r[f'{v}_score'] for r in group) for v in ('frozen', 'selected'))
        ha, hb = (sum(r[v]['score'] for r in hold) for v in ('v8', 'v9'))
        count = sum(r['won'] for r in group)
        conv = sum(r['won'] and not r['frozen_blocks'] for r in group)
        old_jacobi = sum(not r['frozen_blocks'] for r in group)
        lines.append(f'| {length or "合计"} | {count}/{len(group)} | {conv}/{old_jacobi} | '
                     f'{a:.4f} → {b:.4f} | {ha:.4f} → {hb:.4f} ({hb-ha:+.4f}) |')
    lines += ['', f'- 固定合成留出共 {len(merged)} 个实例（低四环 `{HOLDOUT_SEED}`、历史 `{HIST_SEED}`），不参与选优。',
              f'- `public37` 最终只读盲测：历史本地 v8 `784.4811` → v9 `{public["score"]:.4f}` '
              f'（Δ `{public["score"]-784.4811:+.4f}`；Zip36：`766.9252` → `{public["zip36"]:.4f}`）；'
              f'v9 本机单点峰值 `{public["peak_seconds"]:.3f} s`。未做线上提交，不能与 v8 线上分数或线上时延直接比较。', '',
              '| 用例 | Python/Rust 一致位数 | Python v9 用时 / 峰值 RSS | Rust v8 用时 / 峰值 RSS | Rust v9 用时 / 峰值 RSS |',
              '|---|---:|---:|---:|---:|']
    for r in receipt['alignment']:
        fmt = lambda sec, mem: f'{r[sec]:.3f} s / {r[mem]/2**20:.1f} MiB'
        lines.append(f'| {r["name"]} | {r["bits"]-r["mismatches"]:,}/{r["bits"]:,} | '
                     f'{fmt("python_seconds", "python_peak_bytes")} | {fmt("v8_seconds", "v8_peak_bytes")} | '
                     f'{fmt("rust_seconds", "rust_peak_bytes")} |')
    largest = receipt['alignment'][1]['route']
    lines += ['', f'- 最大规模测速桶：`{tuple(largest)}`，B=500；Rust v8/v9 使用完全相同的输入。']
    perf = receipt.get('selection_timing')
    if perf is not None:
        a, b = (perf[k] for k in ('prefix_suffix', 'single_slot'))
        lines += ['', f'- RTX 5080 同一 QAM 参数、同一 `N=3888` 合成面板（6×200），仅切换行积布局：'
                      f'热态选优 `{a:.3f} s → {b:.3f} s`（`{a/b:.2f}×`，不含图捕获）。']
    lines += ['', '- 训练、留出和公测明细：`task12_training.json`、`task12_acceptance.json`、`task12_public37.log`。']
    (WEIGHTS / 'TASK12_REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def verify_task12():
    started = time.perf_counter()
    training = qi.loads_params((WEIGHTS / 'task12_training.json').read_text(encoding='utf-8'))
    reference = qi.loads_params((WEIGHTS / 'task11_acceptance.json').read_text(encoding='utf-8'))
    assert [tuple(r['key']) for r in training['configs']] == list(qi.CONFIG_KEYS)
    assert all(r['selected_score'] >= r['frozen_score'] for r in training['configs'])
    configs = qi.loads_params(PARAMS.read_text(encoding='utf-8'))['configs']
    baseline = ROOT / 'submission/main_v8.exe'
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        builder = LowFour(directory)
        aligned = alignment(builder, configs, baseline)
        assert aligned[0]['output'] == aligned[0]['expected']
        assert all(r['mismatches'] == 0 and r['rust_seconds'] < 120 and r['rust_peak_bytes'] < 2**30 for r in aligned)
        low, hist = holdouts(builder, reference, (('v8', baseline), ('v9', V8)))
        route = aligned[1]['route']
        p = next(c['params'] for c in configs if (c['N'], c['K'], c['band'], c['snr_band']) == tuple(route))
        perf = selection_timing(builder, configs, route) if qi.qam_enabled(p) else None
    receipt = dict(source_bytes=SOURCE.stat().st_size, low_four=low, history=hist, alignment=aligned,
                   selection_timing=perf, seconds=time.perf_counter()-started)
    write_json(WEIGHTS / 'task12_acceptance.json', receipt)
    log = WEIGHTS / 'task12_public37.log'
    if not log.exists():
        result = subprocess.run([sys.executable, str(ROOT / 'src/eval.py'), '--cmd', 'submission/main.exe',
                                 '--dataset', 'public37'], cwd=ROOT, capture_output=True)
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors='replace'))
        log.write_bytes(result.stdout)
    text = log.read_text(encoding='utf-8')
    cases = re.findall(r'^\s*(?:\d{2}|publish)\s+.*\s(\d+\.\d+)\s+YES\s*$', text, re.MULTILINE)
    assert len(cases) == 37
    public = dict(score=float(re.search(r'All cases total score: (\S+)', text)[1]),
                  zip36=float(re.search(r'Zip 36 total score: (\S+)', text)[1]),
                  peak_seconds=max(map(float, cases)))
    receipt.update(public37=public, seconds=time.perf_counter()-started)
    write_json(WEIGHTS / 'task12_acceptance.json', receipt)
    task12_report(training, receipt)


if __name__ == '__main__':
    if sys.argv[1:] == ['--python-cpu']:
        python_cpu()
    elif sys.argv[1:] == ['--task12']:
        verify_task12()
    else:
        main()

"""Export v7 and run the two frozen Rust comparisons and two CPU/Rust alignment cases."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

import eval as ev
from export_rust import render
import qaia_infer as qi
import qaia_models as qm
import synth_data as sd
from task6 import LEGACY_KEYS, encode_h_llr, legacy_band
from task7 import B_PANEL as HIST_B, HOLDOUT_SEED as HIST_SEED, panel as historical_panel
from task10 import ALIGN_SEED, B_PANEL, CHECKPOINTS, GRID, HOLDOUT_SEED, LowFour, ROOT, WEIGHTS, frozen_v5, panel, topology
from test_export_rust import SAMPLE, SAMPLE_ANS
from verify_task6 import peak_working_set, run_rust

PARAMS = WEIGHTS / 'params.json'
SOURCE = ROOT / 'submission/main.rs'
V5 = ROOT / 'submission/main_v5.exe'
V7 = ROOT / 'submission/main.exe'
RATES = (('1/2', .5), ('2/3', 2/3), ('3/4', .75))


def dense_bits(bits):
    rows = np.empty((len(bits), 2*bits.shape[1]), dtype=np.uint8)
    rows[:, ::2] = bits + ord('0')
    rows[:, 1::2] = ord(' ')
    rows[:, -1] = ord('\n')
    return rows.tobytes()


def full_h(n, idx):
    dense = np.zeros((len(idx), n+1), dtype=np.uint8)
    dense[np.arange(len(idx))[:, None], idx] = 1
    return dense[:, :n]


def cycles_and_overlap(packed, k):
    """Count repeated unordered column pairs across rows without a dense P^T P."""
    a, b = np.triu_indices(packed.shape[1], 1)
    _, counts = np.unique(packed[:, a].astype(np.int64) * k + packed[:, b], return_counts=True)
    return int((counts * (counts-1)//2).sum()), int(counts.max(initial=0))


def raw_compare(raw, n, k, truth):
    row, outputs = {}, []
    for tag, exe in (('v5', V5), ('v7', V7)):
        finished = subprocess.run([exe], input=raw, capture_output=True, check=True, timeout=120)
        assert not finished.stderr, finished.stderr
        outputs.append(finished.stdout)
        bits = ev.parse_bits_text(finished.stdout.decode('ascii'), len(truth), n)
        ber, merit, errors = ev.compute_ber_and_score(bits, truth, k)
        row[tag] = dict(errors=errors, ber=ber, score=merit)
    return row, outputs[0] == outputs[1]


def low_four_holdout(builder, trained):
    rows = []
    for index, key in enumerate(qi.CONFIG_KEYS):
        n, k, band = key
        m = n - k
        rw = int(band[2:])-1
        degree = rw*m//k
        for case, data in enumerate(panel(key, index, HOLDOUT_SEED, 4, False, B_PANEL, builder), 1):
            idx, weights, deg, native_cycles, snr, llr, truth = data
            assert np.all(weights == rw+1) and np.all(deg[:k] == degree) and np.all(deg[k:] == 1)
            assert np.all(np.bincount(idx[:, :rw].ravel(), minlength=k) == degree)
            assert np.all(np.diff(idx[:, :rw], axis=1) > 0)
            assert qi.choose_config(n, k, float(weights.mean())) == key
            observed, overlap = cycles_and_overlap(idx[:, :rw], k)
            assert observed == native_cycles and overlap <= 2
            rng = np.random.default_rng(np.random.SeedSequence([HOLDOUT_SEED, index, case, 2026]))
            _, random_rows = sd.generate_sparse_p(m, k, np.full(m, rw), np.full(k, degree), rng)
            random_cycles, _ = cycles_and_overlap(np.stack(random_rows), k)
            # A native decoder consumes all stdin, even though its decisions use only H and LLR.
            raw = encode_h_llr(n, k, snr, full_h(n, idx), llr)
            scores, identical = raw_compare(raw, n, k, truth)
            frozen = not trained[key]['won']
            rows.append(dict(key=key, rate=k/n, case=case, snr=snr, frozen=frozen, identical=identical,
                             four_cycles=observed, random_four_cycles=random_cycles, max_column_overlap=overlap,
                             **scores))
        print(f'LOW4 {index+1}/32 {key}', flush=True)
    return rows


def history_holdout(trained):
    old = json.loads((WEIGHTS / 'task9_acceptance.json').read_text(encoding='utf-8'))
    assert old['holdout_seed'] == HIST_SEED and old['holdout_B'] == HIST_B
    reference = {(tuple(r['key']), r['case']): r for r in old['rows']}
    hot_map = (dict(zip(qi.BANDS[0], ('low', 'mid', 'high', 'high'))),
               dict(zip(qi.BANDS[1], ('low', 'mid', 'high'))), {'rw7': 'all'})
    rows = []
    for index, key in enumerate(LEGACY_KEYS):
        n, k, _ = key
        rate = k/n
        for case, data in enumerate(historical_panel(key, HIST_SEED), 1):
            snr, h = data['snr'], data['H']
            mean_rw = np.count_nonzero(h)/(n-k)
            route = qi.choose_config(n, k, mean_rw)
            old_band = legacy_band(rate, mean_rw)
            mapped = hot_map[qi.RATES.index(rate)][route[2]] == old_band
            raw = encode_h_llr(n, k, snr, h, data['llr'])
            scores, identical = raw_compare(raw, n, k, data['codewords'])
            expected = reference[key, case]
            assert snr == expected['snr'] and scores['v5']['errors'] == expected['v5']['errors'], (key, case)
            rows.append(dict(key=key, route=route, rate=rate, case=case, snr=snr, mapped=mapped,
                             frozen=not trained[route]['won'], identical=identical, **scores))
        print(f'HISTORY {index+1}/28 {key}', flush=True)
    return rows


def python_cpu():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    stream = sys.stdin.buffer
    n, k, b, snr = stream.readline().split()
    n, k, b, snr = int(n), int(k), int(b), float(snr)
    m = n-k
    h = np.stack([np.fromstring(stream.readline(), dtype=np.uint8, sep=' ') for _ in range(m)])
    llr = np.stack([np.fromstring(stream.readline(), dtype=np.float32, sep=' ') for _ in range(b)])
    assert h.shape == (m, n) and llr.shape == (b, n)
    while stream.read(1 << 16):
        pass
    graph = qm.SparseParityGraph.from_H(h, torch.device('cpu'))
    params = qi.load_config(PARAMS, n, k, np.count_nonzero(h)/m)
    result = qi.decode(torch.from_numpy(llr), graph, params, S=6, snr=snr).numpy()
    sys.stdout.buffer.write(dense_bits(result))
    sys.stdout.buffer.flush()
    # The actual Python child reports its own peak, including startup and input parsing.
    print(peak_working_set(), file=sys.stderr, flush=True)


def align_case(raw, n, k, b, route, name):
    rust, s_rust, peak_rust = run_rust(V7, raw)
    started = time.perf_counter()
    child = subprocess.run([sys.executable, __file__, '--python-cpu'], input=raw,
                           capture_output=True, check=True, timeout=120)
    s_cpu = time.perf_counter() - started
    assert child.stderr.strip().isdigit(), child.stderr
    p = ev.parse_bits_text(child.stdout.decode('ascii'), b, n)
    r = ev.parse_bits_text(rust.decode('ascii'), b, n)
    result = dict(name=name, n=n, k=k, b=b, route=route, bits=b*n,
                  mismatches=int(np.count_nonzero(p != r)), stdin_bytes=len(raw),
                  python_seconds=s_cpu, python_peak_bytes=int(child.stderr.strip()),
                  rust_seconds=s_rust, rust_peak_bytes=peak_rust)
    if name == 'Sample 1':
        result.update(output=rust.strip().decode('ascii'), expected=SAMPLE_ANS.decode('ascii'))
    print('ALIGN', result, flush=True)
    return result


def alignment(builder):
    sample = align_case(SAMPLE, 14, 7, 1, qi.choose_config(14, 7, 7.), 'Sample 1')
    n, k, b, snr = 3888, 1944, 500, 6.7
    key = n, k, 'rw9'
    rng = np.random.default_rng(ALIGN_SEED)
    idx, _, _, _ = topology(key, rng, builder, False)
    h = full_h(n, idx)
    p = h[:, :k]
    generator = np.concatenate((np.eye(k, dtype=np.uint8), p.T), axis=1)
    info = rng.integers(0, 2, size=(b, k), dtype=np.uint8)
    word = np.concatenate((info, (info[:, idx[:, :8]].sum(-1) & 1).astype(np.uint8)), axis=1)
    llr = sd.modulate_awgn_llr_16qam(word, snr, rng).astype(np.float32)
    raw = encode_h_llr(n, k, snr, h, llr) + dense_bits(generator)
    return [sample, align_case(raw, n, k, b, key, '最大规模')]


def report(training, receipt):
    trained = training['configs']
    won = sum(r['won'] for r in trained)
    before, after = (sum(row[f'{v}_score'] for row in trained) for v in ('v5', 'selected'))
    aligned = receipt['alignment']
    low = receipt['low_four']
    hist = receipt['historical']
    frozen = [r for r in low + hist if r['frozen'] and r.get('mapped', True)]
    cycles = sum(r['four_cycles'] for r in low)
    random_cycles = sum(r['random_four_cycles'] for r in low)
    ratio = f'{random_cycles / cycles:.2f}×' if cycles else '全部清零'
    exceeds = ' 超过约 10–13 分钟的目标。' if training['seconds'] > 780 else ''
    lines = ['# Task 10（v7）Hessian-Damped LQA', '',
             f'- RTX 5080 上完成 32 × 750 = 24,000 次更新。完整训练与选优耗时 **{training["seconds"] / 60:.2f} 分钟**。' + exceeds,
             '- 初次训练在第 4 桶遇到贪心末尾的约束冲突，加入保度换边修复后，前三桶作为完整运行的一部分重训。',
             '- 每桶 86 个严格双正则、10 个轻度非正则训练拓扑。`S=1` CUDA Graph，B=64/48/32/20。后 25 步仅监督信息位。',
             '- 选优每桶 8 H × 200 字，7 个双正则 H 覆盖含端点的 SNR 区间。4 个检查点、24 组初值，`S=6`。',
             f'- 与零曲率、零预条件、无阶梯的冻结 v5 参数同场比较，**{won}/32** 桶严格胜出。面板总分 {before:.6f} → {after:.6f}（{after-before:+.6f}）。',
             f'- Rust 单文件 {receipt["source_bytes"]:,} 字节，`rustc --edition=2024 -O -Dwarnings` 零警告。', '',
             '| 单次 Rust 留出 | H 数 | v5 式(8) | v7 式(8) | Δ |', '|---|---:|---:|---:|---:|']
    for rows, label in ((low, '低四环'), (hist, '历史')):
        for suffix, rate in (*RATES, ('总计', None)):
            group = [r for r in rows if rate is None or r['rate'] == rate]
            a, b = (sum(r[v]['score'] for r in group) for v in ('v5', 'v7'))
            lines.append(f'| {label} {suffix} | {len(group)} | {a:.6f} | {b:.6f} | {b-a:+.6f} |')
    lines += ['', f'- 低四环留出 seed `{HOLDOUT_SEED}`，B=200。四环 {random_cycles:,} → {cycles:,}（{ratio}），最大列重叠 {max(r["max_column_overlap"] for r in low)}。',
              f'- 历史留出 seed `{HIST_SEED}`，B={HIST_B}。v5 信息位错误数与历史记录逐例相符。',
              (f'- 使用冻结参数且路由映射相同的留出用例中，{sum(r["identical"] for r in frozen)}/{len(frozen)} 个 Rust 输出逐位相同。'
               if frozen else '- 所有导出桶均采用训练参数。精确冻结的 v5 参数用于选优面板的比较。'), '',
              '| Python CPU / Rust | 对齐 | CPU 端到端 / 峰值 RSS | Rust 端到端 / 峰值 RSS |', '|---|---:|---:|---:|']
    for a in aligned:
        lines.append(f'| {a["name"]} | {a["bits"]-a["mismatches"]:,}/{a["bits"]:,} | '
                     f'{a["python_seconds"]:.3f} s / {a["python_peak_bytes"]/2**20:.1f} MiB | '
                     f'{a["rust_seconds"]:.3f} s / {a["rust_peak_bytes"]/2**20:.1f} MiB |')
    sample = aligned[0]
    lines += [f'- Sample 1 输出 `{sample["output"]}`，{"符合" if sample["output"] == sample["expected"] else "偏离"}题面答案。',
              '- 训练、选优和单次验收明细见 `task10_training.json` 与 `task10_acceptance.json`。']
    assert len(lines) <= 40
    (WEIGHTS / 'TASK10_REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    training = json.loads((WEIGHTS / 'task10_training.json').read_text(encoding='utf-8'))
    trained = {tuple(r['key']): r for r in training['configs']}
    assert tuple(trained) == qi.CONFIG_KEYS
    for row in trained.values():
        assert row['steps'] == 750 and tuple(c['step'] for c in row['checks']) == CHECKPOINTS
        assert len(row['grid']) == 2*len(GRID) and len(row['v5_errors']) == 8
        assert row['won'] == (row['candidate_score'] > row['v5_score'])
    frozen = frozen_v5()
    doc = qi.loads_params(PARAMS.read_text(encoding='utf-8'))
    for config in doc['configs']:
        key = (config['N'], config['K'], config['band'])
        if not trained[key]['won']:
            for name, value in qi.normalize_config(config).items():
                assert np.array_equal(np.asarray(value).view(np.uint32), np.asarray(frozen[key][name]).view(np.uint32))
    source = render(PARAMS).encode('utf-8')
    assert len(source) < 512_000
    SOURCE.write_bytes(source)
    compile_result = subprocess.run(['rustc', '--edition=2024', '-O', '-Dwarnings', SOURCE, '-o', V7],
                                    capture_output=True, check=True)
    assert not compile_result.stderr, compile_result.stderr
    print(f'EXPORT {len(source)} bytes (rustc clean)', flush=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        builder = LowFour(directory)
        aligned = alignment(builder)
        low = low_four_holdout(builder, trained)
        history = history_holdout(trained)
    assert len(low) == 128 and len(history) == 112
    receipt = dict(source_bytes=len(source), low_four_seed=HOLDOUT_SEED, historical_seed=HIST_SEED,
                   alignment_seed=ALIGN_SEED, low_four=low, historical=history, alignment=aligned)
    (WEIGHTS / 'task10_acceptance.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')
    report(training, receipt)
    assert all(a['mismatches'] == 0 for a in aligned), aligned
    assert aligned[0]['output'] == aligned[0]['expected'], aligned[0]


if __name__ == '__main__':
    python_cpu() if sys.argv[1:] == ['--python-cpu'] else main()

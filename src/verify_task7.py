"""One frozen Task 8 holdout comparison and one Python/Rust alignment pass."""
from __future__ import annotations

import json
import subprocess
import time

import numpy as np
import torch

import eval as ev
import qaia_infer as qi
import qaia_models as qm
import synth_data as sd
from task7 import ALIGN_SEED, B_PANEL, HOLDOUT_SEED, ROOT, WEIGHTS, encode_h_llr, panel, load_v4
from test_export_rust import SAMPLE, SAMPLE_ANS
from verify_task6 import run_rust

V4 = ROOT / 'submission/main_v4.exe'
V5 = ROOT / 'submission/main.exe'
PARAMS = WEIGHTS / 'params.json'
CPU = torch.device('cpu')


def comparison():
    rows = []
    for key in qi.CONFIG_KEYS:
        n, k, band = key
        for case, data in enumerate(panel(key, HOLDOUT_SEED), start=1):
            raw = encode_h_llr(n, k, data['snr'], data['H'], data['llr'])
            row = {'N': n, 'K': k, 'rate': k/n, 'band': band, 'case': case, 'snr': data['snr']}
            for version, path in (('v4', V4), ('v5', V5)):
                result = subprocess.run([path], input=raw, capture_output=True, check=True, timeout=120)
                assert not result.stderr, result.stderr
                pred = ev.parse_bits_text(result.stdout.decode('ascii'), B_PANEL, n)
                ber, score, errors = ev.compute_ber_and_score(pred, data['codewords'], k)
                row[version] = {'errors': errors, 'ber': ber, 'score': score}
            rows.append(row)
        print(f'HOLDOUT {key}', flush=True)
    return rows


def alignment_case(raw, H, llr, snr, name):
    b, n = llr.shape
    k = n - len(H)
    out, rust_seconds, peak = run_rust(V5, raw)
    rust = ev.parse_bits_text(out.decode('ascii'), b, n)
    graph = qm.SparseParityGraph.from_H(H, CPU)
    params = qi.load_config(PARAMS, n, k, np.count_nonzero(H) / len(H))
    started = time.perf_counter()
    python = qi.decode(torch.from_numpy(llr.astype(np.float32, copy=False)), graph, params, S=6, snr=snr).numpy()
    result = {'name': name, 'bits': b*n, 'mismatches': int(np.count_nonzero(python != rust)),
              'rust_seconds': rust_seconds, 'rust_peak_bytes': peak,
              'python_seconds': time.perf_counter() - started, 'stdin_bytes': len(raw)}
    if name == 'sample1':
        result['output'] = out.decode('ascii').strip()
        result['expected'] = SAMPLE_ANS.decode('ascii')
    print('ALIGN', result, flush=True)
    return result


def alignment():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    _, _, _, snr, H, llr, _ = ev.parse_input_text(SAMPLE.decode('ascii'))
    sample = alignment_case(SAMPLE, H, llr, snr, 'sample1')
    n, k, b, snr = 3888, 1944, 500, 6.7
    data = sd.sample_batch(n, 0.5, b, snr, np.random.default_rng(ALIGN_SEED), d_info=8)
    generator = np.concatenate([np.eye(k, dtype=np.uint8), data['P'].T], axis=1)
    tail = np.empty((k, 2*n), dtype=np.uint8)
    tail[:, ::2] = generator + ord('0')
    tail[:, 1::2] = ord(' ')
    tail[:, -1] = ord('\n')
    raw = encode_h_llr(n, k, snr, data['H'], data['llr']) + tail.tobytes()
    maximum = alignment_case(raw, data['H'], data['llr'], snr, 'maximum')
    return sample, maximum


def totals(rows):
    return tuple(sum(row[ver]['score'] for row in rows) for ver in ('v4', 'v5'))


def report(training, rows, aligned, source_bytes):
    buckets = training['configs']
    counts = [b['updates'] for b in buckets]
    selected = [b['selected'] for b in buckets]
    refs = sum(b['candidates'][0]['score'] for b in buckets)
    chose = sum(next(c['score'] for c in b['candidates'] if c['step'] == b['selected']) for b in buckets)
    doc = qi.loads_params(PARAMS.read_text(encoding='utf-8'))
    bank = {(c['N'], c['K'], c['band']): qi.normalize_config(c) for c in doc['configs']}
    v4 = load_v4()
    sample, maximum = aligned
    matched = sum(a['bits'] - a['mismatches'] for a in aligned)
    bits = sum(a['bits'] for a in aligned)
    omega_delta = max(float(np.max(np.abs(p['omega'] - v4[key]['omega']))) for key, p in bank.items())
    ranges = {name: np.array([p[name] for p in bank.values()]) for name in ('omega', 'theta_q', 'eta_nag', 'kappa_q')}
    range_text = '；'.join(f'`{name}` [{values.min():.6f}, {values.max():.6f}]' for name, values in ranges.items())
    text = [
        '# Task 8（v5）执行与验收报告', '',
        '## 训练与选优',
        '- 28 桶均从 v4 热启动；纯节点态 QAIA、50 步、6 路共享参数。训练每次更新重采合成 H、码字、LLR 和两个均匀噪声缓冲；选优/推理用确定性 xorshift64。',
        '- 后 25 步加权软 BER（校验位权重 0.1）：每字相对温度 `0.30 × mean(ell)`，停梯度 Softmin；批次对数权重 0.80/0.20，另加 0.15 BCE。',
        '- `omega` 直接继承 v4，独立学习率为 3 倍；`theta_q=eta_nag=0` 时新动力学退化为 v4，`kappa_q` 初值 0.6。',
        f'- 冻结权重范围：{range_text}；`omega` 相对 v4 的最大绝对变化 {omega_delta:.6f}。',
        f"- RTX 5080 单次训练（含选优）**{training['seconds']:.2f} s（{training['seconds']/60:.2f} min）**；{sum(counts):,} 次更新，{min(counts)}–{max(counts)} 步/桶；达到预定步数 {sum(b['updates']==b['target'] for b in buckets)}/28 桶。",
        f"- 选优 seed `{training['selection_seed']}`，4 H/桶、B=150；每 225 步及最终步按式(8)验证，只接受严格高于冻结 v4 的检查点。",
        f"- 选优合计 {refs:.6f} → {chose:.6f}（{chose-refs:+.6f}）；{sum(s > 0 for s in selected)}/28 桶采用微调，其余保留冻结 v4。", '',
        '## 冻结后的 Rust 留出对比',
        f'- 沿用 Task 7 留出 seed `{HOLDOUT_SEED}`：112 个未知 H、每 H 150 个码字；不参与本次训练/选优。未读取 `publish*`。', '',
        '| 码率 | H 数 | v4 式(8) | v5 式(8) | v5 − v4 |', '|---|---:|---:|---:|---:|',
    ]
    for label, group in [(r, [x for x in rows if x['rate'] == rate])
                         for r, rate in [('1/2', .5), ('2/3', 2/3), ('3/4', .75)]] + [('总计', rows)]:
        a, b = totals(group)
        text.append(f'| {label} | {len(group)} | {a:.6f} | {b:.6f} | {b-a:+.6f} |')
    text += ['', '## 单文件导出与 CPU 对齐',
             f'- schema v5，28 × 1,556 个 f32；`submission/main.rs` **{source_bytes:,} B**，仅 `std`；`rustc --edition=2024 -O -Dwarnings` 编译通过。',
             f"- 题面 Sample 1（`14 7 1 6.0`）：{sample['bits']-sample['mismatches']}/{sample['bits']} 位相同；Rust 输出 `{sample['output']}`，{'与题面一致' if sample['expected']==sample['output'] else '与题面不同'}。",
             f"- 最大合成规模 `N=3888, K=1944, B=500`（seed `{ALIGN_SEED}`）：{maximum['bits']-maximum['mismatches']:,}/{maximum['bits']:,} 位相同；两例合计 **{matched:,}/{bits:,}（{100*matched/bits:.9f}%）**。",
             f"- 最大规模 Rust 管道（含 H/LLR/G 输入与输出）：**{maximum['rust_seconds']:.6f} s / {maximum['rust_peak_bytes']/2**20:.3f} MiB** 峰值工作集；不含合成/序列化。Python CPU 解码 {maximum['python_seconds']:.3f} s。",
             f"- 严格逐位对齐门槛：{'通过' if matched == bits and sample['output'] == sample['expected'] else '未通过'}；按单次验收约定未复跑。",
             '- 结果仅适用于本次合成选优与留出集，不代表竞赛隐藏集得分。',
             '- 明细：`task8_training.json`、`task8_acceptance.json`。']
    (WEIGHTS / 'TASK8_REPORT.md').write_text('\n'.join(text) + '\n', encoding='utf-8')


def main():
    training = json.loads((WEIGHTS / 'task8_training.json').read_text(encoding='utf-8'))
    source_bytes = (ROOT / 'submission/main.rs').stat().st_size
    assert source_bytes < 512_000
    rows = comparison()
    assert len(rows) == 112
    aligned = alignment()
    receipt = {'holdout_seed': HOLDOUT_SEED, 'holdout_B': B_PANEL, 'alignment_seed': ALIGN_SEED,
               'source_bytes': source_bytes, 'rows': rows, 'alignment': aligned}
    (WEIGHTS / 'task8_acceptance.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    report(training, rows, aligned, source_bytes)
    print('HOLDOUT v4/v5:', totals(rows), flush=True)
    assert all(not a['mismatches'] for a in aligned) and aligned[0]['output'] == aligned[0]['expected']


if __name__ == '__main__':
    main()

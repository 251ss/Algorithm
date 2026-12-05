"""One final v10 acceptance: compile, CPU bit parity, fixed holdouts, then one public37 pass."""
from __future__ import annotations

from collections import Counter
import os
from pathlib import Path
import shutil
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
from export_rust import render
from task6 import LEGACY_KEYS, encode_h_llr
from task7 import HOLDOUT_SEED as HIST_SEED, panel as historical_panel
from task10 import ALIGN_SEED, B_PANEL, HOLDOUT_SEED, LowFour, ROOT, WEIGHTS, panel, topology
from task11 import write_json
from task13 import key_of
from test_export_rust import SAMPLE, SAMPLE_ANS
from verify_task6 import peak_working_set, run_rust
from verify_task10 import cycles_and_overlap, dense_bits, full_h

SUB = ROOT / 'submission'
PARAMS = WEIGHTS / 'params_v10.json'
VERSIONS = ('v8', 'v9', 'v10')
ACCEPTANCE = WEIGHTS / 'task13_acceptance.json'
PUBLIC = WEIGHTS / 'task13_public37.json'
SYNTH = WEIGHTS / 'task13_synthetic.json'
RUST = ('--edition=2024', '-O', '-Dwarnings')


def read_json(path):
    return qi.loads_params(path.read_text(encoding='utf-8'))


def compile_versions(directory):
    if PARAMS.read_bytes() != (WEIGHTS / 'params.json').read_bytes():
        raise ValueError('active parameters differ from frozen v10')
    source = render(PARAMS).encode('utf-8')
    if len(source) >= 524_288:
        raise ValueError('v10 submission exceeds size limit')
    tmp = directory / 'main.rs'
    tmp.write_bytes(source)
    exes = {}
    for ver in VERSIONS:
        p = tmp if ver == 'v10' else SUB / f'main_{ver}.rs'
        exes[ver] = directory / f'{ver}.exe'
        subprocess.run(['rustc', *RUST, str(p), '-o', str(exes[ver])], check=True)
    # Compile the same exact bytes in Linux without quoting/drive-path ambiguities.
    linux_exe = f'/tmp/qaia_task13_{os.getpid()}'
    subprocess.run(['wsl', '--', '/usr/bin/rustc', '--crate-name', 'qaia_v10', *RUST,
                    '-o', linux_exe, '-'], input=source, check=True)
    subprocess.run(['wsl', '--', 'rm', '-f', '--', linux_exe], check=True)
    return source, exes


def python_cpu():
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
    p = qi.load_config(PARAMS, n, k, np.count_nonzero(h)/(n-k), snr)
    result = qi.decode(torch.from_numpy(llr), graph, p, snr=snr).numpy()
    sys.stdout.buffer.write(dense_bits(result))
    print(peak_working_set(), file=sys.stderr, flush=True)


def align(raw, n, k, b, p, route, exes, *, sample=False):
    result, rust_time, peak = run_rust(exes['v10'], raw)
    start = time.perf_counter()
    cpu = subprocess.run([sys.executable, __file__, '--python-cpu'], input=raw, capture_output=True,
                         check=True, timeout=240)
    cpu_time = time.perf_counter() - start
    mismatches = sum(a != b for a, b in zip(result, cpu.stdout, strict=True))
    assert mismatches == 0, (route, mismatches)
    if sample:
        assert result.strip() == SAMPLE_ANS, result
    row = dict(n=n, k=k, b=b, route=route, bits=b*n, mismatches=mismatches,
               blocks=int(p['n_info_blocks']), mode=int(p['ensemble_mode']), alpha=float(p['cons_alpha']),
               rust_seconds=rust_time, rust_peak_bytes=peak, python_seconds=cpu_time,
               python_peak_bytes=int(cpu.stderr.strip()))
    if not sample:
        for version in ('v8', 'v9'):
            _, sec, rss = run_rust(exes[version], raw)
            row.update({version: dict(seconds=sec, peak_bytes=rss)})
    print('ALIGN', row, flush=True)
    return row


def acceptance_alignment(builder, banks, exes):
    sample_key = qi.choose_config(14, 7, 7., 6.)
    sample = align(SAMPLE, 14, 7, 1, banks[sample_key], sample_key, exes, sample=True)
    key = max((key for key in banks if key[:2] == (3888, 1944)),
              key=lambda k: (banks[k]['ensemble_mode'], banks[k]['cons_alpha'], banks[k]['n_info_blocks']))
    n, k, band, half = key
    rng = np.random.default_rng(ALIGN_SEED)
    idx, rw, _, _ = topology(key[:3], rng, builder, False)
    h = full_h(n, idx)
    b, snr = 500, qm.snr_reference(k/n) + (-.05 if half == 'low' else .45)
    assert qi.choose_config(n, k, float(rw.mean()), snr) == key
    info = rng.integers(0, 2, size=(b, k), dtype=np.uint8)
    words = np.concatenate((info, (info[:, idx[:, :int(band[2:])-1]].sum(-1) & 1).astype(np.uint8)), axis=1)
    llr = sd.modulate_awgn_llr_16qam(words, snr, rng).astype(np.float32)
    raw = encode_h_llr(n, k, snr, h, llr) + dense_bits(np.concatenate((np.eye(k, dtype=np.uint8), h[:, :k].T), axis=1))
    maximum = align(raw, n, k, b, banks[key], key, exes)
    return sample, maximum


def compare(raw, n, k, truth, exes, *, frozen=False):
    values = {}
    v9_bits = None
    for version, exe in exes.items():
        bits, seconds = ev.run_decoder_cmd(str(exe), raw, len(truth), n)
        ber, score, errors = ev.compute_ber_and_score(bits, truth, k)
        values[version] = dict(errors=errors, ber=ber, score=score, seconds=seconds)
        if frozen and version == 'v9':
            v9_bits = bits
        elif frozen and version == 'v10':
            assert np.array_equal(bits, v9_bits), 'frozen v9/v10 bit mismatch'
    return values


def fixed_holdouts(builder, exes, frozen):
    regular, history = [], []
    for i, key in enumerate(qi.BASE_CONFIG_KEYS):
        n, k, _ = key
        for j, (idx, rw, deg, cycles, snr, llr, truth) in enumerate(panel(key, i, HOLDOUT_SEED, 4, False, B_PANEL, builder), 1):
            route = qi.choose_config(n, k, float(rw.mean()), snr)
            assert route[:3] == key
            assert np.all(idx[:, 1:rw[0]] > idx[:, :rw[0]-1])
            assert np.array_equal(np.bincount(idx[:, :rw[0]].ravel(), minlength=n), deg)
            actual_cycles, overlap = cycles_and_overlap(idx[:, :rw[0]-1], k)
            assert actual_cycles == cycles and overlap <= 2, (key, cycles, actual_cycles, overlap)
            raw = encode_h_llr(n, k, snr, full_h(n, idx), llr)
            regular.append(dict(key=key, route=route, case=j, snr=snr, four_cycles=cycles,
                                max_col_overlap=overlap, frozen=route in frozen,
                                **compare(raw, n, k, truth, exes, frozen=route in frozen)))
        print(f'REGULAR {i+1}/32 {key}', flush=True)
    for i, key in enumerate(LEGACY_KEYS):
        n, k, _ = key
        for j, data in enumerate(historical_panel(key, HIST_SEED), 1):
            snr, h = data['snr'], data['H']
            route = qi.choose_config(n, k, np.count_nonzero(h)/(n-k), snr)
            raw = encode_h_llr(n, k, snr, h, data['llr'])
            history.append(dict(key=key, route=route, case=j, snr=snr, frozen=route in frozen,
                                **compare(raw, n, k, data['codewords'], exes, frozen=route in frozen)))
        print(f'HISTORICAL {i+1}/{len(LEGACY_KEYS)} {key}', flush=True)
    return regular, history


def public_once(exes):
    if PUBLIC.exists():
        raise FileExistsError(f'public37 result already exists: {PUBLIC}')
    write_json(PUBLIC, dict(state='started'))  # do not silently reopen the test set after a partial run
    rows = []
    for name, raw, (n, k, b, snr, *_), truth in ev.iter_public37():
        rows.append(dict(name=name, n=n, k=k, b=b, snr=snr, **compare(raw, n, k, truth, exes)))
    assert len(rows) == 37
    write_json(PUBLIC, rows)
    return rows


def totals(rows):
    return {v: sum(r[v]['score'] for r in rows) for v in VERSIONS}


def report(training, receipt, banks):
    regular, history, public = (receipt[k] for k in ('regular', 'history', 'public37'))
    rows = training['configs']
    wins = sum(r['won'] for r in rows)
    mode = Counter(int(p['ensemble_mode']) for p in banks.values())
    consensus = sum(p['cons_alpha'] > 0 for p in banks.values())
    four_by_band = {band: [r['four_cycles'] for r in regular if 2*r['key'][1] == r['key'][0] and r['key'][2] == band]
                    for band in qi.BANDS[0]}
    four = ', '.join(f'{band}: {min(v)}–{max(v)}' for band, v in four_by_band.items())
    mins = training['seconds']/60
    duration = f'{mins:.2f} 分钟' + ('（超过 25 分钟）' if mins > 25 else '')
    steps = '、'.join(f'{n}: {next(r["steps"] for r in rows if r["key"][0] == n)}' for n in qi.LENGTHS)
    lines = ['# Task 13（v10）QAIA 训练与验收', '',
             f'- 固定 50 步，最多 6 条独立节点态轨迹；异构着色、温度偏移、同桶 low 救援、全败帧软共识均不增加轨迹或更新。',
             f'- 训练 seed `{training["train_seed"]}`，选优 seed `{training["select_seed"]}`；每桶 6 个 SNR 点 × 200 帧。高 SNR 先按码字截断至 0.08，分层均值后取对数。',
             f'- 训练与选优 **{duration}**；{sum(r["steps"] for r in rows):,} 次优化更新；各码长步数 {steps}（低于建议步数，以控制总时长）。每桶训练图捕获一次；选优使用 Rust 同源单槽核即时执行，无推理图捕获。',
             f'- 合成选优面板 64/64 不退化，{wins}/64 严格胜出，{64-wins}/64 冻结回退。选定 mode 0/1/2：{mode[0]}/{mode[1]}/{mode[2]}；0.25 共识：{consensus}/64。门控只对选优面板成立。',
             f'- 修正四环合成器后，规则留出集的 R=1/2 四环数按行重分组为 {four}。128 张规则留出图独立审计的最大列重叠均 ≤2；比特与图均未用于选优。',
             f'- 单文件 {receipt["source_bytes"]:,} B；Windows 和 WSL `/usr/bin/rustc --edition=2024 -O -Dwarnings` 编译通过。',
             '', '| N | 选优 v9 | 选优 v10 | 严格提升 |', '|---:|---:|---:|---:|']
    for n in qi.LENGTHS:
        group = [r for r in rows if r['key'][0] == n]
        lines.append(f'| {n} | {sum(r["frozen_score"] for r in group):.4f} | {sum(r["selected_score"] for r in group):.4f} | {sum(r["won"] for r in group)}/16 |')
    lines += ['', '| 数据（各版本同输入） | v8 | v9 | v10 | v10−v9 |', '|---|---:|---:|---:|---:|']
    for label, values in [('规则合成留出', regular), ('历史合成留出', history), ('固定合成留出合计', regular+history),
                          ('public37', public), ('其中 Zip36', public[:-1])]:
        ts = totals(values)
        lines.append(f'| {label}（{len(values)}） | {ts["v8"]:.4f} | {ts["v9"]:.4f} | {ts["v10"]:.4f} | {ts["v10"]-ts["v9"]:+.4f} |')
    lines += ['', f'- {sum(r["frozen"] for r in regular+history)} 个路由到冻结桶的留出实例，v9 和 v10 输出逐位一致。',
              f'- 留出 seeds：规则 `{HOLDOUT_SEED}`，历史 `{HIST_SEED}`；规则 H 用修正后的合成器生成，不能拿旧 Task 12 的规则留出分数直接相减。',
              '- public37 仅在冻结后逐例读取一次，三个版本均只读同一输入。结果为本地得分，未联网提交。', '',
              '| 用例 | Python CPU / Rust 一致位数 | v10 Rust 用时 | v10 Rust 峰值工作集 |', '|---|---:|---:|---:|']
    for name, r in zip(('Sample 1', '最大规模 3888/1944/B=500'), receipt['alignment'], strict=True):
        lines.append(f'| {name} | {r["bits"]-r["mismatches"]:,}/{r["bits"]:,} | {r["rust_seconds"]:.3f} s | {r["rust_peak_bytes"]/2**20:.1f} MiB |')
    mx = receipt['alignment'][-1]
    lines += ['', f'- 最大点路由 `{tuple(mx["route"])}`，mode={mx["mode"]}，α={mx["alpha"]}；'
              f'同输入 v8 {mx["v8"]["seconds"]:.3f} s / {mx["v8"]["peak_bytes"]/2**20:.1f} MiB、'
              f'v9 {mx["v9"]["seconds"]:.3f} s / {mx["v9"]["peak_bytes"]/2**20:.1f} MiB、'
              f'Python v10 {mx["python_seconds"]:.3f} s / {mx["python_peak_bytes"]/2**20:.1f} MiB。',
              '- 500 字的轨迹/SIMD 批次由 v9 的 500×1 批次减为 63×6 批次（减少 24.4%）；这不是端到端加速比。',
              f'- public37 v10 单点峰值耗时 {max(r["v10"]["seconds"] for r in public):.3f} s。',
              '- 逐桶和逐例证据：`task13_training.json`、`task13_acceptance.json`。', '']
    (WEIGHTS / 'TASK13_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    if PUBLIC.exists() or ACCEPTANCE.exists():
        raise FileExistsError('Task 13 public run already sealed; do not repeat it')
    training = read_json(WEIGHTS / 'task13_training.json')
    assert [tuple(r['key']) for r in training['configs']] == list(qi.CONFIG_KEYS)
    assert all(r['selected_score'] >= r['frozen_score'] for r in training['configs'])
    banks = {key_of(c): qi.normalize_config(c) for c in read_json(PARAMS)['configs']}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as path:
        directory = Path(path)
        source, exes = compile_versions(directory)
        if SYNTH.exists():
            receipt = read_json(SYNTH)
            assert receipt['source_bytes'] == len(source)
        else:
            builder = LowFour(directory)
            alignment = acceptance_alignment(builder, banks, exes)
            frozen = {tuple(r['key']) for r in training['configs'] if not r['won']}
            regular, history = fixed_holdouts(builder, exes, frozen)
            receipt = dict(source_bytes=len(source), alignment=alignment, regular=regular, history=history)
            write_json(SYNTH, receipt)
        # Publish source and executable locally only, before the blind test.
        for file in ('main.rs', 'main_v10.rs'):
            (SUB / file).write_bytes(source)
        shutil.copyfile(exes['v10'], SUB / 'main.exe')
        print('FROZEN: begin single read-only public37 pass', flush=True)
        receipt.update(public37=public_once(exes))
    write_json(ACCEPTANCE, receipt)
    report(training, receipt, banks)
    print('TOTALS', totals(receipt['regular']+receipt['history']), totals(receipt['public37']), flush=True)


if __name__ == '__main__':
    python_cpu() if sys.argv[1:] == ['--python-cpu'] else main()

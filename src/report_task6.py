"""Materialize the Task 6 report from the frozen run receipts; no data generation."""
from __future__ import annotations

import json
import numpy as np

from task6 import ROOT, RUN, sha


def read(name):
    return json.loads((RUN / name).read_text(encoding='utf-8-sig'))


def markdown(headers, rows):
    line = lambda row: '| ' + ' | '.join(map(str, row)) + ' |'
    return '\n'.join([line(headers), line(('---',) * len(headers)), *(line(row) for row in rows)])


def score_table(rows):
    models = ('Hard', 'v1', 'v2', 'v3s1', 'v3s6')
    groups = [('**合计**', rows)]
    groups += [(f'R={name}', [r for r in rows if r['R'] == rate])
               for name, rate in (('1/2', .5), ('2/3', 2/3), ('3/4', .75))]
    groups += [(f'规则 N_m={w}', [r for r in rows if not r['irregular'] and r['mean_rw'] == w])
               for w in range(5, 10)]
    groups.append(('非正则', [r for r in rows if r['irregular']]))
    out = []
    for label, group in groups:
        summary = [(sum(r[m]['errors'] for r in group), sum(r[m]['bits'] for r in group),
                    sum(r[m]['score'] for r in group)) for m in models]
        out.append([label, len(group), *(f'{e/b:.5%} / {s:.4f}' for e, b, s in summary),
                    f'{summary[-1][2]-summary[2][2]:+.4f}'])
    return markdown(('范围', 'H 点', 'Hard', 'v1 S=6', 'v2 S=6', 'v3 S=1', 'v3 S=6', 'v3 S=6 − v2 式(8)'), out)


def main():
    train, first, ab, hold, align = map(read, ('training.json', 'ablation_gate075.json', 'ablation.json',
                                               'holdout.json', 'alignment.json'))
    hash_rows = read('protected_sha256.json')
    cfg = train['configs']
    rows = hold['rows']
    params_path = ROOT / 'weights/params.json'
    source = ROOT / 'submission/main.rs'
    assert sha(params_path) == hold['weights_sha256'] == train['weights_sha256']
    assert len(cfg) == 28 and len(rows) == 112 and sum(v['steps'] for v in cfg.values()) == 39200
    assert all(r['before'] == r['after'] for r in hash_rows)
    assert not align['mismatches'] and len(align['rows']) == 30 and align['scores'][0] == align['scores'][1]
    peak = max(x['peak_working_set_bytes'] for r in align['rows'] for x in r['runs']) / 2**20
    wall = max(x['wall_seconds'] for r in align['rows'] for x in r['runs'])
    assert peak < 64 and wall < 5 and source.stat().st_size < 524288
    doc = json.loads(params_path.read_text(encoding='utf-8'))
    gates = np.array([c['params']['kappa_gate'] for c in doc['configs']])
    assert gates.shape == (28, 50, 2)
    cols_apart = {name: sum(not np.array_equal(np.asarray(c['params'][name])[:, 0], np.asarray(c['params'][name])[:, 1])
                            for c in doc['configs']) for name in ('beta', 'Gamma', 'rho', 'kappa_gate')}
    regs = [r for r in rows if not r['irregular']]
    assert {r['mean_rw'] for r in regs} == {5., 6., 7., 8., 9.}
    h2, h3 = (sum(r[m]['score'] for r in rows) for m in ('v2', 'v3s6'))
    e2, e3 = (sum(r[m]['errors'] for r in rows) for m in ('v2', 'v3s6'))
    bits = sum(r['v2']['bits'] for r in rows)
    main_steps = sum(v['steps'] for v in cfg.values())
    selection_before = sum(v['baseline_v2']['score'] for v in cfg.values())
    selection_after = sum(v['grid']['score_sum'] for v in cfg.values())
    below = [name for name, v in cfg.items() if v['delta_vs_v2'] < -1e-9]
    better = sum(v['delta_vs_v2'] > 1e-9 for v in cfg.values())
    tied = len(cfg) - better - len(below)
    starting = sum(v['best_step'] == 0 for v in cfg.values())
    held_by_bank = {}
    for row in rows:
        key = f"N{row['N']}_K{row['K']}_{row['band']}"
        held_by_bank[key] = held_by_bank.get(key, 0.) + row['v3s6']['score'] - row['v2']['score']
    held_below = [f'{key}（{delta:+.4f}）' for key, delta in held_by_bank.items() if delta < -1e-9]
    before, after = first['totals'], ab['totals']
    abrows = [(name, f"{c['v2']['score']:.4f}", f"{c['cold']['val_score_sum']:.4f}",
               f"{first['configs'][name]['warm']['val_score_sum']:.4f}", f"{c['warm']['grid']['score_sum']:.4f}")
              for name, c in ab['configs'].items()]
    abrows.append(('合计', *(f'{x:.4f}' for x in (before['v2'], before['cold'], before['warm'], after['warm']))))
    bank_rows = [(name, c['warm_start'], c['steps'], c['best_step'],
                  f"{c['baseline_v2']['score']:.4f}", f"{c['grid']['score_sum']:.4f}", f"{c['delta_vs_v2']:+.4f}",
                  ', '.join(f'{x:g}' for x in c['perturbation'])) for name, c in cfg.items()]
    big = next(r for r in align['rows'] if r.get('performance'))
    sample = next(r for r in align['rows'] if r.get('sample'))
    perf = [(i, f"{x['wall_seconds']:.6f}", f"{x['peak_working_set_bytes']/2**20:.3f}")
            for i, x in enumerate(big['runs'], 1)]
    final = f'''# Task 6：28 桶 v3 合成重训与单文件验收

**日期：2026 年 11 月 28 日。** 本次未执行公开集评分、选优或比赛提交，未执行 `git commit` / `git push`。公开文件仅用 SHA-256 核对前后完整性；全部训练与结果表均来自合成数据，另用题面 Sample 1 做功能验证。

## 1. 交付结论

- **训练及导出：** NVIDIA GeForce RTX 5080 / PyTorch `{train['torch']}`；28 桶正式训练 **{main_steps:,}** 次优化器更新；`submission/main.rs` **{source.stat().st_size:,} B**，仅依赖 Rust `std`。
- **独立留出：** 112 个 H，覆盖全部 28 桶和 12 个 `(N,R)` 组合。v2 S=6 → v3 S=6 式(8)为 **{h2:.4f} → {h3:.4f}（{h3-h2:+.4f}）**，信息位错误 **{e2:,} → {e3:,} / {bits:,}**。这是固定合成分布的证据，不代表每桶、公开集或分布外性能。
- **部署：** Python CPU / Rust **{align['bits']:,}/{align['bits']:,} 位一致（100%）**，式(8)差 **0**。30 个样本点全部测得 `<5 s / <64 MiB`；最大片段 `N=3888, B=500` 三轮端到端最慢 **{max(x['wall_seconds'] for x in big['runs']):.6f} s**，最高 **{max(x['peak_working_set_bytes'] for x in big['runs'])/2**20:.3f} MiB**。

## 2. 动力学及行重分桶

- `phi_pade` 本身不变。当 `|βx|≥3` 时 `s²=1`，旧 `(1-s²)` 恒为 0；新门控 `1-κ_gate s²` 中 `κ_gate=0.95·sigmoid(raw)`，饱和下仍保留至少 **0.05** 的乘法通道。对数势垒采用 `τ=0.99·sigmoid(raw)`，`λτ/(1+τP_m)` 在 `P_m=-1` 的拉回项不再被门控精确清零。解除的是乘零抑制，不构成所有错误态必然翻转的保证。
- `β、Γ、ρ、κ_gate` 均为独立 `[50,2]` 可训练张量，`ct=(d_i>1)`；Rust 在 `schedule()` 按实际列度预计算进 `NodeStep`。冻结门控范围 `{gates.min():.6f}..{gates.max():.6f}`；两类列参数实际不全相等的桶数（共 28）：{', '.join(f'{k}={v}' for k,v in cols_apart.items())}。
- 固定 50 步、6 条相同参数但初值不同的轨迹，按式(1)能量选态。唯一跨步动力学变量为各轨迹的 `N` 个节点 `x,y`；前后缀乘积/聚合只为当前步计算，不维护边状态、腔消息或额外译码器。无 BP、Min-Sum 或 Bit-Flip。
- Python/Rust 均先按最近码率及码长，再据 `nnz(H)/M` 在目标组内路由。`R=1/2` 阈值为 `6.2 / 7.6`，`R=2/3` 为 `5.8 / 7.8`，等号归下档；`3/4` 为 `all`。行、列重排不会改变 `nnz(H)/M`。端点均重 5 或 9 若不改变总边数便不能在 `[5,9]` 内做实际非正则，故局部非正则通过少量增减 socket 实现；所选/训练样本检查均在本桶。`R=1/2` high 以 `d_info=8` 为主，训练 SNR 抽样区间为 `[5.8,8.0]` dB；`R=3/4` 的规则和非正则抽样概率各为 0.5。

## 3. 消融、正式训练和选优

### 3.1 先验门槛：N=648 合成消融

每桶 4 个 H、每点 150 字（共 28 个 H），所有栏同一选优面板；不使用第 4 节留出集。首轮各 220 步，固定各自初始扰动，冷启动和热启动均未过 v2；第二轮仅细化热启动：`κ_gate=0.875`（饱和保留 12.5%，仍低于 0.90），将 v2 `β、Γ、ρ` 的各时间项平铺到两类，反变换保持初始有效 `τ`；650 步选冻结检查点后，独立搜 S=6 扰动网格。第二轮式(8)合计比冻结 v2 **{after['warm']-after['v2']:+.4f}**，才启动 28 桶正式训练。第二轮同时改变了门控初值、训练长度和初态搜索，不把差异归为其中任何单一因素。

{markdown(('桶', '冻结 v2', 'v3 从零 220 步', 'v3 热启动 .75 / 220 步', 'v3 热启动 .875 / 650 步 + 初态搜索'), abrows)}

### 3.2 正式训练及保底

- `N=648` 各 2,000 次更新，使用同桶第二轮实验冻结状态；其余码长各 1,200 次更新，以同率同桶前一码长与本 `(N,R)` 的 v2 平滑移植所形成的**两个合法 v3 起点**在合成面板比较，取更优者。正式训练生成并用于更新 **{sum(v['steps']*v['batch_size'] for v in cfg.values()):,}** 个码字，**{sum(v['cuda_graph_replays'] for v in cfg.values()):,}** 次 CUDA Graph replay，非验证部分累计 **{sum(v['train_seconds'] for v in cfg.values()):.2f} s**。续跑进程含重载、选优与检验墙钟 **{train['training_seconds']:.2f} s**，不包括首段进程。消融更新与一次中止桶的 1,200 步不计入 39,200 次正式完成更新。
- GPU 回读核验首次在第 15 桶遇到非确定性累加导致的近临界翻转，重复同路径也出现差异；启用确定性累加后两条路径多次逐位复核一致，从已完成的 14 桶接续，重跑未成件的第 15 桶。具体记录见 `weights/task6/RECOVERY.md`。
- 使用 S=1 梯度训练；step 0 和各定期检查点按同一桶 S=6 的式(8)总分选优，同分看错误数；冻结动力学后在 {min(len(v['grid']['candidates']) for v in cfg.values())}–{max(len(v['grid']['candidates']) for v in cfg.values())} 个离散 `(σx0,σy0,κ0)` 候选中逐桶选优，包含最初扰动。{starting} 桶保留正式训练前已选好的 v3 状态；已执行各自全额训练，没有以 step 0 代替优化器更新。
- 112 个选优点合计：冻结 v2 **{selection_before:.4f}** → v3 **{selection_after:.4f}（{selection_after-selection_before:+.4f}）**；{better} 桶提高，{tied} 桶持平，{len(below)} 桶低于 v2。{'低于 v2 的桶：' + '、'.join(below) + '。这些桶保留测试过的最优合法 v3 状态；未把旧零门控 v2 放回生产路由。' if below else '未在生产路由中混入旧零门控 v2。'}
- 训练 seed `620263000+i`，消融 seed `620262900+i`，选优 seed `620261128`。冻结 JSON 的 PyTorch 模型/参数重载逐位自检 **{sum(x['reload_checks'] for x in cfg.values())}/{sum(x['reload_checks'] for x in cfg.values())}**。

{markdown(('桶', '正式起点', '更新数', '保留步', 'v2 式(8)', 'v3 式(8)', 'Δ', 'σx0, σy0, κ0'), bank_rows)}

## 4. 独立合成留出集

冻结后用预先指定的 seed `{hold['seed']}` 评估；112 个 H 互异，均不与 112 个选优 H 重合。每点 B={hold['B']}，同一 H、LLR 及真值供全部方法使用。v1/v2 均由备份的 Rust 单文件编译运行；v3 两栏由冻结 JSON 在 PyTorch GPU 上以确定性累加重载运行。表中每个方法单元格为 **信息位 BER / 式(8)总分**；BER 按信息位加权汇总，式(8)按 H 点先计算 `−10 log10(max(BER, 10⁻¹⁰))` 再求和。码率和行重各为单独分组，不相加。固定留出只做一次验收，不反向用于选优。

{score_table(rows)}

以四个 H 的式(8)合计逐桶比较，独立留出上有 {len(held_below)} 个桶低于 v2：{'、'.join(held_below) if held_below else '无'}。这与 28 桶在选优面板均为正增益不矛盾；未因此更换权重或扰动参数。

## 5. Rust 导出、精确对齐与资源

- **28 × 1,305 = 36,540** 个 `f32`，**146,160 B** 小端字节、**194,880 字符** Base64；只解码所选库，用 `f32::from_bits(u32::from_le_bytes(...))` 还原。全部 36,540 个嵌入位模式与 JSON 的 binary32 位模式一致。源码 **{source.stat().st_size:,} B**（低于目标 240 KB 及硬限 524,288 B）。
- `rustc --edition=2024 -O -Dwarnings submission/main.rs -o submission/main.exe` **无警告、通过**。Python CPU `{align['cpu_kernel']}` 和 Rust 吃同一文本可往返的 binary32 LLR；28 桶各一独立 H（每点 B=96），另有 3888×500 和 Sample 1。式(8) Python / Rust 合计均 **{align['scores'][0]:.12f}**。Sample 1 路由 `{tuple(sample['config'])}`，LF/CRLF 均输出 `{sample['output']}`。
- 最大规模 `N={big['N']}, K={big['K']}, B={big['B']}, SNR={big['snr']}, N_m={big['mean_rw']:.0f}`。管道输入 **{big['stdin_bytes']:,} B**（含 H/LLR/G），输出 **{big['stdout_bytes']:,} B**；不计合成/序列化时间。Windows `GetProcessMemoryInfo` 取子进程峰值工作集。满足两套限制中更严的 `<5 s / <64 MiB`，也满足 `<120 s / <1024 MiB`。

{markdown(('管道重复', '耗时 (s)', '峰值工作集 (MiB)'), perf)}

## 6. 完整性与可复核证据

下列 7 个文件开工及验收 SHA-256 一致：

{markdown(('文件', 'SHA-256'), [(r['path'], r['after']) for r in hash_rows])}

- v3 `weights/params.json`：`{sha(params_path)}`
- v3 `submission/main.rs`：`{sha(source)}`
- 证据目录 `weights/task6/`：`HOLDOUT_PROTOCOL.md`，`RECOVERY.md`，`ablation_gate075.json`，`ablation.json`，`training.json`，`steps.jsonl`，`checkpoints/`，`holdout.json`，`alignment.json`，`protected_sha256.json`，`unittest.log`。

从项目根目录复核（保留训练回执时训练命令会续用已完成桶）：

```powershell
rustc --edition=2024 -O -Dwarnings submission/main_v1.rs -o weights/task6/v1.exe
rustc --edition=2024 -O -Dwarnings submission/main_v2.rs -o weights/task6/v2.exe
.\\.venv\\Scripts\\python.exe src/train_full.py --stage train
.\\.venv\\Scripts\\python.exe src/task6.py --stage holdout
Copy-Item -LiteralPath weights/task6/params.json -Destination weights/params.json
.\\.venv\\Scripts\\python.exe src/export_rust.py
rustc --edition=2024 -O -Dwarnings submission/main.rs -o submission/main.exe
.\\.venv\\Scripts\\python.exe src/verify_task6.py --receipt weights/task6/alignment.json
.\\.venv\\Scripts\\python.exe -m unittest discover -s src -p 'test_*.py'
```
'''
    (ROOT / 'weights/TASK6_REPORT.md').write_text(final, encoding='utf-8')


if __name__ == '__main__':
    main()

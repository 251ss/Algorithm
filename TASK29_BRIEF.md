# Task 29 规划简报：DU-QAIA-V6（`M3_warm` 架构）全 96 桶升级与 `submission/main_v15.rs` 交付

> 晋级依据：Task 28 Phase 0（`weights/TASK28_PROBE_REPORT.md`）中 **`M3_warm` 正式通过稳健升级 GO**：十点均差 **`+1.155 分/H`**（相对 `V5_matched +1.252`）、三分区全正（高 SNR `+1.289` 灾难帧 `18→10` `-44.4%`、瀑布 `+1.536`、深自旋玻璃 `+0.595` 且 `P8=20.089` 超越 `djBP500=19.827`）、真低四环悬崖面板 `C1–C3` **`+1.015 分/H`**（`C2=33.403` 超越 `djBP500=32.957`）、0 显著退步点、线上外推峰值 `58.67 s`。

---

## 一、合规与工程硬性红线

1. **四条官方细则 100% 严格遵守**：
   - 规则 1：`S = 6` 独立轨迹，50 步内零跨轨通信，六轨完全共用同一公式与桶参数表，仅初态与各自 `xorshift64` 随机流不同（完全沿用 `V5` 的 7 路随机流，不引入任何新随机流）。
   - 规则 2：`T = 50` 步全向量同步更新，每步写一次 `u`；严禁 `kb=2`；一阶校验力（`atanh` + 自由能 `2a/(1+P)` 混合）与解析二阶对偶数 HVP（`J_chk(x)·d`，纯代数无 `atanh`）为严格不同的两个公式，在同一步内合并计算。
   - 规则 3：纯节点/校验状态 QAIA（沿用 `V5` 的 10 个节点/校验状态，**零 $O(E)$ 每边持久变量**），严禁 BP / `v2c` / Min-Sum / bit-flip，不动点与 Bethe 自由能驻点严格不同。
   - 规则 4：沿用 `V5` 的 10 候选精确 16-QAM 成对似然读出（6 原始 + 4 加权软平均，系统码重编码，非系统码 `N`-spin 兜底），零迭代、零 bit-flip。
2. **精简原则**：不做哈希校验、不做软件超越函数复刻、不做多余冒烟脚本。
3. **保护文件（绝对只读）**：`submission/main_v12.rs`、`main_v13.rs`、`main_v14.rs`、`main.rs`、`weights/params_v12.json`、`params_v13.json`、`params_v14.json`、`PLAN.md`、`src/low_four.rs`、`publish*`。
4. **数据隔离**：训练、选优、Phase 1 先导及 240 例留出全程仅用合成数据；**严禁在冻结 `params_v15.json` 与 `main_v15.rs` 前读取 `publish*` / `public37`**；冻结后仅做**严格一次**只读 `public37` 验收，绝不回头改参。

---

## 二、DU-QAIA-V6 架构定义（`src/qaia_v6.py` + `src/qaia_v6_decoder.rs`）

1. **参数表（精确复现 Task 28 `M3_warm`）**：
   - Schema：`(17, 'DUQaiaV6', 50, 6, 'int8')`。
   - 在 `V5` 的 `40` 条 int8 曲线 + `13` 个 fp16 标量（`2,186 B/桶`）基础上，仅新增 **`11` 条 int8 曲线**（`594 B/桶`，总计 **`2,780 B/桶`**；96 桶 Base64 + Rust 源码约 `~415 KB`，远低于 `512 KB` 上限）：
     - `eta_hvp` `[-0.5, 1.5]` (init `0.0`)
     - `c_f` `[0.0, 2.0]` (init `1.0`)
     - `c_v` `[-1.0, 1.0]` (init `0.25`)
     - `eps_hvp` `[0.0, 0.10]` (init `0.01`)
     - `gamma_hvp_echo` `[0.0, 4.0]` (init `0.25`)
     - `inv_ucap` `[0.0, 0.35]` (init `0.0`)
     - `w_fe` `[0.0, 0.80]` (init `0.0`)
     - `eps_fe` `[0.05, 0.50]` (init `0.15`)
     - `p_chi` `[0.25, 1.50]` (init `1.0`)
     - `g_nl` `[0.0, 2.0]` (init `0.0`)
     - `c_nl` `[0.0, 4.0]` (init `1.0`)
   - 零残差升级函数 `upgrade_from_v5(v5_params)`：上述 11 条曲线按初值填入，任何冻结 `v14` 桶编解码后与原 `V5` 在首拍/终态完全一致（严格零退步保底载体）。
2. **动力学公式**：
   - 严格一致于 `src/probe_t28.py` 中的 `M3` 分支（含 `inv_ucap` 对 `x_chk` 的软限幅、`row_edges` 中的 `w_fe / eps_fe` 精确自由能混合与 `chi * chi.clamp_min(1e-12).pow(p_chi - 1)` 幂次磁化率、`ceff` 中的 `- g_nl * agg * tanh(c_nl * gam)` 非线性自回声抑制、以及解析二阶对偶数 HVP `dual_excluding(sr, tangent)` 与 `gamma_hvp_echo` 自回声减除）。
   - 同时完整支持非系统码 `N`-spin 路径（`par is None` 时 `sch = 1`、`info = 0..N`，与 `v5` 完全一致）。
3. **原生 Rust 核（`src/qaia_v6_decoder.rs`）**：
   - 从 `src/qaia_v5_decoder.rs` 干净演进，`rustc --edition=2024 -O -Dwarnings` 零警告。
   - 性能要点：50 步内零堆分配；将 `row_edges`（前缀/后缀乘积、`w_fe`、`p_chi`、一阶对偶数 `q`）与 `HVP`（二阶对偶数 `dual_excluding`）尽量使用栈数组与紧凑缓存友好循环，目标本地单线程 `3888 rw9 B=500` 耗时 **`≤ 2.4 s`**（对应线上峰值 `< 60 s`）。
   - 同时保留 `USE_POST = false`（10 候选精确 16-QAM 读出）。

---

## 三、分阶段执行计划（`src/task29.py`）

`src/task29.py` 支持断点续跑与分阶段调用：
- `--phase pilot`（**Task 29A 核心交付**）：
  1. 校验 `qaia_v6.upgrade_from_v5` 零残差及原生 Rust 核 `qaia_v6_decoder.rs` 在 Sample 1、`648 rw8 B=16`（系统码）、`48 B=16`（非系统码）和 **`3888 rw9 B=500` 最大规模**上的对齐度、本地耗时与峰值内存（用全 96 桶零残差 `v14` 占位导出测试真实源码字节数 `< 512 KB` 与原生 Rust 峰值耗时！）。
  2. 训练并评估 **12 点先导桶**（精确复用 Task 25 的 12 点组合：`1296/648 rw7/8/9 × low/mid/high` + `1296/972 rw7 × low/mid/high`，`B=500/pt`）：
     - 统一使用 Task 28 训练升级：**锐化 Best-of-6 温度 `tau = 0.015`** + **50/50 混合围长图池**（8 张 `LowFour` + 8 张贪心避四环正则图，外加不规则图稳健性）+ OHFM 每 8 步重挖 + CUDA Graph Adam。
     - 预算：`R=1/2` 桶 `360` 步（快照 `120/240/360`），`R=3/4` 桶 `180` 步（快照 `90/180`）；每个桶选优池包含**量化后的 Step-0 `v14` 载体**，仅当候选在独立选优面板严格胜过 `v14` 载体才采用，确保零退步。
     - 同步复测 `R=3/4`（`d_info=2`）与 `R=1/2 high` 的独立表现，结果写入 `weights/task29_pilot.json` 与 `weights/TASK29_PILOT_REPORT.md`。
  3. **Phase 1 晋级门槛**：
     - 12 点先导均差相对冻结 `v14` **`≥ +0.40 分/H`**；
     - `high` 组相对 `v14` **`≥ 0.00`**，`R=3/4` 组相对 `v14` **`≥ -0.02`**；
     - 原生 Rust `3888 rw9 B=500` 本地耗时 **`≤ 2.5 s`**（外推线上 `< 62 s`）且 96 桶完整源码 **`< 524,288 B`**。
- `--phase train [--start I --end J]`（**Task 29B，Phase 1 通过后执行**）：
  - 完成全部 96 桶训练与选优（已训的 12 个先导桶直接复用不重训！）：
    - `R=1/2`（48 桶）：`360` 步（快照 `120/240/360`）
    - `R=2/3`（36 桶）：`240` 步（快照 `120/240`）
    - `R=3/4`（12 桶）：`180` 步（快照 `90/180`）
  - 每完成 1 桶即原子落盘 `weights/task29_progress.json`（含量化后选优胜者与 vs `v14` 载体分差）。
- `--phase export`：冻结 `weights/params_v15.json` 并生成 `submission/main_v15.rs`，验证字节数 `< 524,288 B`、`rustc --edition=2024 -O -Dwarnings` 零警告。
- `--phase accept`：
  - 冻结后工程验收（Sample 1 / `648 rw8` 系统码 / `48` 非系统码 / `3888 rw9 B=500` 耗时与内存）；
  - 240 例合成留出（严格复用 Task 25 留出协议，对比 `v12 / v14 / v15`）+ 12 例真低四环高 SNR 悬崖留出；
  - 严格只读执行**一次** `public37`（对比 `v12 / v14 / v15`，输出 `weights/task29_public37.json`）；
  - 生成最终 `weights/task29_acceptance.json` 与 `weights/TASK29_REPORT.md`。

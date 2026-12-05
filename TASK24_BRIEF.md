# Task 24｜全合规高阶随机 DU-QAIA-V4（96 桶 3-SNR 分段 + 逐步随机二块 GS + 校验级 CIM-CAC + S=6 集成训练 → `main_v13.rs`）

> **执行目标**：在 `D:\Project\竞赛\LDPC Decoding Algorithm Based on QAIA\` 中从零构建并全量训练 **DU-QAIA-V4**，导出单文件 std-only Rust 提交件 `submission/main_v13.rs` 与权重文件 `weights/params_v13.json`，产出简明验收报告 `weights/TASK24_REPORT.md`。  
> **核心目标**：在 **100% 满足赛题及赛事方最新三点公告** 的前提下，突破 `main_v12.rs`（线上 `2,172,485`）的瀑布区与高 SNR 瓶颈，冲击榜单 `2,402,251+`。

---

## 0. 精简工程纪律（强制遵守）

1. **严禁冗余防御与膨胀脚手架**：
   - **不做**任何 SHA256/MD5 哈希校验；
   - **不做**手写软件 Cody-Waite 超越函数（`expm1k`/`logk`/`atanhk`/`tanhk`）的逐位浮点复现；Python（PyTorch CUDA）与 Rust（std-only 原生 `f32`/`f64`）各自用原生高效数学函数即可；
   - **不做**多套冒烟测试套件、不写繁琐的兼容性老版本适配器、不做改一步就全量复跑的冗余校验。
2. **文件边界清晰**：
   - 仅新增 3 个精简代码文件：
     - `src/qaia_v4.py`：参数类、CUDA 动力学、损失、逐曲线 `int8` 量化编码与 Rust 单文件导出；
     - `src/qaia_v4_decoder.rs`：std-only 多线程 AVX2 SIMD 推理核 + `cdylib` 选优桥接 `qaia_v4_panel`；
     - `src/task24.py`：唯一驱动入口（`pilot` / `full` / `export` / `accept` / `all`）。
   - 交付文件：`weights/params_v13.json`、`submission/main_v13.rs`、`weights/TASK24_REPORT.md`（断点文件 `weights/task24_progress.json`）。
   - **不动** `submission/main_v12.rs`、`weights/params_v12.json`、`submission/main.rs`、`weights/params.json`、`PLAN.md` 及 `publish*` 只读公开数据；**不执行** `git commit/push`，**不提交**平台。
   - **数据隔离**：训练、快照选优、先导评估与 240 例留出 100% 使用合成数据（`src/synth_data.py` + `src/task10.py:LowFour`）；`public37`（`publish_20261125.zip` + `publish.in`）仅在最终权重与 `main_v13.rs` 彻底冻结后一次性读取验收。

---

## 1. 背景依据与必须消除的五大硬伤（已完成 RTX 5080 实证）

前序解剖 `main_v12.rs` 权重与 `public37` / 全 SNR 网格诊断，已定位出 `v12` 的五处根因，并通过 3 轮 RTX 5080 CUDA Graph 消融实证验证了修复方案：

1. **修复新公告第 1 条合规隐患（必须清除 `v12` 异构轨迹）**：
   - `v12` 对 6 条轨迹使用了不同的 `LANE_OFFSET`、跨带 `paired/mode`（后 `mode` 条轨迹用 `low` 权重）和 `s==0` 确定性特判，与新公告「**每条轨迹需要使用相同的迭代策略。但是对于每一条轨迹的任何位置，可以使用不同的随机数做任何处理**」存在直接冲突。
   - **本轮彻底清除所有轨道差异化超参**，6 条轨迹执行 100% 相同的代码、参数表与迭代公式，所有多样性完全来自各轨迹独立 RNG 流。
2. **修复前 25 步 16-QAM 假死与外信息信道回声**：
   - `v12` 将 `q_qam` 初始化为 `sigmoid(0.25*(t-30))`，前 25 步 `q_qam≈0.002~0.03`、梯度消失而全程死锁；且 `u - ch_prev` 存在一步滞后和初始负信道回声。
   - **本轮改为**：`q_qam` 线性初始化 `0.30 → 0.92`（第 1 步即激活），信息位外场直接取纯校验力缓存 `h_i = c_ext_qam * chk_prev[i]`（100% 零信道回声）。
3. **删除无界 `softplus` 损失，根治末段主动麻痹**：
   - `v12` 的 `0.10 * F.softplus(-4*margin)` 对不可修复的 ML 噪声错位呈线性无界惩罚，诱导 Adam 把末 5 步 `kappa_gate/kappa_opp/rho_ch` 推到 `0.62~0.88`、`dt` 压到 `0.097`，人为阉割末段纠错力（导致 `R=3/4` 在 `public37` 全部 13 点全输 `mBP`）。
   - **本轮改为**：完全有界的多温软 BER 损失，彻底移除 `softplus`。
4. **对数空间参数化 + 零权重衰减 + 逐步随机二块 GS + 校验级 CIM-CAC + 挫折随机噪声 + `S=6` 集成训练**：
   - 解除 `alpha` 被 `sigmoid+WD` 卡死在 `0.965`（硬截断强校验力至 `4.02`）以及 `c_rms` 在 `softplus(0.005)` 梯度消失的问题。
   - 在 RTX 5080 实测中（仅 800–1000 步冷启，100% 合规同策略），本架构相对 `v12` 在 `rw8@7.00` 跃升 `+2.49`（`26.62→29.11`）、`rw9@6.25` 跃升 `+0.71`（`10.97→11.68`）、`rw9@7.50/8.00` 跃升 `+1.97/+3.52`（`34.10→36.07`、`45.56→49.08`，**正式反超 50 步阻尼联合 QAM BP 的 `35.28/48.12`**）、`R=3/4@12.50` 跃升 `+0.37`（`31.21→31.58`）。
   - **已实证否决、本轮明确不加入的负收益项**：❌ 隐式 Newton-TAP 分母（7.00 dB 暴跌 `-3.40`）、❌ dSB 硬自旋 STE 混合项（7.00 dB 再跌 `-1.73`）。
5. **3 段 SNR 分桶（96 桶）+ 补足 `N=648` 训练预算**：
   - 实测发现 `7.00 dB`（瀑布区）与 `7.50–8.00 dB`（零错冲刺区）在 `v12` 的单 `high` 桶内互相抢梯度；拆为 `low / mid / high` 3 段并采用 `int8` 逐曲线压缩后，96 桶总源码体积仍仅 **~260 KB**（远小于 512 KB）。
   - 线上最弱子任务 `#1 (N=648, R=1/2 = 146,498)` 较 `#10 (3888, R=1/2 = 198,658)` 低 5.2 万分，主因是 4-环密度高 4 倍且 `v12` 仅微调 600 步；本轮给 `N=648` 分配充分预算（`1200/1000/800` 步）。

---

## 2. 绝对合规红线清单（AI 初审 + 人工复核零风险）

| 规则条款 | 本架构硬性设计 | 禁止事项 |
|---|---|---|
| **R1：纯 QAIA 框架** | 高阶 Ising 节点态 `(u, v, s_bar, e_f, g2, chk_prev) ∈ O(K)` + 校验级 CIM-CAC 误差脉冲 `e_m ∈ O(M)`；纯自旋积 `tanh → prod → 2*atanh` | 严禁任何 $O(E)$ 边数组、逐边外信息减法 (`u_j - f_{m->j}`)、BP、min-sum、`boxplus`/`min(\|a\|,\|b\|)` 语法、bit-flip |
| **R2 + 新规 1：≤6 轨、50 步内零交互、100% 同策略、任意位置可用随机数** | 固定 `STATES = 6`, `STEPS = 50`；6 条轨迹调用完全相同的函数与同一份权重，互不读写；各自独立 `xorshift64` 随机流驱动初态、轨级温度抖动、每步随机二块划分及挫折噪声 | 严禁 `LANE_OFFSET`、严禁 `mode>0` 跨带拼轨、严禁第 0 轨特殊化、严禁失败重启或超过 6 个初态 |
| **新规 2：每步更新目标变量一次，不限中间辅助变量** | 每步 $t \in \{0..49\}$ 随机将 $\{0..K-1\}$ 分为互斥互补半集 $A_t \sqcup B_t$；半步 A 仅写 $i\in A_t$ 的 `u[i]`，半步 B 仅写 $i\in B_t$ 的 `u[i]`——每个目标变量 `u[i]` 每步严格更新 **1 次** | 严禁在一步循环内对同一变量 `u[i]` 重复更新两次或改名伪造多步 |
| **新规 3：后处理自由（如结果相加等）** | 50 步全部独立结束后，用 6 条轨迹终态 `u^(s)` 做加权求和构造 3 个共识候选，按系统码重编码并在 9 个合法码字中取精确 16-QAM ML 似然最大者 | 后处理中严禁 BP、min-sum、bit-flip 局部搜索 |
| **R5 & R6：资源限值** | 单文件 `submission/main_v13.rs` `< 512 KB`（目标 `~260 KB`）；单测试点 `< 120 s`、`< 1024 MiB` | 无外部 crate，纯 `std` Rust，编译 `rustc -O -Dwarnings` 零警告 |

---

## 3. 完整数学规格与实现细节

### 3.1 系统码 $G$ 消元与 16-QAM 精确对数似然
- **系统码检测 (`eliminate`)**：若 $H$ 的每一行恰好拥有 1 个列度为 1 的列（记为 `parity[m]`），则其余 $K$ 列 `col_of_spin[0..K]` 为待优化信息自旋，每行移除 `parity[m]` 得稀疏邻接 $P_m$，但行重调度仍使用完整 $H$ 行重 $w_m = |P_m| + 1$。若不满足则自动回退到 $N$ 自旋路径（`k = n`, `parity = None`, `s_ch = 1`, `h_p` 跳过，读出按 `200*U - metric` 最小化）。
- **精确 16-QAM 成对似然 (`channel_terms`)**：对偶数码长且有限 `SNR`（单位 dB），在 `f64` 中计算：
  $$\sigma^2 = \frac{1}{2}10^{-\text{SNR}/10}, \quad y_q = \operatorname{clip}\!\left(L_{2q+1} + \frac{0.4}{\sigma^2},\; \pm 30\right), \quad z_q = \frac{1}{2}\sqrt{\max(e^{y_q} + 3.0,\; 4.0)}$$
  $$u_q = \operatorname{sign}(L_{2q})\ln\!\left(z_q + \sqrt{z_q^2 - 1}\right), \quad b_q = -\frac{0.2}{\sigma^2}$$
  $$\ell_q = \big[3u_q+b_q,\; u_q-b_q,\; -3u_q+b_q,\; -u_q-b_q\big] \in \mathbb{R}^4$$
  注意 `e^{y_q} + 3.0 == expm1(y_q) + 4.0`（务必确认不含旧版 `+3` bug！）。对任一完整码字 $c \in \{0,1\}^N$，精确对数似然为 $M(c) = \sum_{q=0}^{N/2-1}\ell_q[2c_{2q} + c_{2q+1}]$。

### 3.2 随机数分布统一约定（Python 与 Rust 分布一致、零开销）
- 均匀噪声 $U \sim \mathrm{Unif}[-1, 1]$：Rust 用 `xorshift64` 取高 24 位映射至 `[-1.0, 1.0]`。
- 类高斯有界噪声 $Z \in [-3, 3]$（均值 0、方差精确为 1、无 `log/sqrt` 开销）：**Python 训练与 Rust 推理统一使用 3 阶 Irwin-Hall 分布**：
  $$Z = U_1 + U_2 + U_3, \qquad U_1, U_2, U_3 \stackrel{\text{i.i.d.}}{\sim} \mathrm{Unif}[-1, 1]$$
  满足 $\mathbb{E}[Z]=0, \operatorname{Var}(Z)=3\cdot\frac{1}{3}=1.0, Z \in [-3, 3]$。
- 独立随机流：第 `frame` 帧第 `s ∈ 0..5` 轨由独立种子 `stream_state(SEED, frame * 6 + s)` 初始化，轨迹间完全独立。

### 3.3 参数表与约束（每桶 32 条 50 步曲线 + 10 个标量）

| 参数名 | 形状 | 参数化（训练 raw → 有效值） | 有效范围 | 冷启动初值 | `int8` 存域 |
|---|---:|---|---|---|---|
| `beta` | 50 | `exp(raw.clamp(-3, 2))` | `[0.05, 7.39]` | `linspace(0.25, 0.70)` | 线性 |
| `delta_chk` | 50 | `raw.clamp(-1.0, 2.4)` (`r_chk=exp(delta_chk)`) | `[-1.0, 2.4]` | `0.0` | 线性 |
| `eta_nag` | 50 | `sigmoid(raw)` | `(0, 1)` | `0.35` | 线性 |
| `mu` | 50 | `sigmoid(raw)` | `(0, 1)` | `0.70` | 线性 |
| `dt` | 50 | `exp(raw.clamp(-3.5, 1.2))` | `[0.03, 3.32]` | `0.28` | 线性 |
| `c_ch` | 50 | `exp(raw.clamp(-2.5, 2.0))` | `[0.08, 7.39]` | `0.95` | 线性 |
| `alpha_loggap` | 50 | `raw.clamp(-11.0, -0.7)` (`alpha=1-exp(raw)`) | `alpha∈[0.5, 0.999983]` | `linspace(ln 0.03, ln 0.001)` | **log-gap 域** |
| `lambda0` | 50 | `exp(raw.clamp(-2.5, 2.0))` | `[0.08, 7.39]` | `0.88` | 线性 |
| `eta_rw` | 50 | `raw.clamp(-2.0, 2.0)` | `[-2.0, 2.0]` | `0.0` | 线性 |
| `gamma_deg` | 50 | `raw.clamp(-3.0, 3.0)` | `[-3.0, 3.0]` | `0.12` | 线性 |
| `gamma_tap` | 50 | `raw.clamp(-4.0, 8.0)` | `[-4.0, 8.0]` | `0.45` | 线性 |
| `gamma_tap_deg` | 50 | `raw.clamp(-3.0, 3.0)` | `[-3.0, 3.0]` | `0.0` | 线性 |
| `c_pre_log` | 50 | `exp(raw.clamp(-7.0, 2.0))` | `[9e-4, 7.39]` | `ln(0.02)` | **log 域** |
| `ema` | 50 | `sigmoid(raw)` | `(0, 1)` | `0.48` | 线性 |
| `q_qam` | 50 | `sigmoid(raw)` | `(0, 1)` | `linspace(0.30, 0.92)` | 线性 |
| `c_ext_qam` | 50 | `exp(raw.clamp(-3.0, 2.0))` | `[0.05, 7.39]` | `0.50` | 线性 |
| `k_sfc` | 50 | `raw.clamp(-1.5, 2.5)` | `[-1.5, 2.5]` | `-0.15` | 线性 |
| `rho_sfc` | 50 | `sigmoid(raw)` | `(0, 1)` | `0.65` | 线性 |
| `c_rms_log` | 50 | `exp(raw.clamp(-7.0, 2.0))` | `[9e-4, 7.39]` | `ln(0.01)` | **log 域** |
| `rho_rms` | 50 | `sigmoid(raw)` | `(0, 1)` | `0.80` | 线性 |
| `omega` | 50 | `raw.clamp(-1.5, 1.5)` | `[-1.5, 1.5]` | `0.10` | 线性 |
| `tau` | 50 | `0.95 * sigmoid(raw)` | `(0, 0.95)` | `0.07` | 线性 |
| `eta_tr` | 50 | `raw.clamp(-3.0, 3.0)` | `[-3.0, 3.0]` | `0.0` | 线性 |
| `kappa_gate` | 50 | `0.95 * sigmoid(raw)` | `(0, 0.95)` | `0.045` | 线性 |
| `kappa_opp` | 50 | `0.95 * sigmoid(raw)` | `(0, 0.95)` | `0.045` | 线性 |
| `rho_ch` | 50 | `0.95 * sigmoid(raw)` | `(0, 0.95)` | `0.045` | 线性 |
| `rho_cac` | 50 | `sigmoid(raw)` | `(0, 1)` | `0.75` | 线性 |
| `k_cac` | 50 | `raw.clamp(-1.5, 2.0)` | `[-1.5, 2.0]` | `0.05` | 线性 |
| `k_cac_hp` | 50 | `raw.clamp(-1.5, 1.5)` | `[-1.5, 1.5]` | `0.0` | 线性 |
| `sig_base_log` | 50 | `exp(raw.clamp(-8.0, 1.0))` | `[3e-4, 2.72]` | `ln(linspace(0.04, 0.001))` | **log 域** |
| `sig_frust_log` | 50 | `exp(raw.clamp(-8.0, 2.0))` | `[3e-4, 7.39]` | `ln(linspace(0.40, 0.010))` | **log 域** |
| `sig_unc_log` | 50 | `exp(raw.clamp(-8.0, 1.0))` | `[3e-4, 2.72]` | `ln(linspace(0.08, 0.002))` | **log 域** |
| `sig_chk_log` | 50 | `exp(raw.clamp(-8.0, 1.0))` | `[3e-4, 2.72]` | `ln(linspace(0.22, 0.008))` | **log 域** |

> 合计 **33 条 50 步曲线**（`33 × 54 = 1,782 B`）+ **10 个 `fp16` 标量**（`20 B`）= **`1,802 B/桶`**；96 桶原始 `172,992 B`，Base64 编码 **`230.7 KB`**，加 Rust 代码总源码 **`~260 KB`**（远低于 512 KB）。

**10 个标量**：
- `c0` (`exp`, 初值 `0.20`), `sigma_u0` (`exp`, 初值 `0.35`), `sigma_v0` (`exp`, 初值 `0.05`), `kappa0` (`exp`, 初值 `0.40`), `pert_floor` (`0.5*sig`, 初值 `0.10`), `sig_traj_b` (`exp`, 初值 `0.12`), `beta_snr` (`[-1.5,1.5]`, `0.0`), `lam_snr` (`[-1.5,1.5]`, `0.0`), `tap_snr` (`[-1.5,1.5]`, `0.0`), `ch_snr` (`[-1.5,1.5]`, `0.0`)。

### 3.4 逐步随机二块 GS 动力学（每轨迹独立运行 50 步）
对每条轨迹 $s \in \{0,\dots,5\}$：
1. **轨迹级随机标度与初态**（6 条轨迹公式完全相同）：
   - $\delta = \operatorname{clip}((\text{SNR} - \text{SNR}_{\text{mid}})\cdot 0.5,\; \pm 2)$（`SNR_mid`：`R=1/2 → 6.75`, `R=2/3 → 9.75`, `R=3/4 → 11.25`；无 SNR 时 $\delta=0$）。
   - 抽 $z_{\text{tb}}^{(s)} \sim \mathrm{Unif}[-1,1]$：
     $$\text{bscale} = \exp(\beta_{\text{snr}}\delta + \sigma_{\text{tb}} z_{\text{tb}}^{(s)}), \quad \text{lscale} = \exp(\lambda_{\text{snr}}\delta), \quad \text{tscale} = \exp(\text{tap}_{\text{snr}}\delta), \quad \text{cscale} = \exp(\text{ch}_{\text{snr}}\delta)$$
   - $\text{rms}_L = \sqrt{\frac{1}{N}\sum_{i=0}^{N-1} L_i^2 + 10^{-6}}$；$\text{low}_i = \text{pert\_floor} + (1 - \text{pert\_floor})(1 - \tanh^2(\kappa_0 |L_i|))$。
   - $u_i^{(0)} = c_0 L_i + \sigma_{u0}\text{rms}_L\,\text{low}_i\, U_{0,i}^{(s)}$，$v_i^{(0)} = \sigma_{v0}\text{rms}_L\, V_{0,i}^{(s)}$；
   - $\bar{s}_i = e_{f,i} = g_{2,i} = \text{chk}_{\text{prev},i} = 0$（$i=0..K-1$），$e_m = 1.0$（$m=0..M-1$）。

2. **第 $t \in \{0,\dots,49\}$ 步（逐步随机二块划分 $A_t \sqcup B_t$）**：
   - 从轨迹随机流为每个节点 $i \in \{0..K-1\}$ 抽 1 bit 决定其属于半集 $A_t$ 还是 $B_t$（互不相交、并集为 $\{0..K-1\}$）。
   - 同时抽本步节点随机噪声 $Z_{\text{node}, i}^{(s)}(t) \in [-3,3]$（3-Irwin-Hall）与校验随机噪声 $Z_{\text{chk}, m}^{(s)}(t) \in [-3,3]$（供两个半步共享，减少 RNG 开销）。
   - **顺次执行 `half_update(active = A_t, update_em = false)` 与 `half_update(active = B_t, update_em = true)`**：
     1. 对所有 $i \in \{0..K-1\}$ 计算前瞻自旋：
        $$x_i = u_i + \eta_{\text{nag},t} v_i, \quad s_i^{\text{tap}} = \tanh(\operatorname{clip}(\beta_t\text{bscale}\, x_i, \pm 12)), \quad s_i^{\text{chk}} = \tanh(\operatorname{clip}(\beta_t\text{bscale}\, r_{\text{chk},t} x_i, \pm 12))$$
        （Rust 优化：半步 B 只需刷新 $i \in A_t$ 的 $s_i^{\text{tap}}, s_i^{\text{chk}}$，其余不变！）
     2. 零回声早启 16-QAM 软更新（当 `has_ell` 为真）：
        - 行积 $E_m = \prod_{j\in P_m} s_j^{\text{chk}}$；
        - 信息位外场 $h_{\text{col}(i)} = \operatorname{clip}(c_{\text{ext,qam},t}\,\text{chk}_{\text{prev},i}, \pm 18)$；
        - 校验位外场 $h_{\text{par}(m)} = \operatorname{clip}(\operatorname{atanh}(\operatorname{clip}(\alpha_t E_m, \pm 0.99995)), \pm 12)$；
        - 对每对 $(2q, 2q+1)$ 算：
          $$L^{\text{QAM}}_{2q} = \operatorname{lse}(\ell_{q,0}+h_{2q+1}, \ell_{q,1}-h_{2q+1}) - \operatorname{lse}(\ell_{q,2}+h_{2q+1}, \ell_{q,3}-h_{2q+1})$$
          $$L^{\text{QAM}}_{2q+1} = \operatorname{lse}(\ell_{q,0}+h_{2q}, \ell_{q,2}-h_{2q}) - \operatorname{lse}(\ell_{q,1}+h_{2q}, \ell_{q,3}-h_{2q})$$
          $$\tilde{L} = (1 - q_t) L + q_t L^{\text{QAM}}$$
     3. 校验级 CIM-CAC 与挫折随机抖动：
        - $s_{\text{ch},m} = \tanh(\operatorname{clip}(0.5 \tilde{L}_{\text{par}(m)}, \pm 14))$（非系统码取 1），$\text{asch}_m = \alpha_t s_{\text{ch},m}$，$P_m = s_{\text{ch},m} E_m$，$f_m = 0.5(1 - P_m)$；
        - $w_m^{\text{cac}} = \exp\!\Big(\operatorname{clip}\big(k_{\text{cac},t}(1-e_m) + k_{\text{cac,hp},t}(e_m - P_m) + \sigma_{\text{chk},t} f_m Z_{\text{chk},m}^{(s)}(t),\; \pm 1.8\big)\Big)$；
        - $\lambda_m^{\text{base}} = \lambda_{0,t} e^{\eta_{\text{rw},t}(w_m - 7)}\cdot\text{lscale}\cdot w_m^{\text{cac}}$，$\lambda_m^f = \lambda_m^{\text{base}}\frac{1 - \omega_t P_m}{1 + \tau_t P_m}$，$\text{num}_m = (\lambda_m^{\text{base}}\text{asch}_m)^2$。
     4. 行内前后缀高阶自旋积与 Secant-TAP（零边状态）：
        - 对行 $m$ 算排他积 $E_{m\setminus j}$，令 $a_{m,j} = \operatorname{clip}(\text{asch}_m E_{m\setminus j}, \pm 0.99999)$，$\text{at}_{m,j} = \operatorname{atanh}(a_{m,j})$，$f_{m\to j} = \lambda_m^f \cdot 2\,\text{at}_{m,j}$；
        - $\rho_{m,j} = 2 + \frac{2}{3}a_{m,j}^2$（$|a|\le 10^{-3}$）否则 $\operatorname{clip}(|2\,\text{at}_{m,j}/a_{m,j}|, 2, 16)$；$b_{m,j} = (1 - (s_j^{\text{chk}})^2)\rho_{m,j}$；
        - 多项式前后缀求 $Q_{m\setminus j}$，$G_{m,j} = \frac{\text{num}_m}{\max(1-a_{m,j}^2, 0.02)} Q_{m\setminus j}$；
        - **仅对活跃节点 $j \in \text{active}$** 累加 $\text{agg}_j \mathrel{+}= f_{m\to j}$、$\Gamma_j \mathrel{+}= G_{m,j}$、$\text{frust}_j \mathrel{+}= f_m$。
     5. 活跃节点状态更新（**仅更新 $i \in \text{active}$，非活跃节点保持原值**）：
        - 节点挫折度 $\phi_i = \text{frust}_i / \max(d_i, 1)$；
        - $g_{\text{tap},i} = \gamma_{\text{tap},t}\cdot\text{tscale}\cdot\text{bscale}\cdot r_{\text{chk},t}\cdot d_i^{-\gamma_{\text{tap\_deg},t}}$；
        - $c_{\text{eff},i} = \frac{d_i^{-\gamma_{\text{deg},t}}\text{agg}_i - g_{\text{tap},i}\Gamma_i\bar{s}_i}{\sqrt{\max(1 + c_{\text{pre},t}\Gamma_i,\; 10^{-6})}}$；
        - $c_{\text{sfc},i} = c_{\text{eff},i} + k_{\text{sfc},t}(c_{\text{eff},i} - e_{f,i})$，$e_{f,i} \leftarrow \rho_{\text{sfc},t} e_{f,i} + (1-\rho_{\text{sfc},t}) c_{\text{eff},i}$；
        - $s^2 = (s_i^{\text{tap}})^2$，$\kappa_i = \kappa_{\text{gate},t}$ 若 $s_i^{\text{tap}} c_{\text{sfc},i} \ge 0$ 否则 $\kappa_{\text{opp},t}$；$\text{chk}_i = (1 - \kappa_i s^2) c_{\text{sfc},i}$；
        - $\text{ch}_i = c_{\text{ch},t}\,\text{cscale}\,(1 - \rho_{\text{ch},t} s^2)\tilde{L}_{\text{col}(i)}$，$\text{tr}_i = \eta_{\text{tr},t} s_i^{\text{tap}}\sqrt{1 - 0.99 s^2}$；
        - $\text{noise}_i = (\sigma_{\text{base},t} + \sigma_{\text{frust},t}\phi_i + \sigma_{\text{unc},t}(1-s^2))\text{rms}_L\, Z_{\text{node},i}^{(s)}(t)$；
        - $F_i = \text{ch}_i + \text{tr}_i + \text{chk}_i - u_i + \text{noise}_i$；
        - $g_{2,i} \leftarrow \rho_{\text{rms},t} g_{2,i} + (1-\rho_{\text{rms},t}) F_i^2$；
        - $v_i \leftarrow \mu_t v_i + \Delta t_t \frac{F_i}{\sqrt{\max(1 + c_{\text{rms},t} g_{2,i},\; 10^{-6})}}$，$u_i \leftarrow u_i + v_i$；
        - $\bar{s}_i \leftarrow \text{ema}_t \bar{s}_i + (1-\text{ema}_t) s_i^{\text{chk}}$，$\text{chk}_{\text{prev},i} \leftarrow \text{chk}_i$。
     6. 仅当 `update_em == true`（半步 B 结束后）更新全部校验态：$e_m \leftarrow \rho_{\text{cac},t} e_m + (1-\rho_{\text{cac},t}) P_m$。

### 3.5 后处理读出（新公告第 3 条）
6 条轨迹各自独立输出末态 $u^{(0)},\dots,u^{(5)} \in \mathbb{R}^K$：
1. 对每个 $s \in \{0..5\}$，硬判决 `bits[i] = (u^(s)[i] < 0)`，系统码按 $H=[P|I]$ 重编码全部 $M$ 个校验位，算精确 16-QAM 似然 $M_s$（非系统码算 $E_s = 200 U_s - M_s$）。
2. 计算软加权系数 $w_s = \operatorname{softmax}_s(0.5(M_s - M_{\max}))$（非系统码按 $-0.5(E_s - E_{\min})$），构造 3 个轨迹相加共识态：
   - $\mathbf{u}_{\text{sum}} = \sum_{s=0}^5 \mathbf{u}^{(s)}$
   - $\mathbf{u}_{\text{wsum}} = \sum_{s=0}^5 w_s \mathbf{u}^{(s)}$
   - $\mathbf{u}_{\text{tanh}} = \sum_{s=0}^5 w_s \tanh(0.5\,\mathbf{u}^{(s)})$
3. 对 3 个共识态各自硬判决 + 系统码重编码 + 精确 16-QAM 似然评估；在全部 **9 个候选（6 原轨 + 3 共识）** 中选似然严格最大者（非系统码选 $200U - M$ 最小者）输出完整 $N$ 比特码字。

---

## 4. 96 桶路由、训练配方与断点续跑执行流程

### 4.1 96 桶路由表（4 码长 × 8 几何 × 3 SNR 段）
- 码长：`{648, 1296, 1944, 3888}`（取最近邻）；
- 码率与行重带（完全复用 `qaia_infer.py`）：
  - `R = 1/2`：`rw6 (≤6.5)`, `rw7 (≤7.5)`, `rw8 (≤8.5)`, `rw9 (>8.5)`；SNR 分界 `6.40 / 7.25`（范围 `[5.5, 8.0]`）；
  - `R = 2/3`：`rw5 (≤6.0)`, `rw7 (≤8.0)`, `rw9 (>8.0)`；SNR 分界 `9.40 / 10.25`（范围 `[8.5, 11.0]`）；
  - `R = 3/4`：`rw7`；SNR 分界 `10.90 / 11.75`（范围 `[10.0, 12.5]`）；
- SNR 缺失或非有限时默认取 `mid` 段。

### 4.2 CUDA 训练细节（RTX 5080）
- **批与并行轨**：`B_frames = {648: 16, 1296: 12, 1944: 8, 3888: 6}`，每帧并行展开 `S = 6` 轨（GPU 批 `BS = 6 * B_frames`）；每桶预建 48 张低四环拓扑（含 12 张非规则图，复用 `task10.py:LowFour`），每次更新随机抽 1 张拓扑并在该桶 SNR 区间 4 层均匀分层采样。
- **有界 $S=6$ 集成损失**：
  - 仅收集末 10 步 `traj` `(10, B, 6, K)`；步权重 `sw = linspace(0.15, 0.60, 10)`，`sw[-1] += 2.0`，归一化；
  - 有界多温软 BER：`ber = (0.75 * sigmoid(-4*m) + 0.25 * sigmoid(-1.5*m)).mean(-1)`；
  - 末步 stop-grad 精确 ML 权重 `w_ml = softmax(0.5 * (M_ml - M_max))`；
  - `floor_v = 0.50`（`low` 桶）或 `0.15`（`mid`/`high` 桶）；
  - `loss_win`: 4 SNR 层分层对数 BER 对 `sw` 加权和；
  - `loss_min`: `(-0.25 * logsumexp(-4.0 * log(floor_v/K + ber[-1]), dim=1) + 0.25 * ln(6)).mean()`；
  - 总损失：`0.65 * loss_win + 0.35 * loss_min`（彻底无 `softplus`！）。
- **优化与快照防崩**：`torch.optim.Adam(..., capturable=True, fused=True)`（**`weight_decay = 0.0`**）+ `CUDAGraph` + `checkpoint=True` + `clip_grad_norm_graph_safe` + 余弦退火。
  - 每 **250 步**保存快照并立刻用 Rust `cdylib` (`qaia_v4_panel`) 在该桶 5 点合成选优集（覆盖桶内 4 等分点 + 中点非规则图，每点 `B=500`）评分，始终保留最高分快照（高段/迁移桶同时把热启动源权重作为保底候选参与竞争）。
  - 选出最佳快照后，仅做一次 **10 秒内完成的 1D 轻量噪声标度精调**：依次扫描 `sigma_u0`、`sig_frust`、`sig_traj_b` 三个倍率 `{0.6, 0.8, 1.0, 1.25, 1.5}`（所有 6 条轨迹仍严格共享同一标度），取选优集最高者量化存档。

### 4.3 两阶段运行计划（全量支持断点续跑）
1. **Phase 1 先导（`N=1296` 的 4 个核心几何 `rw7/rw8/rw9 (R=1/2)` + `rw7 (R=3/4)` × 3 段 = 12 桶，约 60 分钟）**：
   - `low` 冷启 `1600` 步 `lr=5e-3`；
   - `mid` 从同几何 `low` 最佳权重热启 `1400` 步 `lr=4e-3`；
   - `high` 从同几何 `mid` 最佳权重热启 `1000` 步 `lr=3e-3`（`mid` 权重保底）。
   - 在独立未见种子（与训练/选优种子互不重叠）的 12 点先导面板（4 几何 × 3 段各 1 点，每点 `B=500`）上对比 `v12`：
     - **过关门槛**：12 点平均增益 **≥ +1.0 分/H** 且 `R=3/4` 3 点均值为正。通过即直接进入 Phase 2。
2. **Phase 2 全量 96 桶（写入 `weights/task24_progress.json`，每完成 1 桶立即落盘，约 3.5 小时）**：
   - 补齐 `N=1296` 其余 12 桶（`rw6 (1/2)`、`rw5/7/9 (2/3)` × 3 段）：`low` 从同码率最近行重 `low` 热启 `1400` 步 `lr=4.5e-3`（无邻居则冷启 `1600` 步 `lr=5e-3`），`mid` 热启 `1200` 步 `lr=3.5e-3`，`high` 热启 `900` 步 `lr=3e-3`。
   - **`N=648` 全部 24 桶（重点补强线上最弱子任务 #1）**：从 `N=1296` 同 `(R, rw, band)` 热启，预算 **`low 1200 / mid 1000 / high 800` 步**（`lr=3.5e-3 / 3e-3 / 2.5e-3`），`mid`/`high` 同时与同长 `N=648` 前一段及 `N=1296` 零样本竞争保底。
   - **`N=1944` 全部 24 桶**：从 `N=1296` 同桶热启 **`800 / 700 / 600` 步**（`lr=2.5e-3 / 2.5e-3 / 2e-3`），`N=1296` 零样本保底。
   - **`N=3888` 全部 24 桶**：从 `N=1296` 同桶热启 **`600 / 500 / 450` 步**（`lr=2e-3 / 2e-3 / 1.5e-3`），`N=1296` 零样本保底。
   - CPU 选优线程与下一桶 GPU 训练重叠执行，最大化 RTX 5080 利用率。

---

## 5. Rust 性能优化与极简一次性验收

### 5.1 Rust 性能实现要点（`src/qaia_v4_decoder.rs`）
- 使用 `WIDTH = 8` 帧宽 `type Lanes = [f32; 8]`、`#[target_feature(enable = "avx2")]` 运行时分发与 `std::thread::scope` 多线程分块。
- **使用原生 `f32::tanh` / `f32::atanh` / `f32::exp` / `f32::ln`**，彻底删除 `v12` 的手写软件 `expm1k/logk/atanhk/tanhk` 和 `tree_sum`，速度较 `v12` 显著提升，抵消 `kb=2` 半步开销（目标：`N=3888, K=1944, rw9, B=500` 本地壁钟 **< 3.5 s**，对应线上 `#10` **< 45 s**，远低于 120 s 限值）。
- 半步 B 仅重算半步 A 更新过的节点自旋 `s_tap`/`s_chk`；行循环中仅对 `active` 节点写回 `agg`/`gam`/`frust`。
- 解码权重：`decode_bucket(encoded: &str)` 从 Base64 还原 33 条 `int8` 曲线（`lo + scale * byte`，其中 6 条 log 域曲线取 `exp`，`alpha_loggap` 取 `(1.0 - exp(v)).clamp(0.5, 0.999985)`）与 10 个 `fp16` 标量。

### 5.2 极简一次性验收（冻结 `submission/main_v13.rs` 后只跑一次）
1. **编译与体积**：`rustc -O -Dwarnings submission/main_v13.rs -o submission/main_v13.exe` 零警告；确认源码 `< 512 KB`。
2. **轻量正确性核对（仅 1 次）**：
   - Sample 1 输出逐位一致；
   - 1 个小系统码批（`N=648, B=16`）+ 1 个小非系统码批（`N=48, K=24, B=16`）核对 Python 与 Rust 解码误码数高度一致、非系统码 `U=0` 且无 `NaN`。
3. **最大规模压测**：`N=3888, K=1944, rw9, B=500` 实测运行时间与峰值内存（验证远低于 `120 s / 1024 MiB`）。
4. **240 例合成留出**（复用 Task 10/22 同口径同种子）：按码率 `1/2, 2/3, 3/4` 与码长 `648, 1296, 1944, 3888` 汇总对比 `v12`。
5. **`public37` 一次性盲测**（冻结后仅读一次）：按码率、码长及总分对比 `v12` 与 `v10`。
6. **简明交付报告**：写入 `weights/TASK24_REPORT.md`，包含：合规核对表、Phase 1 先导结果、96 桶选优概况、240 例留出与 `public37` 对比、最大例耗时/内存/源码字节数，不做任何冗余附录。

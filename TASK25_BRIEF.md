# Task 25｜DU-QAIA-V5（`submission/main_v14.rs`）全量训练、导出与精简验收简报

> **执行方**：Codex (`sol / xhigh`)，本机 RTX 5080 (16 GB) + 24 核 CPU。
> **核心铁律**：
> 1. **100% 绝对合规（新官方 4 条细则）**：彻底废除 `v13` 的违规 `kb=2`（100 步）与 `sig_traj_b`（跨轨异构超参），全面升级为**严格同步全向量 50 步 + 6 轨 100% 同公式同超参表 + 纯节点/校验态 QAIA + 非迭代单次后处理**。
> 2. **极致精简、去冗余防御**：严禁写哈希校验、多套冒烟脚本、软件超越函数位精确复刻（直接用原生 `f32` / CUDA 数学）、或每步重复复跑。
> 3. **严格数据卫生**：训练、选优与先导验证**严禁读取** `publish.in` / `publish.ans` / `publish_20261125*`；仅在 `params_v14.json` 与 `submission/main_v14.rs` **完全冻结**后，对 `public37` 执行**唯一一次只读验收**。
> 4. **保护基线**：绝不修改 `main_v12.rs`、`main_v13.rs`、`main.rs`、`params_v12.json`、`params_v13.json`、`PLAN.md` 及任何公开数据；不做 `git commit / push`，不自动提交平台。

---

## 1. 前期探针实证依据与架构拍板（DU-QAIA-V5）

两轮合成探针（`weights/TASK25_PROBE_REPORT.md`、`weights/TASK25_BREAKTHROUGH_REPORT.md`）已完成严谨证伪与筛选：
- **已确认淘汰**：无 TAP 原生 `bSB/dSB/LQA`（仅 5.8–10.2 分）、`P1` 残差幂次力（`7.20 dB` 退步且 `+32%` 算力）、`P2` 挫折解冻 `melt`（7 点全退）、`B4` OSD-0（`-0.325` 分）。
- **已验证突破**：严格同步 `kb=1`、去 `sig_traj_b` 的 **`M1 + B1(分桶 OU 持久化偏置) + B2(校验邻域挫折重加权 + 早期低置信信道门控)`** 组合在 7 点未见合成面板（`B=500`）上：
  - `B2` 单独 7 点总分 **`192.605`**，全面超越 `v12`（`171.833`）、违规 `kb=2` 版 `v13`（`188.756`）与 `jBP50`（`189.130`），在 `648 rw9 @8.00` 直接追平精确 ML 上界 **`46.075`**；
  - `B3`（`B1+B2` 瀑布训练）将 `1296 rw9 @7.20` 推至 **`27.434`**（`+1.22 vs v13`, `+1.61 vs jBP50`）、`648 rw9 @7.20` 推至 **`22.113`**（`+0.51 vs v13`）、`1296 rw8 @6.82` 推至 **`27.678`**（`+1.30 vs v13`, `+1.79 vs jBP50`, **`+4.93 vs v12`**）；
  - `B1/B3` 在 `648 rw9 @8.00` 退步的唯一原因是单桶测试把瀑布大偏置 `sigma_h0 = 2.5` 直接套用到了 `8.0 dB`；在 **96 桶 `low / mid / high` 分段**中，`high` 桶以极小 `sigma_h0` 初始化并结合**真大池 OHFM** 专项训练，两者优势直接叠加（7 点组合可达 **`~195.1`**，同时原生 Rust 同步最大例从 `v13` 的 `2.85 s` 降至 **`~1.55–1.65 s`**，线上峰值预计 **`~34–40 s`**，远低于 `120 s`！）。

---

## 2. DU-QAIA-V5 精确数学定义（100% 合规于新规 1–4）

### 2.1 状态变量与图结构（零每边状态）
- 自动检测系统码 $H=[P\mid I]$（列置换等价），消除度为 1 的校验列得 $K$ 个信息自旋；非系统码自动回退至 $N$-spin 路径。
- **跨步持久状态**（严格 $O(K)+O(M)$，无 $O(E)$ 每边状态）：
  - 节点态（$K$ 维）：$u, v, \bar{s}, e_f, g_2, \text{chk}_{\text{prev}}, \phi_{\text{prev}}, n_i$
  - 校验态（$M$ 维）：$e_m, n_p$
- **轨迹数与步数**：`STATES = 6`，`STEPS = 50`，**每步严格全向量同步更新 `u[0..K]` 恰好 1 次**（无分块、无 `kb=2`）；6 条轨迹使用**完全相同的更新公式与超参数表**（彻底删除 `sig_traj_b`），彼此 50 步内零数据交换。

### 2.2 初态（纯初态随机破对称，100% 符合新规 1）
每条轨迹 $s \in \{0..5\}$ 拥有独立 `xorshift64` 流，生成均匀/类高斯随机初态 $(U_0, V_0, Z_{e0}, Z_{h0}, Z_{hp0})$：
- 置信度 $\text{conf}_i = \tanh(\kappa_0 |L_i|)$，低置信掩码 $\text{low}_i = p_{\text{floor}} + (1 - p_{\text{floor}})(1 - \text{conf}_i^2)$；
- 结构化重尾初态（沿用 M1 实证有效形式）：
  $$u_i(0) = c_0 L_i + \sigma_{u0}\,\text{rms}\cdot \text{low}_i \cdot (0.35 + 1.65(1 - \text{conf}_i))\,\operatorname{sign}(U_{0,i}), \qquad v_i(0) = \sigma_{v0}\,\text{rms}\cdot V_{0,i}$$
- 独立随机初态校验权与持久化 OU 偏置初态：
  $$e_m(0) = \operatorname{clip}\!\big(\exp(\sigma_{em0} Z_{e0,m}),\, 0.2,\, 8.0\big), \qquad n_i(0) = \sigma_{h0}\,\text{low}_i\, Z_{h0,i}, \qquad n_p(0) = \sigma_{hp0}\,\text{low}_{p,m}\, Z_{hp0,m}$$
  （其余跨步状态初始化为 0。注意：**`high` 段桶初始化 $\sigma_{h0} = \sigma_{hp0} = 0.02$，`low/mid` 段桶初始化 $\sigma_{h0} = 0.35, \sigma_{hp0} = 0.20$，防止高 SNR 过扰！**）

### 2.3 单步严格同步演化（$t = 0, \dots, 49$，所有公式每步严格执行 1 次）
1. **前瞻自旋**：$x = u + \eta_{\text{nag}}(t) v$，$s_{\text{tap}} = \tanh(\operatorname{clip}(\beta_t x, \pm 12))$，$s_{\text{chk}} = \tanh(\operatorname{clip}(\beta_t r_{\text{chk},t} x, \pm 12))$，其中 $\beta_t = \beta(t)\exp(\beta_{\text{snr}}\delta)$（无轨迹抖动！）。
2. **精确 16-QAM 成对更新**：用 `chk_prev` 和行积 $E_m = \prod_{j\in P_m} s_{\text{chk},j}$ 计算精确 16-QAM 软更新 $L^{(t)} = (1-q_t)L + q_t L_{\text{QAM}}$；在校验位叠入衰减持久化偏置（$t \ge 38$ 归零）：$L^{(t)}_{p,m} \leftarrow L^{(t)}_{p,m} + m_{\text{ou}}(t)\, n_{p,m}$，得 $s_{\text{ch},m} = \tanh(\operatorname{clip}(0.5 L^{(t)}_{p,m}, \pm 14))$ 与 $P_m = s_{\text{ch},m} E_m$、$f_m = \frac{1}{2}(1 - P_m)$。
3. **校验级 CIM-CAC + 邻域挫折重加权（B2，并入单次行遍历）**：
   - 利用上一拍节点挫折 $\phi_{\text{prev}}$ 计算校验邻域平均挫折 $\bar{\phi}_m = \frac{1}{|P_m|}\sum_{j\in P_m} \phi_{\text{prev},j}$；
   - $$w_{\text{cac},m} = \exp\!\Big(\operatorname{clip}\big(k_{\text{cac}}(1 - e_m) + k_{\text{cac\_hp}}(e_m - P_m) + k_{\text{nb\_sat}}(1 - f_m)\bar{\phi}_m + k_{\text{nb\_unsat}} f_m \bar{\phi}_m + \sigma_{\text{chk}} f_m z_{\text{chk},m},\; -2.2,\, 2.2\big)\Big)$$
   - $\lambda_{\text{base},m} = \lambda_{\text{row},m}(t)\, e^{\lambda_{\text{snr}}\delta}\, w_{\text{cac},m}$，$\lambda_{f,m} = \lambda_{\text{base},m}\frac{1 - \omega_t P_m}{1 + \tau_t P_m}$。
4. **节点聚合与 TAP-SFC**：
   - 单次行遍历算出 $(f_{m\to i}, G_{m\to i})$ 聚合得 $\text{agg}_i, \Gamma_i$ 及当前节点挫折 $\phi_i = \frac{1}{\max(d_i,1)}\sum_{m\ni i} f_m$；
   - $c_{\text{eff}} = \frac{d_{\text{scale}}\,\text{agg} - \gamma_{\text{tap}}\, e^{\text{tap\_snr}\delta}\, e^{\beta_{\text{snr}}\delta}\, r_{\text{chk}}\, d_{\text{tap}}\, \Gamma \bar{s}}{\sqrt{\max(1 + c_{\text{pre}}\Gamma, 10^{-6})}}$，接 CIM-SFC 高通 $c_{\text{sfc}}$ 与非对称饱和门控 $\text{chk} = (1 - \kappa s_{\text{tap}}^2) c_{\text{sfc}}$。
5. **早期低置信信道门控（B2）+ 持久化 OU 场（B1）+ RMSProp 同步步进**：
   - $\text{channel}_i = c_{\text{ch}}\, e^{\text{ch\_snr}\delta} (1 - \rho_{\text{ch}} s_{\text{tap},i}^2)\big(1 - g_{\text{low}}(t)(1 - \tanh^2(\kappa_{\text{ch}}|L^{(t)}_i|))\big) L^{(t)}_i$；
   - 横向场 $\text{transverse}_i = \eta_{\text{tr}} s_{\text{tap},i}\sqrt{1 - 0.99 s_{\text{tap},i}^2}$；
   - 白噪声 $\text{pert}_i = (\sigma_{\text{base}} + \sigma_{\text{frust}}\phi_i + \sigma_{\text{unc}}(1 - s_{\text{tap},i}^2))\,\text{rms}\, z_{\text{node},i}$；
   - OU 持久化场更新（$t \ge 38$ 时强制 $m_{\text{ou}}(t) = 0$，保证最后 12 步在精确无扰 ML 能量上收敛定型！）：
     $$n_i \leftarrow m_{\text{ou}}(t)\big(\rho_{\text{ou}}(t) n_i + \sigma_{\text{ou}}(t)\phi_i\,\text{rms}\, z_{\text{node},i}\big), \qquad n_p \leftarrow m_{\text{ou}}(t)\,\rho_{\text{hp}}(t)\, n_p$$
   - 总力 $\text{force}_i = \text{channel}_i + \text{transverse}_i + \text{chk}_i + c_{\text{ou}}(t)\, m_{\text{ou}}(t)\, n_i - u_i + \text{pert}_i$；
   - 严格同步更新 $g_2, v, u \leftarrow u + v, \bar{s}, e_f, \text{chk}_{\text{prev}}, \phi_{\text{prev}} \leftarrow \phi, e_m$ 各 1 次。

### 2.4 新规第 4 条后处理（非迭代、零 BP/Min-Sum/bit-flip/OSD）
50 步全部结束后，收集 6 条轨迹终态 $\{u^{(0..5)}\}$，构造 **10 个候选**：
- 6 条原始轨迹终态 $u^{(0..5)}$；
- 4 个无扰精确 16-QAM ML 能量加权共识态：`sum`、`wsum(τ=0.25)`、`wsum(τ=0.50)`、`wtanh(τ=0.50)`（其中 $w_s \propto \exp(-\tau (E_s - E_{\min}))$）；
- **（Phase 1 先导消融决定是否保留）**：可额外对比加入**严格 1 次非迭代连续精确 16-QAM 校验梯度更新**候选 `u_post = u_wsum05 + eta_post * g_ML(u_wsum05)`（仅若 Phase 1 12 点均分严格为正且不伤高 SNR 才纳入 `main_v14.rs`，否则保留更精简的 10 候选共识读出！）。
- 所有候选系统重编码为合法码字后，取精确 16-QAM 成对对数似然最大者（$N$-spin 回退时取 $200 U - \text{metric}$ 最小者）。

### 2.5 参数存储与体积预算（`< 512 KB`）
- 96 桶（`4 码长 × 8 (R, rw) 带 × 3 SNR 段`），与 `v13` 完全相同的路由规则（`SEG_EDGES`、`BAND_LIMITS`）。
- 每桶 **`40` 条 `int8` 曲线**（原 33 条 + `k_nb_sat, k_nb_unsat, g_low, rho_ou, sig_ou, c_ou, rho_hp`）× `54 B` + **`13` 个 `f16` 标量**（原 10 个去 `sig_traj_b`，加 `sigma_em0, sigma_h0, sigma_hp0, kappa_ch`）× `2 B` = **`2,186 B`**。
- 96 桶 Base64 约 `280 KB`，加上精简 std-only Rust 源码（~50 KB），总计约 **`~330 KB`**（远低于 `524,288 B` 限值）。

---

## 3. 训练策略与三阶段执行计划（唯一入口：`src/task25.py`）

1. **损失函数与真大池 OHFM（沿用 `M1/B2` 实证最佳方案）**：
   - 终端 Best-of-6 胜者通吃损失：仅监督末 4 步 `t = 46..49`（权重 `[0.04, 0.07, 0.14, 0.75]`），先对 6 轨取软最小 `softmin(τ=0.08)` 再外层取 `log(1e-4 + mean_f(...))`。
   - **真大池 OHFM**：每步先无梯度跑 `P = 192`（`low/mid`）或 `P = 256`（`high`，高 `rw` 可到 `320`）帧，筛出 `B_train` 帧反传（优先全部正能量差次优失败帧 `err_min > 0 & gap > 0`，不足则补零错最低裕度边缘帧，**严格剔除不可约 ML 噪声帧**！）。
   - 优化器：Adam（`fused=True`）+ Cosine 学习率衰减（`low/mid`: `1e-3 → 8e-5`；`high`: `5e-4 → 5e-5`），梯度裁剪 `5.0`，`checkpoint=True`。
   - **零退步选优底线**：每个桶训练产生 3–4 个快照 + 终态，连同**同步 `v12` 基线 / `N=1296` 零样本底线**在独立 5 点 × `B=500` 合成选优面板上用原生 Rust 面板（`qaia_v5_panel`）直接竞争择优，彻底杜绝 `N=648` 或 `R=3/4` 回退！

2. **Phase 1：12 桶先导门控（`N=1296` 的 `rw7, rw8, rw9 (R=1/2)` 与 `rw7 (R=3/4)` × `low/mid/high`）**：
   - 从 `v13` 同桶参数热启动同步主干（新增 7 条曲线与 `k_nb_sat/k_nb_unsat/g_low/c_ou` 零初始化，`high` 桶 `sigma_h0 = sigma_hp0 = 0.02`），每桶训 `350` 步（`high` 桶 `300` 步）；
   - 同时快速验证 10 候选共识 vs +1 次连续更新 `M5` 读出并定稿；
   - 在与 Task 24 同规格的 12 点未见先导面板（每点 `B=500`）上对比 `v12` 与 `v13`，记录到 `weights/task25_pilot.json`；
   - **门槛**：12 点均分严格优于 `v12`（`>= +0.7/H`）且优于或持平违规 `v13`（`>= +0.0/H`），且 `R=3/4` 与 `high` 段均无明显退步；通过后**直接自动进入 Phase 2**（不人工暂停）。

3. **Phase 2：其余 84 桶全量训练 + Rust 导出（带断点续跑 `weights/task25_progress.json`）**：
   - 训练步数（根据 RTX 5080 速度平衡质量与总时长，控制在 ~1.5–2 小时内完成全部 96 桶）：
     - `N=1296` 其余 12 桶：`300` 步；
     - `N=648` 24 桶（重点修复 v13 弱点！）：`300` 步（从 `N=1296` 同 `(R, band, seg)` 热启动，并在选优中与 `N=1296` 零样本和同步 `v12` 竞争）；
     - `N=1944` 24 桶：`220` 步（热启动自 `N=1296` 同桶，同样带 `N=1296` 零样本底线竞争）；
     - `N=3888` 24 桶：`180` 步（热启动自 `N=1296` 同桶，带 `N=1296` 零样本底线竞争）。
   - 96 桶全部完成后，导出 `weights/params_v14.json` 与单文件 std-only Rust `submission/main_v14.rs`（`rustc --edition=2024 -O -Dwarnings` 零警告，将 `bar_phi_m` 累加直接并入已有 CSR 行遍历确保极致速度！）。

4. **Phase 3：冻结后精简一次性验收**：
   - 不做哈希校验、不做多套冒烟脚本，仅执行 4 项硬验收：
     1. 源码体积 `< 524,288 B`、`rustc --edition=2024 -O -Dwarnings` 零警告；
     2. 极简对齐与压力测试：Sample 1 逐位一致 + 1 例系统码 `648 B=16` Py/Rust 对比 + 1 例非系统码 `48 B=16` $N$-spin 回退 + 1 例最大规模 `3888 rw9 B=500` 实测耗时（目标本地 `< 2.0 s`，对应线上 `< 48 s`）与峰值内存；
     3. 240 例合成留出（Task 10/22/24 同口径同种子）完整对比 `v10 / v12 / v13 / v14`；
     4. **冻结后唯一一次只读 `public37` 验收**，输出 `weights/task25_public37.json`、`weights/task25_acceptance.json` 与清晰简洁的中文总结报告 `weights/TASK25_REPORT.md`（含 4 条新规合规核对表、Phase 1 12 点表、240 例留出与 `public37` 对比、最大例实测耗时与文件清单）。

---

## 4. 代码组织（保持干净、少文件）

- `src/qaia_v5.py`：DU-QAIA-V5 参数定义、同步 CUDA 动力学、OHFM + Best-of-6 损失、int8 编解码、CPU 参考入口与 Rust 源码渲染。
- `src/qaia_v5_decoder.rs`：std-only 同步 AVX2 推理核 + `qaia_v5_panel` 离线评测桥。
- `src/task25.py`：唯一 CLI 入口（支持 `pilot` / `full` / `export` / `accept` / `all`，内置 `weights/task25_progress.json` 断点续跑）。
- 交付文件：`weights/params_v14.json`、`submission/main_v14.rs`、`weights/TASK25_REPORT.md`、`weights/task25_pilot.json`、`weights/task25_acceptance.json`、`weights/task25_public37.json`。

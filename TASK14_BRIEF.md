> 接手说明（2026-11-29）：下方任务正文原样取自 Antigravity 会话 `98777860-026d-4b7b-8f84-401d476d36da` 的最后回复。平台提交记录 V11 对应仓库 Task 13 / v10；下方 Task 14 / v11 是下一轮计划，不是已完成的版本。
>
> 验收口径：冻结对照使用原版 v10（原版 Rust 及其参数）。开启块内实时 16-QAM 后，即使 `kappa_opp = kappa_gate`、`sigma_r = 0`，着色路径也不保证与 v10 逐位相同；不要把新内核加载旧权重当作冻结基线。旧会话的 `+3.514` 仅来自一个几何桶的小面板，不作全桶或线上涨分预测。

# 任务 14（v11）：方向性去冻结门控 kappa_opp + 块内实时 16-QAM 伙伴耦合 + 4 分层全预算重训打通全 64 桶

工作目录：`D:\Project\竞赛\LDPC Decoding Algorithm Based on QAIA\`（Python 环境：`.venv\Scripts\python.exe`）。
开始前先阅读 `src/qaia_models.py`、`src/qaia_infer.py`、`src/qaia_decoder.rs`、`src/qaia_panel.rs`、`src/export_rust.py`、`src/task10.py`、`src/task13.py` 与 `weights/TASK13_REPORT.md`。保持精简直接：不做 SHA-256 校验、不做多套冒烟脚本、不做冗余复跑。

## 严守红线
1. **100% 纯节点态 QAIA 合规**：严禁任何 BP / Min-Sum / Bit-Flipping / OSD 或 $O(E)$ 边外信息数组；每个码字最多 $S=6$ 条独立并行 QAIA 轨迹（严禁跨轨迹串行接力），每条轨迹严格 $N_{\text{steps}}=50$ 次节点 $(x_i, y_i)$ 更新。
2. **零数据泄露与文件只读**：严禁修改 `publish.in`、`publish.ans`、`publish_20261125.zip`；严禁使用任何公开集答案参与训练或选优。`public37` 仅在最终验收做一次只读盲测。
3. **提交约束**：单文件 `submission/main.rs` 仅依赖 `std`，源码 `< 524,288 B`，`/usr/bin/rustc --edition=2024 -O -Dwarnings` 零警告通过；不得执行 `git commit/push` 或联网提交。

## 核心改造（v10 -> v11）

### 1. 备份 v10 基线并升级纯节点态 QAIA 动力学（双端 100% 逐位对齐）
确认 `submission/main_v10.rs` 与 `weights/params_v10.json` 已备份，将 `SCHEMA` 升级为 `(11, 'DULQALogBarrier', 50, 6, 'float16')`（从 `v10` 迁移时默认 `kappa_opp = kappa_gate`、`sigma_r = 0.0`）：
1. **方向性饱和门控 `kappa_opp`（加入 `CLASS_FIELDS`，形状 `(50, 2)`，范围 `[0, 0.95]`）**：
   - 在 `DULQALogBarrier` 中新增 `kappa_opp_raw`（`0.95 * sigmoid(kappa_opp_raw)`，热启动时初始化为 `kappa_gate` 对应值，保证第 0 步与 `v10` 完全等价）。
   - 在着色更新与全同步 Jacobi 更新中，将原有的对称门控 `1.0 - kappa_gate * s2` 升级为按 `s * check_eff` 符号分支的方向性门控：
     - 当 `s * check_eff >= 0.0`（校验合力同向推进当前自旋）时取 `g_use = kappa_gate`；
     - 当 `s * check_eff < 0.0`（校验合力反向拉回错误饱和自旋）时取 `g_use = kappa_opp`；
     - `check_term = xi_eff * (1.0 - g_use * s2) * check_eff`（Python 用 `torch.where(s * eff >= 0.0, kg, ko)`，Rust 用 `if s[lane] * check_eff >= 0.0 { c.kappa_gate } else { c.kappa_opp }`）。
2. **块内实时 Gauss-Seidel 16-QAM 伙伴自旋耦合（移除步初静态 `channel_field` 滞后）**：
   - 在着色动力学（`colored_dynamics` 与 Rust `Workspace::trajectory`）中，不再在块循环外用步初自旋一次性预计算全图 `channel_field`，而是在每个着色块 `b` 内读取伙伴列 `orig_col ^ 1` **当前已刷新的实时自旋**计算该块的 16-QAM 二体场（在 Jacobi 单块模式下自然与原行为完全一致）。
   - **双端逐位对齐细节**：在 Rust 每个块 `b` 内，先遍历 `for &i in nodes` 读取 `self.spins[i ^ 1]` 更新完该块所有节点的 `(x[i], y[i], s_bar[i])`，**随后再用第二个循环遍历 `for &i in nodes` 刷新 `self.spins[i]`**，确保同一块内若同时包含 `2*j` 与 `2*j+1` 时与 Python 块级向量化刷新 **100% 逐位一致**（同时可删去 `Workspace::channel_field` 缓冲）。
3. **随步数二次退火归零的多路低置信度信道微倾 `sigma_r`（加入 `SCALAR_FIELDS`，取值 `{0.0, 0.12}`）**：
   - 仅对噪声轨迹 `s = 1..5` 且 `sigma_r > 0.0` 时，复用该路已生成的原始初值位置噪声 `eps_raw`（未乘 `LADDER` 前的 `[-1, 1)` 序列，零额外 PRNG 调用），在第 `t` 步（`t = 0..49`）令 `decay_t = ((49 - t) as f32 / 49.0) * ((49 - t) as f32 / 49.0)`（`t = 49` 时严格为 `0.0`），用 `r_eff = r_tilde + (sigma_r * decay_t) * (1.0 - q * q) * eps_raw` 替代第 `t` 步信道场中的 `r_tilde`（终态能量选优仍使用原始 `r_tilde`）。
4. **压缩 Rust `Step` 节点表内存**：
   - 将 `Step` 中仅依赖列类 `ct = usize::from(degree > 1)` 的 14 个标量提取为 `classes: [ClassStep; 2]`，仅保留 `xi_deg: Vec<f32>` 按列存储，将 6 路 `Schedule` 内存从 `~68 MiB` 压回 `< 5 MiB`。

### 2. 修复训练梯度失衡、非规则度退化与冻结桶漏筛（`src/task14.py`）
1. **修复 `d_info = 2` 非规则图构造并扩充非规则图覆盖**：
   - 构造训练图库（`TOPOLOGIES = 48`，其中非规则图提至 `IRREGULAR = 12`）与选优面板第 6 点时：**仅当 `degree > 2` 时才对信息列度 `col_deg` 做 `±1` 交换扰动**，严禁在 `d_info = 2`（`R=2/3 rw5` 与 `R=3/4 rw7`）上制造度为 `1` 的退化信息列。
2. **4 分层半比特地板对数损失 + 完整高 SNR 覆盖 + 充足训练预算**：
   - 设置 `BATCH = {648: 64, 1296: 48, 1944: 32, 3888: 24}`（均为 4 的倍数），`STEPS = {648: 260, 1296: 220, 1944: 180, 3888: 140}`。
   - SNR 采样区间：`low` 取 `(lo, mid + 0.15)`，`high` 取 **`(mid - 0.20, hi)`**（完整覆盖至 `8.0 / 11.0 / 12.5 dB` 上界，不再截掉顶部 `0.15 dB`）。
   - 将每个 batch 均分为 **4 个 SNR 分层**（`strata` 取 `0, 1, 2, 3`）：`cw_ber = torch.sigmoid(-12.0 * margin).mean(dim=-1)`（`high` 桶做 `cw_ber = cw_ber.clamp_max(0.08)`），按 4 层求均值 `strat_ber = cw_ber.view(t, 4, b // 4).mean(dim=2)`，对数地板设为半比特物理尺度 `eps_ber = 0.5 / ((b // 4) * k)`（`low` 取 `min(1e-5, eps_ber)`，`high` 取 `eps_ber`）：
     `log_ber = torch.log(eps_ber + strat_ber).mean(dim=1)`，彻底消除上层零误码批次对 `6.8~7.2 dB` 瀑布区的千倍梯度劫持。
3. **双架构竞争（解决剩余 12 个 Jacobi 桶）+ 多检查点全网格 `PanelKernel` 选优**：
   - 同步更新 `src/qaia_panel.rs` 支持 `kappa_opp`、块内实时 16-QAM 与 `sigma_r`。
   - 对 `v10` 当前仍为 `n_info_blocks == 0`（Jacobi）的 12 个高码率桶：**同时训练一条 `Jacobi + 16-QAM + kappa_opp` 候选（`n_info_blocks = 0`，耗时仅数秒）与一条 `Colored + 16-QAM + kappa_opp` 候选（`n_info_blocks = rw - 1`，确保 `dt *= 0.85`、`lr0 = 0.0016`）**；其余已着色桶从最优热启动种子（`v10` 当前桶、同几何 `low` 桶、上一码长同桶）训练着色候选。
   - **禁止使用 `sigma_x0 < 0.85` 的小噪声预设**（防止高 SNR 小样本单帧偶然跳变牺牲瀑布区多路探索）；每条训练轨迹保存 `step = steps // 2` 与 `step = steps` 两个检查点，**连同第 0 步 `v10` 原始参数一起**送入 `PanelKernel`（`6 × 200` 帧面板），联合评估 `ensemble_mode ∈ {0, 1, 2}`（`high` 含 `2`）、`qam_sel ∈ {0, 1}`、`cons_alpha ∈ {0.0, 0.25}`、`sigma_r ∈ {0.0, 0.12}`，严格保底 `selected_score >= frozen_v10_score`（支持每桶原子断点续训 `weights/task14_progress.json`），导出 `weights/params_v11.json` 与 `weights/params.json`。

### 3. 生成提交文件与一次性验收
1. 运行 `src/export_rust.py` 生成 `submission/main.rs`（并备份 `submission/main_v11.rs`），确认体积 `< 524,288 B`（预计 `~398 KB`），通过 Windows 与 WSL `/usr/bin/rustc --edition=2024 -O -Dwarnings` 零警告编译。
2. 验证 Sample 1（`14/14`）与最大规模 `(3888, 1944, B=500)`（确保测试覆盖 `kappa_opp != kappa_gate`、`ensemble_mode=2`、`sigma_r=0.12`、`cons_alpha=0.25` 分支，`1,944,000/1,944,000`）Python CPU 与 Rust **100% 逐位一致**，确认峰值工作集显著下降且单点耗时 `< 1.5s`。
3. 在同一 240 例合成留出集与只读 `public37` 上对比 `v9`、`v10`、`v11` 得分与耗时，将简明结果写入 `weights/TASK14_REPORT.md`。

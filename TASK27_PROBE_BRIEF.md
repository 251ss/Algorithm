# TASK 27 Phase 0 Brief｜架构级破壁探针：解析二阶 Hessian-LQA + Secant-TAP + 噪声标定非均匀量子退火

> **角色分工**：本简报由规划/验收方撰写；执行方（Codex `sol / xhigh`）严格按本简报实现精简单脚本 `src/probe_t27.py`，复盘并直接复用 `weights/task26_probe.json` 中已算好的 10 点合成基线（同 `EVAL_SEED = 26261203`、同 500 帧），完成 4 个架构级臂的受控验证与报告 `weights/TASK27_PROBE_REPORT.md`。
> **绝对红线**：严禁读取 `publish*` / `public37`；严禁修改 `submission/main_v*.rs`、`weights/params_v*.json`、`PLAN.md`、`src/probe_t26.py`、`weights/task26_probe.json`；严禁冗余哈希/冒烟脚本；严禁 `git commit / push`。

---

## 1. 上轮复盘与决定性新诊断（为何 V5 增量修补封顶）

在 Task 26 Phase 0 之后，规划方对冻结 `V5 (v14)` 做了三项精准诊断，彻底揭示了增量修补（`A1..A5` 仅 `+0.20/H`）失效的**三个底层数学根因**：

1. **线上标尺实测（128 例合成留出对齐 `v14 = 2,201,099`）**：
   - `v14`：`2,201,099`
   - `jBP50`：`~2,231,029`（`+30k`）
   - `djBP500`：`~2,286,471`（`+85k`，其中 `#1 N=648 R=1/2` 单项差 `+4.85` 分 ≈ `+39.5k`）
   - **`ML_upper`**：`~2,777,951`（**`+577k`**，且高合规榜首 `2,432,251` 已超 `djBP500` 约 **`+146k`**！）
2. **步数标度与饱和死锁实测（`V5(50) vs V5(100) vs V5(200)`）**：
   - 把 `V5` 拉伸到 `100` 步甚至 `200` 步，分数**不升反降**（`P1: 27.41→28.44`、`P2: 25.63→24.46`、`P5: 26.93→28.10` vs `jBP25=30.52 / jBP50=32.50`、`P6: 25.38→23.32`、`P8: 19.39→18.28`）。
   - 失败帧体检显示：`P1/P5/P6` 上失败帧的 `|u|` 已冲到 **`68–86`**（`beta*|u| = 40–52 >> 12`），`tanh` 硬饱和到 `±1.000000` → **`1 - s_l^2 = 0` → 整个 TAP Onsager 反应项 `Gamma_i` 在最需要抵消回声的时刻塌缩为 0**！当弱位 $l$ 被校验 $m$ 一拍推到饱和后，`V5` 按新饱和点算 `1 - s_l^2 ≈ 0.01`，漏掉 99% 的自回声，永久自锁进假不动点！
3. **`A2 / A3` 失败的精确代码根因**：
   - `A2` 把 `eta_z = 0.18` 非零初始化并把 `exp(z)` 放开到 `±5`，第 0 步就把权重炸到 `24×` 崩盘（`-18.00/H`）；
   - `A3` 用 `hard_f.sum() > 0` 判定未收敛帧，忽略了即使 **100% 正确的真码字也有 11%–13% 的校验位信道 LLR 翻转**（实测成功帧 `par_disagree = 0.107–0.133` vs 失败帧 `0.184–0.296`），导致 `A3` 的失败门控对 **100% 容易帧恒为真**，被迫在训练中被压死！

---

## 2. 绝对合规红线（四条官方新细则，一票否决）

所有臂必须 **100% 严格遵守**：
1. **细则 1**：`S = 6` 条轨迹，50 步内零轨间数据交换/耦合；6 轨公式与超参数表完全一致，仅初态与独立 PRNG 输入随机数不同（允许同一 i.i.d. 尺度混合分布初态，严禁轨迹编号 `s` 索引超参数）。
2. **细则 2**：`T = 50` 步，每步对全部 `u` 只做 **1 次**同步全向量更新；每步内严禁重复执行相同的校验梯度公式（绝不做 `kb=2`、绝不做 RK2/Heun 双遍相同梯度）。**`H1` 的解析二阶 Hessian-向量积是二阶导数公式（纯乘加对偶数前后缀，无 `atanh/tanh/exp`），与一阶校验力公式完全不同，且仍只更新 `u` 一次。**
3. **细则 3**：纯 QAIA（LQA / SB / SimCIM 变体）；**零 $O(E)$ 每边持久变量**（仅 $O(K)$ 节点态与 $O(M)$ 校验态）；严禁 BP、Min-Sum（含 `min1/min2`）或重算 BP 边消息 `v2c`；不动点不与 Bethe 自由能驻点重合。
4. **细则 4**：沿用 10 候选非迭代共识读出（无 BP / Min-Sum / bit-flip / OSD）。

---

## 3. 四个架构级破壁臂（强制 Step-0 零残差验收！）

> **强制铁律（Step-0 Identity Gate）**：为杜绝上轮 `A2` 初始化即炸毁的事故，`H1 / H2 / H3` 的所有新增机制必须以**严格零残差恒等**初始化（或在开启前实测 Step-0 与冻结 `V5` 在 `B=64` 上差异 `< 0.05` 分），绝不允许任何臂在 Adam 更新第 1 步前就偏离 `V5`！

统一沿用 Task 26 的 **10 点评估面板**（`EVAL_SEED = 26261203`，直接读取 `weights/task26_probe.json` 中的 `results['baselines']`，省去重复跑基线时间！）与 **4 个代表训练桶**：
- `0`: `(1296, 648, 'rw9', 'mid')` → P8, P9, P10
- `1`: `(1296, 648, 'rw8', 'mid')` → P5, P6
- `2`: `(648, 324, 'rw9', 'high')` → P1, P2, P3, P4
- `3`: `(1296, 864, 'rw9', 'low')` → P7

训练配方沿用 `CUDAGraph` + OHFM（`high` 桶 `pool=512, batch=24`，其余 `pool=256, batch=20`，每 8 步重挖池；分组学习率：V5 骨架 `8e-4→6e-5` / high `4e-4→4e-5`，新增参数 `4e-3→2e-4`；每桶 `360` 步，每 90 步存快照在独立 3×500 帧小面板择优）。

### Arm **`H1` — 解析二阶 Hessian-向量积 LQA（`arXiv-2108.08064` Sec. IV，零边态二跳曲率加速）**
- **核心数学推导**：
  1. 第一遍行遍历与 V5 完全一致，基于冻结旧状态 `x(t)` 算出每行 $a_{m\to i}$、$f_{m\to i} = 2\lambda_m\operatorname{atanh}(a_{m\to i})$、校验力 `check_1`、一阶总力 $F_1 = \text{channel} + \text{transverse} + \text{check}_1 - u$ 以及已有的 `Gamma_i`（同时融入上轮验证净正的 `A1` 同拍即时 16-QAM 信息位刷新 `lt_info_fresh`）。
  2. **解析二阶 Jacobian-向量积（纯乘加对偶数前后缀，零 `atanh/tanh/exp`，零边态！）**：
     对任意节点方向向量 $d_l$（取归一/限幅后的一阶节点力方向 $\tilde{d}_l = \beta_{\text{chk}}(t)(1 - s_{\text{chk}, l}^2 + \epsilon_{\text{hvp}}(t))\cdot \operatorname{tanh}(d_l / s_d)\cdot s_d$，其中 $d_l = c_f(t) F_{1,l} + c_v(t) v_l$，允许加入微小 $\epsilon_{\text{hvp}} \ge 0$ 使饱和节点也能传递有限步方向）：
     $$(J_{\text{chk}}(x) \cdot d)_i = \sum_{m \ni i} \frac{2\lambda_{f,m}\,\alpha\, s_{p_m}}{\max(1 - a_{m\to i}^2,\, 0.04)} \cdot \Big[X^1\Big]\prod_{l \in P_m \setminus \{i\}} \big(s_{\text{chk}, l} + \tilde{d}_l X\big)$$
     其中 $[X^1]\prod_{l \neq i}(s_l + \tilde{d}_l X)$ 严格用 $O(d_c)$ 前后缀对偶数递归算完，**零除零风险**，且在 $s_l = 0$ 时能把邻居的一阶力 $\tilde{d}_l$ 直接穿透校验 $m$ 传给 $i$！
  3. **精确解析自回声抵消**（利用恒等式 $(J_m \cdot f_m)_i \equiv 2\beta \Gamma_{m\to i} s_i$）：
     $$H_i^{\text{cav}} = \frac{d_i^{-\gamma_{\text{deg}}} (J_{\text{chk}} \cdot d)_i - \gamma_{\text{hvp,echo}}(t)\, \Gamma_i\, s_{\text{chk}, i}}{\sqrt{1 + c_{\text{pre}}\,\Gamma_i}}$$
     以零初始化残差步长 $\eta_{\text{hvp}}(t)$（初始 `0.0`，范围 `[-0.5, 1.5]`）并入本步唯一一次节点力：
     $$F_{\text{total}} = F_1 + \eta_{\text{hvp}}(t)\cdot \operatorname{clamp}(H^{\text{cav}}, -18, 18)$$
     再用 RMSProp + 动量一次性同步更新 `u`。
- **Step-0 零残差验证**：$\eta_{\text{hvp}}(0) = 0 \implies$ Step-0 与 V5（或 V5+即时QAM）完全等价！

### Arm **`H2` — Secant-TAP（破除 `1 - s^2 = 0` 饱和回声死锁）+ 软立方限幅势能（aSB/CIM 势阱）**
- **直接攻克 `task-557 / task-559` 证明的饱和死锁**：
  1. **有限步割线磁化率 $\chi_{\text{sec}, l} \in O(K)$**（零边态！）：
     保存上一拍的 $s_{\text{prev}, l}$ 与步位移 $\Delta u_{\text{prev}, l} = u_l^{(t)} - u_l^{(t-1)}$，定义节点有效割线磁化率：
     $$\chi_{\text{sec}, l}^{(t)} = \operatorname{clip}\!\left(\frac{|s_{\text{chk}, l}^{(t)} - s_{\text{prev}, l}|}{\beta_{\text{chk}}(t)|\Delta u_{\text{prev}, l}| + 0.05},\; 0.0,\; 1.0\right)$$
     以及历史包络 $\chi_{\text{ema}, l}^{(t)} = \rho_\chi \chi_{\text{ema}, l}^{(t-1)} + (1 - \rho_\chi)(1 - s_{\text{chk}, l}^2)$。
     在 `row_edges` 中将原来的 $b_l = (1 - s_l^2)\rho_{\text{sec}}(a_{m\to l})$ 升级为：
     $$b_l = \Big((1 - s_l^2) + w_{\text{sec}}(t)\,\chi_{\text{sec}, l} + w_{\text{ema}}(t)\,\chi_{\text{ema}, l}\Big)\cdot \tilde{\chi}_{\text{node}, l}^{\gamma_\chi(t)} \cdot \rho_{\text{sec}}(a_{m\to l})$$
     当弱位 $l$ 一拍跳到饱和（$1 - s_l^2 \approx 0.01$）时，$\chi_{\text{sec}, l}$ 仍保持 `~0.15–0.40`，**完整保留对饱和自回声的 Onsager 抵消**！同时加入二阶双滞后记忆 `tap = Gamma * (gamma_tap * s_prev + tap2 * s_bar)`。
  2. **aSB / CIM 立方势能恢复力 + 自旋坐标软压缩**（源自论文 #3/#4/#6 的 `-x_i^3` 势阱，防 `|u|` 冲上 85）：
     - 在节点力中加入零初始化的平滑立方恢复项：$-c_3(t)\cdot u_i \cdot \frac{u_i^2}{u_0^2 + u_i^2}$（`u_0 = 12.0`，`c_3` 初始 `0.0`，范围 `[0, 1.5]`；在大 `|u|` 处提供线性温和阻尼而不引发数值爆炸！）；
     - 同时允许训练一个平滑坐标限幅通道 $u_{\text{eff}} = u / \big(1 + (u / u_{\text{cap}}(t))^2\big)^{p_{\text{cap}}(t)/2}$（`p_cap` 初始 `0.0`，范围 `[0, 0.8]`，`u_cap = 20.0`），确保 Step-0 严格恒等于 `u`！

### Arm **`H3` — 精确信道噪声标定 `Z_fail` 门控 + 非均匀挫折横场（Paper #3 Sec. IV）+ 零残差对偶积分 + 尺度混合初态**
- **彻底修复 `A2 / A3` 的两大 Bug**：
  1. **精确信道噪声标定帧失败 Z-score `Z_fail(t)`**（纯单轨帧内计算，零轨间通信，100% 区分真失败帧与容易帧！）：
     对每个校验位 $p_m$，其先验信道错位概率由输入 LLR 精确给出：
     $$p_{e,m} = \sigma(-|L_{p_m}|) = \frac{1}{1 + e^{|L_{p_m}|}}$$
     帧内期望硬违约数 $\mu_e = \sum_m p_{e,m}$，标准差 $\sigma_e = \sqrt{\sum_m p_{e,m}(1 - p_{e,m}) + 1}$。
     每步由该轨自身冻结硬判决算出实测违约数 $U(t) = \sum_m f_m^{\text{hard}}(t)$（训练时用陡峭可微 $\tilde{f}_m = \frac{1 - \tanh(6 x_{p_m})\prod \tanh(6 x_j)}{2}$），得到**无量纲失败 Z 分数**：
     $$Z_{\text{fail}}(t) = \frac{U(t) - \mu_e}{\sigma_e}, \qquad g_{\text{fail}}(t) = \sigma\!\Big(2.0\,\big(Z_{\text{fail}}(t) - z_{\text{th}}\big)\Big)\cdot \text{env}(t)$$
     其中 $z_{\text{th}} = 2.5$（**已收敛真码字 $Z_{\text{fail}} \sim \mathcal{N}(0, 1)$ 几乎恒有 $g_{\text{fail}} \approx 0$；哪怕 20-bit 陷阱集帧也有 $Z_{\text{fail}} \approx +8\sim+25 \implies g_{\text{fail}} \approx 1$！**），$\text{env}(t)$ 在 $t < 8$ 为 0、$t \in [8, 38]$ 为 1、$t \in [38, 46]$ 线性回落至 0。
  2. **非均匀挫折条件化横场 / 钉扎场（Paper #3 `LQA` Sec. IV）**：
     把 V5 均匀横场升级为按节点相对挫折度 $\Delta\phi_i = \phi_i - \bar{\phi}_{\text{frame}}$ 区分的**干净位钉扎 + 受挫位量子融化**：
     $$F_{\text{tr}, i} = \Big(\eta_{\text{tr}}(t) + \eta_{\text{pin}}(t)\,\operatorname{relu}(-\Delta\phi_i) - \eta_{\text{melt,tr}}(t)\, g_{\text{fail}}(t)\,\operatorname{relu}(\Delta\phi_i)\Big)\cdot s_i \sqrt{1 - 0.99 s_i^2}$$
     （$\eta_{\text{pin}}, \eta_{\text{melt,tr}}$ 均零初始化！）
  3. **零残差、居中化的真对偶校验积分器 $z_m \in O(M)$**（修复 `A2` 爆炸 Bug）：
     $$z_m(t+1) = \operatorname{clip}\!\Big(\rho_z(t)\, z_m(t) + \eta_z(t)\,\big(f_m(t) - p_{e,m} - \tau_z(t)\big),\; -1.5,\; +2.0\Big)$$
     以**零初始化**增益 $c_z(t)$（初始 `0.0`，范围 `[0, 1.5]`）叠加到原 V5 `arg` 上（**保留** V5 的 `k_cac / k_nb`，绝不删骨架！），并由 `g_fail(t)` 调制通道解锁 `channel *= exp(-c_melt_ch(t) * g_fail(t) * relu(phi_i - mean_phi))` 与强失败帧逃逸踢动 `c_esc(t) * g_fail(t) * relu(phi_i) * rms * z_node`（均零初始化！）。
  4. **合规尺度混合初态（100% 细则 1 合规）**：每条轨迹独立从自身 PRNG 抽一个标量 $g_s \sim \text{Uniform}(0, 1)^2$（所有 6 轨完全同公式同分布！），用于把初态 `ni(0), hp(0), z_m(0)` 的扰动尺度按 `1 + c_mix * g_s` 自然拉开冷轨到热轨的覆盖范围（`c_mix` 零初始化，范围 `[0, 8]`）。

### Arm **`H4` — 净胜机制联合体 + 耗时估算**
- 仅合并在 10 点面板上相对 `V5_matched` 产生**严格净正增益**的臂（绝不混入负增益项！），训练同 4 个代表桶并在 10 点评测。
- 若 `H1` 或 `H2` 在 `P5/P6/P1` 表现突出，额外在 `timing` 阶段对胜出臂做 **CPU/GPU 单步倍率实测 + P10 `3888 rw9 B=500` 线上峰值外推**（目标 `< 65 s / 120 s`）。

---

## 4. 执行纪律与验收门槛

1. **分段断点执行**：`src/probe_t27.py --stage H1|H2|H3|H4|timing|report`，断点持久化至 `weights/task27_probe.json`，直接复用 `weights/task26_probe.json` 中的 `baselines`（核验 10 点配置与 `EVAL_SEED=26261203` 一致即可，不重跑 BP/V5 基线！）。每 stage 控制在 **5–9 分钟**内结束并落盘，避免长连接超时。
2. **强制 Step-0 检查**：每个臂启动训练前，在 `B=64` 上打印 `Step-0 max|u_arm - u_V5|`，确认严格零残差启动（`H1/H2/H3` 均 `< 1e-4`，若启用 `A1` 即时 QAM 则打印 Step-0 分数差确认无退化）。
3. **简洁实测报告 `weights/TASK27_PROBE_REPORT.md`**：
   - 10 点全表：`V5_v14`, `V5_matched`, `jBP50`, `djBP500`, `ML_upper`, `H1`, `H2`, `H3`, `H4`（含分数 / 错比特 / `>20b` 灾难帧 / `D`）。
   - 分区对比：高 SNR（P1–P4）、瀑布过渡（P5–P7）、深自旋玻璃（P8–P10）及各自对 `V5_v14` 与 `djBP500` 的差值。
   - **诊断指标**：打印 `H3` 的 `Z_fail` 在成功帧 vs 失败帧上的实际均值/分位数（验证门控真正分离了失败帧！）、`H1` 的 `eta_hvp` 曲线与 `H2` 的 `w_sec / c_3` 曲线。
   - **GO / NO-GO 门槛**：相对冻结 `V5_v14` 10 点均差 **`>= +1.5` 分/H**（且高 SNR P1–P4 灾难帧下降 `>= 40%` 或瀑布 P5–P7 均涨 `>= +2.0` 分/H，无显著单点退步，预计线上峰值 `< 65 s`）。**本阶段跑完即停并回报，由规划方验收后再签发 `DU-QAIA-V6`（`main_v15.rs`）96 桶全量训练。**

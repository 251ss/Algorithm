# Task 30 Phase 0: Qualitative-Leap QAIA Architecture Probe (`2.22M → 2.43M+`)

## 1. Context & Problem Diagnosis
Frozen `DU-QAIA-V6` (`submission/main_v15.rs`) scored **`2,217,780`** online (`+16,681` over `v14`, peak `59.2 s` / `15.2 MiB` on `#10`, confirming 1-core online execution with `~60 s` time headroom left under `120 s`). However, the compliant leaderboard target is **`2,432,251+`** (`+214,471` online points, roughly **`+2.2` to `+3.5` Eq. (8) pts/H** across the 12 subtasks). Incremental tweaks to `V6` will not cross this gap.

Our post-submission diagnostics exposed the exact causes of `V6`'s ceiling:
1. **Huge waterfall/girth chasm vs BP**: On low-4-cycle `R=1/2` codes, `v15` trails `jBP200` by **`+10.05` pts on `1944 rw8 6.8`** (`25.20 vs 35.25`), **`+5.80` on `648 rw8 7.5`**, **`+4.00` on `3888 rw8 6.2`**, **`+3.58` on `1296 rw8 6.8`**, and **`+3.5` on `1296/1944 rw7 6.2`**.
2. **Autopsy of `1944 rw8 6.8` catastrophic failure**: While damped `jBP50 (d=0.5)` smoothly dropped `129 → 96 → 78 → 66 → 53 → 13 → 0` errors in 40 steps, `v15` started at `221` errors, suffered a massive legacy **`t=20` spin-inversion pulse (`570/972` errors)**, stalled at `108` errors at `t=25`, and then **worsened (`108 → 128` errors)** as `|u|` exploded to `67.0` and `1 - s^2 → 0` killed both TAP and HVP.
3. **Self-echo baked into `s_chk` before `tanh` & blind global scalars**: `V6` feeds raw `u_i` (which includes self-echo from check `m`, equal to `50%` of the check field on `d=2` `R=3/4` codes!) into `tanh(beta_chk * x)`, uses one global `beta(t)/dt(t)/mu(t)/xi(t)/gamma_tap(t)` across all nodes regardless of frustration contrast or outlier status, and uses a single scale `beta_chk` that trades off `s^8` collapse (`rw=9`) against `1 - s^2` death.
4. **Multi-restart saturation**: Even `S=60` restarts of `V6` only gained `+0.1` to `+1.3` pts on hard `public37` cases, proving the bottleneck is the **50-step recurrence itself**, not trajectory count.

## 2. Hard Rules & Lean Engineering Constraints
- **4-Rule Compliance (100% strict)**:
  1. `S = 6` independent trajectories, identical update formula & hyperparameter table, zero cross-track exchange during the `50` steps (only initial state and per-step random draws differ).
  2. `T = 50` synchronous full-vector single-write steps on `u` (no Block-GS, no repeating the same formula twice within one step).
  3. Persistent cross-step state strictly limited to **$O(K)$ (or $O(N)$) variable-node state + $O(M)$ check-node state** — **ZERO $O(E)$ per-edge persistent state**, non-Bethe fixed point, **NO BP / Min-Sum / bit-flip** anywhere in the decoder or post-processing. (BP is used ONLY as a read-only synthetic benchmark column.)
  4. Post-processing (`Post1` ablation) must be strictly **one** non-iterative update after combining the 6 terminal trajectories, with zero BP / Min-Sum / bit-flip.
- **Lean Execution (IMPORTANT)**:
  - **NO** file-hash verification scaffolding, **NO** multi-suite smoke scripts, **NO** redundant step-by-step re-runs. Keep code concise, fast, and clean.
  - **DO NOT** touch `public37` / `publish*` or any protected files (`submission/main_v12..v15.rs`, `weights/params_v12..v15.json`, `PLAN.md`, `src/low_four.rs`). Phase 0 is **100% synthetic**.

## 3. Synthetic 8-Point Breakthrough Panel (`B = 500` frames/point, fixed `EVAL_SEED = 30261203`)
All graphs use exact regular degree profiles (`H = [P | I]`), built with `low_cycle` (using `candidates=8` for low-`c4` points `W1–W4, H1–H2`, and `candidates=1` or realistic `c4 ~ 180–220` for dense spin-glass points `G1–G2`). Evaluate frozen `V6 (v15)`, `jBP50 (d=0.5)`, `jBP200 (d=0.5)`, and `ML_upper` (exact 16-QAM likelihood oracle over truth + evaluated decoders) as reference baselines:

| Point | `(N, K, rw, SNR dB)` | Target Girth | Regime |
|---|---|---|---|
| `W1` | `1944, 972, rw8, 6.80` | low `c4` (`~0–4`) | Waterfall chasm (`v15` trails `jBP` by `~10` pts) |
| `W2` | `1296, 648, rw7, 6.20` | low `c4` (`~0–4`) | Waterfall `rw7` low-SNR |
| `W3` | `3888, 1944, rw8, 6.20` | low `c4` (`~0–4`) | Large-`N` waterfall (`#10` regime) |
| `W4` | `648, 324, rw8, 7.50` | low `c4` (`~0–4`) | High-SNR cliff (`BER → 0` potential) |
| `G1` | `648, 324, rw9, 6.80` | `c4 ~ 180–220` | Dense `(8,9)` spin glass (`#1` regime) |
| `G2` | `1296, 648, rw9, 6.80` | `c4 ~ 180–240` | Dense `(8,9)` spin glass (`#4` regime) |
| `H1` | `1296, 864, rw9, 9.10` | low `c4` (`~5–15`) | `R=2/3` waterfall (`#2/#5/#8/#11` regime) |
| `H2` | `1944, 1458, rw7, 10.60` | low `c4` (`~2–6`) | `R=3/4 d=2` (`#3/#6/#9/#12` regime) |

## 4. Three Paradigm-Shift Candidate Arms (All 100% Compliant, Zero `O(E)` State)

Train on **fresh synthetic mixed-girth graphs** (`TRAIN_SEED = 30261201`, `SELECT_SEED = 30261202`), sharing parameters across code lengths per regime (specifically train **3 regime models** per arm: **Regime 1 (`R=1/2 rw7/8`, trained on mixed `N ∈ {648, 1296}`, `rw ∈ {7, 8}`, `SNR ∈ [6.0, 7.6]`, tested zero-shot on `W1–W4`, including unseen `N=1944, 3888`!)**, **Regime 2 (`R=1/2 rw9`, trained on mixed `N ∈ {648, 1296}`, `rw=9`, `SNR ∈ [6.1, 7.6]`, tested on `G1–G2`)**, **Regime 3 (`R=2/3 & 3/4`, trained separately for `H1` [`1296/864 rw9`] and `H2` [`1944/1458 rw7`])**) — this directly tests **true cross-length generalization** and avoids per-bucket overfitting!

### Arm A: `HyperCavity-QAIA` (Cavity-Preconditioned Spin + Dual-Scale Parity + Stabilized Eq. (6) Neural Hyper-Controller + HVP)
Upgrades `V6` with four structural mechanisms (warm-started from `V6` at exact zero residual OR trained cleanly from smooth cold start — run **both `A_warm` and `A_cold`** on Regime 1 if fast, or pick the stronger one after quick check; prioritize eliminating the `t=20` inversion!):
1. **Node-Only $O(K)$ Cavity-Subtracted Check Spin (before `tanh`)**:
   $$x_i^{\text{chk}} = \beta_i^{\text{chk}} \Big(u_i + \eta_{\text{nag}} v_i - \frac{\gamma_{\text{cav},i}}{d_i}\, r_i^{\text{chk}}\Big) \Big/ \big(1 + \text{inv\_ucap} \cdot |x_i^{\text{raw}}|\big)$$
   where $r_i^{\text{chk}}$ is the node's own scalar accumulated check field (`chk_prev`, strictly $O(K)$). Directly removes `1/d_i` self-echo (`50%` on `d=2`, `14%` on `d=7`) *before* `tanh` saturation.
2. **Dual-Scale / Power-Normalized Parity Force + Non-Lagged Exact 16-QAM**:
   - In the single row scan, combine smooth log-barrier/FE force with a power-normalized check product $\operatorname{sign}(a)|a|^{q(t)}$ (`q(t) ∈ [0.35, 1.0]`) to eliminate `0.7^8` collapse on `rw=8, 9`.
   - Use extrinsic field `w_u * (u_i - L_i) + (1 - w_u) * chk_prev` for 16-QAM pair likelihood mixing, plus optional direct exact 2-body Ising coupling $J_j s_{2j+1}$ ($J_j = \frac{1}{4}(e_{00}-e_{01}-e_{10}+e_{11})$).
3. **Stabilized Eq. (6) Neural Hyper-Controller**:
   - **Check-MLP** (`7 → 12 → 4`, zero-init last layer, `tanh` bounded outputs `±0.6` log-scale): inputs `(P_m, e_m, tanh(0.2|L_par|), mean_chi, min_abs_s_or_prod_abs, phi_row, time)` → per-check `(lambda_m, alpha_m, w_fe_m, lam_hvp_m)`.
   - **Node-MLP** (`12 → 16 → 8`, zero-init last layer, `tanh` bounded outputs `±0.6` log-scale): inputs include **neighbor frustration contrast `phi_i - phi_nbr_i`** (where `phi_nbr_i` is mean `phi_row` of checks incident to `i` — exact outlier/trapping-set detector!), `(|u_i|, 1-s_i^2, |L_i|, L_i*s_i, check_i*s_i, L_i*tanh(check_i), phi_i, phi_i - phi_nbr_i, |v_i|, z_fail, time)` → per-node `(xi_i, gamma_tap_i, gamma_cav_i, c_ch_i, beta_i, eta_tr_i, dt_i, mu_i)`.
   - Stabilize with AdamW (`lr=1e-3`, `weight_decay=1e-4`), grad clip `2.0`, and soft-bounded outputs (fixing Task 28 `M2`'s `P7` blowup completely).
4. **Improved HVP + Diverse Check-Weight Bifurcation**:
   - Keep `V6`'s analytic 2nd-order dual-number HVP on the cavity-adjusted spin, with a higher curvature floor (`eps_hvp` up to `0.25`) so HVP remains active at `t = 25..49`.
   - Allow stronger per-trajectory initial check-weight diversity `e_m(0)` and a single per-trajectory random scalar `z_scale ~ Uniform[-1, 1]` drawn once from the trajectory's own PRNG at `t=0` (identical formula & table across all 6 tracks, strictly Rule 1 compliant) to break multi-track basin collapse (`D ≈ 1.2 → 3+`).

### Arm B: `VecQAIA` (Clean-Slate Multi-Channel Coupled-Oscillator QAIA, $C=4$ Node + $C_m=2$ Check State, Zero `t=20` Legacy)
A **clean-slate** QAIA dynamical system (no `V5/V6` warm-start!) testing whether escaping `V5`'s `t=20` inversion local optimum with a richer $O(K)+O(M)$ state space yields a much bigger leap:
- **Persistent state (strictly $O(K) + O(M)$, zero $O(E)$)**:
  - Per node $i$: 4-channel state $(u_i, v_i, w_i, z_i) \in \mathbb{R}^4$ (target spin $u_i$, momentum $v_i$, slow trend/echo tracker $w_i$, node-level CIM-CAC / oscillation tracker $z_i$).
  - Per check $m$: 2-channel state $(e_m^{\text{fast}}, e_m^{\text{slow}}) \in \mathbb{R}^2$ (fast CIM-CAC + slow Augmented-Lagrangian trapping-set integrator).
- **One synchronous step ($t = 0..49$, single write to $u_i$)**:
  1. Node encoder maps `(u_i, v_i, w_i, z_i, L_i, phi_i, t)` → **two distinct spin fields**: soft spin $s_i^{(0)} = \tanh(\beta_0 (u_i + \dots))$ and sharp/cavity spin $s_i^{(1)} = \tanh(\beta_1 (u_i - \gamma_{\text{cav}} w_i + \dots))$, plus tangent $\tau_i$.
  2. Single fused row scan computes three algebraically distinct forces (no repeated formula):
     - Soft parity free-energy / log-barrier force $F_i^{\text{soft}}$ + TAP susceptibility $\Gamma_i$ from $s^{(0)}$,
     - Sharp / dSB-like higher-order Ising force $F_i^{\text{sharp}} = \sum_{m \ni i} \lambda_m^{\text{sharp}} s_{\text{ch},m} \prod_{j \in m \setminus i} s_j^{(1)}$ from $s^{(1)}$ (zero `atanh`!),
     - Analytic 2nd-order dual-number HVP $F_i^{\text{hvp}}$ along $\tau_i$.
  3. Exact 16-QAM pair likelihood channel field $L_i^{\text{eff}}$ + direct 2-body coupling $J_j s_{2j+1}$.
  4. Compact shared gated-oscillator cell (width `16`, conditioned on `t` + local frustration contrast `phi_i - phi_nbr_i` + node noise) produces ONE synchronous update of `(u_i, v_i, w_i, z_i)` and updates `(e_m^{\text{fast}}, e_m^{\text{slow}})`.
- **Clean training (1,200–1,800 AdamW steps per regime)**:
  - Smooth multi-checkpoint supervision across `t ∈ {19, 29, 39, 46, 47, 48, 49}` (weights e.g. `0.03, 0.05, 0.08, 0.04, 0.06, 0.10, 0.64`) with Winner-of-6 log-BER loss (`tau = 0.015`) + OHFM hard-frame mining — prevents vanishing gradients AND forces smooth monotonic convergence from `t=1` to `t=50`!

### Arm C: `NSpin-QAIA` (Full $N$-Spin Un-Eliminated Exact 16-QAM Ising QAIA) + `Post1` (Rule-4 Single-Shot Ensemble Polish)
1. **`NSpin-QAIA`**: Test keeping all $N$ spins (`info + parity`) active with exact symmetric 2-body 16-QAM Ising coupling $-(2u_j s_{2j} + b s_{2j+1} + u_j s_{2j} s_{2j+1})$ + node-only cavity subtraction on **`H1 (R=2/3)`**, **`H2 (R=3/4)`**, and **`W1/G1 (R=1/2)`** to determine cleanly whether $N$-spin unlocks the high-rate `d=2, 3` ceiling (`#2,#3,#5,#6,#8,#9,#11,#12`).
2. **`Post1` (Rule-4 Single-Shot Polish Ablation)**: Evaluate **one** non-iterative synchronous update applied to the ensemble consensus $\bar{\mathbf{u}} = \sum_s w_s \mathbf{u}^{(s)}$ (using cross-track agreement weights + 1 exact 16-QAM + parity-check gradient/Newton step, then re-encode and add as 11th candidate) on top of frozen `V6` and the best arm(s).

## 5. Evaluation, X-Ray & GO Criteria
1. Benchmark all arms + baselines (`V6_v15`, `jBP50 (d=0.5)`, `jBP200 (d=0.5)`, `ML_upper`) on the 8-point panel (`B=500` frames/point).
2. Print a step-by-step X-ray (`t = 1, 10, 20, 30, 40, 50`: mean errors & `mean|u|`) on `W1 (1944 rw8 6.8)` failed frames to verify elimination of the `t=20` inversion and `|u|→67` freeze.
3. Measure relative per-step GPU & single-thread CPU/Python cost vs `V6` on `W3 (3888 rw8)` so we can project online `#10` runtime (`59.2 s × step_ratio`, must stay `< 95 s` vs `120 s` limit) and parameter footprint (`< 512 KiB`).
4. **Decision Threshold**:
   - **Breakthrough GO**: Mean gain across all 8 points **`≥ +2.0` pts/H vs `V6_v15`** (with `W1–W4` mean gain **`≥ +2.5` pts/H** and non-negative `G1–G2` and `H1–H2`), projected `#10` online time `< 95 s`.
   - If one mechanism inside Arm A/B/C shows a huge signal on a specific regime (e.g. `W1–W4` `+4` pts or `H1–H2` `+1.5` pts), report exact per-point deltas and clear diagnosis so we can immediately fuse the winning physics into `V7`.

## 6. Deliverables (Lean!)
- `src/probe_t30.py`: Single self-contained probe script.
- `weights/task30_probe.json`: Structured results (per-point scores, errors, catastrophic frames, `D`, X-ray, timing ratios, parameter counts).
- `weights/TASK30_PROBE_REPORT.md`: Concise summary table, X-ray, compliance check, and GO/NO-GO verdict.

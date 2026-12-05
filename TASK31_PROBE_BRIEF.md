# Task 31 Phase 0 Brief — Qualitative-Leap QAIA Architecture Probe (`2.22M -> 2.40M+`)

## 1. Objective & Hard Strategic Context

- **Current best online**: `main_v15.rs` (`DU-QAIA-V6`, compliant) = **`2,217,780`** (`12/12` Accepted, peak `59.2 s` on `#10`, `15.2 MiB`, `413.3 KiB`).
- **Target**: Qualitative leap toward **`2,400,000+`** (post-audit compliant `#1` is `2,432,251`; pre-audit BP cheaters scored `2,438,890 ~ 2,517,863`).
- **Key forensic findings from `v15` online + Task 28/30 diagnostics**:
  1. **Why Task 30 failed (`-7.0` to `-8.7` pts/H)**: All 3 Task 30 arms dropped `2*atanh`, dropped `dual_excluding` TAP, squashed `u` with `drive.tanh()` and `u.clamp(-5, 5)`, used 6-knot schedules and `batch=4`, and skipped `V6` warm-start. **NEVER repeat those crippling simplifications.**
  2. **Why `V6` (`v15`) plateaued**:
     - **Dead gradients on wrong spins**: `V6` trains with `sigmoid(-4 * signed)` + `sigmoid(-1.5 * signed)` while terminal `|u| = 20..80`, so wrong spins have literally zero FP32 gradient (`exp(-120) = 0`), causing `36/96` buckets to fall back to `step_0` and `eta_hvp`, `inv_ucap`, `w_fe` to stay near `0`.
     - **Backtracking & dying HVP**: `V6`'s `hvp()` includes check `m`'s own force `f_{m->j}` (echoing check `m` back onto itself) and multiplies by `(1 - s_chk^2 + eps_hvp)` which vanishes once `|x_chk| > 2`.
     - **Collapsed 6-trajectory diversity (`D = 1.07..1.12` on `W1/W4`)**: All 6 trajectories follow the same `t=19` 50–73% global bit-inversion bounce and land in the exact same wrong basin on hard frames.
     - **`V6 + M2_stable` has NEVER been tested**: In Task 28, `M2` (Eq. (6) Check-MLP + Node-MLP) ALONE (without HVP!) beat `V5` by `+2.63` on `P2`, `+1.89` on `P6`, `+2.38` on `C2`, `+0.68` on `C1` (beating `djBP500` on `C1/C2`), failing ONLY `P7` due to unbounded `exp(1.2*o)` with `lr=3e-3`.
     - **Full-strength `N`-spin `V6` has NEVER been tested**: Even crippled in Task 30, `N`-spin beat `K`-spin on 8/8 points and ran `1.82×` faster.
     - **Verified in a 50-step micro-check**: Adding `NB-HVP + PreCav + Div + scale-normalized hybrid loss` on `V6` already jumped `W1` from `30.19` (`465` err) to `30.67` (`417` err) in just 50 updates!
     - **`eliminate()` bug on irregular-column `H=[P|I]`**: Current `eliminate()` checks `single.len() != 1` over ALL columns `0..N`, so if ANY info bit has `col_deg == 1`, it aborts systematic elimination and loses `2.9–6.6` pts on `R=1/2`. Fix: recognize `H[:, K:] == I_M` (or prefer degree-1 columns in `K..N`).

## 2. Strict Compliance Contract (NON-NEGOTIABLE — Rules 1–4)

Every candidate arm MUST strictly satisfy ALL 4 competition rules:
1. **Rule 1 (`S <= 6` independent trajectories)**: Exactly 6 trajectories per frame using the EXACT same update formulas and hyperparameter table; ZERO cross-track data exchange during the 50 steps. Only each trajectory's initial state and per-step random draws from its own PRNG differ.
2. **Rule 2 (`T <= 50` synchronous steps)**: Exactly 50 synchronous full-vector updates of the target spin vector `u` (1 write per variable per step). No repeating the same update formula twice inside one step; no block Gauss-Seidel.
3. **Rule 3 (Strict QAIA, Non-BP)**: Persistent dynamic state is strictly $O(K)/O(N)$ node-level and $O(M)$ check-level. **ZERO $O(E)$ per-edge persistent state.** No division-trick BP (`Q_m / s_j` cavity reconstruction), no Bethe fixed point, no BP/Min-Sum/bit-flip anywhere (BP is benchmark-only).
4. **Rule 4 (Non-iterative Post-Processing)**: Readout may combine the 6 terminal trajectories freely and perform at most one non-iterative update (no iterative refinement, no BP/Min-Sum/bit-flip).
5. **Data Hygiene & Protected Files**:
   - **STRICTLY SYNTHETIC ONLY.** NEVER read, train on, tune on, or evaluate on `publish*` / `public37`.
   - **DO NOT MODIFY** `submission/main_v12..v15.rs`, `weights/params_v12..v15.json`, `PLAN.md`, `src/low_four.rs`, or `publish*`.
6. **ZERO BLOAT (Explicit User Directive)**:
   - **DO NOT** write file-hash verifiers, multi-suite smoke scripts, or redundant per-step verification reruns. Keep code and outputs lean, fast, and directly focused on the breakthrough comparison.

## 3. Benchmark Panel & Reuse of Frozen Baselines

- **Primary 8-point breakthrough panel (`B=500`, `EVAL_SEED=30261203`)**: Exact same 8 points (`W1–W4, G1–G2, H1–H2`) as `src/probe_t30.py` and `weights/task30_probe.json`:
  - `W1`: `1944/972 rw8 6.8 c4=0` (`V6=30.19, jBP50=31.92, jBP200=35.13, ML=35.28`)
  - `W2`: `1296/648 rw7 6.2 c4=1` (`V6=21.19, jBP50=22.88, jBP200=24.13, ML=27.85`)
  - `W3`: `3888/1944 rw8 6.2 c4=0` (`V6=18.06, jBP50=19.89, jBP200=21.22, ML=31.98`)
  - `W4`: `648/324 rw8 7.5 c4=4` (`V6=34.69, jBP50=38.48, jBP200=38.48, ML=38.48`)
  - `G1`: `648/324 rw9 6.8 c4=180` (`V6=16.32, jBP50=15.84, jBP200=16.16, ML=39.08`)
  - `G2`: `1296/648 rw9 6.8 c4=180` (`V6=17.46, jBP50=18.03, jBP200=19.35, ML=39.92`)
  - `H1`: `1296/864 rw9 9.1 c4=5` (`V6=25.10, jBP50=26.92, jBP200=27.36, ML=29.15`)
  - `H2`: `1944/1458 rw7 10.6 c4=2` (`V6=19.06, jBP50=19.24, jBP200=19.24, ML=20.17`)
- **Reuse frozen baselines directly from `weights/task30_probe.json`** (do NOT waste GPU time recomputing `V6`, `jBP50`, `jBP200`, `ML_upper`; just verify exact 1-point parity on `W1` for `V6` at step 0!).
- **Training regimes (4 fits per arm, matching Task 30 structure, ZERO leakage from `EVAL_SEED=30261203`)**:
  - `fit_W` (evaluates `W1, W2, W3, W4` — note `W1 (1944)` and `W3 (3888)` test length generalization from `N=648, 1296`!): train on mixed `N ∈ {648, 1296}`, `R=1/2`, `rw ∈ {7, 8}`, `SNR ∈ [5.9, 7.6]`, mixed `c4 ∈ [0..4]` (low-cycle) AND `c4 ∈ [30..80]` (moderate) so it generalizes cleanly across `W1–W4`.
  - `fit_G` (evaluates `G1, G2`): train on `N ∈ {648, 1296}`, `R=1/2`, `rw=9`, `SNR ∈ [6.3, 7.3]`, mixed `c4 ∈ [120..240]` (matching high-cycle spin-glass topology).
  - `fit_H1` (evaluates `H1`): train on `N=1296, R=2/3, rw=9, SNR ∈ [8.6, 9.6]`, mixed low/moderate `c4`.
  - `fit_H2` (evaluates `H2`): train on `N=1944, R=3/4, rw=7, SNR ∈ [10.1, 11.1]`, mixed low/moderate `c4`.
  - Use `TRAIN_SEED = 31261201`, `SELECT_SEED = 31261202` (completely disjoint from `EVAL_SEED = 30261203`).

## 4. Shared Fixed Training Engine (Mandatory for ALL 4 Arms)

1. **Scale-Normalized Hybrid Loss (fixes `V6`'s dead-gradient `|u|=80` bug)**:
   - Supervise 6 checkpoints `t ∈ (24, 34, 42, 46, 48, 49)` with weights `(0.03, 0.04, 0.06, 0.09, 0.13, 0.65)`.
   - For each checkpoint `u` (`[B, S, K]`):
     - `m = u * (1.0 - 2.0 * truth[:, None])`
     - `s_norm = u.abs().mean(dim=-1, keepdim=True).detach().clamp_min(1.0)`
     - `ber_soft = (0.45 * torch.sigmoid(-4.0 * m) + 0.55 * F.softplus(-3.0 * m / s_norm) / math.log(2.0)).mean(-1)`
     - Smooth best-of-6 winner: `w_best = tau * (math.log(6.0) - torch.logsumexp(-ber_soft / tau, dim=1))` with `tau = 0.018`.
   - Total loss: `log(1e-4 + sum_t wt_t * (w_best_t * valid).sum() / valid.sum().clamp_min(1.0))`.
2. **Batch, OHFM, Optimizer, & Speed**:
   - Use **CUDA Graph** capture (or `torch.compile` if faster; CUDA Graph is already proven fast in `task29.py`!) for both mining and AdamW steps so each `1,200`-update fit completes in `~1–2 min` on RTX 5080!
   - `batch = 16` (`12` for `H2` if VRAM-tight), `pool_size = 256`, OHFM refresh every `8` updates (`positive exact-ML-gap` failures + low-margin correct fill, identical to `task25.mining`).
   - `AdamW`, `weight_decay = 1e-4`, `grad_clip = 2.0`, cosine LR decay (`lr` specified per arm below).
   - Select checkpoint (`400 / 800 / 1200`, plus `1600` for cold-start arms) on disjoint `SELECT_SEED = 31261202` synthetic validation graphs (`B=250` each) using exact Eq. (8) score!

## 5. Four High-Ceiling Candidate Arms (ALL Keep Full `2*atanh` + `dual_excluding` TAP + Unconstrained `u`!)

### Arm 1: `V7A` — `V6` + `NB-HVP` + `PreCav` + Zero-Lag QAM + Trajectory `Div` (Warm-Started)
- **Exact zero-residual warm-start from frozen `V6` (`params_v15.json`)** (`step_0 == V6`; verify `0.0000` delta on `W1` at step 0!).
  - Warm-start bucket per regime: `fit_W` from `(1296, 648, 'rw8', 'mid')`, `fit_G` from `(1296, 648, 'rw9', 'mid')`, `fit_H1` from `(1296, 864, 'rw9', 'low')`, `fit_H2` from `(1944, 1458, 'rw7', 'low')`.
- **Full 50-step per-step schedules** (NO 6-knot compression!).
- **Four targeted physics additions (all zero-residual at init)**:
  1. **Non-Backtracking Generalized-Susceptibility HVP (`NB-HVP`)**:
     - `node_scale = (ds[t] / pre) * (1.0 - kappa * s2) * (1.0 + g['k_sfc'])`
     - `dir_row = gather(direction) - g['gamma_nb'] * g['c_f'] * gather(node_scale) * f` (`gamma_nb ∈ [0, 1.5]`, init `0`)
     - `chi_hvp = (1.0 - chk.square()).clamp_min(1e-6).pow(g['p_hvp']) + g['eps_hvp']` (`p_hvp ∈ [0.15, 1.5]`, init `1`; widen `eps_hvp` upper bound to `0.50` and `inv_ucap` upper bound to `0.60`!)
     - `tan_row = gather(beta * rchk[t] * chi_hvp / cap.square()) * (dir_row / 8.0).tanh() * 8.0`
     - `coeff = dual_excluding(sr, tan_row)` (still strictly 1st-order analytic HVP — NO second `atanh`!).
  2. **Pre-Tanh Node-Only Cavity (`PreCav`)**:
     - `x_chk = rchk[t] * beta * (x_base - g['gamma_cav'] * prev * inv_d)` (`gamma_cav ∈ [-1.5, 1.5]`, init `0`).
     - Pure node scalar shared across all checks incident to `i` (strictly non-Bethe, zero `O(E)` state).
  3. **Zero-Lag 16-QAM Extrinsic Blend**:
     - `h_info = (g['c_ext_qam'] * prev + g['c_ext_u'] * (u - g['c_ch'] * cscale * li)).clamp(-18, 18)` (`c_ext_u ∈ [-0.5, 1.5]`, init `0`).
  4. **Rule-1 Independent Trajectory-Scale Diversity (`Div`)**:
     - At `t = 0`, each trajectory draws 3 i.i.d. bounded Irwin-Hall scalars `(z_b0, z_l0, z_dt0)` from its own PRNG stream, forming initial per-track factors:
       - `bscale = exp(beta_snr * delta + sig_b0 * z_b0)`
       - `lscale = exp(lam_snr * delta + sig_l0 * z_l0)`
       - `dtscale = exp(sig_dt0 * z_dt0)`
       with `sig_b0, sig_l0, sig_dt0 ∈ [0, 0.35]`, init `0` (exact `V6` at step 0; identical formula & table across all 6 tracks!).
- **Training**: `1,200` AdamW updates; `lr = 2e-3` on inherited V6 params, `4e-3` on V6 `added` & new `V7A` params.

### Arm 2: `V7B` — `V7A` + `M2_stable` (Eq. (6) Stabilized Check-MLP & Node-MLP + Trapping-Set Memory)
- **Exact zero-residual superclass of `V7A`** (zero-init output layers `W2 = 0, b2 = 0`, warm-started from frozen `V6`, verify `step_0 == V6`!).
- **Two extra $O(M)/O(K)$ chronic-frustration memory states** (zero $O(E)$ state!):
  - Check chronic excess frustration `z_m` (`O(M)`): `z_m = rho_z * z_m + (1 - rho_z) * (f_m - p_e_m)`, where `p_e_m = sigmoid(-|lt_par|)` is expected parity error prob (`rho_z ∈ [0.5, 0.98]`, init `0.90`).
  - Node CIM-CAC cumulative frustration `a_i` (`O(K)`): `a_i = rho_a * a_i + (1 - rho_a) * phi_i` (`rho_a ∈ [0.5, 0.98]`, init `0.90`).
- **Stabilized Check-MLP (`7 -> 10 -> 3`, `tanh` hidden & output, `W2 = b2 = 0` at init)**:
  - Inputs: `(parity, (em - 1.0).clamp(-3, 3), z_m.clamp(-2, 2), (0.2 * lt_par.abs()).tanh(), (1.0 - sr.square()).mean(-1), phi_row, time_coord)` where `time_coord = 2*t/49 - 1`.
  - Strictly bounded modulations (prevents Task 28 `P7` blowup!):
    - `lam = lam * (0.55 * o_lam).exp()` (`[0.577, 1.733]`)
    - `asym = 1.0 + 0.35 * o_fe * parity` (`f = f / asym[..., None]`)
    - `alpha = (alpha + 0.08 * (1.0 - alpha) * o_alpha).clamp(0.5, 0.99998)`
- **Stabilized Node-MLP (`12 -> 16 -> 7`, `tanh` hidden & output, `W2 = b2 = 0` at init)**:
  - Compute trajectory-local `z_fail = (sum_m 0.5*(1 - gate_par * prod_signs) - mean_e) / std_e` (exact Task 28 formula; 100% trajectory-local, zero cross-track exchange!) and `z_phi = ((phi - mean(phi)) / (std(phi) + 0.05)).clamp(-4, 4) * 0.25`.
  - Inputs: `((0.12*u.abs()).tanh(), 1 - s2, (0.20*lt_info.abs()).tanh(), (0.20*lt_info*u.tanh()).tanh(), (0.15*ceff*u.tanh()).tanh(), (0.15*lt_info*ceff.tanh()).tanh(), phi, z_phi, a_i, (0.25*v.abs()).tanh(), (0.30*z_fail).tanh().expand_as(u), time_coord)`.
  - Strictly bounded modulations:
    - `tap = tap * (0.55 * o_tap).exp()`
    - `check = check * (0.55 * o_xi).exp()`
    - `channel = channel * (0.55 * o_ch).exp()`
    - `eta_hvp_node = g['eta_hvp'] * (0.55 * o_hvp).exp()`
    - `transverse = g['eta_tr'] + 0.8 * o_tr`
    - `dt_node = g['dt'] * dtscale * (0.50 * o_dt).exp()`
    - `mu_node`: exact zero-residual logit shift `odds_shift = (0.8 * o_mu).expm1(); mu_node = mu + mu*(1-mu)*odds_shift/(1 + mu*odds_shift)`.
- **Training**: `1,200` AdamW updates; `lr = 1.5e-3` on MLPs, `2e-3` on V6 curves, `3e-3` on new scalar/curve residuals; `weight_decay = 1e-4`, `grad_clip = 2.0`.

### Arm 3: `V7C` — Clean-Slate Inversion-Free `V7B + dSB Hard-Spin Tunneling Force` (Cold-Start)
- **Purpose**: Test whether breaking completely out of `V5/V6`'s `t = 19` 73%-bit-inversion local optimum + adding canonical Eq. (4) `dSB` hard-spin tunneling unlocks a much higher basin on BOTH `W1–W4` and `G1–G2`!
- **Architecture**: Full `V7B` recurrence (full `2*atanh`, `dual_excluding` TAP, `NB-HVP`, `PreCav`, `Div`, `M2_stable`) **PLUS** a distinct learnable `dSB` sharp-spin HUBO tunneling force:
  - `s_hard = (g['beta_hard'] * x_chk).clamp(-12, 12).tanh()` (`beta_hard ∈ [1.5, 8.0]`, init `3.0`).
  - `f_dsb = (g['lam_dsb'] * lam * sch)[..., None] * exclusive(gather(s_hard, 1.0))` (`lam_dsb ∈ [0, 1.5]`, init `0.10`).
  - Added to `f` inside the same synchronous check-force scatter (distinct multilinear HUBO gradient — NO second `atanh`!).
- **Smooth Physically-Calibrated Cold Start (NO `V5` weights!)**:
  - `beta`: `linspace(0.25, 0.70, 50)`, `delta_chk`: `0.0` (so `beta*rchk ≈ 0.50`, exact LLR scale!),
  - `lambda0`: `linspace(0.85, 1.00, 50)`, `c_ch`: `1.0`, `gamma_tap`: `linspace(0.35, 0.55, 50)`,
  - `eta_hvp`: `linspace(0.15, 0.30, 50)`, `gamma_nb`: `0.75`, `inv_ucap`: `0.06`, `w_fe`: `0.10`,
  - `mu`: `linspace(0.65, 0.55, 50)`, `dt`: `linspace(0.25, 0.22, 50)`, `q_qam`: `linspace(0.35, 0.92, 50)`,
  - `sigma_u0 = 0.45`, `sigma_em0 = 0.35`, `sig_b0 = 0.08`, `sig_l0 = 0.08`, `sig_dt0 = 0.05`.
- **Two-Stage Cold-Start Training (`1,600` updates total)**:
  - Stage 1 (`400` updates): smooth intermediate supervision `t ∈ (14, 24, 34, 42, 47, 49)` with weights `(0.06, 0.08, 0.10, 0.12, 0.14, 0.50)`, `lr = 4e-3` (`2e-3` on MLPs), keeping trajectories smooth and monotone.
  - Stage 2 (`1,200` updates): full OHFM sharpening with standard checkpoints `(24, 34, 42, 46, 48, 49)`, cosine `lr = 3e-3 -> 1.5e-4` (`1.5e-3 -> 1e-4` on MLPs).

### Arm 4: `V7D` — Full-Strength `N`-Spin `V7` (Explicit Parity Spins + Exact 2-Body 16-QAM `(2u, b, u)` + `NB-HVP` + `M2_stable`)
- **Purpose**: Test full-strength `N`-spin (the ONLY arm in Task 30 that beat `K`-spin on 8/8 points and ran `1.82×` faster!) WITHOUT any of Task 30's crippling shortcuts!
- **Architecture**:
  - Full `N` continuous spins `u, v, avg, ef, g2, prev, phi_prev, ni, a_i` (`0..N-1`, both info AND parity!).
  - Full check rows of length `rw` (all `N` bits directly; `a_scale = alpha`, NO separate `sch`!).
  - Full `2*atanh` + `dual_excluding` TAP + `NB-HVP` + `PreCav` + `Div` + stabilized `Check-MLP (6->10->3)` & `Node-MLP (12->16->7)`!
  - **Exact 16-QAM coupling (both exact 2-body Ising AND exact marginal `logaddexp`)**:
    - Exact 2-body pair Ising field from `ell = [3u_j+b_j, u_j-b_j, -3u_j+b_j, -u_j-b_j]`:
      `u_j = 0.25 * (l0 - l2 + l1 - l3) / ...` (or directly `u_j = 0.25*(l0 - l2) - 0.125*(l0 - l1 - l2 + l3)`? Exact: `l0 - l2 = 6 u_j`, `l1 - l3 = 2 u_j` -> `u_j = (l0 - l2) / 6.0`, `b_j = 0.25 * (l0 - l1 + l2 - l3)`! Verify `2u+b+u = 3u+b = l0`, `2u-b-u = u-b = l1`, `-2u+b-u = -3u+b = l2`, `-2u-b+u = -u-b = l3`!).
    - Blend exact marginal `logaddexp` (using zero-lag extrinsic `ext = c_ext_prev * prev + c_ext_u * (u - c_ch * L)`) with direct 2-body Ising pair force `w_pair * (u_j * s_{partner})`!
  - **Readout**: Re-encode the `6+4` info-bit candidates (`u[..., :K]`) systematically through `P` AND also include the `6` raw `N`-bit candidates (penalized by `200 * U` if any parity fails) — select minimum exact 16-QAM pair energy!
- **Training**: Same 2-stage smooth cold start (`400 + 1,200 = 1,600` updates) with loss computed on the `K` information bits (`0..K-1`, plus a small `0.15` auxiliary weight on parity bits `K..N-1` during Stage 1 only so parity spins calibrate cleanly!).

## 6. Bonus Non-Iterative Readout Check (`Readout+`, Rule-4 Compliant) & `eliminate()` Check

1. **`Readout+` ablation (zero extra training, 5 seconds)**:
   On frozen `V6` AND on the best Task 31 arm, compare standard 10-candidate readout vs 14-candidate non-iterative readout adding:
   - `w50 * (u / rms(u))` (scale-normalized weighted consensus),
   - `w100 * tanh(0.5 * u)` (sharper Boltzmann consensus),
   - `w50 * sign(u)` (energy-weighted vote),
   - `0.5 * (u_best1 / rms1 + u_best2 / rms2)` (normalized midpoint of top-2 distinct trajectories).
2. **`eliminate()` bugfix verification (10 seconds)**:
   Show on 2 synthetic irregular-column `rw=7` systematic matrices (`1944/972 6.0 dB`, `1296/864 9.0 dB`, `B=200`) that checking `H[:, K:] == I_M` (instead of aborting on any `d_info == 1` column) fixes the systematic fallback cleanly.

## 7. Diagnostics, Timing & Clear GO / NO-GO Gate

1. **Required Metrics**:
   - Full 8-point table (`W1–W4, G1–G2, H1–H2`): Eq. (8) scores, deltas vs frozen `V6`, deltas vs `jBP50` & `jBP200`, total info errors, catastrophic frames (`>20` errors), and mean distinct terminal trajectories `D`.
   - `W1` X-ray trace (`t = 1, 10, 20, 30, 40, 50`: mean info errors and mean `|u|`) on the same 128 V6-failed frames (or full `W1`) to verify whether `t=19` inversion is cured and `|u|` stays well-behaved!
   - `W3` runtime (`GPU ms/step`, `CPU 1-thread ms/step` vs `V6`, projected `#10` online wall seconds) + exact parameter count & 96-bucket KiB projection (quantized curves + FP16 MLP weights).
2. **Preregistered GO Gate (for advancing to full `V7` / `main_v16.rs`)**:
   - **Breakthrough GO**: Overall 8-point mean gain over frozen `V6` **`>= +1.80` pts/H** (OR `W1–W4` mean **`>= +2.20` pts/H** AND `G1–G2` mean **`>= +1.00` pts/H**), with `min(delta on G1, G2, H1, H2) >= -0.25` pts/H, projected `#10` 1-thread online wall time `< 95 s` (remembering Rust AVX2 MLP overhead is much smaller than Python eager MLP — also report theoretical FLOP ratio vs `V6`!), and projected 96-bucket binary `< 480 KiB`.
   - **Strong Upgrade GO**: Overall 8-point mean gain **`>= +1.00` pts/H**, all 3 groups (`W`, `G`, `H`) positive, projected `#10 < 90 s`, size `< 480 KiB`.
   - Otherwise **NO-GO** with clean diagnostic breakdown of which mechanism drove the largest gain.

## 8. Deliverables (Lean, Zero Bloat)

1. `src/probe_t31.py` — clean, self-contained, resumable stage-by-stage script (`--stage V7A|V7B|V7C|V7D|readout|timing|report|all`).
2. `weights/task31_probe.json` — full metrics, deltas, error/catastrophic/diversity counts, `W1` X-ray, `Readout+` ablation, timing & size projections.
3. `weights/TASK31_PROBE_REPORT.md` — concise, data-rich acceptance & diagnosis report with exact GO/NO-GO verdict.

# Task 32 Phase 0 Brief — Multi-Mode Vector-Spin QAIA (`MM-QAIA`) + Power-Saturated Product + Static 4-Cycle Topology (`2.22M -> 2.40M+`)

## 1. Strategic Context & Why Task 32 Is a Structural Paradigm Leap

- **Current online best**: `main_v15.rs` (`DU-QAIA-V6`) = **`2,217,780`** (`12/12` Accepted, peak `59.2 s` on `#10`, `15.2 MiB`, `413.3 KiB`).
- **Target**: Break **`2,400,000+`** (post-audit compliant `#1` is `2,432,251`; `jBP200` on our 8-point panel sits `+2.37` pts/H above `V6`, `ML_upper` sits `+9.98` pts/H above `V6`).
- **What Task 31 definitively settled**:
  1. `N`-Spin (`V7D`: `-3.92` pts/H), `Readout+` (`+0.0002`), and random schedule-jitter diversity (`sb/sl/sdt`) are dead ends. **`K`-spin (exact systematic parity elimination + fixed `eliminate()`) is strictly superior.**
  2. `M2_stable` (`V7B`: `+0.61` pts/H, hitting exact `ML = 38.48` on `W4` with `+3.79` and 0 catastrophic frames) and cold-start + `dSB` (`V7C`: `+0.98` across all 7 non-W3 points, `+1.20` on `H1`, `+1.02` on `G2` beating `jBP50`, `+0.83` on `W1`) proved that **adaptive Eq. (6) node/check dynamics + inversion-free trajectories** drive real gains.
  3. **Why 1D scalar `V6 / V7B / V7C` STILL hit a `~+0.6..+1.0` pts/H wall**:
     - **7-Body Product Collapse**: For `rw = 8, 9`, multiplying 6–8 soft spins `s_j ≈ 0.65` collapses `prod_{j!=i} s_j ≈ 0.03–0.05` (`20–35×` attenuation), blinding checks until `|u|` explodes.
     - **1D Scalar Bottleneck on Frustrated Spin Glasses (`G1/G2`, `W1–W3`)**: Every check sends only ONE scalar `f_{m->i}` to node `i` and reads only ONE scalar `phi_prev` back; nodes cannot coordinate multi-spin barrier-crossing cluster flips or propagate 4-cycle/trapping-set signatures across the Tanner graph.
     - **Zero Static 4-Cycle Awareness**: `V6/V7` gives toxic `c4 = 12` checks the exact same coupling as clean `c4 = 0` checks.
     - **Unfair `W3` Handicap & Stage-Shock in Task 31**: `fit_W` never saw `N=3888` (unlike `V6`'s native `3888` bucket), and cold-start `V7C_W` crashed from `20.36 -> 19.30` at step 400 due to an abrupt Stage-1->Stage-2 loss jump.

## 2. Strict Compliance Contract (Rules 1–4, Non-Negotiable)

1. **Rule 1 (`S = 6` independent trajectories)**: Identical update formulas and parameter tables across all 6 trajectories; ZERO cross-track data exchange during the 50 steps. Only each trajectory's independent initial random draws and per-step PRNG noise differ.
2. **Rule 2 (`T = 50` synchronous steps)**: Exactly 50 synchronous full-vector updates of target spins `u` (and auxiliary node/check oscillator states), 1 write per variable per step. No repeating the same formula twice inside one step; no block Gauss-Seidel.
3. **Rule 3 (Strict QAIA, Non-BP)**:
   - Persistent dynamic state is **STRICTLY per-node (`O(K)`) and per-check (`O(M)`)**: `u_i, v_i, s_bar_i, e_f_i, g2_i, prev_i, phi_i, ni_i, a_i`, **transverse oscillator vector `q_i ∈ R^D`**, and check states `e_m, hp_m, z_m`, **check oscillator vector `c_m ∈ R^{D_c}`**.
   - **ZERO `O(E)` per-edge persistent state.** Every row/edge tensor is strictly ephemeral within one step.
   - Force on `u_i` is strictly a function of node/check states (canonical higher-order Ising + power-saturated spin product + TAP + Eq. (6) adaptive parameters + transverse oscillator coupling). Fixed point is **strictly non-Bethe**; ZERO BP, Min-Sum, or bit-flip anywhere.
4. **Rule 4 (Non-iterative Readout)**: Standard 10-candidate systematic re-encoding readout with exact 16-QAM pair likelihood (plus fixed identity-tail `eliminate()`).
5. **Data Hygiene & Zero Bloat**:
   - **STRICTLY SYNTHETIC ONLY.** NEVER read, train on, or evaluate `publish*` / `public37`.
   - **DO NOT MODIFY** `submission/main_v12..v15.rs`, `weights/params_v12..v15.json`, `PLAN.md`, `src/low_four.rs`, or `publish*`.
   - **ZERO BLOAT**: NO file-hash checks, NO multi-suite smoke scripts, NO redundant reruns.

## 3. Core Mathematical Innovations in `MM-QAIA`

All 3 arms operate on `K`-spin (`H = [P | I]` exact parity elimination) and include these 4 unified physics mechanisms:

### 3.1 Power-Saturated Spin Product (Cures 7-Body Product Collapse)
Inside `row_edges()`, after computing `a = (a_scale[..., None] * exclusive(sr)).clamp(-0.99999, 0.99999)`:
$$\tilde{a}_{m \setminus i} = \frac{a_{m \setminus i}}{\big(a_{m \setminus i}^2 + 10^{-7}\big)^{(1 - \gamma_{a,m})/2}} \cdot \text{clamp}(-0.99999, 0.99999)$$
where $\gamma_{a,m} = \operatorname{clip}\!\big(\gamma_a(t)\,\exp(0.35\, o_{\gamma,m}),\; 0.30,\; 1.15\big)$ (at $\gamma_{a,m} = 1$, exact `V6` `a` — literally Rule 3's *"非线性（如自旋乘积的饱和函数）"*!).
Use $\tilde{a}_{m \setminus i}$ inside `at = 2 * atanh(a_tilde)` and `fe = 2 * a_tilde / (1 + parity).clamp_min(eps_fe)`. Keep `denom = 1 - a_tilde^2` and `rho = |2*atanh(a_tilde)/a_tilde|` consistent with $\tilde{a}$.

### 3.2 Static 4-Cycle Topology Conditioning (`< 0.5 ms` once at startup, ZERO dynamic `O(E)` state)
From static binary matrix $P \in \{0, 1\}^{M \times K}$, compute `O = P @ P.T` (diagonal zeroed):
- Exact 4-cycles per check $m$: `c4_check[m] = sum_{m' != m} O[m, m'] * (O[m, m'] - 1) / 2`, normalized `lc4_m = log1p(c4_check[m]) / 3.0`.
- Exact 4-cycles per info node $i$: for each edge $(m, i)$, sum `O[m, m'] - 1` over `m' != m` containing `i` (equivalently `c4_node[i] = 0.5 * sum_{m, m' ni i, m != m'} (O[m, m'] - 1)`), normalized `lc4_i = log1p(c4_node[i]) / 4.0`.
- Static schedule modulation (zero-residual when `gamma_c4 = 0, gamma_tap_c4 = 0`):
  - `lrow = lambda0 * exp(eta_rw * (weights - 7) - gamma_c4 * lc4_m)` (`gamma_c4 ∈ [-1.0, 1.5]`)
  - `dts  = exp(-gamma_tap_deg * log_d + gamma_tap_c4 * lc4_i)` (`gamma_tap_c4 ∈ [-1.0, 1.5]`)
- Also feed `lc4_m` into `CheckEnc` and `(lc4_i, log_d / 2.0)` into `NodeEnc`!

### 3.3 Coupled Multi-Mode Transverse Oscillator Dynamics ($\mathbf{q}_i \in \mathbb{R}^D$, $\mathbf{c}_m \in \mathbb{R}^D$)
Persistent transverse oscillator states: $\mathbf{q} \in \mathbb{R}^{bs \times K \times D}$ (node-level, $O(K)$) and $\mathbf{c} \in \mathbb{R}^{bs \times M \times D}$ (check-level, $O(M)$).
- **Initialization** (Rule-1 independent per trajectory): $\mathbf{q}(0) = \sigma_{q0}\,\mathbf{z}_{q0}$ (using trajectory's own PRNG; $\sigma_{q0} = 0$ at step 0 for warm-start arm, `0.2` for cold-start arms), $\mathbf{c}(0) = \mathbf{0}$.
- **Step $t$ Check-Mode Update (`O(E·D)` linear sum — NO prefix/suffix scan!)**:
  - Gather `q_row = gather_vec(q)` (`[bs, M, width, D]`, zero-padded for padding columns).
  - Compute check-level unweighted mean `q_mean = q_row.sum(-2) * inv_w[..., None]` and spin-weighted mean `qs_mean = (sr[..., None] * q_row).sum(-2) * inv_w[..., None]` (`[bs, M, D]`).
  - Update check oscillator state `c`:
    - Check input (`2*D + 8` features): `[c, q_mean, qs_mean, parity, (em-1).clamp(-3,3), z_m.clamp(-2,2), tanh(0.2*|lt_par|), mean_chi_m, phi_row, lc4_m, time_coord]`
    - `c_cand = CheckEnc(check_in)` (`Linear(2D+8 -> H_c) -> Tanh -> Linear(H_c -> D) -> Tanh`)
    - `c = rho_c(t) * c + (1 - rho_c(t)) * c_cand` (`rho_c ∈ [0.1, 0.95]`, init `0.5`).
  - Read out 4 check Eq. (6) modulations via zero-initialized `CheckHead = Linear(D -> 4) -> Tanh`:
    - `lam *= exp(0.55 * o_lam)`, `asym = 1 + 0.35 * o_fe * parity`, `alpha = clamp(alpha + 0.08*(1-alpha)*o_alpha, 0.5, 0.99998)`, `gamma_a_m = clamp(gamma_a * exp(0.35 * o_gamma_a), 0.30, 1.15)`.
- **Exact Non-Backtracking Parity-Signed Transverse Scatter (`O(E·D)`)**:
  - Compute two `D`-dim check-to-node edge vectors (ephemeral, zero `O(E)` persistence!):
    1. **Parity-signed check mode**: `edge_signed = a_tilde[..., None] * c[..., None, :]` (`[bs, M, width, D]` — carries exact excluded-self parity sign & magnitude times check's full `D`-dim temporal/structural state!).
    2. **Non-backtracking neighbor transverse mean**: `edge_nb = (q_row.sum(-2, keepdim=True) - q_row) / (w_info - 1).clamp_min(1)[..., None, None]` (`[bs, M, width, D]` — exact 2-hop non-backtracking diffusion!).
  - Scatter both to nodes (`M_signed`, `M_nb`, divided by `degree.clamp_min(1)[..., None]`).
  - Also grab **zero-lag 16-QAM partner transverse state** `q_partner` by swapping adjacent even/odd info columns `0<->1, 2<->3, ...` (`K` is always even)!
- **Step $t$ Node-Mode Update (`O(K)`)**:
  - Node input (`4*D + 14` features): `[q, M_signed, M_nb, q_partner, tanh(0.12*|u|), 1-s2, tanh(0.2*|lt_info|), tanh(0.2*lt_info*tanh(u)), tanh(0.15*ceff*tanh(u)), tanh(0.15*lt_info*tanh(ceff)), phi, z_phi, a_mem, tanh(0.25*|v|), tanh(0.30*z_fail), time_coord, lc4_i, log_d*0.5]`.
  - `q_cand = NodeEnc(node_in)` (`Linear(4D+14 -> H_n) -> Tanh -> Linear(H_n -> D) -> Tanh`)
  - `q = rho_q(t) * q + (1 - rho_q(t)) * q_cand` (`rho_q ∈ [0.1, 0.95]`, init `0.5`).
  - Read out 8 outputs from `cat(q, M_signed)` (`2*D -> 8`) via zero-initialized `NodeHead = Linear(2D -> 8) -> Tanh`:
    - `(o_tap, o_xi, o_ch, o_hvp, o_tr, o_dt, o_mu)` apply the exact same bounded Eq. (6) modulations as `V7B/V7C` (`0.55 / 0.50 / 0.80`),
    - **`o_F` adds a bounded direct transverse-to-longitudinal quantum coupling force** directly into `force`:
      `force = force + g['c_trans'] * 6.0 * o_F` (`c_trans ∈ [0.0, 2.0]`, init `0.0` for warm-start, `0.35` for cold-start!).
    - Note: because `CheckHead` and `NodeHead` are zero-initialized and `gamma_a=1, gamma_c4=0, gamma_tap_c4=0, c_trans=0` at init, **`MM4-Warm` has EXACT `step_0 == V6` (`0.0000` difference!)**!

## 4. Three Candidate Arms to Compare Head-to-Head

1. **Arm 1 — `MM4-Warm` (`D = 4`, `H_c = 16`, `H_n = 24`, WITH `NB-HVP`, Warm-Started from Frozen `V6`)**:
   - Exact zero-residual `step_0 == V6` (verify exact `W1` parity `30.19183316` / `465` errors at step 0!).
   - `1,400` AdamW updates (`weight_decay = 0.0` on all curves/scalars, `1e-4` ONLY on `CheckEnc/CheckHead/NodeEnc/NodeHead`; `lr = 1e-3` inherited with 40-step warmup, `3e-3` new curves/scalars, `1.5e-3` MLPs, cosine decay to `5%`).
   - Late supervision `t ∈ (42, 46, 48, 49)` with weights `(0.05, 0.08, 0.12, 0.75)` + `step_0` in selection.

2. **Arm 2 — `MM4-Cold` (`D = 4`, `H_c = 16`, `H_n = 24`, WITH `NB-HVP` + `dSB`, Smooth Cold-Start — NO Stage-Shock!)**:
   - Smooth physically calibrated cold start (`beta: 0.25->0.70`, `gamma_a: 0.65->0.95`, `gamma_c4: 0.15`, `gamma_nb: 0.80`, `eta_hvp: 0.15->0.30`, `lam_dsb: 0.10`, `c_trans: 0.35`, **`sigma_u0: 0.85`**, `sigma_em0: 0.35`, `sigma_q0: 0.20`).
   - `1,800` AdamW updates (`weight_decay = 0.0` on curves/scalars, `1e-4` ONLY on MLPs; `lr = 3.5e-3` curves/scalars, `2.0e-3` MLPs, cosine decay to `5%`).
   - **Smooth Continuous Multi-Step Supervision (Cures Task 31's Step-400 Crash!)**:
     Fixed checkpoint indices `t ∈ (19, 29, 39, 45, 48, 49)` with a **6-element static weight buffer** linearly/cosine-interpolated smoothly from `(0.06, 0.08, 0.10, 0.12, 0.14, 0.50)` at step `0` to `(0.01, 0.02, 0.03, 0.08, 0.14, 0.72)` at step `1800` — **ZERO abrupt stage jump, ZERO graph recapture!**

3. **Arm 3 — `MM8-Fast` (`D = 8`, `H_c = 24`, `H_n = 32`, **NO HVP** — Pure High-Width Multi-Mode Non-Backtracking Transverse QAIA + Power-Product + `dSB` + Static `c4`, Smooth Cold-Start!)**:
   - **Drops `dual_excluding` HVP completely** (`eta_hvp = 0`, saving `~40%` runtime & complexity!) and reinvests that compute into **$D = 8$ transverse node/check modes** (`M_signed` + `M_nb` + `q_partner`) + Power-Saturated Product + `dSB` + Static `c4`!
   - Same smooth continuous `1,800`-update cold-start training as `MM4-Cold`!
   - Crucial scientific test: Can high-width $D=8$ multi-mode transverse QAIA beat `HVP`-based decoders while running **faster** on `#10`?!

## 5. Evaluation Panel, Fair Native `W3`, & Shared Training Details

- **Primary 8-point breakthrough panel (`B=500`, `EVAL_SEED=30261203`)**: Exact same `W1–W4, G1–G2, H1–H2` + frozen baselines (`V6, jBP50, jBP200, ML_upper`) reused straight from `weights/task30_probe.json` (plus copy `V7B` & `V7C` summary numbers from `weights/task31_probe.json` for reference).
- **Five fits per arm (fixing Task 31's `W3` unseen-length handicap!)**:
  - `fit_W` (`N ∈ {648, 1296}, R=1/2, rw ∈ {7, 8}, SNR ∈ [5.9, 7.6]`, mixed `c4 ∈ [0..4]` & `[30..80]`): evaluates `W1, W2, W4` (and also report zero-shot `W3_zs`!).
  - **`fit_W3` (`N = 3888, R=1/2, rw = 8, SNR ∈ [5.9, 6.5]`, mixed `c4 ∈ [0..4]` & `[30..80]`, `batch = 8`, `pool = 128`, `1,200` updates)**: evaluates `W3` natively (fair apples-to-apples against `V6`'s native `3888` bucket!).
  - `fit_G` (`N ∈ {648, 1296}, R=1/2, rw=9, SNR ∈ [6.3, 7.3]`, `c4 ∈ [120..240]`): evaluates `G1, G2`.
  - `fit_H1` (`N=1296, R=2/3, rw=9, SNR ∈ [8.6, 9.6]`): evaluates `H1`.
  - `fit_H2` (`N=1944, R=3/4, rw=7, SNR ∈ [10.1, 11.1]`): evaluates `H2`.
- **Training hygiene (all proven fixes from Task 31)**:
  - Exact fixed `hybrid()` loss: `0.70 * sigmoid(-4*m) + 0.15 * sigmoid(-1.5*m) + 0.15 * softplus(-4*m) / (4*norm)`.
  - Per-`(n, k)` CUDA Graph caching (ZERO mixed-size padding!), `>= 2` eager cuBLAS warmup iterations before graph capture.
  - `TRAIN_SEED = 32261201`, `SELECT_SEED = 32261202` (disjoint from `EVAL_SEED = 30261203`).
  - Select checkpoints at `(0, 400, 800, 1200, 1400)` for `MM4-Warm`, `(600, 1200, 1800)` for `MM4-Cold` / `MM8-Fast` (`(400, 800, 1200)` for `fit_W3`), on disjoint `SELECT_SEED` synthetic graphs (`B=250` each, `B=200` for `W3`).
  - **Allow `sigma_u0 ∈ [0.05, 2.5]`** (widened upper bound based on `su=3.0` finding!).

## 6. Diagnostics, Runtime/Size Projection & GO / NO-GO Gate

1. **Report Metrics**:
   - Full 8-point table (`W1–W4, G1–G2, H1–H2`, showing BOTH native `W3` and zero-shot `W3_zs`!) vs `V6`, `V7B`, `V7C`, `jBP50`, `jBP200`, `ML_upper`: Eq. (8) scores, deltas, info errors, catastrophic frames (`>20`), and diversity `D`.
   - `W1` X-ray (`t = 1, 10, 19, 20, 30, 40, 50`: mean errors, `best6` errors, mean `|u|`).
   - Learned `gamma_a`, `gamma_c4`, `c_trans`, `sigma_u0`, `eta_hvp`, `lam_dsb` summary stats so we know WHICH physical mechanism drove the gain!
   - `W3` timing (`GPU ms/step`, `CPU 1-thread ms/step` vs `V6`, projected `#10` online wall seconds) + 96-bucket parameter/KiB projection (report BOTH per-bucket MLP size AND 32-family shared-MLP size, noting exact `512 KiB` limit!).
2. **Preregistered GO Gate (to advance to full `main_v16.rs` / `V8`)**:
   - **Breakthrough GO**: Overall 8-point mean gain over frozen `V6` **`>= +1.80` pts/H** (OR `W1–W4` mean **`>= +2.20` pts/H** AND `G1–G2` mean **`>= +1.00` pts/H**), `min(delta on G1, G2, H1, H2) >= -0.25`, projected `#10` 1-thread wall time `< 95 s` (or clear Rust AVX2 path `< 90 s`), projected 96-bucket binary `< 480 KiB`.
   - **Strong Upgrade GO**: Overall 8-point mean gain **`>= +1.20` pts/H**, all 3 groups (`W`, `G`, `H`) positive, projected `#10 < 90 s`, size `< 480 KiB`.
   - Otherwise **NO-GO** with exact mechanism attribution.

## 7. Deliverables (Lean, Zero Bloat)

1. `src/probe_t32.py` — clean, resumable stage-by-stage script (`--stage MM4_Warm|MM4_Cold|MM8_Fast|timing|report|all`).
2. `weights/task32_probe.json` — full receipts, metrics, X-ray, learned parameter stats, timing/size, verdict.
3. `weights/TASK32_PROBE_REPORT.md` — concise, quantitative comparison & GO/NO-GO report.

# Task 34 Phase 0 Brief: `V8-Apex` — Zero-MLP Ultra-Fast Higher-Order QAIA + AVX2 Vector Transcendentals

## 1. Scientific Motivation from Task 33 & Failed-Frame Microscope

Task 33 (`weights/TASK33_PROBE_REPORT.md`) + our W3 gap-frame microscope proved **four decisive facts**:
1. **Why `D >= 4` MLPs (`MM4/MM8/GEMM4`) MUST be dropped**:
   - Real compiled AVX2 Rust 1-thread timing on `W3 (3888, 1944, rw8)` showed:
     - `V6` (scalar libm, WITH HVP): **`35.74 s` local -> `59.2 s` online**.
     - `GEMM4_Fast` (`D=4` + 466-param linear layers, NO HVP): **`90.82 s` local -> `149.7 s` online** (`> 120 s` OJ TLE!).
     - `GEMM4_HVP`: **`94.55 s` local -> `156.2 s` online** — proving `HVP` itself costs only **`3.7 s` local (`6.4 s` online!)**, while `D=4` edge scatter + per-node linear layers cost **`55 s` local (`90 s` online)**!
   - Meanwhile, our 8-wide AVX2 `tanh8/exp8/ln8` unit errors are **`< 2.4e-7`**; replacing `V6`'s scalar libm calls with AVX2 `tanh8/exp8/ln8` drops base `V6` from `59.2 s` down to **`~25–30 s` online**, opening massive runtime headroom for **zero-MLP** pure-physics upgrades!
2. **Why Task 33 plateaued at `+1.02..+1.09` pts/H**:
   - Every arm in Task 33 warm-started from `V6`, inheriting `V6`'s `t=1` slow start (`343` errors at `t=1` vs `jBP`'s `249.6`!) and `t=15..25` crater (`183 -> 186 -> 177` stall on W3 gap frames).
   - `GEMM4_Fast` already matched `jBP50`'s `52` catastrophic frames on `W3` (`19.51` vs `19.89`, `+1.45` above `V6`), and on `W3 GAP_21` frames was STILL monotonically descending at `t=50` (`169.7 -> 160.9 -> 147.0 -> 136.0 -> 120.4`).
   - `W3` training in Tasks 32/33 used `batch=8, refresh=8` (8 consecutive steps on the same 8 frames -> noisy gradient oscillations) and cold-started `W3` from scratch instead of warm-starting `W3` from trained `W`.
   - `sigma_u0` collapsed to `0.25–0.40` (killing 6-track diversity on catastrophic traps), whereas `S=48` + higher `sigma_u0` showed `+2.5` pts/H latent headroom on `W2` (`24.19`, beating `jBP200`!) and `+1.6` on `G1` (`18.30`).
3. **Leaderboard Calibration**:
   - On our 8-pt panel: `V6 = 22.76` (`0.00`), `jBP50 = 24.15` (`+1.39`), `jBP200 = 25.13` (`+2.37`).
   - Online: `V6 = 2,217,780`, compliant `#1 = 2,432,251` (`+1.79` pts/H avg), pre-audit BP `#1 = 2,517,863` (`+2.50` pts/H avg). Reaching **`+1.55` to `+1.90+` pts/H** on our 8-pt panel at **`< 70 s` online** directly unlocks **`2,400,000 – 2,450,000+`**!

---

## 2. Exact Architecture: `V8-Apex` (100% Zero-MLP, `O(K)+O(M)` State, Rules 1–4 Compliant)

Every arm is strictly `S = 6` independent trajectories (identical update equations & parameter table, zero cross-track exchange), `T = 50` synchronous single-write steps (each distinct physics formula used at most ONCE per step), strictly `O(K)` node + `O(M)` check persistent state (ZERO `O(E)` persistent state, non-Bethe, zero BP/Min-Sum/bit-flip), and existing 10-candidate exact 16-QAM readout.

### 2.1 `Apex_1D` Pure-Physics Recurrence (ZERO MLPs, `~35-45 s` Online)
Upgrades `V6` with **six zero-MLP physical mechanisms**:
1. **Wide-Range Power-Saturated Spin Product + Soft-Capped Check Force**:
   - `a = (a_scale[..., None] * exclusive(sr)).clamp(-0.99999, 0.99999)`
   - `gamma_a(t) in [0.15, 1.15]` (covers geometric-mean `1/6 ~ 0.167` to eliminate 7-body product collapse!)
   - `a_t = (a / (a^2 + 1e-7)^((1 - gamma_a)/2)).clamp(-0.99999, 0.99999)`
   - `at = 2 * atanh(a_t)`, `fe = 2 * a_t / clamp_min(1 + parity, eps_fe)`
   - `f_raw = (1 - w_fe) * lam_f * at + w_fe * lam * fe`
   - **Soft cap** (tames `atanh` echo explosion): `M_f = exp(log_mf(t))` (`log_mf in [1.4, 3.7]`, i.e. `M_f in [4.0, 40.4]`; init `3.7` on warm-start so `tanh(f/40.4)*40.4 ~ f`, or exact bypass `if log_mf >= 3.69` for `step_0 == V6`):
     `f = M_f * tanh(f_raw / M_f)` (when `M_f < 40.0`, else `f_raw`).
2. **Learned Parity-Bit Annealing Temperature `beta_par(t)` + Check-Reliability & Static `c4` Conditioning**:
   - `beta_par(t) in [0.05, 1.20]` (init `0.50` on warm-start, `lin(0.22, 0.55)` on cold-start):
     `sch = tanh((beta_par(t) * (lt_par + mou * hp)).clamp(-14, 14))`
   - `mean_chi = (1 - sr^2).sum(-1) * inv_w`
   - `arg = k_cac*(1 - em) + k_cac_hp*(em - parity) + (k_nb_sat*(1-f_m) + k_nb_unsat*f_m)*phi_row + k_par_conf*tanh(0.2*|lt_par|) + k_chi*(mean_chi - 0.5)` (`+ sig_chk*f_m*zc[t]` if `mou > 0`)
   - `lrow = lambda0 * exp(eta_rw*(weights - 7) - gamma_c4*lc4_m)`
   - `dts = exp(-gamma_tap_deg * log_d + gamma_tap_c4 * lc4_i)`
3. **`dSB` Hard-Spin Tunneling Force**:
   - `s_hard = tanh((beta_hard(t) * x_chk).clamp(-12, 12))` (`beta_hard in [1.5, 10.0]`)
   - `f = f + (lam_dsb(t) * lam * sch)[..., None] * exclusive(gather(s_hard, 1.0))` (`lam_dsb in [0.0, 1.5]`)
4. **Node-Level Multiplicative `CIM-CAC` Amplitude Control (`le_i`, Paper 6 Eqs. 1–2, `O(K)` GAUGE-EVEN)**:
   - Persistent `le_i` initialized to `0.0`:
     `le_i <- rho_ecac(t) * le_i + (1 - rho_ecac(t)) * (alpha_ecac(t) - s2)` (`rho_ecac in [0.3, 0.95]`, `alpha_ecac in [0.2, 0.95]`)
   - Multiplicative check gain: `check = check * exp((k_ecac(t) * le_i).clamp(-1.5, 1.5))` (`k_ecac in [-1.5, 1.5]`, init `0.0` on warm-start, `0.15` on cold-start).
5. **Exact `NB-HVP` + Instant 16-QAM Pair Tangent (`c_qam_hvp`, `gamma_cav`, `c_ext_u`)**:
   - `x_chk = rchk * beta * (x_base - gamma_cav * prev * inv_d)`
   - `h_info = (c_ext_qam * prev + c_ext_u * (u - c_ch * cscale * li)).clamp(-18, 18)`
   - `direction = c_f * (channel + transverse + check - u) + c_v * v`
   - Instant 16-QAM pair tangent (100% GAUGE-ODD, 0 extra graph passes):
     `dir_partner = direction.unflatten(1, (k//2, 2)).flip(2).flatten(1, 2)`
     `s2_partner = s2.unflatten(1, (k//2, 2)).flip(2).flatten(1, 2)`
     `direction = direction + c_qam_hvp(t) * j_pair * (1 - s2_partner) * dir_partner` (`c_qam_hvp in [-1.0, 1.5]`, init `0.0` on warm-start, `0.25` on cold-start)
   - `dir_row = gather(direction) - gamma_nb * c_f * gather(node_scale) * f`
   - `generalized = bounded.pow(p_hvp)` (with `torch.where(p_hvp == 1.0, generalized + (chi - bounded), generalized)` for exact `step_0 == V6`).
6. **Heavy-Tailed i.i.d. Trajectory Initialization (Rule 1(2) Exact)**:
   - Each trajectory draws ONE independent `z_scale ~ Uniform(-1, 1)` from its own PRNG (`draws` adds `z_scale: (bs, 1)`!).
   - `u_scale = exp(a_div * z_scale)` (`a_div in [0.0, 1.4]`, init `0.0` on warm-start, `0.65` on cold-start)
   - `u = c0 * li + sigma_u0 * u_scale * rms * low * (0.35 + 1.65*(1 - conf)) * sign(zu)`
   - `em = exp(sigma_em0 * u_scale * ze).clamp(0.2, 8.0)`
   - `hp = sigma_hp0 * u_scale * low_p * zp`
   - Allow `sigma_u0` up to `2.5` (override `v5.Model.project()` clamp if tighter!).

### 2.2 `Apex_Q1` — Adding Exact `Z_2` Gauge-Equivariant `D = 1` Scalar Transverse Spin (ZERO MLPs, `~48-58 s` Online)
Adds ONE gauge-odd node scalar `q_i in R^1` (`O(K)`) and ONE gauge-even check scalar `c_m in R^1` (`O(M)`), driven purely by per-step scalar curves (ZERO matrix multiplies, ONLY 2 extra scalar edge scatters — 6x lighter than `GEMM4`!):
- **Check scalar `c_m` (GAUGE-EVEN, init `0`)**:
  - `q_row = gather(q)`, `qs_row = sr * q_row`, `qs_sum = qs_row.sum(-1)`, `qs_mean = qs_sum * inv_w`
  - `c_m <- rho_c * c_m + (1 - rho_c) * tanh(w_cc*c_m + w_cq*qs_mean + w_cp*parity + w_ce*(em-1).clamp(-3,3) + w_cf*phi_row + w_c4*lc4_m + b_c)`
  - Modulates check gain & `gamma_a`: `lam *= exp((w_olam * c_m).clamp(-0.6, 0.6))`, `gamma_a_m = clamp(gamma_a * exp((w_oga * c_m).clamp(-0.35, 0.35)), 0.15, 1.15)`
- **Exact non-backtracking parity-signed scatter (2 scalars only!)**:
  - `edge_signed = a_t * c_m[..., None]`
  - `edge_nb_odd = a_t * (qs_sum[..., None] - qs_row) / w_minus[None, :, None]`
  - `m_signed, m_nb_odd = scatter(edge_signed, edge_nb_odd)` -> multiply by `inv_d`.
- **Node scalar `q_i` (GAUGE-ODD, ZERO bias!, init `sigma_q0 * zq`)**:
  - `q_qam = j_pair * q.unflatten(1, (k//2, 2)).flip(2).flatten(1, 2)`
  - `q_i <- rho_q * q_i + (1 - rho_q) * tanh(w_qq*q_i + w_qs*m_signed + w_qn*m_nb_odd + w_qp*q_qam + w_qu*tanh(0.2*u) + w_ql*tanh(0.2*lt_info) + w_qf*tanh(0.2*ceff))`
- **Transverse force (GAUGE-ODD, ZERO bias!)**:
  - `force += c_tq * q_i + c_tms * m_signed + c_tnb * m_nb_odd` (each clamped to `[-4.0, 4.0]`, init `0.0` on warm-start while `w_cc/w_cp/w_qu/w_qs` are init non-zero `0.3` -> **EXACT `step_0 == V6` (`0.0` diff) AND LIVE 1st-order gradients into `c_tq/c_tms/c_tnb/w_olam/w_oga` on update 1!**)

---

## 3. Three Arms & Fast Training Protocol (`src/probe_t34.py`)

| Arm | Type | Init | `W -> W3` Transfer | Updates (`W,G,H1,H2` / `W3`) |
|---|---|---|---|---|
| `Apex_1D_Cold` | `Apex_1D` (no `q/c`) | Clean smooth cold | **`W3` warm-starts from selected `W`!** | 2400 / 1600 (cuts `800,1600,2400` / `600,1100,1600`) |
| `Apex_Q1_Cold` | `Apex_Q1` (`D=1` scalar) | Clean smooth cold | **`W3` warm-starts from selected `W`!** | 2400 / 1600 |
| `Apex_Q1_Warm` | `Apex_Q1` (`D=1` scalar) | Zero-res from `V6` | `W3` warm-starts from `V6 W3` | 2000 / 1600 (cuts `700,1400,2000` / `600,1100,1600`) |

- **Cold init calibration**:
  - Standard (`W, H1, H2`): `beta = lin(0.25, 0.72)`, `beta_par = lin(0.25, 0.55)`, `gamma_a = lin(0.75, 1.00)`, `eta_hvp = lin(0.15, 0.30)`, `lam_dsb = 0.08`, `gamma_nb = 0.50`, `c_qam_hvp = 0.25`, `k_ecac = 0.15`, `a_div = 0.65`, `sigma_u0 = 0.75`, `dt = lin(0.32, 0.22)` (faster early convergence at `t=1..10`!).
  - Dense 4-cycle **`G` (`c4=180`)**: conservative `beta = lin(0.18, 0.52)`, `gamma_a = lin(0.92, 1.00)`, `gamma_c4 = 0.25`, `lam_dsb = 0.05`, `dt = lin(0.24, 0.18)` -> guaranteed stable start on `c4=180`!
- **Improved Mini-Batch Hygiene & Supervision**:
  - Refresh OHFM pool every **`4` updates** (not `8`!) to eliminate mini-batch oscillation.
  - `SETTINGS = dict(W=(16, 256), W3=(12, 192), G=(16, 256), H1=(16, 256), H2=(12, 256))`.
  - Smooth 6-step supervision `(19, 29, 39, 45, 48, 49)`:
    - Cold arms: cosine-anneal `(.06, .08, .10, .12, .14, .50) -> (.01, .02, .03, .08, .14, .72)`
    - Warm arm: cosine-anneal `(.04, .06, .08, .12, .15, .55) -> (.01, .02, .03, .08, .14, .72)`
  - `AdamW(fused=True, capturable=True)`, `weight_decay = 0.0` on ALL curves and scalars (`clip_grad_norm = 2.0`), peak LR `3.5e-3 -> 1.5e-4` (cold) / `2.0e-3` inherited + `3.5e-3` new (warm).
- **Mandatory <5s Pre-Training Unit Checks**:
  1. `Apex_Q1_Warm` `step_0 == V6` on `W1` (`500` frames): `max_abs_state_diff == 0.0`, `0` spin mismatches, `465` errors.
  2. Exact `Z_2` Gauge-Equivariance check on `Apex_Q1_Cold` with non-zero random curves after 50 steps (`fp64 < 1e-9`).
- **RTX 5080 Dual-Process Parallelism (`checkpoint = training`)**:
  - Zero MLPs -> `< 4.5 GB` VRAM per process -> 2 parallel workers use `< 10 GB / 16 GB` VRAM (`ZERO` WDDM spill!).
  - Worker A: `Apex_1D_Cold` (`W -> W3 -> G -> H1 -> H2`) + `Apex_Q1_Warm` (`W, W3`).
  - Worker B: `Apex_Q1_Cold` (`W -> W3 -> G -> H1 -> H2`) + `Apex_Q1_Warm` (`G, H1, H2`).
  - Note: in `W -> W3`, `W` runs BEFORE `W3` inside each worker so `W3` warm-starts directly from `W`'s selected checkpoint!

---

## 4. Real Compiled Rust AVX2 1-Thread Timing Benchmark (`src/bench_t34_rust.rs`)

Compile with **EXACT OJ flags `rustc --edition=2024 -O`** (using runtime `#[target_feature(enable = "avx2", "fma")]` dispatch + verified `< 2.4e-7` 8-wide AVX2 `tanh8/exp8/ln8` for ALL hot transcendentals including `atanh`, `exp`, `gamma_a` power, and `lse2`!).
Benchmark single-threaded on `W3 (3888, 1944, rw8)` (`B=64` median of 3 scaled `x 500/64` + full `B=500` verification on `V6`, `Apex_1D`, `Apex_Q1`):
- `V6` (frozen `main_v15.rs` scalar libm reference -> `59.2 s` anchor),
- `V6_AVX2` (exact `V6` math using AVX2 `tanh8/exp8/ln8` — proves our speedup headroom!),
- `Apex_1D` (AVX2),
- `Apex_Q1` (AVX2).
Also run an 8-frame 1-step Rust-vs-PyTorch parity check (`max_abs_diff < 1e-3`).

---

## 5. Preregistered Decision Gate & Deliverables

- **Breakthrough GO**: 8-pt mean **`>= +1.70` pts/H** (or `W >= +2.10` & `G >= +0.80`), worst `G/H >= -0.15`, Rust 1T `#10 < 85 s`, 96-bucket size `< 450 KiB`.
- **Strong Upgrade GO**: 8-pt mean **`>= +1.35` pts/H**, all groups `W, G, H > 0` (worst `G/H >= -0.05`), Rust 1T `#10 < 80 s`, 96-bucket size `< 450 KiB`.
- **Deliverables**: `src/probe_t34.py`, `src/bench_t34_rust.rs`, `weights/task34_probe.json`, `weights/TASK34_PROBE_REPORT.md` (with 8-pt panel vs `V6/MM4_Warm/GEMM4_Fast/GEMM4_HVP/jBP50/jBP200/ML_upper`, W1 X-ray, learned mechanism stats, compiled AVX2 Rust 1T `#10` projection + 96-bucket size, and final GO/NO-GO verdict).
- **Zero Bloat & Frozen Files**: NO file-hash scripts, NO multi-suite smoke scripts, NO redundant reruns. NEVER touch `submission/main_v12..v15.rs`, `weights/params_v12..v15.json`, `PLAN.md`, `src/low_four.rs`, or `publish*`.

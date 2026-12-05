# Task 33 Phase 0 Brief: Z2 Gauge-Equivariant Compact Multi-Mode QAIA (`GE-MM-QAIA`) + Exact Rust AVX2 Timing

## 1. Root-Cause Autopsy of Task 32 (Why Task 32 Got NO-GO & How Task 33 Breaks Through)

Task 32 (`weights/TASK32_PROBE_REPORT.md` & `weights/task32_probe.json`) uncovered **three decisive facts**:
1. **`MM4_Warm` gained `+1.0497` pts/H (`W +1.85, G +0.61`, beating `jBP200` on `W4` and `G1`, beating `jBP50` on `G2`, tying `jBP50` on `W1`) WITH ALL 4 MLPs IDENTICALLY `0.000`**!
   - Why? Double zero-init (`check_net/node_net` last layer = 0 AND `check_head/node_head` = 0 AND `c_trans = 0` AND `sigma_q0 = 0`) created a 3rd-order zero-gradient saddle point (`0 * 0 * 0 = 0`). Every gradient into the transverse oscillators was identically `0.000` on all 5 regimes!
   - Also `MM4_Warm` had `dsb=False` and `WARM_SUP=(42,46,48,49)` (no early-step supervision), so it retained `V6`'s `t=19..20` stall (`442.8` errors at `t=20`) and lagged on `H1` (`24.93` vs `MM4_Cold`'s `26.63`).
2. **Where the transverse oscillators + `dSB` + `SMOOTH_STEPS` WERE alive (`MM4_Cold`, `MM8_Fast`)**:
   - `MM8_Fast` (`D=8`, **ZERO HVP!**) crushed `W2 = 23.2557 (+2.063`, beating `jBP50=22.88` by `+0.38`!), achieved `W3_zs = 18.1259` (first ever to beat `V6`'s native 3888 bucket zero-shot!), tied `jBP50` on `W1 (31.88)`, and cut `t=20` errors on V6-failed `W1` frames from `714.3` (`V6`) down to **`14.5`**!
   - `MM4_Cold` (`D=4`, +HVP, `dsb=True`) crushed `H1 = 26.6282 (+1.525)` and `W4 = 39.0849 (+4.39`, beating `jBP200` by `+0.61`)!
   - **Why did `MM8_Fast` collapse on `G` (`SELECT 0`) and `MM4_Cold` lag on `G` & `W3`?** Cold-start with `gamma_a=0.65, c_trans=0.35, beta=0.25..0.70, lr=3.5e-3` caused 4-cycle oscillation blowup on `c4=180` (`G`), and `MM4/MM8` broke `Z_2` codeword spin-flip symmetry in 4 places (non-zero biases on odd channels, `q_mean` canceling to 0 on random codewords, uncoupled `q_partner` with wrong parity `sigma_p != sigma_i`, mixing even features into odd `o_F`).
3. **Why Task 32 failed size (`514.9 KiB` for `MM8`) and PyTorch CPU timing (`214-263 s`)**:
   - Bloated 2-layer MLPs `(3D+8)->Hc->D` & `(4D+14)->Hn->D` (`2,041-3,633` params/bucket),
   - Evaluated via **PyTorch eager CPU ratio** (heavy Python op-dispatch overhead + clock jitter), NOT actual compiled Rust AVX2 1-thread throughput! In `main_v15.rs`, `~70%` of `59.2 s` is scalar libm `tanh/atanh/exp` + `hvp()`.

---

## 2. Exact Architecture: `GE-MM-QAIA` (100% Compliant with Rules 1-4)

Every arm is strictly `S = 6` independent trajectories (identical update formula & parameter table, zero cross-track exchange), `T = 50` synchronous single-write steps, strictly `O(K)` node state + `O(M)` check state (ZERO `O(E)` persistent state, strictly non-Bethe, zero BP/Min-Sum/bit-flip), and existing 10-candidate exact 16-QAM readout.

### 2.1 Exact `Z_2` Gauge-Equivariant Compact 1-Layer Coupled Oscillator (`D = 4` or `D = 8`)
Under any valid binary codeword flip `c` (`sigma_i = 1 - 2 c_i in {+1, -1}`):
- Longitudinal quantities `u_i, v_i, s_i, lt_i, ceff_i, chk_prev_i, a_t_{m->i}` and **transverse spin vector `q_i in R^D`** are **GAUGE-ODD** (`x_i -> sigma_i * x_i`).
- Check quantities `parity_m, em_m, z_m, |lt_par|, mean_chi, phi_row` and **check transverse state `c_m in R^D`** are **GAUGE-EVEN** (`y_m -> +y_m`).

**Check side (100% GAUGE-EVEN, `O(M)` persistent `c_m in R^D`)**:
1. Gather `q_row = gather_v(q)` (`bs, m, w, D`), compute gauge-even product `qs_row = sr[..., None] * q_row` (where `sr = gather(chk, 1.0)`).
   - `qs_sum = qs_row.sum(-2)`, `qs_mean = qs_sum * inv_w[..., None]` (**NEVER cancels on random codewords!**).
2. `check_even = cat([c, qs_mean, parity, (em-1).clamp(-3,3), z.clamp(-2,2), tanh(0.2*|lt_par|), mean_chi, phi_row, lc4_m, time_coord])` -> dim `2*D + 8`.
3. **1-layer check oscillator** (`check_net = Linear(2*D + 8, D, bias=True)` with Xavier `gain=0.5`, **NON-ZERO init!**):
   `c <- rho_c * c + (1 - rho_c) * tanh(check_net(check_even))`
4. **Check modulation head** (`check_head = Linear(D, 4, bias=True)`, **ZERO-INIT**):
   `o_lam, o_fe, o_alpha, o_ga = tanh(check_head(c)).unbind(-1)`
   Apply bounded modulations identically to Task 32 (`lam *= exp(0.55*o_lam)`, `asym = 1 + 0.35*o_fe*parity`, `alpha = clamp(alpha + 0.08*(1-alpha)*o_alpha, 0.5, 0.99998)`, `gamma_a_m = clamp(gamma_a * exp(0.35*o_ga), 0.30, 1.15)`).

**Check-to-node force & exact non-backtracking parity-signed scatter**:
1. `row_edges_mm(sr, a_scale, lam, lam_f, parity, g, gamma_a_m)` -> `f, gam_edge, denom, a_t`, divide `f /= asym`.
2. **`dSB` hard-spin force (ENABLED ON ALL 3 ARMS!)**:
   `s_hard = tanh((beta_hard * x_chk).clamp(-12, 12))`
   `f = f + (lam_dsb * lam * sch)[..., None] * exclusive(gather(s_hard, 1.0))`
   (Init `lam_dsb = 0.0`, `beta_hard = 3.0`: `step_0 == V6` exactly, yet immediate 1st-order gradient at update 0!)
3. **Exact non-backtracking parity-signed transverse scatter (ZERO `O(E)` persistent state)**:
   - `edge_signed = a_t[..., None] * c[:, :, None, :]` (GAUGE-ODD)
   - `nb_even = (qs_sum[:, :, None, :] - qs_row) / (w_info - 1.0).clamp_min(1.0)` (EXACT NON-BACKTRACKING, GAUGE-EVEN)
   - `edge_nb_odd = a_t[..., None] * nb_even` (EXACT NON-BACKTRACKING, PARITY-SIGNED, GAUGE-ODD)
   - Scatter `(edge_signed, edge_nb_odd, nb_even)` -> multiply by `inv_d` -> `(m_signed, m_nb_odd, m_nb_even)`.

**Node side (`O(K)` persistent `q_i in R^D`, exact `Z_2` Gauge-Equivariant)**:
1. **Gauge-exact 16-QAM partner coupling**:
   Precompute once per frame from `ell = (l0, l1, l2, l3)` on the `K` info bits (for even `K` with systematic `0..K` info bits, partner of bit `i` is `i ^ 1`):
   `j_pair = tanh(0.25 * (l0 - l1 - l2 + l3))` (repeat_interleave(2) over info pairs; `0` if `ell is None`).
   Then `q_qam = j_pair[..., None] * q_partner` is **100% GAUGE-ODD for node `i`**!
2. **Even feature vector** (`3*D + 13` dims, ALL 100% GAUGE-EVEN):
   `us = tanh(u)` (or `spin`),
   `even_i = cat([spin[..., None] * q, spin[..., None] * m_signed, m_nb_even, tanh(0.12*|u|), 1 - s2, tanh(0.20*|lt_info|), tanh(0.20*lt_info*us), tanh(0.15*ceff*us), phi, z_phi, a_mem, tanh(0.25*|v|), tanh(0.30*z_fail), time_coord, lc4_i, 0.5*log_d])`
3. **Even modulation + per-mode gate head** (`even_head = Linear(3*D + 13, D + 7, bias=True)`, **ZERO-INIT**):
   `raw_even = tanh(even_head(even_i))`
   - First `D` dims: `g_q = exp(0.6 * raw_even[..., :D])` (positive even gate `== 1.0` at step 0!)
   - Last `7` dims: `o_tap, o_xi, o_ch, o_hvp, o_tr, o_dt, o_mu` (all `== 0.0` at step 0!)
4. **Odd feature vector** (`4*D + 4` dims, ALL 100% GAUGE-ODD):
   `odd_i = cat([q, m_signed, m_nb_odd, q_qam, tanh(0.20*u), tanh(0.20*lt_info), tanh(0.20*ceff), tanh(0.25*v)])`
5. **1-layer odd oscillator update** (`odd_net = Linear(4*D + 4, D, bias=False)`, Xavier `gain=0.5`, **NON-ZERO init, ZERO BIAS!**):
   `q <- rho_q * q + (1 - rho_q) * tanh(g_q * odd_net(odd_i))`
6. **Odd transverse force head** (`force_head = Linear(3*D, 1, bias=False)`, **ZERO-INIT, ZERO BIAS!**):
   `o_F = tanh(force_head(cat([q, m_signed, m_nb_odd], -1))).squeeze(-1)`
   `force = force + g['c_trans'] * 6.0 * o_F`
   (Init `c_trans = 0.25` and `sigma_q0 = 0.15` so `q != 0` and `c != 0` at step 0 while `o_F == 0` -> **EXACT `step_0 == V6` (`0.0` diff) AND LIVE 1st-order gradients into every head on update 1!**)

### 2.2 Parameter Counts & 96-Bucket Sizes
- `D = 4`: `check_net(16->4)=68`, `check_head(4->4)=20`, `even_head(25->11)=286`, `odd_net(20->4,no-bias)=80`, `force_head(12->1,no-bias)=12` => **`466` oscillator params/bucket**!
  - `GEMM4_Fast` (no HVP, drops 7 HVP curves): `~290 KiB` (32-family shared) / `~348 KiB` (96 independent)!
  - `GEMM4_HVP` (+`NB-HVP`): `~325 KiB` (32-family shared) / `~383 KiB` (96 independent)!
- `D = 8`: `check_net(24->8)=200`, `check_head(8->4)=36`, `even_head(37->15)=570`, `odd_net(36->8,no-bias)=288`, `force_head(24->1,no-bias)=24` => **`1,118` oscillator params/bucket**!
  - `GEMM8_Fast` (no HVP, drops 7 HVP curves): `~331 KiB` (32-family shared) / `~470 KiB` (96 independent)!
All three arms sit far below the `512 KiB` hard ceiling!

---

## 3. Three Arms & Training Protocol (`src/probe_t33.py`)

| Arm | `D` | HVP | `dSB` | Init | Supervision | Updates (`W,G,H1,H2` / `W3`) |
|---|---|---|---|---|---|---|
| `GEMM4_Fast` | 4 | **False** | True | Warm from `V6` (`eta_hvp=0`) | `SMOOTH_WARM` | 1800 / 1400 (cuts `600,1200,1800` / `500,1000,1400`) |
| `GEMM4_HVP` | 4 | **True** | True | Warm from `V6` | `SMOOTH_WARM` | 1800 / 1400 |
| `GEMM8_Fast` | 8 | **False** | True | Warm from `V6` (`eta_hvp=0`) | `SMOOTH_WARM` | 1800 / 1400 |

- **`SMOOTH_WARM` supervision**: checkpoints `(19, 29, 39, 45, 48, 49)`, smoothly cosine-annealed from `(.04, .06, .08, .12, .15, .55)` at step 0 to `(.01, .02, .03, .08, .14, .72)` at final step (no stage shock, no graph recapture!).
- **Optimizer**: `AdamW(fused=True, capturable=True)`, `clip_grad_norm = 2.0`:
  - Group 0 (`inherited` non-noise curves, `wd=0.0`): peak `2.0e-3` -> `1.0e-4` (40-step linear warmup)
  - Group 1 (`added` + `extra` + ALL init-noise scalars `sigma_u0, sigma_v0, sigma_em0, sigma_h0, sigma_hp0, sigma_q0`, `wd=0.0`): peak `3.5e-3` -> `1.75e-4`
  - Group 2 (oscillator weights `check_net, check_head, even_head, odd_net, force_head`, `wd=1e-4`): peak `2.5e-3` -> `1.25e-4`
  - **NOTE**: Verify `sigma_u0` bound allows up to `2.5` (not capped too low!).
- **GPU Parallelism on RTX 5080 (16 GB VRAM)**:
  - Keep `checkpoint = training and n >= 1296` (`~6.8-7.4 GB` VRAM per process).
  - Run **2 concurrent worker processes** (`--arm` / `--regimes` CLI flags writing to disjoint per-worker JSON files, then `--stage merge` / `report`) so VRAM utilization is `~14 / 16 GB` and all 15 fits finish in `~30-35 min`! NEVER run `>= 3` processes concurrently (avoids WDDM RAM spill).
- **Mandatory Pre-Training Unit Checks (takes < 5 s total, NO bloat)**:
  1. **Zero-residual `step_0 == V6` check** on `W1` (`500` frames) for `GEMM4_HVP`: `max_abs_state_diff == 0.0`, `0` spin mismatches, `465` errors (`30.19183316` pts/H).
  2. **Exact `Z_2` Gauge-Equivariance check** on `GEMM4_HVP` and `GEMM8_Fast` with random non-zero head weights on a random `648/324` instance + random codeword `c`: verify `max |u_flipped - sigma_info * u| < 1e-4` after all 50 steps!

---

## 4. Real Compiled Rust AVX2 1-Thread Timing Benchmark (`src/bench_t33_rust.rs`)

Do NOT rely on PyTorch eager CPU ratios for the timing gate!
Write a lean standalone Rust benchmark `src/bench_t33_rust.rs` (compiled with `rustc --edition=2024 -O`, run single-threaded on `W3 = (3888, 1944, rw8, B=500)`) that measures the exact 1-thread wall time (median of 3 runs on `B=64` scaled `× 500/64`, PLUS 1 full `B=500` run for `V6` and the winning arm) of:
- `V6` (exact `main_v15.rs` kernel),
- `GEMM4_Fast` (`D=4`, no HVP, exact 1-layer AVX2 FMA oscillator + `dSB` + `gamma_a`, using branchless 8-wide AVX2 Padé `[7/6]` `tanh` (`< 5e-7` error) for oscillator/spins),
- `GEMM4_HVP` (`D=4`, +`NB-HVP`),
- `GEMM8_Fast` (`D=8`, no HVP).

Compute `projected_online_s = 59.2 * (rust_1T_arm / rust_1T_V6)`. Also measure a quick 8-frame Rust-vs-PyTorch max-abs-diff check on `GEMM4_Fast` to confirm the Padé `tanh` kernel matches PyTorch cleanly (`< 1e-3`).

---

## 5. Preregistered Decision Gate & Outputs

- **Breakthrough GO**: 8-point mean gain **`>= +1.80` pts/H** (or `W >= +2.20` and `G >= +1.00`), worst `G/H >= -0.25`, Rust 1T projected `#10 < 95 s`, 96-bucket shared size `< 480 KiB`.
- **Strong Upgrade GO**: 8-point mean gain **`>= +1.35` pts/H**, all groups `W, G, H > 0` (worst `G/H >= -0.10`), Rust 1T projected `#10 < 90 s`, 96-bucket shared size `< 480 KiB`.
- **Deliverables**: `src/probe_t33.py`, `src/bench_t33_rust.rs`, `weights/task33_probe.json`, `weights/TASK33_PROBE_REPORT.md` (with 8-point panel vs `V6/V7B/V7C/MM4_Warm/MM4_Cold/MM8_Fast/jBP50/jBP200/ML_upper`, W1 X-ray, learned mechanism & oscillator-norm table confirming all heads are live, real Rust AVX2 1T `#10` projection + 96-bucket size table, and final GO/NO-GO verdict).
- **Strict Constraints**:
  - ZERO bloat: no file-hash scripts, no multi-suite smoke scripts, no redundant reruns.
  - NEVER touch `submission/main_v12..v15.rs`, `weights/params_v12..v15.json`, `PLAN.md`, `src/low_four.rs`, or `publish*`.
  - NEVER train or tune on `publish*`.

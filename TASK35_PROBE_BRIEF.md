# Task 35 Phase 0 Brief — `V9-Cofactor` (Zero-MLP Susceptibility Cofactor & `D=2` Symplectic Transverse QAIA)

## 0. Context & Goal
Task 34 (`weights/TASK34_PROBE_REPORT.md`) achieved **Strong Upgrade GO** with **`Apex_Q1_Cold`**:
- 8-point synthetic panel mean: **`+1.5413 pts/H`** vs frozen `V6` (`W=+2.4398`, `G=+0.7649`, `H=+0.5208`, worst `G/H=+0.0390`, **8/8 positive**, beating `jBP50` overall `+1.54 vs +1.39` and on `5/8` points: `W2=+0.59`, `W3=+0.01`, `W4=+0.19`, `G1=+1.26`, `G2=+0.18`).
- Real compiled AVX2 Rust 1-thread projected online time (`#10`, `3888/1944/rw8`, `B=500`): **`64.25 s`** (`V6=59.20 s`, OJ limit `120 s`).
- 96-bucket `int8` Base85 parameter size: **`358.4 KiB`** (OJ limit `512 KiB`).

Before committing 5–6 GPU hours to full 96-bucket production training (`main_v16.rs`), Task 35 tests **four targeted, zero-MLP mathematical upgrades** in a single clean 90-minute Phase-0 probe to push from **`+1.54`** into the **`+1.75 ~ +2.10+ pts/H` (`2.43M–2.50M+` online)** regime while staying `< 85 s` online and `< 450 KiB`:

1. **Exact Susceptibility Cofactor Transport (`Z_2`-equivariant, zero trapping-set blindness)**:
   - In `Apex_Q1`, both `edge_signed = a_t * c_m` and `edge_nb_odd = a_t * mean_{j!=i}(sr_j * q_j)` vanish whenever a second check neighbor `j != i` is uncertain (`sr_j ≈ 0`), blinding the transverse oscillator inside 2-bit trapping sets and domain walls.
   - Replace/augment with the exact multilinear susceptibility cofactor:
     ```python
     # On each check m, with sr = gather(chk, 1.0) and q_row = gather(q, 0.0):
     # y_row = (1.0 - sr * sr) * q_row   (zero on frozen bits, full strength on uncertain bits!)
     # dual_excluding(sr, y_row) computes:
     #   out_i = sum_{j != i} (1 - sr_j^2) * q_j * prod_{l != i, j} sr_l
     #   and forward total p1_full = sum_j (1 - sr_j^2) * q_j * prod_{l != j} sr_l  (FREE!)
     edge_cof = sch[..., None] * dual_excluding(sr, (1.0 - sr * sr) * q_row) / w_minus_sqrt
     delta_par_q = (sch * p1_full).clamp(-2.0, 2.0)   # exact gauge-EVEN check parity variation!
     ```
   - Notice: when `i` and `j` are both uncertain (`sr_i ≈ 0, sr_j ≈ 0`) and other neighbors are confident (`|sr_l| ≈ 1`), `edge_cof_{m->i} ≈ ±q_j / sqrt(w-1)` at FULL strength; `delta_par_q` is exact gauge-EVEN and free from the same scan; zero `tanh/exp/ln/atanh`, zero persistent edge state.
2. **Unfreeze `Q` Coupling Gains Across Time (`t = 0..49`)**:
   - Promote `c_tq[t], c_tms[t], c_tnb[t], c_tcof[t], w_olam[t], w_oga[t]` from frozen time-invariant scalars to 50-step curves (`0.0 s` runtime overhead!), allowing strong transverse exploration at `t = 0..35` and clean MAP/ML condensation at `t = 40..49`.
3. **Fix Dead `log_mf` Gate**:
   - In Task 34, `log_mf` initialized at `3.70` hit `torch.where(log_mf >= 3.69, f_raw, ...)` -> zero gradient everywhere.
   - Fix: initialize `log_mf` at `2.60` (`M_f ≈ 13.5`, clamp `(1.2, 3.8)`) with smooth `mf * torch.tanh(f_raw / mf)` everywhere (no discontinuous `torch.where`!).
4. **`D=2` Pure-Scalar Symplectic Transverse Oscillator (`Apex_Q2_Cof`, ZERO MLPs)**:
   - Compare `D=1` (`Apex_Q1_Cof`, 1 gauge-odd `q` + 1 gauge-even `c`, ~`67 s` online) vs `D=2` (`Apex_Q2_Cof`, two gauge-odd node scalars `q1, q2` + two gauge-even check scalars `c1, c2`, independent timescales `rho_q1[t], rho_q2[t], rho_c1[t], rho_c2[t]`, `2x2` linear cross-coupling `w_q12, w_q21` allowing wave-like phase rotation instead of overdamped decay, with `q1` carrying `(m_signed1, m_nb_odd1)` and `q2` carrying `(m_signed2, m_cof2)`, ~`77 s` online).

---

## 1. Strict 4-Rule Compliance Checklist (Non-Negotiable)
- **Rule 1 (`S <= 6` i.i.d. trajectories)**: `TRACKS = 6`, strictly zero cross-track exchange/coupling; identical update formula & parameter table across all 6 tracks; only initial states and per-step noise differ i.i.d. per track PRNG.
- **Rule 2 (`T <= 50` synchronous single-write steps)**: exactly 50 synchronous updates; no update formula called twice in 1 step (`row_edges_apex` once; `dual_excluding` once for Hessian diag `gam_edge`, once for `NB-HVP`, once for `edge_cof` — distinct physical operators).
- **Rule 3 (QAIA boundary, non-BP/non-Bethe)**: strictly `O(K)` node state + `O(M)` check state; **ZERO persistent per-edge `O(E)` state**; zero `atanh(prod tanh)` edge-copy cavity updates; non-Bethe damped symplectic + transverse oscillator dynamics.
- **Rule 4 (non-iterative readout)**: single-pass re-encode & pair-likelihood argmax over the 6 terminal candidates (`POST = false`).
- **Data hygiene & protected files**: NEVER touch `publish*` / `public37`; NEVER modify `submission/main_v12..v15.rs`, `weights/params_v12..v15.json`, `PLAN.md`, `src/low_four.rs`. Zero bloat: no file-hash scripts, no multi-suite smoke scripts.

---

## 2. Two Lean Arms (Both Cold-Start, Both Zero-MLP)

### Arm 1: `Apex_Q1_Cof` (`D=1` + Susceptibility Cofactor + 50-Step Coupling Curves)
- Persistent state (`O(K)+O(M)`): same as `Apex_Q1` (`u, v, avg, ef, g2, prev, em, phi_prev, ni, hp, le, q, c`).
- Check update (`c_m`, gauge-EVEN):
  - `qs_mean = (sr * q_row).sum(-1) * inv_w`
  - `edge_cof_raw, p1_full = dual_excluding_with_full(sr, (1.0 - sr * sr) * q_row)`
  - `delta_par_q = (sch * p1_full / w_minus_sqrt).clamp(-2.5, 2.5)`
  - `c = g['rho_c'] * c + (1 - g['rho_c']) * tanh(w_cc*c + w_cq*qs_mean + w_cd*delta_par_q + w_cp*parity + w_ce*(em-1).clamp(-3,3) + w_cf*phi_row + w_c4*lc4m + b_c)`
  - Check modulation (50-step curves!):
    `lam = lam * (g['w_olam'] * c).clamp(-0.6, 0.6).exp()`
    `gamma_a_m = (g['gamma_a'] * (g['w_oga'] * c).clamp(-0.35, 0.35).exp()).clamp(0.15, 1.15)`
- Node transverse transport (`m_signed, m_nb_odd, m_cof`, all exact gauge-ODD):
  - `edge_signed = a_t * c[:, :, None]`
  - `edge_nb_odd = a_t * ((qs_sum[:, :, None] - qs_row) / w_minus[None, :, None])`
  - `edge_cof = sch[:, :, None] * edge_cof_raw / w_minus_sqrt[None, :, None]`
  - Single fused `scatter(edge_signed, edge_nb_odd, edge_cof)` -> multiply by `inv_d`.
  - `q = g['rho_q'] * q + (1 - g['rho_q']) * tanh(w_qq*q + w_qs*m_signed + w_qn*m_nb_odd + w_qc*m_cof + w_qp*q_qam + w_qu*tanh(0.2*u) + w_ql*tanh(0.2*lt_info) + w_qf*tanh(0.2*ceff))`
  - Force injection (50-step curves!):
    `force = force + (g['c_tq']*q).clamp(-4,4) + (g['c_tms']*m_signed).clamp(-4,4) + (g['c_tnb']*m_nb_odd).clamp(-4,4) + (g['c_tcof']*m_cof).clamp(-4,4)`

### Arm 2: `Apex_Q2_Cof` (`D=2` Symplectic Pure-Scalar + Susceptibility Cofactor + 50-Step Coupling Curves)
- Persistent state (`O(K)+O(M)`): adds second gauge-odd scalar `q2` (`O(K)`, init `sigma_q0 * zq2`) and second gauge-even scalar `c2` (`O(M)`, init `0`).
- Check updates (`c1`, `c2`, both gauge-EVEN, independent timescales `rho_c1[t], rho_c2[t]`):
  - `q1_row = gather(q1)`, `q2_row = gather(q2)`, `qs1_row = sr * q1_row`, `qs1_sum = qs1_row.sum(-1)`, `qs1_mean = qs1_sum * inv_w`
  - `edge_cof2_raw, p1_full2 = dual_excluding_with_full(sr, (1.0 - sr * sr) * q2_row)`
  - `delta_par_q2 = (sch * p1_full2 / w_minus_sqrt).clamp(-2.5, 2.5)`
  - `q2_rms = (q2_row * q2_row).sum(-1) * inv_w` (gauge-EVEN energy!)
  - `c1 = g['rho_c1']*c1 + (1-g['rho_c1'])*tanh(w1_cc*c1 + w1_c2*c2 + w1_cq*qs1_mean + w1_cp*parity + w1_ce*(em-1).clamp(-3,3) + w1_cf*phi_row + w1_c4*lc4m + b_c1)`
  - `c2 = g['rho_c2']*c2 + (1-g['rho_c2'])*tanh(w2_cc*c2 + w2_c1*c1 + w2_cd*delta_par_q2 + w2_ce2*(q2_rms - 0.5) + w2_cp*parity + w2_cf*phi_row + w2_c4*lc4m + b_c2)`
  - Check modulation (50-step curves):
    `lam = lam * (g['w_olam1']*c1 + g['w_olam2']*c2).clamp(-0.6, 0.6).exp()`
    `gamma_a_m = (g['gamma_a'] * (g['w_oga1']*c1 + g['w_oga2']*c2).clamp(-0.35, 0.35).exp()).clamp(0.15, 1.15)`
- Node updates (`q1`, `q2`, both exact gauge-ODD, independent timescales `rho_q1[t], rho_q2[t]` with `2x2` symplectic mixing `w_q12, w_q21` initialized antisymmetrically `+0.35 / -0.35`!):
  - Single fused 4-channel `scatter(edge_signed1, edge_nb_odd1, edge_signed2, edge_cof2)` -> multiply by `inv_d`:
    - `edge_signed1 = a_t * c1[:, :, None]`
    - `edge_nb_odd1 = a_t * ((qs1_sum[:, :, None] - qs1_row) / w_minus[None, :, None])`
    - `edge_signed2 = a_t * c2[:, :, None]`
    - `edge_cof2 = sch[:, :, None] * edge_cof2_raw / w_minus_sqrt[None, :, None]`
  - `q1_next = g['rho_q1']*q1 + (1-g['rho_q1'])*tanh(w1_qq*q1 + w_q12*q2 + w1_qs*m_signed1 + w1_qn*m_nb_odd1 + w1_qp*q1_qam + w1_qu*tanh(0.2*u) + w1_ql*tanh(0.2*lt_info) + w1_qf*tanh(0.2*ceff))`
  - `q2_next = g['rho_q2']*q2 + (1-g['rho_q2'])*tanh(w2_qq*q2 + w_q21*q1 + w2_qs*m_signed2 + w2_qc*m_cof2 + w2_qp*q2_qam + w2_qu*tanh(0.2*u) + w2_ql*tanh(0.2*lt_info) + w2_qf*tanh(0.2*ceff))`
  - Force injection (50-step curves!):
    `force = force + (g['c_tq1']*q1_next + g['c_tq2']*q2_next).clamp(-4,4) + (g['c_tms1']*m_signed1 + g['c_tms2']*m_signed2).clamp(-4,4) + (g['c_tnb']*m_nb_odd1).clamp(-4,4) + (g['c_tcof']*m_cof2).clamp(-4,4)`

---

## 3. Experimental Protocol (Fits in ONE 90-Min Run!)
- **Frozen 8-point synthetic panel** (`B=500`, `EVAL=30261203`, same `W1..H2` cases & baselines from `weights/task34_probe.json`, adding `Apex_Q1_Cold` as reference baseline!).
- **GPU Parallelism**: STRICTLY 2 concurrent Python GPU workers (`checkpoint=training` for ALL `n`, VRAM `< 13.0 GB`!):
  - Worker A: `Apex_Q1_Cof` -> `W (2400) -> W3 (1400, warm-start from selected W) -> G (1400) -> H1 (1400) -> H2 (1200)` (`weights/task35_probe_A.json`)
  - Worker B: `Apex_Q2_Cof` -> `W (2400) -> W3 (1400, warm-start from selected W) -> G (1400) -> H1 (1400) -> H2 (1200)` (`weights/task35_probe_B.json`)
- **Hard Unit Checks (before training)**:
  1. Exact `Z_2` gauge equivariance in fp64 (`< 1e-9`) over 50 steps for BOTH `Apex_Q1_Cof` and `Apex_Q2_Cof` with random non-zero curves and weights.
  2. Real compiled Rust AVX2 1-thread benchmark (`src/bench_t35_rust.rs`, `rustc --edition=2024 -O`, runtime `#[target_feature(enable="avx2","fma")]`) on `W3 (3888, 1944, rw=8, B=500, S=6, T=50)` for `V6` (anchor), `Apex_Q1_Cof`, and `Apex_Q2_Cof`:
     - Fix `atanh8(v)` to `0.5 * (ln8(1+v) - ln8(1-v))` (clamped `[-0.99999, 0.99999]`) and verify 1-step PyTorch-vs-Rust max `|u|` diff (`< 1e-3`, target `< 1e-4`)!
     - Measure 96-bucket size BOTH uncompressed `int8` Base85 AND **delta-`int8` + zlib/LZSS + Base85** (proving total `.rs` size `< 320 KiB`, well under `512 KiB`!).

## 4. Preregistered Decision Gate
- **V9 UPGRADE GO (supersedes `Apex_Q1_Cold`)**:
  - 8-point mean gain `>= +1.70 pts/H` vs `V6` (at least `+0.16` above Task 34 `Apex_Q1_Cold = +1.5413`),
  - All groups `W, G, H > 0` and worst `G/H >= 0.0`,
  - Rust 1T `#10` projected online time `< 85 s`,
  - 96-bucket compressed `.rs` total `< 450 KiB`.
- **FALLBACK TO `Apex_Q1_Cold`**: If neither arm beats `+1.70` (or exceeds `85 s`), keep Task 34 `Apex_Q1_Cold` (`+1.5413`, `64.3 s`) for immediate 96-bucket `main_v16.rs` production.

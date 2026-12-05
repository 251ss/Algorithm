# Task 36 Brief — Full 96-Bucket `V8.5` (`Apex_Q1_Cof`) Production Training & Pure-Rust AVX2 `submission/main_v16.rs`

## 1. Architecture Locked for `main_v16.rs` (`Apex_Q1_Cof`, 76 Active Curves)
From Task 34 (`Apex_Q1_Cold`: `+1.5413`, `64.3 s`) and Task 35 (`Apex_Q1_Cof`: `+1.5317`, `W=+2.5375`, `H=+0.5697`, `5/6` wins over `Apex_Q1_Cold` on real LDPC codes, beating `jBP50` on ALL 4 `W` points `W1/W2/W3/W4`, worst `G/H=+0.0624`, real AVX2 Rust 1T `#10 = 68.31 s`, 1-step PyTorch-vs-Rust parity = `1.907e-6`):
- Lock **`Apex_Q1_Cof`** as `V8.5` for `submission/main_v16.rs`, **pruning the 12 dead `Q2`-only curves** (`rho_q1, rho_q2, rho_c1, rho_c2, c_tq1, c_tq2, c_tms1, c_tms2, w_olam1, w_olam2, w_oga1, w_oga2`) so each bucket stores ONLY the **76 active 50-step curves** (`51` V6 + `19` Apex + `6` Q1_Cof coupling curves: `c_tq, c_tms, c_tnb, c_tcof, w_olam, w_oga`) + **13 V6 scalars + 2 Apex scalars (`a_div, sigma_q0`) + 16 Q1_Cof scalar weights** (`b_c, w_c4, w_cc, w_cd, w_ce, w_cf, w_cp, w_cq, w_qc, w_qf, w_ql, w_qn, w_qp, w_qq, w_qs, w_qu`).
- Raw int8 bucket size: `76 * 54 + 31 * 2 = 4,166 B/bucket` (`390.6 KiB` raw for 96 buckets). With adjacent-bucket byte delta + tiny pure-Rust LZSS (or RFC 1951 inflate) + Base85 + ~55 KiB Rust code -> **`~280–330 KiB` total `.rs` size** (far below `512 KiB`).
- Exact 4-rule compliance: `STATES=6` i.i.d. tracks, `STEPS=50` synchronous single-write steps, `O(K)+O(M)` persistent state (`zero O(E)` state, zero MLPs, non-Bethe, zero BP/Min-Sum/bit-flip), `USE_POST=false` single-pass readout.

## 2. Exact 96-Bucket Topology Grid (Matches `main_v15.rs` Routing)
Four lengths `N in (648, 1296, 1944, 3888)`, 3 SNR segments `seg in (0=low, 1=mid, 2=high)` per `(N, K, band)`, 8 `(R, band)` families:
- `R=1/2` (`K = N/2`, `SNR_MID = 6.75`, `SEG_EDGES = [6.40, 7.25]`): `rw6, rw7, rw8, rw9` (48 buckets)
  - SNR training windows: `low=[5.8, 6.5]`, `mid=[6.3, 7.3]`, `high=[7.0, 7.9]`, full=`[5.9, 7.7]`
- `R=2/3` (`K = 2N/3`, `SNR_MID = 9.75`, `SEG_EDGES = [9.40, 10.25]`): `rw5, rw7, rw9` (36 buckets)
  - SNR training windows: `low=[8.8, 9.5]`, `mid=[9.3, 10.3]`, `high=[10.0, 10.9]`, full=`[8.9, 10.7]`
- `R=3/4` (`K = 3N/4`, `SNR_MID = 11.25`, `SEG_EDGES = [10.90, 11.75]`): `rw7` (12 buckets)
  - SNR training windows: `low=[10.2, 11.0]`, `mid=[10.8, 11.8]`, `high=[11.5, 12.4]`, full=`[10.3, 12.2]`

## 3. Hierarchical 3-Stage Curriculum (Zero `step_0` Fallbacks, ~3.5–4.5h Total on 2 GPU Workers)
Split the 8 `(R, band)` families cleanly across **2 balanced GPU workers** (`checkpoint=training` for ALL `n`, VRAM `< 12.5 GB` total):
- **Worker A** (`weights/v16_train_A.json`, 48 buckets):
  `('1/2','rw6'), ('1/2','rw7'), ('2/3','rw5'), ('2/3','rw7')`
- **Worker B** (`weights/v16_train_B.json`, 48 buckets):
  `('1/2','rw8'), ('1/2','rw9'), ('2/3','rw9'), ('3/4','rw7')`

Within each `(R, band)` family:
1. **Stage 1 — Family Foundation (mixed `N=648, 1296`, full SNR range)**:
   - Warm-start from Task 35's best `Apex_Q1_Cof` weights in `weights/task35_probe.json` (`W` for `R=1/2`, `H1` for `R=2/3`, `H2` for `R=3/4`) — preserving the already-converged `2400`-step `W` / `1400`-step `H` physics instead of starting from scratch!
   - Mix `c4` targets across `(0, 4)` and `(20, 60)` (and for `R=1/2 rw9`, ALSO include `(120, 220)` so high-`c4` `G1/G2` is rock-solid; keep `R=1/2 rw9` `c_tcof` warm-started cleanly so high-`c4` graphs stay `+0.75+`!).
   - Budget: `1200` updates (cuts `600, 1200`) for `rw6, rw7 (1/2), rw5, rw7 (2/3), rw9 (1/2)`; `600` updates for `rw8 (1/2), rw9 (2/3), rw7 (3/4)` (which are ALREADY directly trained in Task 35!).
   - Select best of `(0=init, 600, 1200)` on a 200-frame multi-length validation set.
2. **Stage 2a — Per-Length `(N, K, band)` Specialization (4 lengths: `648, 1296, 1944, 3888`, full SNR range)**:
   - Initialize `648, 1296, 1944` from Stage-1 Foundation; initialize `3888` from the selected **`1944`** model (for `R=1/2 rw8 3888`, also compare against Task 35 `Apex_Q1_Cof_W3` and start from whichever validates higher!).
   - Budget per length: `N=648`: `400` updates (`cuts 400`); `N=1296`: `400` updates (`cuts 400`); `N=1944`: `500` updates (`cuts 500`); `N=3888`: `700` updates (`cuts 350, 700`).
   - Strictly monotonic validation selection: pick `max(init, cuts...)` on 200-frame validation set (160 frames for `3888`) -> NEVER regresses below Stage 1!
3. **Stage 2b — Per-SNR-Segment `(N, K, band, seg)` Polish (`low, mid, high`)**:
   - Initialize each `seg in (0, 1, 2)` from its selected Stage-2a `(N, K, band)` model.
   - Budget: `240` updates (`cuts 240`; `180` updates for `N=3888`) focused strictly on that segment's SNR window, with lower cosine LR (`peak 1.5e-3 -> tail 1.5e-4`), strictly monotonic selection `max(parent_length_model, seg_polish)` on 200-frame validation (`160` frames for `3888`).
   - Every completed stage/bucket persists atomically to `weights/v16_train_{A,B}.json` so resume is 100% lossless!

## 4. Phase 36A Deliverable (This `dsh` Turn — Code + Smoke ONLY, ~10 min)
1. Write `src/train_v16.py` implementing:
   - Clean 76-curve `Apex_Q1_Cof` model (exact same forward math as `probe_t35.py`'s `Apex_Q1_Cof`, verified `max_abs_diff = 0.0` against `probe_t35.py`!),
   - `--worker A|B` running Stages 1 -> 2a -> 2b for its 4 families (48 buckets) with resume-safe shard saves (`weights/v16_train_{A,B}.json`),
   - `--merge` combining A + B into `weights/params_v16.json` (canonical 96-bucket schema with full float32 + quantized int8 curves/scalars and training metadata).
2. Run a **30-second smoke test** (`--smoke`):
   - Verify `train_v16.Model` matches `probe_t35.Model('Apex_Q1_Cof')` to `0.0` diff on `W1`,
   - Verify 10 training updates + save + reload + monotonic selection on 1 tiny `(648, 324, rw7)` bucket with CUDA graphs & `checkpoint=training`,
   - Verify no protected files were modified.
3. Do **NOT** launch the multi-hour training inside `dsh` — return exact CLI commands for Worker A, Worker B, and `--merge` so I run them locally without any `ECONNRESET` risk!

# Task 25 Phase 0.5 Probe Report

Status: `complete`. Synthetic-only; no public37 or publish artifacts were read.
Persisted Part A (24 points) and Part B baselines (v12/v13/jBP50/djBP500/ML/S0/M1) were reused; this run added P1-P4 only.

## Part A: 24-Point Ceiling Diagnosis

| N | R | rw | SNR | v12 e/score | v13 e/score | jBP50 e/score | djBP500 e/score | ML upper | v13 suboptimal share |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 648 | 0.5000 | 9 | 6.50 | 8408 / 12.85 | 7898 / 13.12 | 8119 / 13.00 | 7378 / 13.42 | 39.54 | 0.920 |
| 648 | 0.5000 | 9 | 7.20 | 1806 / 19.53 | 1103 / 21.67 | 1755 / 19.65 | 875 / 22.68 | 41.68 | 0.725 |
| 648 | 0.5000 | 9 | 8.00 | 15 / 40.33 | 3 / 47.32 | 53 / 34.85 | 24 / 38.29 | 49.08 | 0.333 |
| 1296 | 0.5000 | 9 | 5.80 | 39219 / 9.17 | 36772 / 9.45 | 35762 / 9.57 | 35409 / 9.61 | 47.32 | 0.989 |
| 1296 | 0.5000 | 9 | 6.50 | 13354 / 13.85 | 11540 / 14.48 | 11010 / 14.69 | 9389 / 15.38 | 39.08 | 0.821 |
| 1296 | 0.5000 | 9 | 7.20 | 989 / 25.15 | 826 / 25.94 | 929 / 25.43 | 310 / 30.19 | 41.88 | 0.394 |
| 1296 | 0.5000 | 9 | 8.00 | 14 / 43.64 | 9 / 45.56 | 9 / 45.56 | 9 / 45.56 | 45.56 | 0.000 |
| 3888 | 0.5000 | 9 | 6.50 | 30329 / 15.06 | 24395 / 16.00 | 16940 / 17.59 | 12728 / 18.83 | 39.42 | 0.617 |
| 3888 | 0.5000 | 9 | 7.20 | 123 / 38.98 | 103 / 39.75 | 85 / 40.58 | 85 / 40.58 | 40.69 | 0.176 |
| 3888 | 0.5000 | 9 | 8.00 | 43 / 43.54 | 33 / 44.69 | 31 / 44.96 | 31 / 44.96 | 44.96 | 0.061 |
| 1296 | 0.5000 | 6 | 5.80 | 8546 / 15.79 | 7705 / 16.24 | 5872 / 17.42 | 5653 / 17.58 | 20.00 | 0.262 |
| 1296 | 0.5000 | 7 | 6.50 | 1119 / 24.62 | 1318 / 23.91 | 942 / 25.36 | 702 / 26.64 | 28.65 | 0.130 |
| 1296 | 0.6667 | 5 | 9.00 | 10709 / 16.06 | 10711 / 16.06 | 10438 / 16.17 | 10438 / 16.17 | 16.96 | 0.184 |
| 1296 | 0.6667 | 5 | 9.80 | 5883 / 18.66 | 5772 / 18.74 | 5619 / 18.86 | 5620 / 18.86 | 19.32 | 0.120 |
| 1296 | 0.6667 | 5 | 11.00 | 1535 / 24.49 | 1522 / 24.53 | 1472 / 24.68 | 1472 / 24.68 | 24.78 | 0.042 |
| 1296 | 0.6667 | 7 | 9.00 | 5833 / 18.70 | 5622 / 18.86 | 5092 / 19.29 | 5059 / 19.31 | 20.77 | 0.284 |
| 1296 | 0.6667 | 7 | 9.80 | 1447 / 24.75 | 1369 / 24.99 | 1290 / 25.25 | 1287 / 25.26 | 25.72 | 0.086 |
| 1296 | 0.6667 | 7 | 11.00 | 220 / 32.93 | 193 / 33.50 | 193 / 33.50 | 192 / 33.52 | 33.78 | 0.044 |
| 1296 | 0.6667 | 9 | 9.00 | 2767 / 21.93 | 2455 / 22.45 | 1931 / 23.50 | 1623 / 24.25 | 27.70 | 0.274 |
| 1296 | 0.6667 | 9 | 9.80 | 233 / 32.68 | 215 / 33.03 | 243 / 32.50 | 231 / 32.72 | 33.50 | 0.067 |
| 1296 | 0.6667 | 9 | 11.00 | 29 / 41.73 | 29 / 41.73 | 29 / 41.73 | 29 / 41.73 | 41.73 | 0.000 |
| 1296 | 0.7500 | 7 | 10.50 | 6801 / 18.54 | 6907 / 18.47 | 6481 / 18.75 | 6482 / 18.75 | 19.08 | 0.119 |
| 1296 | 0.7500 | 7 | 11.30 | 2708 / 22.54 | 2679 / 22.59 | 2584 / 22.74 | 2584 / 22.74 | 23.09 | 0.099 |
| 1296 | 0.7500 | 7 | 12.50 | 346 / 31.48 | 320 / 31.81 | 329 / 31.69 | 328 / 31.71 | 31.98 | 0.044 |

At `648/rw9/8.0 dB`, the persisted diagnostic measured `|u| mean=133.56`, tanh saturation=0.999987, distinct_codewords_mean=1.022`. This is evidence of saturation and trajectory collapse, not a claim that saturation is the only cause.

## Part B: P1-P4 Unified Seven-Point Comparison

Each learned cell is `Eq.(8) score / distinct_codewords_mean`; all learned candidates use six independent trajectories, one shared formula/table, and 50 synchronous full-vector updates.

| Point | v12 | v13 | jBP50 | djBP500 | ML | S0 | M1 | P1 | P2 | P2 incumbent | M4a_bSB | M4a_dSB | M4b_LQA | M5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| N1296 rw9 @6.50 | 13.52 | 14.04 | 14.38 | 15.02 | 39.92 | 13.93 / D=3.09 | 14.00 / D=3.17 | 14.08 / D=3.13 | 13.01 / D=4.45 | 133f / Δ=+9.128 | 8.21 / D=6.00 | 5.78 / D=6.00 | 7.41 / D=6.00 | 14.07 |
| N1296 rw9 @7.20 | 25.80 | 26.21 | 25.82 | 30.84 | 42.10 | 26.54 / D=1.18 | 27.05 / D=1.20 | 26.21 / D=1.20 | 24.30 / D=1.63 | 24f / Δ=+0.923 | 8.86 / D=6.00 | 6.09 / D=6.00 | 7.88 / D=6.00 | 26.18 |
| N1296 rw9 @8.00 | 42.32 | 43.34 | 43.34 | 43.34 | 44.31 | 43.97 / D=1.00 | 43.97 / D=1.00 | 43.97 / D=1.00 | 43.06 / D=1.03 | 1f / Δ=+0.001 | 9.99 / D=6.00 | 6.53 / D=6.00 | 8.73 / D=6.00 | 43.64 |
| N648 rw9 @6.50 | 13.04 | 13.53 | 13.29 | 13.72 | 40.05 | 13.31 / D=3.03 | 13.30 / D=3.07 | 13.37 / D=3.05 | 12.56 / D=4.07 | 171f / Δ=+11.323 | 8.19 / D=6.00 | 5.81 / D=6.00 | 7.51 / D=6.00 | 13.36 |
| N648 rw9 @7.20 | 20.18 | 21.60 | 21.30 | 24.01 | 41.30 | 21.61 / D=1.44 | 21.30 / D=1.48 | 21.28 / D=1.47 | 20.25 / D=1.88 | 26f / Δ=+2.166 | 8.99 / D=6.00 | 6.16 / D=6.00 | 8.09 / D=6.00 | 21.26 |
| N648 rw9 @8.00 | 34.24 | 43.64 | 45.11 | 45.11 | 46.07 | 45.11 / D=1.01 | 45.11 / D=1.01 | 45.11 / D=1.01 | 44.31 / D=1.04 | 1f / Δ=+0.001 | 10.18 / D=6.00 | 6.57 / D=6.00 | 9.03 / D=6.00 | 46.07 |
| N1296 rw8 @6.82 | 22.75 | 26.38 | 25.89 | 28.70 | 34.46 | 26.31 / D=1.26 | 27.06 / D=1.26 | 26.88 / D=1.26 | 22.56 / D=2.20 | 25f / Δ=+0.905 | 8.69 / D=6.00 | 5.96 / D=6.00 | 7.78 / D=6.00 | 26.90 |

### P1 Step-0 Gate
`passed=True`; P1 zero residuals were compared against the reconstructed M1 warm start at 7.2 and 8.0 dB before P1 training.

### Training Receipts
| Variant | Updates | Seconds | First loss | Last loss |
|---|---:|---:|---:|---:|
| M1_warm_start_rebuild | 150/150 | 288.9 | -2.737988233566284 | -7.890729904174805 |
| P1 | 150/150 | 433.6 | -2.5051660537719727 | -7.892423152923584 |
| P2 | 150/150 | 292.4 | -2.4349355697631836 | -4.688194751739502 |
| M4a_bSB | 150/150 | 66.2 | -1.6483123302459717 | -1.8065059185028076 |
| M4a_dSB | 150/150 | 66.8 | -1.2201735973358154 | -1.2806307077407837 |
| M4b_LQA | 150/150 | 76.0 | -1.6715160608291626 | -1.8158435821533203 |

### P4 Runtime Estimate
Calibration uses recorded v12 `1.14 s -> 23.8 s` and v13 `2.91 s -> 69.5 s` local-to-online multipliers; this is an estimate, not a native Rust benchmark. Target is online `< 50 s` on `3888/rw9/B=500`.

| Variant | CPU B=8 | CPU B=500 | Online peak estimate | <50 s |
|---|---:|---:|---:|---:|
| M1 | 1.768 | 110.5 | 2639.5 | False |
| P1 | 2.341 | 146.3 | 3494.3 | False |
| P2 | 2.035 | 127.2 | 3038.1 | False |

## Recommendation

Recommend `P1` as the Task 25 synchronous main architecture on this finite synthetic panel (`22786` aggregate information-bit errors across seven points).
P1 is the conservative residual candidate; P2 is retained only when its waterfall gain and incumbent diagnostics outweigh its stronger initialization and melt dynamics. P3 is a research branch, not the default online architecture, unless its aggregate score and runtime both win.
P4 selects `P1` before one non-iterative ML-energy update; the measured estimate winner is `M1` with no online target claim beyond the calibration model.
All score gaps are finite synthetic-panel evidence. They do not establish global optimality, online leaderboard gain, or generalization to public inputs.

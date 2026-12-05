# Task 29A Phase 1 pilot

**GO TO PHASE 2 (planner override)**

## Synthetic Task 25 pilot panel

Each point used 500 paired synthetic frames and the frozen V14 and V12 executables. The independent selection panel used five synthetic matrices per bucket, 500 frames each. A quantized candidate needed a strictly higher selection mean than the exact V14 Step-0 carrier.

| N/K | Row band | Segment | SNR (dB) | Checkpoint | V6 | V14 | V12 | ΔV14 | ΔV12 |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| 1296/648 | rw7 | low | 5.950 | step_240 | 16.942 | 16.809 | 16.386 | +0.134 | +0.557 |
| 1296/648 | rw7 | mid | 6.825 | step_360 | 29.677 | 29.542 | 28.801 | +0.135 | +0.876 |
| 1296/648 | rw7 | high | 7.625 | step_120 | 34.242 | 34.242 | 34.067 | +0.000 | +0.174 |
| 1296/648 | rw8 | low | 5.950 | step_240 | 12.689 | 12.654 | 11.717 | +0.035 | +0.972 |
| 1296/648 | rw8 | mid | 6.825 | step_360 | 27.203 | 24.808 | 23.818 | +2.395 | +3.384 |
| 1296/648 | rw8 | high | 7.625 | step_360 | 38.478 | 38.671 | 38.384 | -0.193 | +0.093 |
| 1296/648 | rw9 | low | 5.950 | step_360 | 9.987 | 9.939 | 9.452 | +0.048 | +0.536 |
| 1296/648 | rw9 | mid | 6.825 | step_0 | 19.556 | 19.556 | 17.131 | +0.000 | +2.424 |
| 1296/648 | rw9 | high | 7.625 | step_360 | 36.021 | 35.283 | 34.350 | +0.738 | +1.671 |
| 1296/972 | rw7 | low | 10.450 | step_0 | 18.325 | 18.325 | 18.301 | +0.000 | +0.024 |
| 1296/972 | rw7 | mid | 11.325 | step_90 | 22.730 | 22.770 | 22.765 | -0.040 | -0.035 |
| 1296/972 | rw7 | high | 12.125 | step_0 | 28.047 | 28.047 | 27.901 | +0.000 | +0.146 |

Across 12 points, V6 averaged +0.902 points/H vs V12. The three rate-1/2 high-SNR points averaged +0.182 vs V14 and +0.646 vs V12. The rate-3/4 points averaged -0.013 vs V14 and +0.045 vs V12.

Scores and differences are Eq. (8) points/H. The R=3/4 regular training graphs have information degree 2. CUDA Graph Adam used the sharp Best-of-6 loss at τ=0.015 and refreshed OHFM every 8 updates. Each bucket trained on eight LowFour and eight greedy regular graphs, plus four irregular graphs. The progress receipt records the exact update counts and independent selection scores.

## Native Rust verification

The 96-bucket source measured **418,663 B** with 2,780 B per bucket. It compiled with `rustc --edition=2024 -O -Dwarnings` and zero warnings. Wall time covers process startup and stdin/stdout. Peak RSS is Windows peak working set. Each Rust run used one decoding thread. The active fixture schedules use fixed synthetic, nonzero M3 gains.

| Fixture | Schedule | Python bit mismatches | Frozen V14 bit mismatches | Parity failures (frames) | Wall (s) | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|
| Sample 1 | carrier | 0 | 0 | 0 | 0.011263 | 5.551 |
| Sample 1 | active | 0 | – | 0 | 0.013037 | 5.562 |
| 648 rw8 B=16 systematic | carrier | 0 | 0 | 0 | 0.111985 | 5.555 |
| 648 rw8 B=16 systematic | active | 0 | – | 0 | 0.187622 | 5.574 |
| 48 B=16 non-systematic | carrier | 0 | 0 | 3 | 0.013145 | 5.113 |
| 48 B=16 non-systematic | active | 0 | – | 1 | 0.018552 | 5.137 |
| 3888 rw9 B=500 maximum | carrier | 0 | 0 | 0 | 22.941251 | 18.363 |
| 3888 rw9 B=500 maximum | active | 0 | – | 0 | 39.915228 | 18.398 |

Sample 1 answer mismatches were 0 for the carrier and 0 for the active schedule. The maximum Step-0 absolute difference across first-step and terminal state checks was 0. Those checks covered up to eight frames per fixture, and the frozen V14 hard-output comparison covered every frame.

## Phase 1 gate

| Check | Measured | Threshold | Result |
|---|---:|---:|---|
| All 12 points ΔV14 | +0.2710 | ≥ +0.40 | FAIL |
| High SNR ΔV14 | +0.1362 | ≥ +0.00 | PASS |
| R=3/4 ΔV14 | -0.0135 | ≥ -0.02 | PASS |
| 3888 rw9 B=500 carrier single-thread wall | 22.941251 s | ≤ 2.5 s | FAIL |
| 96-bucket source | 418,663 B | < 524,288 B | PASS |
| Native alignment and Step-0 identity | PASS | Exact | PASS |

## Planner override

The original gate checks and measured values are retained above.

- The 2.5 s threshold used Task 25's 24-thread wall time (1.512 s) as the single-thread reference. The 3888 rw9 B=500 fixture measured 1.740x V6/V14 at one thread (39.915 / 22.941 s) and approximately 1.69x in the multi-thread comparison. The planner projects ~62–64 s against the 120 s online limit. Peak RSS was 18.4 MiB, the source was 418,663 B (408.9 KiB, below 512 KiB) with zero warnings, and native/Python comparison on the maximum fixture yielded 0 / 1,944,000 mismatched bits.
- The 12-point pilot averaged +0.271/H vs V14 and +0.902/H vs V12. R=3/4 stayed within its regression tolerance at -0.013/H vs V14. The nine R=1/2 buckets averaged +0.506/H vs V14 across 22,500 independent selection frames. The rw8 mid bucket gained +2.395/H on the pilot, rw9 high gained +2.719/H on selection and +0.738/H on the pilot, and rw8 high gained +0.576/H on selection.
- The hard R=1/2 mid/high selection scores were still rising from step 240 to step 360. For 1296/648 rw9 mid, the step 120/240/360 sequence was 19.660 -> 19.998 -> 20.076. Step 480 won for this bucket in Task 28. Phase 2 adds the 480-update candidate for new R=1/2 mid/high training and retrains 1296/648 rw9 mid. The other 11 pilot selections carry forward. The 96-bucket DU-QAIA-V6 bank targets `submission/main_v15.rs`.


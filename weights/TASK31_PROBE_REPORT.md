# Task 31 Phase 0 — Full-strength QAIA architecture probe

**Verdict: NO-GO.** The synthetic panel has 500 frames per point.

V6, jBP50, jBP200 and the finite-candidate ML reference come from `task30_probe.json`. Higher Eq. (8) scores indicate fewer information-bit errors.

W1 zero-residual V7A and V7B matched V6 exactly over 500 frames. Each had 465 information-bit errors and 30.19183316 pts/H. The native V6 frame-error vector matched the frozen receipt.

## Eight-point panel

| Point | c4 | V6 | jBP50 | jBP200 | ML_upper | V7A | V7B | V7C | V7D |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W1 | 0 | 30.1918 | 31.9248 | 35.1345 | 35.2827 | 30.6650 | 30.0359 | 31.0231 | 22.0134 |
| W2 | 1 | 21.1926 | 22.8809 | 24.1329 | 27.8545 | 21.1732 | 21.7509 | 21.3287 | 16.0648 |
| W3 | 0 | 18.0631 | 19.8923 | 21.2191 | 31.9809 | 17.2139 | 17.5963 | 15.9693 | 12.2139 |
| W4 | 4 | 34.6915 | 38.4779 | 38.4779 | 38.4779 | 34.5364 | 38.4779 | 38.2930 | 21.9457 |
| G1 | 180 | 16.3191 | 15.8379 | 16.1590 | 39.0849 | 16.6819 | 16.5009 | 16.3606 | 15.8792 |
| G2 | 180 | 17.4644 | 18.0289 | 19.3478 | 39.9203 | 17.9655 | 17.8660 | 18.4816 | 17.4667 |
| H1 | 5 | 25.1033 | 26.9199 | 27.3566 | 29.1450 | 25.1788 | 25.6471 | 26.3073 | 26.0651 |
| H2 | 2 | 19.0613 | 19.2396 | 19.2396 | 20.1682 | 19.0126 | 19.0714 | 19.0805 | 19.0666 |

## Candidate comparison

The error columns give total information-bit errors, frames with more than 20 errors, and mean distinct terminal information-bit decisions.

| Arm | Point | Δ V6 | Δ jBP50 | Δ jBP200 | Info errors | Catastrophic | D |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V7A | W1 | +0.4732 | -1.2598 | -4.4695 | 417 | 3 | 1.124 |
| V7A | W2 | -0.0194 | -1.7077 | -2.9597 | 2473 | 27 | 1.828 |
| V7A | W3 | -0.8492 | -2.6785 | -4.0052 | 18462 | 94 | 2.862 |
| V7A | W4 | -0.1551 | -3.9415 | -3.9415 | 57 | 1 | 1.042 |
| V7A | G1 | +0.3628 | +0.8439 | +0.5229 | 3478 | 86 | 2.510 |
| V7A | G2 | +0.5011 | -0.0634 | -1.3823 | 5176 | 69 | 2.240 |
| V7A | H1 | +0.0755 | -1.7411 | -2.1778 | 1311 | 14 | 1.694 |
| V7A | H2 | -0.0487 | -0.2270 | -0.2270 | 9151 | 179 | 3.960 |
| V7B | W1 | -0.1559 | -1.8889 | -5.0986 | 482 | 4 | 1.136 |
| V7B | W2 | +0.5583 | -1.1300 | -2.3820 | 2165 | 25 | 1.858 |
| V7B | W3 | -0.4668 | -2.2961 | -3.6229 | 16906 | 97 | 3.006 |
| V7B | W4 | +3.7863 | +0.0000 | +0.0000 | 23 | 0 | 1.064 |
| V7B | G1 | +0.1818 | +0.6630 | +0.3419 | 3626 | 86 | 2.462 |
| V7B | G2 | +0.4015 | -0.1629 | -1.4818 | 5296 | 66 | 2.206 |
| V7B | H1 | +0.5438 | -1.2728 | -1.7096 | 1177 | 14 | 1.848 |
| V7B | H2 | +0.0101 | -0.1682 | -0.1682 | 9028 | 185 | 4.266 |
| V7C | W1 | +0.8312 | -0.9018 | -4.1114 | 384 | 2 | 1.222 |
| V7C | W2 | +0.1362 | -1.5521 | -2.8041 | 2386 | 21 | 2.072 |
| V7C | W3 | -2.0938 | -3.9231 | -5.2499 | 24589 | 114 | 3.464 |
| V7C | W4 | +3.6015 | -0.1848 | -0.1848 | 24 | 0 | 1.082 |
| V7C | G1 | +0.0415 | +0.5227 | +0.2017 | 3745 | 92 | 2.574 |
| V7C | G2 | +1.0172 | +0.4528 | -0.8662 | 4596 | 60 | 2.382 |
| V7C | H1 | +1.2040 | -0.6126 | -1.0493 | 1011 | 10 | 1.466 |
| V7C | H2 | +0.0192 | -0.1591 | -0.1591 | 9009 | 177 | 2.910 |
| V7D | W1 | -8.1784 | -9.9114 | -13.1211 | 3057 | 27 | 4.348 |
| V7D | W2 | -5.1278 | -6.8161 | -8.0681 | 8018 | 104 | 4.720 |
| V7D | W3 | -5.8492 | -7.6785 | -9.0052 | 58382 | 319 | 5.862 |
| V7D | W4 | -12.7458 | -16.5321 | -16.5321 | 1035 | 17 | 4.088 |
| V7D | G1 | -0.4398 | +0.0413 | -0.2797 | 4184 | 97 | 2.912 |
| V7D | G2 | +0.0022 | -0.5622 | -1.8811 | 5806 | 77 | 2.800 |
| V7D | H1 | +0.9618 | -0.8548 | -1.2916 | 1069 | 8 | 2.094 |
| V7D | H2 | +0.0053 | -0.1730 | -0.1730 | 9038 | 174 | 3.348 |

## Preregistered gate

| Arm | All | W | G | H | Worst G/H | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| V7A | +0.0425 | -0.1376 | +0.4319 | +0.0134 | -0.0487 | NO-GO |
| V7B | +0.6074 | +0.9305 | +0.2917 | +0.2769 | +0.0101 | NO-GO |
| V7C | +0.5946 | +0.6188 | +0.5294 | +0.6116 | +0.0192 | NO-GO |
| V7D | -3.9215 | -7.9753 | -0.2188 | +0.4835 | -0.4398 | NO-GO |

**V7B** had the highest mean gain (+0.6074 pts/H). The largest point gain was +3.7863 on W4 with V7B.

## Readout+ ablation

Readout+ adds four terminal consensus candidates. The N-spin arm also ranks six raw N-spin candidates with a 200-unit penalty per failed parity check.

| Arm | Mean Δ | Min Δ | Max Δ | Frames with higher likelihood |
| --- | --- | --- | --- | --- |
| V6 | +0.0023 | -0.0106 | +0.0277 | 85 |
| V7B | +0.0002 | -0.0060 | +0.0132 | 36 |

## W1 X-ray

The table uses all 128 frames with a frozen V6 error. Each cell gives mean information errors per track and mean |u|.

| Step | V6 | V7A | V7B | V7C | V7D |
| --- | --- | --- | --- | --- | --- |
| 1 | 216.255 / 2.105 | 215.785 / 2.006 | 204.650 / 2.017 | 194.487 / 2.204 | 147.818 / 3.793 |
| 10 | 106.862 / 4.919 | 99.534 / 5.487 | 92.365 / 5.694 | 53.474 / 11.012 | 456.979 / 3.787 |
| 18 | — | 155.027 / 3.064 | 87.126 / 8.529 | 29.866 / 24.153 | 168.908 / 6.826 |
| 19 | — | 289.658 / 2.257 | 432.026 / 3.396 | 28.654 / 23.097 | 148.600 / 6.754 |
| 20 | 714.250 / 2.779 | 326.604 / 1.961 | 791.385 / 3.964 | 27.227 / 21.939 | 134.891 / 6.926 |
| 30 | 19.958 / 10.833 | 39.549 / 6.436 | 12.871 / 13.889 | 169.342 / 7.793 | 93.607 / 13.579 |
| 40 | 4.764 / 20.545 | 5.611 / 19.501 | 558.880 / 2.586 | 7.770 / 23.825 | 208.318 / 3.691 |
| 50 | 4.182 / 79.653 | 4.029 / 30.865 | 3.451 / 25.604 | 5.749 / 26.355 | 127.966 / 22.916 |

| Arm | Spin flips 18→19 | Spin flips 19→20 |
| --- | --- | --- |
| V7A | 15.80% | 9.73% |
| V7B | 38.25% | 40.80% |
| V7C | 0.31% | 0.47% |
| V7D | 4.52% | 3.20% |

## W3 timing and 96-bucket projection

Each trial uses eight frames and six tracks. CPU uses one PyTorch thread. The #10 estimate scales 59.2 s by the CPU recurrence ratio. The FLOP ratio counts scalar and transcendental operations equally and counts each affine MAC as two FLOPs. The size projection covers the quantized parameter payload.

| Arm | GPU ms/step | CPU ms/step | #10 s | FLOP ratio | Params/bucket | 96-bucket KiB |
| --- | --- | --- | --- | --- | --- | --- |
| V6 | 0.6989 | 40.5756 | 59.20 | 1.000 | 2563 | 260.62 |
| V7A | 0.7594 | 43.3306 | 63.22 | 1.090 | 2766 | 281.44 |
| V7B | 1.0253 | 58.5093 | 85.37 | 2.964 | 3306 | 374.06 |
| V7C | 1.0803 | 61.8127 | 90.19 | 3.038 | 3406 | 384.19 |
| V7D | 1.2078 | 78.2864 | 114.22 | 4.643 | 3346 | 377.25 |

## Irregular-column elimination

The identity-tail check retained systematic elimination at both sizes. Each fixture had one degree-one information column and 200 re-encoded words with zero parity violations.

| N/K | SNR | Old systematic fallback | New systematic path | Syndrome failures |
| --- | --- | --- | --- | --- |
| 1944/972 | 6.0 | True | True | 0 |
| 1296/864 | 9.0 | True | True | 0 |

## Training and recurrence

Each CUDA-Graph fit uses AdamW, gradient clip 2.0, and best-of-six hybrid loss with temperature 0.018. OHFM refreshes the 256-frame pool every eight updates. Checkpoint selection uses separate synthetic graphs of 250 frames each.

Each recurrence uses six independent trajectories, 50 synchronous spin writes, full `2*atanh` and analytic `dual_excluding` TAP. Persistent state is per node and per check. Row-edge values are step-local temporaries. Readout ranks terminal candidates in one pass.

| Fit | Updates | Selected | Selection mean | OHFM failures | Seconds |
| --- | --- | --- | --- | --- | --- |
| V7A_W | 1200 | 1200 | 20.5191 | 2396 | 236.6 |
| V7A_G | 1200 | 400 | 16.2739 | 2400 | 248.6 |
| V7A_H1 | 1200 | 1200 | 22.0883 | 2400 | 248.3 |
| V7A_H2 | 1200 | 800 | 18.7965 | 1800 | 234.7 |
| V7B_W | 1200 | 800 | 20.9747 | 2400 | 335.6 |
| V7B_G | 1200 | 400 | 16.3796 | 2400 | 352.3 |
| V7B_H1 | 1200 | 400 | 22.2205 | 2400 | 368.1 |
| V7B_H2 | 1200 | 400 | 18.8019 | 1800 | 353.9 |
| V7C_W | 1600 | 400 | 20.3572 | 3196 | 472.6 |
| V7C_G | 1600 | 1600 | 16.3083 | 3200 | 491.4 |
| V7C_H1 | 1600 | 1600 | 22.7928 | 3200 | 493.5 |
| V7C_H2 | 1600 | 1200 | 18.7805 | 2400 | 474.9 |
| V7D_W | 1600 | 400 | 17.2547 | 3200 | 496.3 |
| V7D_G | 1600 | 800 | 15.9206 | 3200 | 507.9 |
| V7D_H1 | 1600 | 1600 | 22.4765 | 3200 | 518.2 |
| V7D_H2 | 1600 | 1600 | 18.8170 | 2400 | 489.5 |

## Diagnosis

**Gate arithmetic.** The breakthrough tier needs `+1.80` overall (or `W >= +2.20` with `G >= +1.00`) and `min(G,H) >= -0.25`; the strong tier needs `+1.00` overall with all three groups positive. Both additionally require `< 480 KiB` and a projected `#10` below `95 s` (breakthrough) or `90 s` (strong).

| Arm | Overall | W | G | H | Worst G/H | #10 s | 96-bucket KiB | Binding failure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V7A | +0.0425 | -0.1376 | +0.4319 | +0.0134 | -0.0487 | 63.22 | 281.44 | overall; negative W |
| V7B | +0.6074 | +0.9305 | +0.2917 | +0.2769 | +0.0101 | 85.37 | 374.06 | overall (+0.61 vs +1.00) |
| V7C | +0.5946 | +0.6188 | +0.5294 | +0.6116 | +0.0192 | 90.19 | 384.19 | overall; timing 90.19 s |
| V7D | -3.9215 | -7.9753 | -0.2188 | +0.4835 | -0.4398 | 114.22 | 377.25 | overall; timing; W group |

Only V7B is close: it clears timing, size and the non-W floor, and misses the strong tier by `0.39` points/H. Its gain is concentrated at one point (`W4 +3.7863`, 57 -> 23 information errors, i.e. the frozen finite-candidate ML ceiling), while W3 regresses `-0.4668` at `N = 3888` (length generalisation).

**Mechanism attribution** (paired means in points/H, all eight points):

- `M2_stable` check/node MLPs (`V7B - V7A`) = **+0.5649**, the largest single gain: `W4 +3.9415`, `W2 +0.5777`, `W3 +0.3824`, `H1 +0.4683`, paid for by `W1 -0.6291`, `G1 -0.1810`, `G2 -0.0995`.
- Cold start + `dSB` (`V7C - V7B`) = `-0.0128`: it buys `W1 +0.9872`, `G2 +0.6156`, `H1 +0.6602` and gives back `W3 -1.6270`, `W2 -0.4222`.
- Full `N`-spin (`V7D - V7B`) = `-4.5289`: only `H1 +0.4180` is material; the W group loses `-7.98`.
- `NB-HVP + PreCav + Div + QAM` alone (`V7A - V6`) = `+0.0425`, with `W1 +0.4732` and `G2 +0.5011` offset by `W3 -0.8492`.

**W1 inversion X-ray.** `V6` bounces to `714.3` mean errors at step 20. `V7A` damps that bounce (`155.0 -> 289.7 -> 326.6` at steps 18/19/20) and reaches `4.03` terminal errors. `V7B` keeps an even sharper inversion (`87.1 -> 432.0 -> 791.4`) plus a second late bounce at step 40 (`558.9`), and repairs it inside the last two supervised steps to `3.45`. `V7C` almost removes the inversion (`0.31%` spin flips 18->19, `28.7 -> 27.2` errors) but ends at `5.75` cohort errors, worse than `V6`'s `4.18`. Trajectory diversity is therefore not the driver: `D` on W1 moves `1.116 (V6) -> 1.124 -> 1.136 -> 1.222 (V7C)`, and only `V7D` reaches `4.348`, at `-8.18` points/H. Terminal `|u|` on the cohort falls from `79.65 (V6)` to `30.87 / 25.60 / 26.36 / 22.92`, so the late supervision replaces the `V6` magnitude blow-up with a controlled terminal read-out rather than a new basin.

**Ablations.** `Readout+` is worth `+0.0023` mean on `V6` (min `-0.0106`) and `+0.0002` on `V7B` (min `-0.0060`): one non-iterative consensus pass does not move the panel. The identity-tail `eliminate()` fix takes both irregular-column fixtures through the systematic path with zero syndrome failures, closing the `2.9–6.6` points/H fallback loss, but this panel does not exercise that path.

**Compliance.** Six independent tracks, 50 synchronous single-write steps, strictly `O(K)/O(N)` node plus `O(M)` check persistent state, zero `O(E)` persistent state, non-Bethe, no BP/Min-Sum/bit-flip in the candidate recurrence or readout. All data are synthetic (`TRAIN/SELECT/EVAL = 31261201/31261202/30261203`); no `publish*` input was read or evaluated.


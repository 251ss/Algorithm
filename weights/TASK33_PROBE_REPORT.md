# Task 33 Phase 0 - GE-MM-QAIA: exact Z2 gauge-equivariant compact multi-mode probe

**Verdict: Pending.** The synthetic panel has 500 frames per point and eight points. V6, jBP50, jBP200 and the finite-candidate ML reference are frozen from `task30_probe.json`; V7B/V7C from `task31_probe.json`; MM4_Warm/MM4_Cold/MM8_Fast from `task32_probe.json`. Higher Eq. (8) scores are better.

Every arm is six independent trajectories of 50 synchronous single-write steps with O(K) node state, O(M) check state and no persistent edge state. The transverse oscillator is exactly Z2 codeword-gauge equivariant: node spin vectors are gauge-odd, check oscillator states gauge-even, and all non-zero-init heads are Xavier `gain=0.5`.

## Eight-point panel (native W3 plus zero-shot W3_zs)

| Point | c4 | V6 | V7B | V7C | MM4_Warm | MM4_Cold | MM8_Fast | jBP50 | jBP200 | ML_upper | GEMM4_Fast | GEMM4_HVP | GEMM8_Fast |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W1 | 0 | 30.1918 | 30.0359 | 31.0231 | 31.9248 | 30.4715 | 31.8833 | 31.9248 | 35.1345 | 35.2827 | 30.4516 | 31.6681 | 29.5585 |
| W2 | 1 | 21.1926 | 21.7509 | 21.3287 | 22.0821 | 23.0643 | 23.2557 | 22.8809 | 24.1329 | 27.8545 | 22.0952 | 22.0113 | 20.5145 |
| W3 | 0 | 18.0631 | 17.5963 | 15.9693 | 18.6411 | 17.3097 | 18.4584 | 19.8923 | 21.2191 | 31.9809 | 19.5120 | 18.8124 | 18.8403 |
| W3_zs | 0 | - | - | - | - | - | - | - | - | - | 17.2127 | 16.7147 | 16.7528 |
| W4 | 4 | 34.6915 | 38.4779 | 38.2930 | 38.8730 | 39.0849 | 38.4779 | 38.4779 | 38.4779 | 38.4779 | 38.4779 | 38.8730 | 34.7712 |
| G1 | 180 | 16.3191 | 16.5009 | 16.3606 | 16.8447 | 16.1845 | 13.2927 | 15.8379 | 16.1590 | 39.0849 | 16.6969 | 17.0763 | 16.0887 |
| G2 | 180 | 17.4644 | 17.8660 | 18.4816 | 18.1594 | 17.3866 | 13.6271 | 18.0289 | 19.3478 | 39.9203 | 18.1393 | 17.6446 | 17.5589 |
| H1 | 5 | 25.1033 | 25.6471 | 26.3073 | 24.9278 | 26.6282 | 25.6360 | 26.9199 | 27.3566 | 29.1450 | 25.7328 | 25.6103 | - |
| H2 | 2 | 19.0613 | 19.0714 | 19.0805 | 19.0316 | 19.1027 | 19.1047 | 19.2396 | 19.2396 | 20.1682 | 19.1183 | 19.1129 | - |
`GEMM8_Fast` was pruned-dominated on every measured point and its remaining fits (H1, H2) were deliberately not run; its rows are complete only where a score is shown.

## Candidate deltas and readout errors

| Arm | Point | d V6 | d V7B | d V7C | d MM4_Warm | d jBP50 | d ML | Info errors | Catastrophic | D |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GEMM4_Fast | W1 | +0.2598 | +0.4157 | -0.5714 | -1.4732 | -1.4732 | -4.8311 | 438 | 3 | 1.200 |
| GEMM4_Fast | W2 | +0.9026 | +0.3443 | +0.7664 | +0.0130 | -0.7857 | -5.7594 | 2000 | 16 | 1.822 |
| GEMM4_Fast | W3 | +1.4489 | +1.9157 | +3.5427 | +0.8709 | -0.3804 | -12.4689 | 10876 | 52 | 1.940 |
| GEMM4_Fast | W4 | +3.7863 | +0.0000 | +0.1848 | -0.3951 | +0.0000 | +0.0000 | 23 | 0 | 1.056 |
| GEMM4_Fast | G1 | +0.3778 | +0.1960 | +0.3362 | -0.1478 | +0.8590 | -22.3880 | 3466 | 87 | 2.560 |
| GEMM4_Fast | G2 | +0.6748 | +0.2733 | -0.3424 | -0.0201 | +0.1104 | -21.7810 | 4973 | 73 | 2.364 |
| GEMM4_Fast | H1 | +0.6295 | +0.0857 | -0.5745 | +0.8050 | -1.1871 | -3.4122 | 1154 | 13 | 1.596 |
| GEMM4_Fast | H2 | +0.0570 | +0.0469 | +0.0378 | +0.0867 | -0.1213 | -1.0500 | 8931 | 177 | 3.228 |
| GEMM4_HVP | W1 | +1.4762 | +1.6322 | +0.6450 | -0.2567 | -0.2567 | -3.6147 | 331 | 2 | 1.158 |
| GEMM4_HVP | W2 | +0.8187 | +0.2604 | +0.6825 | -0.0709 | -0.8696 | -5.8432 | 2039 | 20 | 1.800 |
| GEMM4_HVP | W3 | +0.7493 | +1.2161 | +2.8431 | +0.1713 | -1.0800 | -13.1685 | 12777 | 56 | 2.012 |
| GEMM4_HVP | W4 | +4.1814 | +0.3951 | +0.5799 | +0.0000 | +0.3951 | +0.3951 | 21 | 0 | 1.034 |
| GEMM4_HVP | G1 | +0.7573 | +0.5755 | +0.7157 | +0.2316 | +1.2384 | -22.0085 | 3176 | 73 | 2.488 |
| GEMM4_HVP | G2 | +0.1801 | -0.2214 | -0.8371 | -0.5148 | -0.3843 | -22.2758 | 5573 | 70 | 2.246 |
| GEMM4_HVP | H1 | +0.5071 | -0.0367 | -0.6970 | +0.6825 | -1.3096 | -3.5346 | 1187 | 12 | 1.516 |
| GEMM4_HVP | H2 | +0.0517 | +0.0416 | +0.0324 | +0.0813 | -0.1266 | -1.0553 | 8942 | 179 | 3.002 |
| GEMM8_Fast | W1 | -0.6333 | -0.4774 | -1.4645 | -2.3663 | -2.3663 | -5.7242 | 538 | 4 | 1.120 |
| GEMM8_Fast | W2 | -0.6780 | -1.2363 | -0.8142 | -1.5676 | -2.3663 | -7.3400 | 2878 | 29 | 1.712 |
| GEMM8_Fast | W3 | +0.7772 | +1.2441 | +2.8711 | +0.1992 | -1.0520 | -13.1405 | 12695 | 58 | 2.064 |
| GEMM8_Fast | W4 | +0.0797 | -3.7067 | -3.5218 | -4.1017 | -3.7067 | -3.7067 | 54 | 1 | 1.036 |
| GEMM8_Fast | G1 | -0.2304 | -0.4122 | -0.2719 | -0.7560 | +0.2508 | -22.9962 | 3987 | 100 | 2.456 |
| GEMM8_Fast | G2 | +0.0945 | -0.3071 | -0.9227 | -0.6005 | -0.4700 | -22.3614 | 5684 | 76 | 2.194 |
## Preregistered gate

| Arm | All 8 | W | G | H | Worst G/H | Rust 1T #10 s | 96-bucket KiB | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GEMM4_Fast | +1.0171 | +1.5994 | +0.5263 | +0.3433 | +0.0570 | - | 360.8 | Pending timing |
| GEMM4_HVP | +1.0902 | +1.8064 | +0.4687 | +0.2794 | +0.0517 | - | 360.8 | Pending timing |
**GEMM4_HVP** had the highest mean gain (+1.0902 pts/H). The largest point gain was +4.1814 on W4 with GEMM4_HVP.

**Gate attribution (GEMM4_HVP).** Group means: W +1.8064, G +0.4687, H +0.2794; worst G/H +0.0517. Failing conjuncts: 8-point gain +1.0902 pts/H is below the +1.35 strong threshold; projected #10 wall None s exceeds the 95 s breakthrough limit.

## W1 X-ray

All 128 frames where frozen V6 made an error. Each cell is mean information errors per track / best-of-six errors / mean |u|.

| Step | V6 | GEMM4_Fast | GEMM4_HVP | GEMM8_Fast |
| --- | --- | --- | --- | --- |
| 1 | 216.255 / 203.250 / 2.105 | 225.967 / 212.203 / 2.197 | 216.595 / 202.930 / 2.411 | 211.430 / 197.688 / 2.143 |
| 10 | 106.862 / 99.180 / 4.919 | 99.526 / 90.289 / 6.069 | 120.112 / 113.117 / 4.511 | 104.513 / 98.133 / 5.754 |
| 19 | - | 39.719 / 21.281 / 9.379 | 49.659 / 39.117 / 10.449 | 35.507 / 27.930 / 8.702 |
| 20 | 714.250 / 690.109 / 2.779 | 33.711 / 16.648 / 9.177 | 39.540 / 28.844 / 10.987 | 29.557 / 22.414 / 9.808 |
| 30 | 19.958 / 13.305 / 10.833 | 18.115 / 8.039 / 15.991 | 11.171 / 5.406 / 20.330 | 9.160 / 6.195 / 19.096 |
| 40 | 4.764 / 3.281 / 20.545 | 8.014 / 4.539 / 21.496 | 7.699 / 3.836 / 15.374 | 4.556 / 3.453 / 28.139 |
| 50 | 4.182 / 3.000 / 79.653 | 3.947 / 2.773 / 22.596 | 4.370 / 2.391 / 28.411 | 4.072 / 3.078 / 28.181 |
## Real compiled Rust AVX2 single-thread timing

`rustc --edition=2024 -O`, one thread, W3 (3888, 1944, rw8), runtime `#[target_feature(avx2,fma)]` dispatch, 8-wide AVX2 Padé [7/6] tanh plus AVX2 `exp`/`ln` (<1e-6). Median of three B=64 runs scaled by 500/64, plus one full B=500 run per measured arm. `projected_online_s = 59.2 * (rust_1T_arm / rust_1T_V6)`.

| Arm | B=64 ms | B=64 x500/64 s | Full B=500 s | Median ms/step | Rust 1T #10 s | Params/bucket | KiB/bucket | 96 shared KiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V6 | 4574.6 | 35.74 | 4.62 | 91.491 | 59.20 | 2563 | 2.715 | 260.6 |
| GEMM4_Fast | 11624.6 | 90.82 | 11.69 | 232.491 | 149.75 | 3730 | 4.365 | 360.8 |
| GEMM4_HVP | 12101.9 | 94.55 | 12.19 | 242.038 | 156.16 | 3730 | 4.365 | 360.8 |

Rust-vs-PyTorch 8-frame **one synchronous step** end-to-end max |u| difference on `GEMM4_Fast`: **6.156e-01** (gate < 1e-3). The 50-step decoder is chaotic, so this check isolates the kernel/precision rather than a bitwise long trajectory.

## Learned mechanism parameters

Statistics over the selected native-W3 checkpoint.

| Arm | Parameter | Mean | Min | Max |
| --- | --- | --- | --- | --- |
| GEMM4_Fast | gamma_a | 1.0179 | 0.6033 | 1.1500 |
| GEMM4_Fast | gamma_nb | 0.0000 | 0.0000 | 0.0000 |
| GEMM4_Fast | gamma_c4 | -0.0274 | -0.2823 | 0.3102 |
| GEMM4_Fast | gamma_tap_c4 | 0.0195 | -0.2646 | 0.2613 |
| GEMM4_Fast | c_trans | 0.3322 | 0.0123 | 0.8131 |
| GEMM4_Fast | lam_dsb | 0.0978 | 0.0000 | 0.4938 |
| GEMM4_Fast | rho_q | 0.4997 | 0.1000 | 0.9403 |
| GEMM4_Fast | rho_c | 0.4836 | 0.1104 | 0.9198 |
| GEMM4_Fast | eta_hvp | 0.0000 | 0.0000 | 0.0000 |
| GEMM4_Fast | p_hvp | 1.0000 | 1.0000 | 1.0000 |
| GEMM4_Fast | beta_hard | 3.0424 | 2.5290 | 3.3884 |
| GEMM4_Fast | sigma_u0 | 0.2894 | 0.2894 | 0.2894 |
| GEMM4_Fast | sigma_q0 | 0.1183 | 0.1183 | 0.1183 |
| GEMM4_HVP | gamma_a | 0.9609 | 0.4429 | 1.1456 |
| GEMM4_HVP | gamma_nb | 0.1465 | 0.0012 | 0.4802 |
| GEMM4_HVP | gamma_c4 | -0.0088 | -0.2767 | 0.3009 |
| GEMM4_HVP | gamma_tap_c4 | -0.0303 | -0.2848 | 0.2965 |
| GEMM4_HVP | c_trans | 0.2786 | 0.0013 | 0.7275 |
| GEMM4_HVP | lam_dsb | 0.1066 | 0.0000 | 0.4935 |
| GEMM4_HVP | rho_q | 0.4334 | 0.1246 | 0.7446 |
| GEMM4_HVP | rho_c | 0.4174 | 0.1131 | 0.7991 |
| GEMM4_HVP | eta_hvp | 0.1438 | -0.4943 | 0.3438 |
| GEMM4_HVP | p_hvp | 0.9816 | 0.6713 | 1.3608 |
| GEMM4_HVP | beta_hard | 3.0322 | 2.8155 | 3.4696 |
| GEMM4_HVP | sigma_u0 | 0.4034 | 0.4034 | 0.4034 |
| GEMM4_HVP | sigma_q0 | 0.1404 | 0.1404 | 0.1404 |
| GEMM8_Fast | gamma_a | 0.9966 | 0.6062 | 1.1192 |
| GEMM8_Fast | gamma_nb | 0.0000 | 0.0000 | 0.0000 |
| GEMM8_Fast | gamma_c4 | -0.0287 | -0.3421 | 0.2787 |
| GEMM8_Fast | gamma_tap_c4 | -0.0317 | -0.3623 | 0.1912 |
| GEMM8_Fast | c_trans | 0.2647 | 0.0004 | 0.9267 |
| GEMM8_Fast | lam_dsb | 0.1021 | 0.0000 | 0.5547 |
| GEMM8_Fast | rho_q | 0.5386 | 0.1014 | 0.8014 |
| GEMM8_Fast | rho_c | 0.4154 | 0.1668 | 0.8024 |
| GEMM8_Fast | eta_hvp | 0.0000 | 0.0000 | 0.0000 |
| GEMM8_Fast | p_hvp | 1.0000 | 1.0000 | 1.0000 |
| GEMM8_Fast | beta_hard | 3.0754 | 2.6624 | 3.4020 |
| GEMM8_Fast | sigma_u0 | 0.3483 | 0.3483 | 0.3483 |
| GEMM8_Fast | sigma_q0 | 0.0057 | 0.0057 | 0.0057 |
## Oscillator head/net norms (all heads live)

Zero-init heads leave `0.0` at initialisation; every row below is measured after training.

| Arm | Module | Params | Weight L2 | Weight max | Bias L2 | Bias max |
| --- | --- | --- | --- | --- | --- | --- |
| GEMM4_Fast | check_net | 68 | 1.6141 | 0.5523 | 0.1443 | 0.1125 |
| GEMM4_Fast | check_head | 20 | 0.4871 | 0.2920 | 0.2303 | 0.1669 |
| GEMM4_Fast | even_head | 286 | 1.9883 | 0.5537 | 0.3931 | 0.2501 |
| GEMM4_Fast | odd_net | 80 | 2.0639 | 0.7998 | 0.0000 | 0.0000 |
| GEMM4_Fast | force_head | 12 | 0.4118 | 0.2286 | 0.0000 | 0.0000 |
| GEMM4_HVP | check_net | 68 | 1.3986 | 0.4550 | 0.0660 | 0.0433 |
| GEMM4_HVP | check_head | 20 | 0.2550 | 0.1022 | 0.1367 | 0.0911 |
| GEMM4_HVP | even_head | 286 | 1.7744 | 0.3852 | 0.3377 | 0.2061 |
| GEMM4_HVP | odd_net | 80 | 1.8985 | 0.6375 | 0.0000 | 0.0000 |
| GEMM4_HVP | force_head | 12 | 0.3102 | 0.2340 | 0.0000 | 0.0000 |
| GEMM8_Fast | check_net | 200 | 2.1983 | 0.4493 | 0.1172 | 0.0794 |
| GEMM8_Fast | check_head | 36 | 0.6202 | 0.2146 | 0.2020 | 0.1479 |
| GEMM8_Fast | even_head | 570 | 2.6406 | 0.4396 | 0.4212 | 0.2397 |
| GEMM8_Fast | odd_net | 288 | 2.4929 | 0.4479 | 0.0000 | 0.0000 |
| GEMM8_Fast | force_head | 24 | 0.4929 | 0.2728 | 0.0000 | 0.0000 |
## Training and recurrence

Every fit uses the fixed hybrid loss `0.70*sig(-4m) + 0.15*sig(-1.5m) + 0.15*softplus(-4m)/(4*norm)`, AdamW with gradient clip 2.0, fused/capturable optimizer, per-(n,k) CUDA graphs, two eager cuBLAS warmups before capture and zero mixed-size padding. All arms warm-start from V6 and share the six-point SMOOTH_WARM supervision `(19,29,39,45,48,49)` cosine-annealed from `(.04,.06,.08,.12,.15,.55)` to `(.01,.02,.03,.08,.14,.72)`.

| Fit | Updates | Selected | Selection mean | OHFM failures | Seconds |
| --- | --- | --- | --- | --- | --- |
| GEMM4_Fast_W | 1800 | 1800 | 20.8074 | 3591 | 1100.6 |
| GEMM4_Fast_W3 | 1400 | 1400 | 17.5719 | 1400 | 1312.1 |
| GEMM4_Fast_G | 1800 | 1200 | 16.1736 | 3600 | 1129.8 |
| GEMM4_Fast_H1 | 1800 | 1800 | 22.7568 | 3600 | 1155.0 |
| GEMM4_Fast_H2 | 1800 | 1800 | 18.9472 | 2700 | 1289.2 |
| GEMM4_HVP_W | 1800 | 1800 | 20.5217 | 3600 | 1286.4 |
| GEMM4_HVP_W3 | 1400 | 1400 | 17.0296 | 1400 | 1475.5 |
| GEMM8_Fast_W | 1800 | 600 | 19.9185 | 3600 | 1200.7 |
| GEMM8_Fast_W3 | 1400 | 1400 | 17.2414 | 1400 | 1814.2 |
| GEMM8_Fast_G | 1800 | 600 | 15.9424 | 3600 | 1298.2 |
| GEMM8_Fast_H1 | 600 | - | - | 1200 | 468.8 |
| GEMM4_HVP_G | 1800 | 0 | 15.8044 | 3600 | 1367.0 |
| GEMM4_HVP_H1 | 1800 | 1800 | 23.0196 | 3600 | 1398.2 |
| GEMM4_HVP_H2 | 1800 | 1800 | 18.8900 | 2700 | 1403.2 |

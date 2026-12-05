# Task 32 Phase 0 - MM-QAIA architecture probe

**Verdict: NO-GO.** The synthetic panel has 500 frames per point. V6, jBP50, jBP200 and the finite-candidate ML reference come from `task30_probe.json`; V7B and V7C reference scores come from `task31_probe.json`. Higher Eq. (8) scores are better.

All arms use K-spin exact parity elimination, a power-saturated spin product, static 4-cycle conditioning, coupled D-dim node/check transverse oscillators with exact non-backtracking parity-signed scatter, a zero-lag 16-QAM partner state and bounded Eq. (6) modulations. Persistent state is per node (`q_i`) and per check (`c_m`); every row-edge tensor is step-local.

`MM4_Warm` step 0 matched frozen V6 exactly on all 500 W1 frames: max state difference 0.0, 0 spin mismatches, 465 information-bit errors, 30.19183316 pts/H. The native V6 frame-error vector matched the frozen receipt.

## Eight-point panel (native W3 plus zero-shot W3_zs)

| Point | c4 | V6 | V7B | V7C | jBP50 | jBP200 | ML_upper | MM4_Warm | MM4_Cold | MM8_Fast |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W1 | 0 | 30.1918 | 30.0359 | 31.0231 | 31.9248 | 35.1345 | 35.2827 | 31.9248 | 30.4715 | 31.8833 |
| W2 | 1 | 21.1926 | 21.7509 | 21.3287 | 22.8809 | 24.1329 | 27.8545 | 22.0821 | 23.0643 | 23.2557 |
| W3 | 0 | 18.0631 | 17.5963 | 15.9693 | 19.8923 | 21.2191 | 31.9809 | 18.6411 | 17.3097 | 18.4584 |
| W3_zs | 0 | - | - | - | - | - | - | 17.6696 | 17.5597 | 18.1259 |
| W4 | 4 | 34.6915 | 38.4779 | 38.2930 | 38.4779 | 38.4779 | 38.4779 | 38.8730 | 39.0849 | 38.4779 |
| G1 | 180 | 16.3191 | 16.5009 | 16.3606 | 15.8379 | 16.1590 | 39.0849 | 16.8447 | 16.1845 | 13.2927 |
| G2 | 180 | 17.4644 | 17.8660 | 18.4816 | 18.0289 | 19.3478 | 39.9203 | 18.1594 | 17.3866 | 13.6271 |
| H1 | 5 | 25.1033 | 25.6471 | 26.3073 | 26.9199 | 27.3566 | 29.1450 | 24.9278 | 26.6282 | 25.6360 |
| H2 | 2 | 19.0613 | 19.0714 | 19.0805 | 19.2396 | 19.2396 | 20.1682 | 19.0316 | 19.1027 | 19.1047 |

## Candidate deltas and readout errors

| Arm | Point | d V6 | d V7B | d V7C | d jBP50 | d jBP200 | d ML | Info errors | Catastrophic | D |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MM4_Warm | W1 | +1.7330 | +1.8889 | +0.9018 | +0.0000 | -3.2097 | -3.3579 | 312 | 1 | 1.114 |
| MM4_Warm | W2 | +0.8896 | +0.3313 | +0.7534 | -0.7987 | -2.0507 | -5.7724 | 2006 | 19 | 1.788 |
| MM4_Warm | W3 | +0.5780 | +1.0448 | +2.6718 | -1.2512 | -2.5780 | -13.3398 | 13291 | 57 | 2.040 |
| MM4_Warm | W4 | +4.1814 | +0.3951 | +0.5799 | +0.3951 | +0.3951 | +0.3951 | 21 | 0 | 1.032 |
| MM4_Warm | G1 | +0.5256 | +0.3438 | +0.4841 | +1.0068 | +0.6857 | -22.2401 | 3350 | 84 | 2.462 |
| MM4_Warm | G2 | +0.6950 | +0.2934 | -0.3223 | +0.1305 | -1.1884 | -21.7609 | 4950 | 66 | 2.178 |
| MM4_Warm | H1 | -0.1755 | -0.7193 | -1.3795 | -1.9921 | -2.4288 | -4.2172 | 1389 | 19 | 1.808 |
| MM4_Warm | H2 | -0.0297 | -0.0397 | -0.0489 | -0.2080 | -0.2080 | -1.1366 | 9111 | 177 | 3.126 |
| MM4_Cold | W1 | +0.2797 | +0.4356 | -0.5516 | -1.4533 | -4.6630 | -4.8112 | 436 | 3 | 1.120 |
| MM4_Cold | W2 | +1.8717 | +1.3134 | +1.7355 | +0.1834 | -1.0686 | -4.7903 | 1600 | 12 | 1.732 |
| MM4_Cold | W3 | -0.7534 | -0.2865 | +1.3405 | -2.5826 | -3.9094 | -14.6711 | 18059 | 72 | 2.106 |
| MM4_Cold | W4 | +4.3933 | +0.6070 | +0.7918 | +0.6070 | +0.6070 | +0.6070 | 20 | 0 | 1.048 |
| MM4_Cold | G1 | -0.1346 | -0.3164 | -0.1761 | +0.3466 | +0.0255 | -22.9003 | 3900 | 96 | 2.696 |
| MM4_Cold | G2 | -0.0778 | -0.4793 | -1.0950 | -0.6423 | -1.9612 | -22.5337 | 5914 | 85 | 2.584 |
| MM4_Cold | H1 | +1.5249 | +0.9811 | +0.3209 | -0.2917 | -0.7285 | -2.5168 | 939 | 7 | 1.442 |
| MM4_Cold | H2 | +0.0415 | +0.0314 | +0.0222 | -0.1368 | -0.1368 | -1.0655 | 8963 | 177 | 2.476 |
| MM8_Fast | W1 | +1.6914 | +1.8474 | +0.8602 | -0.0416 | -3.2512 | -3.3995 | 315 | 1 | 1.114 |
| MM8_Fast | W2 | +2.0631 | +1.5048 | +1.9270 | +0.3748 | -0.8772 | -4.5988 | 1531 | 14 | 1.818 |
| MM8_Fast | W3 | +0.3953 | +0.8621 | +2.4891 | -1.4339 | -2.7607 | -13.5225 | 13862 | 62 | 2.126 |
| MM8_Fast | W4 | +3.7863 | +0.0000 | +0.1848 | +0.0000 | +0.0000 | +0.0000 | 23 | 0 | 1.048 |
| MM8_Fast | G1 | -3.0264 | -3.2081 | -3.0679 | -2.5452 | -2.8662 | -25.7921 | 7590 | 187 | 4.000 |
| MM8_Fast | G2 | -3.8373 | -4.2388 | -4.8545 | -4.4018 | -5.7207 | -26.2932 | 14055 | 225 | 4.642 |
| MM8_Fast | H1 | +0.5327 | -0.0111 | -0.6713 | -1.2839 | -1.7206 | -3.5090 | 1180 | 13 | 1.668 |
| MM8_Fast | H2 | +0.0434 | +0.0333 | +0.0242 | -0.1349 | -0.1349 | -1.0636 | 8959 | 176 | 3.128 |

## Preregistered gate

| Arm | All 8 | W | G | H | Worst G/H | W3 CPU #10 s | 96-bucket KiB | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MM4_Warm | +1.0497 | +1.8455 | +0.6103 | -0.1026 | -0.1755 | 214.6 | 415.4 | NO-GO |
| MM4_Cold | +0.8932 | +1.4478 | -0.1062 | +0.7832 | -0.1346 | 235.9 | 415.4 | NO-GO |
| MM8_Fast | +0.2061 | +1.9841 | -3.4318 | +0.2881 | -3.8373 | 262.9 | 514.9 | NO-GO |

**MM4_Warm** had the highest mean gain (+1.0497 pts/H). The largest point gain was +4.3933 on W4 with MM4_Cold.

**Gate attribution (MM4_Warm).** Group means: W +1.8455, G +0.6103, H -0.1026; worst G/H -0.1755. Failing conjuncts: 8-point gain +1.0497 pts/H is below the +1.20 strong threshold; projected #10 wall 214.6 s exceeds the 95 s breakthrough limit.

## W1 X-ray

All 128 frames where frozen V6 made an error. Each cell is mean information errors per track / best-of-six errors / mean |u|.

| Step | V6 | MM4_Warm | MM4_Cold | MM8_Fast |
| --- | --- | --- | --- | --- |
| 1 | 216.255 / 203.250 / 2.105 | 212.901 / 199.078 / 2.069 | 223.628 / 209.578 / 2.930 | 235.260 / 221.180 / 2.760 |
| 10 | 106.862 / 99.180 / 4.919 | 106.849 / 99.117 / 4.888 | 83.540 / 63.203 / 11.998 | 66.936 / 53.305 / 9.524 |
| 19 | - | 452.542 / 423.742 / 2.130 | 36.474 / 16.180 / 12.348 | 16.892 / 7.867 / 16.778 |
| 20 | 714.250 / 690.109 / 2.779 | 442.770 / 409.586 / 2.002 | 31.189 / 13.398 / 15.263 | 14.517 / 6.383 / 18.327 |
| 30 | 19.958 / 13.305 / 10.833 | 19.939 / 13.148 / 11.508 | 24.400 / 10.930 / 8.187 | 12.780 / 5.828 / 11.433 |
| 40 | 4.764 / 3.281 / 20.545 | 4.410 / 2.656 / 23.463 | 6.701 / 3.125 / 23.172 | 5.001 / 2.531 / 27.526 |
| 50 | 4.182 / 3.000 / 79.653 | 3.367 / 1.945 / 24.000 | 3.842 / 2.227 / 27.266 | 3.401 / 2.211 / 26.637 |

## W3 timing and 96-bucket projection

Eight frames and six tracks per trial, one PyTorch CPU thread, five interleaved rounds. The #10 estimate scales 59.2 s by the eager CPU recurrence ratio. The size columns are the quantized curve payload plus FP16 MLP weights, both per bucket and with MLP weights shared by the 32 `(n,k,band)` families; the hard Rust binary limit is 512 KiB, so the shared projection is the deployment-relevant one.

Repeated measurements on this workstation varied with CPU clock state: V6 took 41-75 ms/step and `MM4_Warm` 116-167 ms/step, a projected 97-215 s for `MM4_Warm`. The tabulated interleaved receipt is the most conservative; even the most favourable observed ratio (1.65x) misses the 95 s limit. The nominal FLOP model counts every MLP MAC as two operations, so it overstates the measured GPU cost ratio (1.87x for `MM4_Warm`).

| Arm | GPU ms/step | CPU ms/step | #10 s | FLOP ratio | Params/bucket | KiB/bucket | 96-bucket per-bucket KiB | 96-bucket shared KiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V6 | 0.7665 | 45.9712 | 59.20 | 1.000 | 2563 | 2.71484375 | 260.6 | 260.6 |
| MM4_Warm | 1.4354 | 166.6334 | 214.58 | 7.183 | 4604 | 6.072265625 | 582.9 | 415.4 |
| MM4_Cold | 1.4917 | 183.1956 | 235.91 | 7.183 | 4604 | 6.072265625 | 582.9 | 415.4 |
| MM8_Fast | 1.6039 | 204.1552 | 262.90 | 13.843 | 6196 | 9.181640625 | 881.4 | 514.9 |

## Learned mechanism parameters

Statistics over the selected checkpoint curvature.

| Arm | Parameter | Mean | Min | Max |
| --- | --- | --- | --- | --- |
| MM4_Warm | gamma_a | 1.0263 | 0.8918 | 1.1500 |
| MM4_Warm | gamma_nb | 0.1114 | 0.0023 | 0.2615 |
| MM4_Warm | gamma_c4 | -0.0027 | -0.1842 | 0.1687 |
| MM4_Warm | gamma_tap_c4 | 0.0036 | -0.1734 | 0.2849 |
| MM4_Warm | c_trans | 0.0000 | 0.0000 | 0.0000 |
| MM4_Warm | lam_dsb | 0.0000 | 0.0000 | 0.0000 |
| MM4_Warm | rho_q | 0.5000 | 0.5000 | 0.5000 |
| MM4_Warm | rho_c | 0.5000 | 0.5000 | 0.5000 |
| MM4_Warm | eta_hvp | 0.1891 | -0.1604 | 0.4495 |
| MM4_Warm | p_hvp | 0.9543 | 0.7465 | 1.1716 |
| MM4_Warm | sigma_u0 | 0.3982 | 0.3982 | 0.3982 |
| MM4_Warm | sigma_q0 | 0.0000 | 0.0000 | 0.0000 |
| MM4_Cold | gamma_a | 0.8774 | 0.6166 | 1.0653 |
| MM4_Cold | gamma_nb | 0.9197 | 0.6420 | 1.0664 |
| MM4_Cold | gamma_c4 | 0.1578 | -0.0364 | 0.3164 |
| MM4_Cold | gamma_tap_c4 | 0.0214 | -0.1061 | 0.1772 |
| MM4_Cold | c_trans | 0.2367 | 0.0242 | 0.5223 |
| MM4_Cold | lam_dsb | 0.0846 | 0.0011 | 0.1840 |
| MM4_Cold | rho_q | 0.5316 | 0.3678 | 0.7592 |
| MM4_Cold | rho_c | 0.5033 | 0.2628 | 0.6769 |
| MM4_Cold | eta_hvp | 0.3066 | 0.1016 | 0.4744 |
| MM4_Cold | p_hvp | 0.9667 | 0.7837 | 1.1429 |
| MM4_Cold | sigma_u0 | 0.7915 | 0.7915 | 0.7915 |
| MM4_Cold | sigma_q0 | 0.1942 | 0.1942 | 0.1942 |
| MM8_Fast | gamma_a | 0.8945 | 0.5476 | 1.0721 |
| MM8_Fast | gamma_nb | 0.8000 | 0.8000 | 0.8000 |
| MM8_Fast | gamma_c4 | 0.0873 | -0.1203 | 0.3282 |
| MM8_Fast | gamma_tap_c4 | -0.0657 | -0.2567 | 0.1034 |
| MM8_Fast | c_trans | 0.1681 | 0.0009 | 0.4204 |
| MM8_Fast | lam_dsb | 0.0784 | 0.0088 | 0.2621 |
| MM8_Fast | rho_q | 0.4726 | 0.3518 | 0.5754 |
| MM8_Fast | rho_c | 0.4553 | 0.2499 | 0.5997 |
| MM8_Fast | eta_hvp | 0.0000 | 0.0000 | 0.0000 |
| MM8_Fast | p_hvp | 1.0000 | 1.0000 | 1.0000 |
| MM8_Fast | sigma_u0 | 0.7628 | 0.7628 | 0.7628 |
| MM8_Fast | sigma_q0 | 0.2667 | 0.2667 | 0.2667 |

## Training and recurrence

Every fit uses the fixed hybrid loss `0.70*sig(-4m) + 0.15*sig(-1.5m) + 0.15*softplus(-4m)/(4*norm)`, AdamW with gradient clip 2.0, per-(n,k) CUDA graphs, at least two eager cuBLAS warmups before capture, and zero mixed-size padding.

The two cold arms anneal the six supervision weights continuously and never recapture a graph. `fit_W3` gives all arms a native 3888-bit training bucket, removing Task 31's unseen-length handicap.

| Fit | Updates | Selected | Selection mean | OHFM failures | Seconds |
| --- | --- | --- | --- | --- | --- |
| MM4_Warm_W | 1400 | 1400 | 20.0632 | 2800 | 445.1 |
| MM4_Warm_W3 | 1200 | 1200 | 16.9865 | 1200 | 611.4 |
| MM4_Warm_G | 1400 | 1400 | 16.3217 | 2800 | 498.0 |
| MM4_Warm_H1 | 1400 | 800 | 23.2331 | 2800 | 520.0 |
| MM4_Warm_H2 | 1400 | 1400 | 19.0551 | 2100 | 530.5 |
| MM4_Cold_W | 1800 | 1800 | 20.5856 | 3600 | 633.2 |
| MM4_Cold_W3 | 1200 | 1200 | 16.3616 | 1200 | 652.6 |
| MM4_Cold_G | 1800 | 1200 | 16.0037 | 3600 | 623.3 |
| MM4_Cold_H1 | 1800 | 1800 | 23.6150 | 3600 | 699.8 |
| MM4_Cold_H2 | 1800 | 1800 | 19.0818 | 2700 | 700.1 |
| MM8_Fast_W | 1800 | 1800 | 20.8077 | 3597 | 566.2 |
| MM8_Fast_W3 | 1200 | 1200 | 16.8192 | 1200 | 685.9 |
| MM8_Fast_G | 1800 | 0 | 13.1515 | 3600 | 607.7 |
| MM8_Fast_H1 | 1800 | 1800 | 23.3599 | 3600 | 678.0 |
| MM8_Fast_H2 | 1800 | 1800 | 19.0762 | 2700 | 718.1 |


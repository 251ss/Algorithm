# Task 35 Phase 0 - V9-Cofactor: zero-MLP susceptibility cofactor transport

**Verdict: FALLBACK TO Apex_Q1_Cold.** Frozen eight-point synthetic panel, 500 frames per point. V6, jBP50, jBP200, the finite-candidate ML reference, MM4_Warm and GEMM4 from `task30/task32/task33_probe.json`; `Apex_Q1_Cold` is the Task 34 baseline from `task34_probe.json`. Higher Eq. (8) scores are better.

Every arm is six independent trajectories of 50 synchronous single-write steps with O(K) node state, O(M) check state, zero persistent per-edge state and zero MLPs. The new edge channel is the exact multilinear susceptibility cofactor `out_i = sum_{j!=i}(1-sr_j^2) q_j prod_{l!=i,j} sr_l`, computed by two dual-number scans (`dual_excluding_with_full`) with a free gauge-even `p1_full`; zero tanh/exp/ln/atanh in the cofactor, zero persistent edge state.

## Hard unit checks

`dual_excluding_with_full` vs brute-force enumeration over `j != i` (256 random rows, width 8, near-zero `sr` included).

| Precision | max |out - brute| | max |p1_full - brute| | Threshold | Pass |
| --- | --- | --- | --- | --- |
| fp64 | 2.776e-17 | 1.388e-17 | 1e-13 | YES |
| fp32 | 1.671e-08 | 3.915e-09 | 1e-6 | YES |

Smooth unfrozen `log_mf` gate (init 2.60, clamp 1.2..3.8, `mf*tanh(f_raw/mf)`, no `torch.where`).

| Arm | init | max |dL/d log_mf| | Smooth gate | Live gradient |
| --- | --- | --- | --- | --- |
| Apex_Q1_Cof | 2.6000 | 2.920e+02 | YES | YES |
| Apex_Q2_Cof | 2.6000 | 2.987e+02 | YES | YES |

## Exact Z2 codeword-gauge equivariance

Random non-zero curves and weights, random valid codeword, 8 frames and all 50 steps.

| Arm | max |u_flipped - sigma_info * u| fp64 | fp32 | Threshold | Pass |
| --- | --- | --- | --- | --- |
| Apex_Q1_Cof | 3.778e-12 | 8.650e-04 | 1e-09 | YES |
| Apex_Q2_Cof | 2.926e-11 | 7.588e-03 | 1e-09 | YES |

## Eight-point panel (native W3 plus zero-shot W3_zs)

| Point | c4 | V6 | jBP50 | jBP200 | ML_upper | Apex_Q1_Cold | Apex_Q1_Cof | Apex_Q2_Cof |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W1 | 0 | 30.1918 | 31.9248 | 35.1345 | 35.2827 | 31.8558 | 32.0519 | 32.4416 |
| W2 | 1 | 21.1926 | 22.8809 | 24.1329 | 27.8545 | 23.4709 | 23.4175 | 23.5948 |
| W3 | 0 | 18.0631 | 19.8923 | 21.2191 | 31.9809 | 19.9006 | 19.9467 | 19.9848 |
| W3_zs | 0 | - | - | - | - | - | 18.2056 | 18.4568 |
| W4 | 4 | 34.6915 | 38.4779 | 38.4779 | 38.4779 | 38.6709 | 38.8730 | 39.0849 |
| G1 | 180 | 16.3191 | 15.8379 | 16.1590 | 39.0849 | 17.1010 | 16.8421 | 16.1767 |
| G2 | 180 | 17.4644 | 18.0289 | 19.3478 | 39.9203 | 18.2124 | 17.9055 | 17.9155 |
| H1 | 5 | 25.1033 | 26.9199 | 27.3566 | 29.1450 | 26.1059 | 26.1803 | 25.5127 |
| H2 | 2 | 19.0613 | 19.2396 | 19.2396 | 20.1682 | 19.1003 | 19.1236 | 19.1741 |

## Candidate deltas and readout errors

| Arm | Point | d V6 | d Apex_Q1_Cold | d jBP50 | d ML | Info errors | Catastrophic | D |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Apex_Q1_Cof | W1 | +1.8601 | +0.1962 | +0.1271 | -3.2308 | 303 | 1 | 1.110 |
| Apex_Q1_Cof | W2 | +2.2250 | -0.0533 | +0.5366 | -4.4370 | 1475 | 11 | 1.670 |
| Apex_Q1_Cof | W3 | +1.8836 | +0.0461 | +0.0544 | -12.0341 | 9840 | 46 | 1.782 |
| Apex_Q1_Cof | W4 | +4.1814 | +0.2020 | +0.3951 | +0.3951 | 21 | 0 | 1.042 |
| Apex_Q1_Cof | G1 | +0.5230 | -0.2589 | +1.0042 | -22.2427 | 3352 | 84 | 2.466 |
| Apex_Q1_Cof | G2 | +0.4411 | -0.3068 | -0.1234 | -22.0148 | 5248 | 73 | 2.228 |
| Apex_Q1_Cof | H1 | +1.0771 | +0.0745 | -0.7396 | -2.9646 | 1041 | 10 | 1.440 |
| Apex_Q1_Cof | H2 | +0.0624 | +0.0233 | -0.1160 | -1.0446 | 8920 | 177 | 2.930 |
| Apex_Q2_Cof | W1 | +2.2497 | +0.5858 | +0.5167 | -2.8412 | 277 | 1 | 1.098 |
| Apex_Q2_Cof | W2 | +2.4022 | +0.1240 | +0.7139 | -4.2597 | 1416 | 10 | 1.638 |
| Apex_Q2_Cof | W3 | +1.9217 | +0.0842 | +0.0925 | -11.9960 | 9754 | 46 | 1.856 |
| Apex_Q2_Cof | W4 | +4.3933 | +0.4139 | +0.6070 | +0.6070 | 20 | 0 | 1.050 |
| Apex_Q2_Cof | G1 | -0.1424 | -0.9243 | +0.3388 | -22.9081 | 3907 | 97 | 2.526 |
| Apex_Q2_Cof | G2 | +0.4510 | -0.2969 | -0.1134 | -22.0049 | 5236 | 73 | 2.324 |
| Apex_Q2_Cof | H1 | +0.4094 | -0.5932 | -1.4072 | -3.6323 | 1214 | 12 | 1.376 |
| Apex_Q2_Cof | H2 | +0.1128 | +0.0737 | -0.0655 | -0.9942 | 8817 | 176 | 3.230 |
## Preregistered gate

GO requires: 8-point mean `>= +1.70` vs V6, all group means `W,G,H > 0`, worst G/H `>= 0`, Rust 1T projected `#10 < 85 s`, compressed 96-bucket `.rs` `< 450 KiB`.

| Arm | All 8 | W | G | H | Worst G/H | Rust 1T #10 s | 96 K compr. kB | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Apex_Q1_Cof | +1.5317 | +2.5375 | +0.4821 | +0.5697 | +0.0624 | 68.3 | 343.6 | NO-GO |
| Apex_Q2_Cof | +1.4747 | +2.7418 | +0.1543 | +0.2611 | -0.1424 | 84.4 | 343.6 | NO-GO |
**Apex_Q1_Cof** had the highest mean gain (+1.5317 pts/H vs V6). The largest point gain was +4.3933 on W4 with Apex_Q2_Cof.

**Gate attribution.** Group means W +2.5375, G +0.4821, H +0.5697; worst G/H +0.0624. Failing conjuncts: mean gain +1.5317 < +1.70.

## W1 X-ray

All 128 frames where frozen V6 made an error. Each cell is mean information errors per track / best-of-six errors / mean |u|.

| Step | V6 | Apex_Q1_Cold | Apex_Q1_Cof | Apex_Q2_Cof |
| --- | --- | --- | --- | --- |
| 1 | 216.255 / 203.250 / 2.105 | 193.648 / 169.117 / 2.132 | 235.466 / 208.602 / 1.972 | 221.553 / 191.664 / 2.255 |
| 10 | 106.862 / 99.180 / 4.919 | 110.576 / 101.570 / 4.043 | 292.746 / 270.438 / 2.527 | 90.615 / 78.805 / 6.038 |
| 19 | - | 45.169 / 30.398 / 9.318 | 42.242 / 32.570 / 9.829 | 12.073 / 7.180 / 18.134 |
| 20 | 714.250 / 690.109 / 2.779 | 35.754 / 22.016 / 8.953 | 30.848 / 21.609 / 8.085 | 9.816 / 5.773 / 16.639 |
| 30 | 19.958 / 13.305 / 10.833 | 7.887 / 3.828 / 18.127 | 11.695 / 6.008 / 16.095 | 6.820 / 3.305 / 15.252 |
| 40 | 4.764 / 3.281 / 20.545 | 5.145 / 3.102 / 12.981 | 7.350 / 3.758 / 10.493 | 4.453 / 2.359 / 18.746 |
| 50 | 4.182 / 3.000 / 79.653 | 3.293 / 2.312 / 27.928 | 2.745 / 1.969 / 27.557 | 2.988 / 1.961 / 24.367 |

## Real compiled Rust AVX2 single-thread timing

`rustc --edition=2024 -O`, one thread, W3 (3888, 1944, rw8), runtime `#[target_feature(avx2,fma)]`, 8-wide AVX2 `tanh`/`exp`/`ln`/`atanh` (`atanh(v) = 0.5*(ln(1+v)-ln(1-v))`). Median of three B=64 runs scaled by 500/64, plus one full B=500 run per arm. `projected_online_s = 59.2 * (rust_1T_arm / rust_1T_V6)`.

| Arm | B=64 ms | B=64 x500/64 s | Full B=500 s | Median ms/step | Rust 1T #10 s | Params/bucket | KiB/bucket | 96 shared KiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V6 | 4483.3 | 35.03 | 35.60 | 89.666 | 59.20 | - | - | - |
| Apex_Q1_Cof | 5118.5 | 39.99 | 41.07 | 102.371 | 68.31 | 4431 | 4.701 | 449.3 |
| Apex_Q2_Cof | 6313.6 | 49.33 | 50.75 | 126.272 | 84.41 | 4447 | 4.732 | 450.3 |

AVX2 kernel unit errors: tanh **1.192e-07**, exp **6.428e-08**, ln **2.922e-07**, atanh **1.455e-07**.

Rust-vs-PyTorch 8-frame **one synchronous step** end-to-end max |u| differences: `Apex_Q1_Cof` **1.907e-06**, `Apex_Q2_Cof` **2.146e-06** (gate < 1e-3, target < 1e-4: PASS). The 50-step decoder is chaotic, so this isolates kernel/precision rather than a bitwise long trajectory.

## 96-bucket parameter size

The real 96-bucket int8 payload from `weights/params_v15.json` is extended with the new curve block (`len(APEX_CURVES)*54` bytes) and scalar/weight block. `raw` is the exact int8 payload; `delta` is adjacent-bucket byte delta then zlib level 9; `jitter` also lets the new-curve codes drift by (-1,0,+1) LSB across buckets. Base85 is 5/4 expansion, plus 55 KiB of generated Rust.

| Arm | bucket B | raw int8 KiB | raw Base85 KiB | delta zlib KiB | delta Base85 KiB | jitter Base85 KiB | total delta .rs KiB | total jitter .rs KiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Apex_Q1_Cof | 4814 | 451.3 | 564.1 | 232.8 | 291.0 | 288.6 | 346.0 | 343.6 |
| Apex_Q2_Cof | 4846 | 454.3 | 567.9 | 232.8 | 291.0 | 288.6 | 346.0 | 343.6 |

## Learned mechanism parameters

Statistics over the selected native-W3 checkpoint.

| Arm | Parameter | Mean | Min | Max |
| --- | --- | --- | --- | --- |
| Apex_Q1_Cof | gamma_a | 0.9998 | 0.6864 | 1.1500 |
| Apex_Q1_Cof | gamma_nb | 0.7582 | 0.3217 | 1.1250 |
| Apex_Q1_Cof | gamma_c4 | -0.0575 | -0.3198 | 0.2435 |
| Apex_Q1_Cof | gamma_tap_c4 | 0.0247 | -0.2634 | 0.2896 |
| Apex_Q1_Cof | lam_dsb | 0.0536 | 0.0000 | 0.1683 |
| Apex_Q1_Cof | beta_hard | 2.8086 | 1.5000 | 3.1045 |
| Apex_Q1_Cof | p_hvp | 0.9931 | 0.4672 | 1.3092 |
| Apex_Q1_Cof | c_qam_hvp | 0.2183 | -0.2073 | 0.6065 |
| Apex_Q1_Cof | log_mf | 2.8238 | 2.3173 | 3.5306 |
| Apex_Q1_Cof | beta_par | 0.4708 | 0.1709 | 0.7061 |
| Apex_Q1_Cof | k_par_conf | 0.0317 | -0.1913 | 0.2830 |
| Apex_Q1_Cof | k_chi | -0.0805 | -0.3745 | 0.1765 |
| Apex_Q1_Cof | rho_ecac | 0.6925 | 0.3306 | 0.9404 |
| Apex_Q1_Cof | alpha_ecac | 0.4717 | 0.2685 | 0.6708 |
| Apex_Q1_Cof | k_ecac | 0.1452 | -0.2052 | 0.4358 |
| Apex_Q1_Cof | rho_q | 0.6242 | 0.1150 | 0.9481 |
| Apex_Q1_Cof | rho_c | 0.4169 | 0.1008 | 0.8737 |
| Apex_Q1_Cof | rho_q1 | 0.5000 | 0.5000 | 0.5000 |
| Apex_Q1_Cof | rho_q2 | 0.5000 | 0.5000 | 0.5000 |
| Apex_Q1_Cof | rho_c1 | 0.5000 | 0.5000 | 0.5000 |
| Apex_Q1_Cof | rho_c2 | 0.5000 | 0.5000 | 0.5000 |
| Apex_Q1_Cof | a_div | 0.4394 | 0.4394 | 0.4394 |
| Apex_Q1_Cof | sigma_q0 | 0.2862 | 0.2862 | 0.2862 |
| Apex_Q2_Cof | gamma_a | 1.0020 | 0.6706 | 1.1500 |
| Apex_Q2_Cof | gamma_nb | 0.8052 | 0.4065 | 1.3884 |
| Apex_Q2_Cof | gamma_c4 | -0.0317 | -0.4202 | 0.2736 |
| Apex_Q2_Cof | gamma_tap_c4 | 0.0829 | -0.2596 | 0.2824 |
| Apex_Q2_Cof | lam_dsb | 0.0699 | 0.0017 | 0.2362 |
| Apex_Q2_Cof | beta_hard | 2.8088 | 1.7326 | 3.2251 |
| Apex_Q2_Cof | p_hvp | 1.0163 | 0.4624 | 1.4154 |
| Apex_Q2_Cof | c_qam_hvp | 0.2506 | -0.1663 | 0.7998 |
| Apex_Q2_Cof | log_mf | 2.8801 | 2.4251 | 3.3325 |
| Apex_Q2_Cof | beta_par | 0.4553 | 0.0566 | 0.6781 |
| Apex_Q2_Cof | k_par_conf | 0.0508 | -0.1465 | 0.2170 |
| Apex_Q2_Cof | k_chi | -0.0917 | -0.3012 | 0.1915 |
| Apex_Q2_Cof | rho_ecac | 0.6701 | 0.3029 | 0.9478 |
| Apex_Q2_Cof | alpha_ecac | 0.4868 | 0.3042 | 0.7141 |
| Apex_Q2_Cof | k_ecac | 0.1621 | -0.1563 | 0.9186 |
| Apex_Q2_Cof | rho_q | 0.5000 | 0.5000 | 0.5000 |
| Apex_Q2_Cof | rho_c | 0.5000 | 0.5000 | 0.5000 |
| Apex_Q2_Cof | rho_q1 | 0.5705 | 0.1123 | 0.9433 |
| Apex_Q2_Cof | rho_q2 | 0.5675 | 0.1190 | 0.9498 |
| Apex_Q2_Cof | rho_c1 | 0.5642 | 0.1694 | 0.9491 |
| Apex_Q2_Cof | rho_c2 | 0.5291 | 0.1063 | 0.9363 |
| Apex_Q2_Cof | a_div | 0.5347 | 0.5347 | 0.5347 |
| Apex_Q2_Cof | sigma_q0 | 0.3615 | 0.3615 | 0.3615 |
## Learned cofactor / coupling curves

`early` is the mean over `t=0..9`, `late` over `t=40..49`: a positive early-to-late decay is strong transverse exploration followed by MAP/ML condensation.

| Arm | Curve | Mean | Min | Max | Early | Late |
| --- | --- | --- | --- | --- | --- | --- |
| Apex_Q1_Cof | c_tq | +0.3747 | -0.0241 | +0.9194 | +0.4848 | +0.1610 |
| Apex_Q1_Cof | c_tms | +0.1211 | -0.2324 | +0.4597 | +0.2676 | -0.0335 |
| Apex_Q1_Cof | c_tnb | +0.0483 | -0.3238 | +0.3715 | +0.1698 | -0.0644 |
| Apex_Q1_Cof | c_tcof | -0.1711 | -1.7789 | +0.3514 | +0.1980 | -0.6965 |
| Apex_Q1_Cof | w_olam | +0.0734 | -0.2887 | +0.3421 | +0.1628 | -0.0093 |
| Apex_Q1_Cof | w_oga | +0.2049 | -0.0443 | +0.4153 | +0.1172 | +0.1683 |
| Apex_Q1_Cof | c_tq1 | +0.2650 | +0.0800 | +0.4500 | +0.4160 | +0.1140 |
| Apex_Q1_Cof | c_tq2 | +0.1300 | +0.0400 | +0.2200 | +0.2035 | +0.0565 |
| Apex_Q1_Cof | c_tms1 | +0.1750 | +0.0500 | +0.3000 | +0.2770 | +0.0730 |
| Apex_Q1_Cof | c_tms2 | +0.0850 | +0.0300 | +0.1400 | +0.1299 | +0.0401 |
| Apex_Q1_Cof | w_olam1 | +0.1000 | +0.0200 | +0.1800 | +0.1653 | +0.0347 |
| Apex_Q1_Cof | w_olam2 | +0.0550 | +0.0100 | +0.1000 | +0.0917 | +0.0183 |
| Apex_Q1_Cof | w_oga1 | +0.0600 | +0.0000 | +0.1200 | +0.1090 | +0.0110 |
| Apex_Q1_Cof | w_oga2 | +0.0300 | +0.0000 | +0.0600 | +0.0545 | +0.0055 |
| Apex_Q2_Cof | c_tq | +0.2650 | +0.0800 | +0.4500 | +0.4160 | +0.1140 |
| Apex_Q2_Cof | c_tms | +0.1750 | +0.0500 | +0.3000 | +0.2770 | +0.0730 |
| Apex_Q2_Cof | c_tnb | +0.0673 | -0.1991 | +0.3504 | +0.1910 | -0.0229 |
| Apex_Q2_Cof | c_tcof | +0.0334 | -1.0753 | +0.4693 | +0.2122 | -0.1315 |
| Apex_Q2_Cof | w_olam | +0.1000 | +0.0200 | +0.1800 | +0.1653 | +0.0347 |
| Apex_Q2_Cof | w_oga | +0.0600 | +0.0000 | +0.1200 | +0.1090 | +0.0110 |
| Apex_Q2_Cof | c_tq1 | +0.3666 | -0.0897 | +0.6334 | +0.5266 | +0.1379 |
| Apex_Q2_Cof | c_tq2 | +0.1638 | -0.3101 | +0.5546 | +0.1993 | +0.1082 |
| Apex_Q2_Cof | c_tms1 | +0.1459 | -0.2070 | +0.4508 | +0.2815 | -0.0419 |
| Apex_Q2_Cof | c_tms2 | +0.0500 | -0.2378 | +0.3398 | +0.1312 | -0.0676 |
| Apex_Q2_Cof | w_olam1 | +0.0939 | -0.1336 | +0.2914 | +0.1704 | +0.0202 |
| Apex_Q2_Cof | w_olam2 | +0.0445 | -0.1733 | +0.2334 | +0.1066 | -0.0123 |
| Apex_Q2_Cof | w_oga1 | +0.1766 | -0.1060 | +0.3818 | +0.1184 | +0.1284 |
| Apex_Q2_Cof | w_oga2 | +0.1480 | -0.0618 | +0.2993 | +0.0542 | +0.1333 |
## Scalar weights

| Arm | Weight | Value |
| --- | --- | --- |
| Apex_Q1_Cof | b_c | 0.1031 |
| Apex_Q1_Cof | w_c4 | 0.5316 |
| Apex_Q1_Cof | w_cc | 0.2922 |
| Apex_Q1_Cof | w_cd | 0.5327 |
| Apex_Q1_Cof | w_ce | 0.1082 |
| Apex_Q1_Cof | w_cf | 0.3889 |
| Apex_Q1_Cof | w_cp | 0.4515 |
| Apex_Q1_Cof | w_cq | 0.4604 |
| Apex_Q1_Cof | w_qc | 0.1171 |
| Apex_Q1_Cof | w_qf | 0.1958 |
| Apex_Q1_Cof | w_ql | 0.5482 |
| Apex_Q1_Cof | w_qn | 0.5913 |
| Apex_Q1_Cof | w_qp | 0.0076 |
| Apex_Q1_Cof | w_qq | 0.6796 |
| Apex_Q1_Cof | w_qs | 0.5889 |
| Apex_Q1_Cof | w_qu | 0.8101 |
| Apex_Q2_Cof | b_c1 | 0.0726 |
| Apex_Q2_Cof | b_c2 | 0.0392 |
| Apex_Q2_Cof | w1_c2 | 0.2352 |
| Apex_Q2_Cof | w1_c4 | 0.1943 |
| Apex_Q2_Cof | w1_cc | 0.2449 |
| Apex_Q2_Cof | w1_ce | 0.1646 |
| Apex_Q2_Cof | w1_cf | 0.3619 |
| Apex_Q2_Cof | w1_cp | 0.0041 |
| Apex_Q2_Cof | w1_cq | 0.4721 |
| Apex_Q2_Cof | w1_qf | 0.0865 |
| Apex_Q2_Cof | w1_ql | 0.4098 |
| Apex_Q2_Cof | w1_qn | 0.6093 |
| Apex_Q2_Cof | w1_qp | 0.1633 |
| Apex_Q2_Cof | w1_qq | 0.6675 |
| Apex_Q2_Cof | w1_qs | 0.6851 |
| Apex_Q2_Cof | w1_qu | 0.2870 |
| Apex_Q2_Cof | w2_c1 | 0.2078 |
| Apex_Q2_Cof | w2_c4 | 0.1161 |
| Apex_Q2_Cof | w2_cc | 0.2026 |
| Apex_Q2_Cof | w2_cd | -0.0152 |
| Apex_Q2_Cof | w2_ce2 | 0.3167 |
| Apex_Q2_Cof | w2_cf | 0.3346 |
| Apex_Q2_Cof | w2_cp | 0.1937 |
| Apex_Q2_Cof | w2_qc | 0.3938 |
| Apex_Q2_Cof | w2_qf | 0.3953 |
| Apex_Q2_Cof | w2_ql | 0.4098 |
| Apex_Q2_Cof | w2_qp | 0.0676 |
| Apex_Q2_Cof | w2_qq | 0.5893 |
| Apex_Q2_Cof | w2_qs | 0.7231 |
| Apex_Q2_Cof | w2_qu | 0.6519 |
| Apex_Q2_Cof | w_q12 | 0.7513 |
| Apex_Q2_Cof | w_q21 | -0.2732 |
## Training and recurrence

Every fit uses the fixed hybrid loss `0.70*sig(-4m) + 0.15*sig(-1.5m) + 0.15*softplus(-4m)/(4*norm)`, AdamW with gradient clip 2.0, fused/capturable optimizer, per-(n,k) CUDA graphs, two eager cuBLAS warmups before capture, `checkpoint = training` and zero mixed-size padding. Cold arms use the six-point supervision `(19,29,39,45,48,49)` cosine-annealed from `(.06,.08,.10,.12,.14,.50)` to `(.01,.02,.03,.08,.14,.72)`.

| Fit | Updates | Selected | Selection mean | OHFM failures | Seconds |
| --- | --- | --- | --- | --- | --- |
| Apex_Q1_Cof_W | 2400 | 2400 | 21.5024 | 9587 | 1865.1 |
| Apex_Q1_Cof_W3 | 1400 | 1400 | 18.3236 | 4200 | 1946.5 |
| Apex_Q1_Cof_G | 1400 | 700 | 16.5200 | 5600 | 952.9 |
| Apex_Q1_Cof_H1 | 1400 | 1400 | 23.9659 | 5600 | 1215.5 |
| Apex_Q1_Cof_H2 | 1200 | 1200 | 18.9935 | 3600 | 868.5 |
| Apex_Q2_Cof_W | 2400 | 2400 | 21.6124 | 9589 | 2011.1 |
| Apex_Q2_Cof_W3 | 1400 | 1400 | 18.7405 | 4200 | 2709.4 |
| Apex_Q2_Cof_G | 1400 | 1400 | 16.4601 | 5600 | 1306.0 |
| Apex_Q2_Cof_H1 | 1400 | 1400 | 23.8463 | 5600 | 1114.2 |
| Apex_Q2_Cof_H2 | 1200 | 1200 | 19.0080 | 3600 | 497.6 |

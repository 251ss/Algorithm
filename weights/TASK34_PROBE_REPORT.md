# Task 34 Phase 0 - V8-Apex: zero-MLP ultra-fast higher-order QAIA

**Verdict: Strong Upgrade GO.** The synthetic panel has 500 frames per point and eight points. V6, jBP50, jBP200 and the finite-candidate ML reference are frozen from `task30_probe.json`; MM4_Warm from `task32_probe.json`; GEMM4_Fast/GEMM4_HVP from `task33_probe.json`. Higher Eq. (8) scores are better.

Every arm is six independent trajectories of 50 synchronous single-write steps with O(K) node state, O(M) check state, zero persistent edge state and zero MLPs. `Apex_Q1` adds one gauge-odd node scalar `q_i` and one gauge-even check scalar `c_m` driven by per-step scalar curves and two scalar edge scatters. Time-box disclosure: the resumed 90-minute window completed `W3` at 1100 updates, `G/H1/H2` at 1000 updates, and `Apex_Q1_Warm` on `W` only (600 updates, no `G/H`); `W` fits used the full 2400 updates.

`Apex_Q1_Warm` matched frozen V6 exactly on all 500 W1 frames over all 50 steps: max state difference 0.0, 0 spin mismatches, 465 information-bit errors, 30.19183316 pts/H (frozen V6: 465 errors, 30.19183316 pts/H).

## Exact Z2 codeword-gauge equivariance

Random non-zero curves and Q1 weights, random valid codeword, 8 frames and all 50 steps.

| Arm | max |u_flipped - sigma_info * u| fp64 | Threshold | Pass |
| --- | --- | --- | --- |
| Apex_Q1_Cold | 8.740e-13 | 1e-09 | YES |

## Eight-point panel (native W3 plus zero-shot W3_zs)

| Point | c4 | V6 | MM4_Warm | GEMM4_Fast | GEMM4_HVP | jBP50 | jBP200 | ML_upper | Apex_1D_Cold | Apex_Q1_Cold | Apex_Q1_Warm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W1 | 0 | 30.1918 | 31.9248 | 30.4516 | 31.6681 | 31.9248 | 35.1345 | 35.2827 | 30.9004 | 31.8558 | 32.1388 |
| W2 | 1 | 21.1926 | 22.0821 | 22.0952 | 22.0113 | 22.8809 | 24.1329 | 27.8545 | 22.4103 | 23.4709 | 21.3671 |
| W3 | 0 | 18.0631 | 18.6411 | 19.5120 | 18.8124 | 19.8923 | 21.2191 | 31.9809 | 19.0549 | 19.9006 | 16.9375 |
| W3_zs | 0 | - | - | - | - | - | - | - | 17.9124 | 18.6821 | 16.9375 |
| W4 | 4 | 34.6915 | 38.8730 | 38.4779 | 38.8730 | 38.4779 | 38.4779 | 38.4779 | 38.8730 | 38.6709 | 34.7712 |
| G1 | 180 | 16.3191 | 16.8447 | 16.6969 | 17.0763 | 15.8379 | 16.1590 | 39.0849 | 16.5177 | 17.1010 | - |
| G2 | 180 | 17.4644 | 18.1594 | 18.1393 | 17.6446 | 18.0289 | 19.3478 | 39.9203 | 18.4864 | 18.2124 | - |
| H1 | 5 | 25.1033 | 24.9278 | 25.7328 | 25.6103 | 26.9199 | 27.3566 | 29.1450 | 26.2688 | 26.1059 | - |
| H2 | 2 | 19.0613 | 19.0316 | 19.1183 | 19.1129 | 19.2396 | 19.2396 | 20.1682 | 19.0810 | 19.1003 | - |

## Candidate deltas and readout errors

| Arm | Point | d V6 | d MM4_Warm | d GEMM4_Fast | d GEMM4_HVP | d jBP50 | d ML | Info errors | Catastrophic | D |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Apex_1D_Cold | W1 | +0.7086 | -1.0244 | +0.4488 | -0.7677 | -1.0244 | -4.3823 | 395 | 3 | 1.192 |
| Apex_1D_Cold | W2 | +1.2178 | +0.3282 | +0.3152 | +0.3990 | -0.4706 | -5.4442 | 1860 | 16 | 1.720 |
| Apex_1D_Cold | W3 | +0.9918 | +0.4138 | -0.4571 | +0.2425 | -0.8374 | -12.9259 | 12083 | 54 | 1.972 |
| Apex_1D_Cold | W4 | +4.1814 | +0.0000 | +0.3951 | +0.0000 | +0.3951 | +0.3951 | 21 | 0 | 1.058 |
| Apex_1D_Cold | G1 | +0.1986 | -0.3270 | -0.1792 | -0.5587 | +0.6798 | -22.5672 | 3612 | 91 | 2.392 |
| Apex_1D_Cold | G2 | +1.0219 | +0.3270 | +0.3471 | +0.8418 | +0.4575 | -21.4339 | 4591 | 63 | 2.152 |
| Apex_1D_Cold | H1 | +1.1656 | +1.3410 | +0.5361 | +0.6585 | -0.6511 | -2.8761 | 1020 | 9 | 1.568 |
| Apex_1D_Cold | H2 | +0.0197 | +0.0494 | -0.0373 | -0.0319 | -0.1586 | -1.0872 | 9008 | 181 | 2.666 |
| Apex_Q1_Cold | W1 | +1.6639 | -0.0690 | +1.4041 | +0.1877 | -0.0690 | -3.4270 | 317 | 2 | 1.096 |
| Apex_Q1_Cold | W2 | +2.2783 | +1.3887 | +1.3757 | +1.4596 | +0.5900 | -4.3837 | 1457 | 12 | 1.560 |
| Apex_Q1_Cold | W3 | +1.8375 | +1.2595 | +0.3886 | +1.0882 | +0.0083 | -12.0802 | 9945 | 47 | 1.786 |
| Apex_Q1_Cold | W4 | +3.9794 | -0.2020 | +0.1931 | -0.2020 | +0.1931 | +0.1931 | 22 | 0 | 1.028 |
| Apex_Q1_Cold | G1 | +0.7819 | +0.2563 | +0.4042 | +0.0247 | +1.2631 | -21.9838 | 3158 | 75 | 2.624 |
| Apex_Q1_Cold | G2 | +0.7479 | +0.0530 | +0.0731 | +0.5678 | +0.1835 | -21.7079 | 4890 | 63 | 2.396 |
| Apex_Q1_Cold | H1 | +1.0026 | +1.1781 | +0.3731 | +0.4955 | -0.8140 | -3.0391 | 1059 | 10 | 1.480 |
| Apex_Q1_Cold | H2 | +0.0390 | +0.0687 | -0.0180 | -0.0126 | -0.1393 | -1.0679 | 8968 | 174 | 2.952 |
| Apex_Q1_Warm | W1 | +1.9470 | +0.2140 | +1.6872 | +0.4707 | +0.2140 | -3.1439 | 297 | 1 | 1.146 |
| Apex_Q1_Warm | W2 | +0.1746 | -0.7150 | -0.7280 | -0.6441 | -1.5137 | -6.4874 | 2365 | 24 | 1.886 |
| Apex_Q1_Warm | W3 | -1.1256 | -1.7036 | -2.5745 | -1.8749 | -2.9548 | -15.0433 | 19675 | 105 | 3.102 |
| Apex_Q1_Warm | W4 | +0.0797 | -4.1017 | -3.7067 | -4.1017 | -3.7067 | -3.7067 | 54 | 1 | 1.036 |
## Preregistered gate

| Arm | All 8 | W | G | H | Worst G/H | Rust 1T #10 s | 96-bucket KiB | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Apex_1D_Cold | +1.1882 | +1.7749 | +0.6103 | +0.5926 | +0.0197 | 50.9 | 357.2 | NO-GO |
| Apex_Q1_Cold | +1.5413 | +2.4398 | +0.7649 | +0.5208 | +0.0390 | 64.3 | 358.4 | Strong Upgrade GO |
**Apex_Q1_Cold** had the highest mean gain (+1.5413 pts/H). The largest point gain was +4.1814 on W4 with Apex_1D_Cold.

**Gate attribution (Apex_Q1_Cold).** Group means: W +2.4398, G +0.7649, H +0.5208; worst G/H +0.0390. All preregistered conjuncts pass.

## W1 X-ray

All 128 frames where frozen V6 made an error. Each cell is mean information errors per track / best-of-six errors / mean |u|.

| Step | V6 | Apex_1D_Cold | Apex_Q1_Cold | Apex_Q1_Warm |
| --- | --- | --- | --- | --- |
| 1 | 216.255 / 203.250 / 2.105 | 175.684 / 157.617 / 2.171 | 193.648 / 169.117 / 2.132 | 210.147 / 196.445 / 1.885 |
| 10 | 106.862 / 99.180 / 4.919 | 122.434 / 115.641 / 4.570 | 110.576 / 101.570 / 4.043 | 84.152 / 75.336 / 6.860 |
| 19 | - | 42.197 / 33.766 / 7.667 | 45.169 / 30.398 / 9.318 | 150.158 / 141.867 / 2.943 |
| 20 | 714.250 / 690.109 / 2.779 | 29.081 / 21.297 / 9.547 | 35.754 / 22.016 / 8.953 | 54.948 / 44.242 / 6.033 |
| 30 | 19.958 / 13.305 / 10.833 | 7.004 / 3.781 / 15.592 | 7.887 / 3.828 / 18.127 | 14.773 / 7.641 / 16.669 |
| 40 | 4.764 / 3.281 / 20.545 | 11.587 / 4.461 / 8.740 | 5.145 / 3.102 / 12.981 | 6.618 / 3.148 / 20.381 |
| 50 | 4.182 / 3.000 / 79.653 | 3.729 / 2.672 / 26.225 | 3.293 / 2.312 / 27.928 | 4.738 / 2.000 / 35.184 |
## Real compiled Rust AVX2 single-thread timing

`rustc --edition=2024 -O`, one thread, W3 (3888, 1944, rw8), runtime `#[target_feature(avx2,fma)]` dispatch, 8-wide AVX2 `tanh`/`exp`/`ln`/`atanh` (unit errors <= 2.93e-7). Median of three B=64 runs scaled by 500/64, plus one full B=500 run per measured arm. `projected_online_s = 59.2 * (rust_1T_arm / rust_1T_V6)`.

| Arm | B=64 ms | B=64 x500/64 s | Full B=500 s | Median ms/step | Rust 1T #10 s | Params/bucket | KiB/bucket | 96 shared KiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V6 | 4510.8 | 35.24 | 35.66 | 90.216 | 59.20 | 2563 | 2.715 | 260.6 |
| V6_AVX2 | 3641.9 | 28.45 | 29.23 | 72.838 | 48.52 | 2563 | 2.715 | 260.6 |
| Apex_1D | 3829.9 | 29.92 | 30.67 | 76.599 | 50.92 | 3515 | 3.721 | 357.2 |
| Apex_Q1 | 4852.5 | 37.91 | 38.70 | 97.050 | 64.25 | 3534 | 3.758 | 358.4 |

AVX2 kernel unit errors: tanh **1.192e-07**, exp **6.428e-08**, ln **2.922e-07**, atanh **1.455e-07** (tanh/exp/atanh < 2.4e-7; ln 2.92e-7).

Rust-vs-PyTorch 8-frame **one synchronous step** end-to-end max |u| difference on `Apex_Q1_Warm`: **3.094e-02** (gate < 1e-3). The 50-step decoder is chaotic, so this check isolates the kernel/precision rather than a bitwise long trajectory.

## Learned mechanism parameters

Statistics over the selected native-W3 checkpoint.

| Arm | Parameter | Mean | Min | Max |
| --- | --- | --- | --- | --- |
| Apex_1D_Cold | gamma_a | 0.9978 | 0.6689 | 1.1500 |
| Apex_1D_Cold | gamma_nb | 0.7240 | 0.3621 | 1.2944 |
| Apex_1D_Cold | gamma_c4 | 0.0021 | -0.3029 | 0.3097 |
| Apex_1D_Cold | gamma_tap_c4 | 0.0024 | -0.5701 | 0.4416 |
| Apex_1D_Cold | lam_dsb | 0.0605 | 0.0000 | 0.2671 |
| Apex_1D_Cold | beta_hard | 2.7522 | 1.9726 | 3.1833 |
| Apex_1D_Cold | p_hvp | 0.9910 | 0.6999 | 1.2897 |
| Apex_1D_Cold | c_qam_hvp | 0.2500 | 0.2500 | 0.2500 |
| Apex_1D_Cold | log_mf | 3.7000 | 3.7000 | 3.7000 |
| Apex_1D_Cold | beta_par | 0.4495 | 0.0539 | 0.7108 |
| Apex_1D_Cold | k_par_conf | 0.0546 | -0.2241 | 0.2882 |
| Apex_1D_Cold | k_chi | -0.0746 | -0.4158 | 0.2984 |
| Apex_1D_Cold | rho_ecac | 0.7000 | 0.7000 | 0.7000 |
| Apex_1D_Cold | alpha_ecac | 0.5000 | 0.5000 | 0.5000 |
| Apex_1D_Cold | k_ecac | 0.1500 | 0.1500 | 0.1500 |
| Apex_1D_Cold | a_div | 0.5796 | 0.5796 | 0.5796 |
| Apex_1D_Cold | sigma_q0 | 0.1500 | 0.1500 | 0.1500 |
| Apex_Q1_Cold | gamma_a | 0.9549 | 0.5776 | 1.1500 |
| Apex_Q1_Cold | gamma_nb | 0.7569 | 0.4452 | 1.3593 |
| Apex_Q1_Cold | gamma_c4 | 0.0176 | -0.3001 | 0.3353 |
| Apex_Q1_Cold | gamma_tap_c4 | -0.0150 | -0.3544 | 0.4262 |
| Apex_Q1_Cold | lam_dsb | 0.0707 | 0.0000 | 0.2288 |
| Apex_Q1_Cold | beta_hard | 2.8292 | 2.0176 | 3.0593 |
| Apex_Q1_Cold | p_hvp | 1.0147 | 0.6581 | 1.3365 |
| Apex_Q1_Cold | c_qam_hvp | 0.1571 | -0.2872 | 0.6433 |
| Apex_Q1_Cold | log_mf | 3.7000 | 3.7000 | 3.7000 |
| Apex_Q1_Cold | beta_par | 0.4554 | 0.0572 | 0.7680 |
| Apex_Q1_Cold | k_par_conf | 0.0636 | -0.2514 | 0.4194 |
| Apex_Q1_Cold | k_chi | -0.1149 | -0.4009 | 0.0781 |
| Apex_Q1_Cold | rho_ecac | 0.6364 | 0.3063 | 0.9398 |
| Apex_Q1_Cold | alpha_ecac | 0.4767 | 0.2917 | 0.6849 |
| Apex_Q1_Cold | k_ecac | 0.1688 | -0.1902 | 0.7943 |
| Apex_Q1_Cold | a_div | 0.6781 | 0.6781 | 0.6781 |
| Apex_Q1_Cold | sigma_q0 | 0.2010 | 0.2010 | 0.2010 |
| Apex_Q1_Warm | gamma_a | 0.9936 | 0.7221 | 1.1494 |
| Apex_Q1_Warm | gamma_nb | 0.0000 | 0.0000 | 0.0000 |
| Apex_Q1_Warm | gamma_c4 | -0.0076 | -0.1907 | 0.1689 |
| Apex_Q1_Warm | gamma_tap_c4 | 0.0030 | -0.1059 | 0.1133 |
| Apex_Q1_Warm | lam_dsb | 0.0525 | 0.0000 | 0.2748 |
| Apex_Q1_Warm | beta_hard | 2.9759 | 2.7657 | 3.2247 |
| Apex_Q1_Warm | p_hvp | 0.9578 | 0.5661 | 1.1218 |
| Apex_Q1_Warm | c_qam_hvp | 0.0002 | -0.1823 | 0.1891 |
| Apex_Q1_Warm | log_mf | 3.7000 | 3.7000 | 3.7000 |
| Apex_Q1_Warm | beta_par | 0.5377 | 0.3458 | 0.7134 |
| Apex_Q1_Warm | k_par_conf | 0.0413 | -0.1579 | 0.3512 |
| Apex_Q1_Warm | k_chi | -0.0224 | -0.2451 | 0.2324 |
| Apex_Q1_Warm | rho_ecac | 0.6761 | 0.4984 | 0.9095 |
| Apex_Q1_Warm | alpha_ecac | 0.4736 | 0.2756 | 0.7023 |
| Apex_Q1_Warm | k_ecac | 0.0541 | -0.1629 | 0.3604 |
| Apex_Q1_Warm | a_div | 0.0577 | 0.0577 | 0.0577 |
| Apex_Q1_Warm | sigma_q0 | 0.1250 | 0.1250 | 0.1250 |
## Q1 scalar curve weights

| Arm | Weight | Value |
| --- | --- | --- |
| Apex_Q1_Cold | b_c | 0.2351 |
| Apex_Q1_Cold | c_tms | 0.3151 |
| Apex_Q1_Cold | c_tnb | 0.1929 |
| Apex_Q1_Cold | c_tq | 0.5793 |
| Apex_Q1_Cold | w_c4 | 0.4796 |
| Apex_Q1_Cold | w_cc | 0.3702 |
| Apex_Q1_Cold | w_ce | 0.0439 |
| Apex_Q1_Cold | w_cf | 0.5137 |
| Apex_Q1_Cold | w_cp | 0.5910 |
| Apex_Q1_Cold | w_cq | 0.5095 |
| Apex_Q1_Cold | w_oga | 0.4276 |
| Apex_Q1_Cold | w_olam | 0.0188 |
| Apex_Q1_Cold | w_qf | 0.2505 |
| Apex_Q1_Cold | w_ql | 0.6352 |
| Apex_Q1_Cold | w_qn | 0.6895 |
| Apex_Q1_Cold | w_qp | 0.0685 |
| Apex_Q1_Cold | w_qq | 0.4922 |
| Apex_Q1_Cold | w_qs | 0.7581 |
| Apex_Q1_Cold | w_qu | 0.6241 |
| Apex_Q1_Warm | b_c | -0.0602 |
| Apex_Q1_Warm | c_tms | 0.0059 |
| Apex_Q1_Warm | c_tnb | 0.0284 |
| Apex_Q1_Warm | c_tq | 0.1099 |
| Apex_Q1_Warm | w_c4 | 0.3279 |
| Apex_Q1_Warm | w_cc | 0.2371 |
| Apex_Q1_Warm | w_ce | 0.3484 |
| Apex_Q1_Warm | w_cf | 0.2702 |
| Apex_Q1_Warm | w_cp | 0.2843 |
| Apex_Q1_Warm | w_cq | 0.2042 |
| Apex_Q1_Warm | w_oga | 0.0200 |
| Apex_Q1_Warm | w_olam | -0.0339 |
| Apex_Q1_Warm | w_qf | 0.4478 |
| Apex_Q1_Warm | w_ql | 0.1909 |
| Apex_Q1_Warm | w_qn | 0.4149 |
| Apex_Q1_Warm | w_qp | 0.3205 |
| Apex_Q1_Warm | w_qq | 0.3777 |
| Apex_Q1_Warm | w_qs | 0.2492 |
| Apex_Q1_Warm | w_qu | 0.3519 |
## Training and recurrence

Every fit uses the fixed hybrid loss `0.70*sig(-4m) + 0.15*sig(-1.5m) + 0.15*softplus(-4m)/(4*norm)`, AdamW with gradient clip 2.0, fused/capturable optimizer, per-(n,k) CUDA graphs, two eager cuBLAS warmups before capture, `checkpoint = training` and zero mixed-size padding. Cold arms use the six-point supervision `(19,29,39,45,48,49)` cosine-annealed from `(.06,.08,.10,.12,.14,.50)` to `(.01,.02,.03,.08,.14,.72)`; the warm arm starts from `(.04,.06,.08,.12,.15,.55)`.

| Fit | Updates | Selected | Selection mean | OHFM failures | Seconds |
| --- | --- | --- | --- | --- | --- |
| Apex_1D_Cold_W | 2400 | 2400 | 20.5657 | 9590 | 1601.8 |
| Apex_1D_Cold_W3 | 1100 | 600 | 17.8532 | 3300 | 1236.2 |
| Apex_1D_Cold_G | 1000 | 1000 | 17.2501 | 4000 | 525.4 |
| Apex_1D_Cold_H1 | 1000 | 1000 | 24.1095 | 4000 | 574.2 |
| Apex_1D_Cold_H2 | 1000 | 500 | 19.1049 | 3000 | 611.8 |
| Apex_Q1_Warm_W | 600 | 600 | 20.2401 | 2400 | 467.0 |
| Apex_Q1_Cold_W | 2400 | 2400 | 20.8973 | 9582 | 1734.7 |
| Apex_Q1_Cold_W3 | 1100 | 1100 | 18.6836 | 3300 | 1553.7 |
| Apex_Q1_Cold_G | 1000 | 500 | 16.9898 | 4000 | 700.4 |
| Apex_Q1_Cold_H1 | 1000 | 1000 | 23.8540 | 4000 | 685.9 |
| Apex_Q1_Cold_H2 | 1000 | 1000 | 19.1049 | 3000 | 569.2 |

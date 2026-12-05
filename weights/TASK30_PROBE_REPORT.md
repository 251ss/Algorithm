# Task 30 Phase 0 — QAIA architecture probe

**NO-GO** against the preregistered synthetic gate.

Every graph has the requested regular degrees. W graphs use low_cycle with eight candidates. G and H use degree-preserving switches to reach the specified c4 ranges. Each evaluation point uses 500 frames. Training, checkpoint selection and evaluation use seeds 30261201, 30261202 and 30261203. Each arm uses four parameter sets. H1 and H2 were trained separately. W1 and W3 have lengths unseen during training. Frozen V6 uses the v15 native recurrence, parameters and ten-candidate readout.

A uses the smooth cold-start HyperCavity schedule. The W1 inversion trace motivated the cold start. The optional V6 warm start was outside this run. B is clean-slate VecQAIA. C is full N-spin QAIA with parity-check dynamics and exact symmetric pair coefficients (2u, b, u). Post1 adds one candidate after the six terminal trajectories. The finite-candidate `ML_upper` chooses by exact pair likelihood among the truth word and evaluated decoder outputs. Lower BER and higher likelihood can rank words differently.

## Eq. (8) scores in points/H

| Point | N/K/rw/SNR | c4 | V6 | jBP50 | jBP200 | ML_upper | A | B | C | C_Post1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W1 | 1944/972/8/6.8 | 0 | 30.1918 | 31.9248 | 35.1345 | 35.2827 | 14.6483 | 15.9049 | 17.9188 | 17.9543 |
| W2 | 1296/648/7/6.2 | 1 | 21.1926 | 22.8809 | 24.1329 | 27.8545 | 12.3056 | 13.1753 | 13.8526 | 13.8925 |
| W3 | 3888/1944/8/6.2 | 0 | 18.0631 | 19.8923 | 21.2191 | 31.9809 | 9.0300 | 9.4344 | 10.4758 | 10.4931 |
| W4 | 648/324/8/7.5 | 4 | 34.6915 | 38.4779 | 38.4779 | 38.4779 | 21.6380 | 21.2458 | 22.5721 | 22.6503 |
| G1 | 648/324/9/6.8 | 180 | 16.3191 | 15.8379 | 16.1590 | 39.0849 | 11.2849 | 11.1799 | 12.5105 | 12.5416 |
| G2 | 1296/648/9/6.8 | 180 | 17.4644 | 18.0289 | 19.3478 | 39.9203 | 11.2394 | 10.8740 | 12.4997 | 12.5306 |
| H1 | 1296/864/9/9.1 | 5 | 25.1033 | 26.9199 | 27.3566 | 29.1450 | 15.2104 | 15.4245 | 17.9113 | 17.9026 |
| H2 | 1944/1458/7/10.6 | 2 | 19.0613 | 19.2396 | 19.2396 | 20.1682 | 16.9796 | 16.0758 | 18.0723 | 18.0480 |

## Gains over frozen V6

| Variant | W1 | W2 | W3 | W4 | G1 | G2 | H1 | H2 | All | W mean | G mean | H mean | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | -15.5435 | -8.8870 | -9.0331 | -13.0535 | -5.0342 | -6.2250 | -9.8929 | -2.0817 | -8.7189 | -11.6293 | -5.6296 | -5.9873 | NO-GO |
| B | -14.2869 | -8.0173 | -8.6287 | -13.4457 | -5.1392 | -6.5905 | -9.6788 | -2.9855 | -8.5966 | -11.0946 | -5.8648 | -6.3322 | NO-GO |
| C | -12.2731 | -7.3400 | -7.5873 | -12.1195 | -3.8086 | -4.9647 | -7.1920 | -0.9889 | -7.0342 | -9.8299 | -4.3867 | -4.0904 | NO-GO |
| A_Post1 | -15.5378 | -8.8820 | -9.0324 | -12.9467 | -5.0280 | -6.2213 | -9.8432 | -2.0501 | -8.6927 | -11.5997 | -5.6247 | -5.9466 | NO-GO |
| B_Post1 | -14.2502 | -7.9848 | -8.6264 | -13.3846 | -5.1272 | -6.5749 | -9.6574 | -2.9091 | -8.5643 | -11.0615 | -5.8510 | -6.2832 | NO-GO |
| C_Post1 | -12.2375 | -7.3001 | -7.5700 | -12.0412 | -3.7774 | -4.9339 | -7.2007 | -1.0133 | -7.0093 | -9.7872 | -4.3556 | -4.1070 | NO-GO |
| V6_Post1 | +0.0000 | +0.0000 | +0.0011 | +0.0000 | +0.0173 | +0.0000 | +0.0000 | -0.0029 | +0.0019 | +0.0003 | +0.0086 | -0.0014 | NO-GO |

The gate requires ≥+2.0 overall, ≥+2.5 across W, non-negative deltas at each G and H point, single-thread projection <95 s and parameters <512 KiB.

## Errors, catastrophic frames and diversity

Each cell gives total information-bit errors / frames with >20 errors / mean distinct terminal trajectories. The dash denotes an inapplicable diversity metric.

| Point | V6 | jBP50 | jBP200 | ML_upper | A | B | C | C_Post1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W1 | 465 / 3 / 1.116 | 312 / 3 / — | 149 / 0 / — | 144 / 0 / — | 16665 / 162 / 4.558 | 12478 / 120 / 3.984 | 7848 / 91 / 3.886 | 7784 / 93 / 3.886 |
| W2 | 2462 / 23 / 1.910 | 1669 / 14 / — | 1251 / 9 / — | 531 / 0 / — | 19054 / 266 / 5.446 | 15596 / 210 / 5.132 | 13344 / 216 / 5.290 | 13222 / 215 / 5.290 |
| W3 | 15183 / 72 / 2.496 | 9964 / 52 / — | 7341 / 31 / — | 616 / 0 / — | 121525 / 492 / 5.996 | 110720 / 468 / 5.980 | 87113 / 467 / 5.986 | 86767 / 467 / 5.986 |
| W4 | 55 / 1 / 1.070 | 23 / 0 / — | 23 / 0 / — | 23 / 0 / — | 1111 / 25 / 2.082 | 1216 / 29 / 1.794 | 896 / 21 / 1.588 | 880 / 21 / 1.588 |
| G1 | 3781 / 90 / 2.504 | 4224 / 112 / — | 3923 / 102 / — | 20 / 0 / — | 12051 / 283 / 4.814 | 12346 / 261 / 4.612 | 9088 / 211 / 4.198 | 9023 / 212 / 4.198 |
| G2 | 5809 / 72 / 2.242 | 5101 / 70 / — | 3765 / 50 / — | 33 / 0 / — | 24356 / 310 / 5.202 | 26494 / 306 / 4.928 | 18221 / 251 / 4.678 | 18092 / 251 / 4.678 |
| H1 | 1334 / 17 / 1.722 | 878 / 8 / — | 794 / 6 / — | 526 / 1 / — | 13015 / 260 / 5.592 | 12389 / 237 / 5.314 | 6988 / 138 / 4.682 | 7002 / 139 / 4.682 |
| H2 | 9049 / 183 / 4.466 | 8685 / 162 / — | 8685 / 162 / — | 7013 / 134 / — | 14614 / 409 / 5.364 | 17995 / 466 / 5.826 | 11363 / 293 / 3.942 | 11427 / 298 / 3.942 |

| Point | V6 + Post1 | A + Post1 | B + Post1 |
| --- | --- | --- | --- |
| W1 | 465 / 3 / 1.116 | 16643 / 162 / 4.558 | 12373 / 119 / 3.984 |
| W2 | 2462 / 23 / 1.910 | 19032 / 266 / 5.446 | 15480 / 210 / 5.132 |
| W3 | 15179 / 72 / 2.496 | 121507 / 492 / 5.996 | 110661 / 468 / 5.980 |
| W4 | 55 / 1 / 1.070 | 1084 / 25 / 2.082 | 1199 / 29 / 1.794 |
| G1 | 3766 / 90 / 2.504 | 12034 / 282 / 4.814 | 12312 / 261 / 4.612 |
| G2 | 5809 / 72 / 2.242 | 24335 / 311 / 5.202 | 26399 / 306 / 4.928 |
| H1 | 1334 / 17 / 1.722 | 12867 / 258 / 5.592 | 12328 / 239 / 5.314 |
| H2 | 9055 / 183 / 4.466 | 14508 / 404 / 5.364 | 17681 / 463 / 5.826 |

## W1 X-ray

The cohort contains 128 frames where frozen V6 returned an incorrect word. Each cell is mean information-bit errors across all six trajectories / mean |u| on information spins. The JSON also stores the mean per-frame best-track error count.

| Completed step | V6 | A | B | C |
| --- | --- | --- | --- | --- |
| 1 | 216.255 / 2.105 | 109.741 / 1.082 | 110.865 / 1.100 | 122.186 / 1.010 |
| 10 | 106.862 / 4.919 | 76.201 / 4.226 | 65.048 / 3.189 | 66.055 / 3.235 |
| 20 | 714.250 / 2.779 | 67.510 / 4.465 | 52.841 / 3.465 | 46.908 / 3.258 |
| 30 | 19.958 / 10.833 | 61.586 / 4.537 | 49.120 / 3.532 | 37.065 / 3.385 |
| 40 | 4.764 / 20.545 | 59.350 / 4.681 | 46.055 / 3.669 | 30.711 / 3.422 |
| 50 | 4.182 / 79.653 | 58.267 / 4.779 | 45.253 / 4.228 | 27.521 / 4.774 |

## W3 runtime and parameter projection

Median of five trials, eight frames × six tracks × 50 steps. GPU uses CUDA events and graph replay. CPU uses eager PyTorch with one thread. The #10 projection multiplies the relative recurrence cost by 59.2 s. Post1 shares its parent recurrence. Its separate final update and runtime-port effects are outside the extrapolation.

| Decoder | GPU ms/step | GPU ratio | CPU ms/step | CPU ratio | Projected #10 s | All params | KiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V6 | 0.68853 | 1.0000 | 77.32742 | 1.0000 | 59.20 | 246048 | 260.625 |
| A | 0.58497 | 0.8496 | 68.93667 | 0.8915 | 52.78 | 2256 | 8.812 |
| B | 0.50821 | 0.7381 | 58.50479 | 0.7566 | 44.79 | 1988 | 7.766 |
| C | 0.39110 | 0.5680 | 42.46636 | 0.5492 | 32.51 | 288 | 1.125 |

## Training and rule audit

AdamW used 1,200 updates per fit, a 2.0 gradient clip, 0.015 smooth winner temperature and seven supervised checkpoints. Online hard-frame mining used positive exact-likelihood-gap failures and low-margin correct fill after each refresh. Checkpoints at updates 400, 800 and 1,200 were ranked on separate synthetic graphs.

| Arm/regime | Updates | Selected | Selection mean | Mined failures | Fit s |
| --- | --- | --- | --- | --- | --- |
| B_W | 1200 | 1200 | 18.3618 | 240 | 65.8 |
| B_G | 1200 | 400 | 12.9758 | 238 | 66.7 |
| B_H1 | 1200 | 800 | 15.6353 | 240 | 63.6 |
| B_H2 | 1200 | 1200 | 16.0358 | 240 | 67.8 |
| C_W | 1200 | 1200 | 20.0058 | 240 | 37.4 |
| C_G | 1200 | 1200 | 14.8991 | 239 | 38.7 |
| C_H1 | 1200 | 1200 | 18.4178 | 240 | 35.9 |
| C_H2 | 1200 | 1200 | 18.0262 | 240 | 34.7 |
| A_W | 1200 | 1200 | 17.8586 | 239 | 83.4 |
| A_G | 1200 | 1200 | 13.1633 | 240 | 84.8 |
| A_H1 | 1200 | 800 | 15.2997 | 240 | 80.1 |
| A_H2 | 1200 | 1200 | 16.8258 | 240 | 85.7 |

- Six independent trajectories use the same update and schedule. Track-specific random numbers enter only their own forward state.
- The recurrence performs one synchronous state write per variable per step. A and B operate on K variable nodes. C operates on N variable nodes with symmetric pair coupling and explicit parity spins.
- Persistent dynamic storage is node- or check-sized. The static graph and per-step row tensors are edge-sized. The BP benchmark has its own isolated message storage.
- Post1 forms a cross-track agreement weighted terminal consensus of the analog trajectory states, takes one normalized gradient step through systematic parity products, and ranks its re-encoded word with exact pair likelihood.

## Diagnosis

**C** led the three base arms with -7.0342 points/H overall and -9.8299 on W1–W4.

The largest pointwise delta among the tested variants was **+0.0173** for V6_Post1 at G1. The group thresholds for fusing a mechanism are +4.0 on W or +1.5 on H.

- **A** moved from 76.201 to 67.510 errors at steps 10 and 20. Its terminal error count was 58.267 at |u|=4.779. Group gains were -11.6293 on W, -5.6296 on G and -5.9873 on H.
- **B** moved from 65.048 to 52.841 errors at steps 10 and 20. Its terminal error count was 45.253 at |u|=4.228. Group gains were -11.0946 on W, -5.8648 on G and -6.3322 on H.
- **C** moved from 66.055 to 46.908 errors at steps 10 and 20. Its terminal error count was 27.521 at |u|=4.774. Group gains were -9.8299 on W, -4.3867 on G and -4.0904 on H.

Variants meeting a regime-level mechanism threshold — None.

The JSON stores paired frame errors, likelihoods, training snapshots and timing trials.

## Post1 ablation

| Parent | Mean gain | Min gain | Max gain | Frames with higher likelihood |
| --- | --- | --- | --- | --- |
| V6 | +0.0019 | -0.0029 | +0.0173 | 30 |
| A | +0.0262 | +0.0006 | +0.1068 | 316 |
| B | +0.0323 | +0.0023 | +0.0765 | 450 |
| C | +0.0250 | -0.0244 | +0.0783 | 659 |

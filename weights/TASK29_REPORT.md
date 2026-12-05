# Task 29 acceptance

## Decoder compliance

1. Six independent trajectories use shared bucket parameters and equations with separate initial states and `xorshift64` streams. Readout combines their terminal states after the last update.
2. Each trajectory uses 50 synchronous full-vector updates with one write to `u` per step. The first-order parity force and analytic second-order HVP are separate terms in the same update.
3. Persistent dynamics state is limited to nodes and checks.
4. With `USE_POST=false`, readout ranks six hard outputs and four soft averages in one pass. The objective uses exact paired 16-QAM likelihood, with systematic re-encoding on the systematic path and an unsatisfied-check penalty on the non-systematic N-spin path.

## Native alignment, timing and size

The 96-bucket frozen source uses **418,663 B** of the 524,288 B limit. It compiled with `rustc --edition=2024 -O -Dwarnings` and zero warnings. Wall times include process startup and stdin/stdout. RSS is Windows peak working set. The default-thread run uses the same maximum fixture with `QAIA_THREADS` unset.

| Fixture | Bits compared | Python bit mismatches | Parity-failed frames | 1-thread wall (s) | 1-thread RSS (MiB) | Default wall (s) | Default RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sample 1 | 14 | 0 | 0 | 0.010805 | 5.562 | – | – |
| 648 rw8 B=16 systematic | 10368 | 0 | 0 | 0.190867 | 5.574 | – | – |
| 48 B=16 non-systematic | 768 | 0 | 3 | 0.014509 | 5.121 | – | – |
| 3888 rw9 B=500 maximum | 1944000 | 0 | 0 | 21.330462 | 18.441 | 1.580423 | 74.293 |

## Synthetic holdouts

Totals are sums of per-case Eq. (8) points/H.

| Panel | Cases | V12 total | V14 total | V15 total | V15 − V14 |
|---|---:|---:|---:|---:|---:|
| Task 25 holdout | 240 | 5783.205 | 5835.845 | 5859.394 | +23.550 |
| Regular subset | 128 | 3078.598 | 3105.491 | 3114.867 | +9.376 |
| Historical subset | 112 | 2704.607 | 2730.354 | 2744.527 | +14.173 |
| Low-four high-SNR cliff holdout | 12 | 426.456 | 431.948 | 437.482 | +5.534 |

## Post-freeze public37

The frozen decoders were evaluated in one read-only pass. Scores are Eq. (8) points/H.

| Case | N/K | Frames | SNR (dB) | V12 | V14 | V15 |
|---|---|---:|---:|---:|---:|---:|
| 01 | 648/324 | 100 | 6.800 | 14.586 | 17.085 | 16.793 |
| 02 | 648/432 | 100 | 9.600 | 24.988 | 25.941 | 25.941 |
| 03 | 648/486 | 100 | 11.000 | 20.593 | 20.624 | 20.675 |
| 04 | 1296/648 | 100 | 6.800 | 18.487 | 21.143 | 21.904 |
| 05 | 1296/864 | 100 | 9.600 | 32.122 | 32.122 | 32.122 |
| 06 | 1296/972 | 100 | 11.000 | 21.545 | 21.413 | 21.438 |
| 07 | 1944/972 | 100 | 6.800 | 29.920 | 33.064 | 33.156 |
| 08 | 1944/1296 | 100 | 9.600 | 18.051 | 18.219 | 18.219 |
| 09 | 1944/1458 | 100 | 11.000 | 21.442 | 21.263 | 21.368 |
| 10 | 3888/1944 | 100 | 6.800 | 29.522 | 29.522 | 29.563 |
| 11 | 3888/2592 | 100 | 9.600 | 23.758 | 23.929 | 23.929 |
| 12 | 3888/2916 | 100 | 11.000 | 21.084 | 21.109 | 21.109 |
| 13 | 648/324 | 100 | 6.100 | 9.930 | 10.533 | 10.543 |
| 14 | 648/432 | 100 | 10.000 | 24.801 | 24.652 | 24.652 |
| 15 | 648/486 | 100 | 10.600 | 19.210 | 19.270 | 19.270 |
| 16 | 1296/648 | 100 | 6.100 | 20.305 | 20.519 | 20.519 |
| 17 | 1296/864 | 100 | 10.000 | 26.102 | 26.960 | 26.960 |
| 18 | 1296/972 | 100 | 10.600 | 18.548 | 18.628 | 18.628 |
| 19 | 1944/972 | 100 | 6.100 | 20.095 | 20.995 | 21.419 |
| 20 | 1944/1296 | 100 | 10.000 | 19.730 | 19.852 | 19.852 |
| 21 | 1944/1458 | 100 | 10.600 | 18.841 | 18.924 | 18.836 |
| 22 | 3888/1944 | 100 | 6.100 | 14.388 | 16.247 | 16.772 |
| 23 | 3888/2592 | 100 | 10.000 | 35.160 | 35.563 | 35.563 |
| 24 | 3888/2916 | 100 | 10.600 | 19.000 | 18.991 | 19.023 |
| 25 | 648/324 | 100 | 7.000 | 25.661 | 26.241 | 26.241 |
| 26 | 648/432 | 100 | 9.100 | 20.206 | 20.661 | 21.413 |
| 27 | 648/486 | 100 | 11.500 | 24.171 | 24.011 | 23.900 |
| 28 | 1296/648 | 100 | 7.000 | 26.157 | 25.710 | 26.157 |
| 29 | 1296/864 | 100 | 9.100 | 16.279 | 16.348 | 16.359 |
| 30 | 1296/972 | 100 | 11.500 | 24.183 | 24.148 | 24.290 |
| 31 | 1944/972 | 100 | 7.000 | 26.999 | 26.932 | 26.932 |
| 32 | 1944/1296 | 100 | 9.100 | 26.733 | 26.502 | 26.578 |
| 33 | 1944/1458 | 100 | 11.500 | 23.187 | 23.300 | 23.383 |
| 34 | 3888/1944 | 100 | 7.000 | 35.483 | 39.877 | 40.099 |
| 35 | 3888/2592 | 100 | 9.100 | 19.738 | 19.786 | 19.786 |
| 36 | 3888/2916 | 100 | 11.500 | 23.933 | 23.951 | 23.951 |
| publish | 1944/1458 | 500 | 10.300 | 17.603 | 17.643 | 17.649 |
| **Total (37 cases)** | | | | 832.542 | 851.677 | 854.991 |

## Runtime optimization addendum (Task 29C)

The regenerated 96-bucket submission is **423,198 B** (limit 524,288 B) and compiled with `rustc --edition=2024 -O -Dwarnings` with zero warnings. The decoder dispatches to AVX2 without FMA, schedules `(tile, trajectory)` jobs across workers, and reuses worker look-ahead and readout buffers. The single-worker path uses one tile workspace. Multi-worker decoding stages terminal vectors for readout.

Wall times include process startup and piped stdin/stdout on a Core Ultra 7 270K Plus with 24 available threads. The four original large default-thread configurations each use three runs. Each other configuration uses one run. The table gives median wall seconds. The JSON records individual times and peak working-set bytes. Default-thread timings use the original V14 executable. Single-thread V14 uses a temporary build with the `QAIA_THREADS` worker override.

| Fixture | Threads | V14 (s) | Pre-opt V15 (s) | Opt V15 (s) | Opt / V14 | Pre-opt / Opt |
|---|---|---:|---:|---:|---:|---:|
| Sample 1 | 1 | 0.010099 | 0.008657 | 0.009175 | 0.909× | 0.944× |
| Sample 1 | Default | 0.005998 | 0.007291 | 0.004755 | 0.793× | 1.533× |
| 648 rw8 B=16 systematic | 1 | 0.114431 | 0.188079 | 0.187488 | 1.638× | 1.003× |
| 648 rw8 B=16 systematic | Default | 0.020594 | 0.097188 | 0.031383 | 1.524× | 3.097× |
| 48 B=16 non-systematic | 1 | 0.013264 | 0.012491 | 0.012799 | 0.965× | 0.976× |
| 48 B=16 non-systematic | Default | 0.006356 | 0.008578 | 0.006433 | 1.012× | 1.333× |
| 3888 rw9 B=500 SNR 8.0 (step_0) | 1 | 21.766035 | 20.756069 | 21.023451 | 0.966× | 0.987× |
| 3888 rw9 B=500 SNR 8.0 (step_0) | Default | 1.467667 | 1.514377 | 1.427942 | 0.973× | 1.061× |
| 3888 rw9 B=500 SNR 7.0 | 1 | 22.680983 | 38.271086 | 38.378376 | 1.692× | 0.997× |
| 3888 rw9 B=500 SNR 7.0 | Default | 1.531337 | 2.814584 | 2.567875 | 1.677× | 1.096× |
| 3888 rw8 B=500 SNR 6.1 | 1 | 22.649044 | 36.145320 | 36.359821 | 1.605× | 0.994× |
| 3888 rw8 B=500 SNR 6.1 | Default | 1.521364 | 2.538930 | 2.412095 | 1.585× | 1.053× |
| 3888 rw8 B=100 SNR 6.1 | Default | 0.366909 | 1.389428 | 0.535697 | 1.460× | 2.594× |
| 3888 rw8 B=500 SNR 6.1 (Task 29 seed) | 1 | 22.653567 | 36.098157 | 36.559773 | 1.614× | 0.987× |
| 3888 rw8 B=500 SNR 6.1 (Task 29 seed) | Default | 1.490485 | 2.500750 | 2.359633 | 1.583× | 1.060× |

Optimized V15 matched pre-opt V15 across all 15,963,100 bits in 15 fixture/thread combinations. Systematic parity failures and Sample 1 answer mismatches were zero. The non-systematic fixture had three parity-failed frames in each thread mode. The `qaia_v6_panel` readback passed seven fixture/thread checks and the empty-batch check.

On the first rw8 B=500 seed (21264033), both Rust builds differed from `qaia_v6.reference` in eight bits in frame 318 (zero-based) in each thread mode. The CPU reference reproduced the CUDA reference output on the affected eight-frame tile. The follow-up rw8 fixture used the maximum-fixture seed (21261131). The follow-up and the six other fixtures had 0 Python reference mismatches across 12,075,100 bit comparisons. The timings above include both rw8 B=500 seeds.

The active rw9 mid B=500 single-thread comparison measured 38.323800 s with `powf` and 36.817671 s with `ln` plus `exp` (medians). The `ln` plus `exp` variant had 0 mismatches against the reference and 0 against pre-opt V15 on that fixture. The initial rw8 B=500 fixture still had eight reference mismatches with `ln` plus `exp`, so the export uses `powf`.

All active B=500 single-thread ratios met the 1.90× target, and B=100 default-thread met the 2.00× target.

All 89 protected file hashes matched the pre-edit snapshot. The Task 29C runs used only the fixtures shown above.

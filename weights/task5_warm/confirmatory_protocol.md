# Frozen-v2 confirmatory protocol

Written before generating any of the confirmatory batches. Keep the already exported v1 and v2 weights and all perturbations frozen. Do not select or tune on these outcomes. Keep the previous 72-point holdout and its interval in the report, regardless of this outcome.

- Four independent replications of the same 72-cell design, `B=150` each, seeds `2026112811..2026112814`. No public inputs or answers.
- Primary contrast: paired S=6 Eq.(8) score (v2 minus v1) on identical per-H codewords/LLRs. Report raw sum and divide by four for a 72-cell-equivalent result; report pooled information BER as a secondary metric.
- For the 95% interval do a 20,000-replicate percentile paired bootstrap (seed `500119`), resampling the four H replicates within each fixed `(N,R,d_info,irregular,SNR)` design cell. This conditions on this synthetic design; claim an improvement in this design only if the lower bound is above zero. The reported interval is a bootstrap approximation with four replicates per cell, not a public-set guarantee.
- No added panels or changes to the methods if this fixed test does not support the conclusion.

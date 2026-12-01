# Groupwise selector-anchored ranker v2 — Kaggle validation

Kaggle kernel version 7 completed on CUDA. Fit used 217 reviewed train images and 1551 within-image pair comparisons. The selector gate was set to 0.85 from the 49-image STOP split; validation was not used to choose the gate. Gold-200 was not used.

| Method | MAE (px) | Median (px) | P90 (px) | PCK@25 | PCK@50 |
|---|---:|---:|---:|---:|---:|
| V4 fixed box | 26.74 | 5.57 | 32.72 | 354/408 | 375/408 |
| Locked selector | 26.64 | 5.39 | 32.72 | 355/408 | 375/408 |
| Groupwise ranker v2 | 26.58 | 5.27 | 32.72 | 355/408 | 375/408 |

Versus the selector, the ranker changes 118 predictions, rescues/loses 1/1 cases at 25 px, and 0/0 at 50 px. Net changes: MAE -0.060 px, median -0.124 px, P90 +0.000 px, PCK@25 +0, PCK@50 +0.

## Candidate coverage diagnostic

Among 51 selector misses at 25 px, the frozen top-3 set contains a point better than the selector in 49 cases and a point within 25 px in 32. At 50 px, the corresponding counts are 30/31 better than selector and 20 within 50 px. This is a post-hoc validation diagnostic using GT, not an inference rule and not used for tuning.

**Decision:** do not replace the selector yet; v2's validation gain is too small. Keep the selector anchor and improve confidence calibration using out-of-fold train predictions plus STOP. The candidate coverage suggests high-resolution candidate generation is not the first priority for this run.

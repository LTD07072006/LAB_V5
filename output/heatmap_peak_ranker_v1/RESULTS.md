# Heatmap top-3 ranker — validation results

## Run

Kaggle kernel version 4 completed on CUDA/T4. The ranker fit on 267 train images (801 candidate points). It scored 54 train-only stop images as a diagnostic, then evaluated on the fixed 408-image validation cohort. There were 406 detections. Gold-200 was not used.

Stop diagnostic: MAE 15.76 px; median 3.09 px; PCK@25 45/54; PCK@50 50/54. These values were not used to select thresholds.

## Benchmark

| Method | MAE (px) | Median (px) | P90 (px) | PCK@25 | PCK@50 |
|---|---:|---:|---:|---:|---:|
| V4 fixed box | 26.74 | 5.57 | 32.72 | 354/408 | 375/408 |
| Locked selector (margin 0.025) | 26.64 | 5.39 | 32.72 | 355/408 | 375/408 |
| Heatmap top-3 ranker | 26.57 | 4.31 | 42.38 | 331/408 | 372/408 |

## Comparison with locked selector

The ranker changed 406 of 406 matched predictions. It rescued 7 cases and lost 31 at 25 px; at 50 px it rescued 7 and lost 10.

Metric change (ranker minus selector): MAE -0.07 px, median -1.08 px, P90 +9.66 px, PCK@25 -24 images, PCK@50 -3 images.

**Decision:** keep the ranker as an experiment, but do not replace the locked selector. Median improves by about 1.08 px and MAE by 0.07 px, while P90 worsens by 9.66 px and PCK@25/PCK@50 fall by 24/3 images.

## Caveats

- Fit/stop rows were filtered using a thumbnail dHash/RGB near-duplicate proxy. The frozen heatmap checkpoint itself was trained before this ranker-specific filtering, so this is not a new independent test.
- Validation remains a model-selection cohort. Gold-200 was not supplied to or used by this run.
- The ranking features do not see GT at inference; GT is used only to fit the ranker and score validation.
- The saved joblib reports scikit-learn 1.6.1, while local Python has 1.9.1 and raised `InconsistentVersionWarning` on load. Pin 1.6.1 or retrain/resave in the target environment before deployment.

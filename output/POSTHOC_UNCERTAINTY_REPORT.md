# Post-hoc uncertainty for FireBase-YOLO26-Pose

Implemented from the practical setup in arXiv:2607.26921. The detector is
frozen: its box, confidence and BASE keypoint are unchanged. A small MLP predicts
a bivariate Gaussian around the point, including `sigma_x`, `sigma_y` and
correlation `rho`; a temperature is fitted on a held-out validation calibration
split.

## Protocol

- HomeFire validation split: 70% used to fit the uncertainty head, 30% used for
  temperature calibration.
- HomeFire test split: evaluated once with detector confidence fixed at `0.20`.
- No ROI and no 3D module.
- The uncertainty model uses only detector-side features at inference: YOLO
  confidence, box area, normalized keypoint position, aspect ratio and a
  confidence indicator.

## Results

| Test policy | Coverage of accepted fire detections | MAE | Median | PCK@25 |
|---|---:|---:|---:|---:|
| All detections at `conf=0.20` | 100% | 50.22 px | 11.30 px | 73.13% |
| Keep 90% with smallest predicted 95%-ellipse radius | 90% | 46.13 px | see JSON | 75.04% |
| Keep 75% | 75% | 38.91 px | see JSON | 76.16% |
| Keep 50% | 50% | 30.07 px | see JSON | 82.83% |
| Keep 25% | 25% | 22.22 px | see JSON | 88.89% |

The 95% ellipse contains the observed residual for `89.34%` of positive test
detections after calibration. This is better calibrated than the unscaled head,
but still below the nominal 95%, so the model should be described as an
uncertainty ranking/rejection mechanism rather than a fully calibrated 95%
confidence region.

The important behavior is risk-coverage: accepting only the lowest-uncertainty
25% reduces MAE from `50.22 px` to `22.22 px` and raises PCK@25 from `73.13%` to
`88.89%`. This is conditional coverage; it intentionally abstains on uncertain
fire detections. Detector recall remains the separate `TP/FN` metric.

Artifacts:

- `models/FireBase_YOLO26/posthoc_uncertainty.py`: reusable uncertainty head,
  Gaussian NLL, covariance and pixel-unit prediction API.
- `output/train_posthoc_uncertainty.py`: fit/calibrate/evaluate script.
- `output/firebase_yolo26_posthoc_uncertainty.pth`: fitted post-hoc checkpoint.
- `output/firebase_yolo26_posthoc_uncertainty.json`: full per-detection results.

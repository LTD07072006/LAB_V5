# HomeFire 2D benchmark - ROI-independent branch

## Protocol

- Model: `models/FireBase_YOLO26/best.pt`
- Input: HomeFire `train/val/test` split, `imgsz=384`, CPU inference.
- The validation split is used to choose the operating threshold.
- The test split is evaluated once with that frozen threshold.
- The point is the highest-confidence YOLO26 keypoint in each image.
- No ROI refiner and no 3D/depth model are used.

## Result

Validation selected `conf=0.20` by maximum F1:

| Split / policy | Recall | Precision | F1 | Localization MAE | Median | P90 | PCK@25 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation, selected threshold | 94.74% | 93.69% | 94.22% | 61.44 px | 11.47 px | 139.68 px | 70.37% |
| Test, frozen `conf=0.20` | 84.74% | 91.86% | 88.16% | 50.22 px | 11.30 px | 87.81 px | 73.13% |

Test confusion counts are `TP=722`, `FN=130`, `FP=64`, `TN=384`.

The calibration diagnostic on validation has confidence-quality ECE ≈ `0.0821`
for the event `localization error <= 25 px`. Confidence is therefore useful but
not perfectly calibrated: high confidence does not guarantee a small point error.
This is the part of the CCNet idea that is directly applicable without changing
the YOLO coordinate head. It can improve acceptance/rejection and uncertainty
reporting; it does not by itself move the predicted point.

## Paper directions

- UDP should be integrated into the train/evaluation coordinate transforms and
  followed by a fresh YOLO training run.
- Integral Regression and DARK require a heatmap or auxiliary heatmap head; they
  are separate training branches and were not claimed in this benchmark.
- The previous horizontal-flip TTA test was negative and is not enabled.

Full machine-readable output is in `firebase_yolo26_2d_calibration_benchmark.json`.

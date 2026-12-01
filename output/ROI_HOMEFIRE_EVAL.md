# HomeFire end-to-end ROI experiment

## Protocol

- Test split: `datasets/home-fire-dataset/test` (1,300 images; 852 fire, 448 no-fire).
- Detector: `models/FireBase_YOLO26/best.pt`, using the saved raw predictions at `firebase_yolo26_raw_predictions.json`.
- Detection threshold: `conf=0.15`, selected from the earlier threshold sweep for the best F1 on this protocol.
- Coarse point: highest-confidence YOLO26 keypoint per image.
- ROI refiner: `D:\LAB\SAM_Experiment\week6_roi_result\best_roi.pth`, `roi_fraction=0.70`, CPU.
- Localization scores are conditional on true-positive fire detections. Missed fires are reported separately.

## Results

| Pipeline | TP / FN / FP | Recall | Precision | F1 | MAE | Median | P90 | PCK@25 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO26 raw keypoint | 743 / 109 / 86 | 87.21% | 89.63% | 88.40% | 50.36 px | 11.31 px | 87.70 px | 73.49% |
| YOLO26 + CCTV ROI refiner | 743 / 109 / 86 | 87.21% | 89.63% | 88.40% | 76.61 px | 31.53 px | 169.93 px | 41.99% |
| YOLO26 clustered keypoint fusion | 743 / 109 / 86 | 87.21% | 89.63% | 88.40% | 50.28 px | 11.42 px | 85.67 px | 73.08% |

The refiner does not transfer to HomeFire: it was trained on a separate CCTV ROI protocol and increases the error. Clustered keypoint fusion is effectively neutral and does not justify changing the production path. The current raw YOLO26 point remains the selected pipeline.

The `7.90 px` figure is a validation MAE from the standalone ROI-refiner experiment, while `11.46 px` is a YOLO training metric field. Neither is the end-to-end HomeFire test MAE above.

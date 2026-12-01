# V4 ROI heatmap/DSNT pilot

This isolated pilot keeps V4 boxes and keypoints frozen. It uses an ImageNet
ResNet18 feature trunk, a small multi-scale ROI heatmap decoder, and DSNT.
Training used 213 train images; 53 train images selected the checkpoint and a
conservative blend. Validation has 408 labelled images, with 406 V4 boxes.
Gold/test was not read.

## Validation result

| Method | MAE (px) | Median (px) | P90 (px) | PCK@25 / 408 | PCK@50 / 408 |
|---|---:|---:|---:|---:|---:|
| Frozen V4 | 26.74 | 5.57 | 32.72 | 354 | 375 |
| ROI head direct | 34.20 | 10.50 | 55.28 | 298 | 360 |
| V4 + 0.05 ROI blend | 26.61 | 5.53 | 31.55 | 355 | 375 |

Train-stop chose blend alpha 0.05 under a guard requiring lower MAE, no loss in
PCK@25/PCK@50, and no worse P90. The validation gain is very small and based
on one seed, so this is not evidence to replace or modify V4. The direct ROI
head is worse. Decoder variants were also screened on train-stop; none passed
the same guard, so V4 remains the locked decoder choice.

## Artifacts

- `benchmark.json`: direct V4 vs ROI predictions.
- `fusion_benchmark.json`: train-stop blend selection and validation result.
- `decoder_ablation.json`: train-stop decoder screen and validation report.
- `roi_heatmap_dsnt.pt`: experimental ROI head only; not wired into inference.
- `per_image.csv`: per-image V4 and ROI errors.
- Scripts: `tools/train_roi_refiner_v4_pilot.py`,
  `tools/evaluate_roi_refiner_v4_fusion.py`, and
  `tools/ablate_roi_refiner_v4_decoder.py`.

Next experiment should expand training beyond the 266 point-supervised rows in
the sampled V4 visual cohort and evaluate ROI size/heatmap resolution with
multiple seeds. Do not use Gold/test to tune the head.

# FireGrounder V3 paper integration

This note records the changes made from the four supplied papers. The PDF
content is treated as technical reference; it does not change the repository
scope or the legacy status of `models/FireGrounder_V3/`.

## What is implemented

* **Integral Human Pose Regression (1711.08229):** the default coordinate
  decoder is an expectation over the 64 x 64 spatial distribution. It remains
  differentiable and is used during training.
* **Distribution-Aware Coordinate Representation / DARK (1910.06278):**
  `DARKDecoder2D` estimates a sub-pixel maximum using local first and second
  derivatives. `make_gaussian_target` already places the Gaussian centre at
  the continuous normalized coordinate rather than rounding it.
* **UDP (1911.07524):** the evaluator now honors the manifest's explicit
  train/val/test paths, and the normalized coordinate transform keeps the
  horizontal flip target synchronized with the image. A seeded fallback is
  retained only for old manifests without split paths.
* **On the Calibration of Human Pose Estimation (2311.17105):** evaluation
  now reports ECE and a threshold sweep. Localization is split into all-fire
  and true-positive-only metrics, so detection confidence and point accuracy
  are not conflated. This is the measurable first step before fitting a
  learned CCNet-style post-hoc head.

## Running the new comparison

The existing training/evaluation entry point remains
`models/FireGrounder_V3/notebook4_v3_fpn.py`.

```powershell
$env:FIRE_RUN_EVAL = "1"
$env:FIRE_JSON_PATH = "datasets/fire_ground_dataset/dataset_labels.json"
$env:FIRE_IMAGE_ROOT = "D:\LAB\FireGrounder-V3\datasets\home-fire-dataset"
$env:FIRE_CHECKPOINT_PATH = "D:\models\best_v3_fpn.pth"
$env:FIRE_DECODER = "integral"  # integral, softargmax, or dark
python models/FireGrounder_V3/notebook4_v3_fpn.py
```

Run it again with `FIRE_DECODER=dark` to compare the decoder on exactly the
same checkpoint and explicit test split. The report includes precision,
recall, F1, ECE, threshold curve, all-fire localization, and TP-only
localization. No new training claim is made until the original images are
available and the checkpoint is retrained with the corrected split protocol.

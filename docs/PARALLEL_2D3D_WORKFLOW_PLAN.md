# Parallel HomeFire 2D + 3D workflow (ROI-independent)

This branch is independent of `models/ROI_Refiner/`. It uses the HomeFire
split directly and keeps the production path:

```text
FireBase-YOLO26-Pose (2D fire + BASE keypoint)
        -> confidence calibration / 2D coordinate improvement
        -> monocular depth
        -> 3D back-projection and evaluation
```

## What the four supplied papers can contribute

| Paper | Suitable intervention | Applicability to current YOLO26-Pose |
|---|---|---|
| 1711.08229, Integral Human Pose Regression | Replace a heatmap argmax with an expectation/integral decoder; sub-pixel, differentiable coordinates | Requires a heatmap or auxiliary heatmap head. It cannot be attached directly to the already-trained direct YOLO keypoint tensor without retraining. |
| 1910.06278, DARK | Distribution-aware heatmap decoding and sub-pixel Gaussian target generation | Same constraint as Integral. Useful for a new heatmap/auxiliary-keypoint training branch, not a post-hoc operation on raw YOLO coordinates. |
| 1911.07524, UDP | Unbiased resize/letterbox coordinate transforms and correctly aligned flip handling | Can be applied to the YOLO training/evaluation branch. The earlier test-time flip fusion was worse, so UDP should first be implemented in preprocessing and label mapping, then re-trained and re-evaluated. |
| 2311.17105, CCNet | Calibrate confidence so confidence tracks localization quality; choose thresholds and reject unreliable points | Directly applicable as a lightweight post-hoc calibration head or regression model using validation predictions. It improves selection/uncertainty, not the raw point itself. |

## Recommended 2D experiment order

1. **UDP-consistent baseline:** verify the exact resize/letterbox inverse map and
   train with the same transform. Do not enable flip TTA by default.
2. **Confidence calibration:** fit CCNet-style calibration on the HomeFire
   validation split only. Inputs can include YOLO confidence, box area, keypoint
   visibility, object size, and predicted-vs-ground-truth distance during
   calibration training. Report ECE, recall at a fixed precision, and localization
   error after rejecting low-confidence points.
3. **Heatmap branch:** train a separate YOLO-compatible keypoint heatmap head,
   then compare integral and DARK decoding. Keep it as an ablation branch until
   it beats the direct YOLO keypoint under the same split and image resolution.

The final test split must remain untouched while selecting the calibration model,
threshold, decoder temperature, or augmentation policy.

## 3D without buying hardware

The repository already supports two software-only modes:

- **Relative 3D:** FireBase-YOLO26 keypoint + DepthART relative or Depth Anything
  depth. This produces normalized `(X, Y, Z)` and near/mid/far zones. It needs no
  camera intrinsics and is the appropriate mode for the current mixed HomeFire
  still-image set.
- **Metric 3D:** a monocular metric-depth model plus camera intrinsics, followed
  by pinhole back-projection. The intrinsics can be estimated from image size and
  assumed FOV, or calibrated with a printed checkerboard using a phone/monitor
  display and OpenCV. No depth camera or LiDAR is required.

The limitation is observability: a single RGB image has no absolute scale by
itself. FOV-estimated metric coordinates are approximate, and the HomeFire labels
contain no 3D ground truth. For defensible metric evaluation, use one of:

- a free checkerboard calibration for the camera that produced the images;
- a known-size scene object to set scale;
- a short video sequence and free SfM/visual-odometry software (COLMAP/OpenCV)
  to recover relative geometry, followed by one scale reference.

Without one of those, report normalized 3D and depth ordering, not centimeter
accuracy.

## Branch boundary

This workflow must not import or call `models/ROI_Refiner/`. ROI remains a
separate historical experiment. New code for this branch belongs under
`models/Depth3D_Localizer/` or a new `experiments/` directory, with metrics saved
under `output/`.

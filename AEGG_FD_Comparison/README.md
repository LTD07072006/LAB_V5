# AEGG-FD flame-centre transfer comparison

This folder applies the article's image-processing flame-centre (FD) step to boxes predicted by **FireBase-YOLO26n-Pose (run V4)**. It compares the resulting centre-like pixel with the project's `flame_foot` label. It does not retrain or reimplement AEGG-FD's YOLO detector, and it does not compare the article's detection mAP with a point-localization score.

The V4 checkpoint is an Ultralytics `PoseModel` built from the project's custom `firebase_yolo26n_pose.yaml` architecture: a YOLO26n pose model with a P2 micro-object head and P2/P3/P4/P5 pose outputs, trained for one class and one keypoint (`flame_foot`). Its initialization weights came from `yolo11n-pose.pt`. “V4” identifies this experiment/checkpoint, not the architecture name.

## Paper method represented here

The article describes cropping each post-NMS predicted fire box, converting the crop to grayscale, applying Gaussian filtering, using erosion and dilation to suppress small bright regions, then taking the brightest area as the flame centre. The paper does not specify the Gaussian or morphology kernel sizes or an exact centroid rule. Its data statement says the data are available from the corresponding author on request. No author code is used here.

The fixed transparent implementation in `aegg_fd_compare.py` uses a 5x5 Gaussian blur, a 3x3 rectangular morphological opening (erosion followed by dilation), and the brightest pixel in the resulting crop. A no-opening ablation is included. These settings are declared assumptions, not parameters claimed to be copied from the authors.

## Evaluation protocol

- Use the existing predicted box and keypoint from the frozen FireBase-YOLO26n-Pose (run V4) prediction CSV.
- Run the FD pixel method only inside that same box, so the experiment isolates point selection from box detection.
- Score on the primary `flame_foot` label, choosing the largest labelled fire box using the existing project convention.
- Report the number of labelled images, coverage, MAE/median/P90 over returned points, PCK@5/25/50 on all labelled images, and the same point metrics restricted to model-predicted boxes with IoU >= 0.5.
- Run the fixed method on validation and test. Do not tune its image-processing settings using the test results.

This is a **centre-to-foot transfer experiment**, not a reproduction of AEGG-FD's original target or benchmark. The paper's 84.7% mAP@0.5 was measured for fire-box detection on its separate 7,149-image dataset (4,248 fire, 2,901 fire-like images); its detector was trained for 150 epochs. The article reports 53.5% mAP@0.95, 60.2 FPS, 5.24M parameters, and 6.2 GFLOPs. These numbers are not directly comparable to this project's `flame_foot` metrics.

## Train-only AEGG-to-FireBase-YOLO26n-Pose fusion trial

`fuse_v4.py` tests whether AEGG's brightest-area centre contains useful information for correcting the frozen FireBase-YOLO26n-Pose (run V4) foot point. A ridge correction is trained using the available 240 train examples with model points; its regularization is selected by five-fold CV on train. It is evaluated on the 871 validation examples where the model returned a point. Test/Gold is not used for fusion selection.

The fusion did not improve FireBase-YOLO26n-Pose (run V4). With the opening variant, validation MAE changed from 27.65 to 33.23 px, median from 6.93 to 13.98 px, and PCK@25 from 721/871 to 631/871. The no-opening version gave similar degradation. This is consistent with the task mismatch: the article's FD module locates the flame-centre region, while this project scores the base/contact foot.

Results are under `results/fusion/`. Run with:

```powershell
D:\LAB\.venv\Scripts\python.exe AEGG_FD_Comparison\fuse_v4.py
```

## Run

The V4 test predictions are generated with the existing comparison runner on CPU, then both splits are processed:

```powershell
& D:\LAB\.venv\Scripts\python.exe DDAF_Reproduction\compare.py run `
  --v4 D:\LAB\FireGrounder-V3\kaggle_outputs\flamefoot-train\runs\v4_targeted\weights\best.pt `
  --data DDAF_Reproduction\work\data --split test --warmup 1 --device cpu `
  --out DDAF_Reproduction\results\v4_test_640_cpu

& D:\LAB\.venv\Scripts\python.exe AEGG_FD_Comparison\aegg_fd_compare.py --split both
```

Outputs are saved under `results/`: per-image CSV and summary JSON for each split, plus `aegg_fd_protocol.json`.

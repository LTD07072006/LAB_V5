# LAB_V5 — FlameFoot V5 & CCTV 3D Fire Localization

Repository tổng hợp **trọng số mô hình V5 mới nhất**, **cấu hình dataset**, **code suy luận 2D/3D** và **kết quả benchmark** từ dự án `FireGrounder-V3`.

## 1. Cấu trúc thư mục

- `weights/`
  - `v5_best.pt` (6.3 MB) — Trọng số PyTorch `YOLO26n-pose` V5 (`flamefoot-v5-dfire-hn`)
  - `v5_best.onnx` (12.9 MB) — Bản ONNX 768×768 đã kiểm chứng ONNX Runtime CPU
  - `mambaout_femto_roi_guard.onnx` (24.7 MB) — Bộ xác minh Tầng 1 (`Fire/Non-Fire`, 224×224)
  - `cctv_lifting_head.npz` (<50 KB) — Đầu nâng 3D thuần NumPy cho lửa trên bàn/kệ
- `notebooks/`
  - `Train_V5_DfireHN_Kaggle.ipynb` & `kernel-metadata.json` — Notebook huấn luyện V5 trên Kaggle
- `configs/`
  - `firebase_yolo26n_pose.yaml`, `fire_base_pose.yaml`, `SCHEMA.md`
- `benchmarks/`
  - `v5_output/` — `v5_metrics.json`, `results.csv`, PR curves, confusion matrices, log train
  - `cv_book_2d/` — Benchmark Tầng 1 (`layer1_hybrid_guard_eval.json`, `layer1_ultralight_comparison.json`, `dfire_cross_domain_results.json`, `hybrid_2d_3d_results.json`)
  - `cctv_geometry_3d_test/` — Benchmark 3D không cần Room Mesh (`results.json`, `results_with_lifting.json`, `val_lifting_report.json`)
- `src/`
  - `cctv_geometry_3d.py`, `hybrid_2d_3d_pipeline.py`, `hybrid_fire_guard_2d.py`, `layer1_ultralight.py`

## 2. Tóm tắt mô hình V5 (`flamefoot-v5-dfire-hn`)

- **Kiến trúc:** `YOLO26n-pose` (`imgsz=768`), fine-tune 35 epoch từ `v3_best.pt` (`cls=1.5`, `kobj=1.5`).
- **Dataset huấn luyện:**
  - `pengbo00/home-fire-dataset` (nhãn chuẩn 8 cột từ `tdl070706/flamefoot-bundle`)
  - `+ 1.200` ảnh Hard Negatives từ D-Fire (`sayedgamal99/smoke-fire-detection-yolo`)
  - `+ 350` ảnh Hard Negatives từ `FASDD_CV`
- **Kết quả trên tập Test (`imgsz=768`):**
  - `box_mAP50`: **85.89%** | `box_precision`: **86.92%** | `box_recall`: **82.24%**
  - `pose_mAP50`: **92.14%**
  - False Positive trên 448 ảnh nền test: **17/448 (3.79%)** tại `conf ≥ 0.25`; **7/448 (1.56%)** tại `conf ≥ 0.50`.

## 3. Kết quả nhánh 3D CCTV không cần Room Mesh (`92` frame test)

- `CCTV Pure Geometry`: sàn `0.306 m` (`0.029 ms` CPU), vật cao `7.835 m`.
- `CCTV Geometry + Lifting Head`: toàn tập **`0.343 m`** (median `0.276 m`, P95 `0.725 m`, **`100% ≤ 1 m`**; sàn `0.306 m`, vật cao `0.426 m`; độ trễ lifting `0.257 ms` CPU).

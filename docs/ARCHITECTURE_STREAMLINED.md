# FireGrounder-4L — Kiến trúc Đã Rút gọn (Streamlined)

**Ngày cập nhật:** 2026-12-22  
**Mục tiêu:** Loại bỏ **Camera Bump Watchdog (P11)** và gộp gọn 4 nhánh chồng lấn để mỗi tầng chỉ còn **1 đường chạy chính duy nhất**, dễ hiểu, dễ bảo trì và giữ nguyên độ chính xác 3D cốt lõi.

---

## 1. Sơ đồ 4 Tầng Sau Khi Rút gọn

```text
[Bước 1 — Tầng 1] Tìm gốc lửa 2D:
  Frame → Tier-0 / Tier-1 / Tier-2.5 DSNT / Track-ROI / Tier-2 Full (YOLO26n-Pose)
        → StaticBgForegroundGate (Frame-1 veto + Slow-EMA RGB/IR)
        → Stage2ContextROIVerifier (MobileNetV3-Small 4-ch, soft_rescue)
        → CompactDSNT5Ch v7 PW (64×64 ONNX, 136 KB) → (kx, ky, Σ_2D)

[Bước 2 — Tầng 2] Chiếu tia 3D:
  CameraCalibrationProfile (K, h, n_cam, dist_coeffs, calib_cov)
        → Khử méo + biến (kx, ky) thành tia 3D + lan truyền J_calib · Σ_calib · J_calib^T

[Bước 3 — Tầng 3] Tìm độ cao mặt đỡ & Tọa độ 3D:
  1 mạng MLP duy nhất: Het-2S (54 KB, 5 output dị phương sai)
        + Bản đồ cao độ tĩnh H_bg căn chỉnh tuyến tính 2 tham số `affine2` (scale, shift)
        + Hợp nhất xác suất Joint Floor MoP → giao tia–mặt phẳng → (X, Y, Z) mét

[Bước 4 — Tầng 4] Ổn định theo thời gian & Vùng sai số:
  ByteTrack Dual (0,50/0,22 M-of-N) + lọc lõi khói FlameCore + ghép 3D Mahalanobis
        + 1 bộ lọc duy nhất: Anisotropic3DInformationFilter
        + 1 bộ định chuẩn tĩnh duy nhất: MondrianConformal3D (95% ellipsoid)
```

---

## 2. Những gì đã Xoá / Gộp gọn

| Hạng mục | Hành động | File chính |
|---|---|---|
| **P11 — Camera Bump Watchdog** | Xoá hoàn toàn (`CameraBumpStatus`, Sobel Phase Correlation, `bump_*`, `acknowledge_recalibration`, banner HUD, benchmark P11) | `static_bg_foreground_gate.py`, `cctv_4layer_pipeline.py`, `demo_4layer_cctv.py` |
| **Gộp #1 — Căn chỉnh `H_bg`** | Bỏ `quad5` (5 tham số) & `area_weighted`; giữ **`affine2`** (2 tham số tuyến tính) + pixel-weighted + `JointFloorMoP` | `static_elevation_prior.py` |
| **Gộp #2 — Lifting Head** | Bỏ ensemble `K=5` & OOD (`cctv_lifting_head_ctx_epistemic_ens.npz`); giữ **`Het-2S` (`54 KB`)** duy nhất (+ tương thích ngược 3-out cũ) | `cctv_geometry_3d.py` |
| **Gộp #3 — Bộ lọc Tầng 4** | Bỏ `AnisotropicIMM3DFilter` (`imm_2mode`, `--imm-2mode`, badge `SPREADING`); giữ **`Anisotropic3DInformationFilter`** duy nhất | `anisotropic_3d_filter.py`, `cctv_geometry_3d.py`, `temporal_layer4.py`, `demo_4layer_cctv.py` |
| **Gộp #4 — Conformal 3D** | Bỏ `AdaptiveConformal3DController` / `enable_online_aci` / `--online-aci`; giữ **`MondrianConformal3DCalibrator`** tĩnh duy nhất | `conformal_3d_ellipsoid.py`, `cctv_geometry_3d.py`, `temporal_layer4.py`, `cctv_4layer_pipeline.py`, `demo_4layer_cctv.py` |

### Số dòng code giảm (`-1.939 dòng`, `-18,3%`)

| File | Trước | Sau | Giảm |
|---|---:|---:|---:|
| `anisotropic_3d_filter.py` | 832 | **355** | **-477** |
| `static_bg_foreground_gate.py` | 662 | **449** | **-213** |
| `static_elevation_prior.py` | 1.000 | **825** | **-175** |
| `cctv_geometry_3d.py` | 1.514 | **1.372** | **-142** |
| `conformal_3d_ellipsoid.py` | 623 | **535** | **-88** |
| `cctv_4layer_pipeline.py` | 1.221 | **1.140** | **-81** |
| `demo_4layer_cctv.py` | 805 | **754** | **-51** |
| `temporal_layer4.py` | 1.067 | **1.027** | **-40** |
| `quick_test.py` | 2.882 | **2.210** | **-672** |
| **Tổng cộng** | **10.606** | **8.667** | **`-1.939`** |

**File đã xoá:**
- `experiments/cv_book_2d/benchmark_priority11_bump_watchdog.py`
- `experiments/cv_book_2d/output/paper_priority11_bump_watchdog.json`
- `experiments/cv_book_2d/output/paper_priority11_bump_watchdog.png`
- `models/Depth3D_Localizer/weights/cctv_lifting_head_ctx_epistemic_ens.npz`

---

## 3. Kết quả Kiểm định & Benchmark Được Bảo toàn

- **`py_compile`:** **22/22 file** trong `models/Depth3D_Localizer/` biên dịch sạch (PASS).
- **`verify_direction_b_plan.py`:** **EXIT 0** — **`0,360 / 0,371 / 0,335 m`**, `cls = 100,00%`, `preserved = True`.
- **`quick_test.py`:** Xoá Test 26 (`quad5`), 31 (`P11`), 32 (`IMM`); toàn bộ kiểm tra chức năng còn lại trong **Tests 1–25, 27, 28, 29, 30 PASS**.
- **Số liệu cốt lõi (từ các benchmark đã chạy trên đĩa):**
  - `v3/test` (`N=91`, đơn khung `S1 + Het-2S`): **`0,1529 m`** (`DepthART affine2`: `0,1736 m`).
  - `XR-6` (`N=231`, `Het-2S + affine2`): **`0,6233 m`**.
  - `Mode 3b` (2-point calib): **`0,280 m`**.
  - `Gold-93` (`87` ảnh thật, `v7_pw DSNT`): **`14,74 px`**.
  - `12 video CCTV thật` (`1 FPS`): Recall **`80,0% (4/5)`**, `6/7` không lửa `0` FP.
  - `fire2` (`Tier-2.5 DSNT`): **`5,66 FPS`**.

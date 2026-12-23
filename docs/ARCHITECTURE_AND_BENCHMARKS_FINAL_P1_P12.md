# FireGrounder-4L — Kiến trúc Chốt Cuối cùng & Tổng hợp Benchmark (Hậu P1–P12)

**Ngày chốt:** 2026-12-22  
**Phạm vi:** Hệ thống định vị lửa 3D đơn camera CCTV không dùng mesh 3D (`FireGrounder-4L`), chạy thuần NumPy/OpenCV/ONNX Runtime trên CPU.  
**Tài liệu thay thế:** Mở rộng từ [ARCHITECTURE_AND_BENCHMARKS_2026-12-21.md](file:///d:/LAB/FireGrounder-V3/docs/ARCHITECTURE_AND_BENCHMARKS_2026-12-21.md) (giữ nguyên file cũ để đối chiếu lịch sử).  
**Cam kết minh bạch:** Toàn bộ số liệu được trích xuất và kiểm chứng trực tiếp từ mã nguồn active (`models/Depth3D_Localizer/`) và các file JSON trong `experiments/cv_book_2d/output/`.

---

## 1. Tổng quan Kiến trúc Chốt `FireGrounder-4L` (P1–P12)

### 1.1. Sơ đồ Luồng dữ liệu 2 nhánh

```text
[NHÁNH 1 — 1-SHOT SETUP (1 ảnh nền trống I_bg)]
  I_bg ──► CameraCalibrationProfile (K, h, n_cam, dist_coeffs, calib_cov)   [Layer 2: P1, P5]
       ├──► StaticBackgroundForegroundGate(I_bg)                            [Layer 1: P4, P10, P11]
       │      └─ cache bg_small (128x72), bg_sobel (256x144), Hanning win
       └──► StaticRoomElevationPrior (DAv2 / DepthART → quad5 + 4 guards)   [Layer 3: P2, P6]
              └─ sinh H_bg, Z_bg + trích xuất plane modes 1 lần

[NHÁNH 2 — ONLINE PER-FRAME RUNTIME]
  Frame_t
    │
    ▼
  [LAYER 1] Tier-0 Motion/IR Gate (RGB + IR flicker) ──(idle)──► Skip (~0,45 ms)
    │ (cue)
    ├──► Tier-1 (384px YOLO) | Tier-2.5 DSNT (2,53 ms, Extinguish Guard)
    ├──► Tier-2 Track-ROI (384px, CC outside-ROI) | Tier-2 Full (768px YOLO)
    ├──► StaticBgForegroundGate (Frame-1 veto, RGB/IR Slow-EMA anti-burn-in)
    ├──► Stage2ContextROIVerifier (MobileNetV3-Small 4-ch, soft_rescue)     [P9]
    └──► CompactDSNT5Ch v7 PW (64x64 ONNX) → (kx, ky, cov_2d_px)            [P3, P5, P8]
    │
    ▼
  [LAYER 2] Undistort (dist_coeffs) + J_calib · Σ_calib · J_calib^T         [P1, P5]
    │       + Roll-Tilt Strip Guard (|roll| > 1°)                           [P7]
    ▼
  [LAYER 3] 32-D Under-Base Context (IR flame-glow skip)                    [P10]
    │       + Het-2S (Profile A) hoặc K=5 Epistemic Ens + OOD (Profile B)   [P2, P7]
    │       + H_bg quad5 Joint Floor-Included MoP (pixel-weighted)          [P6, P7]
    ▼
  [LAYER 4] FlameCore Luma Veto (IR-safe) + ByteTrack Dual 0,50/0,22 M-of-N [P9]
    │       + 3D Mahalanobis + Scale Multi-Fire Matching                    [P10, P12]
    │       + Internal Median-Lock + Full-Rank R_meas
    │       + AnisotropicInfoFilter (default) hoặc 2-Mode 6D IMM          [P1, P5, P12]
    │       + MondrianConformal3D + Online ACI (step_innovation)            [P1, P5]
    ▼
  [WATCHDOG] Camera Bump Watchdog (Sobel Phase Corr + Split-Half Roll       [P11]
             + Warp Guard) → nếu va đập: calib_stale=True, tự tắt H_bg lệch
```

### 1.2. Danh mục Module Production (`models/Depth3D_Localizer/`)

| File | Dòng | Tầng | Đóng góp chính (P1–P12) | Độ trễ CPU thực đo |
|---|---:|---|---|---|
| `cctv_4layer_pipeline.py` | 1.221 | 1–4 (Orchestrator) | `CameraCalibrationProfile` (`calib_cov`, `dist_coeffs`), `MotionGatedLayer1Gate` (Tier-0 IR/RGB, CC outside-ROI), `Tier-2 Track-ROI`, **`Tier-2.5 DSNT`**, `from_p5_production_defaults()`, tự tắt `H_bg` khi Camera Bump (`P1,P4,P5,P8,P9,P10,P11`) | Tier-0 `< 0,5 ms`; Tier-1 `84,1 ms`; Tier-2.5 `2,53 ms`; Tier-2 `331,0 ms` |
| `static_bg_foreground_gate.py` | 662 | 1, 2/4 | Frame-1 Static BG Veto, Slow-EMA `I_bg` chống burn-in (RGB + IR), **Camera Bump Watchdog** (`Sobel Phase Corr + Split-Half Roll + Warp Guard`) (`P4,P10,P11`) | Veto `~0,25–2,8 ms/det`; Slow-EMA `1,78 ms/f` phân bổ; Watchdog `7,25 ms` (khi `low-NCC`) |
| `stage2_roi_verifier.py` | 242 | 1 | `Stage2ContextROIVerifier` (`MobileNetV3-Small` 4-ch `RGB + M_box`, `soft_rescue`) (`P9`) | `3,34–8,39 ms/ROI` (`0 ms` khi trống) |
| `dsnt_uncertainty.py` | 339 | 1 → 3 | `DSNTUncertaintyEstimator` hỗ trợ 3-ch `v6` và 5-ch **`CompactDSNT5Ch v7 PW`** (`64×64`), xuất `(mu_u, mu_v, cov_2d_px)` (`P3,P5,P8`) | `1,065–2,53 ms` ORT (`3,88 ms` full) |
| `pfire_bridge.py` | 504 | 2, 3 | `propagate_pfire_covariance_3d()`, **`compute_calib_jacobian_3d()`** (`J_α, J_roll, J_h`), Dual-Branch `p_fire`, `PFire2DOutlierGuard` (`P1,P5`) | `< 0,10 ms` |
| `monocular_fire_theory.py` | 404 | Lý thuyết 2–3 | Định lý 1–3 (`J_pix, J_alpha, J_roll, J_h`, CRLB 3D, Overshoot Định lý 2, Monte Carlo) (`P5`) | Offline / Unit test |
| `cctv_geometry_3d.py` | 1.514 | 2, 3, 4 | `calibrate_from_two_floor_points(return_cov=True)`, `CCTVDirectLiftingHead` (3-out / 5-out / **`K=5 Epistemic Ens + OOD`**), `extract_underbase_surface_context` (roll-tilt guard + IR skip), `CCTVGroundPlaneLocalizer` (median-lock nội bộ, full-rank `R_meas`, `imm_2mode`, Online ACI) (`P1,P2,P5,P7,P10,P12`) | 32-D head `~6,0 ms` (`0,32 ms` no-img); `K=5` ens `~7,0 ms` |
| `static_elevation_prior.py` | 1.000 | 2, 3 | `StaticRoomElevationPrior` (**P6 `quad5` + 4 guard auto-fallback**), `extract_plane_modes`, `infer_elevation_posterior` (MoP), **`infer_joint_surface_posterior`** (`P2,P6,P7`) | Setup `113–142 ms` (1-shot); Query + MoP `~60–189 µs` |
| `anisotropic_3d_filter.py` | 832 | 4 | `build_full_rank_measurement_cov()` (`Σ_2D + Σ_calib + σ_z²`), `Anisotropic3DInformationFilter`, **`AnisotropicIMM3DFilter` (2-Mode 6D IMM + Joint Huber Guard + `predict_position`)** (`P1,P5,P12`) | Aniso `454 µs/step`; IMM `730,8 µs/step` median |
| `conformal_3d_ellipsoid.py` | 623 | 4 | `SplitConformal3D`, `MondrianConformal3D`, `AdaptiveConformal3DController` (`step` GT + **`step_innovation`** bảo thủ) (`P1,P5`) | `< 250 µs/query` |
| `temporal_layer4.py` | 1.067 | 4 | `Layer4TemporalEngine`: Flicker Gate, **ByteTrack Dual-Threshold `M-of-N`**, IR-safe **`check_flame_core_luma`**, **3D Mahalanobis + Scale Multi-Fire Matching**, tích hợp IMM `speed_mps / is_spreading` (`P1,P5,P9,P10,P12`) | `< 1 ms/frame` (`591 µs` 3D matching) |
| `demo_4layer_cctv.py` | 805 | Demo/UI | HUD đầy đủ (`T0/T1/D/R/T2`, `CAM BUMP! CALIB STALE`, `SPREADING v=... m/s`, `--imm-2mode`, `--no-dsnt-track`) | Real-time UI |
| `quick_test.py` | 2.882 | QA | **Tests 1–32** (~253 `check()` assertions), pure NumPy/ONNX | `< 15 s` |

### 1.3. Trọng số & Artifact Production (`models/Depth3D_Localizer/weights/`)
- `v7_dsnt_pw_refiner.onnx` (`136,2 KB`) · `stage2_roi_verifier_mnv3s.onnx` (`3.920,1 KB`) · `pfire_adaptive_v6.json` (`1,2 KB`)
- `cctv_lifting_head_ctx.npz` (`52,3 KB`, legacy W2) · `cctv_lifting_head_ctx_hetero_2stage.npz` (`54,3 KB`, Profile A: MAE tốt nhất) · `cctv_lifting_head_ctx_epistemic_ens.npz` (`244,6 KB`, Profile B: P7 `K=5` + OOD)
- `mondrian_conformal_3d_v3val.json` (`5,0 KB`, legacy Test 21) · `mondrian_conformal_3d_p5_fullstack.json` (`4,9 KB`, P5 full-stack)

---

## 2. Phân tích Chi tiết Từng Tầng

### 2.1. Tầng 1 — Nhận diện 2D, Lập lịch Đa tầng, Tiền cảnh, Bump Watchdog & DSNT Sub-Pixel
- **Gói đã tích hợp:** `P3` (`v7_pw` 5-ch DSNT + vá `_letterbox`/hijack), `P4` (`Slow-EMA` + `Track-ROI`), `P8` (CC `has_outside_roi_cue` + gỡ kẹt `fire4` + `Tier-2.5 DSNT`), `P10` (Tier-0 IR flicker + Slow-EMA IR anti-burn-in), `P11` (Camera Bump Watchdog + Warp-Verified Edge Alignment Guard).
- **Kết quả benchmark thực đo:**
  - `CompactDSNT5Ch v7 PW` (`paper_priority3_roi_dsnt.json`): giảm sai số Top-25% `|∂Z/∂v|` xuống **`0,680 px` (`-49,2%`)**, giữ nguyên `Gold-93` (`14,74 px`, `+0,03 px` so với raw `14,72 px`), dung lượng giảm `10,2×` (`136,2 KB`), độ trễ `1,065–2,53 ms` ORT.
  - `Tier-2.5 DSNT + Track-ROI` (`paper_priority8_dsnt_tracking.json`): `unit_ms_768 = 331,03 ms`, `unit_ms_384 = 84,14 ms`, `unit_ms_dsnt_pw = 2,53 ms`. Trên `fire2_active`: **`5,66 FPS`** (`2,46×` so với A2v2 `2,30 FPS`, `D25 = 72%`, giữ `99/99` alerts). Trên `fire4_active`: `M2` đạt `58/71` alerts (`+11` so với baseline `47/71`). `Extinguish Latency = 0 frame`, `2nd-Fire Outside-ROI Latency = 0 frame`.
  - `Chế độ Đêm IR` (`paper_priority10_ir_multifire.json`): Tier-0 subtle IR flicker trigger tăng **`0,0% → 100,0%`** (`9/9` eligible frames); Slow-EMA IR burn-in sau 20 bước giảm **`117,75 → 5,65`** (`-95,2%`, giữ `fg_emerged=True`, đèn IR tĩnh vẫn `veto_static_bg`).
  - `Camera Bump Watchdog` (`paper_priority11_bump_watchdog.json`): trên `68` ca thực (`nofire1.mp4` + `nofire2.mp4`: `44` bump + `24` đổi sáng/IR đảo cực tính): **`TPR = 97,73% (43/44)`**, **`FPR = 0,00% (0/24)`**, **`Accuracy = 98,53%`**, sai số góc **`dpitch = 0,081°`, `dyaw = 0,104°`, `droll = 0,080°`**, độ trễ median `7,25 ms` (p95 `14,03 ms`).
- **Giới hạn trung thực:** `nofire1.mp4 roll_+3.00` là `1/44` ca FN (`ang = 2,806°`, `resp = 0,723`, `gncc = 0,631`) do bị cổng nghiêm ngặt `bump_warp_gain_thr = 0,05` từ chối trên nền median `nofire1` — đây là sự đánh đổi chủ đích để giữ **`FPR = 0,0%`** trên toàn bộ 24 ca đổi sáng (bao gồm `bright_3.0x` và lưới tuần hoàn Test 30).

### 2.2. Tầng 2 — Hiệu chuẩn Camera, Méo kính, 2-Point Field Calib & Hiệp phương sai Hiệu chuẩn
- **Gói đã tích hợp:** `P1` (`dist_coeffs` + lazy `cv2.undistortPoints`), `P5` (`calibrate_from_two_floor_points(return_cov=True)`, `compute_calib_jacobian_3d()`, `calib_cov → R_meas`), `P7` (roll-tilt strip guard `|n_cam[0]| > 0,017` / `|roll| > 1°`).
- **Kết quả benchmark thực đo:**
  - `paper_layer2_sensitivity_audit.json`: `Mode 3b` (2-Point Click `±2 px`, Tape `±3 cm`) đạt `pitch_mae = 0,204°`, `roll_mae = 0,423°`, MAE 3D **`0,280 m`** (so với `GeoCalib 1-shot` `8,442 m`). `Mode 3c` (mù FOV) đạt **`0,298 m`** (`fx_rel_err = 1,15%`).
  - `paper_priority5_fullstack.json` (`Exp C`, `910` MC trials `Mode 3b`): khi nối `calib_cov`, 3D NLL cải thiện từ **`+530,76 → -2,1068`**, và 95% parametric coverage nhảy từ **`23,85% → 89,89%`**.
  - `paper_priority11_bump_watchdog.json` (`Exp B`, va đập `2,0°` trên 3 trục): tự tắt `H_bg` lệch giảm MAE tức thời: *lệch `H_bg` cô lập* **`0,1769 → 0,1707 m`** (gần sát mốc Fresh `0,1705 m`); *lệch đồng thời `H_bg + n_cam`* **`0,9170 → 0,8546 m`** (`yaw`: `0,7466 → 0,6161 m`, `-17,5%`). Sau `acknowledge_recalibration()` phục hồi hoàn toàn về `0,1705 m`.
- **Giới hạn trung thực:** Chưa có nghiệm thu thực địa 10 dấu phòng thật có méo cam thật (`W5–W7`).

### 2.3. Tầng 3 — Nâng 3D Đơn ảnh, Epistemic Ensemble + OOD & `H_bg` `quad5` Joint MoP
- **Gói đã tích hợp:** `W2/W3` (Hướng B vs Floor-Only), `P2` (`Het-2S` + Bayesian MoP), `P6` (`quad5` + 4 guard auto-fallback, chốt `default_area_weighted = False` pixel-weighted), `P7` (`K=5` Room-Bagged Hetero Ensemble + Mahalanobis OOD + `infer_joint_surface_posterior`), `P10` (IR flame-glow strip skip).
- **Kết quả benchmark thực đo:**
  - So với Floor-Only (`2,501 m`, bàn/kệ `8,171 m`) và `DAv2 Zero-Shot` (`7,493 m`), Hướng B `M0 + B0` đạt **`0,3596 m`** (`floor 0,3706`, `elev 0,3346 m`, `direction_b_main_table.json`).
  - Sau `P2 + P3 + P5 + P6`: trên `v3/test` đơn khung (`N = 91`), **`S1 = 0,1529 m`** (`floor 0,0922`, `elev 0,2893 m`, sát trần Oracle CAD `0,146 m`); `DepthART (quad5)` **`0,1684 m`** (`inlier 0,6288 → 0,6422`, `quad5` chấp nhận `56,5%`); `DAv2 (quad5)` **`0,1702 m`**. Trên `XR-6` (`N = 231`), `M4 + Het-2S + quad5` đạt **`0,6168 m`** (`floor 0,2942`, `elev 0,8503`, `inlier 0,5997 → 0,6174`, `quad5` chấp nhận `60,3%`).
  - Hiệu chuẩn bất định xuyên phòng (`paper_priority7_epistemic_mop.json`): `P7_Full` (`K=5 Epistemic Ens + OOD + JointFloorMoP`, `elev_thresh = 0,50`) đưa `XR-6 joint` `z_elev` **`cov@1σ: 35,8% → 81,3%`**, **`cov@2σ: 97,0%`**, **`NLL: +1,560 → -0,490`**, `cls_acc = 97,8% (FN = 1)`, trong khi giữ `v3` `cls_acc = 100,0% (0, 0)`.
  - Độ ổn định IR (`paper_priority10_ir_multifire.json`): trên `v3/test` RGB sai khác **`0,000000`** (bit-identical); trên `v3/test` chuyển sang IR grayscale đạt `cls_acc = 97,8%`, `MAE = 0,4315 m`.
- **Giới hạn trung thực:** Tồn tại đánh đổi rõ ràng giữa MAE 3D tối thiểu (**Profile A: `Het-2S`**, `XR-6 = 0,6168 m`) và độ hiệu chuẩn xuyên phòng (**Profile B: `P7_Full`**, `XR-6 = 0,7382 m`, `NLL = -0,490`, `cov@1σ = 81,3%`).

### 2.4. Tầng 4 — Xác nhận `M-of-N`, Lọc Khói, Ghép ID 3D, Lọc Dị hướng / 2-Mode IMM & Conformal 3D
- **Gói đã tích hợp:** `P1` (`anisotropic_info` + `MondrianConformal3D`), `P5` (full-rank `R_meas`, sửa median-lock nội bộ, `mondrian_conformal_3d_p5_fullstack.json`, Online `step_innovation`), `P9` (`ByteTrack Dual 0,50/0,22 M-of-N` + `Stage2 soft_rescue` + `check_flame_core_luma`), `P10` (`3D Mahalanobis + Scale` matching), `P12` (`AnisotropicIMM3DFilter` 2-Mode 6D IMM + Joint-Outlier State Guard `_consec_outliers ≤ 2` + `predict_position`).
- **Kết quả benchmark thực đo:**
  - `Conformal 3D` (`paper_priority5_fullstack.json`): trên `v3/test`, `@0,05` đạt coverage **`94,5%`** với thể tích trung bình **`0,1795 m³`** (**gọn hơn `7,1×`** so với `P4_Legacy` `1,2811 m³`, `NLL = -5,9284`); trên `XR-6` đạt `86,1%` / **`0,3243 m³` (`5,9×` gọn hơn)**.
  - `12 video thực tế` (`paper_priority9_recall_smoke.json`): Event Recall tăng **`60,0% (3/5) → 80,0% (4/5)`** (cứu `fire1.mp4`), `6/7` clip non-fire đạt `0` FP (`L4 FPR = 0,88%`, `1` episode trên `newsmoke2.mp4`), chi phí phụ trợ chỉ `+0,66 ms/frame` (`282,76 ms/f`, `3,54 FPS`).
  - `2-Mode IMM` (`paper_priority12_imm_2mode.json`):
    - Trên `v3/test` Clean: `IMM = 0,1927 m` (vs `AnisoInfo = 0,2209 m`); Smoke `f_pos==2`: **`IMM = 0,2076 m`** (`NLL = -5,1760`, `cov95 = 90,1%`, thắng cả `AnisoInfo 0,2583 m` và `SingleCV 0,3283 m`).
    - Trên 7 kịch bản stress (`40 trials × 30 frames`, `dt = 0,5 s`, `Z = 8 m`): `clean_stat = 0,0527 m` (`FS = 0,0%`), **`smoke_stat (+1,4 m 2f) = 0,0558 m`** (`-66,4%` vs `AnisoInfo 0,1663 m`, `FS = 0,0%`), `cv_0.25/0.50/1.00 = 0,1452 / 0,1421 / 0,1380 m` (`-50,9%` đến `-73,4%` vs `AnisoInfo`), **`step_onset = 0,1178 m`** (phát hiện **`100%`**, độ trễ **`1,70 frames`**, `vMAE = 0,166 m/s`), `curved_spread = 0,1419 m`.
    - Cắt ngang đa đám cháy (`Exp C`): `P10 3D-Mahal + P12 IMM` đạt **`0 ID switches`** (vs baseline 2D-static `1 ID switch`); độ trễ median **`730,8 µs/step`** (`p95 = 2.068,3 µs/step`).
- **Giới hạn trung thực:** Trên chuỗi cực ngắn 4 frame/scene của `v3/test`, `IMM` ghi nhận `false_spread_rate = 17,6%` (Clean) / `18,7%` (Smoke) do dao động 2D ban đầu ở mặt sàn gần (`Floor 23,8%`, `Elev 3,6%`); ngoài thực tế nên thêm điều kiện bền `imm_min_spread_hits ≥ 2–3` frame liên tiếp trước khi phát cảnh báo `SPREADING`.

---

## 3. Bảng Tiến hóa Benchmark P0 → P12

| Mốc | Tập dữ liệu (Loại) | Chế độ | Chỉ số trước → sau | File JSON nguồn |
|---|---|---|---|---|
| **P0 (W2)** | `v3/test` (Synth, 91) | Đơn khung | Floor-Only `2,501 m` → Hướng B `0,3596 m` (Fl `0,3706`, El `0,3346`) | `direction_b_main_table.json` |
| **P1** | Unit / Distortion | Đơn khung | Khử méo `0,1126 → 4,19e-15 m`; default `anisotropic_info` | `quick_test.py` (Test 21) |
| **P2** | `v3/test` + `XR-6` (Synth) | Đơn khung | `v3 DAv2` El `3,019 → 0,330 m`; `DepthART` El `2,272 → 0,355 m`; `XR-6` `1,458 → 0,731 m` | `paper_priority2_hetero_mop.json` |
| **P3** | `v3/test`, `XR-6`, `Gold-93` (Real 87) | Đơn khung | `v3 S1` `0,344 → 0,156 m`; `XR-6` `0,731 → 0,618 m`; `Gold-93` `14,72 → 14,74 px` (`136,2 KB`) | `paper_priority3_roi_dsnt.json` |
| **P4** | `nofire1/2`, `fire2/4` (Real) | Thời gian | Drift `3,0×` `vetoed: False → True`; IR reacquire `1,78 ms/f` phân bổ | `paper_priority4_runtime.json` |
| **P5** | `v3/test` (91), `XR-6` (231) | Đơn + Thời gian | `v3 S1` **`0,1529 m`**, NLL **`-5,9284`**, `@0,05` vol `1,281 → 0,1795 m³ (7,1×)`; `Mode 3b` 95% cov `23,85% → 89,89%` | `paper_priority5_fullstack.json` |
| **P6** | `v3/test`, `XR-6` (Synth) | Đơn khung | `v3 DepthART` `0,1736 → 0,1684 m`; `XR-6` `0,6233 → 0,6168 m` (`inlier 0,600 → 0,617`) | `paper_priority6_hbg_quad.json` |
| **P7** | `XR-6` (231), `v3/test` (91) | Đơn khung | `XR-6 joint` `cov@1σ` **`35,8% → 81,3%`**, NLL **`+1,560 → -0,490`**, `cls 97,8% (FN=1)` | `paper_priority7_epistemic_mop.json` |
| **P8** | `fire2`, `fire4`, `nofire2` (Real) | Thời gian | `fire2`: `2,30 → 5,66 FPS (2,46×, D25=72%)`; `fire4`: `47 → 58` alerts; Extinguish/2nd-Fire `0 frame` | `paper_priority8_dsnt_tracking.json` |
| **P9** | **12 Video CCTV** (Real, 1 FPS) | Thời gian | Recall **`60,0% (3/5) → 80,0% (4/5)`** (`fire1` cứu), `6/7` non-fire `0` FP (`FPR 0,88%`), `+0,66 ms/f` | `paper_priority9_recall_smoke.json` |
| **P10** | IR CCTV + Multi-Fire + `v3` RGB | Thời gian | Tier-0 IR `0% → 100%`; Slow-EMA IR burn-in `117,75 → 5,65`; RGB bit-identical (`0,000000`) | `paper_priority10_ir_multifire.json` |
| **P11** | `nofire1/2` (68 ca) + `v3` Bump | Thời gian | Bump Watchdog **`Acc 98,53% (TPR 97,73%, FPR 0,00%)`**, góc `0,08–0,10°`; tắt `H_bg` giảm MAE `0,9170 → 0,8546 m` | `paper_priority11_bump_watchdog.json` |
| **P12** | `v3/test` + 7 Spreading Scenarios | Thời gian | `smoke_stat` `0,1663 → 0,0558 m`; `cv_1.00` `0,5179 → 0,1380 m`; `step_onset` `0,1178 m (1,70f)`; Crossing **`0 ID sw`** | `paper_priority12_imm_2mode.json` |

---

## 4. Ngân sách Độ trễ End-to-End (CPU thuần, 4 threads ONNX, `1280×720`)

| Chế độ vận hành | Thành phần thực thi trên frame | Tổng độ trễ CPU | FPS hiệu dụng |
|---|---|---:|---:|
| **1. Idle (Không cháy — Tier-0 Skip)** | `MotionGatedLayer1Gate.check()` (`~0,45 ms`) + `Slow-EMA` phân bổ (`1,78 ms/f`) | **`~2,2 ms/frame`** | **`> 100 FPS`** *(clip `nofire2` có heartbeat: `5,76+ FPS`)* |
| **2. Active Tracking (Tier-2.5 DSNT + L3–L4 + IMM)** | `Tier-0` (`0,45 ms`) + `Tier-2.5 DSNT v7_pw` (`2,53 ms`) + `StaticBgGate` (`0,25 ms`) + `Layer 3` (`6,0–7,0 ms` + `0,19 ms` MoP) + `Layer 4` (`0,73 ms` IMM + `0,25 ms` Conformal + `0,59 ms` 3D matching) | **`~11–12 ms/frame`** *(trung bình kèm heartbeat 768px trên `fire2`: `176,7 ms/f`)* | **`~85 FPS`** (frame DSNT) · **`5,66 FPS`** thực tế có heartbeat |
| **3. Full Scan Heartbeat / Multi-Fire** | `YOLO 768 M3` (`331,0 ms`) + `StaticBgGate` (`0,3–2,8 ms`) + `Stage2Verifier` (`3,3–8,4 ms/ROI`) + `DSNT v7_pw` (`2,53 ms/ROI`) + `Layer 3–4` (`~8–15 ms`) + `Watchdog` (`7,25 ms`, chỉ lúc `low-NCC`) | **`~345–365 ms/frame`** *(hoặc `~100–115 ms` ở Tier-2 Track-ROI 384px)* | **`2,7–2,9 FPS`** (768px) · **`~8,5–10 FPS`** (384px Track-ROI) |

---

## 5. Trạng thái Kiểm định Hệ thống & Cấu hình Khuyến nghị

- **Bộ kiểm thử tự động [quick_test.py](file:///d:/LAB/FireGrounder-V3/models/Depth3D_Localizer/quick_test.py):** **Tests 1–32** (~253 `check()` assertions), pure NumPy/ONNX, bao phủ đầy đủ P1–P12.
- **Cổng hồi quy Hướng B [verify_direction_b_plan.py](file:///d:/LAB/FireGrounder-V3/experiments/cv_book_2d/verify_direction_b_plan.py):** **EXIT 0** — **`0,3596 / 0,3706 / 0,3346 m`** (`cls = 100,00%`, `preserved = True`, RGB bit-identical).
- **Mặc định an toàn vs Opt-In:**
  - *Mặc định tương thích ngược:* `DEFAULT_LIFTING_WEIGHTS` (legacy W2), `DEFAULT_DSNT_ONNX` (`v6`, `blend = 0,0`), `temporal_3d_mode = "anisotropic_info"`, `enable_dual_threshold = False`, `enable_smoke_core_veto = False`, `enable_3d_mahal_matching = False`, `enable_track_roi = False`, `enable_dsnt_track = False`, `bump_watchdog_enabled = True`.
  - *Khuyến nghị triển khai (`FireCCTV4LayerPipeline.from_p5_production_defaults()`):* tự nạp `Het-2S` (Profile A) + `v7_pw (blend=1,0)` + `p5_fullstack.json` + `Online ACI` + `Track-ROI Fixed` + `Tier-2.5 DSNT` + `Bump Watchdog`. Bật thêm opt-in theo kịch bản: `enable_p9_smoke_recall=True` (ưu tiên recall trên video có khói), `enable_3d_mahal_matching=True` (đa đám cháy cắt ngang), `temporal_3d_mode="imm_2mode"` (lửa cháy lan/di chuyển). Dùng `P7 K=5 Epistemic Ens` (Profile B) khi ưu tiên độ hiệu chuẩn bất định xuyên phòng / phát hiện OOD.

---

## 6. Giới hạn Còn lại & Đánh giá Mức độ Sẵn sàng

1. **`fire and smoke.mp4` (1/5 clip lửa trượt ở 1 FPS):** Cần cải thiện detector L1 trên lửa bị khói đặc che phủ (không giải quyết được bằng cổng thời gian).
2. **`newsmoke2.mp4` (1/7 clip non-fire còn `1` episode FP, `FPR = 0,88%`):** Khói cam sáng ngược sáng cần được bổ sung vào tập train `Stage2ContextROIVerifier`.
3. **`nofire1.mp4 roll_+3.00` (1/44 ca FN của Bump Watchdog):** Bị cổng `bump_warp_gain_thr = 0,05` từ chối để giữ `FPR = 0,0%`; có thể tinh chỉnh ngưỡng theo độ tương phản biên của từng camera nếu cần bắt roll nhẹ `~2–3°`.
4. **`v3/test` IMM `false_spread_rate = 17,6–18,7%`:** Hệ quả trên chuỗi ngắn 4 frame; thực tế nên yêu cầu bền `2–3` frame liên tiếp trước khi phát cảnh báo `SPREADING`.
5. **Thực địa phòng thật (`W5–W7`):** Toàn bộ MAE 3D hiện tại là trên `v3/test` (`91`) & `XR-6` (`231`) tổng hợp kết hợp kiểm chứng 2D/video/bump trên `Gold-93`, `12` video CCTV và `nofire1/2`. Cần thu bộ bàn cờ + 10 điểm mốc đo laser phòng thật để hoàn tất bằng chứng thực địa 3D cho bài báo Q1/Q2.

**Đánh giá tổng thể:** Kiến trúc `FireGrounder-4L` (P1–P12) đã khép kín về mặt lý thuyết, thực nghiệm đối chứng zero-leakage, hiệu năng CPU thuần (`5,66 FPS` active / `>100 FPS` idle) và an toàn vận hành 24/7 (IR đêm, chống va đập camera, bảo vệ lửa lan/khói). Sẵn sàng chạy pilot thực tế và viết bản thảo bài báo (chỉ còn thiếu mục thực địa `W5–W7`).

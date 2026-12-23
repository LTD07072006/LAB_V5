# FireGrounder-4L — Mốc Chốt Kiến trúc 4 Tầng & Benchmark (21/12/2026, sau P1–P9)

**Trạng thái kiểm thử độc lập:**
- `models/Depth3D_Localizer/quick_test.py`: **`PASSED 175 assertions`** (Tests 1–29, exit `0`)
- `experiments/cv_book_2d/verify_direction_b_plan.py`: exit `0`, giữ nguyên baseline **`0,360 / 0,371 / 0,335 m`** (`cls = 100,00%`, `preserved = True`)
- Bảo toàn tuyệt đối phạm vi `AGENTS.md` (không sửa `models/FireGrounder_V3/`, `models/ROI_Refiner/`, `models/YOLO26_Pose/`, `datasets/`, hoặc `best.pt`).

---

## 1. Mốc chốt ngày 21/12/2026 — Tổng hợp 9 gói nâng cấp (P1 → P9)

| Gói | Tầng | Nội dung chính | Kết quả nổi bật đã xác minh | Artifact chính |
|---|---|---|---|---|
| **P1** | 2, 4 | Nối dây `dist_coeffs`, bật mặc định `anisotropic_info`, tự nạp `MondrianConformal3D` | `intersect_floor` khử méo `0,1126 → 4,19e-15 m`; 2-pt calib hồi phục `pitch=20,000°, roll=2,000°` | Test 21 |
| **P2** | 3 | `Het-2S` 5-output (Nix-Weigend 2-stage frozen-mean) + Bayesian MoP (`H_bg`) | `v3` `DAv2` kệ `3,019 → 0,330 m (-89,1%)`; `DepthART` kệ `2,272 → 0,355 m (-84,4%)`; `XR-6` `-56,3%` | `paper_priority2_hetero_mop.{json,png}` |
| **P3** | 1 → 3 | Vá `_letterbox` / hijack đa-lửa + `CompactDSNT5Ch v7 PW` (`33.145` params, `136,2 KB`) | Top-25% `|∂Z/∂v|` `1,338 → 0,680 px (-49,2%)`; `Gold-93` `+0,03 px`; `v3` đơn khung `0,360 → 0,156 m` | `v7_dsnt_pw_refiner.onnx`, `paper_priority3_roi_dsnt.{json,png}` |
| **P4** | 1, 2/4 | `Slow-EMA I_bg` chống burn-in/IR + `Tracking-by-ROI` (Tier 2) | Drift `3,0×` `vetoed: False → True`; tự nạp lại IR (`1,778 ms/f` phân bổ); giữ `100%` alerts | `paper_priority4_runtime.json` |
| **P5** | 2, 3, 4 | Hợp nhất `Σ_2D + Σ_calib + σ_z → R_meas`, sửa bug median-lock, thêm Online Innovation Guard | `v3` `S1` **`0,1529 m`**, NLL **`-5,9284`**, `@0,05` cov **`94,5%`** / vol **`0,1795 m³` (`7,1×` gọn hơn)**; Smoke temporal `cov95 = 95,6%`; `calib_cov` 95% cov `23,85% → 89,89%` | `mondrian_conformal_3d_p5_fullstack.json`, `paper_priority5_fullstack.{json,png}` |
| **P6** | 2, 3 | Căn chỉnh `H_bg` phi tuyến 5 tham số `quad5` + 4 guard tự fallback (chốt `pixel-weighted`) | `v3 DepthART` **`0,1684 m`** (El `0,3399`); `XR-6 DepthART joint` **`0,6168 m`** (El `0,8503`); `S1` fallback sạch | `paper_priority6_hbg_quad.{json,png}` |
| **P7** | 3 | `K=5` Room-Bagged Hetero Ensemble + Mahalanobis OOD + Joint Floor MoP (`elev_thresh=0,50`) | `XR-6 joint` `cov@1σ` **`35,8% → 81,3%`**, NLL **`+1,560 → -0,490`**, `cls 97,8% (FN=1)`; `v3` **`100,0% (0,0)`** | `cctv_lifting_head_ctx_epistemic_ens.npz`, `paper_priority7_epistemic_mop.{json,png}` |
| **P8** | 1, 4 | CC `has_outside_roi_cue`, sửa `fire4` Track-ROI + **`Tier-2.5 DSNT`** (`2,53 ms`, Extinguish Guard) | `fire2`: **`5,66 FPS` (`2,46×`, `D25=72%`, `99/99`)**; `fire4 M2`: **`58/71` (+11 alerts, `IoU 0,946`)**; Extinguish & 2nd-Fire latency **`0 frame`** | `paper_priority8_dsnt_tracking.{json,png}` |
| **P9** | 1, 4 | ByteTrack Dual-Threshold `M-of-N` (`0,50/0,22`, `2-of-4`) + `Stage2 soft_rescue` + IR-safe `check_flame_core_luma` | 12 video thực: Recall **`60,0% (3/5) → 80,0% (4/5)`** (cứu `fire1`, `fire2` `-3 s`), `6/7` non-fire **`0` FP** (`FPR 0,88%`), `+0,66 ms/f` | `paper_priority9_recall_smoke.{json,png}` |

**Phần để lại sau mốc 21/12 (không chặn bản chốt hiện tại):**
- Thực địa: **W5–W7** (chụp bàn cờ + 10 dấu phòng thật có méo cam thật).
- Tùy chọn kỹ thuật: **P10 (8B)** IR/đa lửa ghép ID 3D · **P11 (7B)** Camera Bump/Drift Watchdog · **P12 (8A)** 2-Mode IMM Anisotropic Filter.

---

## 2. Kiến trúc 4 Tầng Hoàn chỉnh (FireGrounder-4L, chốt sau P9)

```text
Frame CCTV (RGB hoặc IR/Grayscale)
  │
  ▼
[TẦNG 1 · NHẬN DIỆN 2D, CỔNG TIỀN CẢNH & TRACKING NHANH]
  • Detector chính: FireBase-YOLO26n (frozen best.pt) / V6-Soup α=0,50 M3 (384 / 768 INT8-FP32)
  • Lập lịch đa tầng (MotionGatedLayer1Gate):
      Tier-0 (Skip idle) → Tier-1 (384px) → Tier-2.5 DSNT (v7_pw 2,53ms, 0 YOLO, Extinguish Guard)
                                          → Tier-2 Track-ROI (384px crop, CC outside-ROI, allow_miss=1)
                                          → Tier-2 Full-Frame (768px)
  • Lọc báo giả đầu vào: StaticBackgroundForegroundGate + Slow-EMA I_bg (chống burn-in / IR reacquire)
                       + Stage2ContextROIVerifier (mnv3s, 4,01 MB, soft_rescue)
  • Tinh chỉnh sub-pixel: CompactDSNT5Ch v7 PW (64×64, 5-ch, 33.145 params, 136,2 KB)
  │  outputs: (box_xyxy, kx, ky, conf, cov_2d_px)
  ▼
[TẦNG 2 · HIỆU CHUẨN CAMERA & HIỆP PHƯƠNG SAI HIỆU CHUẨN]
  • CameraCalibrationProfile: (K, height_m, pitch_deg, roll_deg, dist_coeffs, calib_cov)
  • Khử méo tia: lazy cv2.undistortPoints (40 iter, tol 1e-12)
  • 2-Point Field Calib (return_cov=True): Mode 3b (có K) / Mode 3c (mù FOV)
  • Jacobian giải tích: pfire_bridge.compute_calib_jacobian_3d() -> J_calib = [J_alpha, J_roll, J_h]
  │  outputs: (n_cam, ray_undist, Σ_calib_3D)
  ▼
[TẦNG 3 · RAY-PLANE LIFTING, H_bg PHI TUYẾN & BAYESIAN MoP]
  • Feature 32-D (22-D geom + 10-D underbase context có roll-tilt guard |roll|>1°)
  • Head tùy chọn:
      - Het-2S (cctv_lifting_head_ctx_hetero_2stage.npz) → tối ưu MAE 3D
      - K=5 Epistemic Ensemble + Mahalanobis OOD (cctv_lifting_head_ctx_epistemic_ens.npz) → tối ưu hiệu chuẩn xuyên phòng
  • StaticRoomElevationPrior (P6 quad5 + pixel-weighted): lọc gradient, tự fallback affine2
  • Bayesian MoP + Joint Floor-Included Log-Odds (infer_joint_surface_posterior, g_rel, ±1,6)
  │  outputs: (elev_prob, z_elev_m, z_direct_m, σ_z_post, σ_z_direct, ood_d2)
  ▼
[TẦNG 4 · XÁC NHẬN M-OF-N, LỌC DỊ HƯỚNG 3D & CONFORMAL ELLIPSOID]
  • Smoke-Core Veto (IR-safe): check_flame_core_luma() (~0,24 ms, bypass khi chroma < 8,0)
  • ByteTrack 2-pass matching: High (0,50) → Low (0,22), xác nhận M-of-N (2-of-4), candidate_max_miss=2
  • Median-lock nội bộ (trước khi chiếu XYZ & cập nhật bộ lọc → 0 lệch hình học)
  • Full-Rank Anisotropic3DInformationFilter: R_meas = Σ_2D + Σ_calib + σ_z² (tách gain ngang/sâu)
  • MondrianConformal3D (mondrian_conformal_3d_p5_fullstack.json, α=0,05)
    + AdaptiveConformal3DController.step_innovation() (conservative guard không cần GT)
  │  outputs: (X, Y, Z) mét + ellipsoid tin cậy XZ 95% + alert_state
```

### 3 cấu hình vận hành khuyến nghị

| Profile | Cấu hình trọng yếu | Mục đích |
|---|---|---|
| **Profile A · Min 3D MAE (Paper Accuracy)** | `M4 v7 PW` + `Het-2S` + `P6 quad5 (px)` + `P5 full-rank cov_3d` | Đạt MAE 3D thấp nhất trên `v3/test` (`0,1529 m` S1 / `0,1684 m` DepthART) và `XR-6` (`0,6168 m`). |
| **Profile B · Cross-Room Uncertainty** | `P7_Full` (`K=5 Epistemic Ens + OOD + JointFloorMoP`, `elev_thresh=0,50`) + `P6 quad5` + `P5 cov_3d` | Hiệu chuẩn độ bất định xuyên phòng (`XR-6` `cov@1σ 81,3%`, `NLL -0,490`, `OOD d²`), phân loại `v3` `100%` & `XR-6` `97,8% (FN=1)`. |
| **Profile C · Real-Time 24/7 CCTV** | `from_p5_production_defaults(enable_p9_smoke_recall=True)` (`A2v2` + `Track-ROI` + `Tier-2.5 DSNT` + `Slow-EMA` + `Dual 0,50/0,22` + `Stage2 soft_rescue` + `FlameCore`) | Tăng tốc `fire2` lên `5,66 FPS` (`2,46×`), Event Recall 12 video **`80,0% (4/5)`**, `FPR 0,88%`, `0`-frame Extinguish/2nd-Fire latency. |

---

## 3. Bảng Benchmark Tốt nhất trên Từng Dataset (0% bịa số)

### Dataset 1 — `synthetic_fire_3d_v3/test` (`N=91`: 63 sàn + 28 kệ, **tổng hợp**)

| Nhánh / Phương pháp | Chế độ | All MAE (m) | Floor / Elev (m) | P95 (m) / NLL | Uncertainty / Conformal |
|---|---|---:|---:|---|---|
| `DAv2 Metric-Indoor` (Zero-Shot) | Đơn khung | `7,493` | `7,135 / 8,313` | `10,127` / — | `0,0% ≤ 0,5 m` (`3142,5 ms`) |
| `Direct p_fire Centroid (Z=0)` | Đơn khung | `6,389` | `2,941 / 15,440` | `17,693` / — | `0,0% ≤ 0,5 m` (`3,00 ms`) |
| `Floor-Only IPM` (Không nâng) | Đơn khung | `2,501` | `0,341 / 8,171` | `9,009` / — | `60,9% ≤ 0,5 m` (`0,16 ms`) |
| Baseline cũ (`M0 + B0`, W2) | Đơn khung | `0,360` | `0,371 / 0,335` | — / `1325,27` | `@0,05` cov `78,0%` / mean vol `1,2811 m³` |
| **Best Single-Frame · `S1` (`M4 + Het-2S + P5`)** | Đơn khung | **`0,1529`** | **`0,0922 / 0,2893`** | **`0,4221` / `-5,9284`** | **`@0,05` cov `94,5%` / vol `0,1795 m³` (`7,1×` gọn)** |
| **Best Single-Frame · `DepthART` (`P6 quad5`)** | Đơn khung | **`0,1684`** | `0,0922 / 0,3399` | — / — | `cls = 100,0%`, `inlier 0,629 → 0,642` |
| **Best Single-Frame · `DAv2` (`P6 quad5`)** | Đơn khung | **`0,1702`** | `0,0922 / 0,3458` | — / — | `cls = 100,0%`, `w_out 0,992 → 0,936` |
| `Oracle 3D CAD Mesh (+Bridge)` *(trần lý thuyết)* | Đơn khung | `0,146` | `0,144 / 0,149` | `0,338` / — | `95,5% ≤ 0,5 m` |
| **Best Temporal · Clean (`M3-P5`)** | **Đa khung** | **`0,1906`** | — | — / — | Internal median-lock + hetero `R_meas` |
| **Best Temporal · Smoke `f_pos==2` (`M3-P5`)** | **Đa khung** | **`0,2281`** | — | `smoke 0,2734` / **`-3,949`** | **`cov95 = 95,6%`**, `flips = 0` (vs PreP5 `0,3945 m`, `91,2%`) |
| Layer 2 `Mode 3b` `calib_cov` (`910` MC) | Đơn khung | `0,4781` | — | — / **`-2,1068`** | Parametric 95% cov **`23,85% → 89,89%`** (vs `530,76`) |

### Dataset 2 — `XR-6` Cross-Room (`N=231`: 97 sàn + 134 kệ, **tổng hợp ngoài miền `layout 24..29`**)

| Nhánh / Cấu hình | Chế độ | `cls_acc (FP,FN)` | All MAE (m) | Floor / Elev (m) | `z_elev` / Conformal |
|---|---|---:|---:|---:|---|
| `B3 Heuristic` (`DepthART`) | Đơn khung | — | `1,458` | `— / 2,045` | — |
| **Best 3D MAE (`M4 + Het-2S joint + P6 quad5`)** | Đơn khung | `97,8% (3,2)` | **`0,6168`** | **`0,2942 / 0,8503`** | `cov@1σ 35,8%`, `NLL +1,560` |
| **Best Conformal (`P5 full-rank`)** | Đơn khung | — | `0,6240` | — | `@0,05` cov **`86,1%`** / mean vol **`0,3243 m³` (`5,9×` gọn)** |
| **Best Uncertainty Calib (`P7_Full`, `joint`)** | Đơn khung | **`97,8% (4,1)`** | `0,7382` | `0,3738 / 1,0020` | **`cov@1σ 81,3%`**, **`cov@2σ 97,0%`**, **`NLL -0,490`**, `d²=15,54` |
| **Best Zero-Shot (`P7_Full`, `24r ZS`)** | Đơn khung | **`97,8% (4,1)`** | `0,7204` | `0,3589 / 0,9821` | **`cov@1σ 80,6%`**, **`cov@2σ 97,0%`**, **`NLL -0,552`**, `d²=14,20` |

### Dataset 3 — `Gold-93` (87 ảnh lửa thật ngoài thực tế, **2D keypoint**)

| Nhánh 2D | `Gold-93` (thực tế, 87) | Top-25% `|∂Z/∂v|` (tổng hợp, 81) | Kích thước / Độ trễ CPU |
|---|---|---|---|
| `M0 · Raw V6` | `14,72 px` | `1,338 px` (`0,310 m`) | — |
| `M1 · Ridge Corr.` | `21,08 px` (`+6,36 px` hỏng) | `1,390 px` (`0,374 m`) | — |
| `M2 · DSNT v6 (3-ch)` | `15,37 px` (`+0,65 px`) | — | `1.386,1 KB` / `10,15 ms` ORT |
| **Best · `M4 CompactDSNT5Ch v7 PW`** | **`14,53 px` (`b=0,50`)** · **`14,74 px` (`+0,03 px @ b=1,0`)** | **`0,680 px` (`0,194 m`, `-49,2%`)** | **`136,2 KB` (`10,2×` nhỏ)** / **`1,065–2,53 ms`** |

### Dataset 4 — Bộ 12 Video CCTV Thực tế (`1 FPS`, max `120 s/clip`, 5 fire + 7 non-fire)

| Cấu hình | `Event Recall` | `fire1` | `fire2` | `fire3` | `fire4` | `fire & smoke` | `L4 FPR` (`fp/567`, ep) | `FPS` (`ms/f`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_Baseline` (`conf>=0,50`) | `60,0% (3/5)` | `MISS` | `43,0 s` | `62,0 s` | `52,0 s` | `MISS` | `0,88% (5, 1 ep)` | `3,54` (`282,10`) |
| **`B3_P9_Full`** (`Dual + Stage2 + Core`) | **`80,0% (4/5)`** | **`55,0 s`** | **`40,0 s`** | `62,0 s` | `52,0 s` | `MISS` | **`0,88% (5, 1 ep)`** *(6/7 clip `0` FP)* | **`3,54` (`282,76`)** |

*Ghi chú trung thực:* `newsmoke1.mp4` được Stage-2 chặn sạch (`14` raw L1 → `11` rejected → `0` confirmed); `newsmoke2.mp4` còn `5` frame FP (`1` episode). Live parity trên `FireCCTV4LayerPipeline.process_frame()` khớp chính xác `fire1.mp4` (`55,0 s`) và `newsmoke1.mp4` (`0` alerts).

### Dataset 5 — 3 Clip Thực Runtime (`2 FPS`, CPU 4 luồng) & `nofire1.mp4` (`Slow-EMA`)

| Clip / Bài test | `M0 (Full768)` | `M2 (P8 Track-ROI)` | **`M3 (P8 Tier-2.5 DSNT)`** |
|---|---:|---:|---:|
| `fire2_active` (`100f`, `1280×720`) | `2,30 FPS` (`99/100`) | `2,86 FPS` (`ROI=78%`, `IoU=0,9243`, `99/100`) | **`5,66 FPS` (`2,46×`, `D25=72%`, `99/100`)** |
| `fire4_active` (`71f`, `1280×720`) | `1,77 FPS` (`47/71`) | **`58/71` (+11 alerts, `ROI=18,3%`, `IoU=0,9464`)** | `49/71` (`D25=26,8%`, `IoU=0,8728`) |
| `nofire2_idle` (`60f`, `640×360`) | `5,51 FPS` (`0/60`) | `5,44 FPS` (`0/60`) | **`5,50 FPS` (`0/60` FP)** |
| Exp B · Extinguish / 2nd-Fire Outside ROI | — | — | **Cả 2 `PASS` · latency `0 frame`** |
| `nofire1.mp4` (`Slow-EMA`, P4) | Static `3,0×`: `vetoed=False` | — | **`vetoed=True`**, giữ lửa `20` update, IR `gncc -0,096→1,0`, **`1,778 ms/f`** |

### Dataset 6 — Hiệu chuẩn Layer 2 & Phòng thật (`W4 Self-Test`)

| Phương pháp | Sai số góc / nội tham | MAE 3D / Độ trễ |
|---|---|---|
| `GeoCalib` (SOTA đơn ảnh) | `4,05° – 5,20°` | `8,24 – 9,64 m` |
| **`2-Point Field Calib · Mode 3b` (có `K`)** | Pitch `0,204°`, Roll `0,423°` | **`0,280 ± 0,019 m`** (`95,7% ≤ 1 m`, `54,7 ms`) |
| **`2-Point Field Calib · Mode 3c` (mù FOV)** | Góc `0,253°`, `Δfx 1,15%` | **`0,298 ± 0,022 m`** (`34,9 ms`) |
| **`W4 Self-Test` (`1280×720` méo)** | `4+` dấu PnP vs `2` dấu sàn | **`0,0197 m`** (khử méo) vs `0,1280 m` (raw, **`6,5×`**) |

---

## 4. Nguồn JSON & Biểu đồ Kiểm chứng
- `experiments/cv_book_2d/output/direction_b_main_table.json`
- `experiments/cv_book_2d/output/paper_3d_sota_comparison.json`
- `experiments/cv_book_2d/output/paper_layer2_sensitivity_audit.json`
- `experiments/cv_book_2d/output/paper_priority2_hetero_mop.{json,png}`
- `experiments/cv_book_2d/output/paper_priority3_roi_dsnt.{json,png}`
- `experiments/cv_book_2d/output/paper_priority4_runtime.json`
- `experiments/cv_book_2d/output/paper_priority5_fullstack.{json,png}`
- `experiments/cv_book_2d/output/paper_priority6_hbg_quad.{json,png}`
- `experiments/cv_book_2d/output/paper_priority7_epistemic_mop.{json,png}`
- `experiments/cv_book_2d/output/paper_priority8_dsnt_tracking.{json,png}`
- `experiments/cv_book_2d/output/paper_priority9_recall_smoke.{json,png}`

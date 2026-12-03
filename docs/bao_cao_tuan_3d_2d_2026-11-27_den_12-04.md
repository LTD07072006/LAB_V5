# Ghi chú & Báo cáo Tuần · Hệ thống Định vị Lửa 3D CCTV (FireGrounder-4L)

**Khoảng báo cáo:** 27/11/2026 – 04/12/2026  
**Mốc dữ liệu đã rà soát:** 03/12/2026 (`15 commits` trên nhánh `lab_v5/train`, từ `6784bf4` đến `f6b4274`)  
**Phạm vi:** `FireGrounder-V3` (`models/Depth3D_Localizer/`, `experiments/cv_book_2d/`, `docs/PAPER_DRAFT_FIREGROUNDER_4LAYER.md`)  
**Báo cáo tuần trước:** [`bao_cao_tuan_3d_2d_2026-11-19_den_26.md`](file:///d:/LAB/FireGrounder-V3/docs/bao_cao_tuan_3d_2d_2026-11-19_den_26.md)

---

## Tóm tắt điều hành (Bước nhảy 19/11 → 03/12/2026)

So với mốc tuần trước (`19/11`: detector `V4 640` 2D chưa chưng cất, nhánh 3D `0,275 m` còn phụ thuộc hoàn toàn vào 3D CAD room mesh, `37/37` unit tests), trong tuần **27/11–03/12** toàn bộ hệ thống đã chuyển hóa thành kiến trúc **FireGrounder-4L hoàn chỉnh 4 tầng (pure-ONNX/NumPy, 100% CPU, không cần 3D CAD mesh, không cần bàn cờ)** với **91/91 unit tests PASS** và bản thảo bài báo đầy đủ **13 bảng thực nghiệm**:

- **Tầng 1 (2D Detection + `FlameFoot` BASE + Stage-2 Verifier):** Tăng F1 từ `86,60%` (V4 FP32) lên **`95,03%`** (kỷ lục toàn hệ thống trên 541 ảnh indoor), giảm FPR **`-88%`** (`3,79% → 0,45%`, chỉ còn `2/448` ảnh báo giả); rút gọn trọng số edge xuống `6,36 MB` (`V6-Soup α=0.50 M3`); đẩy tốc độ trên CPU laptop `15W i3-1005G1` lên **`12,25 FPS`** (`20,96 FPS` cảnh trống, nhanh gấp `5,06×–10,97×`); chặn **`100%`** báo giả tĩnh ngay Frame 1 bằng ảnh nền 1-shot `I_bg`.
- **Tầng 2 (Zero-Chessboard 2-Point Field Calibration):** Chứng minh **Pitch** là nút cổ chai số 1 (nhạy gấp `5–8×`) và xây dựng bộ giải 2 điểm sàn (30 giây, không bàn cờ) đạt **`0,280–0,298 m` 3D MAE** — chính xác gấp **`30×`** so với SOTA hiệu chuẩn 1 ảnh `GeoCalib` (ECCV 2024: `8,44–9,64 m`).
- **Tầng 3 (Mesh-Free 3D Localization & 1-Shot Static Elevation Prior):** Đạt kỷ lục **`0,165 m` MAE (`95,7% ≤ 0,5 m`)** với `V6-3ep M3` và **`0,182–0,184 m` MAE (`Elev Med 0,109 m`)** với `V6-Soup α=0.50 M3` — ngang ngửa Oracle có sẵn 3D CAD Room Mesh (`95,5% ≤ 0,5 m`), vượt **`45×`** so với `Depth Anything V2 Metric-Indoor` (`7,493 m`, `3.142 ms` CPU). Trên 6 phòng hoàn toàn chưa từng thấy (Cross-Room), bộ đặc trưng **32-D BgSub Metrology** cắt **`3,0×`** lỗi lửa trên cao (`2,570 → 0,868 m`). Bổ sung **1-Shot `StaticRoomElevationPrior` (`H_bg`)** truy vấn **`0,021–0,028 ms`** (nhanh gấp **`54.655×–116.635×`** DAv2) xử lý phòng CCTV thật bừa bộn.
- **Tầng 4 & Khép vòng Bất định 2D→3D + Demo thực tế:** Khép kín ma trận hiệp phương sai $\Sigma_{2D}$ từ `v6_dsnt_refiner` qua Jacobian $J \Sigma_{2D} J^\top$ (giảm **`7,1×`** 2D NLL, `Cov95 = 95,6%`, cắt **`-35,1%`** spike 3D khi có khói mờ); cắt L4 FPR trên 12 video CCTV unseen xuống **`0,18%–0,88%`** (`Soup + Stage-2`) hoặc **`0,00%`** (`12ep A2`); dựng hoàn chỉnh script demo trực quan [`demo_4layer_cctv.py`](file:///d:/LAB/FireGrounder-V3/models/Depth3D_Localizer/demo_4layer_cctv.py).

---

## 1. Nhật ký Tiến độ theo Thời gian (27/11 → 03/12/2026)

| Thời gian | Commit / Mốc | Nội dung thực hiện & Kết quả chính |
|---|---|---|
| **27/11/2026** | Kaggle Runs (`v1`, `dfire`, `v5`) | Chạy đối sánh cross-domain D-Fire (`YOLOv9s`, `YOLO12s`, `RT-DETR-L`) trên 541 ảnh indoor; huấn luyện **V5 Hard-Neg** (`1.500` D-Fire HN + `42` indoor HN → `88,32%` FP32 / `89,01%` INT8). |
| **29–30/11/2026** | Kaggle Runs (`v6_teacher`, `v6_3ep`, `v6_12ep`) | Huấn luyện Teacher `YOLO26s-Pose` (`10,19M`, Recall `97,85%`, BASE `12,61 px`) & chưng cất **CWD-KD Student V6 (`2,86M`)** ở 2 mốc `3ep` & `12ep`; QDQ INT8 (`5,00 MB`, `93,12%` F1). |
| **01/12 13:52** | `6784bf4` | Đóng gói trọng số V6-KD (FP32/INT8), nhãn HN và chạy benchmark 2D/3D ban đầu. |
| **01/12 20:06** | `925a8a7` | Hoàn thiện **Tầng 3 & 4**: Multi-target tracker, Fixed-Anchor Noise-Calibrated Flicker Gate (`91,7%` chặn FP tĩnh, `100%` chặn FP 1-frame, `11/11` an toàn IR), Dual-Branch `p_fire`, Jacobian 3×2. |
| **02/12 09:49–09:54** | `6cf2c6f`, `bb0ddb4` | Hoàn thiện **Tầng 2** (Sensitivity Audit + 2-Point Field Calib), **Tầng 3 Cross-Room 30 phòng** (`32-D BgSub Metrology + IV-Fusion`), benchmark 12 video CCTV thực và bản thảo bài báo đầu tiên. |
| **02/12 11:40** | `608f162` | Đưa `32-D BgSub Metrology` lên mặc định, nâng cấp **Layer 4 Adaptive Coasting** (FPR video `4,41% → 2,47%`), bổ sung tổng quan trích dẫn 2022–2026. |
| **02/12 12:37** | `04e1195` | Thêm **1-Shot `StaticRoomElevationPrior` (`H_bg`)**: setup 1 lần ~1,5s, truy vấn **`0,021–0,028 ms`**, kiểm chứng stress S1–S3 (`0,308–0,533 m`) và 3 cảnh CCTV thật (`nofire1`, `nofire2`, `fire4`). |
| **02/12 16:36–16:41** | `6346bbb`, `0d4a871` | **Selective Mixed-Precision `M3_StemAndHeadFP32` (`6,47 MB`)**: `V6-12ep M3` đạt `94,05%` F1 (`1,12%` FPR); `V6-3ep M3` đạt kỷ lục 3D **`0,165 m`** & **`80,0%` (4/5)** Event Recall CCTV. |
| **02/12 17:16–17:48** | `6fd1dd7`, `4bb3fc1` | **A2 v2 3-Tier Cascade (`384→768` + Dynamic Warm-Flicker + Flashover Direct)**: đẩy tốc độ CPU lên **`12,25 FPS` (`20,96 FPS` idle)**, giữ `80%` recall (`V6-3ep`) hoặc **`0,00%` FPR** (`V6-12ep`). |
| **02/12 22:38** | `7a944f5` | **Weight-Space Model Soup (`V6-Soup α=0.50 M3`, `6,36 MB`)**: gộp 12ep + 3ep (0 GPU) → Pareto-dominate hoàn toàn `12,88 MB` FP32 (`0,184 m` 3D, `Elev Med 0,109 m`, `1,06%` CCTV L4 FPR). |
| **02/12 23:48** | `9dd460f` | **1-Shot `StaticBackgroundForegroundGate` (`I_bg`)**: chặn **`100%`** báo giả tĩnh ngay Frame 1 dưới ánh sáng ±25%, giữ `100%` (87/87) Gold-93 & `0/238` veto lửa CCTV thực (`0,49–0,65 ms/det`). |
| **03/12 08:54** | `3fb4db6` | **Closed-Loop DSNT $\Sigma_{2D} \to J \Sigma_{2D} J^\top$**: Spearman $\rho=0,519$, cắt 2D NLL `7,1×`, `Cov95 = 93,1%` (2D) / `95,6%` (3D), giảm **`-35,1%` spike 3D** & **`-34,4%` jitter** khi có khói mờ. |
| **03/12 10:03** | `14e014b` | Dựng script demo trực quan 4 tầng live video/webcam [`demo_4layer_cctv.py`](file:///d:/LAB/FireGrounder-V3/models/Depth3D_Localizer/demo_4layer_cctv.py) (Radar 3D `X–Z`, elip bất định, lưới sàn, `H_bg` inset). |
| **03/12 14:44** | `f6b4274` | Train zero-leakage & kẹp **Stage-2 Context ROI Verifier (`MobileNetV3-Small` 4-Ch `RGB + M_box`, `4,01 MB`)** → kỷ lục **`F1 = 95,03%`, `FPR = 0,45%` (`2/448`)**, CCTV L4 FPR **`0,18%–0,88%`** (`91/91` unit tests PASS). |

---

## 2. So sánh Toàn diện với các Bài toán & Công trình SOTA Hiện tại (2015–2026)

### 2.1. Tầng 1 — Phát hiện Lửa 2D & Keypoint Gốc Lửa (`FlameFoot BASE`)

**Bối cảnh bài toán hiện tại:** Các bộ phát hiện lửa hiện đại như **YOLOv9** (Wang et al., ECCV 2024) [1], **YOLOv12** (Tian et al., NeurIPS 2025) [2], hay **RT-DETR** (Zhao et al., CVPR 2024) [3] được huấn luyện trên **D-Fire** (de Venâncio et al., NCAA 2022) [16] chỉ xuất **bounding box** (lấy đáy giữa box làm xấp xỉ gốc lửa sẽ lệch `35–42 px` khi ngọn lửa nghiêng/khói che), đồng thời suy giảm mạnh khi chuyển sang cảnh trong nhà có đèn LED/thảm đỏ và nặng `465–2.450 ms/frame` trên CPU biên.

**Đối sánh định lượng trực tiếp trên cùng 541 ảnh indoor thực (`93 Gold Fire + 448 Indoor Negatives`, cùng CPU `15W i3-1005G1`):**

| Mô hình / Công trình | Năm & Nguồn | Giao thức | Params / Size | CPU (ms/f) | Recall@0.5 | FPR@0.5 | **F1@0.5** | BASE MAE / Med (px) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **YOLOv9s** (D-Fire) | ECCV 2024 [1] | Cross-Domain Box | `7,29M` / `15,20 MB` | `1.026,2` | `23,66%` | `0,45%` | `37,61%` | `35,58 / 20,10` |
| **YOLOv12s** (D-Fire) | NeurIPS 2025 [2] | Cross-Domain Box | `9,25M` / `18,91 MB` | `465,6` | `25,81%` | **`0,00%`** | `41,03%` | `41,64 / 22,58` |
| **RT-DETR-L** (D-Fire) | CVPR 2024 [3] | Cross-Domain Box | `32,81M` / `66,22 MB` | `2.449,9` | `53,76%` | `2,46%` | `64,94%` | `39,33 / 14,90` |
| Teacher `YOLO26s-Pose` FP32 | 2026 (Nội bộ) | Same-Domain Pose | `10,19M` / `21,00 MB` | `683,2` | **`97,85%`** | `4,46%` | `89,22%` | **`12,61 / 4,77`** |
| V4 Baseline (`YOLO26n-Pose`) | Tuần trước (11/2026) | Same-Domain Pose | `2,86M` / `12,88 MB` | `366,0` | `90,32%` | `3,79%` | `86,60%` | `15,96 / 7,97` |
| **Ours `V6-3ep M3` (Mixed INT8)** | **12/2026** (CWD-KD [4]) | Edge Pose `768` | **`2,86M` / `6,47 MB`** | `~280` | `95,70%` | `1,79%` | `93,68%` | `16,94 / 6,59` |
| **Ours `V6-12ep M3` (Mixed INT8)** | **12/2026** (CWD-KD [4]) | Edge Pose `768` | **`2,86M` / `6,47 MB`** | `~280` | `93,55%` | `1,12%` | `94,05%` | `15,52 / 7,28` |
| **Ours `V6-Soup α=0.50 M3`** | **12/2026** (Soup [5]) | Unified Edge `768` | **`2,86M` / `6,36 MB`** | `~81,6` *(A2)* | `93,55%` | `1,79%` | `92,55%` | `14,72 / 6,69` |
| **🏆 Ours `V6-Soup M3 + Stage-2`** | **12/2026** (MNV3s [6]) | `@0.28 + GeomMean` | **`6,36 + 4,01 MB`** | **`+1,82 ms/f`** | `92,47%` | **`0,45%` (`2/448`)** | **`95,03%`** | `14,78 / 6,64` |

- **Điểm đóng góp mới so với hiện trạng:** Kết hợp **CWD-KD** [4] + lượng tử hóa hỗn hợp bảo toàn Stem/Head (`M3_StemAndHeadFP32`) + **Weight-Space Model Soup** [5] + **Stage-2 MobileNetV3-Small 4 kênh (`RGB + M_box`, ngữ cảnh `2,5×`)** [6] + **A2 v2 3-tier cascade (`12,25 FPS`)** cho phép mô hình nhẹ bằng **`1/6` RT-DETR-L** đạt F1 cao hơn **`+30,09%`** (`95,03%` vs `64,94%`), sai số gốc lửa chính xác hơn **`2,66×`** (`14,78` vs `39,33 px`), và nhanh hơn **`30×`** theo dòng video thực (`81,6` vs `2.449,9 ms`).

---

### 2.2. Tầng 2 — Hiệu chuẩn Camera CCTV Đơn (Zero-Chessboard Calibration)

**Bối cảnh bài toán hiện tại:** Hiệu chuẩn bàn cờ cổ điển (**Zhang, IEEE TPAMI 2000** [9]) đòi hỏi cầm bảng chuẩn đi quanh phòng (~15–60 phút/camera), không khả thi khi triển khai hàng loạt CCTV sẵn có trên trần. Ngược lại, các mô hình tự hiệu chuẩn 1 ảnh học sâu SOTA như **GeoCalib** (Veicht et al., ECCV 2024) [8] đạt `0,87°` median pitch trên cảnh đường phố/LaMAR, nhưng trên góc gắn CCTV trong nhà chúc nông (`6°–11°`) bị lệch hệ thống `4,05°–5,20°` pitch và `76,4%` tiêu cự — làm bùng nổ sai số 3D lên `>8 m` (do kiểm toán nhạy của chúng tôi chứng minh pitch nhạy gấp **`5–8×`** so với roll/height/FOV).

**Đối sánh trực tiếp trên cùng bộ kiểm định `v3/test`:**

| Phương pháp Hiệu chuẩn Tầng 2 | Năm & Nguồn | Yêu cầu tại hiện trường | Pitch MAE | Roll MAE | Lỗi tiêu cự $f_x$ | **3D All MAE** | `≤ 1,0 m` | Thời gian |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Bàn cờ + CAD (Exact Calib) | TPAMI 2000 [9] | Bàn cờ + đo thủ công (~15–60 phút) | `0,000°` | `0,000°` | `0,00%` | `0,231 m` | `97,8%` | ~15–60 phút |
| **GeoCalib (1-Shot, Blind $K$)** | **ECCV 2024 [8]** | 1 ảnh RGB + đo `h` (~6 s) | `4,05°` | `0,45°` | `76,4%` | `8,442 m` | `4,4%` | `~6.000 ms` |
| **GeoCalib (1-Shot, +FOV Prior)** | **ECCV 2024 [8]** | 1 ảnh RGB + FOV + `h` (~6 s) | `5,20°` | `0,47°` | `0,00%` | `9,644 m` | `17,6%` | `~6.000 ms` |
| **🏆 Ours: 2-Point Field (Datasheet $K$)** | **12/2026** | Click 2 điểm sàn (`±2 px`) + thước dây (`±3 cm`) | **`0,204°`** | **`0,423°`** | `0,00%` | **`0,280 m`** | **`95,7%`** | **`< 5 ms`** (~30s lắp) |
| **🏆 Ours: 2-Point Field (Blind-FOV)** | **12/2026** | Click 2 điểm sàn + thước dây (**0 cần $K$**) | **`0,253°`** | **`0,428°`** | **`1,15%`** | **`0,298 m`** | **`94,8%`** | **`< 5 ms`** (~30s lắp) |

- **Điểm đóng góp mới:** Rút thời gian triển khai từ 15–60 phút xuống **~30 giây**, không cần bàn cờ lẫn thông số ống kính, mà độ chính xác 3D sát nút Exact Calib (`0,280–0,298 m` vs `0,231 m`) và chính xác gấp **`30×` GeoCalib (ECCV 2024)**.

---

### 2.3. Tầng 3 — Định vị Tọa độ 3D Đám cháy (Mesh-Free vs RGB-D / LiDAR / Monocular Depth / CAD Mesh)

**Bối cảnh bài toán hiện tại (2023–2026):**
- **Cảm biến chủ động RGB-D & Camera–LiDAR:** Nghiên cứu so sánh thực nghiệm mới nhất của **Kim (JMSE, 10/2026)** [11] trong buồng máy tàu biển chứng minh: cảm biến **RGB-D** đạt `7,5–14,0 cm` ở `2 m`, giảm còn `42,2–51,8 cm` ở `5 m` và **mất tọa độ hoàn toàn khi `> 6 m`**; còn **Camera–LiDAR** giữ độ sẵn sàng `>97%` tới `11–12 m` nhưng chịu sai số trung vị **`1,119–1,811 m`** (lệch dương `+0,857–1,586 m` do tia laser xuyên qua ngọn lửa bán trong suốt trúng tường phía sau).
- **Ước lượng độ sâu đơn ảnh (Monocular Depth):** Hướng dùng camera đơn + bản đồ độ sâu (**Kobeissi & Boulos, IEEE IMCET 12/2023** [12]) hay mô hình nền tảng SOTA **Depth Anything V2 Metric-Indoor** (**Yang et al., NeurIPS 2024** [10]) gặp hiện tượng trôi tỷ lệ mét (scale drift) trong phòng kín và quá nặng cho CPU biên (`3.142,5 ms/frame`).
- **3D Room-Mesh / BIM Ray Casting (nhánh tuần trước 19/11):** Đạt chính xác cao (`0,146–0,304 m`) nhưng bắt buộc quét 3D CAD từng phòng và căn khớp 6-DoF.

**Đối sánh định lượng toàn diện (phần trên đo trực tiếp cùng `v3/test`; phần dưới trích dẫn số liệu công bố 2023–2026):**

| Phương pháp Định vị 3D | Năm & Nguồn | Phần cứng / Đầu vào | All MAE / Med (m) | Floor / Elev MAE (m) | `≤ 0,5 m` / `≤ 1,0 m` | Tốc độ L3–4 CPU |
|---|---|---|---:|---:|---:|---:|
| **Depth Anything V2 Metric-Indoor** | **NeurIPS 2024 [10]** | 1 RGB CCTV + $K$ | `7,493 / 6,750` | `7,135 / 8,313` | `0,0%` / `0,0%` | `3.142,5 ms` |
| Direct `p_fire` Centroid ($Z=0$) | Baseline phổ biến | 1 RGB CCTV + $h,\text{tilt},K$ | `6,389 / 2,918` | `2,941 / 15,440` | `0,0%` / `8,0%` | `3,00 ms` |
| Floor-Only IPM / Homography | Cổ điển | 1 RGB CCTV + $h,\text{tilt},K$ | `2,501 / 0,390` | `0,341 / 8,171` | `60,9%` / `71,3%` | `0,16 ms` |
| **Ours 4L — `V6-Soup α=0.50 M3` + 32-D BgSub** | **12/2026** (SVM [13] + DSNT [7]) | **1 RGB CCTV (0 CAD Mesh)** | **`0,182–0,184` / `0,092`** | `0,098` / `0,370` (**`Med 0,109`**) | **`93,4%`** / `95,6%` | **`< 0,10 ms`** *(+3ms DSNT)* |
| **🏆 Ours 4L — `V6-3ep M3` + 32-D BgSub** | **12/2026** | **1 RGB CCTV (0 CAD Mesh)** | **`0,165` / `0,092`** | **`0,088` / `0,341`** | **`95,7%`** / **`96,7%`** | **`< 0,10 ms`** |
| **🏆 Ours Cross-Room (6 phòng lạ hoàn toàn)** | **12/2026** | 1 RGB CCTV, đồ cao `0,49–2,18 m` | **`0,642`** *(zero-shot `v3`: **`0,229`**)* | **`0,330` / `0,868`** (`-3,0×` Elev) | `90,1%` (`v3`) / **`82,7%`** (XR-6) | **`< 0,10 ms`** |
| **🏆 Ours 1-Shot `H_bg` Prior + Hybrid** | **12/2026** (DAv2/DepthART [10,14]) | Setup 1 ảnh trống `1,5s` (`241–460 KB`) | **S1 `0,308` / S3 `0,533`** | CCTV thật: sàn `0–0,14m`, bàn `0,52m` | Cắt **`60,5×`** trôi depth | **`0,021–0,028 ms`** (`54k–116k×`) |
| *Oracle Room-Mesh RayCast (+Bridge)* | *Cận trên (Tuần trước 19/11)* | *1 RGB + Full 3D CAD Mesh + Pose* | *`0,146 / 0,098`* | *`0,144 / 0,149`* | *`95,5%` / `98,9%`* | *`4,93 ms`* |
| *Tham khảo ngoài: RGB-D (C1/C2)* | ***Kim, JMSE 10/2026 [11]*** | *Camera RGB-D chuyên dụng* | *`0,075–0,518` (2–5m); **hỏng >6 m*** | — | *Giới hạn tầm `<6 m`* | *Cần phần cứng RGB-D* |
| *Tham khảo ngoài: Camera–LiDAR (L1–L3)* | ***Kim, JMSE 10/2026 [11]*** | *RGB + LiDAR 3D đồng bộ* | *Med **`1,119–1,811 m`** (lệch `+0,86–1,59m`)* | *Tia laser xuyên qua lửa* | *Sẵn sàng `>97%` tới 12 m* | *Cần LiDAR đắt tiền* |

---

### 2.4. Tầng 4 — Kháng Báo giả Thời gian & Tổng quát Video CCTV Thực

**Bối cảnh bài toán hiện tại:** Trên bài toán giám sát video cố định, hệ đa chuyên gia cổ điển trên MIVIA (**Foggia et al., IEEE T-CSVT 2015** [15]) chịu `6,67–11,67%` FPR; các hệ thống học sâu kết hợp duy trì thời gian (**de Venâncio et al., NCAA 2022–2023** [16, 17]) cắt được ~`60%` báo giả nhưng vẫn cần nhiều frame chờ và chưa xử lý triệt để các nguồn sáng tĩnh nhấp nháy nhiễu cảm biến ở camera biên.

| Hệ thống / Cấu hình Video CCTV | Năm & Nguồn | Tập kiểm chứng | Event Recall | Raw L1 FPR → **Confirmed FPR** | Ghi chú nổi bật |
|---|---|---|---:|---:|---|
| Multi-Expert Color+Shape+Motion | IEEE T-CSVT 2015 [15] | MIVIA (31 videos) | `~93%` | `6,67% – 11,67%` FPR | Nhạy đèn xe/ánh sáng đỏ |
| CNN + Temporal Persistence (TPT) | NCAA 2023 [17] | D-Fire / Video giám sát | Cao | Giảm `~60%` FPR so với single-frame | Yêu cầu cửa sổ trượt nhiều frame |
| **Ours `V6-12ep M3 + A2v1 (512→768)`** | **12/2026** | **12 CCTV Unseen (`0% overlap`)** | `40,0% (2/5)` | `1,23%` → **`0,00%` (`0/567`, 0 ep!)** | **`4,41 FPS`** CPU, tuyệt đối sạch |
| **🏆 Ours `V6-Soup α=0.50 M3 + Stage-2` (`@0.28 GeomMean`)** | **12/2026** | **12 CCTV Unseen (`0% overlap`)** | **`60,0% (3/5)`** | `2,12%` → **`0,88%` (`5/567`, 1 ep)** | **`0` FP bếp gas**, đồng bộ với kỷ lục 2D `95,03%` F1 |
| **🏆 Ours `V6-Soup α=0.50 M3 + Stage-2` (`@0.50 Gate`)** | **12/2026** | **12 CCTV Unseen (`0% overlap`)** | **`60,0% (3/5)`** | `0,53%` → **`0,18%` (`1/567`, 1 ep)** | Cắt **`-83,3%`** báo giả L4 (`newsmoke2`: `5 → 1`) |
| **Ours `V6-3ep M3 + A2v2 (384→768)`** | **12/2026** | **12 CCTV Unseen (`0% overlap`)** | **`80,0% (4/5)`** | `8,11%` → `5,47%` | Bắt cả `fire1` flashover & `fire4` nhỏ xa |
| **Ours `I_bg` Foreground Gate + L4 Flicker** | **12/2026** | 448 phòng thực + Stress ±25% sáng | `100%` Gold (`87/87`) | **Frame-1 static FPR = `0,00%`** (`8/8`, `13/13`) | `0` frame trễ, `0/238` veto lửa thực, `11/11` IR-safe |

---

### 2.5. Đối chiếu chuyên sâu với các Công trình Mới nhất 2025–2026

Để tránh chỉ so sánh với các mốc cũ (2015–2024), bảng dưới tổng hợp vị trí của **FireGrounder-4L** trước **8 công trình tiêu biểu nhất vừa công bố trong giai đoạn 2025–10/2026** (chú ý phân biệt rõ: *số liệu báo cáo trong bài gốc trên tập riêng của tác giả* vs *benchmark trực tiếp trên cùng phần cứng của chúng ta*):

| Tầng | Công trình mới (2025–2026) | Thời gian & Hội nghị / Tạp chí | Hướng tiếp cận & Chỉ số công bố | Hạn chế còn mở so với bài toán CCTV 3D thực tế | **Cách FireGrounder-4L giải quyết (12/2026)** |
|---|---|---|---|---|---|
| **Tầng 1** | **YOLOF-MLD** (Wu et al.) | **10/2026** · arXiv:2610.39408 [18] | Chưng cất đa tầng (MLD) trực tiếp trên **YOLO26n** + cổ SiSo cho CPU (Raspberry Pi 5): `-35,7%` params, `+62,3%` FPS trên D-Fire/AFS | Chỉ xuất **2D bbox** (không có gốc lửa `FlameFoot`), chưa có bộ kiểm chứng ngữ cảnh Stage-2 và không định vị 3D | Giữ trọn `YOLO26n-Pose` có **keypoint `FlameFoot`** + `M3` Mixed-INT8 (`6,36 MB`) + Model Soup + Stage-2 4-ch (`F1 95,03%`, `FPR 0,45%`) |
| **Tầng 1** | **CDU-YOLO** | **09/2026** · MDPI *Fire* [19] | YOLOv8n + `DySample` + `UniRepLKNet` + lớp nhiễu `"others"` cho nhà cao tầng: `94,9%` mAP@0.5, `55 FPS` RTX 3080 / `92 FPS` Jetson Orin NX | Phụ thuộc **GPU/Jetson TensorRT**, chỉ dừng ở 2D box, không có định vị 3D mét | Chạy **100% CPU `15W`** (`12,25–20,96 FPS` qua A2 v2), đạt `95,03%` F1 trên indoor thực & xuất tọa độ 3D mét |
| **Tầng 1** | **YOLO-FireAD** (Duan et al.) | **05–08/2025** · **ICIC 2025** [20] | Khối AIR (Attention-guided Inverted Residual) + Dual-Pool bảo toàn lửa nhỏ | Chỉ 2D đơn khung hình, chưa có lọc thời gian, chưa chống báo giả Frame-1 hay 3D | Kết hợp `I_bg` Frame-1 Gate (`0,00%` static FP) + Stage-2 Verifier + Layer 4 Flicker |
| **Tầng 2** | **AnyCalib** (Tirado-Garín & Civera) | **10/2025** · **ICCV 2025** [21] | Hiệu chuẩn **nội tham ($K$, méo ống kính)** bất chấp mô hình camera từ 1 ảnh qua hồi quy tia trên đa tạp | **Chỉ giải nội tham**, không hồi phục **góc chúc (pitch) & độ cao $h$ so với mặt sàn** — nút cổ chai nhạy gấp `5–8×` | **2-Point Field Calibration** giải đồng thời `(pitch, roll, fx)` với pitch **`0,20–0,25°`**, focal **`1,15%`** → **`0,280–0,298 m` 3D** trong 30 giây |
| **Tầng 3** | **Depth Pro** (Bochkovskii, Koltun et al., Apple) | **04/2025** · **ICLR 2025 Highlight** [22] | Zero-shot metric depth + tiêu cự siêu nét (`~0,3s` trên GPU cho 2,25 MP) | Backbone ViT rất nặng (`~950M`), **không chạy được theo từng frame trên CPU biên**; vẫn dễ nhiễu trên ngọn lửa phát sáng bán trong suốt | Triết lý **Install-Once `H_bg` Prior**: gọi depth foundation **đúng 1 lần lúc lắp** rồi truy vấn **`0,021–0,028 ms`** CPU + `32-D BgSub Metrology` (`0,165–0,184 m`) |
| **Tầng 3** | **UniDepthV2** (Piccinelli et al., ETH Zürich) & **MoGe** (Wang et al., MSRA) | **2025** · arXiv 2025 [23] & **CVPR 2025 Oral** [24] | Dự đoán point-map 3D / độ sâu mét tổng quát + bất định (`UniDepthV2`) | Đòi hỏi GPU để chạy thực thời; `MoGe` chỉ bất biến affine (cần neo tỷ lệ mét ngoài); nhạy với vùng lửa bão hòa trắng | Neo trực tiếp mặt sàn vật lý $(h, \mathbf{n}_{\text{cam}})$ + **DSNT $\Sigma_{2D} \to J \Sigma_{2D} J^\top$** cho bất định 3D hiệu chuẩn (`Cov95 = 95,6%`) chạy `< 3 ms` CPU |
| **Tầng 3** | **RGB-D vs Camera–LiDAR 3D Fire** (Kim) | **10/2026** · MDPI *JMSE* [11] | So sánh thực nghiệm định vị nguồn cháy 3D buồng máy tàu biển: RGB-D `7,5–51,8 cm` (`2–5 m`), Camera–LiDAR sẵn sàng `>97%` tới `12 m` | RGB-D **hỏng hoàn toàn `>6 m`**; LiDAR sai số trung vị **`1,119–1,811 m`** (lệch `+0,86–1,59 m` do tia laser xuyên qua lửa), chi phí cảm biến cao | **Chỉ 1 camera CCTV RGB sẵn có**, không lỗi xuyên lửa, đạt **`0,165–0,184 m`** (`v3`) và **`0,642 m`** (6 phòng lạ hoàn toàn) |
| **Tầng 4** | **NexFire Pro** | **2026** · MDPI *Fire* [25] | Pipeline 5 bước (`YOLO11s` + CLAHE + **MOG2** + vẽ tay ROI loại trừ + hysteresis): **`F1 = 0,70` (`mAP@0.5 = 0,65`)** trên tập tách nguồn, `10–20 FPS` desktop | Cần **vẽ tay vùng ROI loại trừ** theo từng camera, F1 còn khiêm tốn (`0,70`), không có định vị 3D hay bất định | **Tự động hoàn toàn** qua `I_bg` Gate (`100%` chặn FP tĩnh Frame-1 dưới ±25% sáng, không vẽ tay ROI), `F1 = 95,03%`, L4 FPR **`0,18–0,88%`**, kèm đầy đủ 3D + Radar |

---

## 3. Chốt Cấu hình Tốt nhất Hiện tại & Giới hạn Trung thực

### Cấu hình Production Mặc định đề xuất (FireGrounder-4L v1.0)
1. **Tầng 1:** `V6-Soup (α=0.50) M3` (`6,36 MB`) + A2 v2 Fast-Scan `384px` (`5,18 MB`) + `I_bg` Foreground Gate (`0,49 ms/det`) + `Stage-2 MNV3-Small 4-Ch` (`4,01 MB`, `mode="geom_mean", fused_thr=0.45`, `+1,65–1,82 ms/f` amortized) + `v6_dsnt_refiner.onnx` (`1,41 MB`).
2. **Tầng 2:** `CameraCalibrationProfile.from_two_floor_points` (2 điểm sàn + thước dây, `30s`, không bàn cờ).
3. **Tầng 3:** `CCTVDirectLiftingHead` (`32-D BgSub Metrology + IV-Fusion`) + tùy chọn 1-Shot `StaticRoomElevationPrior` (`H_bg`, `0,025 ms`) cho phòng bừa bộn nhiều nội thất mảnh + giải tích `J Σ_2D J^T`.
4. **Tầng 4:** `Layer4TemporalEngine` (Adaptive Coasting + Fixed-Anchor Noise-Calibrated Flicker Gate + Uncertainty-Weighted EMA + Dual-Branch `p_fire`).

### 4 Giới hạn Trung thực cần ghi nhận (Không tô hồng)
1. **Bão hòa cảm biến trắng (White-Clipping):** Ở 2 clip cháy nổ ngoài trời/flashover cực mạnh (`fire1.mp4` trên `V6-Soup`, `fire and smoke.mp4`), cảm biến CCTV cháy sáng trắng xóa làm mất hoàn toàn sắc độ & kết cấu lửa.
2. **Lửa có kiểm soát (`nofire2.mp4` bếp gas có nồi) trên nhánh nhạy `V6-3ep`:** Do tập huấn luyện zero-leakage `dataset_fire_pose_run4` chưa có ảnh negative gắn nhãn *"lửa bếp gas/nến có kiểm soát"*, Stage-2 mới giảm được `60%` số đợt báo giả (`10 → 4 ep`) chứ chưa triệt `nofire2` xuống `<1%` trên `V6-3ep` (riêng `V6-Soup` đã đạt **`0` FP** trên `nofire2`).
3. **Che khuất đồ đạc tiền cảnh ở phép đo dưới chân 2D:** Khi bàn phía trước che đáy tủ phía sau (`scene_00236`), đặc trưng 1 cột dọc 2D đánh giá thấp độ cao nâng; cần bật 1-Shot `StaticRoomElevationPrior` (`H_bg`) để khắc phục triệt để.
4. **Chưa đo Ground Truth 3D trong phòng vật lý thật:** Toàn bộ 2D, lọc báo giả, `H_bg` phòng bếp/sân và 12 video là dữ liệu thực 100%, nhưng sai số mét 3D hiện mới đo trên bộ tổng hợp đa phòng (`v3` & 30-layout). Cần thí nghiệm đo thực địa với AprilTag/thước laser để chốt bài báo.

---

## 4. Danh mục Tài liệu Tham khảo (Citations)

1. **[1] C.-Y. Wang, I.-H. Yeh, and H.-Y. M. Liao**, *"YOLOv9: Learning What You Want to Learn Using Programmable Gradient Information,"* Proc. European Conference on Computer Vision (**ECCV**), 2024.
2. **[2] Y. Tian, Q. Ye, and D. Doermann**, *"YOLOv12: Attention-Centric Real-Time Object Detectors,"* Advances in Neural Information Processing Systems (**NeurIPS**), 2025 (arXiv:2502.12524).
3. **[3] Y. Zhao, W. Lv, S. Xu, J. Wei, G. Wang, Q. Dang, Y. Liu, and J. Chen**, *"DETRs Beat YOLOs on Real-time Object Detection (RT-DETR),"* Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (**CVPR**), 2024.
4. **[4] C. Shu, Y. Liu, J. Gao, Z. Yan, and C. Shen**, *"Channel-Wise Knowledge Distillation for Dense Prediction,"* Proc. IEEE/CVF International Conference on Computer Vision (**ICCV**), 2021.
5. **[5] M. Wortsman, G. Ilharco, S. Y. Gadre, R. Roelofs, R. Gontijo-Lopes, A. S. Morcos, H. Namkoong, A. Farhadi, Y. Carmon, S. Kornblith, and L. Schmidt**, *"Model Soups: Averaging Weights of Multiple Fine-Tuned Models Improves Accuracy without Increasing Inference Time,"* Proc. International Conference on Machine Learning (**ICML**), 2022.
6. **[6] A. Howard, M. Sandler, G. Chu, L.-C. Chen, B. Chen, M. Tan, W. Wang, Y. Zhu, R. Pang, V. Vasudevan, Q. V. Le, and H. Adam**, *"Searching for MobileNetV3,"* Proc. IEEE/CVF International Conference on Computer Vision (**ICCV**), 2019.
7. **[7] A. Nibali, Z. He, S. Morgan, and L. Prendergast**, *"Numerical Coordinate Regression with Convolutional Neural Networks (DSNT),"* arXiv preprint arXiv:1801.07372, Jan. 2018.
8. **[8] A. Veicht, P.-E. Sarlin, P. Lindenberger, and M. Pollefeys**, *"GeoCalib: Learning Single-image Calibration with Geometric Optimization,"* Proc. European Conference on Computer Vision (**ECCV**), 2024.
9. **[9] Z. Zhang**, *"A Flexible New Technique for Camera Calibration,"* IEEE Transactions on Pattern Analysis and Machine Intelligence (**TPAMI**), vol. 22, no. 11, pp. 1330–1334, Nov. 2000.
10. **[10] L. Yang, B. Kang, Z. Huang, Z. Zhao, X. Xu, J. Feng, and H. Zhao**, *"Depth Anything V2,"* Advances in Neural Information Processing Systems (**NeurIPS**), 2024.
11. **[11] S.-D. Kim**, *"Comparative Evaluation of 3D Fire-Source Localization Technologies for Ship Engine Room Applications,"* Journal of Marine Science and Engineering (**JMSE**), MDPI, Oct. 2026.
12. **[12] A. Kobeissi and M. Boulos**, *"Innovative Single-Camera Depth Mapping for Enhanced Indoor Fire Detection and Localization,"* Proc. IEEE 4th International Multidisciplinary Conference on Engineering Technology (**IMCET**), Dec. 2023.
13. **[13] A. Criminisi, I. Reid, and A. Zisserman**, *"Single View Metrology,"* International Journal of Computer Vision (**IJCV**), vol. 40, no. 2, pp. 123–148, 2000.
14. **[14] DepthART Team**, *"DepthART: Scaling Foundation Monocular Depth to Tiny Models (MobileNetV4-S),"* Technical Report / Open-Source Release, 2025–2026.
15. **[15] P. Foggia, A. Saggese, and M. Vento**, *"Real-Time Fire Detection for Video-Surveillance Applications Using a Combination of Experts Based on Color, Shape, and Motion,"* IEEE Transactions on Circuits and Systems for Video Technology (**T-CSVT**), vol. 25, no. 9, pp. 1545–1556, Sept. 2015 (MIVIA Fire Detection Dataset).
16. **[16] P. V. A. B. de Venâncio, A. C. Lisboa, and A. V. Barbosa**, *"An Automatic Fire Detection System Based on Deep Convolutional Neural Networks for Low-Power, Resource-Constrained Devices,"* Neural Computing and Applications (**NCAA**), 2022 (D-Fire Dataset).
17. **[17] P. V. A. B. de Venâncio, R. J. Campos, T. M. Rezende, A. C. Lisboa, and A. V. Barbosa**, *"A Hybrid Method for Fire Detection Based on Spatial and Temporal Patterns,"* Neural Computing and Applications (**NCAA**), 2023 (Temporal Persistence Technique).
18. **[18] X. Wu, L. Zheng, Z. Liu, and Y. Zheng**, *"YOLOF-MLD: A Multi-Level Distillation Framework for Efficient Object Detection,"* arXiv preprint arXiv:2610.39408, Oct. 2026 (YOLO26n CPU edge fire distillation on D-Fire/AFS).
19. **[19] CDU-YOLO Authors**, *"CDU-YOLO: A Scene-Aware Real-Time Smoke and Flame Detection Framework for High-Rise Building Fire Safety,"* MDPI *Fire*, Sept. 2026.
20. **[20] Z. Duan et al.**, *"YOLO-FireAD: Efficient Fire Detection via Attention-Guided Inverted Residual Learning and Dual-Pooling Feature Preservation,"* Proc. International Conference on Intelligent Computing (**ICIC**), 2025 (arXiv:2505.20884, May 2025).
21. **[21] J. Tirado-Garín and J. Civera**, *"AnyCalib: On-Manifold Learning for Model-Agnostic Single-View Camera Calibration,"* Proc. IEEE/CVF International Conference on Computer Vision (**ICCV**), Oct. 2025.
22. **[22] A. Bochkovskii, A. Delaunoy, H. Germain, M. Santos, Y. Zhou, S. R. Richter, and V. Koltun**, *"Depth Pro: Sharp Monocular Metric Depth in Less Than a Second,"* Proc. International Conference on Learning Representations (**ICLR**, Highlight), 2025.
23. **[23] L. Piccinelli, C. Sakaridis, Y.-H. Yang, M. Segu, S. Li, W. Abbeloos, and L. Van Gool**, *"UniDepthV2: Universal Monocular Metric Depth Estimation Made Simpler,"* arXiv preprint, 2025.
24. **[24] R. Wang, S. Xu, C. Dai, J. Xiang, Y. Deng, X. Tong, and J. Yang**, *"MoGe: Unlocking Accurate Monocular Geometry Estimation for Open-Domain Images with Optimal Training Supervision,"* Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (**CVPR**, Oral), June 2025.
25. **[25] NexFire Pro Authors**, *"NexFire Pro: A Failure-Mode-Driven Multi-Stage Real-Time Fire and Smoke Surveillance Pipeline,"* MDPI *Fire*, 2026.

---

## 5. Định hướng Tuần tới (04/12 – 11/12/2026)

1. **Thực nghiệm phòng vật lý thật (Real-Room 3D Ground Truth):** Gắn 1 camera CCTV/webcam thật, hiệu chuẩn nhanh 30 giây bằng `2-Point Field Calibration` + chụp `I_bg` (`H_bg` Prior), đặt nguồn nhiệt/lửa an toàn hoặc marker chuẩn ở 8–12 vị trí (sàn + bàn) đo bằng thước laser để bổ sung **Bảng 14 (Real Physical Room 3D Validation)** vào bài báo.
2. **Bổ sung Hard-Negative lửa có kiểm soát cho Stage-2:** Gom ~200–300 ảnh bếp gas có nồi, nến, bật lửa để fine-tune lại `stage2_roi_verifier_mnv3s.onnx` (~10 phút CPU), mục tiêu đưa cả nhánh `V6-3ep M3` đạt đồng thời **`80%` Event Recall** và **`< 1%` L4 FPR**.
3. **Hoàn thiện đóng gói bài báo (LaTeX / IEEE T-CSVT hoặc Fire Safety Journal):** Chuyển [`PAPER_DRAFT_FIREGROUNDER_4LAYER.md`](file:///d:/LAB/FireGrounder-V3/docs/PAPER_DRAFT_FIREGROUNDER_4LAYER.md) sang mẫu LaTeX IEEE, đồng bộ đủ 17 trích dẫn BibTeX và hình vẽ 300-DPI.

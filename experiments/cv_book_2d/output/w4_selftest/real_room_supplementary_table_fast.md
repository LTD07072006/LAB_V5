# Bảng phụ kiểm chứng hình học phòng thật (Bước 4)

## 1. Hiệu chuẩn nội tại & ngoại hướng từ mặt sàn (0 bàn cờ, 0 dây dọi)

| Phương pháp | Vị trí camera `C_w` (m) | Pitch (°) | Roll (°) | Reproj RMSE (px) | 3D Calib RMSE (m) |
|---|---:|---:|---:|---:|---:|
| Tự hiệu chuẩn sàn PnP (0 bàn cờ, 0 dây dọi) | `(0.307, -0.179, 2.429)` | 21.82 | -2.64 | 0.38 | 0.0047 |

- Nội tại tự khôi phục từ góc gạch sàn: `f = 916.8 px` (`FOV_h = 69.8°`), `k1 = -0.2207`, `(cx, cy) = (640.0, 360.0)`.

## 2. Bảng phụ từng dấu kiểm thử (chiếu với độ cao đo `z_đo` vs chiếu sàn `Z=0`)

| Dấu | Mặt đỡ | `z_đo` (m) | Toạ độ đo bằng thước (m) | Tính PnP tự hiệu chuẩn (m) | Sai số PnP (m) | Chiếu sàn `Z=0` (m) | Sai số `Z=0` (m) |
|---|---|---:|---|---|---:|---|---:|
| `T1` | Sàn (floor) | 0.00 | `(-0.350, 3.750, 0.000)` | `(-0.353, 3.746, 0.000)` | 0.0051 | `(-0.353, 3.746, 0.000)` | 0.0051 |
| `T2` | Sàn (floor) | 0.00 | `(0.850, 4.300, 0.000)` | `(0.852, 4.289, 0.000)` | 0.0111 | `(0.852, 4.289, 0.000)` | 0.0111 |
| `T3` | Sàn (floor) | 0.00 | `(0.150, 5.900, 0.000)` | `(0.159, 5.912, 0.000)` | 0.0152 | `(0.159, 5.912, 0.000)` | 0.0152 |
| `T4` | Bàn (elevated) | 0.75 | `(-0.550, 4.100, 0.750)` | `(-0.545, 4.091, 0.750)` | 0.0108 | `(-0.925, 5.998, 0.000)` | 2.0752 |
| `T5` | Kệ (elevated) | 0.90 | `(1.050, 4.800, 0.900)` | `(1.063, 4.814, 0.900)` | 0.0187 | `(1.508, 7.753, 0.000)` | 3.1209 |
| `T6` | Tủ (elevated) | 1.35 | `(0.250, 5.500, 1.350)` | `(0.248, 5.558, 1.350)` | 0.0583 | `(0.175, 12.739, 0.000)` | 7.3643 |

## 3. Tổng hợp sai số theo nhóm (cùng tập giao chung `N_common`)

| Nhóm dấu | Cách tính | Định vị được / Tổng | Độ phủ (%) | MAE (m) | Median (m) | P95 (m) | Max (m) |
|---|---|---:|---:|---:|---:|---:|---:|
| Sàn (`N_common=3/3`) | Chiếu mặt đỡ (tự hiệu chuẩn sàn PnP) | 3/3 | 100.0 | 0.0105 | 0.0111 | 0.0148 | 0.0152 |
| Sàn (`N_common=3/3`) | Chiếu sàn `Z=0` (đối chứng) | 3/3 | 100.0 | 0.0105 | 0.0111 | 0.0148 | 0.0152 |
| Bàn/kệ (`N_common=3/3`) | Chiếu mặt đỡ (tự hiệu chuẩn sàn PnP) | 3/3 | 100.0 | 0.0293 | 0.0187 | 0.0543 | 0.0583 |
| Bàn/kệ (`N_common=3/3`) | Chiếu sàn `Z=0` (đối chứng) | 3/3 | 100.0 | 4.1868 | 3.1209 | 6.9400 | 7.3643 |
| Tất cả (`N_common=6/6`) | Chiếu mặt đỡ (tự hiệu chuẩn sàn PnP) | 6/6 | 100.0 | 0.0199 | 0.0131 | 0.0484 | 0.0583 |
| Tất cả (`N_common=6/6`) | Chiếu sàn `Z=0` (đối chứng) | 6/6 | 100.0 | 2.0986 | 1.0452 | 6.3035 | 7.3643 |

## 4. Ảnh hưởng của khử méo ống kính (`cv2.undistort` vs ảnh méo gốc)

| Cấu hình ảnh | Phương pháp | MAE toàn bộ (m) | MAE Sàn (m) | MAE Bàn/kệ (m) | Max (m) |
|---|---|---:|---:|---:|---:|
| Có `cv2.undistort` | Tự hiệu chuẩn sàn PnP | 0.0199 | 0.0105 | 0.0293 | 0.0583 |
| Không khử méo (raw) | Tự hiệu chuẩn sàn PnP | 0.1729 | 0.0832 | 0.2625 | 0.3745 |

## 5. Định vị 3D tự động không cần z_đo bằng 1-Shot H_bg & Ellipsoid Conformal 3D (95%)

### 5a. Tổng hợp theo backend H_bg

| Backend | Align mode | Inlier sàn (%) | MAE 3D Tất cả (m) | MAE 3D Sàn (m) | MAE 3D Bàn/kệ (m) | MAE `H_bg` (m) | Acc phân lớp (%) | Phủ Conformal (%) | Thể tích TB (m³) | Thời gian 1-shot (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `moge2_synth` | `scaleshift3d_pointmap` | 97.9 | 0.0282 | 0.0105 | 0.0459 | 0.0010 | 100.0 | 100.0 | 0.1569 | 0.05 |
| `depthart_synth` | `affine2` | 86.1 | 0.1507 | 0.2524 | 0.0490 | 0.0482 | 83.3 | 100.0 | 0.1983 | 0.05 |

### 5b. Chi tiết từng dấu — `moge2_synth`

| Dấu | Nhóm | `z_đo` (m) | `H_bg` (m) | `|ΔH_bg|` (m) | Nguồn Branch 1A | Sai số 3D (m) | Nhóm Conformal | Trong Ellipsoid? | Thể tích (m³) |
|---|---|---:|---:|---:|---|---:|---|---:|---:|
| `T1` | floor | 0.00 | 0.000 | 0.000 | `floor_geom` | 0.0051 | `floor` | Có | 0.0002 |
| `T2` | floor | 0.00 | 0.000 | 0.000 | `floor_geom` | 0.0111 | `floor` | Có | 0.0002 |
| `T3` | floor | 0.00 | 0.000 | 0.000 | `floor_geom` | 0.0152 | `floor` | Có | 0.0003 |
| `T4` | elevated | 0.75 | 0.749 | 0.001 | `elev_static_prior` | 0.0080 | `elev_fused` | Có | 0.1566 |
| `T5` | elevated | 0.90 | 0.898 | 0.002 | `elev_static_prior` | 0.0393 | `elev_fused` | Có | 0.2036 |
| `T6` | elevated | 1.35 | 1.347 | 0.003 | `elev_static_prior` | 0.0904 | `elev_fused` | Có | 0.5804 |

### 5b. Chi tiết từng dấu — `depthart_synth`

| Dấu | Nhóm | `z_đo` (m) | `H_bg` (m) | `|ΔH_bg|` (m) | Nguồn Branch 1A | Sai số 3D (m) | Nhóm Conformal | Trong Ellipsoid? | Thể tích (m³) |
|---|---|---:|---:|---:|---|---:|---|---:|---:|
| `T1` | floor | 0.00 | 0.000 | 0.000 | `floor_geom` | 0.0051 | `floor` | Có | 0.0002 |
| `T2` | floor | 0.00 | 0.000 | 0.000 | `floor_geom` | 0.0111 | `floor` | Có | 0.0002 |
| `T3` | floor | 0.00 | 0.281 | 0.281 | `elev_static_prior` | 0.7409 | `elev_fused` | Có | 0.0798 |
| `T4` | elevated | 0.75 | 0.748 | 0.002 | `elev_static_prior` | 0.0086 | `elev_fused` | Có | 0.1951 |
| `T5` | elevated | 0.90 | 0.895 | 0.005 | `elev_static_prior` | 0.0509 | `elev_fused` | Có | 0.2624 |
| `T6` | elevated | 1.35 | 1.349 | 0.001 | `elev_static_prior` | 0.0875 | `elev_fused` | Có | 0.6518 |

- *Độ bất định hiệu chuẩn (`calib_cov` 3×3)*: `moge2_synth`: σ_pitch=0.118°, σ_roll=0.151°, σ_h=0.0120 m, conformal=`mondrian_conformal_3d_v2.json`; `depthart_synth`: σ_pitch=0.118°, σ_roll=0.151°, σ_h=0.0120 m, conformal=`mondrian_conformal_3d_v2.json`.

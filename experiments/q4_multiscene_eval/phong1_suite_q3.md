# Real-Room Multi-Scene Evaluation Report (`q3_default`)

- **Manifest:** `D:\LAB\FireGrounder-V3\experiments\q4_multiscene_eval\phong1_manifest.json`
- **Scenes evaluated:** `1`
- **Elapsed:** `315.68 s`

## Table 1 — Camera Calibration
| Scene | Mode | `h_cam (m)` | `|dh| (cm)` | `pitch (°)` | `reproj_rmse (px)` | `floor_mae (cm)` | `floor_max (cm)` |
|---|---|---:|---:|---:|---:|---:|---:|
| `phong1_imou_1080p` | `floor_tiles` | 1.9296 | 2.46 | 44.4 | 0.853 | 0.159 | 0.235 |

## Table 2 — 2D Detection & Edge CPU Efficiency
| Scene | Preset | `recall (%)` | `alert_rate (%)` | `idle_fp / total` | `med_base_px_err` | `active_cpu_fps` | `idle_cpu_fps` |
|---|---|---:|---:|---:|---:|---:|---:|
| `phong1_imou_1080p` | `q3_default` | 28.5% | 26.8% | 0 / 1014 | 10.72 px | 8.1 | 14.5 |

## Table 3 — 3D Full 4-Layer Localization & Conformal Coverage
| Scene | Prior | `alert_rate (%)` | `mae_3d (cm)` | `med_3d (cm)` | `p95_3d (cm)` | `steady_mae (cm)` | `height_mae (cm)` | `conf95 (%)` | `steady_conf95 (%)` | `med_vol (m³)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `phong1_imou_1080p` | `dav2_rel` | 26.8% | 9.25 | 3.45 | 58.69 | 3.48 | 3.84 | 88.8% | 98.1% | 0.00095 |
| `phong1_imou_1080p` | `moge2_vitl` | 26.8% | 8.22 | 2.04 | 58.69 | 2.35 | 3.78 | 88.8% | 98.1% | 0.0008 |

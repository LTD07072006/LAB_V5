# Real-Room Multi-Scene Evaluation Report (`q4_edge_dtaci`)

- **Manifest:** `D:\LAB\FireGrounder-V3\experiments\q4_multiscene_eval\phong1_manifest.json`
- **Scenes evaluated:** `1`
- **Elapsed:** `205.6 s`

## Table 1 — Camera Calibration
| Scene | Mode | `h_cam (m)` | `|dh| (cm)` | `pitch (°)` | `reproj_rmse (px)` | `floor_mae (cm)` | `floor_max (cm)` |
|---|---|---:|---:|---:|---:|---:|---:|
| `phong1_imou_1080p` | `floor_tiles` | 1.9296 | 2.46 | 44.4 | 0.853 | 0.159 | 0.235 |

## Table 2 — 2D Detection & Edge CPU Efficiency
| Scene | Preset | `recall (%)` | `alert_rate (%)` | `idle_fp / total` | `med_base_px_err` | `active_cpu_fps` | `idle_cpu_fps` |
|---|---|---:|---:|---:|---:|---:|---:|
| `phong1_imou_1080p` | `q4_edge_dtaci` | 34.9% | 33.0% | 0 / 1014 | 11.2 px | 14.36 | 16.0 |

## Table 3 — 3D Full 4-Layer Localization & Conformal Coverage
| Scene | Prior | `alert_rate (%)` | `mae_3d (cm)` | `med_3d (cm)` | `p95_3d (cm)` | `steady_mae (cm)` | `height_mae (cm)` | `conf95 (%)` | `steady_conf95 (%)` | `med_vol (m³)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `phong1_imou_1080p` | `dav2_rel` | 33.0% | 8.99 | 3.59 | 44.67 | 3.67 | 3.72 | 85.5% | 94.0% | 0.00096 |
| `phong1_imou_1080p` | `moge2_vitl` | 33.0% | 7.9 | 2.2 | 44.67 | 2.47 | 3.61 | 85.9% | 94.5% | 0.00081 |

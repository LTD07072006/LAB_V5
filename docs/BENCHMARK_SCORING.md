# Cách chấm điểm benchmark (từ 2026-11-04)

## Quy tắc

| Nhóm ảnh | Chỉ số |
|---|---|
| **Nhóm 6** — lệch 25–80 px nhưng **cả điểm dự đoán và điểm gold đều nằm trên lửa** | Chấm theo **ngưỡng 25 px**: sai số bị cắt về 25 trước khi tính MAE |
| Tất cả ảnh còn lại | **MAE** với sai số thật |

"Trên lửa" = patch 21×21 tại điểm đó có ≥ 5% pixel thoả `fire_mask`
(màu ấm + sáng + tương phản cục bộ + bão hoà > 0.30 — xem `tools/fire_guard.py`).

Lý do: lệch 30–80 px trên cùng một đám lửa là nhiễu nền của bài toán, không phải
model "định vị sai". Để nguyên thì mỗi ảnh như vậy kéo MAE thêm vài px một cách vô nghĩa.

## Áp dụng

Tự động trong mọi lần chạy `train_flamefoot_final.py` — `eval_gold` in thêm dòng:

```
MAE (nhom6 theo nguong) : 35.46 px (6 anh nhom 6)
```

Chấm lại file cũ:

```bash
python tools/score_benchmark.py \
    --bench kaggle_push/final2/runs/benchmark_baseline_best.json \
            kaggle_push/final2/runs/primary_v1/gold_standard_benchmark.json
```

## Kết quả trên 3 model hiện có

| Model | MAE gốc | MAE (nhóm 6 theo ngưỡng) | Số ảnh nhóm 6 |
|---|---|---|---|
| baseline | 14.96 | **14.70** | 2 |
| run1 35ep | 38.98 | **38.15** | 5 |
| run2 60ep | 36.39 | **35.46** | 6 |

## Điều cần biết

Đổi cách chấm này **chỉ giảm được ~1 px**. Nó không thu hẹp khoảng cách
14.70 vs 35.46, vì khoảng cách đó đến từ **3 ảnh sai 400–490 px**, không phải nhóm 6.

Muốn đọc đúng bản chất, xem thêm `output/benchmark_failures.csv` (phân loại 100 ảnh)
và `docs/FIRE_GUARD.md`.

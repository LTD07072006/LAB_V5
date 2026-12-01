# Fixed-box multi-peak heatmap + offset: validation result

## Protocol

- The model uses the V4 box unchanged. Architecture: ImageNet-pretrained ResNet18, FPN-style decoder, stride-4 heatmap, per-cell offset field, top-3 local maxima with spatial NMS.
- Trained on **2,632** official train GT crops plus **236** matched V4-box train crops. **63** held-out train images selected the checkpoint (epoch 19).
- Evaluated on the same **408-image** validation cohort as V4 and the locked selector; 406 images had a fixed V4 box. Gold-200 was not used.
- The initial Kaggle attempt found no attached GT labels and trained only on V4-box rows. That run is retained for traceability but excluded. The corrected v2 run explicitly found the label bundle and trained on the stated counts.

## Results

| Method | MAE (px) | Median (px) | P90 (px) | PCK@25 | PCK@50 |
|---|---:|---:|---:|---:|---:|
| V4 fixed box | 26.74 | 5.57 | 32.72 | 354/408 | 375/408 |
| Frozen selector (margin 0.025) | 26.64 | 5.39 | 32.72 | 355/408 | 375/408 |
| Heatmap head, top-1 | 28.96 | **4.43** | 52.54 | 315/408 | 363/408 |
| Top-3 oracle (diagnostic only) | 19.28 | 2.81 | 18.52 | 376/408 | 394/408 |

The top-1 heatmap head lowers the median by about **1.14 px**, but worsens MAE by **2.22 px**, loses **39** PCK@25 cases and **12** PCK@50 cases versus V4. It does not beat the frozen selector on overall validation metrics. Do not replace V4 with this checkpoint.

The top-3 oracle result chooses whichever of the three predicted peaks is closest to GT. That uses labels and is **not deployable**. It only shows that candidate generation sometimes contains a better point; a selector that can rank peaks from the image is still needed.

## Artifacts

- `train_heatmap.py` — Kaggle training and validation script.
- `best_heatmap_offset.pt` — selected checkpoint (epoch 19 by held-out train stop MAE).
- `validation_benchmark.json` — per-image predictions, metrics, comparison, and provenance.

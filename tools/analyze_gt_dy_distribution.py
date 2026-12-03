import json
import math
from pathlib import Path
import numpy as np

# Load validation data
val_cache_path = Path('kaggle_outputs/fire_oof_selector_full/oof_selector_results/validation.jsonl')
val_frozen_path = Path('output/v4_resolution_tile_ablation/hybrid_progress.jsonl')

gt_map = {}
with open(val_cache_path, 'r', encoding='utf-8-sig') as f:
    for line in f:
        r = json.loads(line)
        gt_map[r['image']] = r['gt_px']

v4_map = {}
with open(val_frozen_path, 'r', encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        v4_map[r['image']] = r['full640']

# Let's inspect the ground truth delta-y relative to base
dys = []
for img, gt in gt_map.items():
    v4 = v4_map.get(img)
    if not v4 or not gt:
        continue
    by = v4['point'][1]
    bh = v4['box'][3] - v4['box'][1]
    dy = gt[1] - by
    dys.append((dy, dy / bh if bh > 0 else 0))

dy_vals = [d[0] for d in dys]
dy_norm = [d[1] for d in dys]

print(f"Total positive images with V4 base: {len(dys)}")
print(f"Mean GT dy: {np.mean(dy_vals):+.2f} px")
print(f"Median GT dy: {np.median(dy_vals):+.2f} px")
print(f"Fraction of images where GT is BELOW base (dy > 0): {sum(d > 0 for d in dy_vals)/len(dy_vals):.3f}")
print(f"Fraction where GT is ABOVE base (dy < 0): {sum(d < 0 for d in dy_vals)/len(dy_vals):.3f}")
print(f"Fraction where |dy| <= 5 px (already near perfect in Y): {sum(abs(d) <= 5.0 for d in dy_vals)/len(dy_vals):.3f}")
print(f"Fraction where |dy| <= 10 px: {sum(abs(d) <= 10.0 for d in dy_vals)/len(dy_vals):.3f}")
print(f"Fraction where GT is significantly below base (dy > 15 px): {sum(d > 15.0 for d in dy_vals)/len(dy_vals):.3f}")

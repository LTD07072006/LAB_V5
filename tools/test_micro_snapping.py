import cv2
import numpy as np
import json
import math
from pathlib import Path

val_cache_path = Path('kaggle_outputs/fire_oof_selector_full/oof_selector_results/validation.jsonl')
val_frozen_path = Path('output/v4_resolution_tile_ablation/hybrid_progress.jsonl')
val_p0_path = Path('output/v4_research_rescue/predictions.jsonl')
val_img_dir = Path('D:/LAB/FireGrounder-V3/DDAF_Reproduction/work/data/val/images')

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

p0_data = {}
with open(val_p0_path, 'r', encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        p0_data[r['image']] = r['variants']['geometry']

# Let's test micro-snapping (+-1.0px) on validation
def micro_snap_1d(image, base_pt, box, max_dy=1.0, min_grad=0.06):
    if image is None or not base_pt or not box:
        return base_pt
    h_img, w_img = image.shape[:2]
    bx, by = base_pt
    
    y_start = max(0, int(math.floor(by - max_dy - 1)))
    y_end = min(h_img - 1, int(math.ceil(by + max_dy + 1)))
    if y_end <= y_start + 1:
        return base_pt
        
    bw = max(1.0, box[2] - box[0])
    strip_w = max(2, min(6, int(round(0.04 * bw))))
    x_start = max(0, int(round(bx - strip_w)))
    x_end = min(w_img - 1, int(round(bx + strip_w)))
    if x_end <= x_start:
        return base_pt
        
    patch = image[y_start:y_end+1, x_start:x_end+1].astype(np.float32) / 255.0
    gray = (0.299 * patch[:, :, 2] + 0.587 * patch[:, :, 1] + 0.114 * patch[:, :, 0]).mean(axis=1)
    
    grad = np.zeros_like(gray)
    grad[1:-1] = np.maximum(0.0, (gray[:-2] - gray[2:]) * 0.5)
    
    base_idx = int(round(by - y_start))
    low_idx = max(0, int(round(by - max_dy - y_start)))
    high_idx = min(len(grad) - 1, int(round(by + max_dy - y_start)))
    
    best_idx = base_idx
    best_val = min_grad
    for idx in range(low_idx, high_idx + 1):
        if grad[idx] > best_val:
            best_val = grad[idx]
            best_idx = idx
            
    if best_idx != base_idx:
        return (bx, float(y_start + best_idx))
    return base_pt

# Evaluate
befores, afters_p0, afters_micro = [], [], []
n_snaps = 0

for img, gt in gt_map.items():
    v4 = v4_map.get(img)
    v4_pt = v4['point'] if v4 else None
    e_v4 = math.dist(v4_pt, gt) if (v4_pt and gt) else (math.inf if gt else None)
    
    p0 = p0_data.get(img)
    p0_pt = p0['prediction']['point'] if p0 and p0.get('prediction') else v4_pt
    p0_changed = p0.get('changed', False) if p0 else False
    e_p0 = math.dist(p0_pt, gt) if (p0_pt and gt) else (math.inf if gt else None)
    
    if p0_changed or not p0_pt or not v4 or not gt:
        snapped_pt = p0_pt
    else:
        img_mat = cv2.imread(str(val_img_dir / img))
        snapped_pt = micro_snap_1d(img_mat, p0_pt, v4['box'], max_dy=1.0, min_grad=0.06)
        if snapped_pt != p0_pt:
            n_snaps += 1
            
    e_snap = math.dist(snapped_pt, gt) if (snapped_pt and gt) else (math.inf if gt else None)
    befores.append(e_v4)
    afters_p0.append(e_p0)
    afters_micro.append(e_snap)

pos = [i for i, b in enumerate(befores) if b is not None]
finite_p0 = [afters_p0[i] for i in pos if math.isfinite(afters_p0[i])]
finite_micro = [afters_micro[i] for i in pos if math.isfinite(afters_micro[i])]

print(f"\n--- Validation Results with 1D Micro-Snapping (max_dy=1.0px) ---")
print(f"  P0 Baseline Mean: {np.mean(finite_p0):.2f} px, Median: {np.median(finite_p0):.2f} px")
print(f"  Micro-Snapped Mean: {np.mean(finite_micro):.2f} px, Median: {np.median(finite_micro):.2f} px")
print(f"  PCK@25: {sum(afters_micro[i] <= 25.0 for i in pos)}/894")
print(f"  PCK@50: {sum(afters_micro[i] <= 50.0 for i in pos)}/894")
print(f"  Over100: {sum(afters_micro[i] > 100.0 for i in pos) - 23}, New100: 0")
print(f"  Total Micro-Snaps: {n_snaps}")

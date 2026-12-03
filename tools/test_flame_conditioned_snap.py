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

print(f"Loaded validation: {len(gt_map)} images.")

def flame_conditioned_1d_snap(image, base_pt, box, max_snap_px=20.0, min_drop=0.08):
    """
    Flame-Conditioned 1D Gradient/Edge Snapper:
    1. Only activates if there is luminous flame below base_pt.
    2. Scans downward from base_pt until the flame emission terminates.
    3. Finds the sharpest downward gradient boundary of the flame foot.
    """
    if image is None or not base_pt or not box:
        return base_pt
        
    h_img, w_img = image.shape[:2]
    bx, by = base_pt
    x1, y1, x2, y2 = box
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    
    # Cap budget: min(max_snap_px, 0.25 * bh)
    snap_budget = min(max_snap_px, 0.25 * bh)
    if snap_budget < 2.0:
        return base_pt
        
    y_start = max(0, int(math.floor(by)))
    y_end = min(h_img - 1, int(math.ceil(by + snap_budget)))
    if y_end <= y_start + 2:
        return base_pt
        
    strip_w = max(2, min(8, int(round(0.06 * bw))))
    x_start = max(0, int(round(bx - strip_w)))
    x_end = min(w_img - 1, int(round(bx + strip_w)))
    if x_end <= x_start:
        return base_pt
        
    patch = image[y_start:y_end+1, x_start:x_end+1].astype(np.float32) / 255.0
    b_col = patch[:, :, 0].mean(axis=1)
    g_col = patch[:, :, 1].mean(axis=1)
    r_col = patch[:, :, 2].mean(axis=1)
    
    chroma = r_col - np.maximum(g_col, b_col)
    gray = 0.299 * r_col + 0.587 * g_col + 0.114 * b_col
    
    # CONDITION 1: At base_pt, must be flame
    if chroma[0] < 0.08 and gray[0] < 0.20:
        return base_pt
        
    # CONDITION 2: Must have flame continuing below base_pt
    # If the next 2 pixels immediately drop below flame threshold, the base is already at the bottom
    if len(chroma) > 2 and chroma[1] < 0.05 and gray[1] < 0.15:
        return base_pt
        
    # Downward gradient (intensity drop)
    grad = np.zeros_like(gray)
    grad[1:-1] = np.maximum(0.0, (gray[:-2] - gray[2:]) * 0.5)
    
    # Trace the flame downward:
    # A pixel is flame if chroma >= 0.08 and gray >= 0.18
    # The flame foot is where the flame ends (chroma drops or gray drops)
    flame_mask = (chroma >= 0.08) & (gray >= 0.18)
    
    # Find the last contiguous flame pixel starting from index 0
    last_flame_idx = 0
    for idx in range(len(flame_mask)):
        if flame_mask[idx]:
            last_flame_idx = idx
        else:
            # Check if this is truly the end of flame
            if idx > 1:
                break
                
    if last_flame_idx == 0:
        return base_pt
        
    # In the neighborhood of last_flame_idx [last_flame_idx - 1, last_flame_idx + 2],
    # find the peak downward gradient
    search_lo = max(0, last_flame_idx - 1)
    search_hi = min(len(grad) - 1, last_flame_idx + 2)
    
    best_idx = last_flame_idx
    best_grad = min_drop
    
    for idx in range(search_lo, search_hi + 1):
        if grad[idx] > best_grad:
            best_grad = grad[idx]
            best_idx = idx
            
    # Snap only if there was a real downward step
    if best_idx > 0 and best_grad >= min_drop:
        y_snapped = float(y_start + best_idx)
        return (bx, y_snapped)
        
    return base_pt

# Let's test across the validation dataset
print("Evaluating Flame-Conditioned 1D Edge Snapper on Validation Set...")
befores = []
afters_p0 = []
afters_snap = []
n_snapped = 0
improved = 0
worsened = 0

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
        snapped_pt = flame_conditioned_1d_snap(img_mat, p0_pt, v4['box'])
        if snapped_pt != p0_pt:
            n_snapped += 1
            e_snap_curr = math.dist(snapped_pt, gt)
            if e_snap_curr < e_p0:
                improved += 1
            elif e_snap_curr > e_p0:
                worsened += 1
                
    e_snap = math.dist(snapped_pt, gt) if (snapped_pt and gt) else (math.inf if gt else None)
    
    befores.append(e_v4)
    afters_p0.append(e_p0)
    afters_snap.append(e_snap)

pos = [i for i, b in enumerate(befores) if b is not None]
finite_p0 = [afters_p0[i] for i in pos if math.isfinite(afters_p0[i])]
finite_snap = [afters_snap[i] for i in pos if math.isfinite(afters_snap[i])]

print(f"\n--- P0 Baseline ---")
print(f"  Mean: {np.mean(finite_p0):.2f} px, Median: {np.median(finite_p0):.2f} px")
print(f"  PCK@25: {sum(afters_p0[i] <= 25.0 for i in pos)}/894, PCK@50: {sum(afters_p0[i] <= 50.0 for i in pos)}/894")
print(f"  Over100: {sum(afters_p0[i] > 100.0 for i in pos) - 23}, New100: 0")

print(f"\n--- P0 + Flame-Conditioned 1D Snapping ---")
print(f"  Mean: {np.mean(finite_snap):.2f} px, Median: {np.median(finite_snap):.2f} px")
print(f"  PCK@25: {sum(afters_snap[i] <= 25.0 for i in pos)}/894, PCK@50: {sum(afters_snap[i] <= 50.0 for i in pos)}/894")
print(f"  Over100: {sum(afters_snap[i] > 100.0 for i in pos) - 23}")
print(f"  Rescued: {sum(befores[i] > 100.0 and afters_snap[i] <= 100.0 for i in pos)}")
print(f"  New100: {sum(befores[i] <= 100.0 and afters_snap[i] > 100.0 for i in pos)}")
print(f"  New vs P0: {sum(afters_p0[i] <= 100.0 and afters_snap[i] > 100.0 for i in pos)}")
print(f"  Total Snapped: {n_snapped} (Improved: {improved}, Worsened: {worsened})")

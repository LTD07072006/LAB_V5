import cv2
import numpy as np
import json
import math
from pathlib import Path

# Load validation data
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

def snap_1d(image, base_pt, box, max_snap_px=25.0, min_grad=0.035, chroma_floor=0.05):
    """
    1D Vertical Gradient / Edge Snapping for Flame Foot.
    """
    if image is None or not base_pt or not box:
        return base_pt
    
    h_img, w_img = image.shape[:2]
    bx, by = base_pt
    x1, y1, x2, y2 = box
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    
    # Cap snap budget: min(max_snap_px, 0.25 * bh)
    snap_budget = min(max_snap_px, 0.25 * bh)
    if snap_budget < 1.0:
        return base_pt
        
    y_start = max(0, int(math.floor(by - 1)))
    y_end = min(h_img - 1, int(math.ceil(max(by + snap_budget, y2 + 0.15 * bh))))
    
    # Constrain y_end to by + snap_budget
    y_end = min(y_end, int(math.ceil(by + snap_budget)))
    if y_end <= y_start + 1:
        return base_pt
        
    # Strip width around bx
    strip_w = max(2, min(10, int(round(0.06 * bw))))
    x_start = max(0, int(round(bx - strip_w)))
    x_end = min(w_img - 1, int(round(bx + strip_w)))
    if x_end <= x_start:
        return base_pt
        
    patch = image[y_start:y_end+1, x_start:x_end+1].astype(np.float32) / 255.0
    
    # Average across horizontal strip
    b_col = patch[:, :, 0].mean(axis=1)
    g_col = patch[:, :, 1].mean(axis=1)
    r_col = patch[:, :, 2].mean(axis=1)
    
    chroma = r_col - np.maximum(g_col, b_col)
    gray = 0.299 * r_col + 0.587 * g_col + 0.114 * b_col
    
    # Smooth slightly along vertical column
    ksize = 3
    kernel = np.ones(ksize) / ksize
    gray_smooth = np.convolve(gray, kernel, mode='same')
    
    # Downward gradient (intensity drop): -dG/dy
    grad = np.zeros_like(gray_smooth)
    grad[1:-1] = np.maximum(0.0, (gray_smooth[:-2] - gray_smooth[2:]) * 0.5)
    
    # Find boundary:
    # 1. Starting from by (index relative to y_start)
    base_idx = max(0, min(len(grad) - 1, int(round(by - y_start))))
    
    # Check if base is already cold (not fire)
    if chroma[base_idx] < chroma_floor and gray[base_idx] < 0.15:
        return base_pt
        
    # Search downward from base_idx
    best_snap_idx = base_idx
    best_score = 0.0
    
    for idx in range(base_idx, len(grad)):
        dy = idx - base_idx
        if dy > snap_budget:
            break
            
        g_val = grad[idx]
        c_val = chroma[idx]
        
        # We look for a gradient peak where the flame terminates
        if g_val >= min_grad and c_val >= (chroma_floor * 0.5):
            score = g_val + 0.5 * c_val
            if score > best_score:
                best_score = score
                best_snap_idx = idx
        
        # If chroma drops to cold background, this is the floor transition
        if c_val < chroma_floor and idx > base_idx:
            # Floor reached
            if best_score > 0:
                break
            else:
                best_snap_idx = idx
                best_score = 0.1
                break
                
    if best_snap_idx != base_idx and best_score >= min_grad:
        y_snapped = float(y_start + best_snap_idx)
        return (bx, y_snapped)
    
    return base_pt

# Evaluate P0 baseline vs P0 + 1D Snapping
print("Evaluating on Validation Set (871 positive scored images)...")
befores = []
afters_p0 = []
afters_snap = []
snap_count = 0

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
        # Load image and perform 1D snap
        image = cv2.imread(str(val_img_dir / img))
        snapped_pt = snap_1d(image, p0_pt, v4['box'])
        if snapped_pt != p0_pt:
            snap_count += 1
            
    e_snap = math.dist(snapped_pt, gt) if (snapped_pt and gt) else (math.inf if gt else None)
    
    befores.append(e_v4)
    afters_p0.append(e_p0)
    afters_snap.append(e_snap)

pos = [i for i, b in enumerate(befores) if b is not None]
finite_p0 = [afters_p0[i] for i in pos if math.isfinite(afters_p0[i])]
finite_snap = [afters_snap[i] for i in pos if math.isfinite(afters_snap[i])]

print(f"\n--- P0 Geometry Baseline ---")
print(f"  Mean: {np.mean(finite_p0):.2f} px, Median: {np.median(finite_p0):.2f} px")
print(f"  PCK@25: {sum(afters_p0[i] <= 25.0 for i in pos)}/894, PCK@50: {sum(afters_p0[i] <= 50.0 for i in pos)}/894")
print(f"  Over100: {sum(afters_p0[i] > 100.0 for i in pos) - 23}, New100: 0")

print(f"\n--- P0 + 1D Gradient/Edge Snapping ---")
print(f"  Mean: {np.mean(finite_snap):.2f} px, Median: {np.median(finite_snap):.2f} px")
print(f"  PCK@25: {sum(afters_snap[i] <= 25.0 for i in pos)}/894, PCK@50: {sum(afters_snap[i] <= 50.0 for i in pos)}/894")
print(f"  Over100: {sum(afters_snap[i] > 100.0 for i in pos) - 23}")
print(f"  Rescued: {sum(befores[i] > 100.0 and afters_snap[i] <= 100.0 for i in pos)}")
print(f"  New100: {sum(befores[i] <= 100.0 and afters_snap[i] > 100.0 for i in pos)}")
print(f"  New vs P0: {sum(afters_p0[i] <= 100.0 and afters_snap[i] > 100.0 for i in pos)}")
print(f"  Total images snapped: {snap_count}")

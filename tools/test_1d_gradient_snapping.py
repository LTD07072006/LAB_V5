import cv2
import numpy as np
import json
import math
from pathlib import Path

# Load validation data
val_cache_path = Path('kaggle_outputs/fire_oof_selector_full/oof_selector_results/validation.jsonl')
val_frozen_path = Path('output/v4_resolution_tile_ablation/hybrid_progress.jsonl')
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

print("Inspecting 1D Gradient Snapping behavior on 10 positive validation images...")

sample_images = [img for img in gt_map if gt_map[img] and v4_map.get(img)][:10]

for name in sample_images:
    gt = gt_map[name]
    v4 = v4_map[name]
    pt = v4['point']
    box = v4['box']
    err_before = math.dist(pt, gt)
    
    img = cv2.imread(str(val_img_dir / name))
    if img is None:
        continue
    h_img, w_img = img.shape[:2]
    
    bx, by = pt
    x1, y1, x2, y2 = box
    bw = x2 - x1
    bh = y2 - y1
    
    # 25% downward zone: y from max(0, by - 3) to min(h_img - 1, y2 + 0.25 * bh)
    y_start = max(0, int(round(by - 2)))
    y_end = min(h_img - 1, int(round(y2 + 0.25 * bh)))
    
    # strip around bx: bx +- 15 px (or +- 0.10 * bw)
    strip_w = max(5, min(15, int(round(0.10 * bw))))
    x_start = max(0, int(round(bx - strip_w)))
    x_end = min(w_img - 1, int(round(bx + strip_w)))
    
    if y_end <= y_start or x_end <= x_start:
        continue
        
    patch = img[y_start:y_end+1, x_start:x_end+1]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    
    # blur slightly horizontally (5x1) to suppress noise
    blurred = cv2.blur(gray, (max(3, (strip_w*2)//2 | 1), 3))
    
    # vertical Sobel derivative (downward drop: intensity goes from high to low)
    sobel_y = -cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3, scale=0.25)
    sobel_pos = np.clip(sobel_y, 0, 1)
    
    # 1D profile by averaging across columns
    profile_1d = sobel_pos.mean(axis=1)
    
    # Find peak in the profile
    max_idx = int(np.argmax(profile_1d))
    max_val = float(profile_1d[max_idx])
    
    y_snap = y_start + max_idx
    err_after = math.dist((bx, y_snap), gt)
    
    dy = y_snap - by
    gt_dy = gt[1] - by
    
    print(f"{name}: GT_dy={gt_dy:+.1f}px | Snap_dy={dy:+.1f}px | Peak_grad={max_val:.3f} | Err: {err_before:.1f} -> {err_after:.1f}px ({err_after - err_before:+.1f}px)")

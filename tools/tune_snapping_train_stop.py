import cv2
import numpy as np
import json
import math
from pathlib import Path
from time import perf_counter

train_stop_path = Path('kaggle_outputs/fire_oof_selector_full/oof_selector_results/train_stop.jsonl')
train_img_dir = Path('D:/LAB/FireGrounder-V3/DDAF_Reproduction/work/data/train/images')

ts_rows = []
with open(train_stop_path, 'r', encoding='utf-8-sig') as f:
    for line in f:
        ts_rows.append(json.loads(line))

# Extract valid positive cases on train-stop
ts_eval = []
for r in ts_rows:
    gt = r.get('gt_px')
    cands = r.get('candidates', [])
    if not gt or not cands:
        continue
    fulls = [c for c in cands if c.get('source') == 'full' and c.get('conf', 0) >= 0.25]
    if not fulls:
        continue
    base = max(fulls, key=lambda c: ((c['box'][2]-c['box'][0])*(c['box'][3]-c['box'][1]), c['conf']))
    ts_eval.append({
        'image': r['image'],
        'gt': gt,
        'base_pt': base['point'],
        'box': base['box']
    })

print(f"Pre-caching 1D vertical rays for {len(ts_eval)} train-stop cases...")
t0 = perf_counter()
cached_profiles = []

for item in ts_eval:
    img = cv2.imread(str(train_img_dir / item['image']))
    if img is None:
        cached_profiles.append(None)
        continue
    h_img, w_img = img.shape[:2]
    bx, by = item['base_pt']
    box = item['box']
    bw = max(1.0, box[2] - box[0])
    bh = max(1.0, box[3] - box[1])
    
    # Extract wide window [-10, +15] around by
    y_start = max(0, int(math.floor(by - 10)))
    y_end = min(h_img - 1, int(math.ceil(by + 15)))
    
    strip_w = max(2, min(8, int(round(0.05 * bw))))
    x_start = max(0, int(round(bx - strip_w)))
    x_end = min(w_img - 1, int(round(bx + strip_w)))
    
    if y_end <= y_start + 1 or x_end <= x_start:
        cached_profiles.append(None)
        continue
        
    patch = img[y_start:y_end+1, x_start:x_end+1].astype(np.float32) / 255.0
    gray = (0.299 * patch[:, :, 2] + 0.587 * patch[:, :, 1] + 0.114 * patch[:, :, 0]).mean(axis=1)
    
    # 1D gradient
    grad = np.zeros_like(gray)
    grad[1:-1] = np.maximum(0.0, (gray[:-2] - gray[2:]) * 0.5)
    
    cached_profiles.append({
        'y_start': y_start,
        'by': by,
        'bx': bx,
        'grad': grad,
        'gt': item['gt'],
        'bh': bh
    })

print(f"Pre-caching completed in {perf_counter() - t0:.2f}s.")

# Base metrics
base_errs = [math.dist(item['base_pt'], item['gt']) for item in ts_eval]
print(f"\n--- Train-stop Base Metrics ---")
print(f"  Mean: {np.mean(base_errs):.2f} px, Median: {np.median(base_errs):.2f} px")
print(f"  PCK@25: {sum(e <= 25 for e in base_errs)}, PCK@50: {sum(e <= 50 for e in base_errs)}")

# Fast grid search in memory
for max_dy in [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 8.0, 12.0]:
    for min_grad in [0.02, 0.04, 0.06, 0.08, 0.12, 0.18]:
        snapped_errs = []
        n_snaps = 0
        for i, p in enumerate(cached_profiles):
            if p is None:
                snapped_errs.append(base_errs[i])
                continue
            by = p['by']
            bx = p['bx']
            y_start = p['y_start']
            grad = p['grad']
            base_idx = int(round(by - y_start))
            
            # Snap constraint: max_dy and 0.20 * bh
            effective_cap = min(max_dy, 0.20 * p['bh'])
            low_idx = max(0, int(round(by - effective_cap - y_start)))
            high_idx = min(len(grad) - 1, int(round(by + effective_cap - y_start)))
            
            best_idx = base_idx
            best_val = min_grad
            
            for idx in range(low_idx, high_idx + 1):
                if grad[idx] > best_val:
                    best_val = grad[idx]
                    best_idx = idx
                    
            if best_idx != base_idx:
                pt = (bx, float(y_start + best_idx))
                n_snaps += 1
            else:
                pt = (bx, by)
            snapped_errs.append(math.dist(pt, p['gt']))
            
        mean_s = np.mean(snapped_errs)
        med_s = np.median(snapped_errs)
        pck25_s = sum(e <= 25 for e in snapped_errs)
        pck50_s = sum(e <= 50 for e in snapped_errs)
        new100_s = sum(b <= 100 < a for b, a in zip(base_errs, snapped_errs))
        gain = np.mean(base_errs) - mean_s
        if gain > 0:
            print(f"max_dy={max_dy:4.1f}, min_grad={min_grad:4.2f} | snaps={n_snaps:3d} | Mean={mean_s:.2f}px ({gain:+.3f}px) | Med={med_s:.2f}px | PCK25={pck25_s} | new100={new100_s}")

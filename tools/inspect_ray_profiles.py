import cv2
import numpy as np
import json
import math
from pathlib import Path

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

sample_images = ['val_1013.jpg', 'val_1.jpg', 'val_1003.jpg', 'val_1011.jpg', 'val_1002.jpg']

for name in sample_images:
    gt = gt_map[name]
    v4 = v4_map[name]
    bx, by = v4['point']
    x1, y1, x2, y2 = v4['box']
    bw = x2 - x1
    bh = y2 - y1
    
    img = cv2.imread(str(val_img_dir / name))
    h_img, w_img = img.shape[:2]
    
    y_start = max(0, int(round(by - 2)))
    y_end = min(h_img - 1, int(round(y2 + 0.25 * bh)))
    strip_w = max(3, min(10, int(round(0.08 * bw))))
    x_start = max(0, int(round(bx - strip_w)))
    x_end = min(w_img - 1, int(round(bx + strip_w)))
    
    patch = img[y_start:y_end+1, x_start:x_end+1].astype(np.float32) / 255.0
    # patch channels: B, G, R
    b_chan = patch[:, :, 0].mean(axis=1)
    g_chan = patch[:, :, 1].mean(axis=1)
    r_chan = patch[:, :, 2].mean(axis=1)
    chroma = r_chan - np.maximum(g_chan, b_chan)
    gray = 0.299 * r_chan + 0.587 * g_chan + 0.114 * b_chan
    
    # 1D gradient of gray: -d(gray)/dy
    grad = np.zeros_like(gray)
    grad[1:-1] = (gray[:-2] - gray[2:]) * 0.5
    grad_pos = np.clip(grad, 0, 1)
    
    print(f"\n=== {name} (by={by:.1f}, gt_y={gt[1]:.1f}, dy_gt={gt[1]-by:+.1f}) ===")
    for idx in range(len(gray)):
        cur_y = y_start + idx
        print(f"  y={cur_y} (dy={cur_y-by:+.1f}): Gray={gray[idx]:.2f}, Chroma={chroma[idx]:.2f}, Grad={grad_pos[idx]:.3f}")

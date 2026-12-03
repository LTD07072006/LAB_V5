import cv2
import numpy as np
import json
import math
from pathlib import Path

val_cache_path = Path('kaggle_outputs/fire_oof_selector_full/oof_selector_results/validation.jsonl')
val_frozen_path = Path('output/v4_resolution_tile_ablation/hybrid_progress.jsonl')
val_p0_path = Path('output/v4_research_rescue/predictions.jsonl')

gt_map = {}
with open(val_cache_path, 'r', encoding='utf-8-sig') as f:
    for line in f:
        r = json.loads(line)
        gt_map[r['image']] = (r['gt_px'], r.get('candidates', []))

v4_map = {}
with open(val_frozen_path, 'r', encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        v4_map[r['image']] = r['full640']

# Analyze relationship between (y2 - by) and actual GT (gt_y - by)
inside_box_ratios = []
for img, (gt, cands) in gt_map.items():
    v4 = v4_map.get(img)
    if not v4 or not gt:
        continue
    by = v4['point'][1]
    y1, y2 = v4['box'][1], v4['box'][3]
    h = max(1.0, y2 - y1)
    
    gt_dy = gt[1] - by
    box_gap = y2 - by
    box_gap_ratio = box_gap / h
    
    inside_box_ratios.append({
        'image': img,
        'gt_dy': gt_dy,
        'box_gap': box_gap,
        'box_gap_ratio': box_gap_ratio,
        'h': h,
        'conf': v4['conf'],
        'kp_conf': v4.get('kp_conf', v4.get('kp', 0.0))
    })

print(f"Total analyzed: {len(inside_box_ratios)}")

# When box_gap > 10px vs box_gap <= 10px
large_gap = [r for r in inside_box_ratios if r['box_gap'] > 15.0]
small_gap = [r for r in inside_box_ratios if r['box_gap'] <= 15.0]

print(f"\nCases where box extends >15px below keypoint (n={len(large_gap)}):")
print(f"  Mean GT dy: {np.mean([r['gt_dy'] for r in large_gap]):+.2f} px")
print(f"  Fraction where GT is below keypoint (gt_dy > 0): {sum(r['gt_dy'] > 0 for r in large_gap)/len(large_gap):.3f}")

print(f"\nCases where box_gap <= 15px (n={len(small_gap)}):")
print(f"  Mean GT dy: {np.mean([r['gt_dy'] for r in small_gap]):+.2f} px")
print(f"  Fraction where GT is below keypoint (gt_dy > 0): {sum(r['gt_dy'] > 0 for r in small_gap)/len(small_gap):.3f}")

import json
import math
from pathlib import Path
import numpy as np

cache_path = Path('kaggle_outputs/fire_oof_selector_full/oof_selector_results/validation.jsonl')
frozen_path = Path('output/v4_resolution_tile_ablation/hybrid_progress.jsonl')

gt_map = {}
with open(cache_path, 'r', encoding='utf-8-sig') as f:
    for line in f:
        r = json.loads(line)
        gt_map[r['image']] = (r['gt_px'], r.get('candidates', []))

v4_map = {}
with open(frozen_path, 'r', encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        v4_map[r['image']] = r['full640']

good_flip_dists = []
tail_flip_dists = []

for img, (gt, cands) in gt_map.items():
    v4 = v4_map.get(img)
    if not v4 or not gt:
        continue
    base_pt = v4['point']
    base_err = math.dist(base_pt, gt)
    
    # find flip candidate
    flips = [c for c in cands if c.get('source') == 'flip']
    if flips:
        flip_pt = flips[0]['point']
        flip_dist = math.dist(base_pt, flip_pt)
    else:
        flip_dist = 0.0
        
    if base_err <= 65.0:
        good_flip_dists.append(flip_dist)
    elif base_err > 100.0:
        tail_flip_dists.append((img, base_err, flip_dist))

print(f"Good cases (<=65px, n={len(good_flip_dists)}):")
print(f"  Median flip dist: {np.median(good_flip_dists):.1f}px")
print(f"  P90 flip dist: {np.percentile(good_flip_dists, 90):.1f}px")
print(f"  P95 flip dist: {np.percentile(good_flip_dists, 95):.1f}px")
print(f"  Fraction with flip dist > 40px: {sum(d > 40 for d in good_flip_dists)/len(good_flip_dists):.3f}")

print(f"\nTail cases (>100px, n={len(tail_flip_dists)}):")
print(f"  Fraction with flip dist > 40px: {sum(d[2] > 40 for d in tail_flip_dists)/len(tail_flip_dists):.3f}")
for img, err, d in sorted(tail_flip_dists, key=lambda x: -x[2])[:15]:
    print(f"  {img}: base_err={err:.1f}px, flip_dist={d:.1f}px")

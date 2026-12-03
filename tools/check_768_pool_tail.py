import json
import math
from pathlib import Path

val_cache_path = Path('kaggle_outputs/fire_oof_selector_full/oof_selector_results/validation.jsonl')
val_frozen_path = Path('output/v4_resolution_tile_ablation/hybrid_progress.jsonl')

gt_map = {}
cand_map = {}
with open(val_cache_path, 'r', encoding='utf-8-sig') as f:
    for line in f:
        r = json.loads(line)
        gt_map[r['image']] = r['gt_px']
        cand_map[r['image']] = r.get('candidates', [])

v4_map = {}
with open(val_frozen_path, 'r', encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        v4_map[r['image']] = r['full640']

targets = ['val_1181.jpg', 'val_500.jpg', 'val_1112.jpg', 'val_276.jpg', 'val_1094.jpg', 
           'val_171.jpg', 'val_337.jpg', 'val_727.jpg', 'val_194.jpg', 'val_939.jpg', 
           'val_442.jpg', 'val_381.jpg', 'val_328.jpg', 'val_356.jpg', 'val_1279.jpg']

print("=== Checking 768px candidate pool for the 15 Tail Cases ===")
for img in targets:
    gt = gt_map[img]
    v4 = v4_map[img]
    err_640 = math.dist(v4['point'], gt)
    
    cands = cand_map[img]
    
    # Check candidates by source
    full_768 = [c for c in cands if c['source'] == 'full']
    flip_768 = [c for c in cands if c['source'] == 'flip']
    tile_768 = [c for c in cands if c['source'].startswith('tile')]
    
    err_full = min((math.dist(c['point'], gt) for c in full_768), default=None)
    err_flip = min((math.dist(c['point'], gt) for c in flip_768), default=None)
    err_tile = min((math.dist(c['point'], gt) for c in tile_768), default=None)
    
    f_str = f"{err_full:.1f}px" if err_full is not None else "none"
    fl_str = f"{err_flip:.1f}px" if err_flip is not None else "none"
    t_str = f"{err_tile:.1f}px" if err_tile is not None else "none"
    
    print(f"{img}: V4_640={err_640:.1f}px | 768_full={f_str} | 768_flip={fl_str} | 768_tile={t_str}")

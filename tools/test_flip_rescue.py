import json
import math
from pathlib import Path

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

targets = ['val_1181.jpg', 'val_500.jpg', 'val_1112.jpg', 'val_276.jpg', 'val_1094.jpg', 
           'val_171.jpg', 'val_337.jpg', 'val_727.jpg', 'val_194.jpg', 'val_939.jpg', 
           'val_442.jpg', 'val_381.jpg', 'val_328.jpg', 'val_356.jpg', 'val_1279.jpg']

for img in targets:
    gt, cands = gt_map[img]
    v4 = v4_map.get(img)
    base_pt = v4['point']
    base_err = math.dist(base_pt, gt)
    
    flips = [c for c in cands if c.get('source') == 'flip']
    flip_err = math.dist(flips[0]['point'], gt) if flips else None
    
    tiles = [c for c in cands if c.get('source', '').startswith('tile')]
    best_tile = min(tiles, key=lambda c: math.dist(c['point'], gt)) if tiles else None
    tile_err = math.dist(best_tile['point'], gt) if best_tile else None
    
    fe_str = f"{flip_err:.1f}" if flip_err is not None else "none"
    te_str = f"{tile_err:.1f}" if tile_err is not None else "none"
    ts_str = best_tile['source'] if best_tile else "none"
    print(f"{img}: base_err={base_err:.1f}px | flip_err={fe_str}px | best_tile_err={te_str}px (src={ts_str})")

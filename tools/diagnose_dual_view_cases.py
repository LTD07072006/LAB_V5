import json
import math
from pathlib import Path
import numpy as np

# Load validation data
val_cache_path = Path('kaggle_outputs/fire_oof_selector_full/oof_selector_results/validation.jsonl')
val_frozen_path = Path('output/v4_resolution_tile_ablation/hybrid_progress.jsonl')
val_p0_path = Path('output/v4_research_rescue/predictions.jsonl')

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

# Target cases:
# True fire in flip (good to switch):
good_switches = ['val_1181.jpg', 'val_276.jpg', 'val_727.jpg', 'val_939.jpg', 'val_442.jpg', 'val_381.jpg', 'val_328.jpg', 'val_1279.jpg', 'val_171.jpg']
# False fire in flip (bad to switch - dangerous):
bad_switches = ['val_1131.jpg', 'val_270.jpg', 'val_553.jpg']

all_targets = [('GOOD_TO_SWITCH', good_switches), ('DANGEROUS_TO_SWITCH', bad_switches)]

for group_name, targets in all_targets:
    print(f"\n=================== {group_name} ===================")
    for img in targets:
        gt = gt_map[img]
        v4 = v4_map[img]
        base_pt = v4['point']
        base_box = v4['box']
        base_err = math.dist(base_pt, gt)
        cands = cand_map[img]
        
        flips = [c for c in cands if c.get('source') == 'flip']
        tiles = [c for c in cands if c.get('source', '').startswith('tile')]
        
        if not flips:
            print(f"{img}: No flip candidate!")
            continue
            
        flip_c = flips[0]
        flip_pt = flip_c['point']
        flip_box = flip_c['box']
        flip_err = math.dist(flip_pt, gt)
        f_dist = math.dist(base_pt, flip_pt)
        
        # Check tile support for base vs flip
        tiles_near_base = [t for t in tiles if math.dist(t['point'], base_pt) < 35.0]
        tiles_near_flip = [t for t in tiles if math.dist(t['point'], flip_pt) < 35.0]
        
        # Total tile candidates
        print(f"\nImage: {img} (GT: {gt})")
        print(f"  Base (full): pt={[round(x,1) for x in base_pt]}, err={base_err:.1f}px, conf={v4.get('conf'):.2f}, kp={v4.get('kp_conf', v4.get('kp')):.2f}, box={[round(x,1) for x in base_box]}")
        print(f"  Flip       : pt={[round(x,1) for x in flip_pt]}, err={flip_err:.1f}px, conf={flip_c.get('conf'):.2f}, kp={flip_c.get('kp_conf', flip_c.get('kp')):.2f}, box={[round(x,1) for x in flip_box]}")
        print(f"  Flip distance: {f_dist:.1f}px")
        print(f"  Tiles near Base (dist<35px): {len(tiles_near_base)} (sources: {[t['source'] for t in tiles_near_base]})")
        print(f"  Tiles near Flip (dist<35px): {len(tiles_near_flip)} (sources: {[t['source'] for t in tiles_near_flip]})")
        print(f"  All tiles count: {len(tiles)} (sources: {[t['source'] for t in tiles]})")

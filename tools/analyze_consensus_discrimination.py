import json
import math
from pathlib import Path
import numpy as np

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

# The 21 remote consensus cases from earlier
cases_improved = ['val_1112.jpg', 'val_276.jpg', 'val_727.jpg', 'val_171.jpg', 'val_442.jpg', 'val_939.jpg', 'val_328.jpg', 'val_397.jpg', 'val_1130.jpg']
cases_regressed = ['val_307.jpg', 'val_1191.jpg', 'val_687.jpg', 'val_612.jpg', 'val_770.jpg', 'val_900.jpg', 'val_1268.jpg', 'val_1207.jpg', 'val_964.jpg', 'val_1189.jpg', 'val_270.jpg', 'val_553.jpg']

for group_name, cases in [('IMPROVED (RESCUES)', cases_improved), ('REGRESSED', cases_regressed)]:
    print(f"\n=================== {group_name} ===================")
    for img in cases:
        gt = gt_map[img]
        v4 = v4_map[img]
        b_pt = v4['point']
        b_box = v4['box']
        b_conf = v4['conf']
        b_kp = v4.get('kp_conf', v4.get('kp', 0))
        b_err = math.dist(b_pt, gt)
        
        cands = cand_map[img]
        tiles = [c for c in cands if c['source'].startswith('tile')]
        fulls = [c for c in cands if c['source'] == 'full']
        flips = [c for c in cands if c['source'] == 'flip']
        
        # Tile support for base
        tiles_near_base = [t for t in tiles if math.dist(t['point'], b_pt) < 35.0]
        # Full support for base (is full 768 near base?)
        full_near_base = [f for f in fulls if math.dist(f['point'], b_pt) < 35.0]
        # Flip support for base (is flip 768 near base?)
        flip_near_base = [fl for fl in flips if math.dist(fl['point'], b_pt) < 35.0]
        
        # Dual-view agreement near base:
        base_agreed = len(full_near_base) > 0 and len(flip_near_base) > 0
        
        print(f"{img}: b_err={b_err:5.1f}px | b_conf={b_conf:.2f} | b_kp={b_kp:.2f} | "
              f"full_near_b={len(full_near_base)} | flip_near_b={len(flip_near_base)} | "
              f"tiles_near_b={len(tiles_near_base)} | base_agreed={base_agreed}")

import json
import math
from pathlib import Path

# Load P0 predictions
p0_path = Path('output/v4_research_rescue/predictions.jsonl')
p0_data = {}
with open(p0_path, 'r', encoding='utf-8') as f:
    for line in f:
        row = json.loads(line)
        p0_data[row['image']] = row['variants']['geometry']

cache_path = Path('kaggle_outputs/fire_oof_selector_full/oof_selector_results/validation.jsonl')
frozen_path = Path('output/v4_resolution_tile_ablation/hybrid_progress.jsonl')

gt_map = {}
cand_map = {}
with open(cache_path, 'r', encoding='utf-8-sig') as f:
    for line in f:
        r = json.loads(line)
        gt_map[r['image']] = r['gt_px']
        cand_map[r['image']] = r.get('candidates', [])

v4_map = {}
with open(frozen_path, 'r', encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        v4_map[r['image']] = r['full640']

for img in gt_map:
    p0_pt = p0_data[img]['prediction']['point'] if p0_data.get(img) and p0_data[img]['prediction'] else (v4_map[img]['point'] if v4_map.get(img) else None)
    p0_changed = p0_data.get(img, {}).get('changed', False)
    gt = gt_map[img]
    if p0_changed or not p0_pt or not gt:
        continue
        
    cands = cand_map.get(img, [])
    flips = [c for c in cands if c.get('source') == 'flip']
    tiles = [c for c in cands if c.get('source', '').startswith('tile')]
    if flips:
        flip_c = flips[0]
        flip_pt = flip_c['point']
        f_dist = math.dist(p0_pt, flip_pt)
        tile_support = any(math.dist(t['point'], flip_pt) < 30.0 and t.get('conf', 0) > 0.80 for t in tiles)
        if f_dist >= 100.0 and flip_c.get('conf', 0) >= 0.90 and flip_c.get('kp_conf', flip_c.get('kp', 0)) >= 0.95 and tile_support:
            before_err = math.dist(p0_pt, gt)
            after_err = math.dist(flip_pt, gt)
            print(f"{img}: before={before_err:.1f}px -> after={after_err:.1f}px | delta={after_err-before_err:+.1f}px | f_dist={f_dist:.1f}px")

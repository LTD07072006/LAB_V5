import json
import math
from pathlib import Path
import numpy as np

val_cache_path = Path('kaggle_outputs/fire_oof_selector_full/oof_selector_results/validation.jsonl')
val_frozen_path = Path('output/v4_resolution_tile_ablation/hybrid_progress.jsonl')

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

truncated = []
for img, (gt, cands) in gt_map.items():
    v4 = v4_map.get(img)
    if not v4 or not gt:
        continue
    by = v4['point'][1]
    bx = v4['point'][0]
    box = v4['box']
    bh = box[3] - box[1]
    bw = box[2] - box[0]
    dy = gt[1] - by
    dx = gt[0] - bx
    err = math.dist((bx, by), gt)
    
    if dy > 15.0 and abs(dx) <= 0.5 * bw:
        # Flame truncated downwards!
        truncated.append({
            'image': img, 'err': err, 'dy': dy, 'dx': dx, 'bh': bh, 'bw': bw,
            'v4': v4, 'cands': cands, 'gt': gt
        })

print(f"Total truly truncated cases (dy > 15px, |dx| <= 0.5*bw): {len(truncated)}")
for t in truncated:
    # Check if any candidate in cands is already down there
    cand_dys = [c['point'][1] - t['v4']['point'][1] for c in t['cands'] if c.get('point')]
    best_cand_err = min(math.dist(c['point'], t['gt']) for c in t['cands'] if c.get('point'))
    print(f"{t['image']}: base_err={t['err']:.1f}px | dy={t['dy']:.1f}px | bh={t['bh']:.1f}px | best_cand_err={best_cand_err:.1f}px")

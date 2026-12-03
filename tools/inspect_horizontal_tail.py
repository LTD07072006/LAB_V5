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

targets = ['val_1047.jpg', 'val_239.jpg', 'val_262.jpg', 'val_299.jpg', 'val_540.jpg', 'val_568.jpg', 'val_786.jpg', 'val_724.jpg']

for img in targets:
    gt, cands = gt_map[img]
    print(f"\n=== {img} (GT: {gt}) ===")
    for c in cands:
        pt = c.get('point')
        if not pt:
            continue
        err = math.dist(pt, gt)
        print(f"  src={c.get('source'):<6} | pt=({pt[0]:.1f}, {pt[1]:.1f}) | err={err:.1f}px | conf={c.get('conf'):.2f} | kp={c.get('kp_conf', c.get('kp')):.2f} | box={[round(x,1) for x in c.get('box')]}")

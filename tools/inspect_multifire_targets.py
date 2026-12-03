import json
import math
from pathlib import Path

cache_path = Path('kaggle_outputs/fire_oof_selector_full/oof_selector_results/validation.jsonl')
targets = {'val_96.jpg', 'val_1122.jpg', 'val_1133.jpg', 'val_357.jpg', 'val_1254.jpg'}

with open(cache_path, 'r', encoding='utf-8-sig') as f:
    for line in f:
        r = json.loads(line)
        if r['image'] in targets:
            gt = r['gt_px']
            print(f"\n=== {r['image']} (GT: {gt}) ===")
            for c in r.get('candidates', []):
                pt = c.get('point')
                box = [round(x, 1) for x in c.get('box', [])]
                err = math.dist(pt, gt) if (pt and gt) else None
                print(f"  src={c.get('source'):<8} conf={c.get('conf'):.2f} pt={pt} err={err:.1f}px box={box}")

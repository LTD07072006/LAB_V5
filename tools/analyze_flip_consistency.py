import json
import math
from pathlib import Path

cache_path = Path('kaggle_outputs/fire_oof_selector_full/oof_selector_results/validation.jsonl')
with open(cache_path, encoding='utf-8-sig') as f:
    rows = [json.loads(line) for line in f if line.strip()]

target_images = {
    'val_1094.jpg', 'val_1181.jpg', 'val_194.jpg', 'val_276.jpg', 
    'val_337.jpg', 'val_500.jpg', 'val_1189.jpg', 'val_489.jpg'
}

for r in rows:
    if r['image'] in target_images:
        gt = r['gt_px']
        print(f"\n=== {r['image']} (GT: {gt}) ===")
        for c in r['candidates']:
            pt = c.get('point')
            err = math.dist(pt, gt) if pt and gt else None
            src = c.get('source')
            conf = c.get('conf', 0.0)
            kp = c.get('kp_conf', c.get('kp', 0.0))
            box = [round(x, 1) for x in c.get('box', [])]
            print(f"  src={src:<8} conf={conf:.3f} kp={kp:.3f} pt={pt} err={err:.1f}px box={box}")

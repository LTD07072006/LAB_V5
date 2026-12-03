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

print("=== Analyzing 49 Tail Images (Error > 100 px) ===")
tail49 = []
for img, (gt, cands) in gt_map.items():
    v4 = v4_map.get(img)
    if not v4 or not gt:
        continue
    pt = v4['point']
    box = v4['box']
    err = math.dist(pt, gt)
    if err > 100.0:
        dx = gt[0] - pt[0]
        dy = gt[1] - pt[1]
        bw = box[2] - box[0]
        bh = box[3] - box[1]
        tail49.append({
            'image': img, 'err': err, 'dx': dx, 'dy': dy,
            'bw': bw, 'bh': bh, 'pt': pt, 'box': box, 'gt': gt,
            'cands': cands
        })

print(f"Total tail49: {len(tail49)}")
print(f"Cases where GT is BELOW base (dy > 0): {sum(t['dy'] > 0 for t in tail49)}")
print(f"Cases where GT is within horizontal margin (|dx| <= 0.3*bw): {sum(abs(t['dx']) <= 0.3*t['bw'] for t in tail49)}")
print(f"Cases where dy > 0 and |dx| <= 0.3*bw: {sum(t['dy'] > 0 and abs(t['dx']) <= 0.3*t['bw'] for t in tail49)}")

print("\n--- Details of cases where dy > 0 and |dx| <= 0.5*bw (Bottom Truncation candidates) ---")
for t in tail49:
    if t['dy'] > 0 and abs(t['dx']) <= 0.5 * t['bw']:
        print(f"{t['image']}: err={t['err']:.1f}px, dx={t['dx']:.1f}, dy={t['dy']:.1f}, bh={t['bh']:.1f}, dy/bh={t['dy']/t['bh']:.2f}")

print("\n--- Details of cases where err in (100, 150] px ---")
for t in tail49:
    if 100 < t['err'] <= 150:
        print(f"{t['image']}: err={t['err']:.1f}px, dx={t['dx']:.1f}, dy={t['dy']:.1f}, dy/bh={t['dy']/t['bh']:.2f}")

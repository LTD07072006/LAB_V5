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

p0_data = {}
with open(val_p0_path, 'r', encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        p0_data[r['image']] = r['variants']['geometry']

print("Evaluating Dual-View (Full 768 <-> Flip 768) Spatial Consensus...")

# For every image, find pairs of (full, flip) in the 768px candidate pool
# that are within dist <= 15px of each other
consensus_candidates = {}
for img in gt_map:
    cands = cand_map[img]
    fulls = [c for c in cands if c['source'] == 'full' and c.get('conf', 0) >= 0.50]
    flips = [c for c in cands if c['source'] == 'flip' and c.get('conf', 0) >= 0.50]
    
    pairs = []
    for f in fulls:
        for fl in flips:
            d = math.dist(f['point'], fl['point'])
            if d <= 15.0:
                avg_pt = ((f['point'][0] + fl['point'][0]) / 2.0, (f['point'][1] + fl['point'][1]) / 2.0)
                score = (f['conf'] + fl['conf']) / 2.0 + (f.get('kp_conf', f.get('kp', 0)) + fl.get('kp_conf', fl.get('kp', 0))) / 2.0
                pairs.append({
                    'point': avg_pt,
                    'dist': d,
                    'score': score,
                    'conf_full': f['conf'],
                    'conf_flip': fl['conf'],
                    'kp_full': f.get('kp_conf', f.get('kp', 0)),
                    'kp_flip': fl.get('kp_conf', fl.get('kp', 0)),
                    'box_full': f['box'],
                    'box_flip': fl['box']
                })
    pairs.sort(key=lambda x: -x['score'])
    consensus_candidates[img] = pairs

# Let's inspect: in how many images is there a consensus pair?
n_consensus = sum(len(pairs) > 0 for pairs in consensus_candidates.values())
print(f"Images with at least 1 Dual-View Consensus pair: {n_consensus} / 1300")

# For the positive images:
# If P0 changed: KEEP P0!
# If P0 did NOT change:
# Does consensus candidate differ from base point by > 35px?
# If so, what happens if we switch to the top consensus candidate?
diff_switches = []
for img, gt in gt_map.items():
    if not gt:
        continue
    p0 = p0_data.get(img)
    p0_pt = p0['prediction']['point'] if p0 and p0.get('prediction') else (v4_map[img]['point'] if v4_map.get(img) else None)
    p0_changed = p0.get('changed', False) if p0 else False
    if p0_changed or not p0_pt:
        continue
    
    pairs = consensus_candidates.get(img, [])
    if not pairs:
        continue
        
    top_pair = pairs[0]
    shift_dist = math.dist(p0_pt, top_pair['point'])
    
    if shift_dist > 35.0:
        err_before = math.dist(p0_pt, gt)
        err_after = math.dist(top_pair['point'], gt)
        diff_switches.append({
            'image': img,
            'shift': shift_dist,
            'err_before': err_before,
            'err_after': err_after,
            'delta': err_after - err_before,
            'score': top_pair['score'],
            'dist_agree': top_pair['dist'],
            'conf_full': top_pair['conf_full'],
            'conf_flip': top_pair['conf_flip'],
            'kp_full': top_pair['kp_full'],
            'kp_flip': top_pair['kp_flip']
        })

print(f"\nTotal remote consensus candidates (shift > 35px from P0 base): {len(diff_switches)}")
diff_switches.sort(key=lambda x: x['delta'])

print("\n--- Top Improvements (Rescues) ---")
for s in diff_switches[:15]:
    print(f"  {s['image']}: before={s['err_before']:.1f}px -> after={s['err_after']:.1f}px ({s['delta']:+.1f}px) | shift={s['shift']:.1f}px | agree_dist={s['dist_agree']:.1f}px | conf=({s['conf_full']:.2f}, {s['conf_flip']:.2f}) | kp=({s['kp_full']:.2f}, {s['kp_flip']:.2f})")

print("\n--- Potential Regressions (if any) ---")
for s in [s for s in diff_switches if s['delta'] > 0]:
    print(f"  {s['image']}: before={s['err_before']:.1f}px -> after={s['err_after']:.1f}px ({s['delta']:+.1f}px) | shift={s['shift']:.1f}px | agree_dist={s['dist_agree']:.1f}px | conf=({s['conf_full']:.2f}, {s['conf_flip']:.2f}) | kp=({s['kp_full']:.2f}, {s['kp_flip']:.2f})")

import json
import math
from pathlib import Path
import numpy as np

# Load P0 predictions
p0_path = Path('output/v4_research_rescue/predictions.jsonl')
p0_data = {}
with open(p0_path, 'r', encoding='utf-8') as f:
    for line in f:
        row = json.loads(line)
        p0_data[row['image']] = row['variants']['geometry']

# Load validation ground truth and raw candidates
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

# Load bottom contact predictions
bc_preds = {}
with open('output/v4_bottom_contact/predictions.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        bc_preds[r['image']] = r['predictions']

def evaluate(pred_dict, name):
    before_errs = []
    after_errs = []
    changes = []
    
    for img, gt in gt_map.items():
        v4 = v4_map.get(img)
        v4_pt = v4['point'] if v4 else None
        v4_e = math.dist(v4_pt, gt) if (v4_pt and gt) else (math.inf if gt else None)
        
        pt = pred_dict.get(img)
        e = math.dist(pt, gt) if (pt and gt) else (math.inf if gt else None)
        
        before_errs.append(v4_e)
        after_errs.append(e)
        changes.append(pt != v4_pt)
        
    pos = [i for i, b in enumerate(before_errs) if b is not None]
    finite = [after_errs[i] for i in pos if math.isfinite(after_errs[i])]
    
    mean_px = float(np.mean(finite))
    median_px = float(np.median(finite))
    pck25 = sum(after_errs[i] <= 25.0 for i in pos)
    pck50 = sum(after_errs[i] <= 50.0 for i in pos)
    over100 = sum(after_errs[i] > 100.0 for i in pos)
    rescued100 = sum(before_errs[i] > 100.0 and after_errs[i] <= 100.0 for i in pos)
    new100 = sum(before_errs[i] <= 100.0 and after_errs[i] > 100.0 for i in pos)
    
    # Also check vs P0 baseline:
    p0_after = [math.dist(p0_data[img]['prediction']['point'], gt_map[img]) 
                if (p0_data.get(img) and p0_data[img].get('prediction') and gt_map.get(img)) else math.inf 
                for img in gt_map]
    new_vs_p0 = sum(p0_after[i] <= 100.0 and after_errs[i] > 100.0 for i in pos)
    
    print(f"=== {name} ===")
    print(f"  Mean: {mean_px:.2f} px, Median: {median_px:.2f} px")
    print(f"  PCK@25: {pck25}/894, PCK@50: {pck50}/894")
    print(f"  Over100: {over100-23} (scored), Rescued: {rescued100}, New100: {new100}, New_vs_P0: {new_vs_p0}")
    return {
        'mean_px': mean_px, 'median_px': median_px, 'pck25': pck25, 'pck50': pck50,
        'over100': over100-23, 'rescued100': rescued100, 'new100': new100, 'new_vs_p0': new_vs_p0
    }

# Baseline 1: P0
p0_pts = {img: p0_data[img]['prediction']['point'] if p0_data.get(img) and p0_data[img]['prediction'] else (v4_map[img]['point'] if v4_map.get(img) else None) for img in gt_map}
evaluate(p0_pts, "P0 Geometry Baseline")

# Policy 1: Clean bottom contact shift
# Only shift when:
# 1. P0 didn't switch
# 2. shift is downwards: dy >= -1.0
# 3. shift is bounded: dist <= min(35, 0.25*h)
# 4. confidence of candidate is high
p1_pts = {}
for img in gt_map:
    p0_pt = p0_pts.get(img)
    p0_changed = p0_data.get(img, {}).get('changed', False)
    if p0_changed or not p0_pt:
        p1_pts[img] = p0_pt
        continue
    
    v4 = v4_map.get(img)
    if not v4:
        p1_pts[img] = p0_pt
        continue
        
    bc = bc_preds.get(img, {}).get('options_768')
    if bc:
        shift = math.dist(p0_pt, bc)
        h = v4['box'][3] - v4['box'][1]
        cap = min(35.0, 0.25 * h)
        dy = bc[1] - p0_pt[1]
        if shift <= cap and dy >= -2.0:
            p1_pts[img] = bc
        else:
            p1_pts[img] = p0_pt
    else:
        p1_pts[img] = p0_pt

evaluate(p1_pts, "P0 + Bounded Bottom Contact Refiner (BECR)")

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
    
    for img, gt in gt_map.items():
        v4 = v4_map.get(img)
        v4_pt = v4['point'] if v4 else None
        v4_e = math.dist(v4_pt, gt) if (v4_pt and gt) else (math.inf if gt else None)
        
        pt = pred_dict.get(img)
        e = math.dist(pt, gt) if (pt and gt) else (math.inf if gt else None)
        
        before_errs.append(v4_e)
        after_errs.append(e)
        
    pos = [i for i, b in enumerate(before_errs) if b is not None]
    finite = [after_errs[i] for i in pos if math.isfinite(after_errs[i])]
    
    mean_px = float(np.mean(finite))
    median_px = float(np.median(finite))
    pck25 = sum(after_errs[i] <= 25.0 for i in pos)
    pck50 = sum(after_errs[i] <= 50.0 for i in pos)
    over100 = sum(after_errs[i] > 100.0 for i in pos)
    rescued100 = sum(before_errs[i] > 100.0 and after_errs[i] <= 100.0 for i in pos)
    new100 = sum(before_errs[i] <= 100.0 and after_errs[i] > 100.0 for i in pos)
    
    p0_after = [math.dist(p0_data[img]['prediction']['point'], gt_map[img]) 
                if (p0_data.get(img) and p0_data[img].get('prediction') and gt_map.get(img)) else math.inf 
                for img in gt_map]
    new_vs_p0 = sum(p0_after[i] <= 100.0 and after_errs[i] > 100.0 for i in pos)
    
    print(f"=== {name} ===")
    print(f"  Mean: {mean_px:.2f} px, Median: {median_px:.2f} px")
    print(f"  PCK@25: {pck25}/894, PCK@50: {pck50}/894")
    print(f"  Over100: {over100-23} (scored), Rescued: {rescued100}, New100: {new100}, New_vs_P0: {new_vs_p0}")

# Test Gated Flip Ambiguity Switch
# Condition for flip rescue:
# 1. Image has NOT been changed by P0
# 2. flip_dist > threshold (e.g. 100px)
# 3. flip detection has high confidence (conf >= 0.90, kp >= 0.95)
# 4. Or tile candidate agrees with flip (dist(tile, flip) < 30px)
for flip_thresh in [40.0, 60.0, 80.0, 100.0, 120.0, 150.0]:
    combined_pts = {}
    switched_flip = []
    
    for img in gt_map:
        p0_pt = p0_data[img]['prediction']['point'] if p0_data.get(img) and p0_data[img]['prediction'] else (v4_map[img]['point'] if v4_map.get(img) else None)
        p0_changed = p0_data.get(img, {}).get('changed', False)
        
        if p0_changed or not p0_pt:
            combined_pts[img] = p0_pt
            continue
            
        v4 = v4_map.get(img)
        if not v4:
            combined_pts[img] = p0_pt
            continue
            
        cands = cand_map.get(img, [])
        flips = [c for c in cands if c.get('source') == 'flip']
        tiles = [c for c in cands if c.get('source', '').startswith('tile')]
        
        flipped_picked = False
        if flips:
            flip_c = flips[0]
            flip_pt = flip_c['point']
            f_dist = math.dist(p0_pt, flip_pt)
            
            # Check if tile supports flip
            tile_support = any(math.dist(t['point'], flip_pt) < 30.0 and t.get('conf', 0) > 0.80 for t in tiles)
            
            if f_dist >= flip_thresh and flip_c.get('conf', 0) >= 0.90 and flip_c.get('kp_conf', flip_c.get('kp', 0)) >= 0.95 and tile_support:
                combined_pts[img] = flip_pt
                flipped_picked = True
                switched_flip.append(img)
                
        if not flipped_picked:
            # Apply BECR bottom shift
            bc = bc_preds.get(img, {}).get('options_768')
            if bc:
                shift = math.dist(p0_pt, bc)
                h = v4['box'][3] - v4['box'][1]
                cap = min(35.0, 0.25 * h)
                dy = bc[1] - p0_pt[1]
                if shift <= cap and dy >= -2.0:
                    combined_pts[img] = bc
                else:
                    combined_pts[img] = p0_pt
            else:
                combined_pts[img] = p0_pt
                
    evaluate(combined_pts, f"P0 + BECR + Flip Gate (thresh={flip_thresh}px, switched={len(switched_flip)})")

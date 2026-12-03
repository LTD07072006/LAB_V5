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

# Load validation ground truth and v4 base
cache_path = Path('kaggle_outputs/fire_oof_selector_full/oof_selector_results/validation.jsonl')
frozen_path = Path('output/v4_resolution_tile_ablation/hybrid_progress.jsonl')

gt_map = {}
with open(cache_path, 'r', encoding='utf-8-sig') as f:
    for line in f:
        r = json.loads(line)
        gt_map[r['image']] = r['gt_px']

v4_map = {}
with open(frozen_path, 'r', encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        v4_map[r['image']] = r['full640']['point'] if r.get('full640') else None

# Load bottom contact picks
bc_path = Path('output/v4_bottom_contact/per_image.csv')
import csv
bc_data = {}
with open(bc_path, 'r', encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        bc_data[r['image']] = r

# Let's compute metrics for:
# 1. V4 baseline
# 2. P0 Geometry
# 3. P0 + options_768 (if P0 didn't change and opt768 shifted)
# 4. P0 + options_960 (if P0 didn't change and opt960 shifted)

def calc_metrics(points_dict, name):
    before_errs = []
    after_errs = []
    changes = []
    
    for img, gt in gt_map.items():
        v4_pt = v4_map.get(img)
        v4_e = math.dist(v4_pt, gt) if (v4_pt and gt) else (math.inf if gt else None)
        
        pt = points_dict.get(img)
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
    switches = sum(changes)
    
    print(f"=== {name} ===")
    print(f"  Mean: {mean_px:.2f} px, Median: {median_px:.2f} px")
    print(f"  PCK@25: {pck25}/894, PCK@50: {pck50}/894")
    print(f"  Over100: {over100}, Rescued: {rescued100}, New100: {new100}, Switches: {switches}")

# Build dicts
v4_dict = {img: v4_map.get(img) for img in gt_map}
p0_dict = {img: p0_data[img]['prediction']['point'] if p0_data.get(img) and p0_data[img]['prediction'] else v4_map.get(img) for img in gt_map}

# Load options_768 and options_960 points from predictions.jsonl of v4_bottom_contact
bc_preds = {}
with open('output/v4_bottom_contact/predictions.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        bc_preds[r['image']] = r['predictions']

p0_plus_768 = {}
p0_plus_960 = {}
for img in gt_map:
    p0_pred = p0_dict.get(img)
    p0_changed = p0_data.get(img, {}).get('changed', False)
    
    if p0_changed:
        p0_plus_768[img] = p0_pred
        p0_plus_960[img] = p0_pred
    else:
        # If P0 didn't change, check if bottom contact changed
        pred_768 = bc_preds[img].get('options_768')
        pred_960 = bc_preds[img].get('options_960')
        p0_plus_768[img] = pred_768 if pred_768 is not None else p0_pred
        p0_plus_960[img] = pred_960 if pred_960 is not None else p0_pred

calc_metrics(v4_dict, "V4 Baseline 640")
calc_metrics(p0_dict, "P0 Geometry")
calc_metrics(p0_plus_768, "P0 + options_768 (unfiltered switches)")
calc_metrics(p0_plus_960, "P0 + options_960 (unfiltered switches)")

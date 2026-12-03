import json
import joblib
import cv2
import math
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, 'tools')
import v4_pairwise_verifier as v
from evaluate_unified_verifier import inputs, label_inputs

# Load model
model_path = Path('output/v4_research_rescue/pairwise_verifier.joblib')
state = joblib.load(model_path)
geom_model = state['variants']['geometry']['model']
policy = state['variants']['geometry']['lock']['policy']

# Load data
cache = v.CACHE / 'validation.jsonl'
frozen, raw = inputs(cache)
labels = label_inputs(cache)
val_img_dir = v.DATA / 'val/images'

print("Analyzing P0 predictions across all 1300 validation images...")
# Let's inspect all candidates across all images
all_candidates_scored = []

for name, base in frozen.items():
    gt = labels[name][0]
    img = cv2.imread(str(val_img_dir / name))
    pool = raw[name]
    pairs = v.pair_features(img, base, pool)
    if not pairs.options:
        continue
    scores = v.score(pairs, geom_model)
    gain, damage, correct = scores
    
    e_base = math.dist(base.point, gt) if gt else None
    
    for i, c in enumerate(pairs.options):
        e_cand = math.dist(c.point, gt) if gt else None
        all_candidates_scored.append({
            'image': name,
            'source': c.source,
            'base_err': e_base,
            'cand_err': e_cand,
            'actual_gain': (e_base - e_cand) if (e_base is not None and e_cand is not None) else None,
            'pred_gain': float(gain[i]),
            'pred_damage': float(damage[i]),
            'pred_correct': float(correct[i]),
            'cand_conf': c.confidence,
            'cand_kp': c.keypoint_confidence,
            'iou': float(v.iou(base.box, c.box))
        })

print(f"Total candidate pairs evaluated: {len(all_candidates_scored)}")

# Let's check candidates where pred_damage <= 0.15 and pred_gain >= 25.0
safe_gain_cands = [c for c in all_candidates_scored if c['pred_damage'] <= 0.15 and c['pred_gain'] >= 25.0]
print(f"Candidates with pred_damage <= 0.15 and pred_gain >= 25.0: {len(safe_gain_cands)}")

# Group by image
by_image = {}
for c in safe_gain_cands:
    by_image.setdefault(c['image'], []).append(c)

print(f"Unique images with such candidates: {len(by_image)}")

# How many would be rescues vs regressions if we select best candidate by pred_gain?
rescues = []
regressions = []
neutrals = []

for img, cands in by_image.items():
    best_c = max(cands, key=lambda c: c['pred_gain'])
    b_err = best_c['base_err']
    c_err = best_c['cand_err']
    if b_err is None or c_err is None:
        continue
    if b_err > 100.0 and c_err <= 100.0:
        rescues.append((img, b_err, c_err, best_c))
    elif b_err <= 100.0 and c_err > 100.0:
        regressions.append((img, b_err, c_err, best_c))
    else:
        neutrals.append((img, b_err, c_err, best_c))

print(f"\nIf selecting candidate with pred_damage <= 0.15 and pred_gain >= 25.0:")
print(f"  Rescues (>100 -> <=100): {len(rescues)}")
for r in rescues:
    print(f"    {r[0]}: {r[1]:.1f} -> {r[2]:.1f}px (src={r[3]['source']}, pred_gain={r[3]['pred_gain']:.1f}, pred_dmg={r[3]['pred_damage']:.3f}, pred_corr={r[3]['pred_correct']:.3f}, iou={r[3]['iou']:.2f})")

print(f"\n  Regressions (<=100 -> >100): {len(regressions)}")
for r in regressions:
    print(f"    {r[0]}: {r[1]:.1f} -> {r[2]:.1f}px (src={r[3]['source']}, pred_gain={r[3]['pred_gain']:.1f}, pred_dmg={r[3]['pred_damage']:.3f}, pred_corr={r[3]['pred_correct']:.3f}, iou={r[3]['iou']:.2f})")

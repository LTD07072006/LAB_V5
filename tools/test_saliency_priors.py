import json
import math
from pathlib import Path
import sys
sys.path.insert(0, 'tools')
import v4_pairwise_verifier as v
from evaluate_unified_verifier import inputs, label_inputs

cache = v.CACHE / 'validation.jsonl'
frozen, raw = inputs(cache)
labels = label_inputs(cache)

# Let's inspect images with multiple confident candidates (e.g. > 1 candidate with conf >= 0.50)
multi_cand_images = []
for name, base in frozen.items():
    pool = raw[name]
    good_cands = [c for c in pool if c.confidence >= 0.50 and c.keypoint_confidence >= 0.80]
    # Check if there are candidates far apart (> 50px)
    far_pairs = False
    for i in range(len(good_cands)):
        for j in range(i+1, len(good_cands)):
            if math.dist(good_cands[i].point, good_cands[j].point) > 50.0:
                far_pairs = True
                break
        if far_pairs:
            break
    if far_pairs:
        multi_cand_images.append(name)

print(f"Total images with multiple distant confident fires: {len(multi_cand_images)}/1300")

# For these multi-fire images, let's see what criteria aligns best with ground-truth
# Criteria 1: Highest confidence
# Criteria 2: Largest area
# Criteria 3: Lowest point (max y)
# Criteria 4: Highest area * confidence
c1_wins = 0
c2_wins = 0
c3_wins = 0
c4_wins = 0

for name in multi_cand_images:
    gt = labels[name][0]
    if not gt:
        continue
    pool = raw[name]
    good = [c for c in pool if c.confidence >= 0.40]
    if len(good) < 2:
        continue
        
    best_c1 = max(good, key=lambda c: c.confidence)
    best_c2 = max(good, key=lambda c: v.area(c.box))
    best_c3 = max(good, key=lambda c: c.point[1])
    best_c4 = max(good, key=lambda c: v.area(c.box) * c.confidence)
    
    e1 = math.dist(best_c1.point, gt)
    e2 = math.dist(best_c2.point, gt)
    e3 = math.dist(best_c3.point, gt)
    e4 = math.dist(best_c4.point, gt)
    
    min_e = min(e1, e2, e3, e4)
    if e1 == min_e: c1_wins += 1
    if e2 == min_e: c2_wins += 1
    if e3 == min_e: c3_wins += 1
    if e4 == min_e: c4_wins += 1

print(f"Winner alignment across {len(multi_cand_images)} multi-fire scenes:")
print(f"  Confidence: {c1_wins}")
print(f"  Box Area: {c2_wins}")
print(f"  Lowest Point (y_max - Gravity/Floor): {c3_wins}")
print(f"  Area * Conf: {c4_wins}")

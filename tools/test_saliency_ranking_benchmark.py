import json
import math
from pathlib import Path
import sys
sys.path.insert(0, 'tools')
import joblib
import cv2
import numpy as np
import v4_pairwise_verifier as v
from evaluate_unified_verifier import inputs, label_inputs

# Load validation cache and labels
cache = v.CACHE / 'validation.jsonl'
frozen, raw = inputs(cache)
labels = label_inputs(cache)
val_img_dir = v.DATA / 'val/images'

# Load P0 model
state = joblib.load('output/v4_research_rescue/pairwise_verifier.joblib')
geom_model = state['variants']['geometry']['model']
p0_policy = state['variants']['geometry']['lock']['policy']

# Load bottom contact predictions
bc_preds = {}
with open('output/v4_bottom_contact/predictions.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        bc_preds[r['image']] = r['predictions']

print("Evaluating Step 1: Primary Fire Saliency Ranking across 1300 validation images...")

def saliency_score(c, img_h, img_w):
    area = v.area(c.box)
    norm_area = area / (img_w * img_h)
    norm_y = c.point[1] / img_h
    # Saliency formula:
    # S = Conf * (1.0 + 0.5 * log(1 + Area/1000)) * (1.0 + 0.3 * norm_y) * Kp_conf
    # Floor bias: higher norm_y (closer to floor) gets a bonus
    # Area bias: larger area gets a bonus
    area_factor = math.log1p(area / 500.0)
    score = c.confidence * c.keypoint_confidence * (1.0 + 0.25 * area_factor) * (1.0 + 0.35 * norm_y)
    return score

# Let's test on the 1300 images
before_errs = []
after_errs_prev_best = []
after_errs_saliency = []
switches_saliency = []

min_c = 0.40
min_gain = 50.0
max_dmg = 0.15

target_audit_images = {'val_96.jpg', 'val_1122.jpg', 'val_1133.jpg', 'val_357.jpg', 'val_1254.jpg'}

for name, base in frozen.items():
    gt = labels[name][0]
    b_err = math.dist(base.point, gt) if (base and gt) else (math.inf if gt else None)
    pool = raw[name]
    img = cv2.imread(str(val_img_dir / name))
    H, W = img.shape[:2]
    
    # --- Previous Best Pipeline (Turn 1) ---
    pairs = v.pair_features(img, base, pool)
    scores = v.score(pairs, geom_model)
    gain, damage, correct = scores
    p0_idx = v.select_index(pairs, scores, p0_policy)
    prev_pick = pairs.options[p0_idx] if p0_idx is not None else base
    is_switch_prev = (prev_pick != base)
    
    full_cands = [c for c in pool if c.source == 'full']
    flip_cands = [c for c in pool if c.source == 'flip']
    
    remote_candidates = []
    for cf in full_cands:
        for cl in flip_cands:
            d_ff = math.dist(cf.point, cl.point)
            if d_ff > 10.0:
                continue
            c_min = min(cf.confidence, cl.confidence)
            kp_min = min(cf.keypoint_confidence, cl.keypoint_confidence)
            if c_min < min_c or kp_min < 0.85:
                continue
            avg_pt = ((cf.point[0] + cl.point[0])/2, (cf.point[1] + cl.point[1])/2)
            
            if base is None:
                remote_candidates.append({
                    'cand': cf,
                    'point': avg_pt,
                    'box': cf.box,
                    'source': 'dual_view_rescue_missing',
                    'conf': c_min,
                    'gain': 999.0,
                    'dmg': 0.0,
                    'd_ff': d_ff
                })
            else:
                d_base = math.dist(avg_pt, base.point)
                if d_base >= 50.0:
                    p_idx = next((i for i, opt in enumerate(pairs.options) if opt.source == 'full' and math.dist(opt.point, cf.point) < 2.0), None)
                    if p_idx is not None:
                        p_gain = gain[p_idx]
                        p_dmg = damage[p_idx]
                        if p_gain >= min_gain and p_dmg <= max_dmg:
                            remote_candidates.append({
                                'cand': cf,
                                'point': avg_pt,
                                'box': cf.box,
                                'source': 'dual_view_rescue_remote',
                                'conf': c_min,
                                'gain': p_gain,
                                'dmg': p_dmg,
                                'd_ff': d_ff
                            })
                            
    if remote_candidates:
        best_rc = max(remote_candidates, key=lambda rc: (rc['gain'], -rc['dmg']))
        prev_pick = v.Detection(
            point=best_rc['point'],
            box=best_rc['box'],
            confidence=best_rc['conf'],
            keypoint_confidence=0.95,
            source=best_rc['source']
        )
        is_switch_prev = True
        
    prev_pt = prev_pick.point if prev_pick else None
    if not is_switch_prev and prev_pick is not None:
        bc = bc_preds.get(name, {}).get('options_768')
        if bc:
            shift = math.dist(prev_pt, bc)
            h = prev_pick.box[3] - prev_pick.box[1]
            cap = min(35.0, 0.25 * h)
            dy = bc[1] - prev_pt[1]
            if shift <= cap and dy >= -2.0:
                prev_pt = bc
    e_prev = math.dist(prev_pt, gt) if (prev_pt and gt) else (math.inf if gt else None)
    
    # --- Now test Saliency Ranking for Step 1 ---
    # When multiple remote candidates exist or when base is missing, rank by saliency!
    sal_pick = pairs.options[p0_idx] if p0_idx is not None else base
    is_switch_sal = (sal_pick != base)
    
    if remote_candidates:
        # Instead of raw gain alone, incorporate saliency score
        best_sal = max(remote_candidates, key=lambda rc: saliency_score(rc['cand'], H, W))
        sal_pick = v.Detection(
            point=best_sal['point'],
            box=best_sal['box'],
            confidence=best_sal['conf'],
            keypoint_confidence=0.95,
            source=best_sal['source']
        )
        is_switch_sal = True
        
    sal_pt = sal_pick.point if sal_pick else None
    if not is_switch_sal and sal_pick is not None:
        bc = bc_preds.get(name, {}).get('options_768')
        if bc:
            shift = math.dist(sal_pt, bc)
            h = sal_pick.box[3] - sal_pick.box[1]
            cap = min(35.0, 0.25 * h)
            dy = bc[1] - sal_pt[1]
            if shift <= cap and dy >= -2.0:
                sal_pt = bc
    e_sal = math.dist(sal_pt, gt) if (sal_pt and gt) else (math.inf if gt else None)
    
    before_errs.append(b_err)
    after_errs_prev_best.append(e_prev)
    after_errs_saliency.append(e_sal)
    switches_saliency.append(sal_pt != (base.point if base else None))
    
    if name in target_audit_images:
        print(f"Target {name}: Base={b_err:.1f}px, Prev={e_prev:.1f}px, Saliency={e_sal:.1f}px")

m_prev = v.metric_values(before_errs, after_errs_prev_best, [True]*len(before_errs))
m_sal = v.metric_values(before_errs, after_errs_saliency, switches_saliency)

print("\n=== COMPARISON ===")
print(f"Prev Best (Turn 1): Mean={m_prev['mean_px']:.2f}px, Med={m_prev['median_px']:.2f}px, PCK25={m_prev['pck25']}, PCK50={m_prev['pck50']}, >100={m_prev['over100']}, Rescued={m_prev['rescued100']}, New100={m_prev['new100']}")
print(f"With Saliency:      Mean={m_sal['mean_px']:.2f}px, Med={m_sal['median_px']:.2f}px, PCK25={m_sal['pck25']}, PCK50={m_sal['pck50']}, >100={m_sal['over100']}, Rescued={m_sal['rescued100']}, New100={m_sal['new100']}")

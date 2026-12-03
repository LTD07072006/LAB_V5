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

# Load P0 model
state = joblib.load('output/v4_research_rescue/pairwise_verifier.joblib')
geom_model = state['variants']['geometry']['model']
p0_policy = state['variants']['geometry']['lock']['policy']

# Load validation cache and labels
cache = v.CACHE / 'validation.jsonl'
frozen, raw = inputs(cache)
labels = label_inputs(cache)
val_img_dir = v.DATA / 'val/images'

print("Running Dual-View + Flip Consistency + P0 Fusion across all 1300 validation images...")

# We will test multiple configurations:
# Config 0: Baseline (V4 640)
# Config 1: P0 Geometry Locked Policy alone
# Config 2: Dual-View Remote Rescue alone
# Config 3: P0 + Dual-View Remote Rescue
# Config 4: P0 + Dual-View Remote Rescue + BECR (Bounded Bottom Shift)

# First, precompute P0 choices and scores for all images
p0_chosen = {}
p0_scores_all = {}
image_pairs_all = {}

for name, base in frozen.items():
    pool = raw[name]
    img = cv2.imread(str(val_img_dir / name))
    pairs = v.pair_features(img, base, pool)
    scores = v.score(pairs, geom_model)
    image_pairs_all[name] = (pairs, scores)
    
    idx = v.select_index(pairs, scores, p0_policy)
    p0_chosen[name] = pairs.options[idx] if idx is not None else base

print("P0 precomputations complete.")

# Let's test different criteria for Dual-View Remote Rescue
# Criteria to test:
# A candidate is an eligible Dual-View Consensus Rescue if:
# 1. It belongs to a (full, flip) pair with dist(full, flip) <= 10.0 px
# 2. min(full.conf, flip.conf) >= min_c (e.g. 0.50, 0.60)
# 3. min(full.kp_conf, flip.kp_conf) >= 0.85
# 4. Either:
#    - Base is None (missing base rescue)
#    - OR (pred_gain >= min_gain and pred_damage <= max_damage and dist(cand, base) >= 50.0)

results_grid = []

for min_c in [0.40, 0.50, 0.60, 0.70]:
    for min_gain in [50.0, 100.0, 150.0]:
        for max_dmg in [0.12, 0.15, 0.18]:
            before_errs = []
            after_errs = []
            switched_flags = []
            rescued_images = []
            regression_images = []
            
            for name, base in frozen.items():
                gt = labels[name][0]
                b_err = math.dist(base.point, gt) if (base and gt) else (math.inf if gt else None)
                pool = raw[name]
                pairs, scores = image_pairs_all[name]
                gain, damage, correct = scores
                
                # Start with P0's decision
                current_pick = p0_chosen[name]
                is_p0_switch = (current_pick != base)
                
                # Check for Dual-View consensus remote rescue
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
                            # Missing base rescue
                            remote_candidates.append({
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
                                # Find score in pairs for cf or cl
                                # Match cf in pairs.options
                                p_idx = next((i for i, opt in enumerate(pairs.options) if opt.source == 'full' and math.dist(opt.point, cf.point) < 2.0), None)
                                if p_idx is not None:
                                    p_gain = gain[p_idx]
                                    p_dmg = damage[p_idx]
                                    if p_gain >= min_gain and p_dmg <= max_dmg:
                                        remote_candidates.append({
                                            'point': avg_pt,
                                            'box': cf.box,
                                            'source': 'dual_view_rescue_remote',
                                            'conf': c_min,
                                            'gain': p_gain,
                                            'dmg': p_dmg,
                                            'd_ff': d_ff
                                        })
                
                final_d = current_pick
                switched = is_p0_switch
                if remote_candidates:
                    # Pick highest gain with lowest damage
                    best_rc = max(remote_candidates, key=lambda rc: (rc['gain'], -rc['dmg']))
                    final_d = v.Detection(
                        point=best_rc['point'],
                        box=best_rc['box'],
                        confidence=best_rc['conf'],
                        keypoint_confidence=0.95,
                        source=best_rc['source']
                    )
                    switched = True
                
                fin_pt = final_d.point if final_d else None
                f_err = math.dist(fin_pt, gt) if (fin_pt and gt) else (math.inf if gt else None)
                
                before_errs.append(b_err)
                after_errs.append(f_err)
                switched_flags.append(switched)
                
                if b_err is not None and f_err is not None:
                    if b_err > 100.0 and f_err <= 100.0:
                        rescued_images.append(name)
                    elif b_err <= 100.0 and f_err > 100.0:
                        regression_images.append(name)
                        
            m = v.metric_values(before_errs, after_errs, switched_flags)
            if m['new100'] == 0:
                results_grid.append({
                    'min_c': min_c, 'min_gain': min_gain, 'max_dmg': max_dmg,
                    'm': m, 'rescued': len(rescued_images), 'regressed': len(regression_images),
                    'rescued_list': rescued_images
                })

print(f"\n--- GRID SEARCH: Configurations with new100 == 0 ({len(results_grid)} found) ---")
results_grid.sort(key=lambda r: (-r['rescued'], r['m']['mean_px']))
for r in results_grid[:15]:
    m = r['m']
    print(f"min_c={r['min_c']:.2f}, gain={r['min_gain']:.1f}, dmg={r['max_dmg']:.2f} | Mean={m['mean_px']:.2f}px, Median={m['median_px']:.2f}px, PCK25={m['pck25']}, PCK50={m['pck50']}, Over100={m['over100']}, Rescued={m['rescued100']}, New100={m['new100']}, Switches={m['switches']}")

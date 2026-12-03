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

# Load bottom contact predictions
bc_preds = {}
with open('output/v4_bottom_contact/predictions.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        bc_preds[r['image']] = r['predictions']

print("Running Full Integrated Pipeline (Dual-View Consensus + P0 + BECR)...")

# Dual-view rescue parameters
min_c = 0.40
min_gain = 50.0
max_dmg = 0.15

before_errs = []
after_errs_dv = []
after_errs_dv_becr = []
switched_dv = []
switched_all = []

rescued_dv = []
rescued_dv_becr = []
new100_dv = []
new100_dv_becr = []

final_predictions = {}

for name, base in frozen.items():
    gt = labels[name][0]
    b_err = math.dist(base.point, gt) if (base and gt) else (math.inf if gt else None)
    pool = raw[name]
    img = cv2.imread(str(val_img_dir / name))
    
    # 1. P0 Scoring
    pairs = v.pair_features(img, base, pool)
    scores = v.score(pairs, geom_model)
    gain, damage, correct = scores
    p0_idx = v.select_index(pairs, scores, p0_policy)
    current_pick = pairs.options[p0_idx] if p0_idx is not None else base
    is_switch = (current_pick != base)
    
    # 2. Dual-View Consensus Remote Rescue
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
        current_pick = v.Detection(
            point=best_rc['point'],
            box=best_rc['box'],
            confidence=best_rc['conf'],
            keypoint_confidence=0.95,
            source=best_rc['source']
        )
        is_switch = True
        
    dv_pt = current_pick.point if current_pick else None
    err_dv = math.dist(dv_pt, gt) if (dv_pt and gt) else (math.inf if gt else None)
    
    # 3. BECR refinement (Bottom-Extended Contact Refinement)
    # Only apply BECR if not switched by P0 or Dual-View remote rescue, and has good box
    final_pt = dv_pt
    if not is_switch and current_pick is not None:
        bc = bc_preds.get(name, {}).get('options_768')
        if bc:
            shift = math.dist(dv_pt, bc)
            h = current_pick.box[3] - current_pick.box[1]
            cap = min(35.0, 0.25 * h)
            dy = bc[1] - dv_pt[1]
            if shift <= cap and dy >= -2.0:
                final_pt = bc
                
    err_dv_becr = math.dist(final_pt, gt) if (final_pt and gt) else (math.inf if gt else None)
    
    before_errs.append(b_err)
    after_errs_dv.append(err_dv)
    after_errs_dv_becr.append(err_dv_becr)
    switched_dv.append(is_switch)
    switched_all.append(final_pt != (base.point if base else None))
    
    final_predictions[name] = {
        'point': final_pt,
        'box': current_pick.box if current_pick else None,
        'switched': is_switch,
        'err': err_dv_becr
    }

m_base = v.metric_values(before_errs, before_errs, [False]*len(before_errs))
m_dv = v.metric_values(before_errs, after_errs_dv, switched_dv)
m_dv_becr = v.metric_values(before_errs, after_errs_dv_becr, switched_all)

print("="*60)
print("=== PIPELINE EVALUATION SUMMARY (1,300 validation images) ===")
print("="*60)

def print_row(label, m):
    print(f"{label:<32} | Mean: {m['mean_px']:.2f}px | Med: {m['median_px']:.2f}px | PCK25: {m['pck25']}/894 | PCK50: {m['pck50']}/894 | >100: {m['over100']} | Rescued: {m['rescued100']} | New100: {m['new100']} | Sw: {m['switches']}")

print_row("V4 640 Baseline", m_base)
print_row("P0 + Dual-View Flip Consensus", m_dv)
print_row("P0 + Dual-View + BECR (Full)", m_dv_becr)
print("="*60)

# Save results for artifact/inspection
out_dir = Path('output/v4_dual_view_pipeline')
out_dir.mkdir(parents=True, exist_ok=True)
with open(out_dir / 'metrics.json', 'w', encoding='utf-8') as f:
    json.dump({
        'baseline': m_base,
        'p0_dual_view': m_dv,
        'p0_dual_view_becr': m_dv_becr
    }, f, indent=2)

with open(out_dir / 'predictions.jsonl', 'w', encoding='utf-8') as f:
    for k, val in final_predictions.items():
        f.write(json.dumps({'image': k, **val}) + '\n')

print(f"Results saved to {out_dir}/metrics.json and predictions.jsonl")

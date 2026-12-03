import json, math, numpy as np
from pathlib import Path
import sys
sys.path.insert(0, 'tools')
import v4_pairwise_verifier as v
from evaluate_unified_verifier import inputs, label_inputs

cache = v.CACHE / 'validation.jsonl'
frozen, raw = inputs(cache)
labels = label_inputs(cache)

# What if our base is Full 768 (not 640), and we only use Flip 768 as consistency check?
pure768_errs = []
pure768_consensus_errs = []
b_errs = []

for name in frozen:
    gt = labels[name][0]
    base = frozen[name]
    b_err = math.dist(base.point, gt) if (base and gt) else (math.inf if gt else None)
    
    full_cands = [c for c in raw[name] if c.source == 'full']
    flip_cands = [c for c in raw[name] if c.source == 'flip']
    
    best_full = max(full_cands, key=lambda c: c.confidence) if full_cands else None
    f_err = math.dist(best_full.point, gt) if (best_full and gt) else (math.inf if gt else None)
    
    # Consensus at 768:
    # If full and flip agree within 10px, use average point
    # If not, what should we do?
    cons_pt = best_full.point if best_full else None
    if best_full and flip_cands:
        matching_flips = [fl for fl in flip_cands if math.dist(best_full.point, fl.point) <= 15.0]
        if matching_flips:
            best_fl = max(matching_flips, key=lambda c: c.confidence)
            cons_pt = ((best_full.point[0] + best_fl.point[0])/2, (best_full.point[1] + best_fl.point[1])/2)
            
    c_err = math.dist(cons_pt, gt) if (cons_pt and gt) else (math.inf if gt else None)
    
    b_errs.append(b_err)
    pure768_errs.append(f_err)
    pure768_consensus_errs.append(c_err)

m_640 = v.metric_values(b_errs, b_errs, [False]*len(b_errs))
m_768 = v.metric_values(b_errs, pure768_errs, [True]*len(b_errs))
m_768_cons = v.metric_values(b_errs, pure768_consensus_errs, [True]*len(b_errs))

print("=== 640px Base ===")
print(f"Mean: {m_640['mean_px']:.2f}px, Med: {m_640['median_px']:.2f}px, PCK25: {m_640['pck25']}, >100: {m_640['over100']}")

print("\n=== Pure 768px Full Alone ===")
print(f"Mean: {m_768['mean_px']:.2f}px, Med: {m_768['median_px']:.2f}px, PCK25: {m_768['pck25']}, >100: {m_768['over100']}, Rescued: {m_768['rescued100']}, New100: {m_768['new100']}")

print("\n=== Pure 768px + Flip Consensus ===")
print(f"Mean: {m_768_cons['mean_px']:.2f}px, Med: {m_768_cons['median_px']:.2f}px, PCK25: {m_768_cons['pck25']}, >100: {m_768_cons['over100']}, Rescued: {m_768_cons['rescued100']}, New100: {m_768_cons['new100']}")

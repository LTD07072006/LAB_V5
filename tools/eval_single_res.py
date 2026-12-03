import json, math, numpy as np
from pathlib import Path
import sys
sys.path.insert(0, 'tools')
import v4_pairwise_verifier as v
from evaluate_unified_verifier import inputs, label_inputs

cache = v.CACHE / 'validation.jsonl'
frozen, raw = inputs(cache)
labels = label_inputs(cache)

b_errs = []
full768_errs = []

for name in frozen:
    gt = labels[name][0]
    base = frozen[name]
    b_err = math.dist(base.point, gt) if (base and gt) else (math.inf if gt else None)
    
    full_cands = [c for c in raw[name] if c.source == 'full']
    best_full = max(full_cands, key=lambda c: c.confidence) if full_cands else None
    
    f_err = math.dist(best_full.point, gt) if (best_full and gt) else (math.inf if gt else None)
    
    b_errs.append(b_err)
    full768_errs.append(f_err)

m_640 = v.metric_values(b_errs, b_errs, [False]*len(b_errs))
m_768 = v.metric_values(b_errs, full768_errs, [True]*len(b_errs))

print("=== V4 640px Alone ===")
print(f"Mean: {m_640['mean_px']:.2f}px, Med: {m_640['median_px']:.2f}px, PCK25: {m_640['pck25']}/894, PCK50: {m_640['pck50']}/894, >100: {m_640['over100']}, Missing: {m_640['missing']}")

print("\n=== FULL 768px Alone (Đơn độ phân giải 768px) ===")
print(f"Mean: {m_768['mean_px']:.2f}px, Med: {m_768['median_px']:.2f}px, PCK25: {m_768['pck25']}/894, PCK50: {m_768['pck50']}/894, >100: {m_768['over100']}, Missing: {m_768['missing']}")
print(f"Rescued (>100 -> <=100): {m_768['rescued100']}, New100 (<=100 -> >100): {m_768['new100']}")

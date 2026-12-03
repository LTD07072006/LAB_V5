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

base_conf_max = 0.40
min_cluster_conf = 0.40
conf_margin = 0.10

before_errors = []
after_errors = []
changed_list = []
switch_details = []

for name, base in frozen.items():
    gt = labels[name][0]
    b_err = math.dist(base.point, gt) if (base and gt) else (math.inf if gt else None)
    pool = raw[name]
    
    base_c = base.confidence if base else 0.0
    switched = False
    final_pt = base.point if base else None
    
    if base is None or base_c < base_conf_max:
        full_cands = [c for c in pool if c.source == 'full']
        flip_cands = [c for c in pool if c.source == 'flip']
        
        valid_clusters = []
        for cf in full_cands:
            for cl in flip_cands:
                d_ff = math.dist(cf.point, cl.point)
                if d_ff > 10.0:
                    continue
                min_c = min(cf.confidence, cl.confidence)
                max_c = max(cf.confidence, cl.confidence)
                min_kp = min(cf.keypoint_confidence, cl.keypoint_confidence)
                
                avg_pt = ((cf.point[0] + cl.point[0])/2, (cf.point[1] + cl.point[1])/2)
                d_base = math.dist(avg_pt, base.point) if base else math.inf
                
                if d_base < 30.0:
                    continue
                    
                if min_c >= min_cluster_conf and (min_c - base_c) >= conf_margin and min_kp >= 0.85:
                    valid_clusters.append({
                        'pt': avg_pt,
                        'min_c': min_c,
                        'max_c': max_c,
                        'd_ff': d_ff,
                        'd_base': d_base,
                        'cf': cf,
                        'cl': cl
                    })
                    
        if valid_clusters:
            best_cl = max(valid_clusters, key=lambda c: (c['min_c'], -c['d_ff']))
            final_pt = best_cl['pt']
            switched = True
            c_err = math.dist(final_pt, gt) if gt else None
            switch_details.append({
                'image': name,
                'b_err': b_err,
                'c_err': c_err,
                'base_conf': base_c,
                'cluster_min_c': best_cl['min_c'],
                'cluster_d_ff': best_cl['d_ff'],
                'd_base': best_cl['d_base']
            })

    c_err = math.dist(final_pt, gt) if (final_pt and gt) else (math.inf if gt else None)
    before_errors.append(b_err)
    after_errors.append(c_err)
    changed_list.append(switched)

# Baseline metrics
base_metrics = v.metric_values(before_errors, before_errors, [False]*len(before_errors))
# Switched metrics
dual_view_metrics = v.metric_values(before_errors, after_errors, changed_list)

print("=== BASELINE (V4 640) ===")
for k, val in base_metrics.items():
    print(f"  {k}: {val}")

print("\n=== DUAL-VIEW FLIP CONSISTENCY ALONE ===")
for k, val in dual_view_metrics.items():
    print(f"  {k}: {val}")

print(f"\nTotal switches: {len(switch_details)}")
for s in switch_details:
    b_str = f"{s['b_err']:.1f}px" if s['b_err'] is not None else "None"
    c_str = f"{s['c_err']:.1f}px" if s['c_err'] is not None else "None"
    print(f"  {s['image']}: {b_str} -> {c_str} (base_conf={s['base_conf']:.2f}, cl_conf={s['cluster_min_c']:.2f}, d_ff={s['cluster_d_ff']:.1f}px, d_base={s['d_base']:.1f}px)")

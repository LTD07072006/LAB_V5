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

print("Testing Low-Confidence Base + Dual-View Flip Consensus switching...")

# Test a range of base_conf thresholds and cluster criteria
for base_conf_max in [0.40, 0.45, 0.50, 0.55, 0.60]:
    for min_cluster_conf in [0.40, 0.50, 0.60, 0.70]:
        for conf_margin in [0.10, 0.20, 0.30]:
            switches = []
            rescued100 = 0
            new100 = 0
            
            for name, base in frozen.items():
                gt = labels[name][0]
                b_err = math.dist(base.point, gt) if (base and gt) else (math.inf if gt else None)
                pool = raw[name]
                
                # Check if base qualifies for remote rescue
                base_c = base.confidence if base else 0.0
                if base is not None and base_c >= base_conf_max:
                    continue # Base is confident enough, do not do remote switch
                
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
                        
                        # Only consider remote switches or missing base rescues
                        if d_base < 30.0:
                            continue
                            
                        if min_c >= min_cluster_conf and (min_c - base_c) >= conf_margin and min_kp >= 0.85:
                            valid_clusters.append({
                                'pt': avg_pt,
                                'min_c': min_c,
                                'max_c': max_c,
                                'd_ff': d_ff,
                                'd_base': d_base,
                            })
                            
                if valid_clusters:
                    # Pick highest confidence cluster
                    best_cl = max(valid_clusters, key=lambda c: (c['min_c'], -c['d_ff']))
                    c_err = math.dist(best_cl['pt'], gt) if gt else None
                    switches.append((name, b_err, c_err, best_cl, base_c))
                    
                    if b_err is not None and c_err is not None:
                        if b_err > 100.0 and c_err <= 100.0:
                            rescued100 += 1
                        elif b_err <= 100.0 and c_err > 100.0:
                            new100 += 1

            if rescued100 > 0:
                print(f"base_max={base_conf_max:.2f}, min_cl_conf={min_cluster_conf:.2f}, margin={conf_margin:.2f} -> Switches: {len(switches)}, Rescued: {rescued100}, New100: {new100}")

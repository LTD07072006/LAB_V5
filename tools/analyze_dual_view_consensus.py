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

print("Analyzing Dual-View (Full + Flip) Consensus across all 1300 validation images...")

results = []

for name, base in frozen.items():
    gt = labels[name][0]
    b_err = math.dist(base.point, gt) if (base and gt) else (math.inf if gt else None)
    pool = raw[name]
    
    full_cands = [c for c in pool if c.source == 'full']
    flip_cands = [c for c in pool if c.source == 'flip']
    tile_cands = [c for c in pool if c.source.startswith('tile')]
    
    base_flip_match = any(math.dist(base.point, c.point) <= 20.0 for c in flip_cands) if base else False
    base_tile_match = any(math.dist(base.point, c.point) <= 20.0 for c in tile_cands) if base else False
    
    # Consensus clusters between full and flip
    clusters = []
    for c_full in full_cands:
        for c_flip in flip_cands:
            d_ff = math.dist(c_full.point, c_flip.point)
            if d_ff <= 15.0:
                avg_pt = ((c_full.point[0] + c_flip.point[0]) / 2, (c_full.point[1] + c_flip.point[1]) / 2)
                d_to_base = math.dist(avg_pt, base.point) if base else math.inf
                c_err = math.dist(avg_pt, gt) if gt else None
                clusters.append({
                    'full': c_full,
                    'flip': c_flip,
                    'dist_ff': d_ff,
                    'avg_pt': avg_pt,
                    'dist_to_base': d_to_base,
                    'err': c_err,
                    'min_conf': min(c_full.confidence, c_flip.confidence),
                    'max_conf': max(c_full.confidence, c_flip.confidence),
                    'min_kp': min(c_full.keypoint_confidence, c_flip.keypoint_confidence),
                })
                
    results.append({
        'name': name,
        'base': base,
        'b_err': b_err,
        'base_flip_match': base_flip_match,
        'base_tile_match': base_tile_match,
        'clusters': clusters,
    })

print(f"Total images analyzed: {len(results)}")

tail_cases = [r for r in results if r['b_err'] is not None and r['b_err'] > 100.0]
print(f"Images with base error > 100px: {len(tail_cases)}")

tail_with_accurate_cluster = []
for r in tail_cases:
    remote_clusters = [cl for cl in r['clusters'] if cl['dist_to_base'] > 50.0]
    good_clusters = [cl for cl in remote_clusters if cl['err'] is not None and cl['err'] <= 100.0]
    if good_clusters:
        tail_with_accurate_cluster.append((r, good_clusters))

print(f"\nTail cases with accurate remote full+flip cluster (err <= 100px): {len(tail_with_accurate_cluster)}/{len(tail_cases)}")
for r, gcs in tail_with_accurate_cluster:
    best_cl = min(gcs, key=lambda c: c['err'])
    b_conf = r['base'].confidence if r['base'] else 0.0
    print(f"  {r['name']}: base_err={r['b_err']:.1f}px (conf={b_conf:.2f}, flip_match={r['base_flip_match']}) -> cluster_err={best_cl['err']:.1f}px (dist_ff={best_cl['dist_ff']:.1f}px, min_conf={best_cl['min_conf']:.2f}, max_conf={best_cl['max_conf']:.2f})")

safe_cases = [r for r in results if r['b_err'] is not None and r['b_err'] <= 100.0]
false_clusters = []
for r in safe_cases:
    remote_clusters = [cl for cl in r['clusters'] if cl['dist_to_base'] > 50.0]
    bad_clusters = [cl for cl in remote_clusters if cl['err'] is not None and cl['err'] > 100.0]
    if bad_clusters:
        false_clusters.append((r, bad_clusters))

print(f"\nSafe cases (base <= 100px) that have a remote cluster with err > 100px: {len(false_clusters)}")
for r, bcs in false_clusters:
    worst_cl = max(bcs, key=lambda c: c['err'])
    b_conf = r['base'].confidence if r['base'] else 0.0
    print(f"  {r['name']}: base_err={r['b_err']:.1f}px (conf={b_conf:.2f}, flip_match={r['base_flip_match']}) -> remote_bad_err={worst_cl['err']:.1f}px (min_conf={worst_cl['min_conf']:.2f}, max_conf={worst_cl['max_conf']:.2f})")

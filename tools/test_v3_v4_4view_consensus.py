import json, math
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0, "tools")
import v4_pairwise_verifier as v

cache_path = Path("output/v4_dualview_gold200/gold200_v3_v4_cache.jsonl")
rows = [json.loads(ln) for ln in cache_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

def best_of(cands):
    return max(cands, key=lambda c: c.confidence, default=None)

def err(pt, gt):
    return math.dist(pt, gt) if pt is not None else math.inf

def summarize(name, errs):
    fin = [e for e in errs if math.isfinite(e)]
    a = np.asarray(fin)
    print(f"{name:<42} | MAE={a.mean():6.2f}px | Med={np.median(a):5.2f}px | @10={np.mean(a<=10)*100:5.1f}% | @25={np.mean(a<=25)*100:5.1f}% | @50={np.mean(a<=50)*100:5.1f}% | >100={int((a>100).sum()):>2} | Rec={len(fin)}/{len(errs)}")

e_v3, e_v4, e_4view_avg, e_v4_rescued = [], [], [], []
missing_v3 = []

for r in rows:
    gt = tuple(r["gt_px"])
    v3_full = [v.Detection.from_record(d) for d in r["v3_full"]]
    v3_flip = [v.Detection.from_record(d) for d in r["v3_flip"]]
    v4_full = [v.Detection.from_record(d) for d in r["v4_full"]]
    v4_flip = [v.Detection.from_record(d) for d in r["v4_flip"]]

    b3 = best_of(v3_full)
    b4 = best_of(v4_full)
    e_v3.append(err(b3.point if b3 else None, gt))
    e_v4.append(err(b4.point if b4 else None, gt))
    if b3 is None:
        missing_v3.append((r["filename"], len(v3_flip), len(v4_full), len(v4_flip)))

    # 4-view consensus clustering (cluster radius 20px across V3_full, V3_flip, V4_full, V4_flip)
    all_c = v3_full + v3_flip + v4_full + v4_flip
    best_pt = None
    if all_c:
        best_score = -1.0
        for anchor in all_c:
            cluster = [c for c in all_c if math.dist(anchor.point, c.point) <= 20.0]
            # Count distinct views supporting this cluster + total conf
            n_views = len({(c.source, id_m) for c, id_m in [(c, "v3" if c in v3_full or c in v3_flip else "v4") for c in cluster]})
            score = n_views * 2.0 + sum(c.confidence for c in cluster)
            if score > best_score:
                best_score = score
                ws = np.asarray([c.confidence for c in cluster])
                pts = np.asarray([c.point for c in cluster])
                best_pt = tuple(np.average(pts, axis=0, weights=ws).tolist())
    e_4view_avg.append(err(best_pt, gt))

    # V4 Dual-View gated rescue:
    # Start from b4 (MAE 20.47), if b4 has no flip match within 20px, check if V3 full+flip agree
    pt_4r = b4.point if b4 else None
    if b4 is not None:
        has_flip4 = any(math.dist(b4.point, cl.point) <= 20.0 for cl in v4_flip)
        if not has_flip4:
            # Check V3 dual view
            for cf in v3_full:
                for cl in v3_flip:
                    if math.dist(cf.point, cl.point) <= 15.0 and min(cf.confidence, cl.confidence) >= 0.40:
                        pt_4r = (0.5*(cf.point[0]+cl.point[0]), 0.5*(cf.point[1]+cl.point[1]))
                        break
    elif b3 is not None:
        pt_4r = b3.point
    elif v4_flip:
        pt_4r = best_of(v4_flip).point
    e_v4_rescued.append(err(pt_4r, gt))

summarize("V3 Single (full 768)", e_v3)
summarize("V4 Single (full 768)", e_v4)
summarize("4-View Consensus Avg (V3+V4 full+flip)", e_4view_avg)
summarize("V4 + V3 Dual-View Fallback Rescue", e_v4_rescued)
print("Missing in V3 full:", missing_v3)

import json
import math
from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parents[1]
val_features = joblib.load(ROOT / "output/v4_candidate_risk/validation768_features.joblib")
feat_by_name = {r["image"]: r for r in val_features}

single_box_images = [
    "val_91.jpg", "val_500.jpg", "val_194.jpg", "val_1286.jpg", "val_894.jpg",
    "val_328.jpg", "val_243.jpg", "val_689.jpg", "val_1279.jpg", "val_356.jpg"
]

print(f"{'Image':<14}{'GT Keypoint':>16}{'Base Err':>10}{'Best Candidate':>16}{'Best Err':>10}{'Conf':>8}{'Risk':>8}")
print("-" * 85)

for name in single_box_images:
    feat = feat_by_name.get(name, {})
    opts = feat.get("options", [])
    risks = feat.get("risk", [100.0] * len(opts))
    gt_px = feat.get("gt_px", [0, 0])
    
    base_err = math.dist(gt_px, opts[0]["point"]) if opts and opts[0].get("point") else 999.0
    
    best_cand = opts[0] if opts else {}
    best_err = base_err
    best_idx = 0
    
    for idx, opt in enumerate(opts):
        pt = opt.get("point")
        if pt:
            err = math.dist(gt_px, pt)
            if err < best_err:
                best_err = err
                best_cand = opt
                best_idx = idx
                
    c_src = best_cand.get("source", "base")
    c_conf = best_cand.get("conf", 0.0)
    c_risk = risks[best_idx] if best_idx < len(risks) else 99.0
    
    print(f"{name:<14}{str([round(p,1) for p in gt_px]):>16}{base_err:>9.1f}px{c_src:>16}{best_err:>9.1f}px{c_conf:>8.2f}{c_risk:>8.1f}")

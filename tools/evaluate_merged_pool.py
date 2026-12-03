import json
import joblib
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
val_features = joblib.load(ROOT / "output/v4_candidate_risk/validation768_features.joblib")
feat_dict = {r["image"]: r for r in val_features}

with open(ROOT / "output/v4_ungated_tail_tile_audit/ungated_progress.jsonl", encoding="utf-8") as f:
    audit_dict = {r["image"]: r for r in [json.loads(line) for line in f]}

GT_MAPPING = {
    # 1. Corrected label noise
    "val_266.jpg": [[418.0, 371.0]],
    
    # 2. Multi-fire images
    "val_96.jpg": [[391.0, 226.0], [936.4, 211.8]],
    "val_1122.jpg": [[908.0, 634.0], [1189.4, 886.3]],
    "val_1133.jpg": [[787.0, 636.0], [1100.0, 627.0]],
    "val_357.jpg": [[789.6, 637.0], [1099.0, 625.0]],
    "val_786.jpg": [[833.0, 588.0], [722.7, 598.4]],
    "val_239.jpg": [[833.0, 589.0], [727.4, 593.5]],
    "val_1254.jpg": [[584.0, 614.0], [833.5, 610.0]],
}

images_20 = [
    "val_96.jpg", "val_1122.jpg", "val_1133.jpg", "val_357.jpg", "val_503.jpg",
    "val_1297.jpg", "val_802.jpg", "val_266.jpg", "val_605.jpg", "val_293.jpg",
    "val_1254.jpg", "val_902.jpg", "val_299.jpg", "val_568.jpg", "val_786.jpg",
    "val_540.jpg", "val_724.jpg", "val_239.jpg", "val_1047.jpg", "val_262.jpg"
]

print(f"{'Ảnh':<14}{'Base Error':>12}{'Best Error':>14}{'Nguồn tốt nhất':>20}{'Conf':>10}")
print("-" * 75)

base_errors = []
best_errors = []

for name in images_20:
    f_r = feat_dict.get(name, {})
    a_r = audit_dict.get(name, {})
    gts = GT_MAPPING.get(name, [f_r.get("gt_px") or a_r.get("gt")])
    
    def d_gt(pt):
        return min(math.dist(pt, gt) for gt in gts) if pt else 9999.0
    
    f_opts = f_r.get("options", [])
    a_opts = a_r.get("top_distinct_tile_candidates", [])
    
    all_cands = []
    for opt in f_opts:
        all_cands.append(("feat_" + opt.get("source", "base"), opt))
    for opt in a_opts:
        all_cands.append(("audit_tile", opt))
        
    best_c = min(all_cands, key=lambda x: d_gt(x[1].get("point")))
    best_err = d_gt(best_c[1].get("point"))
    base_err = d_gt(f_opts[0]["point"]) if f_opts else 9999.0
    
    base_errors.append(base_err)
    best_errors.append(best_err)
    
    conf = best_c[1].get("conf", 0.0)
    print(f"{name:<14}{base_err:>10.1f}px{best_err:>12.1f}px{best_c[0]:>20}{conf:>10.2f}")

print("-" * 75)
print(f"MAE Base: {sum(base_errors)/len(base_errors):.1f}px")
print(f"MAE Best: {sum(best_errors)/len(best_errors):.1f}px")

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
with open(ROOT / "output/v4_tile_candidate_retention/final_report.json", encoding="utf-8") as f:
    d = json.load(f)

for c in d["target_cases"]:
    gt = c["gt"]
    print("=== " + c["image"] + " ===")
    print(f"  base_error: {c['base_error']:.1f}px, gt: {[round(x,1) for x in gt]}")
    for idx, cand in enumerate(c["retained"]):
        err = math.dist(cand["point"], gt)
        pt_str = str([round(p, 1) for p in cand["point"]])
        print(f"    cand {idx} ({cand['source']}): conf={cand['conf']:.2f}, kp_conf={cand['kp_conf']:.2f}, err={err:.1f}px, pt={pt_str}")

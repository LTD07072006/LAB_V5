import json, math
from pathlib import Path

p = Path("output/v4_ungated_tail_tile_audit/ungated_progress.jsonl")
with open(p, encoding="utf-8") as f:
    records = {r["image"]: r for r in [json.loads(line) for line in f]}

GT_MAPPING = {
    "val_266.jpg": [[418.0, 371.0]],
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

header = f"{'Image':<14}{'Base Err':>12}{'Best Tile Err':>15}   {'Top Tile Errs'}"
print(header)
print("-" * 75)
for name in images_20:
    r = records.get(name)
    if not r:
        print(f"{name} NOT FOUND")
        continue
    gts = GT_MAPPING.get(name, [r["gt"]])
    def d_gt(pt):
        return min(math.dist(pt, gt) for gt in gts) if pt else 9999.0
    
    base_pt = r["full"]["point"] if r.get("full") else None
    base_err = d_gt(base_pt)
    cands = r.get("top_distinct_tile_candidates", [])
    c_errs = [d_gt(c["point"]) for c in cands if c.get("point")]
    best_c = min(c_errs) if c_errs else 9999.0
    top_str = ", ".join([f"{e:.1f}px" for e in c_errs[:4]])
    print(f"{name:<14}{base_err:>10.1f}px{best_c:>13.1f}px   [{top_str}]")

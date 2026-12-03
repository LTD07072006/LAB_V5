import csv
import json
from pathlib import Path

csv_path = Path("kaggle_push/final4_v4/runs/v4_targeted/results.csv")
with open(csv_path, encoding="utf-8") as f:
    reader = csv.DictReader(f)
    rows = list(reader)

# Clean keys
rows = [{k.strip(): float(v.strip()) for k, v in r.items() if v.strip()} for r in rows]

print(f"Total epochs: {len(rows)}")
for ep in [0, 9, 19, 29, 39, 49, len(rows)-1]:
    r = rows[ep]
    print(f"Epoch {int(r['epoch']):2d} | Train Box: {r['train/box_loss']:.3f} | Train Pose: {r['train/pose_loss']:.3f} | Train Kobj: {r['train/kobj_loss']:.3f} | Val Box: {r['val/box_loss']:.3f} | Val Pose: {r['val/pose_loss']:.3f} | mAP50(B): {r['metrics/mAP50(B)']:.3f} | mAP50(P): {r['metrics/mAP50(P)']:.3f}")

# Head to head comparison on Gold 200
p_base = json.loads(Path("kaggle_push/final4_v4/runs/benchmark_baseline_best.json").read_text(encoding="utf-8"))
p_v3 = json.loads(Path("kaggle_push/final4_v4/runs/benchmark_v3_best.json").read_text(encoding="utf-8"))
p_v4 = json.loads(Path("kaggle_push/final4_v4/runs/v4_targeted/gold_standard_benchmark.json").read_text(encoding="utf-8"))

gold_data = json.loads(Path("output/gold_200_clean.json").read_text(encoding="utf-8"))
gold_map = {r["filename"]: r for r in gold_data["records"]}

map_base = {x["image"]: x for x in p_base.get("per_image", [])}
map_v3 = {x["image"]: x for x in p_v3.get("per_image", [])}
map_v4 = {x["image"]: x for x in p_v4.get("per_image", [])}

common_all = set(map_base.keys()) & set(map_v3.keys()) & set(map_v4.keys())
print(f"\nImages detected by ALL 3 models: {len(common_all)}")

v4_wins_base = sum(1 for img in common_all if map_v4[img]["error_px"] < map_base[img]["error_px"])
base_wins_v4 = sum(1 for img in common_all if map_base[img]["error_px"] < map_v4[img]["error_px"])
v4_wins_v3 = sum(1 for img in common_all if map_v4[img]["error_px"] < map_v3[img]["error_px"])
v3_wins_v4 = sum(1 for img in common_all if map_v3[img]["error_px"] < map_v4[img]["error_px"])

print(f"V4 vs Baseline (on {len(common_all)} common): V4 wins {v4_wins_base} ({v4_wins_base/len(common_all)*100:.1f}%), Baseline wins {base_wins_v4}")
print(f"V4 vs V3       (on {len(common_all)} common): V4 wins {v4_wins_v3} ({v4_wins_v3/len(common_all)*100:.1f}%), V3 wins {v3_wins_v4}")

# Error distribution breakdown
for label, m_map in [("Baseline", map_base), ("V3", map_v3), ("V4 Targeted", map_v4)]:
    errs = [x["error_px"] for x in m_map.values()]
    p5 = sum(1 for e in errs if e <= 5) / len(errs) * 100
    p10 = sum(1 for e in errs if e <= 10) / len(errs) * 100
    p20 = sum(1 for e in errs if e <= 20) / len(errs) * 100
    p50 = sum(1 for e in errs if e <= 50) / len(errs) * 100
    p80 = sum(1 for e in errs if e <= 80) / len(errs) * 100
    print(f"\n{label} ({len(errs)} detected):")
    print(f"  <= 5px: {p5:.1f}% | <= 10px: {p10:.1f}% | <= 20px: {p20:.1f}% | <= 50px: {p50:.1f}% | <= 80px: {p80:.1f}%")

# Top 5 worst errors in V4
sorted_v4 = sorted(map_v4.values(), key=lambda x: x["error_px"], reverse=True)
print("\nTop 5 largest errors in V4 Targeted:")
for item in sorted_v4[:5]:
    fn = item["image"]
    e = item["error_px"]
    pr = item.get("pred_px")
    gt = item.get("gt_px")
    print(f"  {fn:<16}: err={e:6.1f}px | pred={pr} | gt={gt}")

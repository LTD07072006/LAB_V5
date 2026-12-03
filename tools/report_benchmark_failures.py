import csv
import json
import zipfile
from collections import Counter
from pathlib import Path

R1 = Path("kaggle_push/final/runs")
R2 = Path("kaggle_push/final2/runs")
LBL = Path("datasets/home-fire-dataset/test/labels")

base = {r["image"]: r["error_px"]
        for r in json.loads((R2 / "benchmark_baseline_best.json").read_text())["per_image"]}
n1 = {r["image"]: r["error_px"]
      for r in json.loads((R1 / "primary_v1/gold_standard_benchmark.json").read_text())["per_image"]}
n2 = {r["image"]: r["error_px"]
      for r in json.loads((R2 / "primary_v1/gold_standard_benchmark.json").read_text())["per_image"]}
gold = {g["filename"]: g for g in json.loads(
    zipfile.ZipFile("yolo_pose_primary_labels_all6500.zip")
    .read("gold_standard_test_100.json"))["records"]}


def area_pct(img):
    p = LBL / (Path(img).stem + ".txt")
    best = 0.0
    for line in p.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        a = float(parts[3]) * float(parts[4])
        if a > best:
            best = a
    return round(best * 100, 2)


rows = []
for img in sorted(gold):
    b, a1, a2 = base.get(img), n1.get(img), n2.get(img)
    d = (a2 - b) if (a2 is not None and b is not None) else None
    if b is None and a2 is None:
        status = "ca_hai_bo_sot"
    elif b is None:
        status = "baseline_bo_sot"
    elif a2 is None:
        status = "run2_bo_sot"
    elif d > 100:
        status = "run2_SAI_NANG"
    elif d > 25:
        status = "run2_te_hon"
    elif d < -25:
        status = "run2_tot_hon"
    else:
        status = "tuong_duong"
    rows.append(dict(
        image=img, stem=Path(img).stem, area_pct=area_pct(img),
        is_multi_box=gold[img].get("is_multi_box"), source=gold[img].get("source"),
        baseline_px=None if b is None else round(b, 1),
        run1_35ep_px=None if a1 is None else round(a1, 1),
        run2_60ep_px=None if a2 is None else round(a2, 1),
        delta_px=None if d is None else round(d, 1), status=status))

Path("output").mkdir(exist_ok=True)
with open("output/benchmark_failures.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

print("tong 100 anh:", dict(Counter(r["status"] for r in rows)))


def dump(title, pred):
    sel = [r for r in rows if pred(r)]
    print(f"\n### {title} ({len(sel)})")
    for r in sel:
        print(f"  {r['stem']:<12} area {r['area_pct']:6.2f}% | multi={str(r['is_multi_box']):<5} | "
              f"base {str(r['baseline_px']):>7} | run2 {str(r['run2_60ep_px']):>7} | "
              f"delta {str(r['delta_px']):>7} | {r['source']}")


dump("NGUYEN NHAN CHINH (>100px)", lambda r: r["status"] == "run2_SAI_NANG")
dump("GOP PHAN (25-100px)", lambda r: r["status"] == "run2_te_hon")
dump("run2 BO SOT", lambda r: r["status"] == "run2_bo_sot")
dump("run2 TOT HON >25px", lambda r: r["status"] == "run2_tot_hon")
print("\n-> output/benchmark_failures.csv")

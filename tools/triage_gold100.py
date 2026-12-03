import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

R1 = Path("kaggle_push/final/runs")
R2 = Path("kaggle_push/final2/runs")
IMG = Path("datasets/home-fire-dataset/test/images")
OUT = Path("output")
OUT.mkdir(exist_ok=True)

gold = {g["filename"]: g for g in json.loads(
    __import__("zipfile").ZipFile("yolo_pose_primary_labels_all6500.zip")
    .read("gold_standard_test_100.json"))["records"]}
base = {r["image"]: r["error_px"]
        for r in json.loads((R2 / "benchmark_baseline_best.json").read_text())["per_image"]}
n2 = {r["image"]: r for r in json.loads(
    (R2 / "primary_v1/gold_standard_benchmark.json").read_text())["per_image"]}
n1 = {r["image"]: r["error_px"]
      for r in json.loads((R1 / "primary_v1/gold_standard_benchmark.json").read_text())["per_image"]}


def patch_stats(im, x, y, half=14):
    W, H = im.size
    x0, y0 = max(0, int(x) - half), max(0, int(y) - half)
    x1, y1 = min(W, int(x) + half), min(H, int(y) + half)
    if x1 <= x0 or y1 <= y0:
        return dict(warm=0.0, bright=0.0, lum=0.0)
    a = np.asarray(im.crop((x0, y0, x1, y1)), dtype=np.float32)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    lum = 0.299 * R + 0.587 * G + 0.114 * B
    mx = a.max(axis=2)
    mn = a.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0)
    warm = ((R > 170) & (R > B + 45) & (G > B + 10)).mean()
    bright = ((lum > 215) & (sat < 0.22)).mean()
    return dict(warm=float(warm), bright=float(bright), lum=float(lum.mean()))


rows = []
for name in sorted(gold):
    g = gold[name]
    rec = dict(image=name, stem=Path(name).stem,
               base_px=base.get(name), run2_px=n2[name]["error_px"] if name in n2 else None,
               run1_px=n1.get(name))
    im = Image.open(IMG / name).convert("RGB")
    gx, gy = g["fire_base_px"]
    s = patch_stats(im, gx, gy)
    rec.update(gt_warm=s["warm"], gt_bright=s["bright"], gt_lum=round(s["lum"]))
    if name in n2:
        px, py = n2[name]["pred_px"]
        s2 = patch_stats(im, px, py)
        rec.update(pred_warm=s2["warm"], pred_bright=s2["bright"], pred_lum=round(s2["lum"]))
    else:
        rec.update(pred_warm=None, pred_bright=None, pred_lum=None)
    rows.append(rec)


def classify(r):
    if r["run2_px"] is None:
        return "5_bo_sot"
    err = r["run2_px"]
    if r["gt_warm"] < 0.05:
        return "1_nhan_sai_gt_khong_phai_lua"
    if r["pred_bright"] > 0.5 and r["pred_warm"] < 0.15:
        return "2_false_positive_nguon_sang"
    if err <= 10:
        return "6_dat"
    if r["pred_warm"] < 0.1:
        return "4_du_doan_vao_nen"
    return "3_lech_trong_cung_dam_lua"


for r in rows:
    r["group"] = classify(r)

with open(OUT / "gold100_triage.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

from collections import Counter
c = Counter(r["group"] for r in rows)
print("=== PHAN LOAI 100 ANH ===")
for k in sorted(c):
    print(f"  {k:<34} {c[k]:>3}")

for k in sorted(c):
    sel = [r for r in rows if r["group"] == k]
    if k == "6_dat":
        continue
    print()
    print(f"### {k} ({len(sel)})")
    for r in sel:
        pw = "-" if r["pred_warm"] is None else f"{r['pred_warm']:.2f}"
        pb = "-" if r["pred_bright"] is None else f"{r['pred_bright']:.2f}"
        e2 = "-" if r["run2_px"] is None else f"{r['run2_px']:.0f}"
        print(f"  {r['stem']:<12} gt_warm={r['gt_warm']:.2f} gt_bright={r['gt_bright']:.2f} "
              f"| pred_warm={pw} pred_bright={pb} | run2={e2}px")

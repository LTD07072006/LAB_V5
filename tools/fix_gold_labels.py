"""Sua 2 nhan gold sai da xac minh bang mat.

- test_1093: gold chi vao day den trang tri, dung ra phai la dong lua trai.
             Toa do dung lay tu du doan cua model (da kiem chung bang anh).
- test_846 : khong con ngon lua nao (chi tro + khoi) -> danh dau excluded,
             khong dung de cham diem nua.
"""
import json
from pathlib import Path

from PIL import Image

GOLD = "yolo_pose_primary_labels_all6500.zip"
R2 = Path("kaggle_push/final2/runs")
IMG = Path("datasets/home-fire-dataset/test/images")
OUT = Path("output/gold_100_fixed.json")

pred = {r["image"]: r for r in json.loads(
    (R2 / "primary_v1/gold_standard_benchmark.json").read_text())["per_image"]}

import zipfile
records = json.loads(zipfile.ZipFile(GOLD).read("gold_standard_test_100.json"))["records"]

fixed = []
changes = []
for r in records:
    name = r["filename"]
    r = dict(r)
    r["excluded"] = False
    r["fix_note"] = ""

    if name == "test_1093.jpg":
        px, py = pred[name]["pred_px"]
        W, H = Image.open(IMG / name).size
        old = r["fire_base_norm"]
        r["fire_base_norm"] = [round(px / W, 6), round(py / H, 6)]
        r["fire_base_px"] = [round(px, 1), round(py, 1)]
        r["source"] = "manual_corrected_v3"
        r["fix_note"] = "gold cu chi vao day den trang tri; sua ve dong lua trai"
        changes.append((name, old, r["fire_base_norm"]))

    elif name == "test_846.jpg":
        r["excluded"] = True
        r["fix_note"] = "khong con ngon lua (chi tro + khoi) -> loai khoi benchmark"

    fixed.append(r)

n_excl = sum(1 for r in fixed if r["excluded"])
OUT.write_text(json.dumps({
    "description": "Gold-100 da sua nhan sai (v3). Dung file nay de cham diem.",
    "total": len(fixed), "excluded": n_excl, "usable": len(fixed) - n_excl,
    "records": fixed,
}, ensure_ascii=False, indent=2), encoding="utf-8")

print(f"-> {OUT}")
print(f"   tong {len(fixed)} | loai {n_excl} | dung duoc {len(fixed)-n_excl}")
for name, old, new in changes:
    print(f"   sua {name}: {old} -> {new}")

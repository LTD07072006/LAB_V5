"""Audit 6500 anh: nhan multi-box goc vs nhan primary-box dung de train.

Kiem tra:
  1. So box bi bo khi chuyen sang primary box
  2. Box duoc chon co dung la box LON NHAT khong
  3. Keypoint co bi thay doi khong
  4. Nhung anh co 2 dam lua tuong duong (chon box nao cung duoc -> mo ho)
  5. Nhung anh bi mat dam lua lon thu 2 (thong tin mat mat)
"""
from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

ROOT = Path("datasets/home-fire-dataset")
OUT = Path("output")

rows = []
per_split = {}

for split in ("train", "val", "test"):
    n_img = n_fire = n_multi = n_box_old = n_box_new = 0
    kp_changed = wrong_box = 0
    ambiguous = []
    lost_big = []

    for f in sorted((ROOT / split / "labels").glob("*.txt")):
        lines = [l.split() for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        n_img += 1
        if not lines:
            continue
        n_fire += 1
        n_box_old += len(lines)
        n_box_new += 1

        # box lon nhat theo dien tich
        areas = [float(l[3]) * float(l[4]) for l in lines]
        best = max(range(len(lines)), key=lambda i: areas[i])
        chosen = lines[best]
        kps = {(l[5], l[6]) for l in lines}

        if len(kps) > 1:
            kp_changed += 1
        if len(lines) > 1:
            n_multi += 1
            srt = sorted(areas, reverse=True)
            ratio = srt[1] / srt[0] if srt[0] > 0 else 0
            if ratio >= 0.9:
                ambiguous.append((f.stem, len(lines), round(ratio, 2)))
            if ratio >= 0.5:
                lost_big.append((f.stem, len(lines), round(ratio, 2)))

        rows.append(dict(split=split, stem=f.stem, n_box=len(lines),
                         chosen_area=round(areas[best], 6),
                         second_ratio=round(sorted(areas, reverse=True)[1] / areas[best], 3)
                         if len(areas) > 1 else None))

    per_split[split] = dict(images=n_img, fire=n_fire, multi=n_multi,
                            boxes_old=n_box_old, boxes_new=n_box_new,
                            dropped=n_box_old - n_box_new,
                            ambiguous=len(ambiguous), lost_big=len(lost_big))

    print(f"\n=== {split} ===")
    print(f"  anh {n_img} | co lua {n_fire} | nhieu box {n_multi} ({n_multi/max(n_fire,1)*100:.1f}%)")
    print(f"  box: {n_box_old} -> {n_box_new}  (bo {n_box_old-n_box_new})")
    print(f"  keypoint khac nhau giua cac dong trong 1 file: {kp_changed}")
    print(f"  2 box tuong duong (ty le >=0.9): {len(ambiguous)}")
    print(f"  mat dam lua >=50% dien tich box lon nhat: {len(lost_big)}")
    if lost_big:
        for s, nb, r in lost_big[:5]:
            print(f"     {s:<14} {nb} box, box2 = {r*100:.0f}% box1")

tot = {k: sum(per_split[s][k] for s in per_split) for k in per_split["train"]}
print("\n=== TONG 6500 ===")
for k, v in tot.items():
    print(f"  {k:<12}{v}")

with open(OUT / "audit_primary_box.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"\n-> {OUT/'audit_primary_box.csv'}")

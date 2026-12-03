"""Dung lai dataset theo chot: nhan CU (ITK zip), 8 cot, train/val giu multi-box,
test loai het anh nhieu box.

Nguon : D:/ITK_SNAP/data/fire_pose_labels.zip -> dataset_labels.json
Ra    : yolo_pose_primary_labels_old_8col.zip
        output/gold_100_clean.json  (benchmark da loc)
"""
from __future__ import annotations

import json
import zipfile
from collections import Counter
from pathlib import Path

SRC = Path(r"D:\ITK_SNAP\data\fire_pose_labels.zip")
OUT_ZIP = Path("yolo_pose_primary_labels_old_8col.zip")
OUT_GOLD = Path("output/gold_100_clean.json")
GOLD_SRC = Path("yolo_pose_primary_labels_all6500.zip")

MAX_BOXES_TEST = 1


def main() -> None:
    itk = json.loads(SRC.open("rb").read()) if False else json.loads(
        zipfile.ZipFile(SRC).read("dataset_labels.json"))

    per_split = Counter()
    boxes_written = 0
    excluded_test = []
    label_map: dict[str, str] = {}

    for rec in itk:
        parts = rec["image_path"].replace("\\", "/").split("/")
        split, filename = parts[-3], parts[-1]
        stem = filename.rsplit(".", 1)[0]
        fire = [b for b in rec.get("boxes", []) if b.get("cls_id") == 0]
        kp = rec.get("fire_base")

        lines = []
        if rec.get("has_fire") == 1 and fire and kp:
            if split == "test" and len(fire) > MAX_BOXES_TEST:
                excluded_test.append(filename)
            else:
                for b in fire:
                    cx, cy, w, h = b["bbox"]
                    lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {kp[0]:.6f} {kp[1]:.6f} 1")
        elif split == "test" and len(fire) > MAX_BOXES_TEST:
            excluded_test.append(filename)

        txt = "\n".join(lines) + ("\n" if lines else "")
        label_map[f"{split}/labels/{stem}.txt"] = txt
        per_split[split] += 1
        boxes_written += len(lines)

    with zipfile.ZipFile(GOLD_SRC) as z:
        gold = json.loads(z.read("gold_standard_test_100.json"))

    excl = set(excluded_test)
    keep = []
    dropped_gold = []
    for r in gold["records"]:
        if r["filename"] in excl:
            dropped_gold.append(r["filename"])
            continue
        keep.append(r)

    with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for name, txt in label_map.items():
            z.writestr(name, txt)
        z.writestr("gold_standard_test_100.json", json.dumps(
            {"dataset_name": gold.get("dataset_name"),
             "description": "gold-100 da loai anh nhieu box o tap test",
             "total_images": len(keep), "records": keep},
            ensure_ascii=False, indent=1))

    OUT_GOLD.write_text(json.dumps({
        "description": "Benchmark gold sau khi loai anh nhieu box o test",
        "total": len(keep), "dropped_multibox": len(dropped_gold),
        "records": keep,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"-> {OUT_ZIP} ({OUT_ZIP.stat().st_size/1024/1024:.2f} MB)")
    for s in ("train", "val", "test"):
        print(f"   {s:<6}{per_split[s]} file")
    print(f"   tong dong nhan: {boxes_written}")
    print(f"\n   test loai {len(dropped_gold)} anh nhieu box (gold-100)")
    print(f"   gold con lai: {len(keep)}")
    if dropped_gold:
        print("   vi du:", ", ".join(dropped_gold[:8]))


if __name__ == "__main__":
    main()

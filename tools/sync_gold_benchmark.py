"""Synchronize gold_200_clean.json and gold_standard_test_100.json with canonical dataset_labels.json.

Ensures that:
1. Every record in gold_200_clean.json has exact canonical `fire_base_norm` and `fire_base_px`.
2. Fixes smoke vs fire box confusion (e.g. test_418, test_888).
3. Fixes legacy manual shifts and QA glitches (e.g. test_193, test_472).
4. Updates both `output/gold_200_clean.json`, `kaggle_push/bundle/gold_200_clean.json`,
   and repacks `yolo_pose_primary_labels_old_8col.zip` in both root and bundle.
"""
import json
import zipfile
from pathlib import Path
from PIL import Image

REPO_ROOT = Path("d:/LAB/FireGrounder-V3")
CANONICAL_JSON = REPO_ROOT / "datasets" / "home-fire-dataset" / "dataset_labels.json"
GOLD_200_JSON = REPO_ROOT / "output" / "gold_200_clean.json"
BUNDLE_DIR = REPO_ROOT / "kaggle_push" / "bundle"

def main():
    print("Loading canonical dataset...")
    with open(CANONICAL_JSON, "r", encoding="utf-8") as f:
        canon_data = json.load(f)
    canon_map = {Path(r["image_path"].replace("\\", "/")).name: r for r in canon_data}

    print("Loading gold_200_clean.json...")
    with open(GOLD_200_JSON, "r", encoding="utf-8") as f:
        gold_data = json.load(f)

    corrected = 0
    for r in gold_data["records"]:
        fn = r["filename"]
        if fn not in canon_map:
            print(f"Warning: {fn} not in canonical dataset!")
            continue
        c = canon_map[fn]
        
        # Fire base norm
        fb_norm = c.get("fire_base")
        if not fb_norm:
            print(f"Warning: {fn} has no fire_base in canonical!")
            continue

        # Fire boxes (cls_id == 0)
        fire_boxes = [b for b in c.get("boxes", []) if b.get("cls_id") == 0]
        
        W = r.get("width")
        H = r.get("height")
        if not W or not H:
            img_p = REPO_ROOT / "datasets" / "home-fire-dataset" / "test" / "images" / fn
            with Image.open(img_p) as im:
                W, H = im.size
                r["width"] = W
                r["height"] = H

        # Calculate exact pixel coords
        px_x = round(fb_norm[0] * W, 1)
        px_y = round(fb_norm[1] * H, 1)

        old_px = r.get("fire_base_px", [0, 0])
        dist = ((old_px[0] - px_x)**2 + (old_px[1] - px_y)**2)**0.5
        if dist > 1.0:
            corrected += 1

        r["fire_base_norm"] = [round(fb_norm[0], 6), round(fb_norm[1], 6)]
        r["fire_base_px"] = [px_x, px_y]
        r["boxes_count"] = len(fire_boxes)
        r["is_multi_box"] = len(fire_boxes) > 1

        if fire_boxes:
            # Primary fire box
            pb = fire_boxes[0]["bbox"]
            cx, cy, bw, bh = pb
            x1 = round((cx - bw / 2.0) * W, 1)
            y1 = round((cy - bh / 2.0) * H, 1)
            x2 = round((cx + bw / 2.0) * W, 1)
            y2 = round((cy + bh / 2.0) * H, 1)
            r["primary_box_xyxy"] = [x1, y1, x2, y2]

        r["source"] = "canonical_sam3_itk_snap"
        r["status"] = "confirmed"

    print(f"Updated {len(gold_data['records'])} records ({corrected} corrected by > 1.0 px).")

    # Save to output/gold_200_clean.json
    with open(GOLD_200_JSON, "w", encoding="utf-8") as f:
        json.dump(gold_data, f, indent=2, ensure_ascii=False)
    print(f"Saved {GOLD_200_JSON}")

    # Copy to bundle/gold_200_clean.json
    bundle_gold = BUNDLE_DIR / "gold_200_clean.json"
    bundle_gold.write_bytes(GOLD_200_JSON.read_bytes())
    print(f"Saved {bundle_gold}")

    # Also update output/gold_100_clean.json
    gold_100_path = REPO_ROOT / "output" / "gold_100_clean.json"
    if gold_100_path.is_file():
        with open(gold_100_path, "r", encoding="utf-8") as f:
            gold_100_data = json.load(f)
        for r in gold_100_data.get("records", []):
            fn = r["filename"]
            if fn in canon_map and canon_map[fn].get("fire_base"):
                c = canon_map[fn]
                fb_norm = c["fire_base"]
                W, H = r["width"], r["height"]
                r["fire_base_norm"] = [round(fb_norm[0], 6), round(fb_norm[1], 6)]
                r["fire_base_px"] = [round(fb_norm[0] * W, 1), round(fb_norm[1] * H, 1)]
                r["source"] = "canonical_sam3_itk_snap"
        with open(gold_100_path, "w", encoding="utf-8") as f:
            json.dump(gold_100_data, f, indent=2, ensure_ascii=False)
        print(f"Saved {gold_100_path}")

    # Re-pack the ZIP files
    gold_bytes = GOLD_200_JSON.read_bytes()
    raw_schema = (REPO_ROOT / "datasets" / "fire_ground_dataset" / "SCHEMA.md").read_bytes()

    zip_targets = [
        REPO_ROOT / "yolo_pose_primary_labels_old_8col.zip",
        BUNDLE_DIR / "yolo_pose_primary_labels_old_8col.zip",
    ]

    for zpath in zip_targets:
        # Read all existing txt files from zip
        with zipfile.ZipFile(zpath, "r") as zf:
            existing = {n: zf.read(n) for n in zf.namelist() if n.endswith(".txt")}

        # Write back with updated gold benchmark
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for rel_path, content in sorted(existing.items()):
                zf.writestr(rel_path, content)
            zf.writestr("gold_standard_test_100.json", gold_bytes)
            zf.writestr("gold_200_clean.json", gold_bytes)
            zf.writestr("SCHEMA.md", raw_schema)
        print(f"Re-packed {zpath} with 100% canonical gold benchmark.")

if __name__ == "__main__":
    main()

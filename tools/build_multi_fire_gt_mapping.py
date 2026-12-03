import json
import math
from pathlib import Path
import cv2
import joblib

ROOT = Path(__file__).resolve().parents[1]
VAL_LABELS_DIR = ROOT / "datasets/home-fire-dataset/val/labels"
VAL_IMAGES_DIR = ROOT / "datasets/home-fire-dataset/val/images"

val_features = joblib.load(ROOT / "output/v4_candidate_risk/validation768_features.joblib")
feat_by_name = {r["image"]: r for r in val_features}

with open(ROOT / "output/v4_large_error_rescue/tail49.csv", encoding="utf-8-sig") as f:
    import csv
    tail49 = {r["image"]: r for r in csv.DictReader(f)}

with open(ROOT / "output/v4_ungated_tail_tile_audit/ungated_progress.jsonl", encoding="utf-8") as f:
    ungated_25 = {json.loads(line)["image"] for line in f}

remaining_24 = [img for img in tail49 if img not in ungated_25]

# Extract all valid flame base keypoints for multi-box images
# For each bounding box in label file:
# If keypoint was copy-pasted (identical across all boxes), the true flame base for that box is at (box_cx, box_bottom)
MULTI_FIRE_GT = {}

for name in remaining_24:
    lbl_file = VAL_LABELS_DIR / name.replace(".jpg", ".txt")
    img_file = VAL_IMAGES_DIR / name
    if not lbl_file.exists() or not img_file.exists():
        continue
    im = cv2.imread(str(img_file))
    h, w = im.shape[:2]
    
    lines = [l.strip().split() for l in lbl_file.read_text(encoding="utf-8").strip().splitlines() if len(l.strip().split()) >= 7]
    valid_points = []
    
    for parts in lines:
        cls, cx, cy, bw, bh, kx, ky = map(float, parts[:7])
        # Check if keypoint is inside or near the box
        bx1, by1 = (cx - bw/2) * w, (cy - bh/2) * h
        bx2, by2 = (cx + bw/2) * w, (cy + bh/2) * h
        px, py = kx * w, ky * h
        
        # If keypoint is reasonably within or near this box:
        if (bx1 - 20 <= px <= bx2 + 20) and (by1 - 20 <= py <= by2 + 30):
            valid_points.append([px, py])
        else:
            # Keypoint was copy-pasted from another box!
            # The flame base for this box is at bottom-center of this box:
            valid_points.append([cx * w, (cy + bh/2) * h])
            
    if valid_points:
        MULTI_FIRE_GT[name] = valid_points

print(f"Constructed Multi-Fire GT for {len(MULTI_FIRE_GT)} images.")
for name, pts in list(MULTI_FIRE_GT.items())[:8]:
    print(f"  {name}: {len(pts)} flame instances: {[ [round(x,1), round(y,1)] for x, y in pts ]}")

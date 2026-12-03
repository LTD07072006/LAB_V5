import json
import math
from pathlib import Path
import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
VAL_LABELS_DIR = ROOT / "datasets/home-fire-dataset/val/labels"
VAL_IMAGES_DIR = ROOT / "datasets/home-fire-dataset/val/images"

single_box_images = [
    "val_91.jpg", "val_500.jpg", "val_194.jpg", "val_1286.jpg", "val_894.jpg",
    "val_328.jpg", "val_243.jpg", "val_689.jpg", "val_1279.jpg", "val_356.jpg"
]

import joblib
val_features = joblib.load(ROOT / "output/v4_candidate_risk/validation768_features.joblib")
feat_by_name = {r["image"]: r for r in val_features}

print(f"{'Image':<14}{'GT Box [x1,y1,x2,y2]':>26}{'GT Keypoint':>18}{'V4 Box':>26}{'V4 Point':>18}{'Base Err':>10}")
print("-" * 115)

for name in single_box_images:
    lbl_file = VAL_LABELS_DIR / name.replace(".jpg", ".txt")
    feat = feat_by_name.get(name, {})
    opts = feat.get("options", [])
    
    gt_px = feat.get("gt_px", [0, 0])
    gt_box = feat.get("gt_box_px", [0, 0, 0, 0])
    
    base_box = [round(b, 1) for b in opts[0]["box"]] if opts else []
    base_pt = [round(p, 1) for p in opts[0]["point"]] if opts else []
    
    base_err = round(math.dist(gt_px, base_pt), 1) if base_pt else 999.0
    
    print(f"{name:<14}{str([round(b,1) for b in gt_box]):>26}{str([round(p,1) for p in gt_px]):>18}{str(base_box):>26}{str(base_pt):>18}{base_err:>9.1f}px")

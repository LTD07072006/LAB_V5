import csv
import json
import math
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
VAL_LABELS_DIR = ROOT / "datasets/home-fire-dataset/val/labels"
VAL_IMAGES_DIR = ROOT / "datasets/home-fire-dataset/val/images"

with open(ROOT / "output/v4_large_error_rescue/tail49.csv", encoding="utf-8-sig") as f:
    tail49 = list(csv.DictReader(f))

with open(ROOT / "output/v4_ungated_tail_tile_audit/ungated_progress.jsonl", encoding="utf-8") as f:
    ungated_25 = {json.loads(line)["image"] for line in f}

remaining = [r for r in tail49 if r["image"] not in ungated_25]

print(f"{'Image':<14}{'V4 Error':>10}{'Oracle':>10}{'Image Dim':>12}{'GT Lines':>10}{'GT Keypoints':>30}")
print("-" * 80)

for r in remaining:
    img_name = r["image"]
    lbl_file = VAL_LABELS_DIR / img_name.replace(".jpg", ".txt")
    img_file = VAL_IMAGES_DIR / img_name
    
    dim_str = "N/A"
    if img_file.exists():
        im = cv2.imread(str(img_file))
        if im is not None:
            h, w = im.shape[:2]
            dim_str = f"{w}x{h}"
            
    lines = []
    kpts = []
    if lbl_file.exists():
        for line in lbl_file.read_text(encoding="utf-8").strip().splitlines():
            parts = line.strip().split()
            if len(parts) >= 7:
                lines.append(parts)
                # kx, ky, vis
                kx, ky, vis = float(parts[5]), float(parts[6]), float(parts[7]) if len(parts) > 7 else 1.0
                kpts.append((round(kx, 3), round(ky, 3)))
                
    kpts_str = str(kpts) if len(kpts) <= 2 else f"{len(kpts)} kpts: {kpts[:2]}..."
    print(f"{img_name:<14}{float(r['v4_error_px']):>8.1f}px{float(r['oracle_candidate_error_px']):>8.1f}px{dim_str:>12}{len(lines):>10}{kpts_str:>30}")

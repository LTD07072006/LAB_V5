"""Check if a denser V4 tile grid produces missing validation candidates."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "DDAF_Reproduction/work/data"
WEIGHTS = ROOT / "kaggle_outputs/flamefoot-train/runs/v4_targeted/weights/best.pt"
SELECTOR = ROOT / "output/v4_large_error_rescue"


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1]))
    return intersection / (area(a) + area(b) - intersection)


def tiles(image):
    height, width = image.shape[:2]
    tile_h, tile_w = math.ceil(height * .45), math.ceil(width * .45)
    return [(image[y:y + tile_h, x:x + tile_w], x, y)
            for y in sorted({0, (height - tile_h) // 2, height - tile_h})
            for x in sorted({0, (width - tile_w) // 2, width - tile_w})]


def candidates(model, image, device):
    height, width = image.shape[:2]
    views = tiles(image)
    detections = []
    for start in range(0, len(views), 3):
        chunk = views[start:start + 3]
        results = model.predict([crop for crop, _, _ in chunk], imgsz=960, conf=.15,
                                iou=.7, rect=False, device=device, verbose=False)
        for index, (result, (_, dx, dy)) in enumerate(zip(results, chunk, strict=True), start=start):
            if result.keypoints is None:
                continue
            for box, point, conf in zip(result.boxes.xyxy.cpu().tolist(),
                                        result.keypoints.xy[:, 0].cpu().tolist(),
                                        result.boxes.conf.cpu().tolist(), strict=True):
                x, y = point[0] + dx, point[1] + dy
                if not (0 <= x < width and 0 <= y < height):
                    continue
                translated = [box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy]
                if area(translated) > 0:
                    detections.append({"tile": index, "box": translated, "point": [x, y], "confidence": conf})
    return detections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selector-out", type=Path, default=SELECTOR)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    summary = json.loads((args.selector_out / "summary.json").read_text(encoding="utf-8"))
    names = summary["validation_tail_oracle"]["no_candidate_within100"]
    records = {record["name"]: record for record in json.loads((DATA / "val.json").read_text(encoding="utf-8"))}
    model = YOLO(str(WEIGHTS))
    rows = []
    for name in names:
        record = records[name]
        image = cv2.imread(str(DATA / "val/images" / name))
        if image is None or image.shape[:2] != (record["height"], record["width"]):
            raise ValueError(f"Image dimensions do not match: {name}")
        found = candidates(model, image, args.device)
        primary = max(record["objects"], key=lambda obj: area(obj["box"]))
        for c in found:
            c["error_px"] = math.dist(primary["point"], c["point"])
            c["gt_iou"] = iou(primary["box"], c["box"])
        row = {"image": name, "candidates": found,
               "best_error_px": min((c["error_px"] for c in found), default=None),
               "best_error_conf_ge_025_px": min((c["error_px"] for c in found if c["confidence"] >= .25), default=None),
               "best_box_iou": max((c["gt_iou"] for c in found), default=None)}
        rows.append(row)
        print(name, row["best_error_px"], row["best_error_conf_ge_025_px"], flush=True)
    report = {"protocol": "Only known validation failures with no cached candidate within 100 pixels. "
                          "V4 960-pixel inference on nine overlapping tiles of 45% image width and height. "
                          "Best candidate uses GT for evaluation only. This is a coverage diagnostic.",
              "cases": rows}
    (args.selector_out / "dense_tile_diagnostic.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Compare the existing ROI with a downward extension on frozen V4 detections."""
from __future__ import annotations

import argparse
import csv
from hashlib import file_digest
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from train_roi_refiner_v4_pilot import ROIHeatmapDSNT, crop_geometry, dsnt, norm_tensor


ROOT = Path(__file__).resolve().parents[1]
COMPARISON = ROOT / "DDAF_Reproduction"
DATA = COMPARISON / "work/data"
BASELINE = COMPARISON / "results/v4_validation_640_cpu"
CHECKPOINT = ROOT / "output/roi_refiner_v4_exif/roi_heatmap_dsnt.pt"
FUSION = CHECKPOINT.with_name("fusion_benchmark.json")
DOWNWARD_FRACTION = 0.25
TOLERANCE = 1e-6


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_rows():
    manifest = json.loads((DATA / "val.json").read_text(encoding="utf-8"))
    with (BASELINE / "per_image.csv").open(encoding="utf-8-sig", newline="") as stream:
        cached = {row["image"]: row for row in csv.DictReader(stream)}
    if set(cached) != {record["name"] for record in manifest}:
        raise ValueError("Validation manifests do not match")

    rows = []
    for record in manifest:
        primary = max(record["objects"], default=None,
                      key=lambda obj: (obj["box"][2] - obj["box"][0]) * (obj["box"][3] - obj["box"][1]))
        gt = primary["point"] if primary else None
        saved = cached[record["name"]]
        if gt != (json.loads(saved["gt_px"]) if saved["gt_px"] else None):
            raise ValueError(f"Point label mismatch: {record['name']}")
        if gt is None:
            continue
        box = json.loads(saved["v4_box"]) if saved["v4_box"] else None
        point = json.loads(saved["v4_px"]) if saved["v4_px"] else None
        row = {"image": record["name"], "width": record["width"], "height": record["height"],
               "gt": gt, "v4": point, "v4_box": box,
               "v4_box_iou": float(saved["v4_box_iou"]) if box is not None else None}
        if box is not None:
            row["gt_inside_box"] = box[0] <= gt[0] <= box[2] and box[1] <= gt[1] <= box[3]
        if point is not None and box is None:
            raise ValueError(f"Point without a V4 box: {record['name']}")
        if point is not None:
            left, top, side, _, _ = crop_geometry(
                {"selected": {"box": box, "point": point}}, row["width"], row["height"])
            row["current_roi"] = (left, top, side, side)
            row["down_roi"] = (left, top, side, side * (1 + DOWNWARD_FRACTION))
            row["v4_error"] = math.dist(point, gt)
            if abs(row["v4_error"] - float(saved["v4_error_px"])) > TOLERANCE:
                raise ValueError(f"V4 point error mismatch: {record['name']}")
            for mode in ("current", "down"):
                x0, y0, x1, y1 = crop_bounds(row[f"{mode}_roi"])
                row[f"{mode}_contains_gt"] = (
                    max(0, x0) <= gt[0] < min(row["width"], x1)
                    and max(0, y0) <= gt[1] < min(row["height"], y1))
        rows.append(row)
    return rows


def crop_bounds(roi):
    left, top, width, height = roi
    return round(left), round(top), round(left + width), round(top + height)


def containment(rows):
    available = [row for row in rows if "current_roi" in row]
    return {"point_labels": len(rows), "with_roi": len(available),
            "current_contains_gt": sum(row["current_contains_gt"] for row in available),
            "down_contains_gt": sum(row["down_contains_gt"] for row in available),
            "newly_covered": [row["image"] for row in available
                              if row["down_contains_gt"] and not row["current_contains_gt"]]}


def metrics(rows, method):
    errors = np.array([row[f"{method}_error"] for row in rows if f"{method}_error" in row])
    return {"scored": len(errors), "point_labels": len(rows),
            "mean_px": float(errors.mean()) if len(errors) else None,
            "median_px": float(np.median(errors)) if len(errors) else None,
            "p90_px": float(np.quantile(errors, .90)) if len(errors) else None,
            "pck25": int((errors <= 25).sum()), "pck50": int((errors <= 50).sum()),
            "over100": int((errors > 100).sum()), "missing": len(rows) - len(errors)}


@torch.inference_mode()
def predict_batch(model, rows, alpha):
    crops = []
    for row in rows:
        path = DATA / "val/images" / row["image"]
        with Image.open(path) as source:
            image = source.convert("RGB")
        if image.size != (row["width"], row["height"]):
            raise ValueError(f"Image dimensions do not match: {path}")
        for mode in ("current", "down"):
            crops.append(norm_tensor(image.crop(crop_bounds(row[f"{mode}_roi"]))))
    predictions = dsnt(model(torch.stack(crops))).tolist()
    for row, (current, down) in zip(rows, zip(predictions[::2], predictions[1::2], strict=True), strict=True):
        for mode, unit_point in (("current", current), ("down", down)):
            left, top, width, height = row[f"{mode}_roi"]
            point = [left + width * unit_point[0], top + height * unit_point[1]]
            blend = [v4 + alpha * (roi - v4) for v4, roi in zip(row["v4"], point, strict=True)]
            row[f"{mode}_direct"] = point
            row[f"{mode}_blend"] = blend
            row[f"{mode}_direct_error"] = math.dist(row["gt"], point)
            row[f"{mode}_blend_error"] = math.dist(row["gt"], blend)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "output/roi_downward_validation")
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.batch, args.threads) < 1:
        parser.error("--batch and --threads must be positive")
    torch.set_num_threads(args.threads)
    rows = load_rows()
    baseline = json.loads((BASELINE / "benchmark.json").read_text(encoding="utf-8"))
    frozen = metrics(rows, "v4")
    expected = baseline["point"]["v4"]
    if (frozen["point_labels"], frozen["scored"], frozen["pck25"], frozen["pck50"]) != (
            expected["point_labels"], expected["returned_points"], expected["pck25_count"], expected["pck50_count"]):
        raise ValueError("Frozen V4 count mismatch")
    if abs(frozen["mean_px"] - expected["mae_px"]) > TOLERANCE:
        raise ValueError("Frozen V4 mean mismatch")

    # IoU is used to describe failure modes after inference, never to route a prediction.
    wrong_box = [row for row in rows if row["v4_box_iou"] is not None and row["v4_box_iou"] < .5]
    matched_box = [row for row in rows if row["v4_box_iou"] is not None and row["v4_box_iou"] >= .5]
    severe = [row for row in rows if row.get("v4_error", 0) > 100]
    groups = {"all": rows, "v4_box_iou_gte_0_5": matched_box, "v4_box_iou_lt_0_5": wrong_box,
              "v4_error_over100": severe,
              "v4_error_over100_with_gt_outside_box": [row for row in severe if not row["gt_inside_box"]]}
    geometry = {key: containment(value) for key, value in groups.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "containment.json").write_text(json.dumps(geometry, indent=2), encoding="utf-8")
    print("ROI containment:", geometry["all"], flush=True)

    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    alpha = json.loads(FUSION.read_text(encoding="utf-8"))["locked_alpha"]
    model = ROIHeatmapDSNT().eval()
    model.load_state_dict(checkpoint["state_dict"])
    available = [row for row in rows if "current_roi" in row]
    for start in range(0, len(available), args.batch):
        predict_batch(model, available[start:start + args.batch], alpha)
        if start % (8 * args.batch) == 0 or start + args.batch >= len(available):
            print(f"{min(start + args.batch, len(available))}/{len(available)} images", flush=True)

    methods = ("v4", "current_direct", "down_direct", "current_blend", "down_blend")
    groups["gt_newly_covered"] = [row for row in available
                                if row["down_contains_gt"] and not row["current_contains_gt"]]
    groups["val_91"] = [row for row in rows if row["image"] == "val_91.jpg"]
    summary = {
        "protocol": "Home-Fire validation, frozen V4 boxes/points from 640 px CPU benchmark. "
                    "Only the bottom edge is extended by 25% of the original ROI side. "
                    "Both crops use the existing 224x224 input and the same frozen DSNT checkpoint. "
                    "The rectangular crop is resized to square. No settings selected on this split. "
                    "Mean/P90 use returned points, PCK uses all labels in each group.",
        "downward_fraction": DOWNWARD_FRACTION, "locked_alpha": alpha,
        "inputs": {str(path.relative_to(ROOT)): digest(path) for path in
                   (BASELINE / "per_image.csv", DATA / "val.json", CHECKPOINT, FUSION)},
        "containment": geometry,
        "metrics": {key: {method: metrics(value, method) for method in methods}
                    for key, value in groups.items()},
        "background": {"images": sum(not record["objects"] for record in
                                    json.loads((DATA / "val.json").read_text(encoding="utf-8"))),
                       "v4_false_positive_images": expected["background_fp_images"],
                       "policy": "ROI changes only the point of an existing detection."},
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    columns = sorted({key for row in rows for key in row})
    with (args.out / "per_image.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary["metrics"]["all"], indent=2), flush=True)


if __name__ == "__main__":
    main()

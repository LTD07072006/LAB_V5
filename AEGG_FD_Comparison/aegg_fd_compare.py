"""Apply the AEGG-FD paper's image-processing centre step to fixed V4 boxes."""

import argparse
import ast
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DATA = PROJECT / "DDAF_Reproduction/work/data"
V4_RESULTS = PROJECT / "DDAF_Reproduction/results/v4_validation_640_cpu"
PAPER_URL = "https://www.mdpi.com/2076-3417/14/3/989"


def parse_list(value):
    if not value:
        return None
    return ast.literal_eval(value)


def box_area(box):
    if box is None:
        return 0.0
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def box_iou(a, b):
    if a is None or b is None:
        return None
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    return inter / max(box_area(a) + box_area(b) - inter, 1e-12)


def read_v4(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return {row["image"]: {
            "box": parse_list(row.get("v4_box", "")),
            "point": parse_list(row.get("v4_px", "")),
        } for row in csv.DictReader(stream)}


def primary_object(objects):
    return max(objects, key=lambda item: box_area(item["box"]), default=None)


def aegg_fd_point(image, box, method):
    """Paper-described crop -> grayscale -> blur -> morphology -> brightest point."""
    height, width = image.shape[:2]
    x0 = max(0, min(width - 1, math.floor(box[0])))
    y0 = max(0, min(height - 1, math.floor(box[1])))
    x1 = max(x0 + 1, min(width, math.ceil(box[2])))
    y1 = max(y0 + 1, min(height, math.ceil(box[3])))
    crop = image[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    if method == "aegg_fd_open3":
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        finished = cv2.morphologyEx(blurred, cv2.MORPH_OPEN, kernel)
    elif method == "gray_gaussian_max":
        finished = blurred
    else:
        raise ValueError(method)
    _, max_value, _, (px, py) = cv2.minMaxLoc(finished)
    return [float(x0 + px), float(y0 + py)], int(max_value)


def summarize(errors, denominator, good_box=None):
    returned = [(index, value) for index, value in enumerate(errors) if value is not None]
    vals = np.asarray([value for _, value in returned], dtype=float)
    result = {
        "labelled_images": denominator,
        "returned_points": len(vals),
        "coverage": len(vals) / denominator if denominator else None,
        "mae_px_on_returned": float(vals.mean()) if len(vals) else None,
        "median_px_on_returned": float(np.median(vals)) if len(vals) else None,
        "p90_px_on_returned": float(np.quantile(vals, .9)) if len(vals) else None,
    }
    for threshold in (5, 25, 50):
        n = sum(value is not None and value <= threshold for value in errors)
        result[f"pck{threshold}"] = {"correct": n, "total_labelled": denominator,
                                      "fraction": n / denominator if denominator else None}
    if good_box is not None:
        indices = [i for i, ok in enumerate(good_box) if ok]
        good_errors = [errors[i] for i in indices]
        valid = np.asarray([value for value in good_errors if value is not None], dtype=float)
        result["on_v4_box_iou50"] = {
            "labelled_images": len(indices),
            "returned_points": len(valid),
            "mae_px_on_returned": float(valid.mean()) if len(valid) else None,
            "median_px_on_returned": float(np.median(valid)) if len(valid) else None,
            **{f"pck{threshold}": {
                "correct": sum(value is not None and value <= threshold for value in good_errors),
                "total_good_boxes": len(indices),
            } for threshold in (5, 25, 50)},
        }
    return result


def run_split(split, prediction_file, output):
    annotations = json.loads((DATA / f"{split}.json").read_text(encoding="utf-8"))
    predictions = read_v4(prediction_file)
    rows = []
    for record in annotations:
        name = record["name"]
        obj = primary_object(record["objects"])
        if obj is None or obj["point"] is None:
            continue
        gt = obj["point"]
        pred = predictions.get(name, {})
        box, v4_point = pred.get("box"), pred.get("point")
        image = cv2.imread(str(DATA / split / "images" / name), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(DATA / split / "images" / name)
        outputs = {"v4": v4_point, "aegg_fd_open3": None, "gray_gaussian_max": None}
        scores = {}
        if box is not None:
            for method in ("aegg_fd_open3", "gray_gaussian_max"):
                outputs[method], scores[method] = aegg_fd_point(image, box, method)
        row = {"image": name, "gt_px": gt, "v4_box": box,
               "v4_box_iou": box_iou(obj["box"], box)}
        for method, point in outputs.items():
            row[f"{method}_px"] = point
            row[f"{method}_error_px"] = math.dist(point, gt) if point is not None else None
            if point is not None:
                row[f"{method}_dx_px"] = point[0] - gt[0]
                row[f"{method}_dy_px"] = point[1] - gt[1]
            if method in scores:
                row[f"{method}_max_gray"] = scores[method]
        rows.append(row)

    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / f"{split}_per_image.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        fields = list(rows[0]) if rows else []
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict))
                             else value for key, value in row.items()})

    positives = len(rows)
    good_box = [row["v4_box_iou"] is not None and row["v4_box_iou"] >= .5 for row in rows]
    errors = {method: [row[f"{method}_error_px"] for row in rows]
              for method in ("v4", "aegg_fd_open3", "gray_gaussian_max")}
    report = {
        "split": split,
        "labelled_positive_images": positives,
        "protocol": "Use the same V4 predicted box for V4's keypoint and both image-processing points.",
        "box_iou50_images": sum(good_box),
        "methods": {name: summarize(values, positives, good_box) for name, values in errors.items()},
        "mean_signed_offset_px": {
            method: {
                "dx": float(np.mean([r[f"{method}_dx_px"] for r in rows if r.get(f"{method}_dx_px") is not None])),
                "dy": float(np.mean([r[f"{method}_dy_px"] for r in rows if r.get(f"{method}_dy_px") is not None])),
            } for method in errors
        },
        "paired_vs_v4": {},
    }
    for method in ("aegg_fd_open3", "gray_gaussian_max"):
        valid = [(a, b) for a, b in zip(errors["v4"], errors[method]) if a is not None and b is not None]
        report["paired_vs_v4"][method] = {
            "common_returned_points": len(valid),
            "mae_delta_v4_minus_method_px": float(np.mean([a - b for a, b in valid])) if valid else None,
            **{f"pck{threshold}_delta_count_method_minus_v4": sum(
                b is not None and b <= threshold for b in errors[method]
            ) - sum(a is not None and a <= threshold for a in errors["v4"])
               for threshold in (5, 25, 50)},
        }
    report["implementation"] = {
        "source": PAPER_URL,
        "steps": ["crop fixed V4 box", "BGR to grayscale", "Gaussian blur 5x5", "3x3 morphological opening", "brightest pixel location"],
        "paper_unspecified_parameters": ["Gaussian kernel size", "morphology kernel shape and size", "exact brightest-region centroid rule"],
        "interpretation": "A transparent paper-inspired reimplementation, not the authors' released code or an exact reproduction.",
        "target_warning": "The paper localizes flame centre. Scores here use flame_foot labels, so this evaluates transfer from centre to foot, not same-target benchmark parity.",
    }
    (output / f"{split}_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test", "both"), default="both")
    parser.add_argument("--val-predictions", type=Path, default=V4_RESULTS / "per_image.csv")
    parser.add_argument("--test-predictions", type=Path,
                        default=PROJECT / "DDAF_Reproduction/results/v4_test_640_cpu/per_image.csv")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    reports = {}
    for split in (("val", "test") if args.split == "both" else (args.split,)):
        pred_path = args.val_predictions if split == "val" else args.test_predictions
        if not pred_path.is_file():
            raise FileNotFoundError(f"Need V4 predictions first: {pred_path}")
        reports[split] = run_split(split, pred_path, args.output)
        print(json.dumps({split: reports[split]["methods"]}, ensure_ascii=False, indent=2))
    (args.output / "aegg_fd_protocol.json").write_text(json.dumps({
        "paper": PAPER_URL,
        "paper_reported": {"dataset_images": 7149, "fire_images": 4248, "fire_like_images": 2901,
                           "split": "random 80/20", "training_epochs": 150,
                           "mAP50_percent": 84.7, "fps": 60.2, "parameters_m": 5.24,
                           "gflops": 6.2},
        "data_availability": "The paper states data are available from the corresponding author on request.",
        "limits": ["different dataset", "different localization target (flame centre vs flame_foot)",
                   "article does not specify exact image-processing kernel sizes", "author code not used"],
        "results": {split: str((args.output / f"{split}_summary.json").name) for split in reports},
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

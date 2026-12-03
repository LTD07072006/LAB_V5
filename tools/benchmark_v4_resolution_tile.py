"""Measure full-frame V4 and a selective 960 px tile/crop verifier on validation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from diagnose_v4_tail_tile_coverage import tiles

ROOT = Path(__file__).resolve().parents[1]
REPRO = ROOT / "DDAF_Reproduction"
sys.path.insert(0, str(REPRO))
from compare import area, box_iou, decode_input
from train import upstream

DATA = REPRO / "work/data"
V4 = ROOT / "kaggle_outputs/flamefoot-train/runs/v4_targeted/weights/best.pt"
REFERENCE = REPRO / "results/v4_validation_640_cpu"
OUT = ROOT / "output/v4_resolution_tile_ablation"
CONFIG = {
    "base_conf": .25, "weak_box_conf": .50, "weak_kp_conf": .55,
    "small_box_fraction": .05, "small_box_conf": .80,
    "competing_iou": .20, "competing_conf_fraction": .50,
    "tile_imgsz": 960, "tile_conf": .15, "tile_count": 9,
    "confirm_context": 2.6, "confirm_min_side_px": 160,
    "confirm_iou": .35, "confirm_min_conf": .25, "confirm_min_kp": .40,
    "confirm_point_fraction": .35, "confirm_min_point_radius_px": 16,
    "min_confirm_score": .65, "score_margin": .20, "max_alternatives": 2,
}


def span(box):
    return max(box[2] - box[0], box[3] - box[1])


def diagonal(box):
    return math.hypot(box[2] - box[0], box[3] - box[1])


def candidate(box, point, score, kp, dx=0, dy=0):
    return {"box": [box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy],
            "point": [point[0] + dx, point[1] + dy] if point is not None else None,
            "conf": score, "kp": kp}


def valid_point(det, image):
    p = det["point"]
    return p is not None and 0 <= p[0] < image.shape[1] and 0 <= p[1] < image.shape[0]


def read_detections(result):
    boxes = result.boxes.xyxy.cpu().tolist()
    conf = result.boxes.conf.cpu().tolist()
    points = result.keypoints.xy[:, 0].cpu().tolist() if result.keypoints is not None else [None] * len(boxes)
    kp = result.keypoints.conf if result.keypoints is not None else None
    keypoint_scores = kp[:, 0].cpu().tolist() if kp is not None else [0.] * len(boxes)
    return list(zip(boxes, points, conf, keypoint_scores, strict=True))


def full_frame(model, image, size, device, scale_coords):
    tensor, ratio, pad = decode_input(image, size, torch.device(device))
    result = model.predict(tensor, imgsz=size, device=device, conf=.001, iou=.65,
                           max_det=100, verbose=False)[0]
    boxes = result.boxes.xyxy.clone()
    scale_coords(tensor.shape[2:], boxes, image.shape[:2], ratio_pad=(ratio, pad))
    detections = []
    for box, (_, point, score, kp) in zip(boxes.cpu().tolist(), read_detections(result), strict=True):
        if area(box) <= 0 or not math.isfinite(score):
            continue
        if point is not None and all(map(math.isfinite, point)):
            point = [(point[0] - pad[0]) / ratio[0], (point[1] - pad[1]) / ratio[1]]
        else:
            point = None
        detections.append(candidate(box, point, score, kp))
    return detections


def select_full(detections):
    eligible = [det for det in detections if det["conf"] >= CONFIG["base_conf"]]
    return max(eligible, key=lambda det: (area(det["box"]), det["conf"]), default=None)


def trigger(base, detections, image):
    if base is None:
        return None
    if base["conf"] < CONFIG["weak_box_conf"] or base["kp"] < CONFIG["weak_kp_conf"]:
        return "weak_full"
    if (span(base["box"]) / max(image.shape[:2]) < CONFIG["small_box_fraction"]
            and base["conf"] < CONFIG["small_box_conf"]):
        return "small_full"
    if any(other is not base and other["conf"] >= max(.15, base["conf"] * CONFIG["competing_conf_fraction"])
           and box_iou(base["box"], other["box"]) < CONFIG["competing_iou"] for other in detections):
        return "competing_full"
    return None


def crop_detections(model, crops, image, device):
    outputs = []
    for start in range(0, len(crops), 3):
        chunk = crops[start:start + 3]
        results = model.predict([crop for crop, _, _ in chunk], imgsz=CONFIG["tile_imgsz"],
                                conf=CONFIG["tile_conf"], iou=.65, rect=False, device=device, verbose=False)
        for result, (_, dx, dy) in zip(results, chunk, strict=True):
            group = [candidate(box, point, score, kp, dx, dy)
                     for box, point, score, kp in read_detections(result) if area(box) > 0]
            outputs.append([det for det in group if valid_point(det, image)])
    return outputs


def quality(det):
    return math.sqrt(det["conf"] * det["kp"])


def context_crop(image, box):
    height, width = image.shape[:2]
    x0, y0, x1, y1 = box
    side = max(CONFIG["confirm_min_side_px"], CONFIG["confirm_context"] * span(box))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left, top = max(0, math.floor(cx - side / 2)), max(0, math.floor(cy - side / 2))
    right, bottom = min(width, math.ceil(cx + side / 2)), min(height, math.ceil(cy + side / 2))
    return image[top:bottom, left:right], left, top


def confirmation(original, context_detections):
    radius = max(CONFIG["confirm_min_point_radius_px"],
                 CONFIG["confirm_point_fraction"] * diagonal(original["box"]))
    matches = [det for det in context_detections
               if det["conf"] >= CONFIG["confirm_min_conf"]
               and det["kp"] >= CONFIG["confirm_min_kp"]
               and box_iou(det["box"], original["box"]) >= CONFIG["confirm_iou"]
               and (original["point"] is None or math.dist(det["point"], original["point"]) <= radius)]
    return max((quality(det) for det in matches), default=None)


def hybrid(model, image, base, reason, device):
    audit = {"trigger": reason, "tile_candidates": 0, "competing_regions": 0, "base_verified": None,
             "alternative_confirmations": [], "replaced": False}
    if reason is None:
        return base, audit
    tile_groups = crop_detections(model, tiles(image), image, device)
    proposals = [det for group in tile_groups for det in group]
    audit["tile_candidates"] = len(proposals)
    alternatives = []
    for det in sorted(proposals, key=quality, reverse=True):
        if (box_iou(det["box"], base["box"]) < CONFIG["competing_iou"]
                and all(box_iou(det["box"], alt["box"]) < .35 for alt in alternatives)):
            alternatives.append(det)
            if len(alternatives) == CONFIG["max_alternatives"]:
                break
    audit["competing_regions"] = len(alternatives)
    if not alternatives:
        return base, audit
    checked = [base, *alternatives]
    crop_results = crop_detections(model, [context_crop(image, det["box"]) for det in checked], image, device)
    scores = [confirmation(det, results) for det, results in zip(checked, crop_results, strict=True)]
    baseline_score = scores[0]
    audit["base_verified"] = baseline_score
    audit["alternative_confirmations"] = [
        {"box": det["box"], "point": det["point"], "tile_conf": det["conf"], "confirmation": score}
        for det, score in zip(alternatives, scores[1:], strict=True)]
    threshold = max(CONFIG["min_confirm_score"], (baseline_score or 0.) + CONFIG["score_margin"])
    eligible = [(score, det) for det, score in zip(alternatives, scores[1:], strict=True)
                if score is not None and score >= threshold]
    if eligible:
        audit["replaced"] = True
        return max(eligible, key=lambda item: item[0])[1], audit
    return base, audit


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_progress(path):
    if not path.exists():
        return {}
    rows = {}
    with path.open("rb+") as stream:
        while line := stream.readline():
            if not line.endswith(b"\n"):
                stream.truncate(stream.tell() - len(line))
                break
            row = json.loads(line)
            rows[row["image"]] = row
    return rows


def metrics(rows, method, reference="full640"):
    errors, before, after, latencies = [], [], [], []
    positive = background = fp = rescued = new = prior_large_missing = 0
    for row in rows:
        current = row[method]
        base = row[reference]
        p = current["point"] if current else None
        b = base["point"] if base else None
        gt = row["gt"]
        if gt is None:
            background += 1
            fp += current is not None
        else:
            positive += 1
            e = math.dist(p, gt) if p is not None else None
            e0 = math.dist(b, gt) if b is not None else None
            if e is not None:
                errors.append(e)
                if e0 is not None:
                    before.append(e0)
                    after.append(e)
                rescued += e <= 100 and e0 is not None and e0 > 100
                new += e > 100 and (e0 is None or e0 <= 100)
            elif e0 is not None and e0 > 100:
                prior_large_missing += 1
        if row.get(f"{method}_ms") is not None:
            latencies.append(row[f"{method}_ms"])
    return {"point_labels": positive, "scored": len(errors), "missing": positive - len(errors),
            "mean_px": float(np.mean(errors)) if errors else None,
            "p90_px": float(np.quantile(errors, .9)) if errors else None,
            "paired_n": len(before), "paired_v4_mean_px": float(np.mean(before)) if before else None,
            "paired_mean_px": float(np.mean(after)) if after else None,
            "pck25": sum(e <= 25 for e in errors), "pck50": sum(e <= 50 for e in errors),
            "over100": sum(e > 100 for e in errors), "over100_or_missing": sum(e > 100 for e in errors) + positive - len(errors),
            "rescued100": rescued, "new100": new, "prior_large_now_missing": prior_large_missing,
            "background": background, "background_fp": fp,
            "mean_ms": float(np.mean(latencies)) if latencies else None,
            "median_ms": float(np.median(latencies)) if latencies else None}


def collect(args):
    upstream()
    from utils.general import scale_coords

    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    path = args.out / "hybrid_progress.jsonl"
    plan = {"rules": CONFIG, "weights_sha256": file_hash(V4), "val_sha256": file_hash(DATA / "val.json"),
            "device": args.device, "threads": args.threads, "torch": str(torch.__version__)}
    protocol_path = args.out / "hybrid_protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != plan:
        raise ValueError("Different run protocol. Use a new output directory.")
    protocol_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    rows = load_progress(path)
    records = json.loads((DATA / "val.json").read_text(encoding="utf-8"))
    model = YOLO(str(V4))
    pending = [record for record in records if record["name"] not in rows]
    with path.open("a", encoding="utf-8", newline="\n") as stream, torch.inference_mode():
        for index, record in enumerate(pending, 1):
            name = record["name"]
            image = cv2.imread(str(DATA / "val/images" / name))
            if image is None or image.shape[:2] != (record["height"], record["width"]):
                raise ValueError(f"Image dimensions do not match: {name}")
            if index == 1:
                full_frame(model, image, 640, args.device, scale_coords)
            start = perf_counter()
            detections = full_frame(model, image, 640, args.device, scale_coords)
            base = select_full(detections)
            base_ms = (perf_counter() - start) * 1000
            reason = trigger(base, detections, image)
            selected, audit = hybrid(model, image, base, reason, args.device)
            total_ms = (perf_counter() - start) * 1000
            primary = max(record["objects"], key=lambda obj: area(obj["box"]), default=None)
            row = {"image": name, "gt": primary["point"] if primary else None,
                   "full640": base, "hybrid": selected, "full640_ms": base_ms, "hybrid_ms": total_ms,
                   "verification": audit}
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            rows[name] = row
            if index == 1 or index % 50 == 0 or index == len(pending):
                print(f"Hybrid {len(rows)}/{len(records)}", flush=True)
    result = [rows[record["name"]] for record in records]
    base = metrics(result, "full640")
    frozen = json.loads((REFERENCE / "benchmark.json").read_text(encoding="utf-8"))["point"]["v4"]
    if (base["scored"], base["pck25"], base["pck50"], base["background_fp"]) != (
            frozen["returned_points"], frozen["pck25_count"], frozen["pck50_count"], frozen["background_fp_images"]):
        raise ValueError(f"640 reference count mismatch: {base}")
    if abs(base["mean_px"] - frozen["mae_px"]) > .01:
        raise ValueError(f"640 reference mean mismatch: {base}")
    print(json.dumps({"full640": base, "hybrid": metrics(result, "hybrid")}, indent=2), flush=True)


def load_full960(path):
    with (path / "per_image.csv").open(newline="", encoding="utf-8-sig") as stream:
        output = {}
        for row in csv.DictReader(stream):
            box = json.loads(row["v4_box"]) if row["v4_box"] else None
            point = json.loads(row["v4_px"]) if row["v4_px"] else None
            output[row["image"]] = {"box": box, "point": point} if box else None
        return output


def summarize(args, include_full960=True):
    rows = list(load_progress(args.out / "hybrid_progress.jsonl").values())
    records = json.loads((DATA / "val.json").read_text(encoding="utf-8"))
    if {r["image"] for r in rows} != {r["name"] for r in records}:
        raise ValueError("Hybrid is incomplete")
    methods = ["full640", "hybrid"]
    if include_full960:
        full960 = load_full960(args.out / "full960")
        if set(full960) != {r["image"] for r in rows}:
            raise ValueError("The full960 run used a different set of images")
        for row in rows:
            row["full960"] = full960[row["image"]]
        methods.insert(1, "full960")
    report = {"validation_images": len(rows), "protocol": CONFIG,
              "limits": "Fixed rules chosen before this run, previously explored validation. Hybrid "
                        "can move a detection to a different region but preserves image-level detection "
                        "coverage. Latency measured on CPU in the experiment environment.",
              "triggered": sum(bool(r["verification"]["trigger"]) for r in rows),
              "two_regions_checked": sum(r["verification"]["competing_regions"] > 0 for r in rows),
              "replacements": sum(r["verification"]["replaced"] for r in rows),
              "metrics": {method: metrics(rows, method) for method in methods}}
    if include_full960:
        ref960 = json.loads((args.out / "full960/benchmark.json").read_text(encoding="utf-8"))
        report["full960_speed"] = ref960["speed"]["v4"]
    report_path = args.out / ("summary.json" if include_full960 else "hybrid_summary.json")
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    with (args.out / "per_image.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        columns = ["image", "gt", "trigger", "replaced"]
        for method in methods:
            columns += [f"{method}_point", f"{method}_box", f"{method}_error_px"]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            item = {"image": row["image"], "gt": row["gt"], "trigger": row["verification"]["trigger"],
                    "replaced": row["verification"]["replaced"]}
            for method in methods:
                det = row[method]
                point = det["point"] if det else None
                item[f"{method}_point"] = point
                item[f"{method}_box"] = det["box"] if det else None
                item[f"{method}_error_px"] = math.dist(point, row["gt"]) if point and row["gt"] else None
            writer.writerow(item)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize(args)
    else:
        collect(args)
        summarize(args, include_full960=(args.out / "full960/benchmark.json").is_file())


if __name__ == "__main__":
    main()

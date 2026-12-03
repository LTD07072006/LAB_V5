"""Force V4 flip and 960 px tile views on large-error images missed by the gate."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import benchmark_v4_resolution_tile as experiment

OUT = ROOT / "output/v4_ungated_tail_tile_audit"


def mirror(detection, width):
    if detection is None:
        return None
    box = detection["box"]
    point = detection["point"]
    return {**detection,
            "box": [width - box[2], box[1], width - box[0], box[3]],
            "point": [width - point[0], point[1]] if point else None}


def distance(a, b):
    return math.dist(a, b) if a is not None and b is not None else None


def main():
    root = experiment.ROOT
    repro = root / "DDAF_Reproduction"
    sys.path.insert(0, str(repro))
    experiment.upstream()
    from utils.general import scale_coords
    from ultralytics import YOLO

    torch.set_num_threads(2)
    cv2.setNumThreads(1)

    existing = experiment.OUT / "per_image.csv"
    with existing.open(newline="", encoding="utf-8-sig") as stream:
        records = [row for row in csv.DictReader(stream)
                   if row["full640_error_px"] and float(row["full640_error_px"]) > 100
                   and not row["trigger"]]
    records.sort(key=lambda row: -float(row["full640_error_px"]))
    if len(records) != 25:
        raise ValueError(f"Expected 25 ungated tail images, got {len(records)}")

    images = json.loads((repro / "work/data/val.json").read_text(encoding="utf-8"))
    image_records = {record["name"]: record for record in images}
    model = YOLO(str(experiment.V4))
    out_file = OUT / "ungated_progress.jsonl"
    OUT.mkdir(parents=True, exist_ok=True)
    completed = {}
    if out_file.exists():
        with out_file.open(encoding="utf-8") as stream:
            completed = {row["image"]: row for row in map(json.loads, stream) if row.get("complete")}

    mode = "a" if out_file.exists() else "w"
    with out_file.open(mode, encoding="utf-8", newline="\n") as stream, torch.inference_mode():
        for index, record in enumerate(records, 1):
            name = record["image"]
            if name in completed:
                continue
            image = cv2.imread(str(repro / "work/data/val/images" / name))
            if image is None:
                raise ValueError(f"Cannot read {name}")
            start = perf_counter()
            full_detections = experiment.full_frame(model, image, 640, "cpu", scale_coords)
            full = experiment.select_full(full_detections)
            flipped_image = cv2.flip(image, 1)
            flip_detections = experiment.full_frame(model, flipped_image, 640, "cpu", scale_coords)
            flip = experiment.select_full(flip_detections)
            flip = mirror(flip, image.shape[1])
            candidates = [candidate for group in experiment.crop_detections(
                model, experiment.tiles(image), image, "cpu") for candidate in group]
            gt = json.loads(record["gt"])
            base_box = full["box"] if full else None
            diag = experiment.diagonal(base_box) if base_box else None
            flip_dist = distance(full["point"], flip["point"]) if full and flip else None
            ranked = sorted(candidates, key=experiment.quality, reverse=True)
            distinct = []
            for candidate in ranked:
                if all(experiment.box_iou(candidate["box"], old["box"]) < .35 for old in distinct):
                    distinct.append(candidate)
                if len(distinct) == 5:
                    break
            best = min(candidates, key=lambda item: distance(item["point"], gt) or math.inf,
                       default=None)
            result = {
                "image": name, "gt": gt, "prior_error_px": float(record["full640_error_px"]),
                "full": full, "flip": flip, "flip_distance_px": flip_dist,
                "flip_distance_over_box_diag": flip_dist / max(diag or 1, 1),
                "box_conf": full["conf"] if full else None,
                "kp_conf": full["kp"] if full else None,
                "box_fraction": experiment.span(base_box) / max(image.shape[:2]) if base_box else None,
                "box_touches_image_edge": bool(base_box and (base_box[0] < 8 or base_box[1] < 8
                    or base_box[2] > image.shape[1] - 8 or base_box[3] > image.shape[0] - 8)),
                "tile_candidates": len(candidates),
                "best_tile_error_px": distance(best["point"], gt) if best else None,
                "top_distinct_tile_candidates": [
                    {**candidate, "error_px": distance(candidate["point"], gt)}
                    for candidate in distinct],
                "elapsed_s": perf_counter() - start, "complete": True,
            }
            stream.write(json.dumps(result, allow_nan=False) + "\n")
            stream.flush()
            print(f"{index}/{len(records)} {name} tile_candidates={len(candidates)}", flush=True)

    rows = [completed.get(row["image"]) for row in records]
    with out_file.open(encoding="utf-8") as stream:
        rows = {row["image"]: row for row in map(json.loads, stream) if row.get("complete")}
    results = [rows[row["image"]] for row in records]
    summary = {
        "images": len(results),
        "protocol": "The 25 validation images where frozen V4 exceeds 100 px and the prior gate did not trigger. "
                    "Forced one horizontal flip at 640 and all nine 960 px tiles. Diagnostic use only, "
                    "since these images were selected using their validation errors.",
        "tile_candidate_coverage_within_100": sum((row["best_tile_error_px"] or math.inf) <= 100 for row in results),
        "tile_candidate_coverage_within_50": sum((row["best_tile_error_px"] or math.inf) <= 50 for row in results),
        "flip_disagreement_over_0_25_boxdiag": sum(row["flip_distance_over_box_diag"] > .25
                                                       for row in results if row["flip_distance_px"] is not None),
        "flip_available": sum(row["flip_distance_px"] is not None for row in results),
        "mean_tile_candidates": sum(row["tile_candidates"] for row in results) / len(results),
        "mean_extra_inference_s": sum(row["elapsed_s"] for row in results) / len(results),
    }
    proposed_gate = [row for row in results if row["box_fraction"] < .20
                     or row["box_touches_image_edge"]
                     or row["flip_distance_over_box_diag"] > .05]
    summary["diagnostic_gate"] = {
        "rule": "box span / image long side < 0.20 OR box within 8 px of image edge "
                "OR flip point disagreement > 0.05 x full-frame box diagonal",
        "triggered_of_25": len(proposed_gate),
        "triggered_with_tile_candidate_within_100": sum(
            (row["best_tile_error_px"] or math.inf) <= 100 for row in proposed_gate),
        "candidate_missed_by_gate": [row["image"] for row in results if row not in proposed_gate
                                     and (row["best_tile_error_px"] or math.inf) <= 100],
        "triggered_without_candidate_within_100": [row["image"] for row in proposed_gate
                                                    if (row["best_tile_error_px"] or math.inf) > 100],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (OUT / "ungated_cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["image", "prior_error_px", "box_conf", "kp_conf", "box_fraction",
                  "box_touches_image_edge", "flip_distance_px", "flip_distance_over_box_diag",
                  "tile_candidates", "best_tile_error_px", "elapsed_s"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in fields} for row in results)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

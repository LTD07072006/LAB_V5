"""Measure the false alarms added by V4 tile fallback on background images."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
from ultralytics import YOLO, __version__

from benchmark_v4_inference import BATCH, DATA, OVERLAP, ROOT, WEIGHTS, Candidate, candidates, choose, iou, tiles


def alternate_tiles(image):
    # Same four windows as benchmark_v4_consensus.tile_evidence.
    h, w = image.shape[:2]
    tw, th = math.ceil(w * 2 / 3), math.ceil(h * 2 / 3)
    return [(image[y:y + th, x:x + tw].copy(), (x, y))
            for y in (0, h - th) for x in (0, w - tw)]


def measure(model, paths, rule, device):
    counters = {stage: {"inputs": 0, "seconds": 0.0} for stage in ("full", "tile", "confirmation")}

    def predict(images, stage):
        start = time.perf_counter()
        results = model.predict(images, imgsz=768, conf=.15, iou=.7, batch=BATCH,
                                rect=False, device=device, verbose=False)
        counters[stage]["inputs"] += len(images)
        counters[stage]["seconds"] += time.perf_counter() - start
        if len(images) != len(results):
            raise RuntimeError(f"Missing predictions in {stage}")
        return results

    def scan(entries, make_windows, stage):
        for start in range(0, len(entries), max(1, BATCH // 4)):
            batch = entries[start:start + max(1, BATCH // 4)]
            windows = [list(make_windows(image)) for _, image in batch]
            flattened = [w for group in windows for w in group]
            results = iter(predict([w[0] for w in flattened], stage))
            for (row, image), group in zip(batch, windows):
                items = [c for _, offset in group
                         for c in candidates(next(results), stage, offset)]
                yield row, image, items

    rows = []
    for start in range(0, len(paths), BATCH):
        batch = paths[start:start + BATCH]
        results = predict([str(p) for p in batch], "full")
        pending, follow_up = [], []
        for path, result in zip(batch, results):
            if Path(result.path).name != path.name:
                raise RuntimeError(f"Prediction order mismatch for {path.name}")
            full = choose(candidates(result, "full"), "confidence")
            row = {"image": path.name, "full": asdict(full) if full else None,
                   "tile": None, "tile_verified": False, "confirmation": None}
            rows.append(row)
            if full is None:
                pending.append((row, result.orig_img))
        for row, image, items in scan(pending, tiles, "tile"):
            selected = choose(items, "confidence")
            if selected is not None:
                row["tile"] = asdict(selected)
                follow_up.append((row, image))
        for row, _, items in scan(follow_up, alternate_tiles, "confirmation"):
            original = Candidate(**row["tile"])
            x1, y1, x2, y2 = original.box
            diagonal = max(1., math.hypot(x2 - x1, y2 - y1))
            overlap, agreement = rule
            matches = [c for c in items if iou(original, c) >= overlap
                       and math.dist(original.point, c.point) <= agreement * diagonal]
            if matches:
                row["tile_verified"] = True
                row["confirmation"] = asdict(max(matches, key=lambda c: (iou(original, c), c.conf)))
        if (start // BATCH + 1) % 4 == 0 or start + BATCH >= len(paths):
            print(f"{len(rows)}/{len(paths)} background images", flush=True)
    return rows, counters


def summarize(rows):
    n = len(rows)
    full = sum(r["full"] is not None for r in rows)
    added = sum(r["tile"] is not None for r in rows)
    confirmed = sum(r["tile_verified"] for r in rows)
    if not 0 <= confirmed <= added <= n - full:
        raise RuntimeError("Tile detections must be a subset of full-image misses")
    return {"background_images": n, "full_fp": full, "tile_attempted_images": n - full,
            "tile_added_fp": added, "tile_verified_added_fp": confirmed,
            "tile_rejected_fp": added - confirmed, "full_plus_tile_fp": full + added,
            "full_plus_verified_tile_fp": full + confirmed}


def background_paths(data, split):
    return sorted(data / split / "images" / f"{p.stem}.jpg"
                  for p in (data / split / "labels").glob("*.txt")
                  if not p.read_bytes().strip())


def flag(row):
    return (row["full"] is not None,
            row["full"] is not None or row["tile"] is not None,
            row["full"] is not None or row["tile_verified"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--consensus", type=Path, default=ROOT / "output/v4_consensus_benchmark.json")
    parser.add_argument("--output", type=Path, default=ROOT / "output/v4_tile_background.json")
    parser.add_argument("--cohort", type=Path, help="Frozen local background filenames and SHA-256 hashes")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    previous = json.loads(args.consensus.read_text(encoding="utf-8"))
    rule = previous["selection"]["confidence"]["tile_rule"]
    reference = previous["splits"]["validation"]["confidence"]
    modes = ("full", "raw_tile", "verified_tile")
    cached = {mode: {r["image"]: r["selected"] is not None for r in reference[mode]["per_image"]
                     if r["gt_px"] is None} for mode in modes}
    names = set(cached["full"])
    if args.cohort is None:
        validation = [p for p in background_paths(args.data, "val") if p.name in names]
        test = background_paths(args.data, "test")
    else:
        manifest = json.loads(args.cohort.read_text(encoding="utf-8"))
        def from_manifest(split):
            paths = []
            mismatches = []
            for name, digest in sorted(manifest[split].items()):
                path = args.data / split / "images" / name
                if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    mismatches.append(name)
                paths.append(path)
            if mismatches:
                raise RuntimeError(f"{split} image hash mismatches: {len(mismatches)}; {mismatches[:8]}")
            return paths
        validation, test = from_manifest("val"), from_manifest("test")
        print(f"Frozen cohort: verified hashes for {len(validation) + len(test)} images", flush=True)
    if len(validation) != 64 or len(test) != 448 or not all(p.is_file() for p in validation + test):
        raise RuntimeError(f"Unexpected background cohort: {len(validation)} val, {len(test)} test")
    if any(set(cached[mode]) != names for mode in modes):
        raise RuntimeError("Cached validation modes have different cohorts")
    if {p.name for p in validation} != names:
        raise RuntimeError("Validation cohort does not match the cached benchmark")

    model = YOLO(str(args.weights))
    print("Validation replay", flush=True)
    val_rows, val_cost = measure(model, validation, rule, args.device)
    disagreements = {mode: [r["image"] for r in val_rows if flag(r)[i] != cached[mode][r["image"]]]
                     for i, mode in enumerate(modes)}
    print("Validation replay", summarize(val_rows), "disagreements", disagreements, flush=True)
    print("Test: all images with empty labels", flush=True)
    test_rows, test_cost = measure(model, test, rule, args.device)
    report = {
        "settings": {
            "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
            "cohort_sha256": hashlib.sha256(args.cohort.read_bytes()).hexdigest() if args.cohort else None,
            "imgsz": 768, "conf": .15, "iou": .7, "rect": False, "batch": BATCH,
            "device": args.device, "gpu": torch.cuda.get_device_name(0) if args.device != "cpu" else None,
            "ultralytics": __version__, "torch": torch.__version__,
            "tile_overlap_fraction": OVERLAP, "tile_trigger": "no full-image candidate",
            "confirmation_tile_fraction": "2/3",
            "confirmation_min_iou": rule[0],
            "confirmation_max_keypoint_distance_box_diagonal_fraction": rule[1],
        },
        "protocol": "Image-level false alarms on empty-label images; fixed rule selected on validation.",
        "validation_replay": {"summary": summarize(val_rows), "timing": val_cost,
                              "cached_fp": {m: sum(cached[m].values()) for m in modes},
                              "disagreements": disagreements, "per_image": val_rows},
        "test_background": {"summary": summarize(test_rows), "timing": test_cost, "per_image": test_rows},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("TEST BACKGROUND", report["test_background"]["summary"], flush=True)


if __name__ == "__main__":
    main()

"""Measure 2D candidate coverage on validation before fitting a FlameFoot selector."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from itertools import product
import json
import math
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from v5_2d_consensus import DATA, load_records, primary_target
from v5_realtime_optimized import OUT_DIR, PoseDetection, V5OnnxPoseDetector, V5_FP32_ONNX


REPORT = OUT_DIR / "flamefoot_region_candidate_audit.json"
SEED = 291126
CONF = 0.25
TOP_K = 3
TILE_FRACTION = 0.60
RADII = (25, 50, 100)


@dataclass
class Candidate:
    detection: PoseDetection
    source: str


def read_frame(record: dict) -> np.ndarray:
    path = DATA / "val" / "images" / record["name"]
    frame = cv2.imread(str(path))
    if frame is None or frame.shape[:2] != (record["height"], record["width"]):
        raise ValueError(f"Unexpected image dimensions: {path}")
    return frame


def tiled_candidates(detector: V5OnnxPoseDetector, frame: np.ndarray) -> list[Candidate]:
    height, width = frame.shape[:2]
    tile_h, tile_w = math.ceil(TILE_FRACTION * height), math.ceil(TILE_FRACTION * width)
    candidates = []
    for left, top in product((0, width - tile_w), (0, height - tile_h)):
        patch = frame[top:top + tile_h, left:left + tile_w]
        for d in detector.predict(patch, conf_thr=CONF)[:TOP_K]:
            x1, y1, x2, y2 = d.box_xyxy
            restored = replace(d, box_xyxy=[x1 + left, y1 + top, x2 + left, y2 + top],
                               kx=d.kx + left, ky=d.ky + top)
            candidates.append(Candidate(restored, f"tile:{left},{top}"))
    return candidates


def best_error(target: list[float] | None, pool: list[Candidate]) -> float | None:
    if target is None:
        return None
    return min((math.dist(target, (c.detection.kx, c.detection.ky)) for c in pool), default=None)


def sample(items: list[dict], count: int, rng: np.random.Generator) -> list[dict]:
    return [items[i] for i in sorted(rng.choice(len(items), min(count, len(items)), replace=False))]


def stats(rows: list[dict], field: str) -> dict:
    errors = [r[field] for r in rows if r[field] is not None]
    return {
        "images": len(rows),
        "has_point": len(errors),
        "mean_px_on_available": float(np.mean(errors)) if errors else None,
        **{f"within_{radius}px": sum(e <= radius for e in errors) for radius in RADII},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=V5_FP32_ONNX)
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()

    rng = np.random.default_rng(SEED)
    validation = load_records("val")
    positives = sample([r for r in validation if primary_target(r) is not None], 112, rng)
    backgrounds = sample([r for r in validation if not r["objects"]], 24, rng)
    records = {r["name"]: r for r in positives + backgrounds}
    detector = V5OnnxPoseDetector(args.weights)
    shape = detector.sess.get_outputs()[0].shape
    if len(shape) != 3 or shape[1] != 8:
        raise ValueError(f"Expected [batch, 8, anchors] for one-class, one-keypoint pose, got {shape}")

    rows = []
    start = perf_counter()
    for record in records.values():
        target = primary_target(record)
        candidates = [Candidate(d, "full") for d in detector.predict(read_frame(record), conf_thr=CONF)[:TOP_K]]
        base = best_error(target, candidates[:1])
        group = "background" if target is None else "miss" if base is None else "tail" if base > 100 else "control"
        rows.append({
            "image": record["name"], "target_px": target, "group": group,
            "base_error_px": base, "full_top3_oracle_error_px": best_error(target, candidates),
            "full": [asdict(c) for c in candidates],
        })
        if len(rows) % 32 == 0 or len(rows) == len(records):
            print(f"Full-frame {len(rows)}/{len(records)} in {perf_counter() - start:.1f}s", flush=True)

    # Tail/miss labels determine audit coverage only. No inference-time gate sees the ground truth.
    tile_rows = [r for r in rows if r["group"] != "control"]
    tile_rows += sample([r for r in rows if r["group"] == "control"], 16, rng)
    for i, row in enumerate(tile_rows, 1):
        tiles = tiled_candidates(detector, read_frame(records[row["image"]]))
        tile_error = best_error(row["target_px"], tiles)
        available = [e for e in (row["full_top3_oracle_error_px"], tile_error) if e is not None]
        row.update(tiles=[asdict(c) for c in tiles], tile_oracle_error_px=tile_error,
                   union_oracle_error_px=min(available, default=None))
        if i % 12 == 0 or i == len(tile_rows):
            print(f"Tiles {i}/{len(tile_rows)} in {perf_counter() - start:.1f}s", flush=True)

    summaries = {}
    for group in ("tail", "miss", "control"):
        cohort = [r for r in tile_rows if r["group"] == group]
        summaries[group] = {
            name: stats(cohort, field) for name, field in (
                ("base", "base_error_px"), ("full_top3", "full_top3_oracle_error_px"),
                ("tiles", "tile_oracle_error_px"), ("union", "union_oracle_error_px"),
            )
        }
    output = {
        "weights": str(args.weights),
        "validation_manifest": str(DATA / "val.json"),
        "sample_seed": SEED, "confidence": CONF, "top_k_per_view": TOP_K, "tile_fraction": TILE_FRACTION,
        "baseline_positive_sample": stats([r for r in rows if r["target_px"] is not None], "base_error_px"),
        "tiled_cohorts": summaries,
        "background_candidate_presence": {
            "images": len(backgrounds),
            "full": sum(bool(r["full"]) for r in tile_rows if r["group"] == "background"),
            "tiles": sum(bool(r["tiles"]) for r in tile_rows if r["group"] == "background"),
            "union": sum(bool(r["full"] or r["tiles"]) for r in tile_rows if r["group"] == "background"),
        },
        "per_image": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()

"""Collect an expanded validation cache and score confidence only on V4 tile fallback."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GRID = tuple(i / 100 for i in range(15, 96, 5))
WEIGHT_SHA = "840e7ace94fc43118638e7c7f1e589552af88d2f60cb5e4c44cf1bb21b268a8f"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(data, out):
    from PIL import Image

    rows = []
    for label in sorted((data / "val/labels").glob("*.txt")):
        path = data / "val/images" / f"{label.stem}.jpg"
        if not path.is_file():
            continue
        lines = [line.split() for line in label.read_text().splitlines() if line.strip()]
        target = None
        if lines:
            if len(lines) != 1 or len(lines[0]) != 8:
                continue
            _, _, _, bw, bh, x, y, v = map(float, lines[0])
            if not (bw * bh < .01 and v > 0 and 0 < x < 1 and 0 < y < 1):
                continue
            with Image.open(path) as im:
                target = [x * im.width, y * im.height]
        rows.append({"image": path.name, "gt_px": target, "sha256": sha(path)})
    write(out, rows)
    print("Frozen validation", len(rows), "images:", sum(r["gt_px"] is None for r in rows),
          "background,", sum(r["gt_px"] is not None for r in rows), "small fires")


def collect(args):
    import torch
    from ultralytics import YOLO, __version__
    from benchmark_v4_tile_background import measure

    torch.set_num_threads(4)
    if sha(args.weights) != WEIGHT_SHA:
        raise RuntimeError("Checkpoint does not match the saved V4 benchmarks")
    cohort = read(args.manifest)
    paths = [args.data / "val/images" / row["image"] for row in cohort]
    for path, meta in zip(paths, cohort):
        if sha(path) != meta["sha256"]:
            raise RuntimeError(f"Image hash mismatch: {path.name}")
    print(f"Verified {len(paths)} validation image hashes", flush=True)
    rows, timing = measure(YOLO(str(args.weights)), paths, (.25, .10), args.device)
    if [r["image"] for r in rows] != [r["image"] for r in cohort]:
        raise RuntimeError("Validation predictions do not match the frozen cohort")
    for row, meta in zip(rows, cohort):
        row["gt_px"] = meta["gt_px"]
    write(args.output, {"weights_sha256": WEIGHT_SHA, "manifest_sha256": sha(args.manifest),
                        "ultralytics": __version__, "device": args.device, "timing": timing, "per_image": rows})


def positives(rows, accepted):
    items = [r for r in rows if r["gt_px"] is not None]
    errors, tile_errors = [], []
    for row in items:
        if row["full"]:
            errors.append(math.dist(row["full"]["point"], row["gt_px"]))
        elif accepted(row):
            error = math.dist(row["tile"]["point"], row["gt_px"])
            errors.append(error)
            tile_errors.append(error)
    errors.sort()
    position = .9 * (len(errors) - 1)
    p90 = None
    if errors:
        lo, hi = math.floor(position), math.ceil(position)
        p90 = errors[lo] + (errors[hi] - errors[lo]) * (position - lo)
    return {"n": len(items), "detected": len(errors), "mae_px": sum(errors) / len(errors) if errors else None,
            "p90_px": p90, "within25": sum(e <= 25 for e in errors), "within50": sum(e <= 50 for e in errors),
            "tile_added": len(tile_errors), "tile_within25": sum(e <= 25 for e in tile_errors),
            "tile_within50": sum(e <= 50 for e in tile_errors)}


def background(rows, accepted):
    items = [r for r in rows if r.get("gt_px") is None]
    full = sum(r["full"] is not None for r in items)
    tile = sum(accepted(r) for r in items if r["full"] is None)
    return {"n": len(items), "full_fp": full, "tile_added_fp": tile, "total_fp": full + tile}


def gold_rows(path):
    table = read(path)["splits"]["gold"]["confidence"]
    full, raw, verified = (table[m]["per_image"] for m in ("full", "raw_tile", "verified_tile"))
    if not [r["image"] for r in full] == [r["image"] for r in raw] == [r["image"] for r in verified]:
        raise RuntimeError("Gold benchmark cohorts differ")
    return [{"image": a["image"], "gt_px": a["gt_px"], "small": a["small"], "full": a["selected"],
             "tile": b["selected"] if a["selected"] is None else None,
             "tile_verified": a["selected"] is None and c["selected"] is not None}
            for a, b, c in zip(full, raw, verified)]


def score(args):
    val_cache = read(args.validation)
    bg_cache = read(args.background)
    if val_cache["weights_sha256"] != WEIGHT_SHA or bg_cache["settings"]["weights_sha256"] != WEIGHT_SHA:
        raise RuntimeError("Saved forecasts must come from the same V4 checkpoint")
    val = val_cache["per_image"]
    test = bg_cache["test_background"]["per_image"]
    replay = bg_cache["validation_replay"]["per_image"]
    by_image = {r["image"]: r for r in val}
    disagreements = [r["image"] for r in replay if not all(
        bool(r[k]) == bool(by_image[r["image"]][k]) for k in ("full", "tile", "tile_verified"))]

    def threshold(t):
        return lambda row: row["tile"] is not None and row["tile"]["conf"] >= t

    def evaluate_val(name, accept, t=None):
        return {"name": name, "threshold": t, "small": positives(val, accept), "background": background(val, accept)}

    variants = [("full", lambda _: False), ("raw_tile", threshold(.15)),
                ("verified_tile", lambda r: r["tile_verified"])]
    controls = [evaluate_val(name, accept) for name, accept in variants]
    grid = [evaluate_val(f"tile_{t:.2f}", threshold(t), t) for t in GRID]
    raw = controls[1]["small"]
    if raw["tile_within50"] == 0:
        locked = None
    else:
        eligible = [r for r in grid if all(r["small"][k] >= raw[k] for k in ("tile_within25", "tile_within50"))]
        locked = min(eligible, key=lambda r: (r["background"]["tile_added_fp"], r["threshold"]))

    gold = gold_rows(args.consensus)
    variants += [(f"tile_{t:.2f}", threshold(t)) for t in sorted({.35, .50} | ({locked["threshold"]} if locked else set()))]
    holdout = [{"name": name, "background_test": background(test, accept), "gold200": positives(gold, accept),
                "gold_tile": [{"image": r["image"], "confidence": r["tile"]["conf"],
                               "error_px": math.dist(r["tile"]["point"], r["gt_px"]),
                               "kept": accept(r)} for r in gold if r["tile"]]}
               for name, accept in variants]
    val_tiles = [{"image": r["image"], "confidence": r["tile"]["conf"],
                  "error_px": math.dist(r["tile"]["point"], r["gt_px"]),
                  "kept": threshold(locked["threshold"])(r) if locked else None}
                 for r in val if r["gt_px"] is not None and r["tile"]]
    result = {"policy": "Keep full-image threshold at 0.15. Preserve all raw-tile validation rescues at 25 and 50 px; "
              "minimize extra validation background alarms, breaking ties toward the lower threshold. "
              "Holdout results do not select the threshold.",
              "validation": {"controls": controls, "grid": grid, "locked": locked,
                             "small_tile_candidates": val_tiles,
                             "prior_64_image_replay_disagreements": disagreements},
              "holdout": holdout}
    write(args.output, result)
    print("Validation lock:", locked, "replay disagreements:", disagreements)
    for row in holdout:
        print(row["name"], row["background_test"], row["gold200"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze_parser = sub.add_parser("freeze")
    freeze_parser.add_argument("--data", type=Path, required=True)
    freeze_parser.add_argument("--output", type=Path, required=True)
    collect_parser = sub.add_parser("collect")
    collect_parser.add_argument("--data", type=Path, required=True)
    collect_parser.add_argument("--weights", type=Path, required=True)
    collect_parser.add_argument("--manifest", type=Path, required=True)
    collect_parser.add_argument("--output", type=Path, required=True)
    collect_parser.add_argument("--device", default="cpu")
    score_parser = sub.add_parser("score")
    score_parser.add_argument("--validation", type=Path, required=True)
    score_parser.add_argument("--background", type=Path, required=True)
    score_parser.add_argument("--consensus", type=Path, default=ROOT / "output/v4_consensus_benchmark.json")
    score_parser.add_argument("--output", type=Path, default=ROOT / "output/v4_tile_threshold.json")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.data, args.output)
    elif args.command == "collect":
        collect(args)
    else:
        score(args)


if __name__ == "__main__":
    main()

"""Collect up to three distinct V4 boxes and a contextual crop for each."""
from __future__ import annotations

import argparse
import hashlib
import math
import random
from dataclasses import asdict
from pathlib import Path

from collect_v4_crop_views import ROOT, TILE_THRESHOLD, WEIGHTS_SHA256, prepare as prepare_fixed, read, write

DATA = ROOT / "datasets/home-fire-dataset"
SPLITS = {"train": "train", "validation": "val", "gold": "test", "multi_test": "test"}


def labelled_rows(directory, canonical):
    from PIL import Image

    rows = []
    for path in sorted((DATA / directory / "labels").glob("*.txt")):
        labels = [list(map(float, line.split())) for line in path.read_text().splitlines() if line.strip()]
        labels = [r for r in labels if len(r) == 8 and r[0] == 0]
        if not labels:
            continue
        name = f"{path.stem}.jpg"
        target = labels[0][5:7] if len(labels) == 1 else canonical.get((directory, name))
        if target is None or (len(labels) == 1 and labels[0][7] <= 0):
            continue
        if not all(0 < p < 1 for p in target):
            continue
        x, y = target
        boxes = [(cx-w/2, cy-h/2, cx+w/2, cy+h/2) for _, cx, cy, w, h, *_ in labels if w > 0 and h > 0]
        holding = [b for b in boxes if b[0] <= x <= b[2] and b[1] <= y <= b[3]]
        if not holding:
            continue
        primary = max(holding, key=lambda b: (b[2]-b[0]) * (b[3]-b[1]))
        with Image.open(DATA / directory / "images" / name) as image:
            w, h = image.size
        rows.append({"image": name, "gt_px": [x*w, y*h], "gt_box": [p*s for p, s in zip(primary, (w,h,w,h))],
                     "boxes_count": len(boxes), "small": (primary[2]-primary[0])*(primary[3]-primary[1]) < .01})
    return rows


def prepare(output):
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as temp:
        fixed_path = Path(temp) / "fixed.json"
        prepare_fixed(fixed_path)
        fixed = read(fixed_path)
    canonical = {}
    for row in read(DATA / "dataset_labels.json"):
        parts = row["image_path"].replace("\\", "/").split("/")
        if row.get("has_fire") and row.get("fire_base"):
            canonical[(parts[-3], parts[-1])] = row["fire_base"]
    train = labelled_rows("train", canonical)
    rng = random.Random(420)
    selected_train = [r for r in train if r["boxes_count"] > 1]
    for small in (False, True):
        single = [r for r in train if r["boxes_count"] == 1 and r["small"] == small]
        selected_train.extend(rng.sample(single, min(len(single), 550)))
    val = labelled_rows("val", canonical)
    by_name = {r["image"]: r for r in val}
    validation = [{**r, "fixed": r["selected"], "gt_box": by_name.get(r["image"], {}).get("gt_box"),
                   "boxes_count": 1} for r in fixed["validation"]]
    existing_val = {r["image"] for r in validation}
    validation.extend(r for r in val if r["boxes_count"] > 1 and r["image"] not in existing_val)
    gold_meta = {r["filename"]: r for r in read(ROOT / "output/gold_200_clean.json")["records"]}
    gold = [{**r, "fixed": r["selected"], "gt_box": gold_meta[r["image"]]["primary_box_xyxy"],
             "boxes_count": gold_meta[r["image"]]["boxes_count"]} for r in fixed["gold"]]
    multi_test = [r for r in labelled_rows("test", canonical)
                  if r["boxes_count"] > 1 and r["image"] not in gold_meta]
    splits = {"train": selected_train, "validation": validation, "gold": gold, "multi_test": multi_test}
    write(output, splits)
    print({key: (len(rows), sum(r["boxes_count"] > 1 for r in rows)) for key, rows in splits.items()})


def collect(args):
    from benchmark_v4_inference import BATCH, Candidate, YOLO, candidates, crop, iou, tiles, torch

    if hashlib.sha256(args.weights.read_bytes()).hexdigest() != WEIGHTS_SHA256:
        raise ValueError("Unexpected detector checkpoint")
    torch.set_num_threads(4)
    model = YOLO(str(args.weights))

    def predict(inputs):
        return model.predict(inputs, imgsz=768, conf=.15, iou=.7, batch=BATCH,
                             rect=False, device=args.device, verbose=False)

    cohorts = read(args.cohort)
    for name, directory in SPLITS.items():
        rows = cohorts[name]
        for offset in range(0, len(rows), BATCH):
            batch = rows[offset:offset+BATCH]
            paths = [str(args.data / directory / "images" / r["image"]) for r in batch]
            context = []
            results = predict(paths)
            if [Path(r.path).name for r in results] != [r["image"] for r in batch]:
                raise ValueError("Inference changed batch order")
            for row, result in zip(batch, results):
                image = result.orig_img
                h, w = image.shape[:2]
                row["size"] = (w, h)
                options = candidates(result, "full")
                if not options and ("fixed" not in row or row["fixed"] is not None):
                    views, origins = zip(*tiles(image))
                    options = [c for view, origin in zip(predict(list(views)), origins)
                               for c in candidates(view, "tile", origin) if c.conf >= TILE_THRESHOLD]
                options.sort(key=lambda c: c.conf, reverse=True)
                replay = options[0] if options else None
                if "fixed" in row:
                    saved = row["fixed"]
                    base = Candidate(tuple(saved["box"]), tuple(saved["point"]), saved["conf"],
                                     saved["kp_conf"], saved["source"]) if saved else None
                    agreement = ((base is None and replay is None) or
                                 (base is not None and replay is not None and base.source == replay.source
                                  and iou(base, replay) >= .90 and math.dist(base.point, replay.point) <= 3))
                    row["replay_agrees"] = agreement
                    alternates = options[1:] if agreement else []
                else:
                    base, alternates = replay, options[1:]
                kept = [base] if base else []
                for candidate in alternates:
                    if len(kept) == 3:
                        break
                    if all(iou(candidate, previous) < .60 for previous in kept):
                        kept.append(candidate)
                row["candidates"] = [dict(asdict(c), context=None) for c in kept]
                if len(kept) > 1:
                    for candidate, saved_candidate in zip(kept, row["candidates"]):
                        region, origin = crop(image, candidate.box)
                        context.append((region, origin, candidate, saved_candidate))
            for start in range(0, len(context), BATCH):
                crops = context[start:start+BATCH]
                for pred, (_, origin, candidate, saved_candidate) in zip(predict([c[0] for c in crops]), crops):
                    matches = candidates(pred, "context", origin)
                    closest = max(matches, key=lambda c: (iou(c, candidate), c.conf), default=None)
                    if closest and iou(closest, candidate) >= .30:
                        saved_candidate["context"] = {"iou": iou(closest, candidate), "conf": closest.conf,
                                                       "kp_conf": closest.kp_conf,
                                                       "point_gap": math.dist(closest.point, candidate.point)}
            if (offset // BATCH) % 16 == 0 or offset+BATCH >= len(rows):
                print(name, min(offset+BATCH, len(rows)), "/", len(rows), flush=True)
    write(args.output, {"weights_sha256": WEIGHTS_SHA256,
                        "cohort_sha256": hashlib.sha256(args.cohort.read_bytes()).hexdigest(), "splits": cohorts})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "collect"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.output)
    else:
        collect(args)


if __name__ == "__main__":
    main()

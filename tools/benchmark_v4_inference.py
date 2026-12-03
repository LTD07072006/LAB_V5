"""Compare V4 box ranking, tile fallback and crop refinement without retraining."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO, __version__
from normalize_v4_cohort_exif import point_upright

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/home-fire-dataset"
GOLD = ROOT / "output/gold_200_clean.json"
WEIGHTS = ROOT / "kaggle_outputs/flamefoot-train/runs/v4_targeted/weights/best.pt"
OUT = ROOT / "output/v4_inference_ablation_exif_corrected.json"
BATCH = 8
SMALL = .01
OVERLAP = .25


@dataclass(frozen=True)
class Sample:
    path: Path
    target: tuple[float, float] | None
    small: bool


@dataclass(frozen=True)
class Candidate:
    box: tuple[float, float, float, float]
    point: tuple[float, float]
    conf: float
    kp_conf: float
    source: str

    @property
    def area(self):
        x1, y1, x2, y2 = self.box
        return (x2 - x1) * (y2 - y1)


def validation_samples():
    groups = {"small": [], "regular": [], "background": []}
    for label in sorted((DATA / "val/labels").glob("*.txt")):
        path = DATA / "val/images" / (label.stem + ".jpg")
        if not path.is_file():
            continue
        rows = [line.split() for line in label.read_text().splitlines() if line.strip()]
        if not rows:
            groups["background"].append(Sample(path, None, False))
            continue
        # Match Gold-200's single primary fire and require a visible BASE label.
        if len(rows) != 1 or len(rows[0]) != 8:
            continue
        _, _, _, w, h, x, y, visibility = map(float, rows[0])
        if visibility <= 0 or not (0 < x < 1 and 0 < y < 1):
            continue
        small = w * h < SMALL
        groups["small" if small else "regular"].append(Sample(path, (x, y), small))
    rng = random.Random(20261104)
    result = []
    for group, cap in (("small", 64), ("regular", 64), ("background", 64)):
        pool = groups[group]
        result.extend(rng.sample(pool, min(cap, len(pool))))
    return sorted(result, key=lambda row: row.path.name)


def gold_samples():
    records = json.loads(GOLD.read_text(encoding="utf-8"))["records"]
    samples = []
    for row in records:
        box = row.get("primary_box_xyxy")
        small = bool(box and (box[2] - box[0]) * (box[3] - box[1]) < SMALL * row["width"] * row["height"])
        samples.append(Sample(DATA / "test/images" / row["filename"], tuple(row["fire_base_norm"]), small))
    assert len(samples) == len({s.path for s in samples}) == 200
    return samples


def predict(model, images):
    return model.predict(images, imgsz=768, conf=.15, iou=.7, batch=BATCH,
                         rect=False, device="cpu", verbose=False)


def candidates(result, source, offset=(0, 0)):
    if result.boxes is None or result.keypoints is None or not len(result.boxes):
        return []
    dx, dy = offset
    boxes = result.boxes.xyxy.cpu().numpy()
    pts = result.keypoints.xy[:, 0].cpu().numpy()
    conf = result.boxes.conf.cpu().numpy()
    kp = result.keypoints.conf
    kp = kp[:, 0].cpu().numpy() if kp is not None else np.ones(len(boxes))
    return [Candidate(tuple(float(v) for v in (b[0]+dx, b[1]+dy, b[2]+dx, b[3]+dy)),
                      (float(p[0]+dx), float(p[1]+dy)), float(c), float(k), source)
            for b, p, c, k in zip(boxes, pts, conf, kp) if np.isfinite(p).all()]


def choose(items, rank):
    if not items:
        return None
    if rank == "area":
        return max(items, key=lambda item: item.area)
    if rank == "confidence":
        return max(items, key=lambda item: item.conf)
    return max(items, key=lambda item: item.conf * item.kp_conf)


def tiles(image):
    h, w = image.shape[:2]
    tile_w = min(w, int(np.ceil(w / (2 - OVERLAP))))
    tile_h = min(h, int(np.ceil(h / (2 - OVERLAP))))
    for y in sorted({0, h-tile_h}):
        for x in sorted({0, w-tile_w}):
            yield image[y:y+tile_h, x:x+tile_w].copy(), (x, y)


def crop(image, box):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    half_w = max(48, 1.25 * (x2-x1))
    half_h = max(48, 1.25 * (y2-y1))
    x, y = (x1+x2)/2, (y1+y2)/2
    left, top = max(0, int(x-half_w)), max(0, int(y-half_h))
    right, bottom = min(w, int(np.ceil(x+half_w))), min(h, int(np.ceil(y+half_h)))
    return image[top:bottom, left:right].copy(), (left, top)


def iou(a, b):
    x1, y1, x2, y2 = a.box
    u1, v1, u2, v2 = b.box
    inter = max(0, min(x2, u2)-max(x1, u1)) * max(0, min(y2, v2)-max(y1, v1))
    return inter / max(1e-6, a.area + b.area - inter)


def metrics(rows):
    positive = [r for r in rows if r["gt_px"] is not None]
    negative = [r for r in rows if r["gt_px"] is None]
    small = [r for r in positive if r["small"]]
    errors = [r["error_px"] for r in positive if r["error_px"] is not None]
    result = {
        "positives": len(positive), "negatives": len(negative), "detected": len(errors),
        "small_positives": len(small), "small_detected": sum(r["error_px"] is not None for r in small),
        "false_positive_images": sum(r["selected"] is not None for r in negative),
        "mae_px": float(np.mean(errors)) if errors else None,
        "median_px": float(np.median(errors)) if errors else None,
        "p90_px": float(np.quantile(errors, .9)) if errors else None,
        "over_200px": sum(e > 200 for e in errors),
        "tile_used": sum(r["tile_attempted"] for r in rows),
        "tile_selected": sum((r["selected"] or {}).get("source") == "tile" for r in rows),
        "crop_used": sum(r["crop_attempted"] for r in rows),
        "crop_selected": sum((r["selected"] or {}).get("source") == "crop" for r in rows),
    }
    for limit in (10, 25, 50):
        result[f"within_{limit}px"] = sum(e <= limit for e in errors)
        result[f"small_within_{limit}px"] = sum(r["error_px"] is not None and r["error_px"] <= limit for r in small)
    return result


def evaluate(model, samples, phase, selection=None, refine=True):
    start = time.perf_counter()
    rankers = ("area", "confidence", "joint")
    refine_ranks = (rankers if selection is None else tuple(dict.fromkeys(("area", selection)))) if refine else ()
    variants = {rank: [] for rank in rankers}
    variants.update({f"{rank}+{mode}": [] for rank in refine_ranks for mode in ("tile", "tile+crop")})
    timing = dict(full_seconds=0., tile_seconds=0., crop_seconds=0., tile_inputs=0, crop_inputs=0)
    for base in range(0, len(samples), BATCH):
        batch = samples[base:base+BATCH]
        t = time.perf_counter()
        full = predict(model, [str(s.path) for s in batch])
        timing["full_seconds"] += time.perf_counter() - t
        assert [Path(p.path).name for p in full] == [s.path.name for s in batch]
        for sample, res in zip(batch, full):
            image = res.orig_img
            h, w = image.shape[:2]
            gt = None
            if sample.target is not None:
                # Label coordinates use the raw encoded image; YOLO returns
                # points in the EXIF-upright frame. Transform GT into that same
                # frame rather than multiplying raw labels by upright size.
                with Image.open(sample.path) as source:
                    raw_w, raw_h = source.size
                    orientation = source.getexif().get(274, 1)
                expected_size = (raw_h, raw_w) if orientation in (5, 6, 7, 8) else (raw_w, raw_h)
                if (w, h) != expected_size:
                    raise ValueError(f"Unexpected decoded image frame for {sample.path}: {(w,h)} vs {expected_size}")
                gt = point_upright((sample.target[0]*raw_w, sample.target[1]*raw_h),
                                   raw_w, raw_h, orientation)
            items = candidates(res, "full")
            extra = []
            if refine and not items:
                images, offsets = zip(*tiles(image))
                t = time.perf_counter()
                extra = [c for pred, off in zip(predict(model, list(images)), offsets)
                         for c in candidates(pred, "tile", off)]
                timing["tile_seconds"] += time.perf_counter()-t
                timing["tile_inputs"] += len(images)

            refined = {}
            def row(item, tile=False, crop_used=False):
                return {
                    "image": sample.path.name, "gt_px": gt, "small": sample.small,
                    "selected": asdict(item) if item else None,
                    "error_px": float(np.linalg.norm(np.subtract(item.point, gt))) if item and gt else None,
                    "tile_attempted": tile, "crop_attempted": crop_used,
                }
            for rank in rankers:
                original = choose(items, rank)
                variants[rank].append(row(original))
                if rank not in refine_ranks:
                    continue
                with_tile = original or choose(extra, "confidence" if rank == "area" else rank)
                variants[f"{rank}+tile"].append(row(with_tile, not items))
                refined_item = with_tile
                crop_used = bool(original and original.area < SMALL*w*h)
                if crop_used:
                    if original not in refined:
                        region, offset = crop(image, original.box)
                        t = time.perf_counter()
                        options = candidates(predict(model, [region])[0], "crop", offset)
                        timing["crop_seconds"] += time.perf_counter() - t
                        timing["crop_inputs"] += 1
                        best = max(options, key=lambda c: iou(original, c), default=None)
                        refined[original] = replace(original, point=best.point, source="crop") if best and iou(original, best) >= .3 else original
                    refined_item = refined[original]
                variants[f"{rank}+tile+crop"].append(row(refined_item, not items, crop_used))
        if (base // BATCH + 1) % 4 == 0 or base+BATCH >= len(samples):
            print(f"{phase}: {min(base+BATCH,len(samples))}/{len(samples)} images, {time.perf_counter()-start:.1f}s", flush=True)
    return {"timing": timing, "results": {name: {"metrics": metrics(rows), "per_image": rows}
                                           for name, rows in variants.items()}}


def add_confidence_tile(ranking, tile_reference):
    # Both area and confidence rankers trigger tiles only when the full-image
    # candidate list is empty, and choose the same top-confidence tile candidate.
    full_rows = ranking["results"]["confidence"]["per_image"]
    tile_rows = tile_reference["results"]["area+tile"]["per_image"]
    assert [row["image"] for row in full_rows] == [row["image"] for row in tile_rows]
    assert all((row["selected"] is None) == tile_row["tile_attempted"]
               for row, tile_row in zip(full_rows, tile_rows))
    combined = [full if full["selected"] is not None else tile
                for full, tile in zip(full_rows, tile_rows)]
    ranking["results"]["confidence+tile"] = {"metrics": metrics(combined), "per_image": combined}


def save(report):
    temp = OUT.with_suffix(".json.tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(OUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--add-gold-ranking", action="store_true",
                        help="Add ranking variants to an existing complete ablation report.")
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = YOLO(str(WEIGHTS))
    if args.add_gold_ranking:
        report = json.loads(OUT.read_text(encoding="utf-8"))
        gold = report["gold"]["results"]
        assert report["settings"]["gold_sha256"] == hashlib.sha256(GOLD.read_bytes()).hexdigest()
        ranking = evaluate(model, gold_samples(), "Gold-200 ranking", refine=False)
        reference = gold["area"]["per_image"]
        repeated = ranking["results"]["area"]["per_image"]
        assert [row["image"] for row in reference] == [row["image"] for row in repeated]
        deltas = [abs(a["error_px"] - b["error_px"]) for a, b in zip(reference, repeated)
                  if a["error_px"] is not None and b["error_px"] is not None]
        add_confidence_tile(ranking, report["gold"])
        report["gold_ranking_repeat"] = ranking
        report["gold_ranking_repeat"]["baseline_comparison"] = {
            "coverage_disagreements": sum((a["error_px"] is None) != (b["error_px"] is None)
                                          for a, b in zip(reference, repeated)),
            "max_error_delta_px": max(deltas, default=0.),
        }
        save(report)
        return
    val = validation_samples()
    assert all(s.path.is_file() for s in val)
    report = {"settings": {"weights": str(WEIGHTS.relative_to(ROOT)), "imgsz": 768, "conf": .15,
                           "iou": .7, "rect": False, "batch": BATCH, "guard": False,
                           "tile_overlap_fraction": OVERLAP, "tile_trigger": "no full-image candidate",
                           "small_box_area_fraction": SMALL, "ultralytics": __version__, "torch": torch.__version__,
                           "validation_seed": 20261104, "gold_sha256": hashlib.sha256(GOLD.read_bytes()).hexdigest()}}
    report["validation"] = evaluate(model, val, "validation")
    scores = {name: v["metrics"] for name, v in report["validation"]["results"].items()}
    def utility(name):
        m = scores[name]
        return (m["within_50px"], m["within_25px"], -m["mae_px"])
    rank = max(("area", "confidence", "joint"), key=utility)
    eligible = [name for name in (rank, f"{rank}+tile", f"{rank}+tile+crop")
                if scores[name]["false_positive_images"] <= scores[rank]["false_positive_images"]]
    selected = max(eligible, key=utility)
    report["selection"] = {"ranking": rank, "pipeline": selected,
                           "rule": "Maximize validation PCK50, then PCK25, then minimize MAE. Extra passes may not increase validation background false positives."}
    print("Validation selection:", report["selection"], flush=True)
    save(report)
    report["gold"] = evaluate(model, gold_samples(), "Gold-200", rank)
    add_confidence_tile(report["gold"], report["gold"])
    save(report)


if __name__ == "__main__":
    main()

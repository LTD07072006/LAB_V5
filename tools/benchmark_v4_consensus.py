"""Validate crop/flip keypoint consensus and independent tile confirmation for V4."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict, replace

import numpy as np
import torch
from PIL import Image, ImageDraw
from ultralytics import YOLO

from benchmark_v4_inference import (
    BATCH, DATA, GOLD, ROOT, WEIGHTS, Candidate, candidates, crop, iou, metrics, predict,
)

PREVIOUS = ROOT / "output/v4_inference_ablation.json"
REPORT = ROOT / "output/v4_consensus_benchmark.json"
AUDIT = ROOT / "output/v4_keypoint_audit.png"
AUDIT_CASES = ("test_1152.jpg", "test_193.jpg", "test_472.jpg")
RANKS = ("area", "confidence")
# IoU, max disagreement as fraction of the original box diagonal, minimum shift.
CROP_RULES = [(overlap, agreement, shift) for overlap in (.35, .55)
              for agreement in (.06, .12, .20) for shift in (.03, .12)]
TILE_RULES = [(overlap, agreement) for overlap in (.25, .45, .65)
              for agreement in (.10, .20, .35)]


def diagonal(candidate):
    x1, y1, x2, y2 = candidate.box
    return max(1., math.hypot(x2-x1, y2-y1))


def candidate(row):
    item = row["selected"]
    return Candidate(tuple(item["box"]), tuple(item["point"]), item["conf"],
                     item["kp_conf"], item["source"]) if item is not None else None


def update_row(row, prediction):
    target = row["gt_px"]
    return {**row, "selected": asdict(prediction) if prediction else None,
            "error_px": math.dist(prediction.point, target) if prediction and target is not None else None}


def audit(previous):
    r = previous["gold_ranking_repeat"]["results"]["confidence+tile"]["per_image"]
    rows = {row["image"]: row for row in r}
    gold = {row["filename"]: row for row in json.loads(GOLD.read_text(encoding="utf-8"))["records"]}
    panel = Image.new("RGB", (1440, 616), "#101923")
    for i, name in enumerate(AUDIT_CASES):
        row = rows[name]
        with Image.open(DATA / "test/images" / name) as source:
            im = source.convert("RGB")
        gt_box = gold[name]["primary_box_xyxy"]
        prediction = row["selected"]
        coords = [gt_box, prediction["box"], (*row["gt_px"], *row["gt_px"]),
                  (*prediction["point"], *prediction["point"])]
        left = max(0, int(min(b[0] for b in coords))-40)
        top = max(0, int(min(b[1] for b in coords))-40)
        right = min(im.width, math.ceil(max(b[2] for b in coords))+40)
        bottom = min(im.height, math.ceil(max(b[3] for b in coords))+40)
        im = im.crop((left, top, right, bottom))
        original_width = im.width
        im.thumbnail((460, 510))
        scale = im.width / original_width
        draw = ImageDraw.Draw(im)
        def location(x, y):
            return ((x-left)*scale, (y-top)*scale)
        for box, color in ((gt_box, "#36eaa4"), (prediction["box"], "#ff5495")):
            draw.rectangle((*location(*box[:2]), *location(*box[2:])), outline=color, width=2)
        for point, color in ((row["gt_px"], "#36eaa4"), (prediction["point"], "#ff5495")):
            x, y = location(*point)
            draw.ellipse((x-7, y-7, x+7, y+7), fill=color, outline="#101923", width=2)
        x = 10 + i*480
        panel.paste(im, (x+(460-im.width)//2, 48))
        ImageDraw.Draw(panel).text((x, 15), f"{name}  |  error {row['error_px']:.1f} px", fill="white")
    draw = ImageDraw.Draw(panel)
    draw.text((20, 578), "GREEN: reference box and BASE keypoint", fill="#36eaa4")
    draw.text((405, 578), "PINK: V4 box and predicted BASE keypoint", fill="#ff5495")
    panel.save(AUDIT)


def same_candidate(options, original):
    return max(options, key=lambda item: (iou(item, original), item.conf), default=None)


def crop_evidence(model, path_root, rows_by_rank, split):
    evidence = {}
    # Share forwards when the two ranking rules select the same box.
    tasks = {(row["image"], candidate(row)) for rows in rows_by_rank.values() for row in rows
             if row["selected"] is not None and row["gt_px"] is not None}
    tasks = sorted(tasks, key=lambda task: (task[0], task[1].box, task[1].point, task[1].conf))
    import cv2
    for offset in range(0, len(tasks), BATCH//2):
        group = tasks[offset:offset+BATCH//2]
        inputs, meta = [], []
        for name, original in group:
            image = cv2.imread(str(path_root / name))
            if image is None:
                raise FileNotFoundError(path_root / name)
            region, (x, y) = crop(image, original.box)
            inputs.extend((region, np.ascontiguousarray(region[:, ::-1])))
            meta.append((name, original, x, y, region.shape[1]))
        results = predict(model, inputs)
        for j, (name, original, x, y, width) in enumerate(meta):
            a = same_candidate(candidates(results[2*j], "crop", (x, y)), original)
            flip = []
            for item in candidates(results[2*j+1], "flip"):
                x1, y1, x2, y2 = item.box
                px, py = item.point
                flip.append(replace(item, box=(width-x2+x, y1+y, width-x1+x, y2+y),
                                    point=(width-1-px+x, py+y)))
            b = same_candidate(flip, original)
            evidence[name, original] = a, b
        if offset % 32 == 0 or offset+len(group) == len(tasks):
            print(f"{split} crop/flip {offset+len(group)}/{len(tasks)}", flush=True)
    return evidence


def tile_evidence(model, path_root, tile_rows, split):
    import cv2
    evidence = {}
    for row in tile_rows:
        original = candidate(row)
        if original is None or original.source != "tile":
            continue
        image = cv2.imread(str(path_root / row["image"]))
        if image is None:
            raise FileNotFoundError(path_root / row["image"])
        h, w = image.shape[:2]
        # Shift the original 2x2 window boundaries by increasing tile size/overlap.
        tw, th = math.ceil(w*2/3), math.ceil(h*2/3)
        offsets = [(x, y) for y in (0, h-th) for x in (0, w-tw)]
        options = [item for result, off in zip(
            predict(model, [image[y:y+th, x:x+tw].copy() for x, y in offsets]), offsets)
                   for item in candidates(result, "tile_confirmation", off)]
        evidence[row["image"]] = options
    print(f"{split} alternate tiles {len(evidence)} candidates checked", flush=True)
    return evidence


def refine_rows(rows, evidence, rule):
    if rule is None:
        return rows
    overlap, agreement, shift = rule
    refined = []
    for row in rows:
        original = candidate(row)
        a, b = evidence.get((row["image"], original), (None, None))
        if a and b:
            size = diagonal(original)
            midpoint = tuple((x+y)/2 for x, y in zip(a.point, b.point))
            if (min(iou(a, original), iou(b, original)) >= overlap
                    and math.dist(a.point, b.point) <= agreement*size
                    and math.dist(midpoint, original.point) >= shift*size):
                row = update_row(row, replace(original, point=midpoint, source="crop_flip_consensus"))
        refined.append(row)
    return refined


def verify_tiles(full_rows, tile_rows, evidence, rule):
    if rule is None:
        return full_rows
    overlap, agreement = rule
    output = []
    for full, proposed in zip(full_rows, tile_rows):
        original = candidate(proposed)
        if (full["selected"] is None and original and original.source == "tile"
                and any(iou(original, other) >= overlap
                        and math.dist(original.point, other.point) <= agreement*diagonal(original)
                        for other in evidence[full["image"]])):
            full = proposed
        output.append(full)
    return output


def result(rows, baseline):
    common = [(a["error_px"], b["error_px"]) for a, b in zip(baseline, rows)
              if a["error_px"] is not None and b["error_px"] is not None]
    prior, current = zip(*common)
    paired = {"n": len(common), "before_mae_px": float(np.mean(prior)),
              "after_mae_px": float(np.mean(current)), "before_p90_px": float(np.quantile(prior, .9)),
              "after_p90_px": float(np.quantile(current, .9)),
              "improved": sum(b < a-1e-6 for a, b in common),
              "worsened": sum(b > a+1e-6 for a, b in common)}
    return {"metrics": metrics(rows), "paired_with_full_image": paired, "per_image": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-gold", action="store_true", help="Reuse validation rules already saved.")
    args = parser.parse_args()
    torch.set_num_threads(4)
    previous = json.loads(PREVIOUS.read_text(encoding="utf-8"))
    assert previous["settings"]["gold_sha256"] == hashlib.sha256(GOLD.read_bytes()).hexdigest()
    audit(previous)
    model = YOLO(str(WEIGHTS))
    report = {"source": str(PREVIOUS.relative_to(ROOT)), "settings": previous["settings"],
              "selection": {}, "selection_policy": {
                  "crop": "Minimize paired MAE without losing PCK25 or PCK50 on validation. Include the unmodified point.",
                  "tile": "Prefer rules that improve PCK50 without additional background FP. Among eligible rules minimize FP, then maximize PCK50 and PCK25. Otherwise report the best diagnostic rule."
              }, "splits": {}}
    if args.resume_gold:
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        assert report["settings"] == previous["settings"]
        assert set(report["selection"]) == set(RANKS) and "validation" in report["splits"]
    for split, directory, reference in (
        ("validation", "val/images", previous["validation"]["results"]),
        ("gold", "test/images", previous["gold_ranking_repeat"]["results"]),
    ):
        if args.resume_gold and split == "validation":
            continue
        start = time.perf_counter()
        full = {rank: reference[rank]["per_image"] for rank in RANKS}
        tiles = {rank: (reference[f"{rank}+tile"]["per_image"] if f"{rank}+tile" in reference
                        else previous["gold"]["results"]["area+tile"]["per_image"]) for rank in RANKS}
        path_root = DATA / directory
        assert all([row["image"] for row in full[rank]] == [row["image"] for row in tiles[rank]]
                   for rank in RANKS)
        if split == "gold" and all(report["selection"][rank]["crop_rule"] is None for rank in RANKS):
            crop_rows = {rank: [row for row in full[rank] if row["image"] in AUDIT_CASES] for rank in RANKS}
        else:
            crop_rows = full
        ce = crop_evidence(model, path_root, crop_rows, split)
        if split == "gold":
            report["audit_extra_views"] = {
                rank: {row["image"]: [asdict(view) if view else None
                                      for view in ce[row["image"], candidate(row)]]
                       for row in crop_rows[rank] if row["image"] in AUDIT_CASES}
                for rank in RANKS
            }
        te = tile_evidence(model, path_root, tiles["confidence"], split)
        split_result = {}
        for rank in RANKS:
            base, proposed = full[rank], tiles[rank]
            base_metrics = metrics(base)
            if split == "validation":
                scores = [(rule, metrics(refine_rows(base, ce, rule))) for rule in [None, *CROP_RULES]]
                eligible = [(rule, m) for rule, m in scores
                            if m["within_25px"] >= base_metrics["within_25px"]
                            and m["within_50px"] >= base_metrics["within_50px"]]
                crop_rule, _ = min(eligible, key=lambda entry: entry[1]["mae_px"])
                tile_scores = [(rule, metrics(verify_tiles(base, proposed, te, rule))) for rule in TILE_RULES]
                strict = [(rule, m) for rule, m in tile_scores
                          if m["false_positive_images"] <= base_metrics["false_positive_images"]
                          and m["within_50px"] > base_metrics["within_50px"]]
                # A fallback rule with no net positive on validation is diagnostic only.
                useful = [(rule, m) for rule, m in tile_scores if m["within_50px"] > base_metrics["within_50px"]]
                tile_rule, _ = min(strict or useful or tile_scores, key=lambda entry: (
                    entry[1]["false_positive_images"], -entry[1]["within_50px"], -entry[1]["within_25px"]))
                report["selection"][rank] = {"crop_rule": crop_rule, "tile_rule": tile_rule,
                                             "tile_validated": bool(strict),
                                             "crop_grid": scores, "tile_grid": tile_scores}
                print(rank, "locked crop", crop_rule, "tile", tile_rule, "tile validated", bool(strict), flush=True)
            chosen = report["selection"][rank]
            refined = refine_rows(base, ce, chosen["crop_rule"])
            confirmed = verify_tiles(base, proposed, te, chosen["tile_rule"])
            combined = [c if b["selected"] is None else a for a, b, c in zip(refined, base, confirmed)]
            split_result[rank] = {name: result(rows, base) for name, rows in
                                  (("full", base), ("raw_tile", proposed), ("crop_consensus", refined),
                                   ("verified_tile", confirmed), ("combined", combined))}
        report["splits"][split] = split_result
        report.setdefault("runtime_seconds", {})[split] = time.perf_counter()-start
        temp = REPORT.with_suffix(".json.tmp")
        temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        temp.replace(REPORT)


if __name__ == "__main__":
    main()

"""Benchmark crop fusion and a two-threshold flame-foot selector on fixed V4 boxes."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from collect_v4_crop_views import ROOT, SPLITS, WEIGHTS_SHA256, read

NAMES = ("v4", "crop", "flip", "midpoint", "blend")
LIMITS = (25, 50)
FUSION = ((.25, .12, 12), (.50, .12, 12), (.50, .20, 20))
MARGINS = (.025, .05, .10, .15)


def overlap(a, b):
    x1, y1, x2, y2 = a
    u1, v1, u2, v2 = b
    inter = max(0, min(x2, u2) - max(x1, u1)) * max(0, min(y2, v2) - max(y1, v1))
    union = (x2 - x1) * (y2 - y1) + (u2 - u1) * (v2 - v1) - inter
    return inter / max(union, 1e-6)


def blend(first, second, weight):
    return [(1 - weight) * a + weight * b for a, b in zip(first, second)]


def crop_midpoint(row, fraction, cap, min_iou):
    base, crop, flip = row["selected"], row["crop"], row["flip"]
    if not (crop and flip):
        return None
    if min(overlap(base["box"], r["box"]) for r in (crop, flip)) < min_iou:
        return None
    if math.dist(crop["point"], flip["point"]) > min(cap, fraction * row["diagonal"]):
        return None
    return blend(crop["point"], flip["point"], .5)


def fused(row, rule):
    base = row["selected"]["point"]
    weight, fraction, cap = rule
    point = crop_midpoint(row, fraction, cap, .35)
    if point is None or math.dist(base, point) > min(25, .25 * row["diagonal"]):
        return base
    return blend(base, point, weight)


def enrich(rows):
    for row in rows:
        row["options"] = {}
        base = row["selected"]
        if base is None:
            continue
        x1, y1, x2, y2 = base["box"]
        row["diagonal"] = max(1., math.hypot(x2 - x1, y2 - y1))
        row["options"]["v4"] = base
        for name in ("crop", "flip"):
            view = row[name]
            if view and overlap(base["box"], view["box"]) >= .30:
                row["options"][name] = view
        point = crop_midpoint(row, .20, 20, .35)
        if point is not None:
            crop, flip = row["crop"], row["flip"]
            row["options"]["midpoint"] = {
                "point": point, "conf": min(crop["conf"], flip["conf"]),
                "kp_conf": min(crop["kp_conf"], flip["kp_conf"]), "box": base["box"],
            }
            mixed = fused(row, FUSION[1])
            if mixed != base["point"]:
                row["options"]["blend"] = {**row["options"]["midpoint"], "point": mixed}


def signature(path):
    with Image.open(path) as image:
        small = image.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
        grey = np.asarray(small.convert("L").resize((17, 16), Image.Resampling.BILINEAR))
        dhash = int.from_bytes(np.packbits(grey[:, 1:] > grey[:, :-1]).tobytes(), "big")
        return dhash, np.asarray(small, dtype=np.int16)


def remove_near_duplicates(splits, data):
    signatures = {name: {r["image"]: signature(data / SPLITS[name] / "images" / r["image"]) for r in rows}
                  for name, rows in splits.items()}
    dropped = {"train": {}, "validation": {}}
    for name, references in (("train", ("validation", "gold")), ("validation", ("gold",))):
        for filename, (code, thumb) in signatures[name].items():
            for source in references:
                match = next((other for other, (other_code, other_thumb) in signatures[source].items()
                              if (code ^ other_code).bit_count() <= 16
                              and np.abs(thumb - other_thumb).mean() <= 8), None)
                if match:
                    dropped[name][filename] = match
                    break
        splits[name] = [r for r in splits[name] if r["image"] not in dropped[name]]
    return dropped


def features(row, name, item):
    base = row["selected"]
    x1, y1, x2, y2 = base["box"]
    px, py = item["point"]
    diagonal = row["diagonal"]
    crop, flip = row["crop"], row["flip"]
    gap = math.dist(crop["point"], flip["point"]) if crop and flip else None
    return [float(name == key) for key in NAMES] + [
        base["conf"], base["kp_conf"], item["conf"], item["kp_conf"], math.log(diagonal),
        float(base["source"] == "tile"), overlap(base["box"], item["box"]),
        (px - x1) / max(1., x2 - x1), (py - y1) / max(1., y2 - y1),
        (px - base["point"][0]) / diagonal, (py - base["point"][1]) / diagonal,
        math.dist(base["point"], item["point"]) / diagonal,
        min(2., gap / diagonal) if gap is not None else 0., float(gap is not None),
    ]


def fit(rows, image_weights=None):
    matrix, errors, weights = [], [], []
    for row in rows:
        options = row["options"]
        image_weight = 1. if image_weights is None else image_weights[row["image"]]
        for name, item in options.items():
            matrix.append(features(row, name, item))
            errors.append(math.dist(row["gt_px"], item["point"]))
            weights.append(image_weight / len(options))
    matrix, errors = np.asarray(matrix), np.asarray(errors)
    models = {}
    for limit in LIMITS:
        target = errors <= limit
        model = make_pipeline(StandardScaler(), LogisticRegression(C=.5, max_iter=500))
        model.fit(matrix, target, logisticregression__sample_weight=weights)
        models[limit] = model
    return models, {"images": len(rows), "candidates": len(errors),
                    "labels_at_threshold": {limit: int((errors <= limit).sum()) for limit in LIMITS}}


def probabilities(rows, models):
    for row in rows:
        options = row["options"]
        if not options:
            row["probability"] = {}
            continue
        matrix = np.asarray([features(row, name, item) for name, item in options.items()])
        p25, p50 = [models[limit].predict_proba(matrix)[:, 1] for limit in LIMITS]
        row["probability"] = {name: (float(a), float(max(a, b))) for name, a, b in zip(options, p25, p50)}


def choose(row, margin):
    values = row["probability"]
    base = values["v4"]
    allowed = [name for name, (_, p50) in values.items() if p50 >= base[1] - .02]
    best = max(allowed, key=lambda name: sum(values[name]))
    return best if sum(values[best]) / 2 > sum(base) / 2 + margin else "v4"


def measure(rows, predict, detail=False):
    per_image = []
    for row in rows:
        target = row["gt_px"]
        base = row["selected"]
        if base:
            source, point = predict(row)
            error, original = math.dist(point, target), math.dist(base["point"], target)
        else:
            source, point, error, original = "miss", None, None, None
        per_image.append({"image": row["image"], "source": source, "point": point, "v4_error_px": original,
                          "error_px": error, "p25_p50": row.get("probability") if detail else None})
    errors = np.asarray([r["error_px"] for r in per_image if r["error_px"] is not None])
    stats = {"n": len(rows), "detected": len(errors), "median_px": float(np.median(errors)),
             "mae_px": float(errors.mean()), "p90_px": float(np.quantile(errors, .9)),
             "changed": sum(r["source"] not in ("v4", "miss") for r in per_image)}
    for limit in (10, *LIMITS):
        stats[f"within{limit}"] = int((errors <= limit).sum())
        stats[f"rescued{limit}"] = sum(r["error_px"] is not None and r["error_px"] <= limit < r["v4_error_px"]
                                      for r in per_image)
        stats[f"lost{limit}"] = sum(r["error_px"] is not None and r["v4_error_px"] <= limit < r["error_px"]
                                   for r in per_image)
    return {"metrics": stats, **({"per_image": per_image} if detail else {})}


def base_point(row):
    return "v4", row["selected"]["point"]


def fusion_point(row, rule):
    point = fused(row, rule)
    return ("fusion" if point != row["selected"]["point"] else "v4"), point


def selector_point(row, margin):
    name = choose(row, margin)
    return name, row["options"][name]["point"]


def oracle_point(row):
    name = min(row["options"], key=lambda key: math.dist(row["gt_px"], row["options"][key]["point"]))
    return name, row["options"][name]["point"]


def rank(metric):
    return metric["median_px"], -metric["within25"], -metric["within50"], metric["p90_px"]


def lock(rows, base, configurations):
    grid = []
    for rule, predict in configurations:
        metric = measure(rows, predict)["metrics"]
        eligible = (metric["p90_px"] <= base["p90_px"] and metric["median_px"] <= base["median_px"]
                    and all(metric[f"within{n}"] >= base[f"within{n}"] for n in LIMITS))
        grid.append({"rule": rule, "metrics": metric, "eligible": eligible})
    eligible = [i for i, entry in enumerate(grid) if entry["eligible"] and entry["metrics"]["changed"]
                and rank(entry["metrics"]) < rank(base)]
    locked = min(eligible, key=lambda i: rank(grid[i]["metrics"])) if eligible else None
    diagnostic = min((i for i, entry in enumerate(grid) if entry["metrics"]["changed"]),
                     key=lambda i: rank(grid[i]["metrics"]), default=0)
    return grid, locked, diagnostic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "datasets/home-fire-dataset")
    parser.add_argument("--output", type=Path, default=ROOT / "output/v4_crop_selector/benchmark.json")
    args = parser.parse_args()
    report = read(args.views)
    if report["weights_sha256"] != WEIGHTS_SHA256:
        raise ValueError("Unexpected checkpoint")
    if report["cohort_sha256"] != hashlib.sha256(args.cohort.read_bytes()).hexdigest():
        raise ValueError("Candidate cohort does not match the frozen input")
    splits = report["splits"]
    dropped = remove_near_duplicates(splits, args.data)
    for rows in splits.values():
        enrich(rows)
    val, gold = splits["validation"], splits["gold"]
    val_base = measure(val, base_point)["metrics"]
    val_oracle = measure(val, oracle_point)["metrics"]
    fusion_rules = [(rule, lambda r, rule=rule: fusion_point(r, rule)) for rule in FUSION]
    fusion_grid, fusion_lock, fusion_diagnostic = lock(val, val_base, fusion_rules)
    models, training = {}, None
    selector_rules, selector_grid, selector_lock, selector_diagnostic = [], [], None, None
    if all(val_oracle[f"rescued{limit}"] > 0 for limit in LIMITS):
        models, training = fit(splits["train"])
        probabilities(val, models)
        selector_rules = [(margin, lambda r, margin=margin: selector_point(r, margin)) for margin in MARGINS]
        selector_grid, selector_lock, selector_diagnostic = lock(val, val_base, selector_rules)

    # Holdout labels are scored only after the validation choices are locked.
    gold_results = {"v4": measure(gold, base_point, True), "oracle": measure(gold, oracle_point)}
    for name, rules, chosen, diagnostic in (
        ("fusion", fusion_rules, fusion_lock, fusion_diagnostic),
        ("selector", selector_rules, selector_lock, selector_diagnostic),
    ):
        if models and name == "selector":
            probabilities(gold, models)
        gold_results[name] = measure(gold, rules[chosen][1] if chosen is not None else base_point, True)
        if chosen is None and diagnostic is not None:
            gold_results[f"{name}_diagnostic"] = measure(gold, rules[diagnostic][1], True)

    payload = {"protocol": {"tile_threshold": .25, "fixed_v4_boxes": True,
                            "deduplication": "Cross-split thumbnail dHash <=16/256 and mean RGB difference <=8. Proxy for close frames, not clip IDs.",
                            "selection": "Validation only; retain PCK25, PCK50, median and P90; rank by median then PCK.",
                            "selector": "Two L2 logistic models for P(error<=25) and P(error<=50), averaged score with a P50 guard."},
               "near_duplicates_removed": dropped, "training": training,
               "validation": {"v4": val_base, "oracle": val_oracle,
                              "fusion_grid": fusion_grid, "fusion_lock_index": fusion_lock,
                              "selector_grid": selector_grid, "selector_lock_index": selector_lock},
               "gold200": gold_results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    if models:
        joblib.dump({"models": models, "candidate_names": NAMES,
                     "margin": MARGINS[selector_lock] if selector_lock is not None else None},
                    args.output.with_name("selector.joblib"))
    print("removed", {key: len(value) for key, value in dropped.items()}, "training", training)
    print("validation", payload["validation"])
    print("Gold-200", {name: v["metrics"] for name, v in gold_results.items()})


if __name__ == "__main__":
    main()

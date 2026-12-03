"""Evaluate top-3 V4 box selection using geometry and contextual crop evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmark_v4_crop_selector import overlap, remove_near_duplicates
from collect_v4_box_context import DATA, ROOT, WEIGHTS_SHA256, read

MARGINS = (0., .025, .05, .10, .15)
PAIR_MARGINS = (.05, .10, .15)


def features(row, candidate, contextual):
    x1, y1, x2, y2 = candidate["box"]
    w, h = max(1., x2-x1), max(1., y2-y1)
    width, height = row["size"]
    x, y = candidate["point"]
    base = row["candidates"][0]
    u1, v1, u2, v2 = base["box"]
    base_area = max(1., (u2-u1)*(v2-v1))
    geometry = [
        candidate["conf"], candidate["kp_conf"], candidate["conf"] - base["conf"],
        math.log(w*h / (width*height)), math.log(w*h/base_area), math.log(w/h),
        (x-x1)/w, (y-y1)/h, (x1+x2)/(2*width), (y1+y2)/(2*height),
        math.dist(candidate["point"], base["point"]) / math.hypot(width, height),
        float(candidate["source"] == "tile"),
    ]
    if not contextual:
        return geometry
    context = candidate["context"]
    evidence = [0.] * 5
    if context:
        evidence = [1., context["conf"], context["kp_conf"], context["iou"],
                    min(3., context["point_gap"]/math.hypot(w, h))]
    return geometry + evidence


def train(rows, contextual):
    matrix, targets, weights = [], [], []
    for row in rows:
        options = row["candidates"]
        for candidate in options:
            matrix.append(features(row, candidate, contextual))
            targets.append(math.dist(row["gt_px"], candidate["point"]) <= 50)
            weights.append(1/len(options))
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.5, max_iter=500))
    model.fit(np.asarray(matrix), targets, logisticregression__sample_weight=weights)
    return model, {"images": len(rows), "candidates": len(targets), "positive_at50": sum(targets)}


def pair_features(row, candidate):
    return np.asarray(features(row, candidate, True)) - features(row, row["candidates"][0], True)


def train_pairwise(rows):
    matrix, targets = [], []
    for row in rows:
        original_hit = row["errors"][0] <= 50
        for candidate, error in zip(row["candidates"][1:], row["errors"][1:]):
            challenger_hit = error <= 50
            if challenger_hit != original_hit:
                difference = pair_features(row, candidate)
                matrix.extend((difference, -difference))
                targets.extend((challenger_hit, original_hit))
    if not matrix:
        return None, None
    model = make_pipeline(StandardScaler(with_mean=False),
                          LogisticRegression(C=.25, max_iter=500, fit_intercept=False))
    model.fit(np.asarray(matrix), targets)
    return model, {"informative_pairs": len(targets)//2, "mirrored_training_rows": len(targets)}


def probabilities(rows, model, method):
    pending = [row for row in rows if len(row["candidates"]) > 1]
    if not pending:
        return
    pairwise = method == "pairwise_context"
    matrix = [pair_features(row, candidate) if pairwise else features(row, candidate, method == "context")
              for row in pending for candidate in row["candidates"]]
    scores = iter(model.predict_proba(np.asarray(matrix))[:, 1].tolist())
    for row in pending:
        row["p50"][method] = [next(scores) for _ in row["candidates"]]


def choose(row, method, margin):
    scores = row["p50"].get(method)
    if scores is None:
        return 0
    winner = max(range(len(scores)), key=scores.__getitem__)
    return winner if scores[winner] - scores[0] >= margin else 0


def score(rows, pick, detail=False):
    details = []
    for row in rows:
        options = row["candidates"]
        index = pick(row) if options else None
        error = row["errors"][index] if index is not None else None
        gt_box = row["gt_box"]
        box_iou = overlap(gt_box, options[index]["box"]) if gt_box and index is not None else None
        details.append({"image": row["image"], "rank": index+1 if index is not None else None,
                        "error_px": error, "v4_error_px": row["errors"][0] if options else None,
                        "candidate_errors_px": row["errors"], "primary_box_iou": box_iou})
    errors = np.asarray([r["error_px"] for r in details if r["error_px"] is not None])
    metrics = {"n": len(rows), "detected": len(errors), "alternates": sum(len(r["candidates"]) > 1 for r in rows),
               "switched": sum(r["rank"] is not None and r["rank"] > 1 for r in details),
               "primary_labels": sum(bool(r["gt_box"]) for r in rows),
               "primary_iou_ge_0_5": sum(r["primary_box_iou"] is not None and r["primary_box_iou"] >= .5
                                        for r in details),
               "median_px": float(np.median(errors)) if len(errors) else None,
               "p90_px": float(np.quantile(errors, .9)) if len(errors) else None}
    for limit in (25, 50):
        metrics[f"within{limit}"] = int((errors <= limit).sum())
        metrics[f"rescued{limit}"] = sum(r["error_px"] is not None and r["error_px"] <= limit < r["v4_error_px"]
                                       for r in details)
        metrics[f"lost{limit}"] = sum(r["error_px"] is not None and r["v4_error_px"] <= limit < r["error_px"]
                                     for r in details)
    return {"metrics": metrics, **({"per_image": details} if detail else {})}


def oracle(row, n):
    return min(range(min(n, len(row["errors"]))), key=row["errors"].__getitem__)


def order(metrics):
    return (-metrics["within50"], -metrics["within25"], metrics["median_px"], metrics["p90_px"])


def slices(rows, methods):
    groups = {
        "all": rows,
        "multiple_predictions": [r for r in rows if len(r["candidates"]) > 1],
        "multiple_label_boxes": [r for r in rows if r["boxes_count"] > 1],
        "baseline_iou_lt_0_5": [r for r in rows if r["gt_box"] and r["candidates"]
                                and overlap(r["gt_box"], r["candidates"][0]["box"]) < .5],
    }
    return {name: {tag: score(group, pick, detail=name == "all") for tag, pick in methods.items()}
            for name, group in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=ROOT / "output/v4_box_context/benchmark.json")
    args = parser.parse_args()
    raw = read(args.candidates)
    if raw["weights_sha256"] != WEIGHTS_SHA256 or raw["cohort_sha256"] != hashlib.sha256(args.cohort.read_bytes()).hexdigest():
        raise ValueError("Expected frozen V4 checkpoint and cohort")
    splits = raw["splits"]
    combined = {"train": [r for r in splits["train"] if len(r["candidates"]) > 1],
                "validation": splits["validation"], "gold": splits["gold"] + splits["multi_test"]}
    removed = remove_near_duplicates(combined, args.data)
    train_rows, val_rows = combined["train"], combined["validation"]
    groups = {"validation": val_rows, "gold": splits["gold"], "multi_test": splits["multi_test"]}
    for rows in [train_rows, *groups.values()]:
        for row in rows:
            row["p50"] = {}
            row["errors"] = [math.dist(row["gt_px"], c["point"]) for c in row["candidates"]]
    methods = {"v4": lambda _: 0, "oracle_top2": lambda r: oracle(r, 2), "oracle_top3": lambda r: oracle(r, 3)}
    base = score(val_rows, methods["v4"])["metrics"]
    headroom = score(val_rows, methods["oracle_top3"])["metrics"]["rescued50"]
    grid, models, training, per_method = [], {}, {}, {}
    labels = {e <= 50 for r in train_rows for e in r["errors"]}
    if headroom and len(labels) == 2:
        for name, contextual in (("geometry", False), ("context", True)):
            models[name], training[name] = train(train_rows, contextual)
        pair_model, pair_info = train_pairwise(train_rows)
        if pair_model:
            models["pairwise_context"], training["pairwise_context"] = pair_model, pair_info
        for name, model in models.items():
            probabilities(val_rows, model, name)
            margins = PAIR_MARGINS if name == "pairwise_context" else MARGINS
            for margin in margins:
                pick = lambda r, name=name, margin=margin: choose(r, name, margin)
                metrics = score(val_rows, pick)["metrics"]
                eligible = metrics["within50"] > base["within50"] and metrics["within25"] >= base["within25"]
                grid.append({"name": name, "margin": margin, "metrics": metrics, "eligible": eligible})
            tried = [r for r in grid if r["name"] == name]
            useful = [r for r in tried if r["eligible"]]
            switched = [r for r in tried if r["metrics"]["switched"]]
            per_method[name] = min(useful or switched or tried, key=lambda r: order(r["metrics"]))

    # The test labels do not participate in selecting the model or the margin.
    eligible = [r for r in grid if r["eligible"]]
    locked = min(eligible, key=lambda r: order(r["metrics"])) if eligible else None
    for name, rule in per_method.items():
        for rows in (splits["gold"], splits["multi_test"]):
            probabilities(rows, models[name], name)
        methods[name] = lambda r, name=name, margin=rule["margin"]: choose(r, name, margin)
    methods["locked"] = methods[locked["name"]] if locked else methods["v4"]
    results = {name: slices(rows, methods) for name, rows in groups.items()}
    baseline = results["gold"]["all"]["v4"]["metrics"]
    if (baseline["n"], baseline["detected"], baseline["within25"], baseline["within50"]) != (200, 200, 164, 181):
        raise ValueError(f"Gold-200 baseline changed: {baseline}")
    payload = {
        "protocol": {"top_k": 3, "tile_min_confidence": .25, "distinct_box_iou_lt": .60,
                     "validation_lock": "PCK50 must improve and PCK25 must not fall. Rank by PCK50, PCK25, median, P90.",
                     "pairwise": "Learn from training pairs with exactly one keypoint within 50 px; compare the challenger to V4 rank 1.",
                     "gold_single_label": True, "multi_test_label": "Canonical flame foot inside a fire box; no manual Gold review.",
                     "near_duplicates": "Cross-split thumbnail dHash <=16/256 and mean RGB difference <=8. Approximation, no clip IDs."},
        "removed_near_duplicates": removed, "training": training, "validation_grid": grid,
        "per_method_choice": per_method, "locked": locked,
        "replay_disagreements": {name: [r["image"] for r in rows if r.get("replay_agrees") is False]
                                 for name, rows in groups.items()},
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    if locked:
        joblib.dump({"model": models[locked["name"]], "method": locked["name"],
                     "margin": locked["margin"]}, args.output.with_name("box_selector.joblib"))
    print("removed", {name: len(rows) for name, rows in removed.items()}, "training", training)
    print("validation lock", locked, "comparison", per_method)
    for name, result in results.items():
        print(name, {key: row["metrics"] for key, row in result["all"].items()})


if __name__ == "__main__":
    main()

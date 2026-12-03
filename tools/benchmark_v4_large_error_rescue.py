"""Fit a large-error rescue selector on cached OOF views and score frozen V4."""
from __future__ import annotations

import argparse
import csv
from hashlib import file_digest
import json
import math
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "kaggle_outputs/fire_oof_selector_full/oof_selector_results"
BASELINE = ROOT / "DDAF_Reproduction/results/v4_validation_640_cpu"
MANIFEST = ROOT / "DDAF_Reproduction/work/data/val.json"
TAIL = 100.0
TAIL_WEIGHTS = (0, 100, 250)
MIN_GAINS = (5, 10, 20, 30, 45, 60, 90, 120, 160, 220)
LABEL_WEIGHTS = {"manual": 1.0, "sam3": .7, "yolo_fallback": .35}


def load_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1]))
    return intersection / max(area(a) + area(b) - intersection, 1e-9)


def diag(box):
    return math.hypot(box[2] - box[0], box[3] - box[1])


def largest_cached_box(row):
    full = [c for c in row["candidates"] if c["source"] == "full" and c["conf"] >= .25]
    return max(full, key=lambda c: (area(c["box"]), c["conf"]), default=None)


def prepare_fit(rows):
    for row in rows:
        row["base"] = row["anchor"] = largest_cached_box(row)
    return rows


def prepare_validation(rows):
    with (BASELINE / "per_image.csv").open(newline="", encoding="utf-8-sig") as stream:
        frozen = {row["image"]: row for row in csv.DictReader(stream)}
    sizes = {rec["name"]: (rec["width"], rec["height"])
             for rec in json.loads(MANIFEST.read_text(encoding="utf-8"))}
    if set(frozen) != {row["image"] for row in rows} or set(sizes) != set(frozen):
        raise ValueError("Canonical validation and candidate cache have different images")
    for row in rows:
        reference = frozen[row["image"]]
        gt = json.loads(reference["gt_px"]) if reference["gt_px"] else None
        cached_gt = row["gt_px"]
        if (gt is None) != (cached_gt is None) or (gt and math.dist(gt, cached_gt) > .001):
            raise ValueError(f"Different GT frame for {row['image']}")
        row["gt_px"] = gt
        row["baseline_detected"] = bool(reference["v4_box"])
        row["base"] = row["anchor"] = None
        width, height = sizes[row["image"]]
        row["candidates"] = [c for c in row["candidates"]
                             if 0 <= c["point"][0] < width and 0 <= c["point"][1] < height]
        if not reference["v4_px"]:
            continue
        point, box = json.loads(reference["v4_px"]), json.loads(reference["v4_box"])
        row["base"] = {"point": point, "box": box, "source": "frozen_v4_640"}
        # Features for the reference detection come from a matching full view
        # in the 768 px cache. A failed match leaves the exact 640 px V4 result.
        possible = [c for c in row["candidates"] if c["source"] == "full"
                    and iou(box, c["box"]) >= .65
                    and math.dist(point, c["point"]) <= max(12.0, .12 * diag(box))]
        row["anchor"] = max(possible, key=lambda c: iou(box, c["box"]), default=None)
    return rows


def pair_features(base, anchor, candidate):
    a, b = anchor["features"], candidate["features"]
    distance = math.dist(base["point"], candidate["point"])
    overlap = iou(base["box"], candidate["box"])
    features = a + b + [y - x for x, y in zip(a[:13], b[:13], strict=True)] + [
        overlap, math.log1p(distance), distance / max(diag(base["box"]), 8),
        distance / max(diag(candidate["box"]), 8),
    ]
    return features, overlap


def error(row, candidate):
    return math.dist(row["gt_px"], candidate["point"]) if row["gt_px"] and candidate else None


def available_pairs(rows):
    pairs = []
    for row in rows:
        base, anchor = row["base"], row["anchor"]
        if base is None or anchor is None:
            continue
        for candidate in row["candidates"]:
            if candidate is anchor or math.dist(base["point"], candidate["point"]) < 1:
                continue
            features, overlap = pair_features(base, anchor, candidate)
            pairs.append({"row": row, "candidate": candidate, "features": features,
                          "same_region": overlap >= .25,
                          "corroborated": candidate["features"][11] >= .5})
    return pairs


def fit_models(rows):
    pairs = [p for p in available_pairs(rows) if p["row"]["gt_px"] is not None]
    count_by_image = {}
    for p in pairs:
        name = p["row"]["image"]
        count_by_image[name] = count_by_image.get(name, 0) + 1
    standard = []
    excess = []
    weights = []
    for p in pairs:
        row, candidate = p["row"], p["candidate"]
        before, after = error(row, row["base"]), error(row, candidate)
        standard.append(min(before, 400) - min(after, 400))
        excess.append(int(before > TAIL) - int(after > TAIL))
        weights.append(LABEL_WEIGHTS.get(row["base_source"], .7) / count_by_image[row["image"]])
    x = np.asarray([p["features"] for p in pairs])
    models = {}
    for w in TAIL_WEIGHTS:
        model = HistGradientBoostingRegressor(max_iter=120, max_leaf_nodes=15,
                                              min_samples_leaf=25, l2_regularization=2,
                                              learning_rate=.05, random_state=20261118,
                                              early_stopping=False)
        model.fit(x, np.asarray(standard) + w * np.asarray(excess), sample_weight=weights)
        models[w] = model
    return models, {"fit_images": len(rows), "labelled_images_with_pairs": len(count_by_image),
                    "pairs": len(pairs)}


def top_alternatives(pairs, model):
    if not pairs:
        return {}
    scores = model.predict(np.asarray([pair["features"] for pair in pairs]))
    choices = {"same_region": {}, "agree_or_same": {}, "all": {}}
    for pair, score in zip(pairs, scores, strict=True):
        name = pair["row"]["image"]
        for mode, allowed in (("same_region", pair["same_region"]),
                              ("agree_or_same", pair["same_region"] or pair["corroborated"]),
                              ("all", True)):
            options = choices[mode]
            if allowed and (name not in options or score > options[name][0]):
                options[name] = (float(score), pair["candidate"])
    return choices


def evaluate(rows, alternatives=None, threshold=0, detail=False):
    alternatives = alternatives or {}
    errors, details = [], []
    positive = missing = background = fp = changed = rescued = new = 0
    for row in rows:
        base = row["base"]
        choice = alternatives.get(row["image"])
        applied = choice is not None and choice[0] >= threshold
        selected = choice[1] if applied else base
        if row["gt_px"] is None:
            background += 1
            fp += row.get("baseline_detected", base is not None)
            continue
        positive += 1
        before, after = error(row, base), error(row, selected)
        if before is None:
            missing += 1
        else:
            errors.append(after)
            changed += applied
            rescued += before > TAIL >= after
            new += after > TAIL >= before
        if detail:
            oracle = min((error(row, c) for c in row["candidates"]), default=None)
            details.append({"image": row["image"], "v4_error_px": before, "selected_error_px": after,
                            "v4_point": base["point"] if base else None,
                            "selected_point": selected["point"] if selected else None,
                            "changed": applied, "selected_source": selected["source"] if selected else None,
                            "oracle_candidate_error_px": oracle, "anchor_found": row["anchor"] is not None})
    metrics = {"positive": positive, "scored": len(errors), "missing": missing,
               "mean_px": float(np.mean(errors)), "p90_px": float(np.quantile(errors, .90)),
               "pck25": sum(e <= 25 for e in errors), "pck50": sum(e <= 50 for e in errors),
               "over100": sum(e > TAIL for e in errors), "over300": sum(e > 300 for e in errors),
               "rescued100": rescued, "new100": new, "changed_positive": changed,
               "background": background, "background_fp": fp}
    return metrics, details


def lock_configuration(models, stop, same_region_only=False):
    baseline, _ = evaluate(stop)
    pairs = available_pairs(stop)
    trials = []
    for weight, model in models.items():
        for mode, alternatives in top_alternatives(pairs, model).items():
            if same_region_only and mode != "same_region":
                continue
            for threshold in MIN_GAINS:
                metrics, _ = evaluate(stop, alternatives, threshold)
                accepted = (metrics["over100"] < baseline["over100"]
                            and metrics["over300"] <= baseline["over300"]
                            and metrics["mean_px"] < baseline["mean_px"]
                            and metrics["pck25"] >= baseline["pck25"]
                            and metrics["pck50"] >= baseline["pck50"])
                trials.append({"tail_weight": weight, "mode": mode, "threshold": threshold,
                               "stop_metrics": metrics, "accepted": accepted})
    locked = min((trial for trial in trials if trial["accepted"]), default=None,
                 key=lambda t: (t["stop_metrics"]["over100"], t["stop_metrics"]["new100"],
                                t["stop_metrics"]["mean_px"], t["stop_metrics"]["changed_positive"]))
    return baseline, locked, trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "output/v4_large_error_rescue")
    parser.add_argument("--same-region-only", action="store_true",
                        help="Require the alternative box to overlap the baseline with IoU >= .25")
    args = parser.parse_args()
    fold_files = [CACHE / f"oof_fold{i}.jsonl" for i in range(3)]
    fit = prepare_fit([row for path in fold_files for row in load_jsonl(path)])
    stop_path = CACHE / "train_stop.jsonl"
    stop = prepare_fit(load_jsonl(stop_path))
    if {r["image"] for r in fit} & {r["image"] for r in stop} or len({r["image"] for r in fit}) != len(fit):
        raise ValueError("OOF fit and train-stop must be disjoint")
    with threadpool_limits(limits=4):
        models, training = fit_models(fit)
        stop_base, locked, trials = lock_configuration(models, stop, args.same_region_only)
    print("Train-stop locked:", locked, flush=True)

    validation_path = CACHE / "validation.jsonl"
    val = prepare_validation(load_jsonl(validation_path))
    baseline, _ = evaluate(val)
    expected = json.loads((BASELINE / "benchmark.json").read_text(encoding="utf-8"))["point"]["v4"]
    if (baseline["positive"], baseline["scored"], baseline["pck25"], baseline["pck50"], baseline["background_fp"]) != (
            expected["point_labels"], expected["returned_points"], expected["pck25_count"],
            expected["pck50_count"], expected["background_fp_images"]):
        raise ValueError(f"Frozen V4 counts did not reproduce: {baseline}")
    if abs(baseline["mean_px"] - expected["mae_px"]) > 1e-6:
        raise ValueError("Frozen V4 mean did not reproduce")
    choices = {}
    if locked:
        with threadpool_limits(limits=4):
            choices = top_alternatives(available_pairs(val), models[locked["tail_weight"]])[locked["mode"]]
    selected, details = evaluate(val, choices, locked["threshold"] if locked else 0, detail=True)
    tail = [r for r in details if r["v4_error_px"] is not None and r["v4_error_px"] > TAIL]
    has_candidate = [r for r in tail if r["oracle_candidate_error_px"] is not None
                     and r["oracle_candidate_error_px"] <= TAIL]
    summary = {
        "protocol": "Pair ranking on grouped OOF predictions. Gate selected on disjoint train-stop "
                    "to minimize >100 px errors while maintaining PCK and improving mean. "
                    "Validation uses exact frozen V4 640 px benchmark and alternatives from the 768 px "
                    "full/flip/tile cache. A matching full view is required to score the frozen detection. "
                    "Only existing detections may change. Validation previously explored. Test/Gold unused.",
        "inputs": {str(path.relative_to(ROOT)): digest(path) for path in
                   [*fold_files, stop_path, validation_path, BASELINE / "per_image.csv", MANIFEST]},
        "training": training, "train_stop_base": stop_base, "locked": locked,
        "same_region_only": args.same_region_only,
        "validation_base": baseline, "validation_selected": selected,
        "validation_tail_oracle": {"cases": len(tail), "has_candidate_within100": len(has_candidate),
                                   "has_candidate_within100_and_anchor": sum(r["anchor_found"] for r in has_candidate),
                                   "no_candidate_within100": [r["image"] for r in tail if r not in has_candidate]},
        "rescued": [r for r in tail if r["selected_error_px"] <= TAIL],
        "new_large_errors": [r for r in details if r["v4_error_px"] is not None
                             and r["selected_error_px"] > TAIL >= r["v4_error_px"]],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    (args.out / "train_stop_grid.json").write_text(json.dumps(trials, indent=2), encoding="utf-8")
    for name, rows in (("per_image.csv", details), ("tail49.csv", sorted(tail, key=lambda r: -r["v4_error_px"]))):
        with (args.out / name).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(details[0]))
            writer.writeheader()
            writer.writerows(rows)
    if locked:
        joblib.dump({"model": models[locked["tail_weight"]], "gate": locked}, args.out / "selector.joblib")
    print(json.dumps({"baseline": baseline, "selected": selected,
                      "oracle": summary["validation_tail_oracle"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()

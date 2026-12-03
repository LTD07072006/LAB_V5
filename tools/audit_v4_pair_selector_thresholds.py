"""Audit the locked OOF pair ranker over its threshold curve.

The validation sweep is diagnostic only. Its thresholds must not be deployed
without a new scene-held-out evaluation because validation has been explored.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import benchmark_v4_large_error_rescue as rescue


def audit_split(rows, model, thresholds):
    pairs = rescue.available_pairs(rows)
    choices = rescue.top_alternatives(pairs, model)["agree_or_same"]
    curve = []
    details_by_threshold = {}
    for threshold in thresholds:
        metrics, details = rescue.evaluate(rows, choices, threshold, detail=True)
        curve.append({"threshold_px": threshold, **metrics})
        details_by_threshold[threshold] = details
    return curve, details_by_threshold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "output/v4_pair_selector_threshold_audit")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cache = rescue.CACHE
    fit = rescue.prepare_fit([
        row for fold in range(3)
        for row in rescue.load_jsonl(cache / f"oof_fold{fold}.jsonl")
    ])
    stop = rescue.prepare_fit(rescue.load_jsonl(cache / "train_stop.jsonl"))
    validation = rescue.prepare_validation(rescue.load_jsonl(cache / "validation.jsonl"))
    model = joblib.load(ROOT / "output/v4_large_error_rescue/selector.joblib")["model"]
    thresholds = [60, 90, 120, 160, 220, 300, 400, 500]

    with threadpool_limits(limits=4):
        stop_curve, _ = audit_split(stop, model, thresholds)
        val_curve, val_details = audit_split(validation, model, thresholds)

    summary = {
        "protocol": "Reuses grouped OOF pair ranker trained on 768 px candidate cache. "
                    "The 60 px threshold was locked using train-stop. Validation thresholds "
                    "are diagnostic post-hoc analysis and are not eligible for deployment.",
        "thresholds_px": thresholds,
        "train_stop": stop_curve,
        "validation_posthoc": val_curve,
        "warnings": [
            "Validation has previously been explored.",
            "Candidate cache uses 768 px full/flip/tile views, not the newer 960 px tile crops.",
            "A validation-selected threshold is not an unbiased estimate of generalization.",
        ],
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    rows = []
    for threshold, details in val_details.items():
        for row in details:
            if row["v4_error_px"] is not None and row["v4_error_px"] > rescue.TAIL:
                rows.append({"threshold_px": threshold, **row})
    with (args.out / "validation_tail_decisions.csv").open(
            "w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Prepare train-only anchors for the grouped heatmap ranker experiment."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import joblib

from benchmark_v4_crop_selector import choose, enrich, probabilities


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "kaggle_heatmap_ranker_assets_clean"
OUT = ROOT / "kaggle_heatmap_ranker_v2_assets"
VISUAL = ROOT / "output/v4_visual/cohort.json"
SELECTOR = ROOT / "output/v4_crop_selector/selector.joblib"


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def make_anchors(rows, split: str, models, margin: float):
    rows = copy.deepcopy(rows)
    enrich(rows)
    probabilities(rows, models)
    anchors = {}
    for row in rows:
        if row.get("selected"):
            method = choose(row, margin)
            selector_point = row["options"][method]["point"]
            v4_point = row["selected"]["point"]
        else:
            method = "miss"
            selector_point = None
            v4_point = None
        anchors[row["image"]] = {
            "image": row["image"],
            "v4_px": v4_point,
            "selector_px": selector_point,
            "selector_method": method,
            "point_supervision": bool(row.get("point_supervision", False)),
        }
    return anchors


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    retained = read(SOURCE / "retained_candidates.json")
    ranker_cohort = read(SOURCE / "ranker_cohort.json")
    reference = read(SOURCE / "ranker_reference.json")
    visual = read(VISUAL)
    selector = joblib.load(SELECTOR)
    margin = float(selector["margin"])

    train_anchors = make_anchors(visual["train"], "train", selector["models"], margin)
    validation_anchors = make_anchors(visual["validation"], "validation", selector["models"], margin)

    filtered = {"fit": [], "stop": []}
    for split in ("fit", "stop"):
        for row in retained[split]:
            anchor = train_anchors.get(row["image"])
            if not (row.get("det") and row.get("gt") and anchor and anchor["selector_px"] is not None
                    and anchor["point_supervision"]):
                continue
            if len(row["gt"]) != 2 or len(anchor["v4_px"]) != 2:
                raise ValueError(f"Missing point supervision/anchor for {split}:{row['image']}")
            if row["det"].get("point") != anchor["v4_px"]:
                raise ValueError(f"V4 anchor mismatch for {split}:{row['image']}")
            filtered[split].append(row)

    validation_rows = ranker_cohort["validation"]
    if len(validation_rows) != 408 or len(validation_anchors) != 408:
        raise ValueError("Expected the frozen 408-image validation cohort")
    validation_anchor_rows = []
    for row in validation_rows:
        anchor = validation_anchors[row["image"]]
        selected = row.get("selected")
        v4_point = selected["point"] if selected else None
        if v4_point != anchor["v4_px"]:
            raise ValueError(f"Validation V4 anchor mismatch for {row['image']}")
        validation_anchor_rows.append(anchor)

    if len(filtered["fit"]) < 200 or len(filtered["stop"]) < 40:
        raise ValueError(f"Too few supervised groups: fit={len(filtered['fit'])}, stop={len(filtered['stop'])}")
    if set(r["image"] for r in filtered["fit"]) & set(r["image"] for r in filtered["stop"]):
        raise ValueError("Fit/stop image overlap")

    reference.update({
        "ranker_fit_count": len(filtered["fit"]),
        "ranker_stop_count": len(filtered["stop"]),
        "ranker_validation_count": len(validation_rows),
        "selector_margin": margin,
        "candidate_sources": ["selector_anchor", "v4_anchor", "heatmap_peak_1", "heatmap_peak_2", "heatmap_peak_3"],
        "training_filter": "Fit/stop rows require detection+GT, an available frozen selector prediction, and point_supervision=true in the reviewed visual cohort.",
    })
    anchors = {
        "fit": [train_anchors[r["image"]] for r in filtered["fit"]],
        "stop": [train_anchors[r["image"]] for r in filtered["stop"]],
        "validation": validation_anchor_rows,
    }
    (OUT / "retained_candidates.json").write_text(json.dumps(filtered, allow_nan=False), encoding="utf-8")
    (OUT / "ranker_cohort.json").write_text(json.dumps({"validation": validation_rows}, allow_nan=False), encoding="utf-8")
    (OUT / "ranker_anchors.json").write_text(json.dumps(anchors, allow_nan=False), encoding="utf-8")
    (OUT / "ranker_reference.json").write_text(json.dumps(reference, indent=2, allow_nan=False), encoding="utf-8")
    print({"fit": len(filtered["fit"]), "stop": len(filtered["stop"]), "validation": len(validation_rows),
           "selector_margin": margin, "gold_rows_written": 0})


if __name__ == "__main__":
    main()

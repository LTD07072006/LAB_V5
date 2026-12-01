"""Evaluate an ROI verifier for choosing among existing full-frame pose detections."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort

from audit_flamefoot_region_candidates import CONF, REPORT as VALIDATION_POOL, TOP_K, sample
from layer1_ultralight import ROI_ONNX_PATH, crop_roi_padded, preprocess_roi_numpy
from v5_2d_consensus import DATA, GOLD_JSON, OUT_DIR, V5_FP32_ONNX, Views, crossings, load_records, primary_target, score
from v5_realtime_optimized import PoseDetection, V5OnnxPoseDetector, bbox_iou


REPORT = OUT_DIR / "flamefoot_fullframe_selector_scores.json"
SEED = 291127
TEST_POSITIVES = 112
TEST_BACKGROUNDS = 24


@dataclass(frozen=True)
class Rule:
    min_roi_probability: float
    min_roi_gain: float


RULES = tuple(Rule(0.80, gain) for gain in (0.10, 0.20, 0.35))
REFERENCE_RULE = RULES[1]


@dataclass
class Example:
    name: str
    target: list[float] | None
    boxes: list[PoseDetection]
    roi: dict[int, float]


def eligible(base: PoseDetection, candidate: PoseDetection) -> bool:
    x1, y1, x2, y2 = candidate.box_xyxy
    return (
        candidate.conf >= max(0.50, 0.65 * base.conf)
        and candidate.kpt_vis >= 0.50
        and bbox_iou(base.box_xyxy, candidate.box_xyxy) <= 0.30
        and x1 <= candidate.kx <= x2
        and y1 + 0.50 * (y2 - y1) <= candidate.ky <= y2 + 0.15 * (y2 - y1)
    )


class RegionVerifier:
    def __init__(self) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(ROI_ONNX_PATH), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.images_checked = 0
        self.crops_checked = 0
        self.wall_seconds = 0.0

    def score(self, frame: np.ndarray, boxes: list[PoseDetection]) -> dict[int, float]:
        if len(boxes) < 2:
            return {}
        indices = [i for i, d in enumerate(boxes[1:], 1) if eligible(boxes[0], d)]
        if not indices:
            return {}
        indices.insert(0, 0)
        begin = perf_counter()
        inputs = np.concatenate([
            preprocess_roi_numpy(crop_roi_padded(frame, boxes[i].box_xyxy, pad_frac=0.25))
            for i in indices
        ])
        probs = self.session.run(["fire_prob"], {"input": inputs})[0][:, 0]
        self.wall_seconds += perf_counter() - begin
        self.images_checked += 1
        self.crops_checked += len(indices)
        return dict(zip(indices, map(float, probs), strict=True))


def selected_index(row: Example, rule: Rule | None) -> int | None:
    if not row.boxes:
        return None
    if rule is None or not row.roi:
        return 0
    base_p = row.roi[0]
    options = [
        i for i, p in row.roi.items() if i != 0 and math.isfinite(p) and p >= rule.min_roi_probability
        and p - base_p >= rule.min_roi_gain
    ]
    return max(options, key=row.roi.__getitem__, default=0)


def collect_example(verifier: RegionVerifier, name: str, target: list[float] | None,
                    frame: np.ndarray, boxes: list[PoseDetection]) -> Example:
    return Example(name, target, boxes, verifier.score(frame, boxes))


def read_frame(split: str, record: dict) -> np.ndarray:
    path = DATA / split / "images" / record["name"]
    frame = cv2.imread(str(path))
    if frame is None or frame.shape[:2] != (record["height"], record["width"]):
        raise ValueError(f"Unexpected image shape for {path}")
    return frame


def evaluate(rows: list[Example], rule: Rule | None):
    picks = [selected_index(row, rule) for row in rows]
    summary, per_image = score([
        (row.name, row.target, Views(row.boxes[i] if i is not None else None))
        for row, i in zip(rows, picks, strict=True)
    ], None, CONF)
    summary["switched"] = sum(i not in (None, 0) for i in picks)
    for result, i in zip(per_image, picks, strict=True):
        result["rank"] = None if i is None else i + 1
    return summary, per_image


def compare(rows: list[Example], rule: Rule | None, baseline: list[dict]) -> dict:
    scores, per_image = evaluate(rows, rule)
    swaps = []
    for row, a, b in zip(rows, baseline, per_image, strict=True):
        if b["rank"] not in (None, 1):
            swaps.append({"image": row.name, "baseline_error_px": a["error_px"], "new_error_px": b["error_px"],
                          "rank": b["rank"], "roi": row.roi})
    return {"scores": scores, **crossings(baseline, per_image), "switches": swaps}


def candidate_details(row: Example) -> list[dict]:
    return [
        {"rank": i + 1, **asdict(d), "roi_score": row.roi.get(i),
         "error_px": math.dist(row.target, (d.kx, d.ky)) if row.target is not None else None}
        for i, d in enumerate(row.boxes)
    ]


def tail_coverage(rows: list[Example], baseline: list[dict]) -> dict:
    tail = [row for row, base in zip(rows, baseline, strict=True)
            if base["error_px"] is not None and base["error_px"] > 100]
    return {
        "baseline_over100": len(tail),
        "any_alternative_within100": [
            row.name for row in tail
            if any(math.dist(row.target, (d.kx, d.ky)) <= 100 for d in row.boxes[1:])
        ],
        "eligible_alternative_within100": [
            row.name for row in tail
            if any(i in row.roi and math.dist(row.target, (d.kx, d.ky)) <= 100
                   for i, d in enumerate(row.boxes[1:], 1))
        ],
    }


def main() -> None:
    verifier = RegionVerifier()
    validation = json.loads(VALIDATION_POOL.read_text(encoding="utf-8"))
    if validation["confidence"] != CONF or validation["top_k_per_view"] != TOP_K:
        raise ValueError("Validation candidate cache does not match the scoring settings")
    val_index = {r["name"]: r for r in load_records("val")}
    val_rows = [
        collect_example(verifier, row["image"], row["target_px"], read_frame("val", val_index[row["image"]]),
                        [PoseDetection(**c["detection"]) for c in row["full"]])
        for row in validation["per_image"]
    ]
    val_base, val_points = evaluate(val_rows, None)
    val_trials = []
    for rule in RULES:
        trial = compare(val_rows, rule, val_points)
        metrics = trial["scores"]
        trial.update(rule=asdict(rule), passes=(
            metrics["mean_px"] < val_base["mean_px"] and metrics["pck25_count"] >= val_base["pck25_count"]
            and metrics["pck50_count"] >= val_base["pck50_count"] and not trial["new_over100"]
            and metrics["background_fp"] <= val_base["background_fp"]
        ))
        val_trials.append(trial)
    winner = min((t for t in val_trials if t["passes"]), key=lambda t: t["scores"]["mean_px"], default=None)
    locked = Rule(**winner["rule"]) if winner else None
    val_target = next(r for r in val_rows if r.name == "val_894.jpg")
    print(f"Validation locked rule: {locked}. val_894: {candidate_details(val_target)}", flush=True)
    val_roi_counts = asdict_counts(verifier)

    rng = np.random.default_rng(SEED)
    gold = {r["filename"] for r in json.loads(GOLD_JSON.read_text(encoding="utf-8"))["records"]}
    test = load_records("test")
    positives = sample([r for r in test if r["name"] not in gold and primary_target(r) is not None], TEST_POSITIVES, rng)
    negatives = sample([r for r in test if not r["objects"]], TEST_BACKGROUNDS, rng)
    detector = V5OnnxPoseDetector(V5_FP32_ONNX)
    test_rows = []
    started = perf_counter()
    for record in positives + negatives:
        frame = read_frame("test", record)
        boxes = detector.predict(frame, conf_thr=CONF)[:TOP_K]
        test_rows.append(collect_example(verifier, record["name"], primary_target(record), frame, boxes))
        if len(test_rows) % 32 == 0 or len(test_rows) == len(positives) + len(negatives):
            print(f"Test {len(test_rows)}/{len(positives) + len(negatives)} in {perf_counter() - started:.1f}s", flush=True)
    test_base, test_points = evaluate(test_rows, None)
    test_roi_counts = asdict_counts(verifier)
    diagnostic = next(r for r in test if r["name"] == "test_493.jpg")
    image = read_frame("test", diagnostic)
    test_493 = collect_example(verifier, diagnostic["name"], primary_target(diagnostic), image,
                               detector.predict(image, conf_thr=CONF)[:TOP_K])
    report = {
        "weights": str(V5_FP32_ONNX), "roi_weights": str(ROI_ONNX_PATH),
        "validation_source": str(VALIDATION_POOL), "test_excludes_gold93": True,
        "confidence": CONF, "seed": SEED,
        "validation": {"baseline": val_base, "trials": val_trials, "roi_usage": val_roi_counts},
        "locked_rule": asdict(locked) if locked else None,
        "test_baseline": test_base, "test_locked": compare(test_rows, locked, test_points),
        "test_fixed_reference": {"rule": asdict(REFERENCE_RULE), **compare(test_rows, REFERENCE_RULE, test_points)},
        "test_images": [r.name for r in test_rows],
        "test_roi_usage": {k: v - val_roi_counts[k] for k, v in test_roi_counts.items()},
        "test_tail_coverage": tail_coverage(test_rows, test_points),
        "diagnostic_cases": {
            val_target.name: {"cohort": "validation", "candidates": candidate_details(val_target),
                              "selected_rank": (selected_index(val_target, locked) or 0) + 1},
            test_493.name: {"cohort": "known Gold case outside scored test", "candidates": candidate_details(test_493),
                            "selected_rank": (selected_index(test_493, locked) or 0) + 1},
        },
    }
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {REPORT}", flush=True)


def asdict_counts(verifier: RegionVerifier) -> dict:
    return {"images_checked": verifier.images_checked, "crops_checked": verifier.crops_checked,
            "wall_seconds": verifier.wall_seconds}


if __name__ == "__main__":
    main()

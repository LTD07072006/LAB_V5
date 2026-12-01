"""Ablate bounded flip and crop refinement of the V5 FP32 fire-base point."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from v5_realtime_optimized import GOLD_JSON, OUT_DIR, ROOT, V5_FP32_ONNX, PoseDetection, V5OnnxPoseDetector, bbox_iou


DATA = ROOT / "DDAF_Reproduction/work/data"
SEED = 271126
VALIDATION_COUNT = 96
CONFIDENCE = 0.25
PRIMARY_REPORT_CONFIDENCE = 0.50
REPORT = OUT_DIR / "v5_2d_consensus.json"


@dataclass(frozen=True)
class FusionPolicy:
    views: str
    min_iou: float
    max_box_fraction: float
    max_shift_px: float
    weight: float


POLICIES = tuple(
    FusionPolicy(views, iou, fraction, cap, weight)
    for views in ("flip", "crop", "both")
    for iou, fraction, cap, weight in (
        (0.60, 0.15, 24, 0.50),
        (0.45, 0.30, 48, 0.50),
        (0.45, 0.30, 48, 0.80),
    )
)


@dataclass
class Views:
    base: PoseDetection | None
    flip: PoseDetection | None = None
    crop: PoseDetection | None = None


def point(det: PoseDetection) -> tuple[float, float]:
    return det.kx, det.ky


def best_match(base: PoseDetection, candidates: list[PoseDetection]) -> PoseDetection | None:
    return max(candidates, key=lambda d: (bbox_iou(d.box_xyxy, base.box_xyxy), d.conf), default=None)


def enlarged_roi(det: PoseDetection, width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = det.box_xyxy
    side = max(160, 1.8 * max(x2 - x1, y2 - y1))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return (
        max(0, math.floor(cx - side / 2)), max(0, math.floor(cy - side / 2)),
        min(width, math.ceil(cx + side / 2)), min(height, math.ceil(cy + side / 2)),
    )


def detect_views(detector: V5OnnxPoseDetector, image: np.ndarray, views: str = "both") -> Views:
    height, width = image.shape[:2]
    detections = detector.predict(image, conf_thr=CONFIDENCE)
    result = Views(detections[0] if detections else None)
    if result.base is None:
        return result

    if views in {"flip", "both"}:
        flipped = []
        for det in detector.predict(cv2.flip(image, 1), conf_thr=CONFIDENCE):
            x1, y1, x2, y2 = det.box_xyxy
            flipped.append(replace(det, box_xyxy=[width - x2, y1, width - x1, y2], kx=width - 1 - det.kx))
        result.flip = best_match(result.base, flipped)

    if views in {"crop", "both"}:
        left, top, right, bottom = enlarged_roi(result.base, width, height)
        cropped = []
        for det in detector.predict(image[top:bottom, left:right], conf_thr=CONFIDENCE):
            x1, y1, x2, y2 = det.box_xyxy
            cropped.append(replace(det, box_xyxy=[x1 + left, y1 + top, x2 + left, y2 + top],
                                   kx=det.kx + left, ky=det.ky + top))
        result.crop = best_match(result.base, cropped)
    return result


def refine_point(predictions: Views, policy: FusionPolicy | None) -> PoseDetection | None:
    base = predictions.base
    if base is None or policy is None:
        return base
    x1, y1, x2, y2 = base.box_xyxy
    shift_limit = min(policy.max_shift_px, policy.max_box_fraction * math.hypot(x2 - x1, y2 - y1))
    candidates = [predictions.flip, predictions.crop] if policy.views == "both" else [getattr(predictions, policy.views)]
    if any(
        d is None or d.kpt_vis < 0.50
        or bbox_iou(base.box_xyxy, d.box_xyxy) < policy.min_iou
        or math.dist(point(base), point(d)) > shift_limit
        for d in candidates
    ):
        return base
    if len(candidates) == 2 and math.dist(point(candidates[0]), point(candidates[1])) > shift_limit / 2:
        return base
    cx, cy = np.mean([point(d) for d in candidates], axis=0)
    return replace(base, kx=float(base.kx + policy.weight * (cx - base.kx)),
                   ky=float(base.ky + policy.weight * (cy - base.ky)))


def load_records(split: str) -> list[dict]:
    return json.loads((DATA / f"{split}.json").read_text(encoding="utf-8"))


def primary_target(record: dict) -> list[float] | None:
    def box_area(obj):
        x1, y1, x2, y2 = obj["box"]
        return (x2 - x1) * (y2 - y1)

    primary = max(record["objects"], key=box_area, default=None)
    return primary["point"] if primary is not None else None


def collect(detector: V5OnnxPoseDetector, split: str, records: list[dict]) -> list[tuple]:
    rows = []
    start = perf_counter()
    for record in records:
        path = DATA / split / "images" / record["name"]
        image = cv2.imread(str(path))
        if image is None or image.shape[:2] != (record["height"], record["width"]):
            raise ValueError(f"Unexpected image shape for {path}")
        rows.append((record["name"], primary_target(record), detect_views(detector, image)))
        if len(rows) % 24 == 0 or len(rows) == len(records):
            print(f"{split} {len(rows)}/{len(records)} in {perf_counter() - start:.1f}s", flush=True)
    return rows


def score(rows: list[tuple], policy: FusionPolicy | None, conf: float) -> tuple[dict, list[dict]]:
    scored = []
    for name, target, views in rows:
        pred = refine_point(views, policy)
        selected = pred is not None and pred.conf >= conf
        predicted = point(pred) if selected else None
        error = math.dist(predicted, target) if predicted is not None and target is not None else None
        changed = bool(selected and predicted != point(views.base))
        scored.append({"image": name, "target": target, "point": predicted, "error_px": error, "changed": changed})
    positive = [r for r in scored if r["target"] is not None]
    errors = np.asarray([r["error_px"] for r in positive if r["error_px"] is not None])
    return {
        "positive": len(positive), "returned": len(errors), "missed": len(positive) - len(errors),
        "mean_px": float(errors.mean()), "median_px": float(np.median(errors)),
        "p95_px": float(np.percentile(errors, 95)),
        "pck25_count": int((errors <= 25).sum()), "pck50_count": int((errors <= 50).sum()),
        "over100": int((errors > 100).sum()),
        "background_fp": sum(r["target"] is None and r["point"] is not None for r in scored),
        "points_changed": sum(r["changed"] for r in positive),
    }, scored


def crossings(before: list[dict], after: list[dict]) -> dict:
    out = {"rescued_over100": [], "new_over100": []}
    for a, b in zip(before, after, strict=True):
        if a["error_px"] is None or b["error_px"] is None:
            continue
        if a["error_px"] > 100 >= b["error_px"]:
            out["rescued_over100"].append(a["image"])
        if b["error_px"] > 100 >= a["error_px"]:
            out["new_over100"].append(a["image"])
    return out


def main():
    val_records = load_records("val")
    eligible = [r for r in val_records if primary_target(r) is not None]
    rng = np.random.default_rng(SEED)
    val_records = [eligible[i] for i in sorted(rng.choice(len(eligible), VALIDATION_COUNT, replace=False))]
    gold = {r["filename"] for r in json.loads(GOLD_JSON.read_text(encoding="utf-8"))["records"]}
    test_records = [r for r in load_records("test") if r["name"] in gold]
    assert len(test_records) == len(gold) == 93
    assert all(primary_target(r) is not None for r in test_records)

    detector = V5OnnxPoseDetector(V5_FP32_ONNX)
    val_rows = collect(detector, "val", val_records)
    val_base, reference = score(val_rows, None, PRIMARY_REPORT_CONFIDENCE)
    trials = []
    accepted = []
    for policy in POLICIES:
        candidate, per_image = score(val_rows, policy, PRIMARY_REPORT_CONFIDENCE)
        tail = crossings(reference, per_image)
        passed = (
            candidate["mean_px"] < val_base["mean_px"]
            and candidate["pck25_count"] >= val_base["pck25_count"]
            and candidate["pck50_count"] >= val_base["pck50_count"]
            and not tail["new_over100"]
        )
        trials.append({"policy": asdict(policy), "scores": candidate, **tail, "eligible": passed})
        if passed:
            accepted.append((candidate["mean_px"], policy))
    locked = min(accepted, key=lambda result: result[0])[1] if accepted else None
    print("Policy locked on validation:", locked, flush=True)

    test_rows = collect(detector, "test", test_records)
    test_scores = {}
    for conf in (CONFIDENCE, PRIMARY_REPORT_CONFIDENCE):
        before, base_rows = score(test_rows, None, conf)
        after, refined_rows = score(test_rows, locked, conf)
        test_scores[str(conf)] = {
            "baseline": before, "locked": after, **crossings(base_rows, refined_rows),
            "baseline_per_image": base_rows, "locked_per_image": refined_rows,
        }
    report = {
        "weights": str(V5_FP32_ONNX), "annotation_source": str(DATA), "val_seed": SEED,
        "selection_conf": PRIMARY_REPORT_CONFIDENCE, "test_image_selection": str(GOLD_JSON),
        "validation_images": [r["name"] for r in val_records],
        "validation_baseline": val_base, "validation_trials": trials,
        "locked_policy": asdict(locked) if locked else None, "test": test_scores,
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for conf, result in test_scores.items():
        print(f"Test conf={conf}: {result['baseline']} -> {result['locked']}", flush=True)
    print(f"Saved {REPORT}", flush=True)


if __name__ == "__main__":
    main()

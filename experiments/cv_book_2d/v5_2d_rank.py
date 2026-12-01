"""Compare primary-fire box ranking on validation and a separate Home-Fire test cohort."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from time import perf_counter

import cv2
import numpy as np

from v5_2d_consensus import DATA, GOLD_JSON, OUT_DIR, SEED, V5_FP32_ONNX, Views, crossings, load_records, primary_target, score
from v5_realtime_optimized import PoseDetection, V5OnnxPoseDetector, bbox_iou


CONF = 0.50
COUNT = 128
REPORT = OUT_DIR / "v5_2d_primary_ranking.json"


@dataclass(frozen=True)
class RankPolicy:
    min_conf_ratio: float
    min_area_gain: float
    area_power: float


POLICIES = (
    RankPolicy(0.75, 1.30, 0.50),
    RankPolicy(0.85, 1.30, 0.50),
    RankPolicy(0.90, 1.30, 0.50),
    RankPolicy(0.85, 1.80, 0.50),
    RankPolicy(0.85, 1.30, 0.25),
)


def area(det: PoseDetection) -> float:
    x1, y1, x2, y2 = det.box_xyxy
    return max(0, x2 - x1) * max(0, y2 - y1)


def primary(detections: list[PoseDetection], policy: RankPolicy | None) -> PoseDetection | None:
    if not detections:
        return None
    base = detections[0]
    if policy is None or area(base) <= 0:
        return base
    options = [base]
    options.extend(
        d for d in detections[1:]
        if d.conf >= base.conf * policy.min_conf_ratio
        and d.kpt_vis >= 0.50
        and area(d) >= area(base) * policy.min_area_gain
        and bbox_iou(d.box_xyxy, base.box_xyxy) <= 0.30
    )
    return max(options, key=lambda d: d.conf * area(d) ** policy.area_power)


def collect(detector: V5OnnxPoseDetector, split: str, records: list[dict]) -> list[tuple]:
    output = []
    start = perf_counter()
    for record in records:
        p = DATA / split / "images" / record["name"]
        image = cv2.imread(str(p))
        if image is None or image.shape[:2] != (record["height"], record["width"]):
            raise ValueError(f"Unexpected image shape for {p}")
        output.append((record["name"], primary_target(record), detector.predict(image, conf_thr=CONF)))
        if len(output) % 32 == 0 or len(output) == len(records):
            print(f"{split} {len(output)}/{len(records)} in {perf_counter() - start:.1f}s", flush=True)
    return output


def evaluate(rows: list[tuple], policy: RankPolicy | None):
    summary, per_image = score([(name, target, Views(primary(detections, policy)))
                                for name, target, detections in rows], None, CONF)
    summary["points_changed"] = sum(
        bool(detections and primary(detections, policy) is not detections[0])
        for _, _, detections in rows
    )
    return summary, per_image


def main():
    rng = np.random.default_rng(SEED)
    gold_names = {r["filename"] for r in json.loads(GOLD_JSON.read_text(encoding="utf-8"))["records"]}
    cohorts = {}
    for split in ("val", "test"):
        items = [r for r in load_records(split) if primary_target(r) is not None and r["name"] not in gold_names]
        cohorts[split] = [items[i] for i in sorted(rng.choice(len(items), COUNT, replace=False))]
    detector = V5OnnxPoseDetector(V5_FP32_ONNX)
    val_rows = collect(detector, "val", cohorts["val"])
    val_base, val_reference = evaluate(val_rows, None)
    trials = []
    for policy in POLICIES:
        metrics, images = evaluate(val_rows, policy)
        tail = crossings(val_reference, images)
        trials.append({
            "policy": asdict(policy), "metrics": metrics, **tail,
            "eligible": (
                metrics["mean_px"] < val_base["mean_px"]
                and metrics["pck25_count"] >= val_base["pck25_count"]
                and metrics["pck50_count"] >= val_base["pck50_count"]
                and not tail["new_over100"]
            ),
        })
    picked = min((t for t in trials if t["eligible"]), key=lambda t: t["metrics"]["mean_px"], default=None)
    locked = RankPolicy(**picked["policy"]) if picked else None
    print("Policy locked on validation:", locked, flush=True)
    test_rows = collect(detector, "test", cohorts["test"])
    baseline, original = evaluate(test_rows, None)
    revised, reranked = evaluate(test_rows, locked)
    output = {
        "weights": str(V5_FP32_ONNX), "conf": CONF, "seed": SEED, "test_excludes_gold93": True,
        "validation_images": [r["name"] for r in cohorts["val"]], "validation_baseline": val_base,
        "validation_trials": trials, "locked_policy": asdict(locked) if locked else None,
        "test_baseline": baseline, "test_locked": revised, **crossings(original, reranked),
        "test_per_image": {"baseline": original, "locked": reranked},
    }
    REPORT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Test: {baseline} -> {revised}", flush=True)
    print(f"Saved {REPORT}", flush=True)


if __name__ == "__main__":
    main()

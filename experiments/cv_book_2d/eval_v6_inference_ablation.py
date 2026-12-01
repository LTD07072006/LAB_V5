"""Compare DSNT gating, detector confidence, ROI verification, and two-frame confirmation."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort

from audit_flamefoot_region_candidates import sample
from benchmark_v6_gold93 import DSNTOnnxRefiner, V6_DIR
from layer1_ultralight import ROI_ONNX_PATH, crop_roi_padded, preprocess_roi_numpy
from v5_2d_consensus import DATA, GOLD_JSON, OUT_DIR, load_records, primary_target
from v5_realtime_optimized import (
    DATASET_3D_ROOT, PoseDetection, TEST_3D_JSONL, TemporalFireConfirmGate, V5OnnxPoseDetector, V5_FP32_ONNX,
)


REPORT = OUT_DIR / "v6_inference_ablation.json"
SEED = 291128
CONF_GRID = (0.25, 0.35, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98)


@dataclass
class Observation:
    name: str
    target: tuple[float, float] | None
    det: PoseDetection | None
    refined: tuple[float, float] | None = None
    roi: float | None = None


@dataclass(frozen=True)
class Policy:
    conf: float
    min_roi: float | None = None

    def accept(self, r: Observation) -> bool:
        return r.det is not None and r.det.conf >= self.conf and (
            self.min_roi is None or (r.roi is not None and r.roi >= self.min_roi)
        )


class Runner:
    def __init__(self, weights: Path, use_v6_heads: bool):
        self.detector = V5OnnxPoseDetector(weights, num_threads=4)
        self.refiner = DSNTOnnxRefiner(V6_DIR / "v6_dsnt_refiner.onnx") if use_v6_heads else None
        self.guard = None
        if use_v6_heads:
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            self.guard = ort.InferenceSession(str(ROI_ONNX_PATH), sess_options=options,
                                              providers=["CPUExecutionProvider"])

    def predict(self, name: str, path: Path, target, with_dsnt: bool = True) -> Observation:
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Cannot decode {path}")
        detections = self.detector.predict(frame, conf_thr=0.25)
        row = Observation(name, tuple(target) if target is not None else None, detections[0] if detections else None)
        if row.det is None:
            return row
        if self.guard is not None:
            inp = preprocess_roi_numpy(crop_roi_padded(frame, row.det.box_xyxy, pad_frac=0.25))
            row.roi = float(self.guard.run(["fire_prob"], {"input": inp})[0][0, 0])
        if self.refiner is not None and with_dsnt and target is not None and row.det.conf >= 0.50:
            x, y, changed = self.refiner.refine(frame, row.det)
            if changed:
                row.refined = (x, y)
        return row


def collect(runner: Runner, split: str, records: list[dict], tag: str) -> list[Observation]:
    rows = []
    start = perf_counter()
    for r in records:
        path = DATA / split / "images" / r["name"]
        rows.append(runner.predict(r["name"], path, primary_target(r)))
        if len(rows) % 32 == 0 or len(rows) == len(records):
            print(f"{tag} {len(rows)}/{len(records)} in {perf_counter() - start:.1f}s", flush=True)
    return rows


def point_for(row: Observation, mode: str) -> tuple[float, float]:
    base = (row.det.kx, row.det.ky)
    if row.refined is None or mode == "raw":
        return base
    if mode == "dsnt_gt_error25_oracle" and math.dist(row.target, base) <= 25:
        return base
    # The refiner wrapper returns a half blend. Recover the model-to-model disagreement.
    if mode == "dsnt_disagreement25" and 2 * math.dist(row.refined, base) <= 25:
        return base
    return row.refined


def score(rows: list[Observation], decisions: list[bool], dsnt: str = "raw") -> dict:
    positives = negatives = fp = moved = 0
    errors = []
    for row, accepted in zip(rows, decisions, strict=True):
        if row.target is None:
            negatives += 1
            fp += accepted
            continue
        positives += 1
        if accepted:
            selected = point_for(row, dsnt)
            moved += selected != (row.det.kx, row.det.ky)
            errors.append(math.dist(row.target, selected))
    return {
        "positive": positives, "returned": len(errors), "missed": positives - len(errors),
        "mean_px": float(np.mean(errors)) if errors else None,
        "median_px": float(np.median(errors)) if errors else None,
        "pck25": sum(e <= 25 for e in errors), "pck50": sum(e <= 50 for e in errors),
        "over100": sum(e > 100 for e in errors),
        "negative": negatives, "false_positive": fp, "fpr": fp / negatives if negatives else None,
        "dsnt_moved": moved,
    }


def evaluate(rows: list[Observation], policy: Policy, dsnt: str = "raw") -> dict:
    return score(rows, [policy.accept(r) for r in rows], dsnt)


def calibrate(rows: list[Observation], options: list[Policy]) -> tuple[Policy | None, list[dict]]:
    trials = [(policy, evaluate(rows, policy)) for policy in options]
    valid = [(p, d) for p, d in trials if d["fpr"] < 0.03 and d["returned"]]
    winner = max(valid, key=lambda x: (x[1]["pck25"], x[1]["pck50"], x[1]["returned"], -x[1]["mean_px"]),
                 default=None)
    return (winner[0] if winner else None), [{**asdict(p), **d} for p, d in trials]


def temporal_score(clips: list[list[Observation]], policy: Policy, min_hits: int) -> dict:
    rows, decisions = [], []
    confirmed_clips = 0
    for clip in clips:
        gate = TemporalFireConfirmGate(min_hits=min_hits)
        per_clip = [gate.update(r.det if policy.accept(r) else None)[0] for r in clip]
        rows.extend(clip)
        decisions.extend(per_clip)
        confirmed_clips += any(per_clip)
    return {**score(rows, decisions), "confirmed_clips": confirmed_clips}


def temporal_replay(runner: Runner, heldout: list[Observation], policies: dict[str, Policy]) -> dict:
    scenes = {}
    for line in TEST_3D_JSONL.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        scenes.setdefault(row["scene_id"], []).append(row)
    clips = []
    start = perf_counter()
    for sequence in scenes.values():
        clip = []
        for r in sorted(sequence, key=lambda x: x["frame_index"]):
            target = r["p_fire_pixel"] if r["fire_visible"] else None
            clip.append(runner.predict(r["sample_id"], DATASET_3D_ROOT / r["image_path"], target, with_dsnt=False))
        clips.append(clip)
        if len(clips) % 12 == 0:
            print(f"CCTV {len(clips)}/{len(scenes)} clips in {perf_counter() - start:.1f}s", flush=True)
    negative_candidates = [r for r in heldout if r.target is None and Policy(0.50).accept(r)]
    blank = Observation("blank", None, None)
    transient = [[blank, r, blank, blank] for r in negative_candidates]
    persistent = [[r] * 4 for r in negative_candidates]
    return {
        "camera_manifest": str(TEST_3D_JSONL),
        "synthetic": {
            name: {f"min_hits_{hits}": temporal_score(clips, policy, hits) for hits in (1, 2)}
            for name, policy in policies.items()
        },
        "negative_injections": {
            name: {
                "one_frame": {f"min_hits_{hits}": temporal_score(transient, policy, hits) for hits in (1, 2)},
                "persistent": {f"min_hits_{hits}": temporal_score(persistent, policy, hits) for hits in (1, 2)},
            }
            for name, policy in policies.items()
        },
    }


def extend_background() -> None:
    result = json.loads(REPORT.read_text(encoding="utf-8"))
    background = [r for r in load_records("test") if not r["objects"]]
    prior_ids = set(result["cohorts"]["test"])
    outstanding = [r for r in background if r["name"] not in prior_ids]
    initial_count = len(background) - len(outstanding)
    assert len(background) == 448 and initial_count == 96
    fixed = {"raw_conf025": Policy(0.25), "raw_conf050": Policy(0.50)}
    configurations = {
        "v6": (V6_DIR / "v6_kd_best.onnx", True,
               {**fixed, **{name: Policy(**p) for name, p in result["locked_policies"].items()}}),
        "v5": (V5_FP32_ONNX, False, fixed),
    }
    full = {}
    for version, (weights, use_heads, policies) in configurations.items():
        additional = collect(Runner(weights, use_heads), "test", outstanding, f"{version} remaining backgrounds")
        full[version] = {}
        for name, policy in policies.items():
            original = result["test"][version][name]
            assert original["negative"] == initial_count
            fp = original["false_positive"] + sum(policy.accept(row) for row in additional)
            full[version][name] = {"false_positive": fp, "negative": len(background), "fpr": fp / len(background)}
    result["full_test_background"] = full
    REPORT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved full-background results to {REPORT}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extend-background", action="store_true",
                        help="Score the remaining test negatives using policies locked in the existing report")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.extend_background:
        extend_background()
        return
    rng = np.random.default_rng(SEED)
    val, test = load_records("val"), load_records("test")
    gold_ids = {r["filename"] for r in json.loads(GOLD_JSON.read_text(encoding="utf-8"))["records"]}
    val_cohort = sample([r for r in val if primary_target(r) is not None], 64, rng)
    val_cohort += sample([r for r in val if not r["objects"]], 80, rng)
    test_cohort = [r for r in test if r["name"] in gold_ids]
    assert len(test_cohort) == len(gold_ids) == 93 and all(primary_target(r) is not None for r in test_cohort)
    test_cohort += sample([r for r in test if not r["objects"]], 96, rng)

    v6 = Runner(V6_DIR / "v6_kd_best.onnx", use_v6_heads=True)
    validation = collect(v6, "val", val_cohort, "V6 val")
    fixed = {"raw_conf025": Policy(0.25), "raw_conf050": Policy(0.50)}
    conf, conf_trials = calibrate(validation, [Policy(c) for c in CONF_GRID])
    guard, guard_trials = calibrate(validation, [Policy(c, p) for c in CONF_GRID for p in (0.35, 0.50, 0.70, 0.85, 0.95)])
    locked = {name: p for name, p in {"locked_conf": conf, "locked_conf_roi": guard}.items() if p is not None}
    print(f"Locked from validation before test: {locked}", flush=True)

    heldout = collect(v6, "test", test_cohort, "V6 test")
    v5 = Runner(V5_FP32_ONNX, use_v6_heads=False)
    v5_data = collect(v5, "test", test_cohort, "V5 test")
    policies = {**fixed, **locked}
    result = {
        "seed": SEED,
        "cohorts": {"validation": [r.name for r in validation], "test": [r.name for r in heldout]},
        "validation_target_fpr": "<0.03",
        "locked_policies": {name: asdict(policy) for name, policy in locked.items()},
        "validation_threshold_trials": conf_trials,
        "validation_roi_trials": guard_trials,
        "test": {
            "v5": {name: evaluate(v5_data, p) for name, p in fixed.items()},
            "v6": {name: evaluate(heldout, p) for name, p in policies.items()},
            "dsnt_conf050": {
                mode: evaluate(heldout, Policy(0.50), mode)
                for mode in ("raw", "dsnt_all_accepted", "dsnt_disagreement25", "dsnt_gt_error25_oracle")
            },
        },
    }
    REPORT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Image results saved. Starting the separate video replay.", flush=True)
    result["temporal"] = temporal_replay(v6, heldout, {"raw_conf050": fixed["raw_conf050"], **locked})
    REPORT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {REPORT}", flush=True)


if __name__ == "__main__":
    main()

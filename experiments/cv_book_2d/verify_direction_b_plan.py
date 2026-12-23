"""
Direction B / Task W2: Baseline Floor Projection vs Single-Frame Support-Surface Selection
=========================================================================================
Reuses the exact frozen Layer-1 outputs from W1 and compares:

  * B0_floor_baseline  — capped pure floor projection
  * B0_floor_uncapped  — uncapped pure floor projection
  * B1_direction_b     — single-frame lifting-head support-surface selection

No detector is loaded or executed in this task.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import cv2
import numpy as np

ROOT = Path(r"d:\LAB\FireGrounder-V3")
DS_V3 = Path(r"D:\LAB\SAM_Experiment\working\synthetic_fire_3d_v3")
FROZEN_W1_JSON = ROOT / "experiments/cv_book_2d/output/direction_b_frozen_2d.json"
OUT_JSON = ROOT / "experiments/cv_book_2d/output/direction_b_main_table.json"
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))

from cctv_geometry_3d import (  # noqa: E402
    CCTVDirectLiftingHead,
    CCTVGroundPlaneLocalizer,
    DEFAULT_LIFTING_WEIGHTS,
)

METHODS = ("B0_floor_baseline", "B0_floor_uncapped", "B1_direction_b")
GROUPS = ("floor", "elevated", "all")
EQUAL_TOL_M = 1e-9


def _sample_id(sample: Dict[str, Any]) -> Any:
    for key in ("sample_id", "id", "frame_id"):
        if key in sample:
            return sample[key]
    return sample["image_path"]


def _detected(sample: Dict[str, Any]) -> bool:
    return bool(sample["detected"]) and sample["prediction"] is not None


def _group_samples(samples: Sequence[Dict[str, Any]], group: str) -> List[Dict[str, Any]]:
    if group == "all":
        return list(samples)
    return [sample for sample in samples if sample["surface_group"] == group]


def _metric_stats(rows: Sequence[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    keys = (
        "mae_m",
        "median_m",
        "p95_m",
        "max_m",
        "dx_mae_m",
        "dy_mae_m",
        "dz_mae_m",
        "within_0_5m_pct",
        "within_1_0m_pct",
    )
    if not rows:
        return {key: None for key in keys}

    errors = np.asarray([row["err_3d_m"] for row in rows], dtype=np.float64)
    dx = np.asarray([abs(row["dx_m"]) for row in rows], dtype=np.float64)
    dy = np.asarray([abs(row["dy_m"]) for row in rows], dtype=np.float64)
    dz = np.asarray([abs(row["dz_m"]) for row in rows], dtype=np.float64)

    return {
        "mae_m": float(np.mean(errors)),
        "median_m": float(np.median(errors)),
        "p95_m": float(np.percentile(errors, 95.0)),
        "max_m": float(np.max(errors)),
        "dx_mae_m": float(np.mean(dx)),
        "dy_mae_m": float(np.mean(dy)),
        "dz_mae_m": float(np.mean(dz)),
        "within_0_5m_pct": float(100.0 * np.mean(errors <= 0.5)),
        "within_1_0m_pct": float(100.0 * np.mean(errors <= 1.0)),
    }


def _full_breakdown(
    samples: Sequence[Dict[str, Any]],
    per_sample: Sequence[Dict[str, Any]],
    method: str,
) -> Dict[str, Any]:
    localized = [
        record["methods"][method]
        for sample, record in zip(samples, per_sample)
        if record["methods"][method]["localized"]
    ]
    detected = [sample for sample in samples if _detected(sample)]
    unlocalized = [
        (sample, record["methods"][method])
        for sample, record in zip(samples, per_sample)
        if not record["methods"][method]["localized"]
    ]
    detector_misses = [pair for pair in unlocalized if pair[1]["fail_reason"] == "detector_miss"]
    geom_failures = [pair for pair in unlocalized if pair[1]["fail_reason"] == "geom_unlocalized"]

    n_total = len(samples)
    n_detected = len(detected)
    n_localized = len(localized)

    return {
        "n_total": int(n_total),
        "n_detected": int(n_detected),
        "n_localized": int(n_localized),
        "n_unlocalized_total": int(len(unlocalized)),
        "n_unlocalized_detector_miss": int(len(detector_misses)),
        "n_unlocalized_geom": int(len(geom_failures)),
        "coverage_of_total_pct": float(100.0 * n_localized / n_total) if n_total else 0.0,
        "coverage_of_detected_pct": float(100.0 * n_localized / n_detected) if n_detected else 0.0,
        **_metric_stats(localized),
        "unlocalized_sample_ids": [_sample_id(sample) for sample, _ in unlocalized],
    }


def _paired_breakdown(
    samples: Sequence[Dict[str, Any]],
    per_sample: Sequence[Dict[str, Any]],
    baseline: str,
) -> Dict[str, Any]:
    common = [
        (sample, record)
        for sample, record in zip(samples, per_sample)
        if record["methods"][baseline]["localized"]
        and record["methods"]["B1_direction_b"]["localized"]
    ]
    b0_rows = [record["methods"][baseline] for _, record in common]
    b1_rows = [record["methods"]["B1_direction_b"] for _, record in common]

    b0_stats = _metric_stats(b0_rows)
    b1_stats = _metric_stats(b1_rows)
    n_common = len(common)

    b0_errors = np.asarray([row["err_3d_m"] for row in b0_rows], dtype=np.float64)
    b1_errors = np.asarray([row["err_3d_m"] for row in b1_rows], dtype=np.float64)
    differences = b1_errors - b0_errors

    mae_diff = b1_stats["mae_m"] - b0_stats["mae_m"] if n_common else None
    mae_reduction = b0_stats["mae_m"] - b1_stats["mae_m"] if n_common else None
    if n_common and b0_stats["mae_m"] != 0.0:
        mae_reduction_pct = float(100.0 * mae_reduction / b0_stats["mae_m"])
    elif n_common:
        mae_reduction_pct = 0.0
    else:
        mae_reduction_pct = None

    return {
        "n_common": int(n_common),
        "common_sample_ids_count": int(n_common),
        baseline: b0_stats,
        "B1_direction_b": b1_stats,
        "delta_B1_minus_B0": {
            "mae_diff_m": mae_diff,
            "mae_reduction_m": mae_reduction,
            "mae_reduction_pct": mae_reduction_pct,
            "median_reduction_m": (
                b0_stats["median_m"] - b1_stats["median_m"] if n_common else None
            ),
            "p95_reduction_m": b0_stats["p95_m"] - b1_stats["p95_m"] if n_common else None,
            "n_b1_better": int(np.sum(differences < -EQUAL_TOL_M)),
            "n_b1_equal": int(np.sum(np.abs(differences) <= EQUAL_TOL_M)),
            "n_b1_worse": int(np.sum(differences > EQUAL_TOL_M)),
        },
    }


def _surface_audit(
    samples: Sequence[Dict[str, Any]],
    per_sample: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    detected_pairs = [
        (sample, record)
        for sample, record in zip(samples, per_sample)
        if _detected(sample)
    ]
    counts = Counter()
    source_counts: Counter = Counter()
    z_errors: List[float] = []

    for sample, record in detected_pairs:
        result = record["methods"]["B1_direction_b"]
        predicted_elevated = result.get("source", "floor_geom") != "floor_geom"
        truth_elevated = sample["surface_group"] == "elevated"

        if truth_elevated and predicted_elevated:
            counts["elevated_as_elevated"] += 1
            source_counts[result["source"]] += 1
        elif truth_elevated:
            counts["elevated_as_floor"] += 1
        elif predicted_elevated:
            counts["floor_as_elevated"] += 1
        else:
            counts["floor_as_floor"] += 1

        if truth_elevated and result["localized"]:
            gt_z = float(sample["fire_xyz_world"][2])
            z_errors.append(abs(float(result["z_elev_pred_m"]) - gt_z))

    n_detected = len(detected_pairs)
    correct = counts["floor_as_floor"] + counts["elevated_as_elevated"]

    return {
        "n_detected": int(n_detected),
        "floor_as_floor": int(counts["floor_as_floor"]),
        "floor_as_elevated": int(counts["floor_as_elevated"]),
        "elevated_as_elevated": int(counts["elevated_as_elevated"]),
        "elevated_as_floor": int(counts["elevated_as_floor"]),
        "accuracy_pct": float(100.0 * correct / n_detected) if n_detected else 0.0,
        "elevated_pred_elev_source_counts": dict(sorted(source_counts.items())),
        "z_elev_mae_m": float(np.mean(z_errors)) if z_errors else None,
        "z_elev_median_m": float(np.median(z_errors)) if z_errors else None,
    }


def _fmt(value: Optional[float], digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _localize_sample(
    sample: Dict[str, Any],
    frame_bgr: np.ndarray,
    lifting_head: CCTVDirectLiftingHead,
) -> Dict[str, Dict[str, Any]]:
    prediction = sample["prediction"]
    kx = prediction["kx"]
    ky = prediction["ky"]
    box_xyxy = prediction["box_xyxy"]
    image_size = tuple(sample["image_size"])

    cam = sample["camera"]
    K = np.asarray(cam["K"], float)
    n_cam = np.asarray(cam["n_cam"], float)
    height_m = float(cam["height_m"])

    localizers = {
        "B0_floor_baseline": CCTVGroundPlaneLocalizer(
            height_m=height_m,
            K=K,
            n_cam=n_cam,
            lifting_head=None,
            min_grazing_cos=0.05,
        ),
        "B0_floor_uncapped": CCTVGroundPlaneLocalizer(
            height_m=height_m,
            K=K,
            n_cam=n_cam,
            lifting_head=None,
            min_grazing_cos=1e-4,
        ),
        "B1_direction_b": CCTVGroundPlaneLocalizer(
            height_m=height_m,
            K=K,
            n_cam=n_cam,
            lifting_head=lifting_head,
            plane_rel_sigma=1.4,
            min_grazing_cos=0.05,
        ),
    }

    locations = {
        "B0_floor_baseline": localizers["B0_floor_baseline"].localize(
            kx, ky, use_temporal_filter=False
        ),
        "B0_floor_uncapped": localizers["B0_floor_uncapped"].localize(
            kx, ky, use_temporal_filter=False
        ),
        "B1_direction_b": localizers["B1_direction_b"].localize(
            kx,
            ky,
            box_xyxy=box_xyxy,
            image_size=image_size,
            frame_bgr=frame_bgr,
            use_temporal_filter=False,
        ),
    }

    R = np.asarray(cam["R_world_to_camera"], float)
    C = np.asarray(cam["camera_position"], float)
    gt_xyz_cam = np.asarray(sample["fire_xyz_cam_gt"], float)
    gt_xyz_world = np.asarray(sample["fire_xyz_world"], float)

    results: Dict[str, Dict[str, Any]] = {}
    for method in METHODS:
        loc = locations[method]
        if loc is None:
            results[method] = {"localized": False, "fail_reason": "geom_unlocalized"}
            continue

        pred_xyz_cam = np.asarray(loc.xyz_cam, float)
        pred_xyz_world = C + R.T @ pred_xyz_cam
        err_3d_m = float(np.linalg.norm(pred_xyz_cam - gt_xyz_cam))
        err_world_m = float(np.linalg.norm(pred_xyz_world - gt_xyz_world))
        if abs(err_3d_m - err_world_m) >= 1e-6:
            raise AssertionError(
                f"{_sample_id(sample)} {method}: camera/world errors differ "
                f"({err_3d_m} vs {err_world_m})"
            )

        dx_m, dy_m, dz_m = [float(v) for v in (pred_xyz_world - gt_xyz_world)]
        values = np.concatenate(
            (pred_xyz_cam, pred_xyz_world, np.asarray([err_3d_m, dx_m, dy_m, dz_m]))
        )
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{_sample_id(sample)} {method}: non-finite localization")

        results[method] = {
            "localized": True,
            "err_3d_m": err_3d_m,
            "dx_m": dx_m,
            "dy_m": dy_m,
            "dz_m": dz_m,
            "pred_xyz_cam": [float(v) for v in pred_xyz_cam],
            "pred_xyz_world": [float(v) for v in pred_xyz_world],
            "source": str(loc.source),
            "elev_prob": float(loc.elev_prob),
            "z_elev_pred_m": float(loc.z_elev_m),
        }

    return results


def _print_main_table(output: Dict[str, Any]) -> None:
    print("Direction B W2 Main Table")
    print("=" * 96)
    print("Paired comparisons use only samples localized by both methods.")
    print(
        f"{'group':<10} {'comparison':<25} {'N':>4} {'B0 MAE':>10} "
        f"{'B1 MAE':>10} {'reduction':>11} {'reduction %':>12}"
    )
    print("-" * 96)

    paired_sections = (
        ("B0 vs B1", "paired_common_B0_vs_B1", "B0_floor_baseline"),
        ("B0 uncapped vs B1", "paired_common_B0_uncapped_vs_B1", "B0_floor_uncapped"),
    )
    for label, section, baseline in paired_sections:
        for group in GROUPS:
            row = output[section][group]
            delta = row["delta_B1_minus_B0"]
            print(
                f"{group:<10} {label:<25} {row['n_common']:>4} "
                f"{_fmt(row[baseline]['mae_m']):>10} "
                f"{_fmt(row['B1_direction_b']['mae_m']):>10} "
                f"{_fmt(delta['mae_reduction_m']):>11} "
                f"{_fmt(delta['mae_reduction_pct'], 2):>12}"
            )
        print("-" * 96)

    print("\nFull-92 unlocalized counts")
    print(f"{'method':<24} {'localized':>10} {'detector':>10} {'geometry':>10} {'total':>10}")
    for method in METHODS:
        row = output["full_92_breakdown"]["all"][method]
        print(
            f"{method:<24} {row['n_localized']:>10} "
            f"{row['n_unlocalized_detector_miss']:>10} "
            f"{row['n_unlocalized_geom']:>10} {row['n_unlocalized_total']:>10}"
        )

    audit = output["surface_classification_audit"]
    print(
        "\nSurface classification: "
        f"accuracy={audit['accuracy_pct']:.2f}% "
        f"(floor->floor={audit['floor_as_floor']}, "
        f"floor->elevated={audit['floor_as_elevated']}, "
        f"elevated->elevated={audit['elevated_as_elevated']}, "
        f"elevated->floor={audit['elevated_as_floor']})"
    )
    print(
        f"Elevated z prediction: MAE={_fmt(audit['z_elev_mae_m'])} m, "
        f"median={_fmt(audit['z_elev_median_m'])} m"
    )

    print("\nDirect answers")
    for baseline in ("B0_floor_baseline", "B0_floor_uncapped"):
        row = output["questions_answered"]["q1_elevated"][baseline]
        print(
            f"Q1 elevated {baseline}: N_common={row['n_common']}, "
            f"MAE reduction={_fmt(row['mae_reduction_m'])} m "
            f"({_fmt(row['mae_reduction_pct'], 2)}%), "
            f"median reduction={_fmt(row['median_reduction_m'])} m"
        )

    q2 = output["questions_answered"]["q2_floor"]
    print(
        f"Q2 floor: N_common={q2['n_floor_common']}, "
        f"B1-B0 MAE={_fmt(q2['mae_diff_m'])} m, "
        f"B1-B0 median={_fmt(q2['median_diff_m'])} m, "
        f"better/equal/worse={q2['n_b1_better']}/{q2['n_b1_equal']}/"
        f"{q2['n_b1_worse']}, preserved={q2['preserved_floor_accuracy']}"
    )


def main() -> None:
    with FROZEN_W1_JSON.open("r", encoding="utf-8") as handle:
        frozen = json.load(handle)

    samples = frozen["samples"]
    if len(samples) != 92:
        raise AssertionError(f"Expected 92 frozen samples, found {len(samples)}")
    n_floor = sum(sample["surface_group"] == "floor" for sample in samples)
    n_elevated = sum(sample["surface_group"] == "elevated" for sample in samples)
    if n_floor != 64 or n_elevated != 28:
        raise AssertionError(
            f"Expected 64 floor / 28 elevated samples, found {n_floor} / {n_elevated}"
        )

    lifting_head = CCTVDirectLiftingHead(DEFAULT_LIFTING_WEIGHTS)
    per_sample: List[Dict[str, Any]] = []

    for sample in samples:
        frame_bgr = cv2.imread(str(DS_V3 / sample["image_path"]))
        if frame_bgr is None:
            raise AssertionError(f"Failed to read image: {DS_V3 / sample['image_path']}")

        if not sample["detected"] or sample["prediction"] is None:
            methods = {
                method: {"localized": False, "fail_reason": "detector_miss"}
                for method in METHODS
            }
        else:
            methods = _localize_sample(sample, frame_bgr, lifting_head)

        per_sample.append(
            {
                "sample_id": _sample_id(sample),
                "surface": sample["surface_group"],
                "detected": _detected(sample),
                "methods": methods,
            }
        )

    grouped_samples = {group: _group_samples(samples, group) for group in GROUPS}
    grouped_records = {
        group: [
            record
            for sample, record in zip(samples, per_sample)
            if group == "all" or sample["surface_group"] == group
        ]
        for group in GROUPS
    }

    full_breakdown = {
        group: {
            method: _full_breakdown(grouped_samples[group], grouped_records[group], method)
            for method in METHODS
        }
        for group in GROUPS
    }
    paired_b0 = {
        group: _paired_breakdown(
            grouped_samples[group], grouped_records[group], "B0_floor_baseline"
        )
        for group in GROUPS
    }
    paired_uncapped = {
        group: _paired_breakdown(
            grouped_samples[group], grouped_records[group], "B0_floor_uncapped"
        )
        for group in GROUPS
    }

    q1_elevated: Dict[str, Any] = {}
    for baseline, paired in (
        ("B0_floor_baseline", paired_b0["elevated"]),
        ("B0_floor_uncapped", paired_uncapped["elevated"]),
    ):
        delta = paired["delta_B1_minus_B0"]
        q1_elevated[baseline] = {
            "n_detected": int(sum(_detected(sample) for sample in grouped_samples["elevated"])),
            "n_common": paired["n_common"],
            "mae_reduction_m": delta["mae_reduction_m"],
            "mae_reduction_pct": delta["mae_reduction_pct"],
            "median_reduction_m": delta["median_reduction_m"],
        }

    floor_pair = paired_b0["floor"]
    floor_delta = floor_pair["delta_B1_minus_B0"]
    floor_b0 = floor_pair["B0_floor_baseline"]
    floor_b1 = floor_pair["B1_direction_b"]
    q2_floor = {
        "mae_diff_m": floor_delta["mae_diff_m"],
        "median_diff_m": floor_b1["median_m"] - floor_b0["median_m"],
        "n_floor_common": floor_pair["n_common"],
        "n_b1_worse": floor_delta["n_b1_worse"],
        "n_b1_equal": floor_delta["n_b1_equal"],
        "n_b1_better": floor_delta["n_b1_better"],
        "preserved_floor_accuracy": bool(
            floor_delta["mae_diff_m"] is not None and floor_delta["mae_diff_m"] <= 0.0
        ),
    }

    output = {
        "task": "Direction B / W2",
        "frozen_input": str(FROZEN_W1_JSON),
        "methods": list(METHODS),
        "full_92_breakdown": full_breakdown,
        "paired_common_B0_vs_B1": paired_b0,
        "paired_common_B0_uncapped_vs_B1": paired_uncapped,
        "surface_classification_audit": _surface_audit(samples, per_sample),
        "questions_answered": {
            "q1_elevated": q1_elevated,
            "q2_floor": q2_floor,
        },
        "per_sample": per_sample,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, ensure_ascii=False, allow_nan=False)

    _print_main_table(output)
    print(f"\nSaved: {OUT_JSON}")


if __name__ == "__main__":
    main()
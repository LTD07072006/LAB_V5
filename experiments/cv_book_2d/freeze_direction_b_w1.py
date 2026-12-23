"""
Direction B / Task W1: Freeze Unified Ground Truth and Fixed Layer-1 2D Predictions
====================================================================================
Runs the fixed V6-Soup (a=0.50) M3 Layer-1 detector exactly once on:

  * synthetic_fire_3d_v3/test.jsonl — all 92 visible-fire frames
  * Gold-93 — all real-fire benchmark images

The resulting ground truth, detections, 2D errors, and aggregate statistics are
written to experiments/cv_book_2d/output/direction_b_frozen_2d.json.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

ROOT = Path(r"d:\LAB\FireGrounder-V3")
DS_V3 = Path(r"D:\LAB\SAM_Experiment\working\synthetic_fire_3d_v3")
SOUP_A50 = ROOT / "experiments/cv_book_2d/output/mixed_int8_models/v6_soup_a50_M3_StemAndHeadFP32.onnx"
OUT_JSON = ROOT / "experiments/cv_book_2d/output/direction_b_frozen_2d.json"
sys.path.insert(0, str(ROOT / "experiments" / "cv_book_2d"))
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))

from benchmark_v6_gold93 import load_benchmark_data
from cctv_4layer_pipeline import CameraCalibrationProfile, FireCCTV4LayerPipeline


CONF_THR = 0.50
N_VISIBLE_EXPECTED = 92
N_FLOOR_EXPECTED = 64
N_ELEVATED_EXPECTED = 28


def _as_float_list(values: Sequence[Any]) -> List[float]:
    """Convert a numeric sequence to a finite JSON-ready float list."""
    out = [float(v) for v in values]
    if not all(math.isfinite(v) for v in out):
        raise ValueError(f"Non-finite numeric value encountered: {out}")
    return out


def _as_float_matrix(values: Sequence[Sequence[Any]]) -> List[List[float]]:
    """Convert a nested numeric sequence to a finite JSON-ready float matrix."""
    return [_as_float_list(row) for row in values]


def _bbox_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute IoU for two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union_area = area_a + area_b - inter_area

    if union_area <= 0.0:
        return 0.0
    return float(inter_area / union_area)


def _mean(values: Sequence[float]) -> Optional[float]:
    """Return the finite arithmetic mean, or None for an empty sequence."""
    if not values:
        return None
    result = float(np.mean(np.asarray(values, dtype=np.float64)))
    if not math.isfinite(result):
        raise ValueError("Non-finite mean encountered")
    return result


def _median(values: Sequence[float]) -> Optional[float]:
    """Return the finite median, or None for an empty sequence."""
    if not values:
        return None
    result = float(np.median(np.asarray(values, dtype=np.float64)))
    if not math.isfinite(result):
        raise ValueError("Non-finite median encountered")
    return result


def _p95(values: Sequence[float]) -> Optional[float]:
    """Return the finite 95th percentile, or None for an empty sequence."""
    if not values:
        return None
    result = float(np.percentile(np.asarray(values, dtype=np.float64), 95.0))
    if not math.isfinite(result):
        raise ValueError("Non-finite percentile encountered")
    return result


def _coverage_pct(n_detected: int, n_total: int) -> float:
    """Return detection coverage as a percentage."""
    if n_total <= 0:
        return 0.0
    return float(100.0 * n_detected / n_total)


def _summarize_v3_group(samples: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate frozen v3/test Layer-1 metrics for one surface group."""
    detected_samples = [s for s in samples if s["detected"]]
    predictions = [s["prediction"] for s in detected_samples]

    err_2d = [float(p["err_2d_px"]) for p in predictions]
    dx_abs = [abs(float(p["dx_px"])) for p in predictions]
    dy_abs = [abs(float(p["dy_px"])) for p in predictions]
    bbox_iou = [float(p["bbox_iou"]) for p in predictions]
    conf = [float(p["conf"]) for p in predictions]

    n_visible = len(samples)
    n_detected = len(detected_samples)

    return {
        "n_visible": int(n_visible),
        "n_detected": int(n_detected),
        "n_missed": int(n_visible - n_detected),
        "coverage_pct": _coverage_pct(n_detected, n_visible),
        "kpt_mae_px": _mean(err_2d),
        "kpt_median_px": _median(err_2d),
        "kpt_p95_px": _p95(err_2d),
        "dx_mae_px": _mean(dx_abs),
        "dy_mae_px": _mean(dy_abs),
        "mean_bbox_iou": _mean(bbox_iou),
        "mean_conf": _mean(conf),
    }


def _load_v3_rows() -> List[Dict[str, Any]]:
    """Load, visibility-filter, validate, and deterministically sort v3/test rows."""
    test_jsonl = DS_V3 / "test.jsonl"
    if not test_jsonl.exists():
        raise FileNotFoundError(f"Missing v3/test manifest: {test_jsonl}")

    rows: List[Dict[str, Any]] = []
    with test_jsonl.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {test_jsonl}:{line_number}") from exc
            rows.append(row)

    visible_rows = [row for row in rows if bool(row.get("fire_visible", 0))]
    visible_rows.sort(key=lambda row: (row["scene_id"], int(row["frame_index"])))

    sample_ids = [row["sample_id"] for row in visible_rows]
    n_floor = sum(1 for row in visible_rows if row["fire_surface"] == "floor")
    n_elevated = sum(1 for row in visible_rows if row["fire_surface"] != "floor")

    assert len(visible_rows) == N_VISIBLE_EXPECTED, (
        f"Expected {N_VISIBLE_EXPECTED} visible rows, found {len(visible_rows)}"
    )
    assert len(set(sample_ids)) == len(sample_ids), "Visible sample_id values are not unique"
    assert n_floor == N_FLOOR_EXPECTED, f"Expected {N_FLOOR_EXPECTED} floor rows, found {n_floor}"
    assert n_elevated == N_ELEVATED_EXPECTED, (
        f"Expected {N_ELEVATED_EXPECTED} elevated rows, found {n_elevated}"
    )

    return visible_rows


def _freeze_v3_test(pipe: FireCCTV4LayerPipeline) -> Dict[str, Any]:
    """Freeze ground truth and fixed Layer-1 predictions for all visible v3/test frames."""
    visible_rows = _load_v3_rows()
    samples: List[Dict[str, Any]] = []

    print(f"\n[v3/test] Processing {len(visible_rows)} visible frames", flush=True)

    for row_index, row in enumerate(visible_rows, start=1):
        image_path = DS_V3 / row["image_path"]
        img = cv2.imread(str(image_path))
        assert img is not None, f"Failed to read image: {image_path}"

        K = np.asarray(row["camera"]["K"], dtype=np.float64)
        R = np.asarray(row["camera"]["R_world_to_camera"], dtype=np.float64)
        C = np.asarray(row["camera"]["camera_position"], dtype=np.float64)
        fire_xyz_world = np.asarray(row["fire_xyz_world"], dtype=np.float64)
        gt_2d_px = np.asarray(row["p_fire_pixel"], dtype=np.float64)
        gt_bbox_xyxy = _as_float_list(row["bbox_xyxy"])

        n_cam = R[:, 2] / np.linalg.norm(R[:, 2])
        height_m = float(C[2])
        fire_xyz_cam_gt = R @ (fire_xyz_world - C)

        proj = K @ fire_xyz_cam_gt
        proj_gt = [float(proj[0] / proj[2]), float(proj[1] / proj[2])]
        assert np.linalg.norm(np.array(proj_gt) - gt_2d_px) < 1e-2, (
            f"Projection mismatch for sample_id={row['sample_id']}: "
            f"projected={proj_gt}, stored={gt_2d_px.tolist()}"
        )

        dets = pipe.detect_layer1(img, conf_thr=CONF_THR)
        best = max(dets, key=lambda d: d.conf) if dets else None

        if best is not None:
            dx_px = float(best.kx) - float(row["p_fire_pixel"][0])
            dy_px = float(best.ky) - float(row["p_fire_pixel"][1])
            err_2d_px = float(math.hypot(dx_px, dy_px))
            bbox_iou = _bbox_iou(best.box_xyxy, row["bbox_xyxy"])

            prediction: Optional[Dict[str, Any]] = {
                "box_xyxy": _as_float_list(best.box_xyxy),
                "conf": float(best.conf),
                "kx": float(best.kx),
                "ky": float(best.ky),
                "kpt_vis": float(best.kpt_vis),
                "dx_px": dx_px,
                "dy_px": dy_px,
                "err_2d_px": err_2d_px,
                "bbox_iou": bbox_iou,
            }

            numeric_prediction_values = [
                prediction["conf"],
                prediction["kx"],
                prediction["ky"],
                prediction["kpt_vis"],
                prediction["dx_px"],
                prediction["dy_px"],
                prediction["err_2d_px"],
                prediction["bbox_iou"],
            ]
            assert all(math.isfinite(float(v)) for v in numeric_prediction_values), (
                f"Non-finite prediction for sample_id={row['sample_id']}"
            )
        else:
            prediction = None

        surface_group = "floor" if row["fire_surface"] == "floor" else "elevated"
        samples.append(
            {
                "sample_id": row["sample_id"],
                "scene_id": row["scene_id"],
                "frame_index": int(row["frame_index"]),
                "image_path": row["image_path"],
                "image_size": [int(img.shape[1]), int(img.shape[0])],
                "fire_surface": row["fire_surface"],
                "surface_group": surface_group,
                "z_elev_gt_m": float(row["fire_xyz_world"][2]),
                "camera": {
                    "K": _as_float_matrix(K),
                    "R_world_to_camera": _as_float_matrix(R),
                    "camera_position": _as_float_list(C),
                    "n_cam": _as_float_list(n_cam),
                    "height_m": height_m,
                },
                "fire_xyz_world": _as_float_list(fire_xyz_world),
                "fire_xyz_cam_gt": _as_float_list(fire_xyz_cam_gt),
                "gt_2d_px": _as_float_list(row["p_fire_pixel"]),
                "gt_bbox_xyxy": gt_bbox_xyxy,
                "detected": best is not None,
                "n_detections": int(len(dets)),
                "prediction": prediction,
            }
        )

        if row_index % 10 == 0 or row_index == len(visible_rows):
            print(f"  [{row_index:3d}/{len(visible_rows)}] frozen", flush=True)

    floor_samples = [sample for sample in samples if sample["surface_group"] == "floor"]
    elevated_samples = [sample for sample in samples if sample["surface_group"] == "elevated"]

    summary = {
        "all": _summarize_v3_group(samples),
        "floor": _summarize_v3_group(floor_samples),
        "elevated": _summarize_v3_group(elevated_samples),
    }
    missed_sample_ids = [sample["sample_id"] for sample in samples if not sample["detected"]]

    return {
        "summary": summary,
        "missed_sample_ids": missed_sample_ids,
        "samples": samples,
    }


def _freeze_gold93(pipe: FireCCTV4LayerPipeline) -> Dict[str, Any]:
    """Freeze fixed Layer-1 predictions and 2D errors for the real Gold-93 benchmark."""
    gold_recs, _ = load_benchmark_data()
    fallback_image_dir = ROOT / "datasets/dataset_fire_pose_run4/test/images"

    samples: List[Dict[str, Any]] = []
    err_2d_values: List[float] = []
    missed_filenames: List[str] = []

    print(f"\n[Gold-93] Processing {len(gold_recs)} real-fire images", flush=True)

    for record_index, rec in enumerate(gold_recs, start=1):
        image_path = Path(rec["image_path"])
        if not image_path.exists():
            image_path = fallback_image_dir / rec["filename"]

        img = cv2.imread(str(image_path))
        assert img is not None, f"Failed to read Gold-93 image: {image_path}"

        gt_2d_px = _as_float_list(rec["fire_base_px"])
        dets = pipe.detect_layer1(img, conf_thr=CONF_THR)
        best = max(dets, key=lambda d: d.conf) if dets else None

        if best is not None:
            kx = float(best.kx)
            ky = float(best.ky)
            conf = float(best.conf)
            err_2d_px = float(math.hypot(kx - gt_2d_px[0], ky - gt_2d_px[1]))
            assert all(math.isfinite(v) for v in (kx, ky, conf, err_2d_px)), (
                f"Non-finite Gold-93 prediction for filename={rec['filename']}"
            )
            err_2d_values.append(err_2d_px)
            detected = True
        else:
            kx = None
            ky = None
            conf = None
            err_2d_px = None
            detected = False
            missed_filenames.append(rec["filename"])

        samples.append(
            {
                "filename": rec["filename"],
                "detected": detected,
                "conf": conf,
                "kx": kx,
                "ky": ky,
                "gt_2d_px": gt_2d_px,
                "err_2d_px": err_2d_px,
            }
        )

        if record_index % 10 == 0 or record_index == len(gold_recs):
            print(f"  [{record_index:3d}/{len(gold_recs)}] frozen", flush=True)

    n_total = len(samples)
    n_detected = sum(1 for sample in samples if sample["detected"])

    return {
        "n_total": int(n_total),
        "n_detected": int(n_detected),
        "n_missed": int(n_total - n_detected),
        "coverage_pct": _coverage_pct(n_detected, n_total),
        "kpt_mae_px": _mean(err_2d_values),
        "kpt_median_px": _median(err_2d_values),
        "kpt_p95_px": _p95(err_2d_values),
        "missed_filenames": missed_filenames,
        "samples": samples,
    }


def _fmt(value: Optional[float], decimals: int = 3) -> str:
    """Format an optional metric for console output."""
    if value is None:
        return "n/a"
    return f"{float(value):.{decimals}f}"


def _print_summary(
    v3_summary: Dict[str, Dict[str, Any]],
    missed_sample_ids: Sequence[Any],
    gold_summary: Dict[str, Any],
) -> None:
    """Print a compact summary of frozen v3/test and Gold-93 Layer-1 results."""
    print("\n" + "=" * 112)
    print("DIRECTION B / TASK W1 — FROZEN LAYER-1 2D RESULTS")
    print("=" * 112)
    print(
        f"{'v3/test subset':<14}"
        f"{'visible':>9}"
        f"{'detected':>10}"
        f"{'missed':>8}"
        f"{'coverage%':>11}"
        f"{'MAE px':>11}"
        f"{'median px':>11}"
        f"{'p95 px':>10}"
        f"{'|dx| px':>10}"
        f"{'|dy| px':>10}"
        f"{'IoU':>9}"
        f"{'conf':>9}"
    )
    print("-" * 112)

    for group_name in ("all", "floor", "elevated"):
        stats = v3_summary[group_name]
        print(
            f"{group_name:<14}"
            f"{stats['n_visible']:>9d}"
            f"{stats['n_detected']:>10d}"
            f"{stats['n_missed']:>8d}"
            f"{stats['coverage_pct']:>11.2f}"
            f"{_fmt(stats['kpt_mae_px']):>11}"
            f"{_fmt(stats['kpt_median_px']):>11}"
            f"{_fmt(stats['kpt_p95_px']):>10}"
            f"{_fmt(stats['dx_mae_px']):>10}"
            f"{_fmt(stats['dy_mae_px']):>10}"
            f"{_fmt(stats['mean_bbox_iou']):>9}"
            f"{_fmt(stats['mean_conf']):>9}"
        )

    print("-" * 112)
    print(f"missed_sample_ids: {list(missed_sample_ids)}")

    print("\nGold-93 fixed Layer-1 2D statistics")
    print("-" * 112)
    print(
        f"total={gold_summary['n_total']}  "
        f"detected={gold_summary['n_detected']}  "
        f"missed={gold_summary['n_missed']}  "
        f"coverage={gold_summary['coverage_pct']:.2f}%  "
        f"MAE={_fmt(gold_summary['kpt_mae_px'])} px  "
        f"median={_fmt(gold_summary['kpt_median_px'])} px  "
        f"p95={_fmt(gold_summary['kpt_p95_px'])} px"
    )
    print(f"missed_filenames: {gold_summary['missed_filenames']}")
    print("=" * 112)


def main() -> None:
    """Run the single fixed detector on v3/test and Gold-93, then save frozen JSON."""
    if not SOUP_A50.exists():
        raise FileNotFoundError(f"Missing fixed detector ONNX: {SOUP_A50}")

    print("=" * 80)
    print("DIRECTION B / TASK W1: FREEZE GROUND TRUTH + FIXED LAYER-1 2D PREDICTIONS")
    print("=" * 80)
    print(f"Detector: {SOUP_A50}")
    print(f"Confidence threshold: {CONF_THR:.2f}")

    cam_dummy = CameraCalibrationProfile.from_fov(640, 640, 65.0, 2.8, 20.0)
    pipe = FireCCTV4LayerPipeline(
        SOUP_A50,
        cam_dummy,
        lifting_weights=None,
        conf_thr=CONF_THR,
        num_threads=4,
    )

    v3_result = _freeze_v3_test(pipe)
    gold_summary = _freeze_gold93(pipe)

    payload: Dict[str, Any] = {
        "detector_onnx": str(SOUP_A50),
        "conf_thr": float(CONF_THR),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "summary_2d_v3_test": v3_result["summary"],
        "missed_sample_ids": v3_result["missed_sample_ids"],
        "samples": v3_result["samples"],
        "summary_2d_gold93": gold_summary,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    OUT_JSON.write_text(serialized + "\n", encoding="utf-8")

    _print_summary(
        v3_summary=v3_result["summary"],
        missed_sample_ids=v3_result["missed_sample_ids"],
        gold_summary=gold_summary,
    )
    print(f"\nSaved frozen Direction-B W1 results to: {OUT_JSON}")


if __name__ == "__main__":
    main()
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

depth3d_path = str(ROOT / "models" / "Depth3D_Localizer")
if depth3d_path not in sys.path:
    sys.path.insert(0, depth3d_path)

from models.Depth3D_Localizer.cctv_geometry_3d import (  # noqa: E402
    CCTVDirectLiftingHead,
    CCTVGroundPlaneLocalizer,
    DEFAULT_LIFTING_WEIGHTS,
)

HERE = Path(__file__).resolve().parent
FROZEN_W1_JSON = HERE / "output" / "direction_b_frozen_2d.json"
OUT_JSON = HERE / "output" / "direction_b_error_attribution.json"
OUT_FIG = HERE / "output" / "direction_b_top_errors.png"

_DS_V3_ENV = os.environ.get("FIREGROUNDER_DS_V3")
DS_V3 = (
    Path(_DS_V3_ENV).expanduser()
    if _DS_V3_ENV
    else Path(r"D:\LAB\SAM_Experiment\working\synthetic_fire_3d_v3")
)

MODES: Tuple[str, ...] = (
    "B0_floor_baseline",
    "B0_floor_uncapped",
    "B1_direction_b",
    "B2_oracle_surface",
    "B3_oracle_z_plane",
    "B3_oracle_z_fused",
    "B4_oracle_2d_and_z",
)

SUBSETS: Tuple[str, ...] = (
    "floor",
    "elevated",
    "all",
    "elevated_plane_regime",
    "elevated_near_horizon",
)

ELEVATED_FUSION_BLEND_DIRECT_THRESHOLD = 0.08
ELEVATED_FUSION_PLANE_REL_SIGMA = 1.4


def _resolve_image_path(image_path: Any) -> Path:
    raw_text = str(image_path).strip()
    if not raw_text:
        raise FileNotFoundError("Empty image_path")

    normalized = raw_text.replace("\\", "/")
    raw = Path(normalized)

    candidates: List[Path] = []
    if raw.is_absolute():
        candidates.append(raw)

    dataset_candidates = [
        DS_V3,
        ROOT / "datasets" / "DS_V3",
        ROOT / "data" / "DS_V3",
        ROOT / "dataset" / "DS_V3",
        ROOT / "DS_V3",
    ]
    for dataset_root in dataset_candidates:
        candidates.append(dataset_root / raw)
        candidates.append(dataset_root / "images" / raw.name)

    candidates.extend(
        [
            ROOT / raw,
            HERE / raw,
            HERE / "output" / raw,
            FROZEN_W1_JSON.parent / raw,
        ]
    )

    seen = set()
    for candidate in candidates:
        candidate = Path(candidate)
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(
        f"Could not resolve image_path={raw_text!r}; tried: "
        + ", ".join(str(path) for path in candidates)
    )


def _read_image(image_path: Any) -> np.ndarray:
    path = _resolve_image_path(image_path)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cv2.imread failed for {path}")
    return image


def _world_from_cam(
    xyz_cam: np.ndarray,
    R_world_to_camera: np.ndarray,
    camera_position: np.ndarray,
) -> np.ndarray:
    return camera_position + R_world_to_camera.T @ xyz_cam


def _metric(
    xyz_cam: Optional[np.ndarray],
    R_world_to_camera: np.ndarray,
    camera_position: np.ndarray,
    gt_xyz_cam: np.ndarray,
    gt_xyz_world: np.ndarray,
    source: Optional[str],
    fail_reason: str = "geom_unlocalized",
) -> Dict[str, Any]:
    if xyz_cam is None:
        return {
            "localized": False,
            "source": source,
            "fail_reason": fail_reason,
        }

    pred_xyz_cam = np.asarray(xyz_cam, dtype=np.float64).reshape(3)
    pred_xyz_world = _world_from_cam(
        pred_xyz_cam,
        R_world_to_camera,
        camera_position,
    )

    err_3d_m = float(np.linalg.norm(pred_xyz_cam - gt_xyz_cam))
    err_world_m = float(np.linalg.norm(pred_xyz_world - gt_xyz_world))
    if abs(err_3d_m - err_world_m) >= 1e-6:
        raise AssertionError(
            "Camera/world localization errors differ: "
            f"{err_3d_m} vs {err_world_m}"
        )

    dx_m, dy_m, dz_m = [
        float(value) for value in (pred_xyz_world - gt_xyz_world)
    ]
    values = np.concatenate(
        (
            pred_xyz_cam,
            pred_xyz_world,
            np.asarray([err_3d_m, dx_m, dy_m, dz_m], dtype=np.float64),
        )
    )
    if not np.all(np.isfinite(values)):
        raise ValueError("Non-finite localization result")

    return {
        "localized": True,
        "err_3d_m": err_3d_m,
        "err_world_m": err_world_m,
        "dx_m": dx_m,
        "dy_m": dy_m,
        "dz_m": dz_m,
        "pred_xyz_cam": [float(value) for value in pred_xyz_cam],
        "pred_xyz_world": [float(value) for value in pred_xyz_world],
        "source": source,
    }


def _elevated_fusion_xyz(
    height_m: float,
    n_cam: np.ndarray,
    K: np.ndarray,
    kx: float,
    ky: float,
    z_pred: float,
    z_direct: float,
) -> Tuple[Optional[np.ndarray], str]:
    ray = np.linalg.solve(
        np.asarray(K, dtype=np.float64),
        np.asarray([float(kx), float(ky), 1.0], dtype=np.float64),
    )
    denom = float(np.dot(np.asarray(n_cam, dtype=np.float64), ray))

    z_elev = float(
        np.clip(
            float(z_pred),
            0.2,
            max(0.3, float(height_m) - 0.35),
        )
    )
    effective_height = float(height_m) - z_elev

    if (
        denom < -ELEVATED_FUSION_BLEND_DIRECT_THRESHOLD
        and effective_height > 0.35
    ):
        z_plane = -effective_height / denom
        if 0.5 <= z_plane <= 30.0 and abs(z_plane - float(z_direct)) < 4.0:
            dz = abs(denom) * float(z_direct)
            relative_sigma = ELEVATED_FUSION_PLANE_REL_SIGMA
            var_plane_rel = (relative_sigma * relative_sigma) / max(
                dz * dz,
                1e-6,
            )
            weight_plane = 1.0 / (1.0 + var_plane_rel)
            z_use = (
                weight_plane * z_plane
                + (1.0 - weight_plane) * float(z_direct)
            )
            return z_use * ray, "elev_plane_fused"

    return float(z_direct) * ray, "elev_direct_depth"


def _localized_errors(rows: Iterable[Dict[str, Any]], mode: str) -> np.ndarray:
    values = [
        float(row["methods"][mode]["err_3d_m"])
        for row in rows
        if row["methods"][mode].get("localized", False)
    ]
    return np.asarray(values, dtype=np.float64)


def _stats(rows: Sequence[Dict[str, Any]], mode: str) -> Dict[str, Any]:
    errors = _localized_errors(rows, mode)
    n = len(rows)
    n_localized = int(errors.size)
    source_counts = Counter(
        str(row["methods"][mode].get("source"))
        for row in rows
        if row["methods"][mode].get("localized", False)
    )

    if n_localized:
        mean_m: Optional[float] = float(np.mean(errors))
        std_m: Optional[float] = float(np.std(errors))
        median_m: Optional[float] = float(np.median(errors))
        p90_m: Optional[float] = float(np.percentile(errors, 90.0))
        p95_m: Optional[float] = float(np.percentile(errors, 95.0))
        max_m: Optional[float] = float(np.max(errors))
    else:
        mean_m = None
        std_m = None
        median_m = None
        p90_m = None
        p95_m = None
        max_m = None

    return {
        "n": n,
        "n_localized": n_localized,
        "n_unlocalized": int(n - n_localized),
        "coverage_pct": float(100.0 * n_localized / n) if n else None,
        "mean_m": mean_m,
        "std_m": std_m,
        "median_m": median_m,
        "p90_m": p90_m,
        "p95_m": p95_m,
        "max_m": max_m,
        "source_counts": dict(sorted(source_counts.items())),
    }


def _subset(
    records: Sequence[Dict[str, Any]],
    name: str,
) -> List[Dict[str, Any]]:
    if name == "floor":
        return [row for row in records if row["surface_group"] == "floor"]
    if name == "elevated":
        return [row for row in records if row["surface_group"] == "elevated"]
    if name == "all":
        return list(records)
    if name == "elevated_plane_regime":
        return [
            row
            for row in records
            if row["surface_group"] == "elevated"
            and row["methods"]["B1_direction_b"].get("source")
            == "elev_plane_fused"
        ]
    if name == "elevated_near_horizon":
        return [
            row
            for row in records
            if row["surface_group"] == "elevated"
            and row["methods"]["B1_direction_b"].get("source")
            == "elev_direct_depth"
        ]
    raise KeyError(f"Unknown subset: {name}")


def _mean_method_error(
    rows: Sequence[Dict[str, Any]],
    mode: str,
) -> Optional[float]:
    errors = _localized_errors(rows, mode)
    return float(np.mean(errors)) if errors.size else None


def _paired_delta(
    rows: Sequence[Dict[str, Any]],
    later_mode: str,
    earlier_mode: str,
) -> Dict[str, Any]:
    deltas = [
        float(row["methods"][later_mode]["err_3d_m"])
        - float(row["methods"][earlier_mode]["err_3d_m"])
        for row in rows
        if row["methods"][later_mode].get("localized", False)
        and row["methods"][earlier_mode].get("localized", False)
    ]
    values = np.asarray(deltas, dtype=np.float64)
    if values.size == 0:
        return {
            "n": 0,
            "mean_delta_m": None,
            "mean_abs_delta_m": None,
            "median_delta_m": None,
        }
    return {
        "n": int(values.size),
        "mean_delta_m": float(np.mean(values)),
        "mean_abs_delta_m": float(np.mean(np.abs(values))),
        "median_delta_m": float(np.median(values)),
    }


def _attribution_for_rows(
    rows: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    stage_specs = {
        "2d": ("B3_oracle_z_plane", "B4_oracle_2d_and_z"),
        "z_fusion": ("B3_oracle_z_fused", "B3_oracle_z_plane"),
        "z_prediction": ("B2_oracle_surface", "B3_oracle_z_fused"),
        "surface": ("B1_direction_b", "B2_oracle_surface"),
        "total": ("B1_direction_b", "B4_oracle_2d_and_z"),
        "floor_assumption": (
            "B0_floor_baseline",
            "B1_direction_b",
        ),
    }

    result: Dict[str, Any] = {
        "n": len(rows),
        "mean_error_m": {
            mode: _mean_method_error(rows, mode) for mode in MODES
        },
    }
    for stage, (later_mode, earlier_mode) in stage_specs.items():
        delta = _paired_delta(rows, later_mode, earlier_mode)
        result[f"delta_{stage}_m"] = delta["mean_delta_m"]
        result[f"delta_{stage}_abs_m"] = delta["mean_abs_delta_m"]
        result[f"delta_{stage}_median_m"] = delta["median_delta_m"]
        result[f"delta_{stage}_n"] = delta["n"]

    return result


def _per_scene_elevated_xie_table(
    records: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    by_scene: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in records:
        if row["surface_group"] == "elevated":
            by_scene[str(row["scene_id"])].append(row)

    table: List[Dict[str, Any]] = []
    for scene_id in sorted(by_scene):
        rows = by_scene[scene_id]
        err_2d = np.asarray(
            [
                float(row["err_2d_px"])
                for row in rows
                if row["err_2d_px"] is not None
            ],
            dtype=np.float64,
        )
        grazing = np.asarray(
            [float(row["grazing_deg"]) for row in rows],
            dtype=np.float64,
        )
        attribution = _attribution_for_rows(rows)

        fire_surfaces = [
            str(row.get("fire_surface") or "")
            for row in rows
            if row.get("fire_surface")
        ]
        fire_surface = fire_surfaces[0] if fire_surfaces else ""

        z_elev_gt_vals = [
            float(row["z_elev_gt_m"])
            for row in rows
            if row.get("z_elev_gt_m") is not None
        ]
        z_elev_gt_m = float(np.mean(z_elev_gt_vals)) if z_elev_gt_vals else None

        z_elev_pred_vals = [
            float(row["z_elev_pred_m"])
            for row in rows
            if row.get("z_elev_pred_m") is not None
        ]
        z_elev_pred_mean_m = (
            float(np.mean(z_elev_pred_vals)) if z_elev_pred_vals else None
        )

        b1_dx_vals = []
        b1_dy_vals = []
        b1_dz_vals = []
        b1_rel_err_vals = []

        for row in rows:
            m = row["methods"].get("B1_direction_b", {})
            if m.get("localized", False):
                dx = m.get("dx_m")
                dy = m.get("dy_m")
                dz = m.get("dz_m")
                if dx is not None:
                    b1_dx_vals.append(abs(float(dx)))
                if dy is not None:
                    b1_dy_vals.append(abs(float(dy)))
                if dz is not None:
                    b1_dz_vals.append(abs(float(dz)))

                err_3d = m.get("err_3d_m")
                gt_dist = row.get("gt_dist_m")
                if err_3d is not None and gt_dist is not None:
                    gt_dist_val = float(gt_dist)
                    if gt_dist_val > 0:
                        rel_err = 100.0 * float(err_3d) / gt_dist_val
                        b1_rel_err_vals.append(rel_err)

        B1_dx_mae_m = float(np.mean(b1_dx_vals)) if b1_dx_vals else None
        B1_dy_mae_m = float(np.mean(b1_dy_vals)) if b1_dy_vals else None
        B1_dz_mae_m = float(np.mean(b1_dz_vals)) if b1_dz_vals else None
        B1_rel_err_pct = float(np.mean(b1_rel_err_vals)) if b1_rel_err_vals else None

        table.append(
            {
                "scene_id": scene_id,
                "n": len(rows),
                "n_detected": int(sum(bool(row["detected"]) for row in rows)),
                "mean_err_2d_px": (
                    float(np.mean(err_2d)) if err_2d.size else None
                ),
                "mean_grazing_deg": (
                    float(np.mean(grazing)) if grazing.size else None
                ),
                "mean_error_m": attribution["mean_error_m"],
                "delta_2d_m": attribution["delta_2d_m"],
                "delta_z_fusion_m": attribution["delta_z_fusion_m"],
                "delta_z_prediction_m": attribution[
                    "delta_z_prediction_m"
                ],
                "delta_surface_m": attribution["delta_surface_m"],
                "delta_total_m": attribution["delta_total_m"],
                "fire_surface": fire_surface,
                "z_elev_gt_m": z_elev_gt_m,
                "z_elev_pred_mean_m": z_elev_pred_mean_m,
                "B1_dx_mae_m": B1_dx_mae_m,
                "B1_dy_mae_m": B1_dy_mae_m,
                "B1_dz_mae_m": B1_dz_mae_m,
                "B1_rel_err_pct": B1_rel_err_pct,
            }
        )

    def sort_key(item: Dict[str, Any]) -> float:
        val = item["mean_error_m"].get("B1_direction_b")
        if val is None:
            return float("-inf")
        return float(val)

    table.sort(key=sort_key, reverse=True)
    return table


def _top10_elevated_frames(
    records: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    elevated = [
        row for row in records if row["surface_group"] == "elevated"
    ]

    def sort_key(row: Dict[str, Any]) -> float:
        method = row["methods"]["B1_direction_b"]
        if not method.get("localized", False):
            return float("-inf")
        return float(method["err_3d_m"])

    ranked = sorted(elevated, key=sort_key, reverse=True)[:10]
    table: List[Dict[str, Any]] = []
    for rank, row in enumerate(ranked, start=1):
        b1 = row["methods"]["B1_direction_b"]
        
        rel_err_pct = None
        if b1.get("localized") and float(row.get("gt_dist_m") or 0.0) > 0:
            rel_err_pct = 100.0 * float(b1["err_3d_m"]) / float(row["gt_dist_m"])

        table.append(
            {
                "rank": rank,
                "sample_id": row["sample_id"],
                "scene_id": row["scene_id"],
                "image_path": row["image_path"],
                "fire_surface": row["fire_surface"],
                "err_2d_px": row["err_2d_px"],
                "grazing_deg": row["grazing_deg"],
                "z_elev_gt_m": row["z_elev_gt_m"],
                "z_elev_pred_m": row["z_elev_pred_m"],
                "z_direct_m": row["z_direct_m"],
                "gt_bbox": row["gt_bbox"],
                "pred_bbox": row["pred_bbox"],
                "gt_base_px": row["gt_base_px"],
                "pred_base_px": row["pred_base_px"],
                "B0_floor_baseline_err_3d_m": row["methods"][
                    "B0_floor_baseline"
                ].get("err_3d_m"),
                "B1_direction_b_err_3d_m": b1.get("err_3d_m"),
                "B2_oracle_surface_err_3d_m": row["methods"][
                    "B2_oracle_surface"
                ].get("err_3d_m"),
                "B3_oracle_z_plane_err_3d_m": row["methods"][
                    "B3_oracle_z_plane"
                ].get("err_3d_m"),
                "B3_oracle_z_fused_err_3d_m": row["methods"][
                    "B3_oracle_z_fused"
                ].get("err_3d_m"),
                "B4_oracle_2d_and_z_err_3d_m": row["methods"][
                    "B4_oracle_2d_and_z"
                ].get("err_3d_m"),
                "B1_direction_b_source": b1.get("source"),
                "gt_dist_m": row.get("gt_dist_m"),
                "dx_m": b1.get("dx_m"),
                "dy_m": b1.get("dy_m"),
                "dz_m": b1.get("dz_m"),
                "rel_err_pct": rel_err_pct,
            }
        )
    return table


def _crop_window(
    image: np.ndarray,
    boxes: Sequence[Optional[Sequence[float]]],
    pad_frac: float = 0.60,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    image_h, image_w = image.shape[:2]
    valid_boxes = [
        np.asarray(box, dtype=np.float64).reshape(4)
        for box in boxes
        if box is not None
    ]

    if not valid_boxes:
        return image.copy(), (0, 0, image_w, image_h)

    x1 = min(float(box[0]) for box in valid_boxes)
    y1 = min(float(box[1]) for box in valid_boxes)
    x2 = max(float(box[2]) for box in valid_boxes)
    y2 = max(float(box[3]) for box in valid_boxes)

    width = max(x2 - x1, 1.0)
    height = max(y2 - y1, 1.0)
    pad_x = max(24.0, pad_frac * width)
    pad_y = max(24.0, pad_frac * height)

    crop_x0 = int(round(max(0.0, x1 - pad_x)))
    crop_y0 = int(round(max(0.0, y1 - pad_y)))
    crop_x1 = int(round(min(float(image_w), x2 + pad_x)))
    crop_y1 = int(round(min(float(image_h), y2 + pad_y)))

    crop_x0 = min(max(crop_x0, 0), image_w)
    crop_y0 = min(max(crop_y0, 0), image_h)
    crop_x1 = min(max(crop_x1, 0), image_w)
    crop_y1 = min(max(crop_y1, 0), image_h)

    if crop_x1 <= crop_x0:
        crop_x0 = 0
        crop_x1 = image_w
    if crop_y1 <= crop_y0:
        crop_y0 = 0
        crop_y1 = image_h

    crop = image[crop_y0:crop_y1, crop_x0:crop_x1].copy()
    return crop, (crop_x0, crop_y0, crop_x1, crop_y1)


def _draw_box(
    image: np.ndarray,
    box: Optional[Sequence[float]],
    offset: Tuple[int, int, int, int],
    color: Tuple[int, int, int],
) -> None:
    if box is None:
        return
    x0, y0, _, _ = offset
    values = np.asarray(box, dtype=np.float64).reshape(4)
    x1 = int(round(float(values[0]))) - x0
    y1 = int(round(float(values[1]))) - y0
    x2 = int(round(float(values[2]))) - x0
    y2 = int(round(float(values[3]))) - y0
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)


def _draw_point(
    image: np.ndarray,
    point: Optional[Sequence[float]],
    offset: Tuple[int, int, int, int],
    color: Tuple[int, int, int],
) -> None:
    if point is None:
        return
    x0, y0, _, _ = offset
    values = np.asarray(point, dtype=np.float64).reshape(2)
    center = (
        int(round(float(values[0]))) - x0,
        int(round(float(values[1]))) - y0,
    )
    cv2.circle(image, center, 5, color, -1)
    cv2.circle(image, center, 8, color, 2)


def _save_figure(
    records: Sequence[Dict[str, Any]],
    top10: Sequence[Dict[str, Any]],
) -> None:
    del top10  # retained for call-signature compatibility

    candidates = [
        row
        for row in records
        if row.get("surface_group") == "elevated"
        and row.get("detected")
        and row.get("methods", {}).get("B1_direction_b", {}).get("localized", False)
        and row["methods"]["B1_direction_b"].get("err_3d_m") is not None
    ]
    candidates.sort(
        key=lambda item: float(item["methods"]["B1_direction_b"]["err_3d_m"]),
        reverse=True,
    )

    selected: list[Dict[str, Any]] = []
    seen_scene_ids: set = set()
    for row in candidates:
        scene_id = row.get("scene_id")
        if scene_id in seen_scene_ids:
            continue
        seen_scene_ids.add(scene_id)
        selected.append(row)
        if len(selected) >= 6:
            break

    fig, axes = plt.subplots(2, 3, figsize=(18, 11), constrained_layout=True)
    flat_axes = np.asarray(axes).reshape(-1)

    for axis in flat_axes:
        axis.axis("off")

    for axis, row in zip(flat_axes, selected):
        image = _read_image(row["image_path"])
        crop, offset = _crop_window(
            image,
            [row.get("gt_bbox"), row.get("pred_bbox")],
        )

        _draw_box(crop, row.get("gt_bbox"), offset, (0, 255, 0))
        _draw_box(crop, row.get("pred_bbox"), offset, (255, 229, 0))
        _draw_point(crop, row.get("gt_base_px"), offset, (0, 255, 0))
        _draw_point(crop, row.get("pred_base_px"), offset, (0, 0, 255))

        b1_err = row["methods"]["B1_direction_b"].get("err_3d_m")
        b3p_err = row["methods"]["B3_oracle_z_plane"].get("err_3d_m")
        b3f_err = row["methods"]["B3_oracle_z_fused"].get("err_3d_m")

        axis.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        axis.axis("off")
        axis.set_title(
            f"{row['scene_id']} ({row.get('fire_surface', '')}) | "
            f"2D={_format_value(row.get('err_2d_px'))}px | "
            f"z={_format_value(row.get('z_elev_gt_m'))}->"
            f"{_format_value(row.get('z_elev_pred_m'))}m\n"
            f"B1={_format_value(b1_err)}m | "
            f"B3p={_format_value(b3p_err)}m | "
            f"B3f={_format_value(b3f_err)}m",
            fontsize=9,
        )

    fig.suptitle(
        "Direction-B W3 Top-6 Elevated Scene Errors",
        fontsize=15,
    )
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(OUT_FIG), dpi=300, bbox_inches="tight")
    plt.close(fig)


def _format_value(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def _print_summary(
    summary: Dict[str, Dict[str, Dict[str, Any]]],
    attribution: Dict[str, Dict[str, Any]],
    per_scene_table: Sequence[Dict[str, Any]],
    top10: Sequence[Dict[str, Any]],
    z_elev_summary: Optional[Dict[str, Any]] = None,
) -> None:
    print("\n=== Direction-B W3 3D summary ===")
    for subset in SUBSETS:
        print(f"\n[{subset}]")
        for mode in MODES:
            stats = summary[subset][mode]
            print(
                f"  {mode:24s} "
                f"n={stats['n_localized']}/{stats['n']} "
                f"mean={_format_value(stats['mean_m'])} "
                f"median={_format_value(stats['median_m'])} "
                f"p90={_format_value(stats['p90_m'])} "
                f"max={_format_value(stats['max_m'])}"
            )

    if z_elev_summary is not None:
        print("\n=== Z-Elevation Summary ===")
        print(
            f"  n={z_elev_summary.get('n')} "
            f"mae_m={_format_value(z_elev_summary.get('mae_m'))} "
            f"median_m={_format_value(z_elev_summary.get('median_m'))} "
            f"signed_bias_m={_format_value(z_elev_summary.get('signed_bias_m'))} "
            f"max_abs_err_m={_format_value(z_elev_summary.get('max_abs_err_m'))}"
        )

    print("\n=== Attribution deltas ===")
    for subset in SUBSETS:
        values = attribution[subset]
        print(
            f"  {subset:24s} "
            f"2d={_format_value(values['delta_2d_m'])} "
            f"z_fusion={_format_value(values['delta_z_fusion_m'])} "
            f"z_prediction={_format_value(values['delta_z_prediction_m'])} "
            f"surface={_format_value(values['delta_surface_m'])} "
            f"total={_format_value(values['delta_total_m'])}"
        )

    print("\n=== Per-scene elevated Xie table ===")
    for row in per_scene_table:
        print(
            f"  {row['scene_id']} n={row['n']} "
            f"2D={_format_value(row['mean_err_2d_px'])} "
            f"B0={_format_value(row['mean_error_m']['B0_floor_baseline'])} "
            f"B1={_format_value(row['mean_error_m']['B1_direction_b'])} "
            f"B2={_format_value(row['mean_error_m']['B2_oracle_surface'])} "
            f"B3-plane={_format_value(row['mean_error_m']['B3_oracle_z_plane'])} "
            f"B3-fused={_format_value(row['mean_error_m']['B3_oracle_z_fused'])} "
            f"B4={_format_value(row['mean_error_m']['B4_oracle_2d_and_z'])}"
        )
        print(
            f"      fire_surface={row.get('fire_surface', 'n/a')} "
            f"z_gt->z_pred={_format_value(row.get('z_elev_gt_m'))}->{_format_value(row.get('z_elev_pred_mean_m'))} "
            f"dx={_format_value(row.get('B1_dx_mae_m'))} "
            f"dy={_format_value(row.get('B1_dy_mae_m'))} "
            f"dz={_format_value(row.get('B1_dz_mae_m'))} "
            f"rel%={_format_value(row.get('B1_rel_err_pct'))}"
        )

    print("\n=== Top-10 elevated frames ===")
    for row in top10:
        print(
            f"  #{row['rank']:02d} {row['sample_id']} "
            f"B1={_format_value(row['B1_direction_b_err_3d_m'])} "
            f"B0={_format_value(row['B0_floor_baseline_err_3d_m'])} "
            f"2D={_format_value(row['err_2d_px'])} "
            f"source={row['B1_direction_b_source']}"
        )


def main() -> None:
    frozen = json.loads(FROZEN_W1_JSON.read_text(encoding="utf-8"))
    samples = frozen["samples"]
    assert len(samples) == 92
    assert sum(sample["surface_group"] == "floor" for sample in samples) == 64
    assert (
        sum(sample["surface_group"] == "elevated" for sample in samples)
        == 28
    )

    lifting_head = CCTVDirectLiftingHead(DEFAULT_LIFTING_WEIGHTS)
    records: List[Dict[str, Any]] = []
    oracle_errors: List[float] = []

    for sample in samples:
        sample_id = str(sample["sample_id"])
        scene_id = str(sample["scene_id"])
        group = str(sample["surface_group"])
        if group not in ("floor", "elevated"):
            raise ValueError(f"{sample_id}: unsupported surface_group={group!r}")

        image_size_raw = sample["image_size"]
        W = int(image_size_raw[0])
        H = int(image_size_raw[1])
        image = _read_image(sample["image_path"])

        camera = sample["camera"]
        K = np.asarray(camera["K"], dtype=np.float64)
        R_world_to_camera = np.asarray(
            camera["R_world_to_camera"],
            dtype=np.float64,
        )
        camera_position = np.asarray(
            camera["camera_position"],
            dtype=np.float64,
        )
        n_cam = np.asarray(camera["n_cam"], dtype=np.float64)
        height_m = float(camera["height_m"])

        gt_xyz_world = np.asarray(
            sample["fire_xyz_world"],
            dtype=np.float64,
        )
        gt_xyz_cam = np.asarray(sample["fire_xyz_cam_gt"], dtype=np.float64)
        gt_dist_m = float(np.linalg.norm(gt_xyz_cam))
        z_gt = float(sample["z_elev_gt_m"])
        gt_base_px = [float(v) for v in sample["gt_2d_px"]]
        gt_bbox = [float(v) for v in sample["gt_bbox_xyxy"]]
        grazing_deg = float(
            np.degrees(
                np.arcsin(
                    float(
                        np.clip(
                            -np.dot(n_cam, gt_xyz_cam / max(gt_dist_m, 1e-12)),
                            -1.0,
                            1.0,
                        )
                    )
                )
            )
        )

        localizer_b1 = CCTVGroundPlaneLocalizer(
            height_m=height_m,
            K=K,
            n_cam=n_cam,
            lifting_head=lifting_head,
            plane_rel_sigma=ELEVATED_FUSION_PLANE_REL_SIGMA,
            min_grazing_cos=0.05,
        )
        localizer_uncapped = CCTVGroundPlaneLocalizer(
            height_m=height_m,
            K=K,
            n_cam=n_cam,
            lifting_head=None,
            min_grazing_cos=1e-4,
        )

        # B4_oracle_2d_and_z (always run)
        if group == "floor":
            xyz_b4, _ = localizer_uncapped.intersect_floor(*gt_base_px[:2])
        else:
            xyz_b4, _ = localizer_uncapped.intersect_plane(
                *gt_base_px[:2], plane_height_m=z_gt
            )
        m_b4 = _metric(
            xyz_b4,
            R_world_to_camera,
            camera_position,
            gt_xyz_cam,
            gt_xyz_world,
            source="oracle_gt_2d_z",
        )
        oracle_errors.append(float(m_b4["err_3d_m"]))

        detected = bool(sample.get("detected")) and sample.get("prediction") is not None
        
        methods: Dict[str, Any] = {"B4_oracle_2d_and_z": m_b4}
        
        if not detected:
            pred_bbox = None
            pred_base_px = None
            err_2d_px = None
            elev_prob = None
            z_elev_pred_m = None
            z_direct_m = None
            
            miss_dict = {"localized": False, "source": None, "fail_reason": "missed_2d"}
            methods["B0_floor_baseline"] = miss_dict.copy()
            methods["B0_floor_uncapped"] = miss_dict.copy()
            methods["B1_direction_b"] = miss_dict.copy()
            methods["B2_oracle_surface"] = miss_dict.copy()
            methods["B3_oracle_z_plane"] = miss_dict.copy()
            methods["B3_oracle_z_fused"] = miss_dict.copy()
        else:
            pred = sample["prediction"]
            kx, ky = float(pred["kx"]), float(pred["ky"])
            pred_bbox = [float(v) for v in pred["box_xyxy"]]
            pred_base_px = [kx, ky]
            err_2d_px = float(pred["err_2d_px"])
            
            elev_prob_raw, z_elev_pred_raw, z_direct_raw = lifting_head.predict(
                kx, ky, pred_bbox, W, H, K, height_m, n_cam, frame_bgr=image
            )
            elev_prob = float(elev_prob_raw)
            z_elev_pred_m = float(z_elev_pred_raw)
            z_direct_m = float(z_direct_raw)

            # B0_floor_baseline
            xyz_b0b, _ = localizer_b1.intersect_floor(kx, ky)
            methods["B0_floor_baseline"] = _metric(
                xyz_b0b,
                R_world_to_camera,
                camera_position,
                gt_xyz_cam,
                gt_xyz_world,
                source="floor_geom",
            )

            # B0_floor_uncapped
            xyz_b0u, _ = localizer_uncapped.intersect_floor(kx, ky)
            methods["B0_floor_uncapped"] = _metric(
                xyz_b0u,
                R_world_to_camera,
                camera_position,
                gt_xyz_cam,
                gt_xyz_world,
                source="floor_geom_uncapped",
            )

            # B1_direction_b
            loc_b1 = localizer_b1.localize(
                kx,
                ky,
                box_xyxy=pred_bbox,
                image_size=(W, H),
                frame_bgr=image,
                use_temporal_filter=False,
            )
            methods["B1_direction_b"] = _metric(
                loc_b1.xyz_cam if loc_b1 is not None else None,
                R_world_to_camera,
                camera_position,
                gt_xyz_cam,
                gt_xyz_world,
                source=loc_b1.source if loc_b1 is not None else None,
            )

            # B2_oracle_surface
            if group == "floor":
                xyz_b2, _ = localizer_b1.intersect_floor(kx, ky)
                src_b2 = "floor_geom"
            else:
                xyz_b2, src_b2 = _elevated_fusion_xyz(
                    height_m, n_cam, K, kx, ky, z_elev_pred_m, z_direct_m
                )
            methods["B2_oracle_surface"] = _metric(
                xyz_b2,
                R_world_to_camera,
                camera_position,
                gt_xyz_cam,
                gt_xyz_world,
                source=src_b2,
            )

            # B3_oracle_z_plane
            if group == "floor":
                xyz_b3p, _ = localizer_uncapped.intersect_floor(kx, ky)
                src_b3p = "floor_geom_uncapped"
            else:
                xyz_b3p, _ = localizer_uncapped.intersect_plane(
                    kx, ky, plane_height_m=z_gt
                )
                src_b3p = "elev_plane_oracle_z"
            methods["B3_oracle_z_plane"] = _metric(
                xyz_b3p,
                R_world_to_camera,
                camera_position,
                gt_xyz_cam,
                gt_xyz_world,
                source=src_b3p,
            )

            # B3_oracle_z_fused
            if group == "floor":
                xyz_b3f, _ = localizer_b1.intersect_floor(kx, ky)
                src_b3f = "floor_geom"
            else:
                xyz_b3f, src_b3f = _elevated_fusion_xyz(
                    height_m, n_cam, K, kx, ky, z_gt, z_direct_m
                )
            methods["B3_oracle_z_fused"] = _metric(
                xyz_b3f,
                R_world_to_camera,
                camera_position,
                gt_xyz_cam,
                gt_xyz_world,
                source=src_b3f,
            )

        record = {
            "sample_id": sample_id,
            "scene_id": scene_id,
            "frame_index": int(sample["frame_index"]),
            "image_path": str(sample["image_path"]),
            "fire_surface": str(sample["fire_surface"]),
            "surface_group": group,
            "detected": detected,
            "err_2d_px": err_2d_px,
            "grazing_deg": grazing_deg,
            "gt_dist_m": gt_dist_m,
            "z_elev_gt_m": z_gt,
            "elev_prob": elev_prob,
            "z_elev_pred_m": z_elev_pred_m,
            "z_direct_m": z_direct_m,
            "gt_bbox": gt_bbox,
            "pred_bbox": pred_bbox,
            "gt_base_px": gt_base_px,
            "pred_base_px": pred_base_px,
            "methods": methods,
        }
        records.append(record)

    assert len(oracle_errors) == 92 and max(oracle_errors) < 1e-6

    mode_summaries = {
        subset: {mode: _stats(_subset(records, subset), mode) for mode in MODES}
        for subset in SUBSETS
    }
    
    attribution = {
        subset: _attribution_for_rows(_subset(records, subset))
        for subset in SUBSETS
    }

    # z_elev_summary across detected elevated samples where z_elev_pred_m is not None
    errs = []
    for r in records:
        if r["detected"] and r["surface_group"] == "elevated" and r["z_elev_pred_m"] is not None:
            errs.append(r["z_elev_pred_m"] - r["z_elev_gt_m"])
    
    if errs:
        errs_arr = np.array(errs)
        z_elev_summary = {
            "n": len(errs),
            "mae_m": float(np.mean(np.abs(errs_arr))),
            "median_m": float(np.median(np.abs(errs_arr))),
            "signed_bias_m": float(np.mean(errs_arr)),
            "max_abs_err_m": float(np.max(np.abs(errs_arr))),
        }
    else:
        z_elev_summary = {
            "n": 0,
            "mae_m": None,
            "median_m": None,
            "signed_bias_m": None,
            "max_abs_err_m": None,
        }

    # surface_classification using elev_prob >= float(lifting_head.elev_thresh)
    tp = tn = fp = fn = 0
    floor_correct = floor_total = 0
    elev_correct = elev_total = 0
    
    thresh = float(lifting_head.elev_thresh)
    
    for r in records:
        if not r["detected"]:
            continue
            
        true_is_elev = r["surface_group"] == "elevated"
        pred_is_elev = r["elev_prob"] is not None and r["elev_prob"] >= thresh
        
        if true_is_elev and pred_is_elev:
            tp += 1
            elev_correct += 1
        elif not true_is_elev and not pred_is_elev:
            tn += 1
            floor_correct += 1
        elif not true_is_elev and pred_is_elev:
            fp += 1
        elif true_is_elev and not pred_is_elev:
            fn += 1
            
        if true_is_elev:
            elev_total += 1
        else:
            floor_total += 1

    surface_classification = {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "floor_accuracy": float(floor_correct / floor_total) if floor_total > 0 else None,
        "elevated_accuracy": float(elev_correct / elev_total) if elev_total > 0 else None,
    }

    per_scene_table = _per_scene_elevated_xie_table(records)
    top10 = _top10_elevated_frames(records)

    output = {
        "records": records,
        "mode_summaries": mode_summaries,
        "attribution": attribution,
        "z_elev_summary": z_elev_summary,
        "surface_classification": surface_classification,
        "per_scene_elevated_xie_table": per_scene_table,
        "top10_elevated_frames": top10,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        f.write(json.dumps(output, indent=2, allow_nan=False))

    _save_figure(records, top10)
    _print_summary(mode_summaries, attribution, per_scene_table, top10, z_elev_summary=z_elev_summary)


if __name__ == "__main__":
    main()
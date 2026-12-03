from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(r"d:\LAB\FireGrounder-V3")
SAM_ROOT = Path(r"D:\LAB\SAM_Experiment")
sys.path.insert(0, str(ROOT / "experiments" / "cv_book_2d"))
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))

from cctv_4layer_pipeline import CameraCalibrationProfile, FireCCTV4LayerPipeline
from cctv_geometry_3d import (
    CCTVDirectLiftingHead,
    CCTVGroundPlaneLocalizer,
    DEFAULT_LIFTING_WEIGHTS,
    floor_normal_from_tilt,
)
from dsnt_uncertainty import DEFAULT_DSNT_ONNX, DSNTUncertaintyEstimator
from pfire_bridge import DEFAULT_PFIRE_CORRECTOR_PATH, PFireAdaptiveCorrector
from temporal_layer4 import Layer1Detection, Layer4Config, Layer4TemporalEngine
from anisotropic_3d_filter import Anisotropic3DInformationFilter


SOUP_A50 = ROOT / "experiments/cv_book_2d/output/mixed_int8_models/v6_soup_a50_M3_StemAndHeadFP32.onnx"
DS_V3 = SAM_ROOT / "working/synthetic_fire_3d_v3"
OUT_DIR = ROOT / "experiments" / "cv_book_2d" / "output"
OUT_JSON = OUT_DIR / "paper_anisotropic_3d_filter.json"
OUT_FIG = OUT_DIR / "paper_anisotropic_3d_filter.png"


def gaussian_nll_and_mahal(
    err_vec: np.ndarray,
    cov: np.ndarray,
    reg_sigma: float = 0.0,
) -> Tuple[float, float]:
    e = np.asarray(err_vec, dtype=np.float64).reshape(-1)
    c = np.asarray(cov, dtype=np.float64).reshape(e.size, e.size)
    c = 0.5 * (c + c.T) + np.eye(e.size) * float(reg_sigma) ** 2
    c += np.eye(e.size) * 1e-9
    sign, logdet = np.linalg.slogdet(c)
    if sign <= 0:
        c += np.eye(e.size) * 1e-6
        sign, logdet = np.linalg.slogdet(c)
    if sign <= 0:
        return float("nan"), float("nan")
    m2 = float(e @ np.linalg.solve(c, e))
    nll = 0.5 * (e.size * math.log(2.0 * math.pi) + logdet + m2)
    return float(nll), m2


def apply_transient_smoke_blur(
    img_bgr: np.ndarray,
    box_xyxy: Iterable[float],
) -> np.ndarray:
    out = img_bgr.copy()
    height, width = out.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
    bw, bh = max(8, x2 - x1), max(8, y2 - y1)
    sx1 = max(0, x1 - int(0.25 * bw))
    sx2 = min(width, x2 + int(0.25 * bw))
    sy1 = max(0, y1 + int(0.45 * bh))
    sy2 = min(height, y2 + int(0.25 * bh))
    if sx2 > sx1 + 4 and sy2 > sy1 + 4:
        patch = out[sy1:sy2, sx1:sx2]
        veil = np.full_like(patch, (135, 132, 128), dtype=np.uint8)
        out[sy1:sy2, sx1:sx2] = cv2.addWeighted(
            cv2.GaussianBlur(patch, (7, 21), 5.0),
            0.32,
            veil,
            0.68,
            0.0,
        )
    return out


def finite(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): finite(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [finite(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {
            "n": 0,
            "floor_mae_m": None,
            "elev_mae_m": None,
            "elev_med_m": None,
            "within_0_5m_pct": None,
            "all_mae_m": None,
            "all_med_m": None,
            "all_p95_m": None,
            "spearman_rho_3d": None,
            "spearman_p_3d": None,
            "nll_3d_mean": None,
            "coverage_95_ellipsoid_pct": None,
        }

    errors = np.asarray([r["error"] for r in rows], dtype=np.float64)
    sigmas = np.asarray([r["sigma"] for r in rows], dtype=np.float64)
    nll = np.asarray([r["nll"] for r in rows], dtype=np.float64)
    mahal = np.asarray([r["m2"] for r in rows], dtype=np.float64)
    floor = [r["error"] for r in rows if r["surface"] == "floor"]
    elev = [r["error"] for r in rows if r["surface"] != "floor"]

    if len(errors) >= 5 and np.unique(sigmas).size > 1:
        rho, p = spearmanr(sigmas, errors)
    else:
        rho, p = np.nan, np.nan

    return {
        "n": int(errors.size),
        "floor_mae_m": float(np.mean(floor)) if floor else None,
        "elev_mae_m": float(np.mean(elev)) if elev else None,
        "elev_med_m": float(np.median(elev)) if elev else None,
        "within_0_5m_pct": float(np.mean(errors <= 0.5) * 100.0),
        "all_mae_m": float(np.mean(errors)),
        "all_med_m": float(np.median(errors)),
        "all_p95_m": float(np.percentile(errors, 95)),
        "spearman_rho_3d": float(rho),
        "spearman_p_3d": float(p),
        "nll_3d_mean": float(np.mean(nll)) if nll.size else None,
        "coverage_95_ellipsoid_pct": float(np.mean(mahal <= 7.815) * 100.0)
        if mahal.size
        else None,
    }


def make_detection(detection: Any, ky: Optional[float] = None) -> Layer1Detection:
    return Layer1Detection(
        box_xyxy=list(detection.box_xyxy),
        conf=float(detection.conf),
        kx=float(detection.kx),
        ky=float(detection.ky if ky is None else ky),
        kpt_vis=float(detection.kpt_vis),
    )


def make_engine(
    use_dsnt: bool,
    mode: str,
    head: CCTVDirectLiftingHead,
    corrector: PFireAdaptiveCorrector,
    dsnt: DSNTUncertaintyEstimator,
) -> Layer4TemporalEngine:
    return Layer4TemporalEngine(
        cfg=Layer4Config(
            min_hits=2,
            provisional_conf=0.50,
            enable_static_filter=False,
            plane_rel_sigma=1.4,
            temporal_3d_mode=mode,
        ),
        lifting_head=head,
        pfire_corrector=corrector,
        dsnt_estimator=dsnt if use_dsnt else None,
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    modes = {
        "M0_open_loop_scalar_ema": (False, "scalar_ema"),
        "M1_closed_loop_scalar_ema": (True, "scalar_ema"),
        "M2_isotropic_kalman_ablation": (True, "isotropic_kalman"),
        "M3_anisotropic_info_filter": (True, "anisotropic_info"),
    }
    mode_names = list(modes)

    camera = CameraCalibrationProfile.from_fov(640, 640, 65.0, 2.8, 20.0)
    pipe = FireCCTV4LayerPipeline(
        SOUP_A50,
        camera,
        lifting_weights=None,
        conf_thr=0.50,
        num_threads=4,
    )
    dsnt = DSNTUncertaintyEstimator(
        DEFAULT_DSNT_ONNX,
        calib_scale=0.65,
        disagreement_weight=0.30,
        sigma_min_px=1.5,
        refine_blend=0.0,
    )
    head = CCTVDirectLiftingHead(DEFAULT_LIFTING_WEIGHTS)
    corrector = PFireAdaptiveCorrector.load(DEFAULT_PFIRE_CORRECTOR_PATH)

    rows = [
        json.loads(line)
        for line in (DS_V3 / "test.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    scenes: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        scenes.setdefault(row["scene_id"], []).append(row)
    for scene in scenes.values():
        scene.sort(key=lambda item: item["frame_index"])

    images = {
        row["sample_id"]: cv2.imread(str(DS_V3 / row["image_path"]))
        for row in rows
    }
    detections = {
        row["sample_id"]: pipe.detect_layer1(
            images[row["sample_id"]], conf_thr=0.50
        )
        for row in rows
    }

    clean_records: Dict[str, List[Dict[str, Any]]] = {}
    exp1: Dict[str, Any] = {}

    for name, (use_dsnt, temporal_mode) in modes.items():
        records: List[Dict[str, Any]] = []
        for scene in scenes.values():
            engine = make_engine(
                use_dsnt, temporal_mode, head, corrector, dsnt
            )
            for row in scene:
                if not row.get("fire_visible", True):
                    continue
                dets = [
                    make_detection(d)
                    for d in detections[row["sample_id"]]
                ]
                camera_data = row["camera"]
                K = np.asarray(camera_data["K"], dtype=np.float64)
                R = np.asarray(
                    camera_data["R_world_to_camera"], dtype=np.float64
                )
                pos = np.asarray(
                    camera_data["camera_position"], dtype=np.float64
                )
                output = engine.step(
                    dets,
                    images[row["sample_id"]],
                    tuple(row["image_size"]),
                    K,
                    R[:, 2] / np.linalg.norm(R[:, 2]),
                    float(pos[2]),
                    R,
                    pos,
                )
                valid = [item for item in output if item.location_3d is not None]
                if not valid:
                    continue
                result = valid[0]
                loc = result.location_3d
                if loc.cov_3d_m is None:
                    continue
                gt = R @ (
                    np.asarray(row["fire_xyz_world"], dtype=np.float64) - pos
                )
                error_vector = np.asarray(loc.xyz_cam, dtype=np.float64) - gt
                nll, m2 = gaussian_nll_and_mahal(
                    error_vector, loc.cov_3d_m, reg_sigma=0.10
                )
                records.append(
                    {
                        "error": float(np.linalg.norm(error_vector)),
                        "nll": nll,
                        "m2": m2,
                        "sigma": float(
                            np.sqrt(max(np.trace(loc.cov_3d_m), 1e-12))
                        ),
                        "surface": row["fire_surface"],
                        "z_gt": float(gt[2]),
                    }
                )
        clean_records[name] = records
        exp1[name] = summarize(records)

    exp2: Dict[str, Any] = {}
    for name, (use_dsnt, temporal_mode) in modes.items():
        records: List[Dict[str, Any]] = []
        smoke_errors: List[float] = []
        jitters: List[float] = []
        spikes: List[float] = []
        k_lateral: List[float] = []
        k_depth: List[float] = []

        for scene in scenes.values():
            engine = make_engine(
                use_dsnt, temporal_mode, head, corrector, dsnt
            )
            trajectory: List[np.ndarray] = []

            for f_pos, row in enumerate(scene):
                visible = row.get("fire_visible", True)
                raw_dets = detections[row["sample_id"]]
                image = images[row["sample_id"]]
                dets = [make_detection(d) for d in raw_dets]

                smoke_frame = f_pos == 2 and visible and bool(raw_dets)
                if smoke_frame:
                    first = raw_dets[0]
                    image = apply_transient_smoke_blur(
                        image, first.box_xyxy
                    )
                    dets = [
                        make_detection(
                            first,
                            ky=max(
                                first.box_xyxy[1],
                                first.ky - 10.0,
                            ),
                        )
                    ]

                camera_data = row["camera"]
                K = np.asarray(camera_data["K"], dtype=np.float64)
                R = np.asarray(
                    camera_data["R_world_to_camera"], dtype=np.float64
                )
                pos = np.asarray(
                    camera_data["camera_position"], dtype=np.float64
                )
                output = engine.step(
                    dets,
                    image,
                    tuple(row["image_size"]),
                    K,
                    R[:, 2] / np.linalg.norm(R[:, 2]),
                    float(pos[2]),
                    R,
                    pos,
                )
                valid = [item for item in output if item.location_3d is not None]
                if not valid or not visible:
                    continue

                result = valid[0]
                loc = result.location_3d
                gt = R @ (
                    np.asarray(row["fire_xyz_world"], dtype=np.float64) - pos
                )
                estimate_world = (
                    result.xyz_world
                    if result.xyz_world is not None
                    else loc.xyz_cam
                )
                trajectory.append(np.asarray(estimate_world, dtype=np.float64))
                error_vector = np.asarray(loc.xyz_cam) - gt
                error = float(np.linalg.norm(error_vector))

                if loc.cov_3d_m is not None:
                    nll, m2 = gaussian_nll_and_mahal(
                        error_vector, loc.cov_3d_m, reg_sigma=0.10
                    )
                    records.append(
                        {
                            "error": error,
                            "nll": nll,
                            "m2": m2,
                            "sigma": float(
                                np.sqrt(max(np.trace(loc.cov_3d_m), 1e-12))
                            ),
                            "surface": row["fire_surface"],
                            "z_gt": float(gt[2]),
                        }
                    )
                if smoke_frame:
                    smoke_errors.append(error)
                    if loc.k_lateral is not None:
                        k_lateral.append(float(loc.k_lateral))
                    if loc.k_depth is not None:
                        k_depth.append(float(loc.k_depth))

            if len(trajectory) > 1:
                differences = np.linalg.norm(
                    np.diff(np.asarray(trajectory), axis=0), axis=1
                )
                jitters.append(float(np.mean(differences)))
                spikes.append(float(np.max(differences)))

        summary = summarize(records)
        summary.update(
            {
                "smoke_frame_mae_m": float(np.mean(smoke_errors))
                if smoke_errors
                else None,
                "seq_mean_jitter_m": float(np.mean(jitters))
                if jitters
                else None,
                "seq_mean_max_spike_m": float(np.mean(spikes))
                if spikes
                else None,
                "mean_k_lateral_smoke": float(np.mean(k_lateral))
                if k_lateral
                else None,
                "mean_k_depth_smoke": float(np.mean(k_depth))
                if k_depth
                else None,
            }
        )
        exp2[name] = summary

    K = np.array(
        [[600.0, 0.0, 320.0], [0.0, 600.0, 320.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    n_cam = floor_normal_from_tilt(18.0, 0.0)
    origin = -2.8 * n_cam
    e_lateral = np.array([1.0, 0.0, 0.0])
    e_depth = np.cross(n_cam, e_lateral)
    if e_depth[2] < 0:
        e_depth = -e_depth
    e_depth /= np.linalg.norm(e_depth)

    exp3: Dict[str, Any] = {}
    exp3_specs = [
        ("Raw_unfiltered", False, "scalar_ema"),
        ("M1_closed_loop_scalar_ema", True, "scalar_ema"),
        ("M2_isotropic_kalman", True, "isotropic_kalman"),
        ("M3_anisotropic_info", True, "anisotropic_info"),
    ]
    for label, temporal, temporal_mode in exp3_specs:
        localizer = CCTVGroundPlaneLocalizer(
            2.8,
            K,
            n_cam=n_cam,
            jump_gate_m=None,
            ema_alpha=0.65,
            temporal_mode=temporal_mode,
        )
        lateral_errors: List[float] = []
        depth_errors: List[float] = []
        total_errors: List[float] = []
        lateral_gains: List[float] = []
        depth_gains: List[float] = []

        for t in range(12):
            lateral_offset = 0.0 if t < 5 else 0.35
            gt = origin + lateral_offset * e_lateral + 6.0 * e_depth
            projection = K @ gt
            u = float(projection[0] / projection[2])
            v = float(projection[1] / projection[2])
            smoke = t in (5, 6, 7)
            covariance = (
                np.diag([2.0**2, 16.0**2])
                if smoke
                else np.diag([2.0**2, 2.0**2])
            )
            if smoke:
                v -= 12.0
            if not temporal:
                localizer.reset_track()

            loc = localizer.localize(
                kx=u,
                ky=v,
                cov_2d_px=covariance,
                use_temporal_filter=temporal,
            )
            if loc is None or not smoke:
                continue

            delta = np.asarray(loc.xyz_cam) - gt
            lateral_errors.append(abs(float(delta @ e_lateral)))
            depth_errors.append(abs(float(delta @ e_depth)))
            total_errors.append(float(np.linalg.norm(delta)))
            if loc.k_lateral is not None:
                lateral_gains.append(float(loc.k_lateral))
            if loc.k_depth is not None:
                depth_gains.append(float(loc.k_depth))

        mean_lat_gain = float(np.mean(lateral_gains)) if lateral_gains else None
        mean_depth_gain = float(np.mean(depth_gains)) if depth_gains else None
        exp3[label] = {
            "lateral_x_mae_m": float(np.mean(lateral_errors)),
            "depth_z_spike_m": float(np.max(depth_errors)),
            "total_3d_mae_m": float(np.mean(total_errors)),
            "k_lateral_smoke": mean_lat_gain,
            "k_depth_smoke": mean_depth_gain,
            "decoupling_ratio": (
                mean_lat_gain / max(mean_depth_gain, 1e-12)
                if mean_lat_gain is not None and mean_depth_gain is not None
                else None
            ),
        }

    bands = {
        "Near (<10.8m)": (0.0, 10.8),
        "Mid (10.8-12.5m)": (10.8, 12.5),
        "Far (>=12.5m)": (12.5, float("inf")),
    }
    exp4: Dict[str, Any] = {}
    for mode, records in clean_records.items():
        exp4[mode] = {}
        for band, (low, high) in bands.items():
            subset = [
                record
                for record in records
                if low <= record["z_gt"] < high
            ]
            summary = summarize(subset)
            exp4[mode][band] = {
                "n": summary["n"],
                "mae_m": summary["all_mae_m"],
                "nll_3d_mean": summary["nll_3d_mean"],
                "coverage_95_ellipsoid_pct": summary[
                    "coverage_95_ellipsoid_pct"
                ],
            }

    filt = Anisotropic3DInformationFilter()
    zero = np.zeros(3)
    identity = np.eye(3)
    normal = np.array([0.0, 0.0, 1.0])
    filt.update(zero, identity, normal, jump_gate_m=None)
    start = time.perf_counter()
    for _ in range(2000):
        filt.update(zero, identity, normal, jump_gate_m=None)
    latency = (time.perf_counter() - start) * 1e6 / 2000.0

    output = {
        "exp1_v3_test_clean": exp1,
        "exp2_transient_smoke_blur": exp2,
        "exp3_directional_anisotropy_decoupling": exp3,
        "exp4_depth_stratified_calibration": exp4,
        "runtime": {
            "anisotropic_filter_update_us_per_step": latency,
        },
    }
    OUT_JSON.write_text(
        json.dumps(finite(output), indent=2),
        encoding="utf-8",
    )

    palette = ["#000000", "#0072B2", "#E69F00", "#009E73"]
    short_names = ["M0", "M1", "M2", "M3"]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(16.5, 5.0),
        dpi=300,
        constrained_layout=False,
    )
    fig.subplots_adjust(
        left=0.055,
        right=0.985,
        bottom=0.18,
        top=0.80,
        wspace=0.34,
    )

    ax = axes[0]
    x = np.arange(4)
    width = 0.36
    spike_values = [
        exp2[name]["seq_mean_max_spike_m"] or 0.0
        for name in mode_names
    ]
    smoke_values = [
        exp2[name]["smoke_frame_mae_m"] or 0.0
        for name in mode_names
    ]
    bars_a = ax.bar(
        x - width / 2,
        spike_values,
        width,
        color="#0072B2",
        label="Seq. mean max 3D spike",
    )
    bars_b = ax.bar(
        x + width / 2,
        smoke_values,
        width,
        color="#E69F00",
        label="Smoke-frame MAE",
    )
    maximum = max(spike_values + smoke_values + [1e-9])
    for bars in (bars_a, bars_b):
        for bar in bars:
            value = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                value + maximum * 0.018,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                rotation=0,
            )
    ax.set_title("(a) Smoke–blur stress", fontweight="bold")
    ax.set_ylabel("3D error / instability (m)")
    ax.set_xticks(x, short_names)
    ax.set_ylim(0.0, maximum * 1.25)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.28)

    ax = axes[1]
    exp3_names = [item[0] for item in exp3_specs]
    x_values = [
        exp3[name]["lateral_x_mae_m"] for name in exp3_names
    ]
    y_values = [
        exp3[name]["depth_z_spike_m"] for name in exp3_names
    ]
    ax.scatter(
        x_values,
        y_values,
        c=palette,
        s=58,
        edgecolors="white",
        linewidths=0.7,
        zorder=3,
    )
    labels = ["Raw", "M1 Scalar EMA", "M2 Isotropic KF", "M3 Anisotropic Info"]
    annotation_specs = [
        ((14, -4), "left", "top"),
        ((-8, 16), "center", "bottom"),
        ((-14, 18), "right", "bottom"),
        ((24, 24), "left", "bottom"),
    ]
    for index, name in enumerate(exp3_names):
        label = labels[index]
        if index == 3 and exp3[name]["decoupling_ratio"] is not None:
            label += f"\n(k_lat/k_depth = {exp3[name]['decoupling_ratio']:.1f}x)"
        xytext, ha, va = annotation_specs[index]
        ax.annotate(
            label,
            (x_values[index], y_values[index]),
            xytext=xytext,
            textcoords="offset points",
            fontsize=7.2,
            ha=ha,
            va=va,
            arrowprops={
                "arrowstyle": "-",
                "color": "#555555",
                "lw": 0.7,
                "shrinkA": 3,
                "shrinkB": 3,
            },
            bbox={
                "boxstyle": "round,pad=0.22",
                "fc": "white",
                "ec": "#BBBBBB",
                "alpha": 0.92,
            },
        )
    ax.set_xlim(-0.02, max(x_values) * 1.18)
    ax.set_ylim(-0.02, max(y_values) * 1.18)
    ax.set_title("(b) Directional anisotropy decoupling", fontweight="bold")
    ax.set_xlabel("Lateral X MAE (m)")
    ax.set_ylabel("Depth Z spike (m)")
    ax.grid(True, linestyle="--", alpha=0.28)

    ax = axes[2]
    band_names = list(bands)
    band_x = np.arange(len(band_names))
    bar_width = 0.19
    for index, mode in enumerate(mode_names):
        values = [
            exp4[mode][band]["coverage_95_ellipsoid_pct"] or 0.0
            for band in band_names
        ]
        ax.bar(
            band_x + (index - 1.5) * bar_width,
            values,
            bar_width,
            color=palette[index],
            label=short_names[index],
        )
    ax.axhline(
        95.0,
        color="#333333",
        linestyle="--",
        linewidth=1.0,
        label="Ideal 95%",
    )
    band_counts = [
        sum(exp4[mode][band]["n"] for mode in mode_names) // len(mode_names)
        for band in band_names
    ]
    ax.set_title("(c) Depth-stratified calibration", fontweight="bold", pad=10)
    ax.set_ylabel("3D 95% ellipsoid coverage (%)")
    ax.set_xticks(
        band_x,
        [f"{band}\nn={count}" for band, count in zip(band_names, band_counts)],
    )
    ax.set_ylim(0.0, 125.0)
    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.0f%%",
            padding=2,
            fontsize=6.5,
            rotation=0,
        )
    ax.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.9,
        edgecolor="#cccccc",
        fontsize=7.5,
        ncol=3,
        loc="upper center",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.28)

    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(labelsize=8)

    fig.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Experiment 1: Clean unseen v3/test")
    print(
        f"{'Mode':34s} {'N':>4s} {'MAE':>8s} {'Elev MAE':>10s} "
        f"{'Cov95':>8s} {'NLL':>8s}"
    )
    for name in mode_names:
        item = exp1[name]
        print(
            f"{name:34s} {item['n']:4d} "
            f"{item['all_mae_m']:.3f} "
            f"{item['elev_mae_m'] if item['elev_mae_m'] is not None else float('nan'):.3f} "
            f"{item['coverage_95_ellipsoid_pct']:.1f}% "
            f"{item['nll_3d_mean']:.3f}"
        )

    print("\nExperiment 2: Transient smoke/blur")
    for name in mode_names:
        item = exp2[name]
        print(
            f"{name:34s} all={item['all_mae_m']:.3f} m  "
            f"smoke={item['smoke_frame_mae_m']:.3f} m  "
            f"jitter={item['seq_mean_jitter_m']:.3f} m  "
            f"spike={item['seq_mean_max_spike_m']:.3f} m  "
            f"k_lat={item['mean_k_lateral_smoke']}  "
            f"k_depth={item['mean_k_depth_smoke']}"
        )

    print("\nExperiment 3: Directional anisotropy decoupling")
    for name in exp3_names:
        item = exp3[name]
        print(
            f"{name:34s} X-MAE={item['lateral_x_mae_m']:.3f} m  "
            f"Z-spike={item['depth_z_spike_m']:.3f} m  "
            f"ratio={item['decoupling_ratio']}"
        )

    print("\nExperiment 4: Depth-stratified calibration")
    for name in mode_names:
        print(
            f"{name}: "
            + ", ".join(
                f"{band} n={exp4[name][band]['n']} "
                f"MAE={exp4[name][band]['mae_m']} "
                f"Cov95={exp4[name][band]['coverage_95_ellipsoid_pct']}"
                for band in band_names
            )
        )

    print(f"\nAnisotropic filter latency: {latency:.3f} us/step")
    print(f"Saved JSON: {OUT_JSON}")
    print(f"Saved figure: {OUT_FIG}")


if __name__ == "__main__":
    main()

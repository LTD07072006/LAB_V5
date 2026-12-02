"""
Layer 2 Calibration Sensitivity Study & Auto-Calibration Mode Comparison (Publication Item 3):
Evaluates on the 144-frame unseen `synthetic_fire_3d_v3/test.jsonl` split (36 scenes, 23 fire-visible / 92 visible frames):
  Part A — 1D Sensitivity Sweeps (Exact Curves):
    - Mounting height error:  dh in [-0.20, +0.20] m
    - Camera pitch error:     dpitch in [-3.0, +3.0] deg
    - Camera roll error:      droll in [-2.0, +2.0] deg
    - Focal / FOV scale err:  df/f in [-10%, +10%]
    Compares:
      (1) Ours 4-Layer + p_fire Bridge (FP32)
      (2) Ours 4-Layer Mesh-Free Zero-Calib (FP32)
      (3) Floor-Only IPM / Homography (No Lifting)
  Part B — Combined Realistic Field Installation Stress Test (Monte Carlo, N=50):
    - Rough field install:     dh in [-0.10, +0.10]m, dpitch in [-2.0, +2.0]deg, droll in [-1.5, +1.5]deg
    - Standard tape + level:   dh in [-0.05, +0.05]m, dpitch in [-0.5, +0.5]deg, droll in [-0.5, +0.5]deg
  Part C — 3 Layer 2 Calibration Modes (Head-to-Head on 23 unseen rooms / 92 visible frames):
    - Mode 1: Exact Calib (Chessboard + CAD extrinsics)
    - Mode 2a: GeoCalib 1-Shot (ECCV 2024, zero-chessboard, blind K + exact/tape h)
    - Mode 2b: GeoCalib 1-Shot + Datasheet FOV Prior (zero-chessboard, prior fx + tape h)
    - Mode 3a: 2-Point Field Calib (zero-chessboard, datasheet K + 2 floor points w/ realistic click/tape noise)
    - Mode 3b: 2-Point Field Calib (zero-chessboard & zero-datasheet K, solve_focal=True w/ realistic noise)
    - Mode 3c: 2-Point Field Calib (ideal noise-free upper bound)
  Part D — Publication Figures (300 DPI PNG):
    - experiments/cv_book_2d/output/paper_layer2_sensitivity_curves.png
    - experiments/cv_book_2d/output/paper_layer2_calib_modes.png

Saves full JSON -> experiments/cv_book_2d/output/paper_layer2_sensitivity_audit.json
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TORCH_HOME", r"D:\LAB\.torch_cache")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"d:\LAB\FireGrounder-V3")
SAM_ROOT = Path(r"D:\LAB\SAM_Experiment")
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))

from cctv_4layer_pipeline import CameraCalibrationProfile, FireCCTV4LayerPipeline
from cctv_geometry_3d import (
    CCTVDirectLiftingHead,
    CCTVGroundPlaneLocalizer,
    DEFAULT_LIFTING_WEIGHTS,
    calibrate_from_two_floor_points,
    estimate_floor_normal_geocalib,
    floor_normal_from_tilt,
    tilt_from_floor_normal,
)
from pfire_bridge import DEFAULT_PFIRE_CORRECTOR_PATH, PFireAdaptiveCorrector
from temporal_layer4 import Layer1Detection, Layer4Config, Layer4TemporalEngine

DATASET_3D = SAM_ROOT / "working/synthetic_fire_3d_v3"
V6_FP32 = ROOT / "experiments/cv_book_2d/kaggle_v6_12ep_out/v6_v5init_output/v6_kd_best.onnx"
OUT_JSON = ROOT / "experiments/cv_book_2d/output/paper_layer2_sensitivity_audit.json"
OUT_FIG_CURVES = ROOT / "experiments/cv_book_2d/output/paper_layer2_sensitivity_curves.png"
OUT_FIG_MODES = ROOT / "experiments/cv_book_2d/output/paper_layer2_calib_modes.png"


def _summarize(errs_all: List[float], errs_fl: List[float], errs_el: List[float], total_vis: int) -> Dict:
    arr = np.asarray(errs_all, dtype=np.float64)
    if arr.size == 0:
        return {
            "n_eval": 0,
            "coverage_pct": 0.0,
            "all_mae_m": None,
            "all_med_m": None,
            "all_p95_m": None,
            "floor_mae_m": None,
            "elev_mae_m": None,
            "within_0_5m_pct": 0.0,
            "within_1_0m_pct": 0.0,
        }
    return {
        "n_eval": int(arr.size),
        "coverage_pct": round(float(arr.size / max(1, total_vis) * 100.0), 1),
        "all_mae_m": round(float(np.mean(arr)), 3),
        "all_med_m": round(float(np.median(arr)), 3),
        "all_p95_m": round(float(np.percentile(arr, 95)), 3),
        "floor_mae_m": round(float(np.mean(errs_fl)), 3) if errs_fl else None,
        "elev_mae_m": round(float(np.mean(errs_el)), 3) if errs_el else None,
        "within_0_5m_pct": round(float((arr <= 0.5).mean() * 100.0), 1),
        "within_1_0m_pct": round(float((arr <= 1.0).mean() * 100.0), 1),
    }


def eval_with_frame_calibs(
    scenes: Dict[str, List[dict]],
    imgs: Dict[str, np.ndarray],
    dets_fp32: Dict[str, List[Layer1Detection]],
    frame_calibs: Dict[str, Tuple[np.ndarray, float, np.ndarray]],
    mode: str,
    lifting: CCTVDirectLiftingHead,
    corrector: Optional[PFireAdaptiveCorrector],
    total_vis: int,
) -> Dict:
    """
    Evaluate 3D localization accuracy given per-frame (K_hat, h_hat, n_cam_hat).
    mode in {'ours_pfire', 'ours_zero', 'floor_ipm'}.
    """
    errs_all: List[float] = []
    errs_fl: List[float] = []
    errs_el: List[float] = []

    for sid, frames in scenes.items():
        if mode == "floor_ipm":
            for row in frames:
                if not row["fire_visible"]:
                    continue
                smid = row["sample_id"]
                if smid not in frame_calibs:
                    continue
                ds = dets_fp32[smid]
                if not ds:
                    continue
                d = ds[0]
                K_hat, h_hat, n_hat = frame_calibs[smid]
                loc = CCTVGroundPlaneLocalizer(height_m=h_hat, K=K_hat, n_cam=n_hat, lifting_head=None)
                res3d = loc.localize(d.kx, d.ky, use_temporal_filter=False)
                if res3d is None:
                    continue
                cam = row["camera"]
                R_gt = np.asarray(cam["R_world_to_camera"], dtype=np.float64)
                C_gt = np.asarray(cam["camera_position"], dtype=np.float64)
                gt_cam = R_gt @ (np.asarray(row["fire_xyz_world"], dtype=np.float64) - C_gt)
                err = float(np.linalg.norm(res3d.xyz_cam - gt_cam))
                errs_all.append(err)
                (errs_fl if row["fire_surface"] == "floor" else errs_el).append(err)
        else:
            use_corr = corrector if mode == "ours_pfire" else None
            cfg = Layer4Config()
            eng = Layer4TemporalEngine(
                cfg=cfg,
                lifting_head=lifting,
                pfire_corrector=use_corr,
            )
            for row in frames:
                smid = row["sample_id"]
                if smid not in frame_calibs:
                    continue
                K_hat, h_hat, n_hat = frame_calibs[smid]
                img = imgs[smid]
                H, W = img.shape[:2]
                outs = eng.step(
                    detections=dets_fp32[smid],
                    frame_bgr=img,
                    image_size=(W, H),
                    K=K_hat,
                    height_m=h_hat,
                    n_cam=n_hat,
                )
                if not row["fire_visible"]:
                    continue
                cands = [
                    o for o in outs
                    if o.location_3d is not None and o.route in ("confirmed", "provisional")
                ]
                if not cands:
                    continue
                best = cands[0]
                cam = row["camera"]
                R_gt = np.asarray(cam["R_world_to_camera"], dtype=np.float64)
                C_gt = np.asarray(cam["camera_position"], dtype=np.float64)
                gt_cam = R_gt @ (np.asarray(row["fire_xyz_world"], dtype=np.float64) - C_gt)
                err = float(np.linalg.norm(best.location_3d.xyz_cam - gt_cam))
                errs_all.append(err)
                (errs_fl if row["fire_surface"] == "floor" else errs_el).append(err)

    return _summarize(errs_all, errs_fl, errs_el, total_vis)


def build_perturbed_calibs(
    gt_calibs: Dict[str, Tuple[np.ndarray, float, float, float]],
    dh: float = 0.0,
    dpitch: float = 0.0,
    droll: float = 0.0,
    df_pct: float = 0.0,
) -> Dict[str, Tuple[np.ndarray, float, np.ndarray]]:
    out = {}
    scale = 1.0 + df_pct / 100.0
    for key, (K_gt, h_gt, p_gt, r_gt) in gt_calibs.items():
        K_p = K_gt.copy()
        K_p[0, 0] *= scale
        K_p[1, 1] *= scale
        h_p = max(0.5, h_gt + dh)
        p_p = float(np.clip(p_gt + dpitch, 0.5, 70.0))
        r_p = float(r_gt + droll)
        n_p = floor_normal_from_tilt(p_p, r_p)
        out[key] = (K_p, h_p, n_p)
    return out


def make_two_floor_points_calib(
    gt_calibs: Dict[str, Tuple[np.ndarray, float, float, float]],
    img_wh: Dict[str, Tuple[int, int]],
    rng: np.random.Generator,
    click_sigma_px: float = 2.0,
    dist_sigma_m: float = 0.03,
    h_sigma_m: float = 0.03,
    solve_focal: bool = False,
) -> Tuple[Dict[str, Tuple[np.ndarray, float, np.ndarray]], Dict[str, float]]:
    """
    Simulate practical 2-Point Field Calibration per camera pose:
      Pick 2 visible floor points at left-foreground (0.25W, 0.78H) and right-midground (0.75W, 0.70H),
      compute their true floor distances (D1, D2, L12), perturb clicks + tape measurements with realistic
      human installation noise, and solve (pitch, roll[, fx]) via `calibrate_from_two_floor_points`.
    """
    calibs = {}
    pitch_errs, roll_errs, fx_errs, rms_list = [], [], [], []

    for key, (K_gt, h_gt, p_gt, r_gt) in gt_calibs.items():
        W, H = img_wh[key]
        n_gt = floor_normal_from_tilt(p_gt, r_gt)
        fx_gt, fy_gt = float(K_gt[0, 0]), float(K_gt[1, 1])
        cx, cy = float(K_gt[0, 2]), float(K_gt[1, 2])

        uv1_gt = np.array([0.25 * W, 0.78 * H], dtype=np.float64)
        uv2_gt = np.array([0.75 * W, 0.70 * H], dtype=np.float64)
        d1 = np.array([(uv1_gt[0] - cx) / fx_gt, (uv1_gt[1] - cy) / fy_gt, 1.0], dtype=np.float64)
        d2 = np.array([(uv2_gt[0] - cx) / fx_gt, (uv2_gt[1] - cy) / fy_gt, 1.0], dtype=np.float64)
        X1 = (-h_gt / float(np.dot(n_gt, d1))) * d1
        X2 = (-h_gt / float(np.dot(n_gt, d2))) * d2
        D1_gt = float(np.sqrt(max(0.0, float(np.dot(X1, X1)) - h_gt * h_gt)))
        D2_gt = float(np.sqrt(max(0.0, float(np.dot(X2, X2)) - h_gt * h_gt)))
        L12_gt = float(np.linalg.norm(X1 - X2))

        uv1_obs = uv1_gt + rng.normal(0.0, click_sigma_px, size=2)
        uv2_obs = uv2_gt + rng.normal(0.0, click_sigma_px, size=2)
        D1_obs = max(0.5, D1_gt + float(rng.normal(0.0, dist_sigma_m)))
        D2_obs = max(0.5, D2_gt + float(rng.normal(0.0, dist_sigma_m)))
        L12_obs = max(0.5, L12_gt + float(rng.normal(0.0, dist_sigma_m)))
        h_obs = max(0.8, h_gt + float(rng.normal(0.0, h_sigma_m)))

        K_init = K_gt.copy()
        if solve_focal:
            fx_guess = (W / 2.0) / np.tan(np.deg2rad(60.0 / 2.0))
            K_init[0, 0] = fx_guess
            K_init[1, 1] = fx_guess

        n_hat, K_hat, p_hat, r_hat, rms = calibrate_from_two_floor_points(
            uv1=uv1_obs,
            uv2=uv2_obs,
            K=K_init,
            height_m=h_obs,
            dist1_m=D1_obs,
            dist2_m=D2_obs,
            pair_dist_m=L12_obs,
            slant_dist=False,
            solve_focal=solve_focal,
        )
        calibs[key] = (K_hat, h_obs, n_hat)
        pitch_errs.append(abs(p_hat - p_gt))
        roll_errs.append(abs(r_hat - r_gt))
        fx_errs.append(abs(float(K_hat[0, 0]) - fx_gt) / fx_gt * 100.0)
        rms_list.append(rms)

    stats = {
        "pitch_mae_deg": round(float(np.mean(pitch_errs)), 3),
        "roll_mae_deg": round(float(np.mean(roll_errs)), 3),
        "fx_rel_err_pct": round(float(np.mean(fx_errs)), 2),
        "fit_rms_m": round(float(np.mean(rms_list)), 4),
    }
    return calibs, stats


def plot_sensitivity_curves(sweeps: Dict, out_png: Path) -> None:
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), dpi=300)

    panels = [
        ("height_m", "Mounting Height Error Δh (m)", (-0.10, 0.10), "±10 cm tape tol."),
        ("pitch_deg", "Camera Pitch Error Δpitch (°)", (-2.0, 2.0), "±2.0° mount tol."),
        ("roll_deg", "Camera Roll Error Δroll (°)", (-1.5, 1.5), "±1.5° mount tol."),
        ("focal_pct", "Focal Length Error Δf / f (%)", (-5.0, 5.0), "±5% datasheet FOV"),
    ]
    styles = [
        ("ours_pfire", "Ours 4-Layer + p_fire Bridge (FP32)", "#1f77b4", "o", "-", 2.3),
        ("ours_zero", "Ours 4-Layer Mesh-Free (Zero-Calib)", "#2ca02c", "s", "--", 1.9),
        ("floor_ipm", "Floor-Only IPM (No Lifting)", "#d62728", "^", ":", 1.8),
    ]

    for ax, (key, xlabel, band, band_lbl) in zip(axes.ravel(), panels):
        rows = sweeps[key]
        xs = [r["delta"] for r in rows]
        ax.axvspan(band[0], band[1], color="#ffefc2", alpha=0.55, label=band_lbl)
        ax.axvline(0.0, color="#666666", lw=0.9, ls="-.")
        for mkey, mlbl, col, mk, ls, lw in styles:
            ys = [r[mkey]["all_mae_m"] for r in rows]
            ax.plot(xs, ys, color=col, marker=mk, ls=ls, lw=lw, ms=5, label=mlbl)
        ax.axhline(0.5, color="#555555", lw=0.8, ls="--", alpha=0.7)
        ax.axhline(1.0, color="#999999", lw=0.8, ls=":", alpha=0.7)
        ax.set_xlabel(xlabel, fontweight="bold")
        ax.set_ylabel("3D Localization MAE (m)", fontweight="bold")
        ax.set_ylim(bottom=0.0)
        if key == "pitch_deg":
            ax.set_ylim(0.0, min(6.0, max(r["floor_ipm"]["all_mae_m"] for r in rows) * 1.05))
        ax.legend(loc="upper right", fontsize=8.0, framealpha=0.9)

    fig.suptitle("Layer 2 Calibration Sensitivity Audit (Unseen 144-Frame CCTV 3D Test Set)", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_calib_modes(modes: List[Dict], out_png: Path) -> None:
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8), dpi=300)

    labels = [m["short_label"] for m in modes]
    all_maes = [m["ours_pfire"]["all_mae_m"] for m in modes]
    fl_maes = [m["ours_pfire"]["floor_mae_m"] for m in modes]
    el_maes = [m["ours_pfire"]["elev_mae_m"] for m in modes]
    p_errs = [m["calib_accuracy"]["pitch_mae_deg"] for m in modes]
    r_errs = [m["calib_accuracy"]["roll_mae_deg"] for m in modes]

    x = np.arange(len(labels))
    w = 0.26
    ax1.bar(x - w, all_maes, width=w, label="All MAE (m)", color="#1f77b4")
    ax1.bar(x, fl_maes, width=w, label="Floor MAE (m)", color="#2ca02c")
    ax1.bar(x + w, el_maes, width=w, label="Elev MAE (m)", color="#ff7f0e")
    ax1.set_yscale("log")
    ax1.set_ylim(0.05, 35.0)
    for i, v in enumerate(all_maes):
        ax1.text(i - w, v * 1.14, f"{v:.2f}m", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.axhline(0.5, color="#444", ls="--", lw=1.0, label="0.5 m target")
    ax1.axhline(1.0, color="#888", ls=":", lw=0.9, label="1.0 m limit")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=16, ha="right", fontsize=8.5)
    ax1.set_ylabel("3D Localization MAE (m, log scale)", fontweight="bold")
    ax1.set_title("3D Accuracy by Layer 2 Calibration Mode", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=7.8, ncol=2)

    w2 = 0.36
    ax2.bar(x - w2 / 2, p_errs, width=w2, label="Pitch MAE (°)", color="#d62728")
    ax2.bar(x + w2 / 2, r_errs, width=w2, label="Roll MAE (°)", color="#9467bd")
    ax2.set_ylim(0.0, max(p_errs) * 1.18)
    for i, (pv, rv) in enumerate(zip(p_errs, r_errs)):
        if pv == 0.0 and rv == 0.0:
            ax2.text(i, 0.12, "0.00°", ha="center", va="bottom", fontsize=8, color="#444")
        else:
            ax2.text(i - w2 / 2, pv + 0.08, f"{pv:.2f}°", ha="center", va="bottom", fontsize=7.8)
            ax2.text(i + w2 / 2, rv + 0.08, f"{rv:.2f}°", ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=16, ha="right", fontsize=8.5)
    ax2.set_ylabel("Recovered Angle Error (°)", fontweight="bold")
    ax2.set_title("Extrinsic Recovery Accuracy (Zero-Chessboard)", fontweight="bold")
    ax2.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main():
    t_start = time.perf_counter()
    scenes: Dict[str, List[dict]] = {}
    for ln in (DATASET_3D / "test.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            scenes.setdefault(r["scene_id"], []).append(r)
    for sid in scenes:
        scenes[sid].sort(key=lambda r: r["frame_index"])

    vis_scenes = {sid: rows for sid, rows in scenes.items() if any(r["fire_visible"] for r in rows)}
    total_vis = sum(sum(r["fire_visible"] for r in rows) for rows in vis_scenes.values())
    print(f"Loaded {len(scenes)} test scenes ({len(vis_scenes)} fire-visible, {total_vis} visible frames)", flush=True)

    # Pre-run Layer 1 (V6-KD 12ep FP32) ONCE on fire-visible scenes (with disk cache)
    det_cache_path = ROOT / "experiments/cv_book_2d/output/.cache_v6_fp32_vis92.json"
    imgs: Dict[str, np.ndarray] = {}
    dets_fp32: Dict[str, List[Layer1Detection]] = {}
    gt_calibs: Dict[str, Tuple[np.ndarray, float, float, float]] = {}
    img_wh: Dict[str, Tuple[int, int]] = {}

    cached_raw = json.loads(det_cache_path.read_text(encoding="utf-8")) if det_cache_path.exists() else None
    pipe = None
    if cached_raw is None:
        cam_dummy = CameraCalibrationProfile.from_fov(640, 640, 65.0, 2.8, 20.0)
        pipe = FireCCTV4LayerPipeline(V6_FP32, cam_dummy, conf_thr=0.50)

    for sid, frames in vis_scenes.items():
        for row in frames:
            smid = row["sample_id"]
            cam = row["camera"]
            K = np.asarray(cam["K"], dtype=np.float64)
            R = np.asarray(cam["R_world_to_camera"], dtype=np.float64)
            C = np.asarray(cam["camera_position"], dtype=np.float64)
            p_gt, r_gt = tilt_from_floor_normal(R[:, 2])
            gt_calibs[smid] = (K, float(C[2]), p_gt, r_gt)
            im = cv2.imread(str(DATASET_3D / row["image_path"]))
            imgs[smid] = im
            img_wh[smid] = (im.shape[1], im.shape[0])
            if cached_raw is not None and smid in cached_raw:
                dets_fp32[smid] = [Layer1Detection(**d) for d in cached_raw[smid]]
            else:
                dets_fp32[smid] = pipe.detect_layer1(im, conf_thr=0.50)

    if cached_raw is None:
        ser = {
            k: [{"box_xyxy": d.box_xyxy, "conf": d.conf, "kx": d.kx, "ky": d.ky, "kpt_vis": d.kpt_vis} for d in v]
            for k, v in dets_fp32.items()
        }
        det_cache_path.write_text(json.dumps(ser), encoding="utf-8")

    print(f"Cached Layer 1 detections in {time.perf_counter() - t_start:.1f}s", flush=True)
    lifting = CCTVDirectLiftingHead(DEFAULT_LIFTING_WEIGHTS)
    corrector = PFireAdaptiveCorrector.load(DEFAULT_PFIRE_CORRECTOR_PATH)

    # =====================================================================
    # PART A: 1D SENSITIVITY SWEEPS
    # =====================================================================
    print("\n=== PART A: 1D Layer 2 Sensitivity Sweeps ===", flush=True)
    sweep_grids = {
        "height_m": [-0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20],
        "pitch_deg": [-3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0],
        "roll_deg": [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0],
        "focal_pct": [-10.0, -5.0, -2.0, 0.0, 2.0, 5.0, 10.0],
    }
    sweeps_out: Dict[str, List[Dict]] = {}
    for axis, vals in sweep_grids.items():
        sweeps_out[axis] = []
        print(f"\n  -- Sweep {axis} --", flush=True)
        for v in vals:
            kw = {
                "dh": v if axis == "height_m" else 0.0,
                "dpitch": v if axis == "pitch_deg" else 0.0,
                "droll": v if axis == "roll_deg" else 0.0,
                "df_pct": v if axis == "focal_pct" else 0.0,
            }
            cal = build_perturbed_calibs(gt_calibs, **kw)
            m_pf = eval_with_frame_calibs(vis_scenes, imgs, dets_fp32, cal, "ours_pfire", lifting, corrector, total_vis)
            m_z = eval_with_frame_calibs(vis_scenes, imgs, dets_fp32, cal, "ours_zero", lifting, corrector, total_vis)
            m_ipm = eval_with_frame_calibs(vis_scenes, imgs, dets_fp32, cal, "floor_ipm", lifting, corrector, total_vis)
            sweeps_out[axis].append({
                "delta": v,
                "ours_pfire": m_pf,
                "ours_zero": m_z,
                "floor_ipm": m_ipm,
            })
            print(
                f"    delta={v:+6.2f} | Ours+p_fire={m_pf['all_mae_m']:5.3f}m (Fl {m_pf['floor_mae_m']:5.3f}, El {m_pf['elev_mae_m']:5.3f}, <=1m {m_pf['within_1_0m_pct']:5.1f}%) "
                f"| ZeroCal={m_z['all_mae_m']:5.3f}m | IPM={m_ipm['all_mae_m']:5.3f}m",
                flush=True,
            )

    # =====================================================================
    # PART B: COMBINED REALISTIC FIELD MONTE-CARLO (N=50)
    # =====================================================================
    print("\n=== PART B: Combined Field Perturbation Monte-Carlo (N=50 trials) ===", flush=True)
    mc_profiles = [
        ("standard_tape_inclinometer", "Tape ±5 cm, Pitch ±0.5°, Roll ±0.5°, FOV ±2%", 0.05, 0.5, 0.5, 2.0),
        ("rough_field_install", "Rough Field: h ±10 cm, Pitch ±2.0°, Roll ±1.5°", 0.10, 2.0, 1.5, 0.0),
        ("rough_field_plus_fov", "Worst-Case Field: h ±10 cm, Pitch ±2.0°, Roll ±1.5°, FOV ±5%", 0.10, 2.0, 1.5, 5.0),
    ]
    mc_out = {}
    rng_mc = np.random.default_rng(2026)
    for key, desc, h_rng, p_rng, r_rng, f_rng in mc_profiles:
        trials_pf, trials_fl, trials_el, trials_w1 = [], [], [], []
        for _ in range(50):
            cal = {}
            for sid, frames in vis_scenes.items():
                dh = float(rng_mc.uniform(-h_rng, h_rng))
                dp = float(rng_mc.uniform(-p_rng, p_rng))
                dr = float(rng_mc.uniform(-r_rng, r_rng))
                df = float(rng_mc.uniform(-f_rng, f_rng)) if f_rng > 0 else 0.0
                for row in frames:
                    smid = row["sample_id"]
                    K_gt, h_gt, p_gt, r_gt = gt_calibs[smid]
                    K_p = K_gt.copy()
                    K_p[0, 0] *= (1.0 + df / 100.0)
                    K_p[1, 1] *= (1.0 + df / 100.0)
                    cal[smid] = (K_p, max(0.5, h_gt + dh), floor_normal_from_tilt(max(0.5, p_gt + dp), r_gt + dr))
            res = eval_with_frame_calibs(vis_scenes, imgs, dets_fp32, cal, "ours_pfire", lifting, corrector, total_vis)
            trials_pf.append(res["all_mae_m"])
            trials_fl.append(res["floor_mae_m"])
            trials_el.append(res["elev_mae_m"])
            trials_w1.append(res["within_1_0m_pct"])
        mc_out[key] = {
            "description": desc,
            "n_trials": 50,
            "all_mae_mean_m": round(float(np.mean(trials_pf)), 3),
            "all_mae_std_m": round(float(np.std(trials_pf)), 3),
            "all_mae_p95_m": round(float(np.percentile(trials_pf, 95)), 3),
            "floor_mae_mean_m": round(float(np.mean(trials_fl)), 3),
            "elev_mae_mean_m": round(float(np.mean(trials_el)), 3),
            "within_1_0m_mean_pct": round(float(np.mean(trials_w1)), 1),
        }
        print(
            f"  [{key:28s}] All={mc_out[key]['all_mae_mean_m']:.3f} ± {mc_out[key]['all_mae_std_m']:.3f}m "
            f"(P95 {mc_out[key]['all_mae_p95_m']:.3f}m) | Fl={mc_out[key]['floor_mae_mean_m']:.3f}m | "
            f"El={mc_out[key]['elev_mae_mean_m']:.3f}m | <=1m={mc_out[key]['within_1_0m_mean_pct']:.1f}%",
            flush=True,
        )

    # =====================================================================
    # PART C: 3 LAYER 2 CALIBRATION MODES (Exact vs GeoCalib vs 2-Point)
    # =====================================================================
    print("\n=== PART C: Layer 2 Calibration Modes Comparison (23 unseen rooms / 92 visible frames) ===", flush=True)
    modes_out: List[Dict] = []

    # Mode 1: Exact Calib
    cal_exact = build_perturbed_calibs(gt_calibs)
    m1_pf = eval_with_frame_calibs(vis_scenes, imgs, dets_fp32, cal_exact, "ours_pfire", lifting, corrector, total_vis)
    m1_z = eval_with_frame_calibs(vis_scenes, imgs, dets_fp32, cal_exact, "ours_zero", lifting, corrector, total_vis)
    modes_out.append({
        "mode": "Mode 1: Exact Calib (Chessboard + CAD)",
        "short_label": "Exact Calib\n(Chessboard)",
        "requires": "Chessboard + Exact Extrinsics",
        "setup_time": "~15 min",
        "calib_accuracy": {"pitch_mae_deg": 0.0, "roll_mae_deg": 0.0, "fx_rel_err_pct": 0.0},
        "ours_pfire": m1_pf,
        "ours_zero": m1_z,
    })
    print(f"  [Exact Calib           ] pitch=0.00° roll=0.00° | Ours+p_fire={m1_pf['all_mae_m']:.3f}m (Fl {m1_pf['floor_mae_m']:.3f}m, El {m1_pf['elev_mae_m']:.3f}m, <=1m {m1_pf['within_1_0m_pct']}%) | ZeroCal={m1_z['all_mae_m']:.3f}m", flush=True)

    # Mode 2a & 2b: GeoCalib 1-Shot (reuse existing completed GeoCalib entries if already run on exact same 23 rooms)
    prev_gc = []
    if OUT_JSON.exists():
        prev_data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        prev_gc = [m for m in prev_data.get("calibration_modes", []) if "GeoCalib" in m.get("mode", "")]

    if len(prev_gc) == 2:
        print("  [Reusing cached 23-room GeoCalib 1-Shot results from previous run]", flush=True)
        for m in prev_gc:
            modes_out.append(m)
            ca = m["calib_accuracy"]
            op = m["ours_pfire"]
            print(f"  [{m['mode']:46s}] pitch={ca['pitch_mae_deg']:.2f}° roll={ca['roll_mae_deg']:.2f}° | Ours+p_fire={op['all_mae_m']:.3f}m (Fl {op['floor_mae_m']:.3f}m, El {op['elev_mae_m']:.3f}m, <=1m {op['within_1_0m_pct']}%)", flush=True)
    else:
        from geocalib import GeoCalib
        t_gc0 = time.perf_counter()
        gc_model = GeoCalib().to("cpu").eval()
        cal_gc_free, cal_gc_prior = {}, {}
        gc_p_free, gc_r_free, gc_fx_free = [], [], []
        gc_p_prior, gc_r_prior = [], []

        for sid, frames in vis_scenes.items():
            sm0 = frames[0]["sample_id"]
            K_gt, h_gt, p_gt, r_gt = gt_calibs[sm0]
            img_p = DATASET_3D / frames[0]["image_path"]
            n_f, K_f, p_f, r_f = estimate_floor_normal_geocalib(img_p, fx_prior=None, device="cpu", geocalib_model=gc_model)
            n_pr, K_pr, p_pr, r_pr = estimate_floor_normal_geocalib(img_p, fx_prior=float(K_gt[0, 0]), device="cpu", geocalib_model=gc_model)
            for row in frames:
                smid = row["sample_id"]
                cal_gc_free[smid] = (K_f, gt_calibs[smid][1], n_f)
                cal_gc_prior[smid] = (gt_calibs[smid][0], gt_calibs[smid][1], n_pr)
            gc_p_free.append(abs(p_f - p_gt)); gc_r_free.append(abs(r_f - r_gt))
            gc_fx_free.append(abs(float(K_f[0, 0]) - float(K_gt[0, 0])) / float(K_gt[0, 0]) * 100.0)
            gc_p_prior.append(abs(p_pr - p_gt)); gc_r_prior.append(abs(r_pr - r_gt))

        gc_ms = (time.perf_counter() - t_gc0) / (2 * len(vis_scenes)) * 1000.0
        m2a_pf = eval_with_frame_calibs(vis_scenes, imgs, dets_fp32, cal_gc_free, "ours_pfire", lifting, corrector, total_vis)
        m2a_z = eval_with_frame_calibs(vis_scenes, imgs, dets_fp32, cal_gc_free, "ours_zero", lifting, corrector, total_vis)
        modes_out.append({
            "mode": "Mode 2a: GeoCalib 1-Shot (Blind K + Tape h)",
            "short_label": "GeoCalib 1-Shot\n(Blind K)",
            "requires": "1 RGB frame + tape h (zero chessboard)",
            "setup_time": f"~{gc_ms/1000:.1f} s (auto)",
            "calib_accuracy": {"pitch_mae_deg": round(float(np.mean(gc_p_free)), 2), "roll_mae_deg": round(float(np.mean(gc_r_free)), 2), "fx_rel_err_pct": round(float(np.mean(gc_fx_free)), 1)},
            "ours_pfire": m2a_pf, "ours_zero": m2a_z,
        })
        m2b_pf = eval_with_frame_calibs(vis_scenes, imgs, dets_fp32, cal_gc_prior, "ours_pfire", lifting, corrector, total_vis)
        m2b_z = eval_with_frame_calibs(vis_scenes, imgs, dets_fp32, cal_gc_prior, "ours_zero", lifting, corrector, total_vis)
        modes_out.append({
            "mode": "Mode 2b: GeoCalib 1-Shot (+Datasheet FOV Prior)",
            "short_label": "GeoCalib 1-Shot\n(+FOV Prior)",
            "requires": "1 RGB frame + datasheet FOV + tape h",
            "setup_time": f"~{gc_ms/1000:.1f} s (auto)",
            "calib_accuracy": {"pitch_mae_deg": round(float(np.mean(gc_p_prior)), 2), "roll_mae_deg": round(float(np.mean(gc_r_prior)), 2), "fx_rel_err_pct": 0.0},
            "ours_pfire": m2b_pf, "ours_zero": m2b_z,
        })

    # Mode 3a, 3b, 3c: 2-Point Field Calib
    rng_2p = np.random.default_rng(777)
    def run_2pt_mc(label: str, short_lbl: str, req: str, click_s: float, dist_s: float, h_s: float, solve_f: bool, n_seeds: int = 20):
        t0 = time.perf_counter()
        p_es, r_es, fx_es = [], [], []
        pf_all, pf_fl, pf_el, pf_w05, pf_w10, pf_med, pf_p95 = [], [], [], [], [], [], []
        z_all, z_fl, z_el, z_w10 = [], [], [], []
        for _ in range(n_seeds):
            cal2, st2 = make_two_floor_points_calib(gt_calibs, img_wh, rng_2p, click_s, dist_s, h_s, solve_f)
            p_es.append(st2["pitch_mae_deg"]); r_es.append(st2["roll_mae_deg"]); fx_es.append(st2["fx_rel_err_pct"])
            rp = eval_with_frame_calibs(vis_scenes, imgs, dets_fp32, cal2, "ours_pfire", lifting, corrector, total_vis)
            rz = eval_with_frame_calibs(vis_scenes, imgs, dets_fp32, cal2, "ours_zero", lifting, corrector, total_vis)
            pf_all.append(rp["all_mae_m"]); pf_fl.append(rp["floor_mae_m"]); pf_el.append(rp["elev_mae_m"])
            pf_w05.append(rp["within_0_5m_pct"]); pf_w10.append(rp["within_1_0m_pct"])
            pf_med.append(rp["all_med_m"]); pf_p95.append(rp["all_p95_m"])
            z_all.append(rz["all_mae_m"]); z_fl.append(rz["floor_mae_m"]); z_el.append(rz["elev_mae_m"]); z_w10.append(rz["within_1_0m_pct"])
        solve_ms = (time.perf_counter() - t0) / (n_seeds * len(gt_calibs)) * 1000.0
        entry = {
            "mode": label,
            "short_label": short_lbl,
            "requires": req,
            "setup_time": "~30 s (2 clicks + tape)",
            "solver_ms_per_cam": round(solve_ms, 2),
            "calib_accuracy": {
                "pitch_mae_deg": round(float(np.mean(p_es)), 3),
                "roll_mae_deg": round(float(np.mean(r_es)), 3),
                "fx_rel_err_pct": round(float(np.mean(fx_es)), 2),
            },
            "ours_pfire": {
                "all_mae_m": round(float(np.mean(pf_all)), 3),
                "all_mae_std_m": round(float(np.std(pf_all)), 3),
                "all_med_m": round(float(np.mean(pf_med)), 3),
                "all_p95_m": round(float(np.mean(pf_p95)), 3),
                "floor_mae_m": round(float(np.mean(pf_fl)), 3),
                "elev_mae_m": round(float(np.mean(pf_el)), 3),
                "within_0_5m_pct": round(float(np.mean(pf_w05)), 1),
                "within_1_0m_pct": round(float(np.mean(pf_w10)), 1),
            },
            "ours_zero": {
                "all_mae_m": round(float(np.mean(z_all)), 3),
                "floor_mae_m": round(float(np.mean(z_fl)), 3),
                "elev_mae_m": round(float(np.mean(z_el)), 3),
                "within_1_0m_pct": round(float(np.mean(z_w10)), 1),
            },
        }
        print(
            f"  [{label:46s}] pitch={entry['calib_accuracy']['pitch_mae_deg']:.3f}° roll={entry['calib_accuracy']['roll_mae_deg']:.3f}° "
            f"fx_err={entry['calib_accuracy']['fx_rel_err_pct']:.2f}% | Ours+p_fire={entry['ours_pfire']['all_mae_m']:.3f}m "
            f"(Fl {entry['ours_pfire']['floor_mae_m']:.3f}m, El {entry['ours_pfire']['elev_mae_m']:.3f}m, <=1m {entry['ours_pfire']['within_1_0m_pct']}%) | "
            f"ZeroCal={entry['ours_zero']['all_mae_m']:.3f}m",
            flush=True,
        )
        return entry

    modes_out.append(run_2pt_mc(
        "Mode 3a: 2-Point Field Calib (Noise-Free Ideal)",
        "2-Pt Field\n(Ideal)",
        "2 floor clicks + exact tape D1,D2,L12 + K",
        0.0, 0.0, 0.0, solve_f=False, n_seeds=1,
    ))
    modes_out.append(run_2pt_mc(
        "Mode 3b: 2-Point Field Calib (Click±2px, Tape±3cm)",
        "2-Pt Field\n(Datasheet K)",
        "2 floor clicks (±2px) + tape (±3cm) + datasheet K",
        2.0, 0.03, 0.03, solve_f=False, n_seeds=20,
    ))
    modes_out.append(run_2pt_mc(
        "Mode 3c: 2-Point Blind-FOV (Solve pitch,roll,fx)",
        "2-Pt Field\n(Blind FOV)",
        "2 floor clicks (±2px) + tape (±3cm), NO datasheet K",
        2.0, 0.03, 0.03, solve_f=True, n_seeds=20,
    ))

    # =====================================================================
    # PART D: SAVE JSON & PUBLICATION FIGURES
    # =====================================================================
    payload = {
        "dataset": "synthetic_fire_3d_v3/test.jsonl (23 fire-visible unseen rooms, 92 visible frames)",
        "detector": "V6-KD 12ep FP32 (conf>=0.50)",
        "sweeps_1d": sweeps_out,
        "monte_carlo_combined": mc_out,
        "calibration_modes": modes_out,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    plot_sensitivity_curves(sweeps_out, OUT_FIG_CURVES)
    plot_calib_modes(modes_out, OUT_FIG_MODES)
    print(f"\nSaved JSON -> {OUT_JSON}")
    print(f"Saved Fig1 -> {OUT_FIG_CURVES}")
    print(f"Saved Fig2 -> {OUT_FIG_MODES}")
    print(f"Total runtime: {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()

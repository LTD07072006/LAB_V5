"""
Calibration Robustness & Sensitivity Stress-Test for FireGrounder-4L v2
=======================================================================
Systematically sweeps calibration perturbations WITHOUT retraining:
  - Sweep A: Pitch error      sigma_pitch_deg in [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
  - Sweep B: Roll error       sigma_roll_deg  in [0.0, 0.5, 1.0, 2.0, 3.0]
  - Sweep C: Height error     sigma_h_m       in [0.0, 0.02, 0.05, 0.10, 0.15, 0.20]
  - Sweep D: 2-Point field calibration click noise
                              sigma_click_px  in [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]
             (with exact IFT `calib_cov` from `calibrate_from_two_floor_points`)

Evaluates BOTH `no_calib_cov` (`calib_cov=None`) and `with_calib_cov` at every
noise level on the frozen v2 stack:
  - v3/test (N=91, S1 prior)
  - XR-6    (N=231, DepthART prior)

Saves:
  - experiments/cv_book_2d/output/paper_calib_robustness.json
  - experiments/cv_book_2d/output/paper_calib_robustness.png (300 DPI, 2x2)
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DEPTH3D_DIR = ROOT / "models" / "Depth3D_Localizer"
for _p in (str(ROOT), str(DEPTH3D_DIR), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmark_p1_moge2_hbg import precompute_dsnt  # noqa: E402
from benchmark_priority2_hetero_mop import (  # noqa: E402
    CACHE_DEPTHART_ML,
    build_cached_depth_priors,
    build_v3_s1_priors,
    get_scene_reps,
)
from benchmark_priority3_roi_dsnt import load_v3_detected, load_xr6_detected  # noqa: E402
from benchmark_v2_4l import CONFORMAL_V2_PATH  # noqa: E402
from cctv_geometry_3d import (  # noqa: E402
    CCTVDirectLiftingHead,
    CCTVGroundPlaneLocalizer,
    DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS,
    calibrate_from_two_floor_points,
    floor_normal_from_tilt,
    tilt_from_floor_normal,
)
from conformal_3d_ellipsoid import (  # noqa: E402
    MondrianConformal3DCalibrator,
    classify_conformal_stratum,
    mahalanobis_score,
)
from dsnt_uncertainty import DEFAULT_DSNT_PW_ONNX, DSNTUncertaintyEstimator  # noqa: E402

OUT_JSON = HERE / "output" / "paper_calib_robustness.json"
OUT_PNG = HERE / "output" / "paper_calib_robustness.png"

N_MC_SEEDS = 3
BASE_SEED = 2026

PITCH_GRID = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
ROLL_GRID = [0.0, 0.5, 1.0, 2.0, 3.0]
HEIGHT_GRID = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20]
CLICK_GRID = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]
TAPE_NOISE_M = 0.02
HEIGHT_NOISE_2PT_M = 0.02

CHI2_95_R = math.sqrt(float(chi2.ppf(0.95, 3)))


def _nll_3d(err: np.ndarray, cov: np.ndarray, min_eig: float = 1e-6) -> float:
    e = np.asarray(err, dtype=np.float64).reshape(3)
    c = np.asarray(cov, dtype=np.float64).reshape(3, 3)
    c = 0.5 * (c + c.T)
    vals, vecs = np.linalg.eigh(c)
    vals = np.maximum(vals, min_eig)
    c_spd = (vecs * vals) @ vecs.T
    inv = np.linalg.inv(c_spd)
    logdet = float(np.sum(np.log(vals)))
    quad = float(e @ inv @ e)
    return 0.5 * (quad + logdet + 3.0 * math.log(2.0 * math.pi))


def _round_rec(obj: Any, nd: int = 4) -> Any:
    if isinstance(obj, dict):
        return {str(k): _round_rec(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round_rec(v, nd) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else round(v, nd)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def _pick_two_floor_refs(
    K: np.ndarray,
    n_cam: np.ndarray,
    height_m: float,
    W: int,
    H: int,
) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """Select two well-separated true floor points inside the camera frustum."""
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    candidates = [
        ((0.30 * W, 0.72 * H), (0.72 * W, 0.58 * H)),
        ((0.35 * W, 0.75 * H), (0.68 * W, 0.65 * H)),
        ((0.25 * W, 0.80 * H), (0.75 * W, 0.74 * H)),
        ((0.30 * W, 0.84 * H), (0.70 * W, 0.78 * H)),
    ]
    for (u1, v1), (u2, v2) in candidates:
        r1 = np.array([(u1 - cx) / fx, (v1 - cy) / fy, 1.0], dtype=np.float64)
        r2 = np.array([(u2 - cx) / fx, (v2 - cy) / fy, 1.0], dtype=np.float64)
        d1_den = float(np.dot(n_cam, r1))
        d2_den = float(np.dot(n_cam, r2))
        if d1_den < -0.08 and d2_den < -0.08:
            X1 = (-height_m / d1_den) * r1
            X2 = (-height_m / d2_den) * r2
            dist1 = math.sqrt(max(0.0, float(np.dot(X1, X1)) - height_m * height_m))
            dist2 = math.sqrt(max(0.0, float(np.dot(X2, X2)) - height_m * height_m))
            pair_d = float(np.linalg.norm(X1 - X2))
            if pair_d >= 0.8:
                return (
                    np.array([u1, v1], dtype=np.float64),
                    np.array([u2, v2], dtype=np.float64),
                    dist1,
                    dist2,
                    pair_d,
                )
    raise RuntimeError(f"Could not find 2 valid floor reference points for W={W}, H={H}, n_cam={n_cam}")


def _summarize_recs(
    recs: Sequence[Dict[str, Any]],
    cal: MondrianConformal3DCalibrator,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    if not recs:
        return {"n_eval": 0}
    errs = np.array([float(np.linalg.norm(r["err"])) for r in recs], dtype=np.float64)
    fl_errs = np.array([float(np.linalg.norm(r["err"])) for r in recs if r["group"] == "floor"], dtype=np.float64)
    el_errs = np.array([float(np.linalg.norm(r["err"])) for r in recs if r["group"] == "elevated"], dtype=np.float64)
    nlls = np.array([_nll_3d(r["err"], r["cov"]) for r in recs], dtype=np.float64)
    cov95 = np.array(
        [1.0 if mahalanobis_score(r["err"], r["cov"], 0.0) <= CHI2_95_R else 0.0 for r in recs],
        dtype=np.float64,
    )
    cls_ok = np.array(
        [1.0 if ((float(r["z_elev_m"]) > 0.05) == (r["group"] == "elevated")) else 0.0 for r in recs],
        dtype=np.float64,
    )
    hits = []
    vols = []
    for r in recs:
        stratum = r["pred_stratum"]
        ell = cal.predict_ellipsoid(r["xyz"], r["cov"], group=stratum, alpha=alpha)
        d_m = mahalanobis_score(r["err"], r["cov"], cal.reg_sigma_m, cal.min_eig)
        hits.append(1.0 if d_m <= float(ell.q_radius) else 0.0)
        vols.append(float(ell.volume_m3))
    return {
        "n_eval": int(len(recs)),
        "mae_m": float(np.mean(errs)),
        "floor_mae_m": float(np.mean(fl_errs)) if fl_errs.size else None,
        "elev_mae_m": float(np.mean(el_errs)) if el_errs.size else None,
        "p95_m": float(np.percentile(errs, 95.0)),
        "cls_acc_pct": float(100.0 * np.mean(cls_ok)),
        "nll_3d": float(np.mean(nlls)),
        "cov95_param_pct": float(100.0 * np.mean(cov95)),
        "conformal_cov95_pct": float(100.0 * np.mean(hits)),
        "conformal_vol_med_m3": float(np.median(vols)),
    }


def _eval_once(
    items: Sequence[Dict[str, Any]],
    imgs: Dict[str, np.ndarray],
    dsnt_cache: Dict[str, Tuple[float, float, Optional[np.ndarray]]],
    priors: Dict[str, Any],
    head: CCTVDirectLiftingHead,
    cal: MondrianConformal3DCalibrator,
    scene_deltas: Dict[str, Tuple[float, float, float, Optional[np.ndarray]]],
) -> Dict[str, Any]:
    """Evaluate all items applying per-scene `(dpitch_deg, droll_deg, dh_m, calib_cov)` to each item's true `(n_cam, height_m)`."""
    recs: List[Dict[str, Any]] = []
    for it in items:
        kx_r, ky_r, cov2 = dsnt_cache[it["sample_id"]]
        dp_deg, dr_deg, dh_m, c_cov = scene_deltas[it["scene_id"]]
        if dp_deg == 0.0 and dr_deg == 0.0:
            n_hat = np.asarray(it["n_cam"], dtype=np.float64)
        else:
            p0, r0 = tilt_from_floor_normal(np.asarray(it["n_cam"], dtype=np.float64))
            n_hat = floor_normal_from_tilt(float(np.clip(p0 + dp_deg, 2.0, 70.0)), float(r0 + dr_deg))
        h_hat = max(0.8, float(it["height_m"]) + dh_m)
        prior = priors.get(it["scene_id"])
        loc = CCTVGroundPlaneLocalizer(
            K=it["K"],
            height_m=h_hat,
            n_cam=n_hat,
            lifting_head=head,
            elevation_prior=prior,
            use_plane_mixture=True,
            use_heteroscedastic_fusion=True,
            use_joint_surface_mop=True,
            use_fullstack_cov=True,
            calib_cov=c_cov,
        )
        res = loc.localize(
            kx_r,
            ky_r,
            box_xyxy=it["box_xyxy"],
            image_size=(it["W"], it["H"]),
            frame_bgr=imgs[it["sample_id"]],
            cov_2d_px=cov2,
            use_temporal_filter=False,
        )
        if res is None or res.cov_3d_m is None:
            continue
        xyz = np.asarray(res.xyz_cam, dtype=np.float64)
        gt = np.asarray(it["gt_cam"], dtype=np.float64)
        pred_stratum = classify_conformal_stratum(
            source=str(getattr(res, "source", "")),
            z_elev_m=float(res.z_elev_m),
            prior_confidence=getattr(res, "prior_confidence", None),
            elev_prob=float(res.elev_prob),
        )
        recs.append({
            "group": it["surface_group"],
            "pred_stratum": pred_stratum,
            "xyz": xyz,
            "err": xyz - gt,
            "cov": np.asarray(res.cov_3d_m, dtype=np.float64),
            "z_elev_m": float(res.z_elev_m),
        })
    return _summarize_recs(recs, cal=cal)


def _mean_dict(dicts: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    keys = list(dicts[0].keys())
    for k in keys:
        vals = [d[k] for d in dicts if d.get(k) is not None]
        if not vals:
            out[k] = None
        elif isinstance(vals[0], (int, float, np.floating, np.integer)):
            out[k] = float(np.mean(vals))
        else:
            out[k] = vals[0]
    out["n_seeds"] = len(dicts)
    return out


def run_domain_sweeps(
    domain_name: str,
    items: Sequence[Dict[str, Any]],
    imgs: Dict[str, np.ndarray],
    dsnt_cache: Dict[str, Tuple[float, float, Optional[np.ndarray]]],
    priors: Dict[str, Any],
    head: CCTVDirectLiftingHead,
    cal: MondrianConformal3DCalibrator,
) -> Dict[str, Any]:
    scene_reps = get_scene_reps(items)
    scene_ids = sorted(scene_reps.keys())
    scene_geom: Dict[str, Tuple[float, float, float, np.ndarray, np.ndarray, int, int]] = {}
    scene_refs: Dict[str, Tuple[np.ndarray, np.ndarray, float, float, float]] = {}
    for sid in scene_ids:
        r = scene_reps[sid]
        n0 = np.asarray(r["n_cam"], dtype=np.float64)
        n0 = n0 / np.linalg.norm(n0)
        p0, r0 = tilt_from_floor_normal(n0)
        h0 = float(r["height_m"])
        K = np.asarray(r["K"], dtype=np.float64)
        W, H = int(r["W"]), int(r["H"])
        scene_geom[sid] = (p0, r0, h0, n0, K, W, H)
        scene_refs[sid] = _pick_two_floor_refs(K, n0, h0, W, H)

    def _run_tilt_or_h_sweep(mode: str, grid: Sequence[float]) -> List[Dict[str, Any]]:
        rows = []
        for sigma in grid:
            n_seeds = 1 if sigma == 0.0 else N_MC_SEEDS
            res_no, res_yes = [], []
            for s_idx in range(n_seeds):
                rng = np.random.default_rng(BASE_SEED + s_idx * 97 + hash(mode) % 1000)
                params_no: Dict[str, Tuple[float, float, float, Optional[np.ndarray]]] = {}
                params_yes: Dict[str, Tuple[float, float, float, Optional[np.ndarray]]] = {}
                for sid in scene_ids:
                    if sigma == 0.0:
                        dp, dr, dh, c_cov = 0.0, 0.0, 0.0, None
                    elif mode == "pitch":
                        dp = float(rng.normal(0.0, sigma))
                        dr, dh = 0.0, 0.0
                        c_cov = np.diag([math.radians(sigma) ** 2, 0.0, 0.0])
                    elif mode == "roll":
                        dp = 0.0
                        dr = float(rng.normal(0.0, sigma))
                        dh = 0.0
                        c_cov = np.diag([0.0, math.radians(sigma) ** 2, 0.0])
                    elif mode == "height":
                        dp, dr = 0.0, 0.0
                        dh = float(rng.normal(0.0, sigma))
                        c_cov = np.diag([0.0, 0.0, sigma ** 2])
                    else:
                        raise ValueError(mode)
                    params_no[sid] = (dp, dr, dh, None)
                    params_yes[sid] = (dp, dr, dh, c_cov)
                res_no.append(_eval_once(items, imgs, dsnt_cache, priors, head, cal, params_no))
                res_yes.append(_eval_once(items, imgs, dsnt_cache, priors, head, cal, params_yes))
            r_no = _mean_dict(res_no)
            r_yes = _mean_dict(res_yes)
            rows.append({"level": float(sigma), "no_calib_cov": r_no, "with_calib_cov": r_yes})
            print(
                f"  [{domain_name} | {mode:6s} s={sigma:5.2f}] "
                f"MAE={r_no['mae_m']:.4f}m | "
                f"NoCov Conf={r_no['conformal_cov95_pct']:5.1f}% NLL={r_no['nll_3d']:6.2f} | "
                f"IFT Conf={r_yes['conformal_cov95_pct']:5.1f}% NLL={r_yes['nll_3d']:6.2f} "
                f"Vol={r_yes['conformal_vol_med_m3']:.3f}m3",
                flush=True,
            )
        return rows

    def _run_click_sweep(grid: Sequence[float]) -> List[Dict[str, Any]]:
        rows = []
        for sig_px in grid:
            n_seeds = 1 if sig_px == 0.0 else N_MC_SEEDS
            res_no, res_yes = [], []
            dp_errs, dr_errs, dh_errs = [], [], []
            for s_idx in range(n_seeds):
                rng = np.random.default_rng(BASE_SEED + 700 + s_idx * 131)
                params_no: Dict[str, Tuple[float, float, float, Optional[np.ndarray]]] = {}
                params_yes: Dict[str, Tuple[float, float, float, Optional[np.ndarray]]] = {}
                for sid in scene_ids:
                    p0, r0, h0, n0, K, W, H = scene_geom[sid]
                    uv1, uv2, d1, d2, d12 = scene_refs[sid]
                    if sig_px == 0.0:
                        params_no[sid] = (0.0, 0.0, 0.0, None)
                        params_yes[sid] = (0.0, 0.0, 0.0, None)
                        dp_errs.append(0.0)
                        dr_errs.append(0.0)
                        dh_errs.append(0.0)
                        continue
                    uv1_n = np.array([
                        float(np.clip(uv1[0] + rng.normal(0.0, sig_px), 1.0, W - 2.0)),
                        float(np.clip(uv1[1] + rng.normal(0.0, sig_px), 1.0, H - 2.0)),
                    ], dtype=np.float64)
                    uv2_n = np.array([
                        float(np.clip(uv2[0] + rng.normal(0.0, sig_px), 1.0, W - 2.0)),
                        float(np.clip(uv2[1] + rng.normal(0.0, sig_px), 1.0, H - 2.0)),
                    ], dtype=np.float64)
                    d1_n = max(0.2, d1 + float(rng.normal(0.0, TAPE_NOISE_M)))
                    d2_n = max(0.2, d2 + float(rng.normal(0.0, TAPE_NOISE_M)))
                    d12_n = max(0.2, d12 + float(rng.normal(0.0, TAPE_NOISE_M)))
                    dh = float(rng.normal(0.0, HEIGHT_NOISE_2PT_M))
                    h_meas = max(0.8, h0 + dh)

                    _, _, p_hat, r_hat, _, c_cov_ift = calibrate_from_two_floor_points(
                        uv1_n,
                        uv2_n,
                        K,
                        height_m=h_meas,
                        dist1_m=d1_n,
                        dist2_m=d2_n,
                        pair_dist_m=d12_n,
                        slant_dist=False,
                        solve_focal=False,
                        return_cov=True,
                        sigma_tape_m=TAPE_NOISE_M,
                        sigma_height_m=HEIGHT_NOISE_2PT_M,
                        sigma_click_px=sig_px,
                    )
                    dp = float(p_hat - p0)
                    dr = float(r_hat - r0)
                    dp_errs.append(abs(dp))
                    dr_errs.append(abs(dr))
                    dh_errs.append(abs(dh))
                    params_no[sid] = (dp, dr, dh, None)
                    params_yes[sid] = (dp, dr, dh, c_cov_ift)
                res_no.append(_eval_once(items, imgs, dsnt_cache, priors, head, cal, params_no))
                res_yes.append(_eval_once(items, imgs, dsnt_cache, priors, head, cal, params_yes))
            r_no = _mean_dict(res_no)
            r_yes = _mean_dict(res_yes)
            rows.append({
                "level": float(sig_px),
                "mean_abs_dpitch_deg": float(np.mean(dp_errs)),
                "mean_abs_droll_deg": float(np.mean(dr_errs)),
                "mean_abs_dh_m": float(np.mean(dh_errs)),
                "no_calib_cov": r_no,
                "with_calib_cov": r_yes,
            })
            print(
                f"  [{domain_name} | 2pt-px s={sig_px:4.1f}] "
                f"dp={np.mean(dp_errs):.2f}deg dr={np.mean(dr_errs):.2f}deg | "
                f"MAE={r_no['mae_m']:.4f}m | "
                f"NoCov Conf={r_no['conformal_cov95_pct']:5.1f}% NLL={r_no['nll_3d']:6.2f} | "
                f"IFT Conf={r_yes['conformal_cov95_pct']:5.1f}% NLL={r_yes['nll_3d']:6.2f} "
                f"Vol={r_yes['conformal_vol_med_m3']:.3f}m3",
                flush=True,
            )
        return rows

    return {
        "n_items": len(items),
        "n_scenes": len(scene_ids),
        "pitch": _run_tilt_or_h_sweep("pitch", PITCH_GRID),
        "roll": _run_tilt_or_h_sweep("roll", ROLL_GRID),
        "height": _run_tilt_or_h_sweep("height", HEIGHT_GRID),
        "click_2pt": _run_click_sweep(CLICK_GRID),
    }


def plot_results(report: Dict[str, Any], out_png: Path) -> None:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "figure.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    })
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), dpi=300)
    panels = [
        ("pitch", "(A) Pitch Error σ_pitch (deg)", "σ_pitch (deg)"),
        ("roll", "(B) Roll Error σ_roll (deg)", "σ_roll (deg)"),
        ("height", "(C) Mounting Height Error σ_h (m)", "σ_h (m)"),
        ("click_2pt", "(D) 2-Pt Field Calibration Click Noise σ_click (px)", "σ_click (px)"),
    ]
    c_v3 = "#1f77b4"
    c_xr = "#d62728"

    for ax, (key, title, xlabel) in zip(axes.flat, panels):
        d_v3 = report["v3_test_s1"][key]
        d_xr = report["xr6_depthart"][key]
        xs_v3 = [r["level"] for r in d_v3]
        xs_xr = [r["level"] for r in d_xr]

        cov_v3_no = [r["no_calib_cov"]["conformal_cov95_pct"] for r in d_v3]
        cov_v3_yes = [r["with_calib_cov"]["conformal_cov95_pct"] for r in d_v3]
        cov_xr_no = [r["no_calib_cov"]["conformal_cov95_pct"] for r in d_xr]
        cov_xr_yes = [r["with_calib_cov"]["conformal_cov95_pct"] for r in d_xr]

        mae_v3 = [r["no_calib_cov"]["mae_m"] for r in d_v3]
        mae_xr = [r["no_calib_cov"]["mae_m"] for r in d_xr]

        ax.axhline(95.0, color="#2ca02c", linestyle=":", linewidth=1.3, label="Target 95%")
        ax.plot(xs_v3, cov_v3_no, color=c_v3, linestyle="--", marker="o", markersize=4.5, alpha=0.85,
                label="v3/test Conf@95 (No calib_cov)")
        ax.plot(xs_v3, cov_v3_yes, color=c_v3, linestyle="-", marker="o", markersize=4.8, linewidth=2.0,
                label="v3/test Conf@95 (IFT calib_cov)")
        ax.plot(xs_xr, cov_xr_no, color=c_xr, linestyle="--", marker="s", markersize=4.3, alpha=0.85,
                label="XR-6 Conf@95 (No calib_cov)")
        ax.plot(xs_xr, cov_xr_yes, color=c_xr, linestyle="-", marker="s", markersize=4.6, linewidth=2.0,
                label="XR-6 Conf@95 (IFT calib_cov)")

        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Conformal@95% Coverage (%)")
        ax.set_ylim(min(50.0, min(cov_v3_no + cov_xr_no) - 4.0), 102.0)

        ax2 = ax.twinx()
        ax2.plot(xs_v3, mae_v3, color=c_v3, linestyle="-.", linewidth=1.1, alpha=0.45, label="v3/test MAE (m)")
        ax2.plot(xs_xr, mae_xr, color=c_xr, linestyle="-.", linewidth=1.1, alpha=0.45, label="XR-6 MAE (m)")
        ax2.set_ylabel("3D MAE (m)", color="#555555")
        ax2.tick_params(axis="y", labelcolor="#555555")
        ax2.set_ylim(0.0, max(mae_xr) * 1.35 + 0.1)
        ax2.grid(False)

    handles1, labels1 = axes[0, 0].get_legend_handles_labels()
    handles2, labels2 = axes[0, 0].figure.axes[-1].get_legend_handles_labels()
    fig.legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="lower center",
        ncol=4,
        frameon=True,
        bbox_to_anchor=(0.5, 0.005),
    )
    fig.suptitle(
        f"FireGrounder-4L v2 — Calibration Sensitivity & Uncertainty Robustness (Frozen Weights, M={N_MC_SEEDS} Seeds)",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.075, 1.0, 0.955])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=300)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    print("=== Calibration Robustness & Sensitivity Stress-Test (FireGrounder-4L v2) ===", flush=True)

    head = CCTVDirectLiftingHead(DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS)
    dsnt = DSNTUncertaintyEstimator(
        DEFAULT_DSNT_PW_ONNX, calib_scale=0.65, disagreement_weight=0.30, sigma_min_px=1.5, refine_blend=1.0
    )
    cal = MondrianConformal3DCalibrator.load_json(CONFORMAL_V2_PATH)

    print("[1/4] Loading v3/test (S1) ...", flush=True)
    v3_vis, v3_items, v3_imgs = load_v3_detected()
    v3_reps = get_scene_reps(v3_vis)
    v3_priors, _ = build_v3_s1_priors(v3_reps)
    v3_dsnt = precompute_dsnt(v3_items, v3_imgs, dsnt)

    print("[2/4] Loading XR-6 (DepthART) ...", flush=True)
    xr_vis, xr_items, xr_imgs = load_xr6_detected()
    xr_reps = get_scene_reps(xr_vis)
    xr_priors, _ = build_cached_depth_priors(CACHE_DEPTHART_ML, xr_reps, is_disparity=True, backend_name="DepthART-MNV4S")
    xr_dsnt = precompute_dsnt(xr_items, xr_imgs, dsnt)

    print("[3/4] Running systematic sweeps on v3/test (S1) ...", flush=True)
    v3_res = run_domain_sweeps("v3/test", v3_items, v3_imgs, v3_dsnt, v3_priors, head, cal)

    print("[4/4] Running systematic sweeps on XR-6 (DepthART) ...", flush=True)
    xr_res = run_domain_sweeps("XR-6", xr_items, xr_imgs, xr_dsnt, xr_priors, head, cal)

    report = {
        "meta": {
            "stack": "FireGrounder-4L v2 (v8b DSNT + compact_64_32 + Mondrian Conformal v2)",
            "n_mc_seeds": N_MC_SEEDS,
            "base_seed": BASE_SEED,
            "tape_noise_2pt_m": TAPE_NOISE_M,
            "height_noise_2pt_m": HEIGHT_NOISE_2PT_M,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "v3_test_s1": _round_rec(v3_res, 4),
        "xr6_depthart": _round_rec(xr_res, 4),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_results(report, OUT_PNG)
    print(f"\nDONE in {report['meta']['elapsed_sec']:.1f}s -> {OUT_JSON} & {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()

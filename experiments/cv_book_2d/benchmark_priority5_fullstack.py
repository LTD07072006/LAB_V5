"""
Priority-5 Phase 2: Conformal Artifact Fit & Full-Stack Benchmark (Exp A-D)
===========================================================================
Fits the P5 full-stack Mondrian Conformal 3D calibrator on `v3/val` and saves it
to `models/Depth3D_Localizer/weights/mondrian_conformal_3d_p5_fullstack.json`
(without overwriting `mondrian_conformal_3d_v3val.json`), then evaluates:

  - Exp A (Single-Frame Full-Stack):
      P4-Legacy (3-out + v6 DSNT + rank-2 cov_3d + v3val.json)
      vs P5-FullStack (Het-2S + MoP + v7_pw b=1.00 + full-rank cov_3d + p5_fullstack.json)
      on v3/test (N=91) and XR-6 (N=231).
  - Exp B (Temporal + Median-Lock Fix):
      M3-PreP5 (legacy fixed sigma_n=0.16, post-hoc median lock simulation)
      vs M3-P5 (hetero R_meas, internal median-lock before XYZ)
      on v3/test temporal sequences (Clean + Transient Smoke Blur at f_pos == 2).
  - Exp C (Layer 2 calib_cov Propagation):
      2-Point Mode 3b Monte Carlo noise (click ±2 px, tape ±3 cm) across v3/test:
      without calib_cov vs with calib_cov (calibrate_from_two_floor_points(..., return_cov=True)).
  - Exp D (Online Conformal under Smoke Shift):
      Static Mondrian vs Unsupervised Innovation-Gated Guard (step_innovation)
      vs Exact GT-Feedback ACI (step) under smoke shift on v3/test.

Saves:
  - models/Depth3D_Localizer/weights/mondrian_conformal_3d_p5_fullstack.json
  - experiments/cv_book_2d/output/paper_priority5_fullstack.json
  - experiments/cv_book_2d/output/paper_priority5_fullstack.png (300 DPI)
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import cv2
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

from anisotropic_3d_filter import _inv_spd_3x3, ensure_spd  # noqa: E402
from benchmark_anisotropic_3d_filter import apply_transient_smoke_blur  # noqa: E402
from benchmark_priority2_hetero_mop import (  # noqa: E402
    CACHE_DEPTHART_ML,
    DS_V3,
    WEIGHTS_HETERO_2S,
    WEIGHTS_LEGACY,
    build_cached_depth_priors,
    build_v3_s1_priors,
    get_scene_reps,
)
from benchmark_priority3_roi_dsnt import (  # noqa: E402
    SOUP_A50,
    V7_PW_ONNX,
    load_v3_detected,
    load_xr6_detected,
)
from cctv_4layer_pipeline import CameraCalibrationProfile, FireCCTV4LayerPipeline  # noqa: E402
from cctv_geometry_3d import (  # noqa: E402
    CCTVDirectLiftingHead,
    CCTVGroundPlaneLocalizer,
    calibrate_from_two_floor_points,
)
from conformal_3d_ellipsoid import (  # noqa: E402
    AdaptiveConformal3DController,
    DEFAULT_CONFORMAL_CALIBRATOR_PATH,
    DEFAULT_CONFORMAL_FULLSTACK_PATH,
    MondrianConformal3DCalibrator,
    ellipsoid_volume_m3,
    mahalanobis_score,
    split_conformal_quantile,
)
from dsnt_uncertainty import DEFAULT_DSNT_ONNX, DSNTUncertaintyEstimator  # noqa: E402
from pfire_bridge import DEFAULT_PFIRE_CORRECTOR_PATH, PFireAdaptiveCorrector  # noqa: E402

OUT_JSON = HERE / "output" / "paper_priority5_fullstack.json"
OUT_PNG = HERE / "output" / "paper_priority5_fullstack.png"
OUT_CALIB_P5 = Path(DEFAULT_CONFORMAL_FULLSTACK_PATH)
LEGACY_CALIB_PATH = Path(DEFAULT_CONFORMAL_CALIBRATOR_PATH)

REG_SIGMA_M = 0.10
ALPHAS_EXP_A = (0.20, 0.10, 0.05)
ALPHAS_EXP_CD = (0.10, 0.05)


def _r(x: Any, nd: int = 4) -> Any:
    if isinstance(x, np.ndarray):
        return [_r(v, nd) for v in x.tolist()]
    if isinstance(x, (np.floating, np.integer)):
        v = x.item()
        if isinstance(v, float):
            return round(v, nd) if math.isfinite(v) else None
        return v
    if isinstance(x, dict):
        return {str(k): _r(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_r(v, nd) for v in x]
    if isinstance(x, float):
        return round(x, nd) if math.isfinite(x) else None
    return x


def gaussian_nll_3d(err_vec: np.ndarray, cov_3d: np.ndarray, reg_sigma: float = 0.0) -> float:
    e = np.asarray(err_vec, dtype=np.float64).reshape(3)
    c = ensure_spd(
        np.asarray(cov_3d, dtype=np.float64).reshape(3, 3)
        + float(reg_sigma) ** 2 * np.eye(3, dtype=np.float64),
        min_eig=1e-6,
    )
    inv_c = _inv_spd_3x3(c)
    sign, logdet = np.linalg.slogdet(c)
    if sign <= 0.0 or not math.isfinite(logdet):
        eigvals = np.maximum(np.linalg.eigvalsh(c), 1e-6)
        logdet = float(np.sum(np.log(eigvals)))
    quad = float(e @ inv_c @ e)
    return 0.5 * (quad + float(logdet) + 3.0 * math.log(2.0 * math.pi))


def summarize_records(records: Sequence[Dict[str, Any]], reg_sigma_nll: float = 0.0) -> Dict[str, Any]:
    if not records:
        return {"n": 0}

    def _subset(recs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not recs:
            return {"n": 0, "mae_m": None, "median_m": None, "p95_m": None, "nll_3d": None}
        errs = np.array([float(np.linalg.norm(r["err"])) for r in recs], dtype=np.float64)
        nlls = np.array([gaussian_nll_3d(r["err"], r["cov"], reg_sigma_nll) for r in recs], dtype=np.float64)
        cov95 = np.array(
            [
                mahalanobis_score(r["err"], r["cov"], 0.0) <= math.sqrt(float(chi2.ppf(0.95, 3)))
                for r in recs
            ],
            dtype=np.float64,
        )
        return {
            "n": int(len(recs)),
            "mae_m": float(np.mean(errs)),
            "median_m": float(np.median(errs)),
            "p95_m": float(np.percentile(errs, 95.0)),
            "nll_3d": float(np.mean(nlls)),
            "coverage_95_ellipsoid_pct": float(100.0 * np.mean(cov95)),
        }

    floor_recs = [r for r in records if r["group"] == "floor"]
    elev_recs = [r for r in records if r["group"] == "elevated"]
    return {
        "all": _subset(records),
        "floor": _subset(floor_recs),
        "elevated": _subset(elev_recs),
    }


def evaluate_conformal_levels(
    cal: MondrianConformal3DCalibrator,
    records: Sequence[Dict[str, Any]],
    alphas: Sequence[float],
) -> Dict[str, Any]:
    e = np.asarray([r["err"] for r in records], dtype=np.float64)
    c = np.asarray([r["cov"] for r in records], dtype=np.float64)
    g = np.asarray([r["group"] for r in records], dtype=str)
    out: Dict[str, Any] = {}
    for alpha in alphas:
        a = float(alpha)
        ev = cal.evaluate(e, c, g, alpha=a)
        out[str(a)] = {
            "target_pct": 100.0 * (1.0 - a),
            "parametric_coverage_pct": ev["parametric_coverage_pct"],
            "parametric_mean_volume_m3": ev["parametric_mean_volume_m3"],
            "parametric_median_volume_m3": ev["parametric_median_volume_m3"],
            "global_coverage_pct": ev["coverage_pct"],
            "global_mean_volume_m3": ev["mean_volume_m3"],
            "global_median_volume_m3": ev["median_volume_m3"],
            "mondrian_coverage_pct": ev["mondrian_coverage_pct"],
            "mondrian_mean_volume_m3": ev["mondrian_mean_volume_m3"],
            "mondrian_median_volume_m3": ev["mondrian_median_volume_m3"],
            "per_group": ev["per_group"],
        }
    return out


def refine_xy_dsnt(
    est: DSNTUncertaintyEstimator,
    img_bgr: np.ndarray,
    box_xyxy: Sequence[float],
    kx0: float,
    ky0: float,
    blend: float,
) -> Tuple[float, float, Optional[np.ndarray]]:
    est.refine_blend = float(blend)
    u = est.estimate(img_bgr, box_xyxy, kx0, ky0)
    if u is None:
        return float(kx0), float(ky0), np.diag([2.5 ** 2, 2.5 ** 2])
    if u.refinement_applied:
        px, py = float(u.refined_xy[0]), float(u.refined_xy[1])
    else:
        px, py = float(kx0), float(ky0)
    cov2 = np.asarray(u.cov_2d_px, dtype=np.float64) if u.cov_2d_px is not None else np.diag([2.5 ** 2, 2.5 ** 2])
    return px, py, cov2


def load_v3_val_detected(pipe: FireCCTV4LayerPipeline) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, np.ndarray]]:
    rows = [
        json.loads(x)
        for x in (DS_V3 / "val.jsonl").read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    all_vis: List[Dict[str, Any]] = []
    det_items: List[Dict[str, Any]] = []
    imgs: Dict[str, np.ndarray] = {}
    for r in rows:
        if not r.get("fire_visible", True):
            continue
        sid = str(r["sample_id"])
        im_path = DS_V3 / str(r["image_path"]).replace("\\", "/")
        im = cv2.imread(str(im_path), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(f"Cannot read v3/val image: {im_path}")
        imgs[sid] = im
        cam = r["camera"]
        K = np.asarray(cam["K"], dtype=np.float64)
        R = np.asarray(cam["R_world_to_camera"], dtype=np.float64)
        C = np.asarray(cam["camera_position"], dtype=np.float64)
        n_cam = R[:, 2] / max(float(np.linalg.norm(R[:, 2])), 1e-12)
        height_m = float(C[2])
        gt_w = np.asarray(r["fire_xyz_world"], dtype=np.float64)
        gt_cam = R @ (gt_w - C)
        is_elev = str(r.get("fire_surface", "floor")) != "floor"
        base_rec = {
            "sample_id": sid,
            "scene_id": str(r["scene_id"]),
            "frame_index": int(r["frame_index"]),
            "domain": "v3_val",
            "W": int(r["image_size"][0]),
            "H": int(r["image_size"][1]),
            "surface_group": "elevated" if is_elev else "floor",
            "fire_surface": str(r.get("fire_surface", "floor")),
            "z_elev_gt_m": float(gt_w[2]) if is_elev else 0.0,
            "K": K,
            "R": R,
            "C": C,
            "n_cam": n_cam,
            "height_m": height_m,
            "gt_w": gt_w,
            "gt_cam": gt_cam,
        }
        all_vis.append(base_rec)
        dets = pipe.detect_layer1(im, conf_thr=0.50)
        if dets:
            d = max(dets, key=lambda x: x.conf)
            rec = dict(base_rec)
            rec.update({
                "kx": float(d.kx),
                "ky": float(d.ky),
                "conf": float(d.conf),
                "box_xyxy": [float(v) for v in d.box_xyxy],
            })
            det_items.append(rec)
    return all_vis, det_items, imgs


def localize_single_frame_split(
    items: Sequence[Dict[str, Any]],
    imgs: Dict[str, np.ndarray],
    priors: Optional[Dict[str, Any]],
    head: CCTVDirectLiftingHead,
    dsnt: DSNTUncertaintyEstimator,
    *,
    refine_blend: float,
    use_plane_mixture: bool,
    use_heteroscedastic_fusion: bool,
    use_fullstack_cov: bool,
    calib_cov: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for it in items:
        im = imgs[it["sample_id"]]
        kx_r, ky_r, cov2 = refine_xy_dsnt(
            dsnt, im, it["box_xyxy"], it["kx"], it["ky"], blend=refine_blend
        )
        prior = priors.get(it["scene_id"]) if priors is not None else None
        loc = CCTVGroundPlaneLocalizer(
            K=it["K"],
            height_m=it["height_m"],
            n_cam=it["n_cam"],
            lifting_head=head,
            elevation_prior=prior,
            use_plane_mixture=use_plane_mixture,
            use_heteroscedastic_fusion=use_heteroscedastic_fusion,
            use_fullstack_cov=use_fullstack_cov,
            calib_cov=calib_cov,
            temporal_mode="none",
        )
        res = loc.localize(
            kx_r,
            ky_r,
            box_xyxy=it["box_xyxy"],
            image_size=(it["W"], it["H"]),
            frame_bgr=im,
            cov_2d_px=cov2,
            use_temporal_filter=False,
        )
        if res is None or res.cov_3d_m is None:
            continue
        xyz = np.asarray(res.xyz_cam, dtype=np.float64)
        gt = np.asarray(it["gt_cam"], dtype=np.float64)
        records.append({
            "sample_id": it["sample_id"],
            "scene_id": it["scene_id"],
            "group": it["surface_group"],
            "xyz": xyz,
            "gt": gt,
            "err": xyz - gt,
            "cov": np.asarray(res.cov_3d_m, dtype=np.float64),
            "elev_prob": float(res.elev_prob),
            "z_elev_m": float(res.z_elev_m),
            "source": str(res.source),
        })
    return records


def run_temporal_exp_b(
    items: Sequence[Dict[str, Any]],
    imgs: Dict[str, np.ndarray],
    priors: Dict[str, Any],
    head_legacy: CCTVDirectLiftingHead,
    head_p5: CCTVDirectLiftingHead,
    dsnt_legacy: DSNTUncertaintyEstimator,
    dsnt_p5: DSNTUncertaintyEstimator,
    *,
    smoke_frame2: bool,
    mode: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    mode == 'M3-PreP5': legacy 3-out + v6 DSNT + use_fullstack_cov=False + post-hoc median lock bug.
    mode == 'M3-P5'   : Het-2S + MoP S1 + v7_pw b=1.0 + use_fullstack_cov=True + internal elev_median_window=3.
    """
    scenes: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in items:
        scenes[it["scene_id"]].append(it)
    for sc in scenes.values():
        sc.sort(key=lambda x: x["frame_index"])

    records: List[Dict[str, Any]] = []
    flips = 0
    smoke_errs: List[float] = []
    is_p5 = mode == "M3-P5"
    head = head_p5 if is_p5 else head_legacy
    dsnt = dsnt_p5 if is_p5 else dsnt_legacy
    blend = 1.0 if is_p5 else 0.0

    for scene_id, seq in sorted(scenes.items()):
        prior = priors.get(scene_id) if is_p5 else None
        first_it = seq[0]
        loc = CCTVGroundPlaneLocalizer(
            K=first_it["K"],
            height_m=first_it["height_m"],
            n_cam=first_it["n_cam"],
            lifting_head=head,
            elevation_prior=prior,
            use_plane_mixture=is_p5,
            use_heteroscedastic_fusion=is_p5,
            use_fullstack_cov=is_p5,
            temporal_mode="anisotropic_info",
            elev_median_window=3 if is_p5 else 0,
        )
        # Simulate pre-P5 post-hoc median lock buffer (mutating metadata AFTER xyz computed)
        posthoc_prob_hist: deque = deque(maxlen=3)
        posthoc_z_hist: deque = deque(maxlen=3)
        prev_is_elev: Optional[bool] = None

        for f_pos, it in enumerate(seq):
            loc.K = it["K"]
            loc.height_m = it["height_m"]
            loc.n_cam = it["n_cam"]
            im = imgs[it["sample_id"]]
            kx_in, ky_in = it["kx"], it["ky"]
            is_smoke = bool(smoke_frame2 and f_pos == 2)
            if is_smoke:
                im = apply_transient_smoke_blur(im, it["box_xyxy"])
                ky_in = max(float(it["box_xyxy"][1]), ky_in - 10.0)

            kx_r, ky_r, cov2 = refine_xy_dsnt(dsnt, im, it["box_xyxy"], kx_in, ky_in, blend=blend)
            # Pre-step filter state for innovation computation (Exp D)
            f_prev_mu = None
            f_prev_P = None
            if loc._aniso_filter is not None:
                f_prev_mu = loc._aniso_filter.state_xyz
                f_prev_P = loc._aniso_filter.state_cov

            res = loc.localize(
                kx_r,
                ky_r,
                box_xyxy=it["box_xyxy"],
                image_size=(it["W"], it["H"]),
                frame_bgr=im,
                cov_2d_px=cov2,
                use_temporal_filter=True,
            )
            if res is None or res.cov_3d_m is None:
                continue

            elev_prob_used = float(res.elev_prob)
            if not is_p5:
                posthoc_prob_hist.append(float(res.elev_prob))
                posthoc_z_hist.append(float(res.z_elev_m))
                elev_prob_used = float(np.median(list(posthoc_prob_hist)))
                # Intentionally does NOT recompute res.xyz_cam — reproducing the pre-P5 bug

            cur_is_elev = elev_prob_used >= float(head.elev_thresh)
            if prev_is_elev is not None and cur_is_elev != prev_is_elev:
                flips += 1
            prev_is_elev = cur_is_elev

            xyz = np.asarray(res.xyz_cam, dtype=np.float64)
            cov = np.asarray(res.cov_3d_m, dtype=np.float64)
            gt = np.asarray(it["gt_cam"], dtype=np.float64)
            err = xyz - gt
            err_norm = float(np.linalg.norm(err))
            if is_smoke:
                smoke_errs.append(err_norm)

            # Innovation Mahalanobis norm (unsupervised, no GT used)
            if f_prev_mu is not None and f_prev_P is not None:
                S_innov = ensure_spd(f_prev_P + cov, min_eig=1e-6)
                mahal_innov = mahalanobis_score(xyz - f_prev_mu, S_innov, reg_sigma=0.0)
            else:
                mahal_innov = 0.0

            records.append({
                "sample_id": it["sample_id"],
                "scene_id": scene_id,
                "f_pos": f_pos,
                "is_smoke": is_smoke,
                "group": it["surface_group"],
                "xyz": xyz,
                "gt": gt,
                "err": err,
                "cov": cov,
                "mahal_innov": float(mahal_innov),
            })

    stats = summarize_records(records)
    stats["smoke_frame_n"] = len(smoke_errs)
    stats["smoke_frame_mae_m"] = float(np.mean(smoke_errs)) if smoke_errs else None
    stats["floor_elev_flips"] = int(flips)
    return records, stats


def _canonical_two_floor_points(K: np.ndarray, n_cam: np.ndarray, height_m: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Select two well-separated floor points in camera view for Mode 3b Monte Carlo."""
    cx, cy = float(K[0, 2]), float(K[1, 2])
    fx, fy = float(K[0, 0]), float(K[1, 1])

    def _ray_floor(u: float, v: float) -> np.ndarray:
        d = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=np.float64)
        den = float(np.dot(n_cam, d))
        if den >= -0.05:
            den = -0.25
        return (-height_m / den) * d

    for v_frac in (0.78, 0.85, 0.90):
        uv1 = np.array([cx - 0.25 * fx, cy + (v_frac - 0.5) * 2.0 * fy * 0.5], dtype=np.float64)
        uv2 = np.array([cx + 0.25 * fx, cy + (v_frac - 0.5) * 2.0 * fy * 0.5], dtype=np.float64)
        X1 = _ray_floor(uv1[0], uv1[1])
        X2 = _ray_floor(uv2[0], uv2[1])
        if np.all(np.isfinite(X1)) and np.all(np.isfinite(X2)) and X1[2] > 0.5 and X2[2] > 0.5:
            return uv1, uv2, X1, X2
    uv1 = np.array([cx - 120.0, cy + 160.0], dtype=np.float64)
    uv2 = np.array([cx + 120.0, cy + 160.0], dtype=np.float64)
    return uv1, uv2, _ray_floor(uv1[0], uv1[1]), _ray_floor(uv2[0], uv2[1])


def run_exp_c_calib_cov(
    items: Sequence[Dict[str, Any]],
    imgs: Dict[str, np.ndarray],
    priors: Dict[str, Any],
    head_p5: CCTVDirectLiftingHead,
    dsnt_p5: DSNTUncertaintyEstimator,
    cal_p5: MondrianConformal3DCalibrator,
    n_trials: int = 10,
    seed: int = 2026,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    sigma_click_px = 2.0
    sigma_tape_m = 0.03
    sigma_height_m = 0.03

    # Pre-cache DSNT b=1.0 refined pixels and 2D covs
    refined_cache: Dict[str, Tuple[float, float, np.ndarray]] = {}
    for it in items:
        im = imgs[it["sample_id"]]
        refined_cache[it["sample_id"]] = refine_xy_dsnt(
            dsnt_p5, im, it["box_xyxy"], it["kx"], it["ky"], blend=1.0
        )

    recs_no: List[Dict[str, Any]] = []
    recs_yes: List[Dict[str, Any]] = []
    cal_fail = 0

    for it in items:
        K = it["K"]
        n_cam = it["n_cam"]
        h_true = it["height_m"]
        uv1, uv2, X1, X2 = _canonical_two_floor_points(K, n_cam, h_true)
        d1_true = float(math.sqrt(max(0.01, float(np.dot(X1, X1)) - h_true * h_true)))
        d2_true = float(math.sqrt(max(0.01, float(np.dot(X2, X2)) - h_true * h_true)))
        pair_true = float(np.linalg.norm(X1 - X2))
        kx_r, ky_r, cov2 = refined_cache[it["sample_id"]]
        im = imgs[it["sample_id"]]
        prior = priors.get(it["scene_id"])

        for _ in range(n_trials):
            uv1_n = uv1 + rng.normal(0.0, sigma_click_px, size=2)
            uv2_n = uv2 + rng.normal(0.0, sigma_click_px, size=2)
            h_n = max(1.0, h_true + float(rng.normal(0.0, sigma_height_m)))
            d1_n = max(0.3, d1_true + float(rng.normal(0.0, sigma_tape_m)))
            d2_n = max(0.3, d2_true + float(rng.normal(0.0, sigma_tape_m)))
            pair_n = max(0.2, pair_true + float(rng.normal(0.0, sigma_tape_m)))
            try:
                n_hat, K_hat, _, _, _, calib_cov = calibrate_from_two_floor_points(
                    uv1_n,
                    uv2_n,
                    K,
                    h_n,
                    d1_n,
                    d2_n,
                    pair_dist_m=pair_n,
                    return_cov=True,
                    sigma_tape_m=sigma_tape_m,
                    sigma_height_m=sigma_height_m,
                )
            except Exception:
                cal_fail += 1
                continue

            for use_cc, bucket in ((False, recs_no), (True, recs_yes)):
                loc = CCTVGroundPlaneLocalizer(
                    K=K_hat,
                    height_m=h_n,
                    n_cam=n_hat,
                    lifting_head=head_p5,
                    elevation_prior=prior,
                    use_plane_mixture=True,
                    use_heteroscedastic_fusion=True,
                    use_fullstack_cov=True,
                    calib_cov=calib_cov if use_cc else None,
                    temporal_mode="none",
                )
                res = loc.localize(
                    kx_r,
                    ky_r,
                    box_xyxy=it["box_xyxy"],
                    image_size=(it["W"], it["H"]),
                    frame_bgr=im,
                    cov_2d_px=cov2,
                    use_temporal_filter=False,
                )
                if res is None or res.cov_3d_m is None:
                    continue
                xyz = np.asarray(res.xyz_cam, dtype=np.float64)
                gt = np.asarray(it["gt_cam"], dtype=np.float64)
                bucket.append({
                    "group": it["surface_group"],
                    "err": xyz - gt,
                    "cov": np.asarray(res.cov_3d_m, dtype=np.float64),
                })

    return {
        "n_trials_per_sample": n_trials,
        "sigma_click_px": sigma_click_px,
        "sigma_tape_m": sigma_tape_m,
        "sigma_height_m": sigma_height_m,
        "cal_fail_count": int(cal_fail),
        "without_calib_cov": {
            "summary": summarize_records(recs_no),
            "conformal": evaluate_conformal_levels(cal_p5, recs_no, ALPHAS_EXP_CD),
        },
        "with_calib_cov": {
            "summary": summarize_records(recs_yes),
            "conformal": evaluate_conformal_levels(cal_p5, recs_yes, ALPHAS_EXP_CD),
        },
    }


def run_exp_d_online_conformal(
    smoke_records: Sequence[Dict[str, Any]],
    cal_p5: MondrianConformal3DCalibrator,
) -> Dict[str, Any]:
    e = np.asarray([r["err"] for r in smoke_records], dtype=np.float64)
    c = np.asarray([r["cov"] for r in smoke_records], dtype=np.float64)
    g = np.asarray([r["group"] for r in smoke_records], dtype=str)
    innovs = np.asarray([r["mahal_innov"] for r in smoke_records], dtype=np.float64)

    out: Dict[str, Any] = {}
    for alpha in ALPHAS_EXP_CD:
        a = float(alpha)
        ev_static = evaluate_conformal_levels(cal_p5, smoke_records, (a,))[str(a)]

        # 1) Unsupervised Innovation-Gated Guard (step_innovation)
        ctrl_innov = AdaptiveConformal3DController(
            cal_p5.sorted_aniso, target_alpha=a, gamma=0.05
        )
        qs_i, cov_i, vols_i = [], [], []
        for err, cov, grp, mi in zip(e, c, g, innovs):
            q_t = float(ctrl_innov.current_q())
            sc = mahalanobis_score(err, cov, REG_SIGMA_M)
            covered = bool(sc <= q_t)
            qs_i.append(q_t)
            cov_i.append(covered)
            vols_i.append(ellipsoid_volume_m3(cov, q_t, REG_SIGMA_M))
            ctrl_innov.step_innovation(float(mi), dof=3)

        # 2) Exact GT-Feedback ACI (step)
        ctrl_gt = AdaptiveConformal3DController(
            cal_p5.sorted_aniso, target_alpha=a, gamma=0.05
        )
        qs_g, cov_g, vols_g = [], [], []
        for err, cov in zip(e, c):
            sc = mahalanobis_score(err, cov, REG_SIGMA_M)
            st = ctrl_gt.step(sc)
            qs_g.append(float(st["q_t"]))
            cov_g.append(bool(st["covered"]))
            vols_g.append(ellipsoid_volume_m3(cov, float(st["q_t"]), REG_SIGMA_M))

        out[str(a)] = {
            "target_pct": 100.0 * (1.0 - a),
            "static_mondrian": {
                "coverage_pct": ev_static["mondrian_coverage_pct"],
                "mean_volume_m3": ev_static["mondrian_mean_volume_m3"],
                "median_volume_m3": ev_static["mondrian_median_volume_m3"],
                "mean_q_t": float(np.mean([cal_p5.group_q.get(grp, {}).get(a, cal_p5.q_aniso[a]) for grp in g])),
                "final_alpha_t": a,
            },
            "unsupervised_innovation_guard": {
                "coverage_pct": float(100.0 * np.mean(cov_i)),
                "mean_volume_m3": float(np.mean(vols_i)),
                "median_volume_m3": float(np.median(vols_i)),
                "mean_q_t": float(np.mean(qs_i)),
                "final_alpha_t": float(ctrl_innov.alpha_t),
            },
            "exact_gt_aci": {
                "coverage_pct": float(100.0 * np.mean(cov_g)),
                "mean_volume_m3": float(np.mean(vols_g)),
                "median_volume_m3": float(np.median(vols_g)),
                "mean_q_t": float(np.mean(qs_g)),
                "final_alpha_t": float(ctrl_gt.alpha_t),
            },
        }
    return out


def make_figure(result: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    fig.subplots_adjust(left=0.055, right=0.98, bottom=0.17, top=0.84, wspace=0.28)
    c_leg = "#7f8c8d"
    c_p5 = "#0072B2"
    c_inn = "#E69F00"
    c_aci = "#009E73"
    c_alt = "#D55E00"

    # Panel (A): Conformal Coverage & Volume (elevated @0.20 & @0.05, Legacy vs P5 Full-Stack)
    ax = axes[0]
    ea_v3_leg = result["exp_a_single_frame"]["v3_test"]["P4_Legacy"]["conformal"]
    ea_v3_p5 = result["exp_a_single_frame"]["v3_test"]["P5_FullStack"]["conformal"]
    elev_20_leg = ea_v3_leg["0.2"]["per_group"]["elevated"]["coverage_pct"]
    elev_20_p5 = ea_v3_p5["0.2"]["per_group"]["elevated"]["coverage_pct"]
    cov_05_leg = ea_v3_leg["0.05"]["mondrian_coverage_pct"]
    cov_05_p5 = ea_v3_p5["0.05"]["mondrian_coverage_pct"]
    vol_05_leg = ea_v3_leg["0.05"]["mondrian_median_volume_m3"]
    vol_05_p5 = ea_v3_p5["0.05"]["mondrian_median_volume_m3"]

    x = np.arange(2)
    w = 0.34
    b1 = ax.bar(x - w / 2, [elev_20_leg, cov_05_leg], w, color=c_leg, label="P4-Legacy")
    b2 = ax.bar(x + w / 2, [elev_20_p5, cov_05_p5], w, color=c_p5, label="P5-FullStack")
    ax.axhline(80.0, color="#555", ls=":", lw=1.0, xmin=0.0, xmax=0.5)
    ax.axhline(95.0, color="#555", ls="--", lw=1.0, xmin=0.5, xmax=1.0)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.text(
        0.5,
        0.04,
        f"@0.05 med vol: Legacy {vol_05_leg:.2f} -> P5 {vol_05_p5:.2f} m³",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.3,
        bbox=dict(fc="white", ec="#ccc", alpha=0.92),
    )
    ax.set_xticks(x, ["Elevated @0.20\n(target 80%)", "All @0.05\n(target 95%)"])
    ax.set_ylabel("Mondrian Coverage (%)")
    ax.set_ylim(0, 118)
    ax.set_title("(A) v3/test Conformal: Legacy vs P5", fontsize=10.5, pad=10)
    ax.legend(loc="upper left", frameon=False, fontsize=8)

    # Panel (B): Temporal + Smoke Shift MAE & NLL (M3-PreP5 vs M3-P5, plus Exp C calib_cov)
    ax = axes[1]
    eb_leg = result["exp_b_temporal"]["smoke"]["M3_PreP5"]["all"]
    eb_p5 = result["exp_b_temporal"]["smoke"]["M3_P5"]["all"]
    ec_no = result["exp_c_calib_cov"]["without_calib_cov"]["summary"]["all"]
    ec_yes = result["exp_c_calib_cov"]["with_calib_cov"]["summary"]["all"]

    labels_b = ["M3-PreP5\n(Smoke)", "M3-P5\n(Smoke)", "Mode3b\nno calib_cov", "Mode3b\n+calib_cov"]
    maes = [eb_leg["mae_m"], eb_p5["mae_m"], ec_no["mae_m"], ec_yes["mae_m"]]
    nlls = [eb_leg["nll_3d"], eb_p5["nll_3d"], ec_no["nll_3d"], ec_yes["nll_3d"]]
    xb = np.arange(len(labels_b))
    ax.bar(xb, maes, width=0.52, color=[c_leg, c_p5, c_alt, c_aci], alpha=0.9)
    for i, (m, nll) in enumerate(zip(maes, nlls)):
        ax.text(i, m + 0.02, f"{m:.3f}m\nNLL {nll:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(xb, labels_b, fontsize=7.5)
    ax.set_ylabel("3D All MAE (m)")
    ax.set_ylim(0, max(maes) * 1.38)
    ax.set_title("(B) Temporal Smoke & Mode 3b calib_cov", fontsize=10.5, pad=10)

    # Panel (C): Online Conformal under Smoke Shift (Exp D @ alpha=0.05)
    ax = axes[2]
    ed = result["exp_d_online_conformal"]["0.05"]
    names_d = ["Static\nMondrian", "Innovation\nGuard", "Exact GT\nACI"]
    keys_d = ["static_mondrian", "unsupervised_innovation_guard", "exact_gt_aci"]
    covs_d = [ed[k]["coverage_pct"] for k in keys_d]
    vols_d = [ed[k]["median_volume_m3"] for k in keys_d]
    xc = np.arange(3)
    bc = ax.bar(xc, covs_d, width=0.50, color=[c_leg, c_inn, c_aci])
    ax.axhline(95.0, color="#333", ls="--", lw=1.0, label="Target 95%")
    for i, (cv, vl) in enumerate(zip(covs_d, vols_d)):
        ax.text(i, cv + 1.5, f"{cv:.1f}%\n({vl:.2f} m³)", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(xc, names_d, fontsize=8)
    ax.set_ylabel("Coverage (%) under Smoke Shift")
    ax.set_ylim(0, 118)
    ax.set_title("(C) Online Conformal @0.05 (Smoke Shift)", fontsize=10.5, pad=10)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#ddd", fontsize=7.5)

    for a in axes:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
        a.grid(axis="y", ls="--", alpha=0.25)
        a.tick_params(labelsize=8)

    fig.suptitle(
        "Priority-5 Full-Stack Evaluation: Conformal Calibration, Temporal Median-Lock & Uncertainty Propagation",
        fontsize=11.8,
        y=0.95,
    )
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_CALIB_P5.parent.mkdir(parents=True, exist_ok=True)

    # Load shared models
    camera = CameraCalibrationProfile.from_fov(640, 640, 65.0, 2.8, 20.0)
    pipe = FireCCTV4LayerPipeline(SOUP_A50, camera, lifting_weights=None, conf_thr=0.50, num_threads=4)
    head_legacy = CCTVDirectLiftingHead(WEIGHTS_LEGACY)
    head_p5 = CCTVDirectLiftingHead(WEIGHTS_HETERO_2S)
    dsnt_v6 = DSNTUncertaintyEstimator(
        DEFAULT_DSNT_ONNX, calib_scale=0.65, disagreement_weight=0.30, sigma_min_px=1.5, refine_blend=0.0
    )
    dsnt_v7_pw = DSNTUncertaintyEstimator(
        V7_PW_ONNX, calib_scale=0.65, disagreement_weight=0.30, sigma_min_px=1.5, refine_blend=1.0
    )
    _ = PFireAdaptiveCorrector.load(DEFAULT_PFIRE_CORRECTOR_PATH)

    # 1) Load splits
    val_vis, val_det, val_imgs = load_v3_val_detected(pipe)
    v3_vis, v3_det, v3_imgs = load_v3_detected()
    xr_vis, xr_det, xr_imgs = load_xr6_detected()
    print(f"Loaded splits: v3/val={len(val_det)}/{len(val_vis)}, v3/test={len(v3_det)}/{len(v3_vis)}, XR-6={len(xr_det)}/{len(xr_vis)}")

    # Build priors
    val_priors, _ = build_v3_s1_priors(get_scene_reps(val_vis))
    v3_priors, _ = build_v3_s1_priors(get_scene_reps(v3_vis))
    xr_priors, _ = build_cached_depth_priors(
        CACHE_DEPTHART_ML,
        get_scene_reps(xr_vis),
        is_disparity=True,
        backend_name="DepthART-MNV4-S",
    )

    # ------------------------------------------------------------------
    # Step A: Fit P5 Full-Stack Mondrian Conformal 3D artifact on v3/val
    # ------------------------------------------------------------------
    val_recs_p5 = localize_single_frame_split(
        val_det,
        val_imgs,
        val_priors,
        head_p5,
        dsnt_v7_pw,
        refine_blend=1.0,
        use_plane_mixture=True,
        use_heteroscedastic_fusion=True,
        use_fullstack_cov=True,
    )
    cal_p5 = MondrianConformal3DCalibrator(reg_sigma_m=REG_SIGMA_M, min_group_size=8).fit(
        np.asarray([r["err"] for r in val_recs_p5], dtype=np.float64),
        np.asarray([r["cov"] for r in val_recs_p5], dtype=np.float64),
        [r["group"] for r in val_recs_p5],
        alphas=ALPHAS_EXP_A,
    )
    cal_p5.save_json(OUT_CALIB_P5)
    cal_legacy = MondrianConformal3DCalibrator.load_json(LEGACY_CALIB_PATH)
    print(f"[Step A] Saved P5 conformal calibrator to {OUT_CALIB_P5} (n_val={len(val_recs_p5)}, groups={cal_p5.group_counts})")

    # ------------------------------------------------------------------
    # Step B - Exp A: Single-Frame Full-Stack (v3/test & XR-6)
    # ------------------------------------------------------------------
    v3_p4 = localize_single_frame_split(
        v3_det, v3_imgs, None, head_legacy, dsnt_v6,
        refine_blend=0.0, use_plane_mixture=False, use_heteroscedastic_fusion=False, use_fullstack_cov=False,
    )
    v3_p5 = localize_single_frame_split(
        v3_det, v3_imgs, v3_priors, head_p5, dsnt_v7_pw,
        refine_blend=1.0, use_plane_mixture=True, use_heteroscedastic_fusion=True, use_fullstack_cov=True,
    )
    xr_p4 = localize_single_frame_split(
        xr_det, xr_imgs, None, head_legacy, dsnt_v6,
        refine_blend=0.0, use_plane_mixture=False, use_heteroscedastic_fusion=False, use_fullstack_cov=False,
    )
    xr_p5 = localize_single_frame_split(
        xr_det, xr_imgs, xr_priors, head_p5, dsnt_v7_pw,
        refine_blend=1.0, use_plane_mixture=True, use_heteroscedastic_fusion=True, use_fullstack_cov=True,
    )

    exp_a = {
        "evaluation_mode": "single_frame (use_temporal_filter=False)",
        "v3_test": {
            "n_common": len(v3_p5),
            "P4_Legacy": {
                "summary": summarize_records(v3_p4),
                "conformal": evaluate_conformal_levels(cal_legacy, v3_p4, ALPHAS_EXP_A),
            },
            "P5_FullStack": {
                "summary": summarize_records(v3_p5),
                "conformal": evaluate_conformal_levels(cal_p5, v3_p5, ALPHAS_EXP_A),
            },
        },
        "xr6": {
            "n_common": len(xr_p5),
            "P4_Legacy": {
                "summary": summarize_records(xr_p4),
                "conformal": evaluate_conformal_levels(cal_legacy, xr_p4, ALPHAS_EXP_A),
            },
            "P5_FullStack": {
                "summary": summarize_records(xr_p5),
                "conformal": evaluate_conformal_levels(cal_p5, xr_p5, ALPHAS_EXP_A),
            },
        },
    }

    # ------------------------------------------------------------------
    # Step B - Exp B: Temporal + Median-Lock Fix (Clean + Smoke @ f_pos==2)
    # ------------------------------------------------------------------
    _, b_clean_pre = run_temporal_exp_b(
        v3_det, v3_imgs, v3_priors, head_legacy, head_p5, dsnt_v6, dsnt_v7_pw, smoke_frame2=False, mode="M3-PreP5"
    )
    _, b_clean_p5 = run_temporal_exp_b(
        v3_det, v3_imgs, v3_priors, head_legacy, head_p5, dsnt_v6, dsnt_v7_pw, smoke_frame2=False, mode="M3-P5"
    )
    _, b_smoke_pre = run_temporal_exp_b(
        v3_det, v3_imgs, v3_priors, head_legacy, head_p5, dsnt_v6, dsnt_v7_pw, smoke_frame2=True, mode="M3-PreP5"
    )
    smoke_recs_p5, b_smoke_p5 = run_temporal_exp_b(
        v3_det, v3_imgs, v3_priors, head_legacy, head_p5, dsnt_v6, dsnt_v7_pw, smoke_frame2=True, mode="M3-P5"
    )
    exp_b = {
        "evaluation_mode": "temporal (anisotropic_info, v3/test sequences)",
        "clean": {"M3_PreP5": b_clean_pre, "M3_P5": b_clean_p5},
        "smoke": {"M3_PreP5": b_smoke_pre, "M3_P5": b_smoke_p5},
    }

    # ------------------------------------------------------------------
    # Step B - Exp C: Layer 2 calib_cov Propagation (Mode 3b Monte Carlo)
    # ------------------------------------------------------------------
    exp_c = run_exp_c_calib_cov(
        v3_det, v3_imgs, v3_priors, head_p5, dsnt_v7_pw, cal_p5, n_trials=10, seed=2026
    )

    # ------------------------------------------------------------------
    # Step B - Exp D: Online Conformal under Smoke Shift
    # ------------------------------------------------------------------
    exp_d = run_exp_d_online_conformal(smoke_recs_p5, cal_p5)

    result = {
        "meta": {
            "script": "experiments/cv_book_2d/benchmark_priority5_fullstack.py",
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "p5_conformal_artifact": str(OUT_CALIB_P5.relative_to(ROOT)),
            "legacy_conformal_artifact": str(LEGACY_CALIB_PATH.relative_to(ROOT)),
            "n_val_conformal_fit": len(val_recs_p5),
            "val_group_counts": cal_p5.group_counts,
        },
        "exp_a_single_frame": exp_a,
        "exp_b_temporal": exp_b,
        "exp_c_calib_cov": exp_c,
        "exp_d_online_conformal": exp_d,
    }
    OUT_JSON.write_text(json.dumps(_r(result, 4), indent=2), encoding="utf-8")
    make_figure(result)

    print("\n=== PRIORITY-5 FULL-STACK SUMMARY ===")
    for dom in ("v3_test", "xr6"):
        p4 = exp_a[dom]["P4_Legacy"]
        p5 = exp_a[dom]["P5_FullStack"]
        print(
            f"[Exp A | {dom} N={exp_a[dom]['n_common']}] "
            f"MAE: {p4['summary']['all']['mae_m']:.4f} -> {p5['summary']['all']['mae_m']:.4f} m | "
            f"NLL: {p4['summary']['all']['nll_3d']:.3f} -> {p5['summary']['all']['nll_3d']:.3f} | "
            f"Elev@0.20 cov: {p4['conformal']['0.2']['per_group']['elevated']['coverage_pct']:.1f}% -> {p5['conformal']['0.2']['per_group']['elevated']['coverage_pct']:.1f}% | "
            f"All@0.05 cov/medVol: {p4['conformal']['0.05']['mondrian_coverage_pct']:.1f}%/{p4['conformal']['0.05']['mondrian_median_volume_m3']:.3f} -> "
            f"{p5['conformal']['0.05']['mondrian_coverage_pct']:.1f}%/{p5['conformal']['0.05']['mondrian_median_volume_m3']:.3f} m3"
        )
    print(
        f"[Exp B | Smoke] M3-PreP5 MAE={b_smoke_pre['all']['mae_m']:.4f} NLL={b_smoke_pre['all']['nll_3d']:.3f} "
        f"smokeMAE={b_smoke_pre['smoke_frame_mae_m']:.4f} cov95={b_smoke_pre['all']['coverage_95_ellipsoid_pct']:.1f}% flips={b_smoke_pre['floor_elev_flips']} | "
        f"M3-P5 MAE={b_smoke_p5['all']['mae_m']:.4f} NLL={b_smoke_p5['all']['nll_3d']:.3f} "
        f"smokeMAE={b_smoke_p5['smoke_frame_mae_m']:.4f} cov95={b_smoke_p5['all']['coverage_95_ellipsoid_pct']:.1f}% flips={b_smoke_p5['floor_elev_flips']}"
    )
    cn = exp_c["without_calib_cov"]
    cy = exp_c["with_calib_cov"]
    print(
        f"[Exp C | Mode3b MC] NLL: {cn['summary']['all']['nll_3d']:.3f} -> {cy['summary']['all']['nll_3d']:.3f} | "
        f"cov95(param): {cn['summary']['all']['coverage_95_ellipsoid_pct']:.1f}% -> {cy['summary']['all']['coverage_95_ellipsoid_pct']:.1f}% | "
        f"Mondrian@0.05: {cn['conformal']['0.05']['mondrian_coverage_pct']:.1f}% -> {cy['conformal']['0.05']['mondrian_coverage_pct']:.1f}%"
    )
    for alpha in ("0.1", "0.05"):
        d = exp_d[alpha]
        print(
            f"[Exp D | alpha={alpha}] Static={d['static_mondrian']['coverage_pct']:.1f}%({d['static_mondrian']['median_volume_m3']:.2f}m3) | "
            f"InnovGuard={d['unsupervised_innovation_guard']['coverage_pct']:.1f}%({d['unsupervised_innovation_guard']['median_volume_m3']:.2f}m3, af={d['unsupervised_innovation_guard']['final_alpha_t']:.3f}) | "
            f"GT-ACI={d['exact_gt_aci']['coverage_pct']:.1f}%({d['exact_gt_aci']['median_volume_m3']:.2f}m3, af={d['exact_gt_aci']['final_alpha_t']:.3f})"
        )
    print(f"Saved: {OUT_JSON}\nSaved: {OUT_PNG}\nElapsed: {result['meta']['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()

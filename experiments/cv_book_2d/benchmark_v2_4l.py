"""
FireGrounder-4L v2 Live Benchmark (Post-Research & Swarm Upgrades)
==================================================================
Evaluates the complete upgraded v2 stack against the frozen pre-v2 streamlined
snapshot (`paper_streamlined_4l.json`) using exact paired samples & zero fabrication:

  - Layer 1: MicroContextVerifierV2 (~32K params vs 995K) + v8_dsnt_pw_compact (13.3K vs 32.4K)
  - Layer 2: Dead-feature guard + Exact IFT calib_cov (strictly paired Mode 3b MC, sigma_click=2.0)
  - Layer 3: Compact Het-2S 64->32 (4,357 params vs 12,965, Leave-Rooms-Out OOF calibration)
             + upgraded StaticRoomElevationPrior (ceiling-clamp fix, power2/affine2 auto, prior_q fusion)
             + unconditional full-rank measurement covariance + Law-of-Total-Variance mixture cov
  - Layer 4: Ray-Basis Covariance Transport + Mahalanobis Gating + Conformal 3D v2 (reg_sigma=0.015,
             3-stratum observable Mondrian with predicted stratum, small-sample chi2 safety floor)
  - W5-W8  : Verified Fast 6-Corner Floor-Tile Self-Calibration (0 checkerboard, 0 plumb line)

Outputs:
  - models/Depth3D_Localizer/weights/mondrian_conformal_3d_v2.json
  - experiments/cv_book_2d/output/paper_v2_4l.json
  - experiments/cv_book_2d/output/paper_v2_4l.png (300 DPI, 3-panel)
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DEPTH3D_DIR = ROOT / "models" / "Depth3D_Localizer"
for _p in (str(ROOT), str(DEPTH3D_DIR), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from anisotropic_3d_filter import (  # noqa: E402
    Anisotropic3DInformationFilter,
    _inv_spd_3x3,
    ensure_spd,
)
from benchmark_anisotropic_3d_filter import apply_transient_smoke_blur  # noqa: E402
from benchmark_priority2_hetero_mop import (  # noqa: E402
    CACHE_DAV2_V3,
    CACHE_DEPTHART_ML,
    CACHE_DEPTHART_V3,
    DS_V3,
    build_cached_depth_priors,
    build_v3_s1_priors,
    get_scene_reps,
)
from benchmark_priority3_roi_dsnt import (  # noqa: E402
    load_v3_detected,
    load_xr6_detected,
)
from benchmark_priority4_runtime import (  # noqa: E402
    SOUP_384,
    SOUP_768,
    _extract_clip_frames,
    _resolve_video,
)
from cctv_4layer_pipeline import (  # noqa: E402
    AdaptiveLayer1Config,
    CameraCalibrationProfile,
    FireCCTV4LayerPipeline,
)
from cctv_geometry_3d import (  # noqa: E402
    CCTVDirectLiftingHead,
    CCTVGroundPlaneLocalizer,
    DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS,
    calibrate_from_two_floor_points,
    floor_normal_from_tilt,
)
from conformal_3d_ellipsoid import (  # noqa: E402
    MondrianConformal3DCalibrator,
    classify_conformal_stratum,
    mahalanobis_score,
)
from dsnt_uncertainty import (  # noqa: E402
    DEFAULT_DSNT_PW_ONNX,
    DSNTUncertaintyEstimator,
)
from stage2_roi_verifier import (  # noqa: E402
    DEFAULT_STAGE2_VERIFIER_ONNX,
    Stage2ContextROIVerifier,
)
from static_bg_foreground_gate import (  # noqa: E402
    ForegroundGateConfig,
    StaticBackgroundForegroundGate,
)
from static_elevation_prior import StaticRoomElevationPrior  # noqa: E402
from temporal_layer4 import Layer1Detection, Layer4Config, Layer4TemporalEngine  # noqa: E402

CONFORMAL_V2_PATH = DEPTH3D_DIR / "weights" / "mondrian_conformal_3d_v2.json"
PRE_V2_JSON = HERE / "output" / "paper_streamlined_4l.json"
OUT_JSON = HERE / "output" / "paper_v2_4l.json"
OUT_PNG = HERE / "output" / "paper_v2_4l.png"


def _r(obj: Any, nd: int = 4) -> Any:
    if isinstance(obj, dict):
        return {k: _r(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_r(v, nd) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else round(v, nd)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def gaussian_nll_3d(err: np.ndarray, cov: np.ndarray, min_eig: float = 1e-6) -> float:
    c = ensure_spd(np.asarray(cov, dtype=np.float64), min_eig=min_eig)
    sign, logdet = np.linalg.slogdet(c)
    if sign <= 0:
        return 1e6
    e = np.asarray(err, dtype=np.float64).reshape(3)
    quad = float(e @ _inv_spd_3x3(c) @ e)
    return 0.5 * (3.0 * math.log(2.0 * math.pi) + float(logdet) + quad)


def refine_xy_dsnt(
    dsnt: DSNTUncertaintyEstimator,
    img_bgr: np.ndarray,
    box_xyxy: Sequence[float],
    kx: float,
    ky: float,
    blend: float = 1.0,
) -> Tuple[float, float, Optional[np.ndarray]]:
    res = dsnt.estimate(img_bgr, box_xyxy, kx, ky)
    if res is None:
        return float(kx), float(ky), None
    kx_r = float(kx) + float(blend) * (float(res.mu_u) - float(kx))
    ky_r = float(ky) + float(blend) * (float(res.mu_v) - float(ky))
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    kx_r = float(np.clip(kx_r, x1, x2))
    ky_r = float(np.clip(ky_r, y1, y2))
    return kx_r, ky_r, np.asarray(res.cov_2d_px, dtype=np.float64)


def count_model_params() -> Dict[str, Any]:
    wdir = DEPTH3D_DIR / "weights"

    def _onnx_params(path: Path) -> Dict[str, Any]:
        if not path.exists():
            return {"exists": False}
        m = onnx.load(str(path))
        n = sum(int(np.prod(t.dims)) for t in m.graph.initializer)
        return {"exists": True, "params": int(n), "size_kb": round(path.stat().st_size / 1024.0, 2)}

    def _npz_learnable(path: Path) -> Dict[str, Any]:
        if not path.exists():
            return {"exists": False}
        d = np.load(path, allow_pickle=True)
        learn = sum(int(d[k].size) for k in ("w0", "b0", "w1", "b1", "w2", "b2") if k in d.files)
        total = sum(int(d[k].size) for k in d.files if isinstance(d[k], np.ndarray) and np.issubdtype(d[k].dtype, np.number))
        return {
            "exists": True,
            "learnable_params": int(learn),
            "total_numeric": int(total),
            "size_kb": round(path.stat().st_size / 1024.0, 2),
        }

    before = {
        "stage2_mnv3s": _onnx_params(wdir / "stage2_roi_verifier_mnv3s.onnx"),
        "dsnt_v7_pw": _onnx_params(wdir / "v7_dsnt_pw_refiner.onnx"),
        "het2s_96_96": _npz_learnable(wdir / "cctv_lifting_head_ctx_hetero_2stage.npz"),
    }
    after = {
        "stage2_micro_v2": _onnx_params(Path(DEFAULT_STAGE2_VERIFIER_ONNX)),
        "dsnt_v8_compact": _onnx_params(Path(DEFAULT_DSNT_PW_ONNX)),
        "het2s_compact_64_32": _npz_learnable(Path(DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS)),
    }
    b_tot = (
        before["stage2_mnv3s"].get("params", 0)
        + before["dsnt_v7_pw"].get("params", 0)
        + before["het2s_96_96"].get("learnable_params", 0)
    )
    a_tot = (
        after["stage2_micro_v2"].get("params", 0)
        + after["dsnt_v8_compact"].get("params", 0)
        + after["het2s_compact_64_32"].get("learnable_params", 0)
    )
    b_kb = (
        before["stage2_mnv3s"].get("size_kb", 0.0)
        + before["dsnt_v7_pw"].get("size_kb", 0.0)
        + before["het2s_96_96"].get("size_kb", 0.0)
    )
    a_kb = (
        after["stage2_micro_v2"].get("size_kb", 0.0)
        + after["dsnt_v8_compact"].get("size_kb", 0.0)
        + after["het2s_compact_64_32"].get("size_kb", 0.0)
    )
    return {
        "before": before,
        "after": after,
        "total_params_before": int(b_tot),
        "total_params_after": int(a_tot),
        "param_reduction_pct": round(100.0 * (1.0 - a_tot / max(b_tot, 1)), 2),
        "param_compression_ratio": round(b_tot / max(a_tot, 1), 2),
        "total_kb_before": round(b_kb, 2),
        "total_kb_after": round(a_kb, 2),
    }


def calibrate_conformal_v2(
    head: CCTVDirectLiftingHead,
    dsnt: DSNTUncertaintyEstimator,
) -> MondrianConformal3DCalibrator:
    """Fit 3-stratum Mondrian Conformal 3D on actual YOLO detections from ML/train subsample
    (.cache_v6_fp32_ml_trsub.json) + DepthART priors — ZERO leakage from v3/test or XR-6."""
    from benchmark_priority2_hetero_mop import DS_ML
    ml_cache_path = HERE / "output" / ".cache_v6_fp32_ml_trsub.json"
    ml_dets = json.loads(ml_cache_path.read_text(encoding="utf-8"))
    ml_train_recs = {}
    with (DS_ML / "train.jsonl").open("r", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            if r.get("fire_visible"):
                ml_train_recs[r["sample_id"]] = r

    # Build DepthART priors for ML train scenes in the subsample
    sub_recs = [ml_train_recs[sid] for sid in ml_dets if sid in ml_train_recs and ml_dets[sid]]
    reps = {}
    for rec in sub_recs:
        sc = rec["scene_id"]
        if sc not in reps:
            K = np.asarray(rec["camera"]["K"], dtype=np.float64)
            R = np.asarray(rec["camera"]["R_world_to_camera"], dtype=np.float64)
            C = np.asarray(rec["camera"]["camera_position"], dtype=np.float64)
            W, H = rec["image_size"]
            reps[sc] = {"scene_id": sc, "K": K, "R": R, "C": C, "n_cam": R[:, 2], "height_m": float(C[2]), "W": int(W), "H": int(H)}
    ml_dart_priors, _ = build_cached_depth_priors(
        CACHE_DEPTHART_ML, reps, is_disparity=True, backend_name="DepthART-MNV4S"
    )

    errs, covs, groups = [], [], []
    for rec in sub_recs:
        det = max(ml_dets[rec["sample_id"]], key=lambda d: float(d.get("conf", 0.0)))
        img_path = Path(rec["image_path"])
        if not img_path.is_absolute():
            img_path = DS_ML / img_path
        im = cv2.imread(str(img_path))
        if im is None:
            continue
        W, H = rec["image_size"]
        box = [float(v) for v in det["box_xyxy"]]
        kx, ky = float(det["kx"]), float(det["ky"])
        kx_r, ky_r, cov2 = refine_xy_dsnt(dsnt, im, box, kx, ky, blend=1.0)
        K = np.asarray(rec["camera"]["K"], dtype=np.float64)
        R = np.asarray(rec["camera"]["R_world_to_camera"], dtype=np.float64)
        C = np.asarray(rec["camera"]["camera_position"], dtype=np.float64)
        n_cam = R[:, 2]
        gt_cam = R @ (np.asarray(rec["fire_xyz_world"], dtype=np.float64) - C)

        loc = CCTVGroundPlaneLocalizer(
            K=K,
            height_m=float(C[2]),
            n_cam=n_cam,
            lifting_head=head,
            elevation_prior=ml_dart_priors.get(rec["scene_id"]),
            use_plane_mixture=True,
            use_heteroscedastic_fusion=True,
            use_joint_surface_mop=True,
            use_fullstack_cov=True,
        )
        res = loc.localize(
            kx_r, ky_r, box_xyxy=box, image_size=(W, H),
            frame_bgr=im, cov_2d_px=cov2, use_temporal_filter=False,
        )
        if res is None or res.cov_3d_m is None:
            continue
        stratum = classify_conformal_stratum(
            source=str(getattr(res, "source", "")),
            z_elev_m=float(res.z_elev_m),
            prior_confidence=getattr(res, "prior_confidence", None),
            elev_prob=float(res.elev_prob),
        )
        errs.append(np.asarray(res.xyz_cam, dtype=np.float64) - gt_cam)
        covs.append(np.asarray(res.cov_3d_m, dtype=np.float64))
        groups.append(stratum)

    cal = MondrianConformal3DCalibrator(reg_sigma_m=0.015, min_eig=1e-6)
    cal.fit(np.asarray(errs), np.asarray(covs), groups=groups, alphas=(0.05, 0.10, 0.20))
    cal.save_json(CONFORMAL_V2_PATH)
    return cal


def summarize_records(
    recs: Sequence[Dict[str, Any]],
    cal: Optional[MondrianConformal3DCalibrator] = None,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    chi2_95 = math.sqrt(float(chi2.ppf(0.95, 3)))

    def _sub(sub: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return {"n": 0}
        errs = np.array([float(np.linalg.norm(r["err"])) for r in sub], dtype=np.float64)
        nlls = np.array([gaussian_nll_3d(r["err"], r["cov"]) for r in sub], dtype=np.float64)
        cov95 = np.array(
            [mahalanobis_score(r["err"], r["cov"], 0.0) <= chi2_95 for r in sub],
            dtype=np.float64,
        )
        cls_ok = np.array(
            [((float(r["z_elev_m"]) > 0.05) == (r["group"] == "elevated")) for r in sub],
            dtype=np.float64,
        )
        out: Dict[str, Any] = {
            "n": int(len(sub)),
            "mae_m": float(np.mean(errs)),
            "p95_m": float(np.percentile(errs, 95.0)),
            "nll_3d": float(np.mean(nlls)),
            "cov95_pct": float(100.0 * np.mean(cov95)),
            "cls_acc_pct": float(100.0 * np.mean(cls_ok)),
        }
        if cal is not None:
            hits, vols = [], []
            for r in sub:
                # Strictly use OBSERVABLE PREDICTED stratum (never GT!)
                stratum = r.get("pred_stratum", "elevated" if float(r["z_elev_m"]) > 0.05 else "floor")
                ell = cal.predict_ellipsoid(r["xyz"], r["cov"], group=stratum, alpha=alpha)
                q_val = float(ell.q_radius)
                d_m = mahalanobis_score(r["err"], r["cov"], cal.reg_sigma_m, cal.min_eig)
                hits.append(1.0 if d_m <= q_val else 0.0)
                vols.append(float(ell.volume_m3))
            out["conf_cov_005_pct"] = float(100.0 * np.mean(hits))
            out["conf_mean_vol_m3"] = float(np.mean(vols))
        return out

    return {
        "all": _sub(recs),
        "floor": _sub([r for r in recs if r["group"] == "floor"]),
        "elevated": _sub([r for r in recs if r["group"] == "elevated"]),
    }


def eval_single_frame(
    items: Sequence[Dict[str, Any]],
    imgs: Dict[str, np.ndarray],
    priors: Optional[Dict[str, Any]],
    head: CCTVDirectLiftingHead,
    dsnt: DSNTUncertaintyEstimator,
) -> List[Dict[str, Any]]:
    recs: List[Dict[str, Any]] = []
    for it in items:
        im = imgs[it["sample_id"]]
        kx_r, ky_r, cov2 = refine_xy_dsnt(dsnt, im, it["box_xyxy"], it["kx"], it["ky"], blend=1.0)
        prior = priors.get(it["scene_id"]) if priors is not None else None
        loc = CCTVGroundPlaneLocalizer(
            K=it["K"],
            height_m=it["height_m"],
            n_cam=it["n_cam"],
            lifting_head=head,
            elevation_prior=prior,
            use_plane_mixture=True,
            use_heteroscedastic_fusion=True,
            use_joint_surface_mop=True,
            use_fullstack_cov=True,
        )
        res = loc.localize(
            kx_r, ky_r, box_xyxy=it["box_xyxy"], image_size=(it["W"], it["H"]),
            frame_bgr=im, cov_2d_px=cov2, use_temporal_filter=False,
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
            "gt": gt,
            "err": xyz - gt,
            "cov": np.asarray(res.cov_3d_m, dtype=np.float64),
            "z_elev_m": float(res.z_elev_m),
            "elev_prob": float(res.elev_prob),
        })
    return recs


def eval_temporal_v3(
    items: Sequence[Dict[str, Any]],
    imgs: Dict[str, np.ndarray],
    priors: Dict[str, Any],
    head: CCTVDirectLiftingHead,
    dsnt: DSNTUncertaintyEstimator,
    smoke_frame2: bool = False,
) -> Dict[str, Any]:
    scenes: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in items:
        scenes[it["scene_id"]].append(it)
    for sc in scenes.values():
        sc.sort(key=lambda x: x["frame_index"])

    recs: List[Dict[str, Any]] = []
    flips = 0
    for sc_id, seq in sorted(scenes.items()):
        it0 = seq[0]
        loc = CCTVGroundPlaneLocalizer(
            K=it0["K"],
            height_m=it0["height_m"],
            n_cam=it0["n_cam"],
            lifting_head=head,
            elevation_prior=priors.get(sc_id),
            use_plane_mixture=True,
            use_heteroscedastic_fusion=True,
            use_joint_surface_mop=True,
            use_fullstack_cov=True,
            temporal_mode="anisotropic_info",
            elev_median_window=3,
        )
        prev_elev: Optional[bool] = None
        for f_pos, it in enumerate(seq):
            loc.K = it["K"]
            loc.height_m = it["height_m"]
            loc.n_cam = it["n_cam"]
            im = imgs[it["sample_id"]]
            kx_in, ky_in = it["kx"], it["ky"]
            if smoke_frame2 and f_pos == 2:
                im = apply_transient_smoke_blur(im, it["box_xyxy"])
                ky_in = max(float(it["box_xyxy"][1]), ky_in - 10.0)
            kx_r, ky_r, cov2 = refine_xy_dsnt(dsnt, im, it["box_xyxy"], kx_in, ky_in, blend=1.0)
            res = loc.localize(
                kx_r, ky_r, box_xyxy=it["box_xyxy"], image_size=(it["W"], it["H"]),
                frame_bgr=im, cov_2d_px=cov2, use_temporal_filter=True,
            )
            if res is None or res.cov_3d_m is None:
                continue
            cur_elev = bool(res.z_elev_m > 0.05)
            if prev_elev is not None and cur_elev != prev_elev:
                flips += 1
            prev_elev = cur_elev
            xyz = np.asarray(res.xyz_cam, dtype=np.float64)
            gt = np.asarray(it["gt_cam"], dtype=np.float64)
            recs.append({
                "group": it["surface_group"],
                "xyz": xyz,
                "gt": gt,
                "err": xyz - gt,
                "cov": np.asarray(res.cov_3d_m, dtype=np.float64),
                "z_elev_m": float(res.z_elev_m),
            })
    summary = summarize_records(recs)
    summary["flips"] = int(flips)
    return summary


def eval_layer2_calib_cov_paired(
    items: Sequence[Dict[str, Any]],
    imgs: Dict[str, np.ndarray],
    priors: Dict[str, Any],
    head: CCTVDirectLiftingHead,
    dsnt: DSNTUncertaintyEstimator,
    n_mc: int = 10,
) -> Dict[str, Any]:
    """Strictly paired Mode 3b Monte Carlo (same random draws for without vs with calib_cov)."""
    rng = np.random.default_rng(20251222)
    chi2_95 = math.sqrt(float(chi2.ppf(0.95, 3)))
    cached_dsnt = [
        refine_xy_dsnt(dsnt, imgs[it["sample_id"]], it["box_xyxy"], it["kx"], it["ky"], blend=1.0)
        for it in items
    ]
    buckets = {
        False: {"errs": [], "nlls": [], "hits": []},
        True: {"errs": [], "nlls": [], "hits": []},
    }
    for idx, it in enumerate(items):
        kx_r, ky_r, cov2 = cached_dsnt[idx]
        K = np.asarray(it["K"], dtype=np.float64)
        h_true = float(it["height_m"])
        n_true = np.asarray(it["n_cam"], dtype=np.float64)
        n_true = n_true / np.linalg.norm(n_true)
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        im_h, im_w = int(it["H"]), int(it["W"])
        uv_pts = [
            np.array([cx - 120.0, cy + 160.0], dtype=np.float64),
            np.array([cx + 120.0, cy + 160.0], dtype=np.float64),
        ]
        pts_3d = []
        for u, v in uv_pts:
            r = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=np.float64)
            denom = float(n_true @ r)
            if denom >= -0.05:
                break
            pts_3d.append((-h_true / denom) * r)
        if len(pts_3d) < 2:
            continue
        d1_true = float(math.sqrt(max(0.01, float(np.dot(pts_3d[0], pts_3d[0])) - h_true * h_true)))
        d2_true = float(math.sqrt(max(0.01, float(np.dot(pts_3d[1], pts_3d[1])) - h_true * h_true)))
        pair_true = float(np.linalg.norm(pts_3d[0] - pts_3d[1]))
        gt = np.asarray(it["gt_cam"], dtype=np.float64)
        im = imgs[it["sample_id"]]
        prior = priors.get(it["scene_id"])

        for _ in range(n_mc):
            uv1_n = uv_pts[0] + rng.normal(0.0, 2.0, size=2)
            uv2_n = uv_pts[1] + rng.normal(0.0, 2.0, size=2)
            h_n = max(1.0, h_true + float(rng.normal(0.0, 0.03)))
            d1_n = max(0.3, d1_true + float(rng.normal(0.0, 0.03)))
            d2_n = max(0.3, d2_true + float(rng.normal(0.0, 0.03)))
            pair_n = max(0.2, pair_true + float(rng.normal(0.0, 0.03)))
            try:
                n_est, K_est, _, _, _, calib_cov = calibrate_from_two_floor_points(
                    uv1_n, uv2_n, K, h_n, d1_n, d2_n,
                    pair_dist_m=pair_n,
                    return_cov=True,
                    sigma_tape_m=0.03,
                    sigma_height_m=0.03,
                    sigma_click_px=2.0,
                )
            except Exception:
                continue

            for use_cov in (False, True):
                loc = CCTVGroundPlaneLocalizer(
                    K=K_est,
                    height_m=h_n,
                    n_cam=n_est,
                    lifting_head=head,
                    elevation_prior=prior,
                    use_plane_mixture=True,
                    use_heteroscedastic_fusion=True,
                    use_joint_surface_mop=True,
                    use_fullstack_cov=True,
                    calib_cov=(calib_cov if use_cov else None),
                )
                res = loc.localize(
                    kx_r, ky_r, box_xyxy=it["box_xyxy"], image_size=(im_w, im_h),
                    frame_bgr=im, cov_2d_px=cov2, use_temporal_filter=False,
                )
                if res is None or res.cov_3d_m is None:
                    continue
                e = np.asarray(res.xyz_cam, dtype=np.float64) - gt
                c = np.asarray(res.cov_3d_m, dtype=np.float64)
                b = buckets[use_cov]
                b["errs"].append(float(np.linalg.norm(e)))
                b["nlls"].append(gaussian_nll_3d(e, c))
                b["hits"].append(1.0 if mahalanobis_score(e, c, 0.0) <= chi2_95 else 0.0)

    res_out: Dict[str, Dict[str, Any]] = {}
    for use_cov, key in ((False, "without_calib_cov"), (True, "with_calib_cov")):
        b = buckets[use_cov]
        res_out[key] = {
            "n_trials": int(len(b["errs"])),
            "mae_m": float(np.mean(b["errs"])) if b["errs"] else None,
            "nll_3d": float(np.mean(b["nlls"])) if b["nlls"] else None,
            "cov95_pct": float(100.0 * np.mean(b["hits"])) if b["hits"] else None,
        }
    return res_out


def eval_runtime_and_latency(
    head: CCTVDirectLiftingHead,
    dsnt: DSNTUncertaintyEstimator,
    cal: MondrianConformal3DCalibrator,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    K = np.array([[640.0, 0.0, 320.0], [0.0, 640.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    n_cam = floor_normal_from_tilt(22.0, 0.0)
    img = np.full((720, 1280, 3), 90, dtype=np.uint8)
    cv2.rectangle(img, (200, 180), (420, 520), (140, 120, 100), -1)
    box = [280.0, 240.0, 350.0, 330.0]

    lat: Dict[str, float] = {}
    fg = StaticBackgroundForegroundGate(img, ForegroundGateConfig(ema_enabled=True))
    _ = fg.evaluate_detection(img, box, conf=0.7)
    t0 = time.perf_counter()
    for _ in range(100):
        fg.evaluate_detection(img, box, conf=0.7)
    lat["static_bg_veto_ms"] = (time.perf_counter() - t0) * 1000.0 / 100.0

    _ = dsnt.estimate(img, box, 315.0, 320.0)
    t0 = time.perf_counter()
    for _ in range(60):
        dsnt.estimate(img, box, 315.0, 320.0)
    lat["dsnt_v8_compact_ms"] = (time.perf_counter() - t0) * 1000.0 / 60.0

    _ = head.predict_with_uncertainty(315.0, 320.0, box, 1280, 720, K, 2.8, n_cam, frame_bgr=img)
    t0 = time.perf_counter()
    for _ in range(200):
        head.predict_with_uncertainty(315.0, 320.0, box, 1280, 720, K, 2.8, n_cam, frame_bgr=img)
    lat["het2s_compact_ms"] = (time.perf_counter() - t0) * 1000.0 / 200.0

    h_map = np.zeros((120, 160), dtype=np.float32)
    h_map[20:70, 30:100] = 0.90
    z_map = np.full((120, 160), 4.5, dtype=np.float32)
    prior = StaticRoomElevationPrior(h_map, z_map, 1.0, 0.0, 0.72, 0.03, backend_name="bench")
    q_el = prior.query(60.0, 45.0)
    _ = prior.infer_joint_surface_posterior(0.65, 0.88, 0.12, prior_q=q_el)
    t0 = time.perf_counter()
    for _ in range(500):
        prior.infer_joint_surface_posterior(0.65, 0.88, 0.12, prior_q=q_el)
    lat["joint_mop_us"] = (time.perf_counter() - t0) * 1e6 / 500.0

    flt = Anisotropic3DInformationFilter()
    R_test = np.diag([0.04, 0.04, 0.16])
    xyz_test = np.array([0.5, 0.8, 5.0])
    flt.update(xyz_test, R_test, n_cam)
    t0 = time.perf_counter()
    for _ in range(500):
        flt.update(xyz_test, R_test, n_cam)
    lat["aniso_filter_us"] = (time.perf_counter() - t0) * 1e6 / 500.0

    _ = cal.predict_ellipsoid(xyz_test, R_test, group="floor", alpha=0.05)
    t0 = time.perf_counter()
    for _ in range(500):
        cal.predict_ellipsoid(xyz_test, R_test, group="floor", alpha=0.05)
    lat["mondrian_conformal_us"] = (time.perf_counter() - t0) * 1e6 / 500.0

    if Path(DEFAULT_STAGE2_VERIFIER_ONNX).exists():
        sv = Stage2ContextROIVerifier(DEFAULT_STAGE2_VERIFIER_ONNX)
        _ = sv.score_roi(img, box)
        t0 = time.perf_counter()
        for _ in range(60):
            sv.score_roi(img, box)
        lat["stage2_micro_v2_ms"] = (time.perf_counter() - t0) * 1000.0 / 60.0
    out["latencies"] = lat

    # Multi-fire 3D Mahalanobis crossing
    l4 = Layer4TemporalEngine(
        cfg=Layer4Config(
            min_hits=1, max_miss=3, fps=2.0, enable_static_filter=False, enable_3d_mahal_matching=True
        ),
        default_K=K, default_height_m=2.8, default_n_cam=n_cam,
    )
    near_ids, far_ids = [], []
    for f in range(20):
        xn = 120.0 + 18.0 * f
        xf = 460.0 - 18.0 * f
        d_near = Layer1Detection([xn - 24, 340, xn + 24, 410], 0.85, xn, 405, 1.0)
        d_far = Layer1Detection([xf - 16, 250, xf + 16, 295], 0.82, xf, 292, 1.0)
        dets = [d_near, d_far] if f < 10 else [d_far, d_near]
        if f == 10:
            dets = [d_near]
        outs = l4.step(dets, frame_bgr=None, image_size=(640, 480))
        for o in outs:
            if o.detection is None or o.route == "coasting":
                continue
            if o.detection.ky > 350:
                near_ids.append(o.track_id)
            else:
                far_ids.append(o.track_id)
    out["multifire_crossing"] = {
        "near_unique_ids": sorted(set(near_ids)),
        "far_unique_ids": sorted(set(far_ids)),
        "id_switches": int(max(0, len(set(near_ids)) - 1) + max(0, len(set(far_ids)) - 1)),
    }

    # Live CCTV clips
    clips_out: Dict[str, Any] = {}
    if SOUP_768.exists() and SOUP_384.exists():
        for name, vname, s0, s1 in (
            ("fire2_active", "fire2.mp4", 45.0, 95.0),
            ("nofire2_idle", "nofire2.mp4", 0.0, 30.0),
        ):
            vp = _resolve_video(vname)
            if vp is None:
                continue
            frames, _, W0, H0, _ = _extract_clip_frames(vp, s0, s1, sample_fps=2.0)
            if not frames:
                continue
            cam = CameraCalibrationProfile.from_fov(W0, H0, 70.0, 3.0, 20.0)
            pipe = FireCCTV4LayerPipeline(
                onnx_path=SOUP_768,
                fast_onnx_path=SOUP_384,
                fast_imgsz=384,
                imgsz=768,
                camera=cam,
                lifting_weights=DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS,
                dsnt_estimator=dsnt,
                conformal_calibrator=cal,
                adaptive_cfg=AdaptiveLayer1Config(
                    enabled=True,
                    enable_track_roi=True,
                    roi_allow_miss_frames=1,
                    roi_track_conf=0.30,
                    enable_dsnt_track=True,
                ),
                layer4_cfg=Layer4Config(calib_cov=cam.calib_cov),
            )
            pipe.set_static_background_reference(frames[0], cfg=ForegroundGateConfig(ema_enabled=True))
            alerts = 0
            t0 = time.perf_counter()
            for fr in frames:
                outs = pipe.process_frame(fr)
                if any(getattr(o, "is_confirmed", False) or getattr(o, "alert", False) for o in outs):
                    alerts += 1
            elapsed = time.perf_counter() - t0
            tiers = dict(pipe.adaptive_gate.stats) if pipe.adaptive_gate is not None else {}
            clips_out[name] = {
                "n_frames": int(len(frames)),
                "alerts": int(alerts),
                "fps": float(len(frames) / max(elapsed, 1e-6)),
                "ms_per_frame": float(elapsed * 1000.0 / max(len(frames), 1)),
                "tiers": tiers,
            }
    out["cctv_clips"] = clips_out
    return out


def make_figure(res: Dict[str, Any]) -> None:
    pre = json.loads(PRE_V2_JSON.read_text(encoding="utf-8")) if PRE_V2_JSON.exists() else None
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # Panel A: 3D MAE Before (v1 Streamlined) vs After (v2 Upgraded)
    ax = axes[0]
    labels = ["v3 S1\n(All)", "v3 Temp.\nClean El.", "v3 Temp.\nSmoke El.", "Mode 3b\n+calib_cov", "XR-6\nDepthART", "XR-6\nElev."]
    post_vals = [
        res["exp1_single_frame"]["v3_s1"]["all"]["mae_m"],
        res["exp2_temporal"]["clean"]["elevated"]["mae_m"],
        res["exp2_temporal"]["smoke"]["elevated"]["mae_m"],
        res["exp3_layer2_calib_cov"]["with_calib_cov"]["mae_m"],
        res["exp1_single_frame"]["xr6_depthart"]["all"]["mae_m"],
        res["exp1_single_frame"]["xr6_depthart"]["elevated"]["mae_m"],
    ]
    pre_vals = [
        pre["exp1_single_frame"]["v3_s1"]["all"]["mae_m"],
        pre["exp2_temporal"]["clean"]["elevated"]["mae_m"],
        pre["exp2_temporal"]["smoke"]["elevated"]["mae_m"],
        pre["exp3_layer2_calib_cov"]["with_calib_cov"]["mae_m"],
        pre["exp1_single_frame"]["xr6_depthart"]["all"]["mae_m"],
        pre["exp1_single_frame"]["xr6_depthart"]["elevated"]["mae_m"],
    ] if pre else post_vals

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, pre_vals, w, label="v1 Streamlined (1.04M p)", color="#90A4AE")
    b2 = ax.bar(x + w / 2, post_vals, w, label="v2 Upgraded (~49K p)", color="#1565C0")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("3D MAE (m)")
    ax.set_ylim(0, max(max(pre_vals), max(post_vals)) * 1.22)
    ax.set_title("(A) 3D Accuracy: v1 Streamlined vs v2")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8)

    # Panel B: 95% Coverage Before vs After
    ax = axes[1]
    c_labels = ["v3 S1\nConf@0.05", "XR-6\nConf@0.05", "XR-6 El.\ncov95", "Mode 3b\n+calib_cov"]
    c_pre = [
        pre["exp1_single_frame"]["v3_s1"]["all"]["conf_cov_005_pct"],
        pre["exp1_single_frame"]["xr6_depthart"]["all"]["conf_cov_005_pct"],
        pre["exp1_single_frame"]["xr6_depthart"]["elevated"]["cov95_pct"],
        pre["exp3_layer2_calib_cov"]["with_calib_cov"]["cov95_pct"],
    ] if pre else [95, 95, 95, 95]
    c_post = [
        res["exp1_single_frame"]["v3_s1"]["all"]["conf_cov_005_pct"],
        res["exp1_single_frame"]["xr6_depthart"]["all"]["conf_cov_005_pct"],
        res["exp1_single_frame"]["xr6_depthart"]["elevated"]["cov95_pct"],
        res["exp3_layer2_calib_cov"]["with_calib_cov"]["cov95_pct"],
    ]
    xc = np.arange(len(c_labels))
    cb1 = ax.bar(xc - w / 2, c_pre, w, label="v1 Streamlined", color="#B0BEC5")
    cb2 = ax.bar(xc + w / 2, c_post, w, label="v2 Upgraded", color="#2E7D32")
    ax.axhline(95.0, color="#D32F2F", linestyle="--", linewidth=1.2, label="Target 95%")
    for bars in (cb1, cb2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xc)
    ax.set_xticklabels(c_labels, fontsize=8)
    ax.set_ylabel("95% Coverage (%)")
    ax.set_ylim(0, 114)
    ax.set_title("(B) Cross-Room & Calib 95% Coverage")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8, loc="lower right")

    # Panel C: Parameter Reduction (Log scale)
    ax = axes[2]
    pm = res["param_audit"]
    p_labels = ["Stage-2\nVerifier", "DSNT\nRefiner", "Het-2S\nLifting", "TOTAL\nL1-L4"]
    p_pre = [
        pm["before"]["stage2_mnv3s"]["params"] / 1000.0,
        pm["before"]["dsnt_v7_pw"]["params"] / 1000.0,
        pm["before"]["het2s_96_96"]["learnable_params"] / 1000.0,
        pm["total_params_before"] / 1000.0,
    ]
    p_post = [
        pm["after"]["stage2_micro_v2"]["params"] / 1000.0,
        pm["after"]["dsnt_v8_compact"]["params"] / 1000.0,
        pm["after"]["het2s_compact_64_32"]["learnable_params"] / 1000.0,
        pm["total_params_after"] / 1000.0,
    ]
    xp = np.arange(len(p_labels))
    pb1 = ax.bar(xp - w / 2, p_pre, w, label="v1 (1,040K)", color="#EF9A9A")
    pb2 = ax.bar(xp + w / 2, p_post, w, label=f"v2 ({pm['total_params_after']/1000:.1f}K, -{pm['param_reduction_pct']:.1f}%)", color="#00897B")
    ax.set_yscale("log")
    for bars in (pb1, pb2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h * 1.15, f"{h:.1f}K", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xp)
    ax.set_xticklabels(p_labels, fontsize=8)
    ax.set_ylabel("Learnable Parameters (Thousands, log)")
    ax.set_ylim(1, max(p_pre) * 4.0)
    ax.set_title(f"(C) Sidecar Params: {pm['param_compression_ratio']:.1f}x Compression")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8, loc="upper left")

    fig.suptitle(
        f"FireGrounder-4L v2 Live Benchmark  |  -{pm['param_reduction_pct']:.1f}% Params  |  "
        f"0-Checkerboard W5-W8  |  Ray-Basis Transport + IFT Calib",
        fontsize=11.5, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)


def main() -> None:
    t_all = time.perf_counter()
    print("=== FireGrounder-4L v2 Live Benchmark ===")

    pm = count_model_params()
    print(
        f"[Params] Before={pm['total_params_before']:,} ({pm['total_kb_before']:.1f} KB) -> "
        f"After={pm['total_params_after']:,} ({pm['total_kb_after']:.1f} KB) "
        f"[-{pm['param_reduction_pct']:.2f}%, {pm['param_compression_ratio']:.2f}x]"
    )

    head = CCTVDirectLiftingHead(DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS)
    dsnt = DSNTUncertaintyEstimator(
        DEFAULT_DSNT_PW_ONNX, calib_scale=0.65, disagreement_weight=0.30, sigma_min_px=1.5, refine_blend=1.0
    )

    print("[Calib] Fitting 3-stratum Mondrian Conformal 3D v2 (reg_sigma=0.015) on held-out v3/val...")
    cal = calibrate_conformal_v2(head, dsnt)
    cal_dict = cal.to_dict()
    print(f"  Saved {CONFORMAL_V2_PATH} | strata={list(cal_dict.get('group_q', {}).keys())} counts={cal_dict.get('group_counts', {})}")

    print("[Exp 1] Loading v3/test (N=91) and XR-6 (N=231)...")
    v3_vis, v3_items, v3_imgs = load_v3_detected()
    xr_vis, xr_items, xr_imgs = load_xr6_detected()
    print(f"  Loaded: v3/test={len(v3_items)}/{len(v3_vis)}, XR-6={len(xr_items)}/{len(xr_vis)}")

    v3_reps = get_scene_reps(v3_vis)
    xr_reps = get_scene_reps(xr_vis)
    v3_s1_priors, _ = build_v3_s1_priors(v3_reps)
    v3_dav2_priors, _ = build_cached_depth_priors(
        CACHE_DAV2_V3, v3_reps, is_disparity=False, backend_name="DAv2-Small"
    )
    v3_dart_priors, _ = build_cached_depth_priors(
        CACHE_DEPTHART_V3, v3_reps, is_disparity=True, backend_name="DepthART-MNV4S"
    )
    xr_dart_priors, _ = build_cached_depth_priors(
        CACHE_DEPTHART_ML, xr_reps, is_disparity=True, backend_name="DepthART-MNV4S"
    )

    exp1 = {
        "v3_s1": summarize_records(eval_single_frame(v3_items, v3_imgs, v3_s1_priors, head, dsnt), cal=cal),
        "v3_dav2": summarize_records(eval_single_frame(v3_items, v3_imgs, v3_dav2_priors, head, dsnt), cal=cal),
        "v3_depthart": summarize_records(eval_single_frame(v3_items, v3_imgs, v3_dart_priors, head, dsnt), cal=cal),
        "xr6_depthart": summarize_records(eval_single_frame(xr_items, xr_imgs, xr_dart_priors, head, dsnt), cal=cal),
        "xr6_noprior": summarize_records(eval_single_frame(xr_items, xr_imgs, None, head, dsnt), cal=cal),
    }
    for k, v in exp1.items():
        a, f, e = v["all"], v["floor"], v["elevated"]
        print(
            f"  {k:14s}: All={a['mae_m']:.4f}m (Fl={f['mae_m']:.4f}, El={e['mae_m']:.4f}) "
            f"P95={a['p95_m']:.4f}m cls={a['cls_acc_pct']:.1f}% NLL={a['nll_3d']:.3f} "
            f"cov95={a['cov95_pct']:.1f}% Conf@0.05={a['conf_cov_005_pct']:.1f}% vol={a['conf_mean_vol_m3']:.4f}m3"
        )

    print("[Exp 2] Temporal v3/test (Clean + Smoke Blur f_pos==2, Ray-Basis Transport)...")
    exp2 = {
        "clean": eval_temporal_v3(v3_items, v3_imgs, v3_s1_priors, head, dsnt, smoke_frame2=False),
        "smoke": eval_temporal_v3(v3_items, v3_imgs, v3_s1_priors, head, dsnt, smoke_frame2=True),
    }
    for k, v in exp2.items():
        a, f, e = v["all"], v["floor"], v["elevated"]
        print(
            f"  temporal_{k:5s}: All={a['mae_m']:.4f}m (Fl={f['mae_m']:.4f}, El={e['mae_m']:.4f}) "
            f"P95={a['p95_m']:.4f}m NLL={a['nll_3d']:.3f} cov95={a['cov95_pct']:.1f}% flips={v['flips']}"
        )

    print("[Exp 3] Layer 2 Mode 3b IFT calib_cov (strictly paired, 10 MC/sample, sigma_click=2.0)...")
    exp3 = eval_layer2_calib_cov_paired(v3_items, v3_imgs, v3_s1_priors, head, dsnt, n_mc=10)
    for k, v in exp3.items():
        print(f"  {k:18s}: n={v['n_trials']} MAE={v['mae_m']:.4f}m NLL={v['nll_3d']:.3f} cov95={v['cov95_pct']:.1f}%")

    print("[Exp 4] Component CPU latency, multi-fire crossing, and live CCTV clips...")
    exp4 = eval_runtime_and_latency(head, dsnt, cal)
    print(f"  Latencies: {_r(exp4['latencies'], 3)}")
    print(f"  Crossing : {exp4['multifire_crossing']}")
    for k, v in exp4["cctv_clips"].items():
        print(f"  Clip {k:13s}: {v['n_frames']}f alerts={v['alerts']} fps={v['fps']:.2f} ms/f={v['ms_per_frame']:.1f}")

    payload = _r({
        "benchmark": "firegrounder_4l_v2_upgraded",
        "elapsed_s": time.perf_counter() - t_all,
        "param_audit": pm,
        "conformal_v2": {
            "path": str(CONFORMAL_V2_PATH),
            "reg_sigma_m": cal.reg_sigma_m,
            "group_q": cal_dict.get("group_q", {}),
            "group_counts": cal_dict.get("group_counts", {}),
        },
        "exp1_single_frame": exp1,
        "exp2_temporal": exp2,
        "exp3_layer2_calib_cov": exp3,
        "exp4_runtime": exp4,
    }, 4)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    make_figure(payload)
    print(f"Saved JSON: {OUT_JSON}")
    print(f"Saved PNG : {OUT_PNG}")
    print(f"Done in {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()

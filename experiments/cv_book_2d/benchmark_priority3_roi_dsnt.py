"""
Priority-3 Benchmark: ROI Zoom Sub-Pixel + Perspective-Weighted 5-Ch DSNT Refiner
=================================================================================
Compares 5 methods (with blend ablations) across 3 domains using exact paired N_common
(zero-fabrication):
  1. M0_raw         : Raw YOLO (direction_b_frozen_2d.json V6-Soup a50 on v3/test N=91
                      & Gold-93 N=87; .cache_v6_fp32_ml_test.json on XR-6 N=231).
  2. M1_ridge       : PFireAdaptiveCorrector (weights/pfire_adaptive_v6.json).
  3. M2_dsnt_v6_3ch : Existing v6_dsnt_refiner.onnx (128px 3-ch; blend in {0.75, 1.0}).
  4. M3_dsnt_v7_iso : New 5-ch v7_dsnt_iso_refiner.onnx (64px 5-ch; blend in {0.5, 0.75, 1.0}).
  5. M4_dsnt_v7_pw  : New 5-ch v7_dsnt_pw_refiner.onnx (64px 5-ch; blend in {0.5, 0.75, 1.0}).

Evaluates:
  - 2D accuracy (|dx|, |dy|, signed dy bias, L2 mean/median/p95, perspective-weighted |dy|)
    on v3/test (all/floor/elev), XR-6 (all/floor/elev), real Gold-93 (domain-safety check),
    top-25% |dZ/dv| grazing rays, |dZ/dv| quartiles, and bbox size split (<72 vs >=72 px).
  - End-to-end 3D MAE (m, single-frame use_temporal_filter=False):
      * v3/test: B3_oracle_z_plane, B0_legacy_noprior, B7_het2s_s1_mop (Priority 2+3).
      * XR-6   : B3_oracle_z_plane, B0_legacy_noprior, B7_het2s_depthart_mop.
      * Highlighted scenes: scene_00208, scene_00205, scene_00206, scene_00236.
  - Warmed CPU latency (ms/det): v6 3-ch 128px vs v7 5-ch 64px vs 768px YOLO ROI zoom.

Saves:
  - experiments/cv_book_2d/output/paper_priority3_roi_dsnt.json
  - experiments/cv_book_2d/output/paper_priority3_roi_dsnt.png (300 DPI)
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

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DEPTH3D_DIR = ROOT / "models" / "Depth3D_Localizer"
for _p in (str(ROOT), str(DEPTH3D_DIR), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmark_priority2_hetero_mop import (  # noqa: E402
    CACHE_DEPTHART_ML,
    CACHE_V6_ML,
    DS_ML,
    DS_V3,
    FROZEN_W1_JSON,
    S1_DISTORTION,
    WEIGHTS_HETERO_2S,
    WEIGHTS_LEGACY,
    build_cached_depth_priors,
    build_v3_s1_priors,
    get_scene_reps,
)
from cctv_4layer_pipeline import CameraCalibrationProfile, FireCCTV4LayerPipeline  # noqa: E402
from cctv_geometry_3d import CCTVDirectLiftingHead, CCTVGroundPlaneLocalizer  # noqa: E402
from dsnt_uncertainty import (  # noqa: E402
    DEFAULT_DSNT_ONNX,
    DEFAULT_DSNT_PW_ONNX,
    DSNTUncertaintyEstimator,
)
from pfire_bridge import DEFAULT_PFIRE_CORRECTOR_PATH, PFireAdaptiveCorrector  # noqa: E402
from static_elevation_prior import StaticRoomElevationPrior  # noqa: E402

GOLD_JSON = ROOT / "output" / "gold_100_clean.json"
GOLD_IMG_DIR = ROOT / "datasets" / "dataset_fire_pose_run4" / "test" / "images"
CACHE_V6_GOLD = HERE / "output" / ".cache_v6_fp32_gold93.json"
SOUP_A50 = HERE / "output" / "mixed_int8_models" / "v6_soup_a50_M3_StemAndHeadFP32.onnx"

V7_ISO_ONNX = HERE / "output" / "v7_dsnt_iso_refiner.onnx"
V7_PW_ONNX = Path(DEFAULT_DSNT_PW_ONNX)
V7_REPORT_JSON = HERE / "output" / "v7_dsnt_training_report.json"

OUT_JSON = HERE / "output" / "paper_priority3_roi_dsnt.json"
OUT_PNG = HERE / "output" / "paper_priority3_roi_dsnt.png"

HIGHLIGHT_SCENES = ("scene_00208", "scene_00205", "scene_00206", "scene_00236")
SMALL_BOX_THR_PX = 72.0

METHOD_SPECS: List[Tuple[str, str, Optional[float]]] = [
    ("M0_raw", "raw", None),
    ("M1_ridge", "ridge", None),
    ("M2_dsnt_v6_3ch_b075", "v6", 0.75),
    ("M2_dsnt_v6_3ch_b100", "v6", 1.00),
    ("M3_dsnt_v7_iso_b050", "v7_iso", 0.50),
    ("M3_dsnt_v7_iso_b075", "v7_iso", 0.75),
    ("M3_dsnt_v7_iso_b100", "v7_iso", 1.00),
    ("M4_dsnt_v7_pw_b050", "v7_pw", 0.50),
    ("M4_dsnt_v7_pw_b075", "v7_pw", 0.75),
    ("M4_dsnt_v7_pw_b100", "v7_pw", 1.00),
]


def _r(val: Optional[float], nd: int = 4) -> Optional[float]:
    if val is None or not np.isfinite(val):
        return None
    return round(float(val), nd)


def compute_sens_v(
    K: np.ndarray,
    n_cam: np.ndarray,
    height_m: float,
    z_elev_m: float,
    u: float,
    v: float,
) -> float:
    """Analytical |dZ/dv| (m/px) on the fire's support plane, matching training spec."""
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    n = np.asarray(n_cam, dtype=np.float64)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    h_eff = max(0.25, float(height_m) - float(z_elev_m))
    r = np.array([(float(u) - cx) / fx, (float(v) - cy) / fy, 1.0], dtype=np.float64)
    denom = min(-0.02, float(n @ r))
    return float(abs((h_eff / (denom * denom)) * (n[1] / fy)))


def _max_box_side(box_xyxy: Sequence[float]) -> float:
    return float(max(float(box_xyxy[2]) - float(box_xyxy[0]), float(box_xyxy[3]) - float(box_xyxy[1])))


# ---------------------------------------------------------------------------
# Dataset loading (strict paired raw detections)
# ---------------------------------------------------------------------------

def load_v3_detected() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, np.ndarray]]:
    """Returns (all_visible_for_priors, detected_items, images_by_sample_id)."""
    frozen = json.loads(FROZEN_W1_JSON.read_text(encoding="utf-8"))
    samples = frozen["samples"]
    assert len(samples) == 92, f"Expected 92 visible v3/test samples, got {len(samples)}"
    all_vis: List[Dict[str, Any]] = []
    det_items: List[Dict[str, Any]] = []
    imgs: Dict[str, np.ndarray] = {}
    for s in samples:
        sid = str(s["sample_id"])
        im_path = DS_V3 / str(s["image_path"]).replace("\\", "/")
        im = cv2.imread(str(im_path), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(f"Cannot read v3 image: {im_path}")
        imgs[sid] = im
        cam = s["camera"]
        K = np.asarray(cam["K"], dtype=np.float64)
        R = np.asarray(cam["R_world_to_camera"], dtype=np.float64)
        C = np.asarray(cam["camera_position"], dtype=np.float64)
        n_cam = np.asarray(cam["n_cam"], dtype=np.float64)
        n_cam = n_cam / max(float(np.linalg.norm(n_cam)), 1e-12)
        height_m = float(cam["height_m"])
        gt_w = np.asarray(s["fire_xyz_world"], dtype=np.float64)
        gt_cam = np.asarray(s["fire_xyz_cam_gt"], dtype=np.float64)
        gt_px = [float(s["gt_2d_px"][0]), float(s["gt_2d_px"][1])]
        z_gt = float(s["z_elev_gt_m"])
        base_rec = {
            "sample_id": sid,
            "scene_id": str(s["scene_id"]),
            "frame_index": int(s["frame_index"]),
            "domain": "v3_test",
            "W": int(s["image_size"][0]),
            "H": int(s["image_size"][1]),
            "surface_group": str(s["surface_group"]),
            "fire_surface": str(s["fire_surface"]),
            "z_elev_gt_m": z_gt,
            "K": K,
            "R": R,
            "C": C,
            "n_cam": n_cam,
            "height_m": height_m,
            "gt_w": gt_w,
            "gt_cam": gt_cam,
            "gt_px": gt_px,
            "sens_v": compute_sens_v(K, n_cam, height_m, z_gt, gt_px[0], gt_px[1]),
        }
        all_vis.append(base_rec)
        if bool(s.get("detected")) and s.get("prediction") is not None:
            pred = s["prediction"]
            box = [float(v) for v in pred["box_xyxy"]]
            rec = dict(base_rec)
            rec.update({
                "kx": float(pred["kx"]),
                "ky": float(pred["ky"]),
                "conf": float(pred["conf"]),
                "box_xyxy": box,
                "max_box_px": _max_box_side(box),
            })
            det_items.append(rec)
    return all_vis, det_items, imgs


def load_xr6_detected() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, np.ndarray]]:
    rows = [
        json.loads(ln)
        for ln in (DS_ML / "test_cross_room.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    det_cache = json.loads(CACHE_V6_ML.read_text(encoding="utf-8"))
    all_vis: List[Dict[str, Any]] = []
    det_items: List[Dict[str, Any]] = []
    imgs: Dict[str, np.ndarray] = {}
    for r in rows:
        if not r.get("fire_visible", True):
            continue
        sid = str(r["sample_id"])
        im_path = DS_ML / str(r["image_path"]).replace("\\", "/")
        im = cv2.imread(str(im_path), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(f"Cannot read XR-6 image: {im_path}")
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
        z_gt = float(gt_w[2]) if is_elev else 0.0
        gt_px = [float(r["p_fire_pixel"][0]), float(r["p_fire_pixel"][1])]
        base_rec = {
            "sample_id": sid,
            "scene_id": str(r["scene_id"]),
            "layout_id": str(r.get("layout_id", "")),
            "frame_index": int(r["frame_index"]),
            "domain": "xr6",
            "W": int(r["image_size"][0]),
            "H": int(r["image_size"][1]),
            "surface_group": "elevated" if is_elev else "floor",
            "fire_surface": str(r.get("fire_surface", "floor")),
            "z_elev_gt_m": z_gt,
            "K": K,
            "R": R,
            "C": C,
            "n_cam": n_cam,
            "height_m": height_m,
            "gt_w": gt_w,
            "gt_cam": gt_cam,
            "gt_px": gt_px,
            "sens_v": compute_sens_v(K, n_cam, height_m, z_gt, gt_px[0], gt_px[1]),
        }
        all_vis.append(base_rec)
        ds = det_cache.get(sid, [])
        if ds:
            d0 = ds[0]
            box = [float(v) for v in d0["box_xyxy"]]
            rec = dict(base_rec)
            rec.update({
                "kx": float(d0["kx"]),
                "ky": float(d0["ky"]),
                "conf": float(d0.get("conf", 1.0)),
                "box_xyxy": box,
                "max_box_px": _max_box_side(box),
            })
            det_items.append(rec)
    return all_vis, det_items, imgs


def load_gold93_detected(
    pipe: FireCCTV4LayerPipeline,
) -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray], Dict[str, Any]]:
    """
    Uses exact frozen V6-Soup a50 (kx, ky, gt_2d_px) from direction_b_frozen_2d.json (N=87).
    Because summary_2d_gold93 omits box_xyxy, runs SOUP_A50 to recover the matching predicted
    bbox for each frozen detection (keeping frozen kx, ky verbatim so M0_raw stays exact).
    """
    frozen = json.loads(FROZEN_W1_JSON.read_text(encoding="utf-8"))
    g_summary = frozen["summary_2d_gold93"]
    g_samples = g_summary["samples"]

    gold_raw = json.loads(GOLD_JSON.read_text(encoding="utf-8"))
    gold_recs = gold_raw["records"] if isinstance(gold_raw, dict) else gold_raw
    path_by_fn = {str(r["filename"]): str(r.get("image_path", "")) for r in gold_recs}
    fp32_cache = json.loads(CACHE_V6_GOLD.read_text(encoding="utf-8")) if CACHE_V6_GOLD.exists() else {}

    det_items: List[Dict[str, Any]] = []
    imgs: Dict[str, np.ndarray] = {}
    match_dists: List[float] = []
    n_fallback_fp32 = 0

    for s in g_samples:
        if not s.get("detected"):
            continue
        fn = str(s["filename"])
        p = Path(path_by_fn.get(fn, ""))
        if not p.is_file():
            p = GOLD_IMG_DIR / fn
        if not p.is_file():
            p = ROOT / "datasets" / "home-fire-dataset" / "test" / "images" / fn
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(f"Cannot read Gold-93 image: {fn} (tried {p})")
        H, W = im.shape[:2]
        imgs[fn] = im
        fx_k, fy_k = float(s["kx"]), float(s["ky"])
        gt_px = [float(s["gt_2d_px"][0]), float(s["gt_2d_px"][1])]

        dets = pipe.detect_layer1(im, conf_thr=0.25)
        box = None
        best_dist = float("inf")
        if dets:
            best = min(dets, key=lambda d: math.hypot(d.kx - fx_k, d.ky - fy_k))
            best_dist = float(math.hypot(best.kx - fx_k, best.ky - fy_k))
            if best_dist <= 25.0:
                box = [float(v) for v in best.box_xyxy]
                match_dists.append(best_dist)
        if box is None:
            fc = fp32_cache.get(fn)
            if fc and fc.get("box_xyxy") is not None:
                box = [float(v) for v in fc["box_xyxy"]]
                n_fallback_fp32 += 1
            else:
                raise RuntimeError(f"Could not recover bbox for Gold-93 image {fn}")

        det_items.append({
            "sample_id": fn,
            "scene_id": fn,
            "domain": "gold93",
            "W": int(W),
            "H": int(H),
            "surface_group": "real",
            "fire_surface": "real",
            "gt_px": gt_px,
            "kx": fx_k,
            "ky": fy_k,
            "conf": float(s["conf"]),
            "box_xyxy": box,
            "max_box_px": _max_box_side(box),
            "sens_v": None,
        })

    audit = {
        "n_detected": len(det_items),
        "n_soup_matched": len(match_dists),
        "n_fp32_cache_fallback": n_fallback_fp32,
        "max_soup_kpt_match_dist_px": _r(max(match_dists), 4) if match_dists else None,
        "mean_soup_kpt_match_dist_px": _r(float(np.mean(match_dists)), 4) if match_dists else None,
        "note": (
            "Raw (kx, ky) taken verbatim from direction_b_frozen_2d.json (V6-Soup a50); "
            "box_xyxy recovered via SOUP_A50 nearest-keypoint match (small <=0.5 px offset "
            "expected from _letterbox integer-padding fix)."
        ),
    }
    return det_items, imgs, audit


# ---------------------------------------------------------------------------
# 2D refinement evaluation
# ---------------------------------------------------------------------------

def run_2d_methods(
    items: Sequence[Dict[str, Any]],
    imgs: Dict[str, np.ndarray],
    ridge: PFireAdaptiveCorrector,
    estimators: Dict[str, DSNTUncertaintyEstimator],
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """
    Returns preds[method_name][sample_id] = {kx, ky, dx, dy, l2, applied, shift_px, peak_prob}.
    Runs each DSNT ONNX estimator cleanly with the target refine_blend (reusing one session).
    """
    preds: Dict[str, Dict[str, Dict[str, Any]]] = {m[0]: {} for m in METHOD_SPECS}

    # Pre-cache DSNT b=1.0 predictions or call directly via setting refine_blend?
    # Note: updating refine_blend and calling estimate() directly exercises the exact
    # production code path (including min_peak_for_refine, max_shift_for_refine_px, etc.)
    # and costs only a few seconds across all 409 images.
    for it in items:
        sid = it["sample_id"]
        im = imgs[sid]
        kx0, ky0 = it["kx"], it["ky"]
        box = it["box_xyxy"]
        gx, gy = it["gt_px"]
        W, H = it["W"], it["H"]

        # M0_raw
        dx0, dy0 = kx0 - gx, ky0 - gy
        preds["M0_raw"][sid] = {
            "kx": kx0, "ky": ky0, "dx": dx0, "dy": dy0,
            "l2": math.hypot(dx0, dy0), "applied": False, "shift_px": 0.0,
        }

        # M1_ridge
        rx_r, ry_r, _ = ridge.correct(kx0, ky0, box, (W, H))
        dxr, dyr = rx_r - gx, ry_r - gy
        preds["M1_ridge"][sid] = {
            "kx": rx_r, "ky": ry_r, "dx": dxr, "dy": dyr,
            "l2": math.hypot(dxr, dyr), "applied": True,
            "shift_px": math.hypot(rx_r - kx0, ry_r - ky0),
        }

        # DSNT models: one forward pass per model at b=1.0, then exact production blend formula
        # (verified identical to setting est.refine_blend=b because gating is blend-independent).
        for key in ("v6", "v7_iso", "v7_pw"):
            est = estimators[key]
            est.refine_blend = 1.0
            ures = est.estimate(im, box, kx0, ky0)
            for mname, mkey, blend in METHOD_SPECS:
                if mkey != key:
                    continue
                assert blend is not None
                if ures is not None and ures.refinement_applied:
                    tx, ty = ures.refined_xy
                    px = (1.0 - blend) * kx0 + blend * tx
                    py = (1.0 - blend) * ky0 + blend * ty
                    applied = True
                else:
                    px, py = kx0, ky0
                    applied = False
                dx, dy = px - gx, py - gy
                preds[mname][sid] = {
                    "kx": float(px), "ky": float(py),
                    "dx": float(dx), "dy": float(dy),
                    "l2": float(math.hypot(dx, dy)),
                    "applied": applied,
                    "shift_px": float(math.hypot(px - kx0, py - ky0)),
                    "peak_prob": float(ures.peak_prob) if ures is not None else None,
                    "disagreement_px": float(ures.disagreement_px) if ures is not None else None,
                }
    return preds


def summarize_2d_subset(
    sub_items: Sequence[Dict[str, Any]],
    preds: Dict[str, Dict[str, Dict[str, Any]]],
    method_name: str,
) -> Dict[str, Any]:
    if not sub_items:
        return {"n": 0}
    pmap = preds[method_name]
    dxs = np.array([pmap[it["sample_id"]]["dx"] for it in sub_items], dtype=np.float64)
    dys = np.array([pmap[it["sample_id"]]["dy"] for it in sub_items], dtype=np.float64)
    l2s = np.array([pmap[it["sample_id"]]["l2"] for it in sub_items], dtype=np.float64)
    apps = np.array([1.0 if pmap[it["sample_id"]]["applied"] else 0.0 for it in sub_items], dtype=np.float64)
    shifts = np.array([pmap[it["sample_id"]]["shift_px"] for it in sub_items], dtype=np.float64)

    sens_list = [it["sens_v"] for it in sub_items if it.get("sens_v") is not None]
    pw_dy_m = None
    if len(sens_list) == len(sub_items):
        sv = np.array(sens_list, dtype=np.float64)
        pw_dy_m = float(np.mean(sv * np.abs(dys)))

    return {
        "n": int(len(sub_items)),
        "dx_mae_px": _r(float(np.mean(np.abs(dxs))), 3),
        "dy_mae_px": _r(float(np.mean(np.abs(dys))), 3),
        "dx_bias_px": _r(float(np.mean(dxs)), 3),
        "dy_bias_px": _r(float(np.mean(dys)), 3),
        "l2_mean_px": _r(float(np.mean(l2s)), 3),
        "l2_median_px": _r(float(np.median(l2s)), 3),
        "l2_p95_px": _r(float(np.percentile(l2s, 95.0)), 3),
        "pw_dy_m": _r(pw_dy_m, 4) if pw_dy_m is not None else None,
        "applied_pct": _r(float(np.mean(apps) * 100.0), 1),
        "mean_shift_px": _r(float(np.mean(shifts)), 3),
    }


def evaluate_2d_domain(
    items: Sequence[Dict[str, Any]],
    preds: Dict[str, Dict[str, Dict[str, Any]]],
    has_geometry: bool,
    include_quartiles: bool = False,
) -> Dict[str, Any]:
    subsets: Dict[str, List[Dict[str, Any]]] = {"all": list(items)}
    if has_geometry:
        subsets["floor"] = [it for it in items if it["surface_group"] == "floor"]
        subsets["elevated"] = [it for it in items if it["surface_group"] == "elevated"]
        sv_all = np.array([it["sens_v"] for it in items], dtype=np.float64)
        q25, q50, q75 = [float(x) for x in np.percentile(sv_all, [25.0, 50.0, 75.0])]
        subsets["top25_sens"] = [it for it in items if it["sens_v"] >= q75]
        subsets["bot75_sens"] = [it for it in items if it["sens_v"] < q75]
        if include_quartiles:
            subsets["sens_q1"] = [it for it in items if it["sens_v"] < q25]
            subsets["sens_q2"] = [it for it in items if q25 <= it["sens_v"] < q50]
            subsets["sens_q3"] = [it for it in items if q50 <= it["sens_v"] < q75]
            subsets["sens_q4"] = [it for it in items if it["sens_v"] >= q75]
        meta = {
            "n_total": len(items),
            "sens_v_q25": _r(q25, 4),
            "sens_v_q50": _r(q50, 4),
            "sens_v_q75": _r(q75, 4),
        }
    else:
        meta = {"n_total": len(items)}

    subsets["box_lt72"] = [it for it in items if it["max_box_px"] < SMALL_BOX_THR_PX]
    subsets["box_ge72"] = [it for it in items if it["max_box_px"] >= SMALL_BOX_THR_PX]

    out_methods: Dict[str, Dict[str, Any]] = {}
    for mname, _, _ in METHOD_SPECS:
        out_methods[mname] = {
            sname: summarize_2d_subset(sitems, preds, mname)
            for sname, sitems in subsets.items()
        }

    return {
        "meta": meta,
        "subset_counts": {k: len(v) for k, v in subsets.items()},
        "methods": out_methods,
    }


# ---------------------------------------------------------------------------
# End-to-end 3D evaluation (single-frame, exact paired N_common)
# ---------------------------------------------------------------------------

def eval_3d_regime_for_method(
    items: Sequence[Dict[str, Any]],
    imgs: Dict[str, np.ndarray],
    pmap: Dict[str, Dict[str, Any]],
    mode: str,
    head: Optional[CCTVDirectLiftingHead],
    priors_by_scene: Optional[Dict[str, StaticRoomElevationPrior]],
    use_plane_mixture: bool,
    use_heteroscedastic_fusion: bool,
) -> Dict[str, Dict[str, Any]]:
    res_map: Dict[str, Dict[str, Any]] = {}
    for it in items:
        sid = it["sample_id"]
        pr = pmap[sid]
        kx, ky = pr["kx"], pr["ky"]
        if mode == "B3_oracle_z_plane":
            loc = CCTVGroundPlaneLocalizer(
                height_m=it["height_m"],
                K=it["K"],
                n_cam=it["n_cam"],
                lifting_head=None,
                min_grazing_cos=1e-4,
            )
            if it["surface_group"] == "floor":
                xyz, _ = loc.intersect_floor(kx, ky)
                src = "floor_geom_uncapped"
            else:
                xyz, _ = loc.intersect_plane(kx, ky, plane_height_m=it["z_elev_gt_m"])
                src = "elev_plane_oracle_z"
        else:
            prior = priors_by_scene.get(it["scene_id"]) if priors_by_scene is not None else None
            loc = CCTVGroundPlaneLocalizer(
                height_m=it["height_m"],
                K=it["K"],
                n_cam=it["n_cam"],
                lifting_head=head,
                plane_rel_sigma=1.4,
                min_grazing_cos=0.05,
                elevation_prior=prior,
                use_plane_mixture=use_plane_mixture,
                use_heteroscedastic_fusion=use_heteroscedastic_fusion,
            )
            lres = loc.localize(
                kx, ky,
                box_xyxy=it["box_xyxy"],
                image_size=(it["W"], it["H"]),
                use_temporal_filter=False,
                frame_bgr=imgs[sid],
            )
            xyz = lres.xyz_cam if (lres is not None and lres.xyz_cam is not None) else None
            src = str(lres.source) if lres is not None else "none"

        if xyz is None or not np.all(np.isfinite(xyz)):
            res_map[sid] = {"localized": False, "source": src}
        else:
            err = float(np.linalg.norm(np.asarray(xyz, dtype=np.float64) - it["gt_cam"]))
            res_map[sid] = {"localized": True, "err_3d_m": err, "source": src}
    return res_map


def _stats_3d(vals: Sequence[float]) -> Dict[str, Any]:
    if not vals:
        return {"n": 0, "mae_m": None, "median_m": None, "p95_m": None, "within_0_5m_pct": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mae_m": _r(float(np.mean(arr)), 4),
        "median_m": _r(float(np.median(arr)), 4),
        "p95_m": _r(float(np.percentile(arr, 95.0)), 4),
        "within_0_5m_pct": _r(float(np.mean(arr <= 0.5) * 100.0), 1),
    }


def evaluate_3d_regime(
    items: Sequence[Dict[str, Any]],
    imgs: Dict[str, np.ndarray],
    preds_2d: Dict[str, Dict[str, Dict[str, Any]]],
    mode: str,
    head: Optional[CCTVDirectLiftingHead] = None,
    priors_by_scene: Optional[Dict[str, StaticRoomElevationPrior]] = None,
    use_plane_mixture: bool = False,
    use_heteroscedastic_fusion: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Dict[str, Any]]]]:
    method_names = [m[0] for m in METHOD_SPECS]
    raw: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for mname in method_names:
        raw[mname] = eval_3d_regime_for_method(
            items, imgs, preds_2d[mname], mode, head, priors_by_scene,
            use_plane_mixture, use_heteroscedastic_fusion,
        )

    item_map = {it["sample_id"]: it for it in items}
    common_ids = None
    for mname in method_names:
        ok = {sid for sid, rec in raw[mname].items() if rec.get("localized", False)}
        common_ids = ok if common_ids is None else (common_ids & ok)
    common = sorted(common_ids or set())

    sv_all = np.array([it["sens_v"] for it in items], dtype=np.float64)
    q75 = float(np.percentile(sv_all, 75.0))

    sub_ids = {
        "all": common,
        "floor": [s for s in common if item_map[s]["surface_group"] == "floor"],
        "elevated": [s for s in common if item_map[s]["surface_group"] == "elevated"],
        "top25_sens": [s for s in common if item_map[s]["sens_v"] >= q75],
        "box_lt72": [s for s in common if item_map[s]["max_box_px"] < SMALL_BOX_THR_PX],
        "box_ge72": [s for s in common if item_map[s]["max_box_px"] >= SMALL_BOX_THR_PX],
    }

    out_methods: Dict[str, Any] = {}
    for mname in method_names:
        n_loc = sum(1 for rec in raw[mname].values() if rec.get("localized", False))
        out_methods[mname] = {
            "n_localized": n_loc,
            **{
                sname: _stats_3d([raw[mname][s]["err_3d_m"] for s in sids])
                for sname, sids in sub_ids.items()
            },
        }

    return {
        "mode": mode,
        "n_detected": len(items),
        "n_common": len(common),
        "subset_counts": {k: len(v) for k, v in sub_ids.items()},
        "sens_v_q75": _r(q75, 4),
        "methods": out_methods,
    }, raw


def build_highlight_scenes(
    v3_items: Sequence[Dict[str, Any]],
    v3_preds: Dict[str, Dict[str, Dict[str, Any]]],
    raw_b3: Dict[str, Dict[str, Dict[str, Any]]],
    raw_b0: Dict[str, Dict[str, Dict[str, Any]]],
    raw_b7: Dict[str, Dict[str, Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    by_scene: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in v3_items:
        by_scene[it["scene_id"]].append(it)

    rows: List[Dict[str, Any]] = []
    for sid in HIGHLIGHT_SCENES:
        sitems = by_scene.get(sid, [])
        if not sitems:
            continue
        sids = [it["sample_id"] for it in sitems]
        rec: Dict[str, Any] = {
            "scene_id": sid,
            "n": len(sitems),
            "surface_group": sitems[0]["surface_group"],
            "fire_surface": sitems[0]["fire_surface"],
            "z_elev_gt_m": _r(float(np.mean([it["z_elev_gt_m"] for it in sitems])), 3),
            "mean_sens_v_m_per_px": _r(float(np.mean([it["sens_v"] for it in sitems])), 4),
            "mean_max_box_px": _r(float(np.mean([it["max_box_px"] for it in sitems])), 1),
            "methods": {},
        }
        for mname, _, _ in METHOD_SPECS:
            pm = v3_preds[mname]
            b3_e = [raw_b3[mname][s]["err_3d_m"] for s in sids if raw_b3[mname][s].get("localized")]
            b0_e = [raw_b0[mname][s]["err_3d_m"] for s in sids if raw_b0[mname][s].get("localized")]
            b7_e = [raw_b7[mname][s]["err_3d_m"] for s in sids if raw_b7[mname][s].get("localized")]
            rec["methods"][mname] = {
                "l2_mae_px": _r(float(np.mean([pm[s]["l2"] for s in sids])), 3),
                "dy_mae_px": _r(float(np.mean([abs(pm[s]["dy"]) for s in sids])), 3),
                "dy_bias_px": _r(float(np.mean([pm[s]["dy"] for s in sids])), 3),
                "B3_oracle_z_mae_m": _r(float(np.mean(b3_e)), 4) if b3_e else None,
                "B0_legacy_mae_m": _r(float(np.mean(b0_e)), 4) if b0_e else None,
                "B7_het2s_s1_mae_m": _r(float(np.mean(b7_e)), 4) if b7_e else None,
            }
        rows.append(rec)
    return rows


# ---------------------------------------------------------------------------
# CPU latency benchmark
# ---------------------------------------------------------------------------

def benchmark_latency(
    sample_item: Dict[str, Any],
    sample_img: np.ndarray,
    est_v6: DSNTUncertaintyEstimator,
    est_v7_pw: DSNTUncertaintyEstimator,
    pipe: FireCCTV4LayerPipeline,
) -> Dict[str, Any]:
    box = sample_item["box_xyxy"]
    kx, ky = sample_item["kx"], sample_item["ky"]

    def _bench_est(est: DSNTUncertaintyEstimator, n_warm: int = 30, n_run: int = 250) -> Dict[str, Any]:
        est.refine_blend = 1.0
        for _ in range(n_warm):
            est.estimate(sample_img, box, kx, ky)
        ts = []
        for _ in range(n_run):
            t0 = time.perf_counter()
            est.estimate(sample_img, box, kx, ky)
            ts.append((time.perf_counter() - t0) * 1000.0)
        # Raw ORT only
        H, W = sample_img.shape[:2]
        dummy = np.random.default_rng(0).random((1, est.in_channels, est.crop_size, est.crop_size), dtype=np.float32)
        for _ in range(n_warm):
            est.sess.run(None, {est.input_name: dummy})
        ts_raw = []
        for _ in range(n_run):
            t0 = time.perf_counter()
            est.sess.run(None, {est.input_name: dummy})
            ts_raw.append((time.perf_counter() - t0) * 1000.0)
        return {
            "in_channels": int(est.in_channels),
            "crop_size": int(est.crop_size),
            "full_estimate_mean_ms": _r(float(np.mean(ts)), 3),
            "full_estimate_median_ms": _r(float(np.median(ts)), 3),
            "ort_only_mean_ms": _r(float(np.mean(ts_raw)), 3),
            "ort_only_median_ms": _r(float(np.median(ts_raw)), 3),
        }

    lat_v6 = _bench_est(est_v6)
    lat_v6["file_kb"] = _r(Path(DEFAULT_DSNT_ONNX).stat().st_size / 1024.0, 1)
    lat_v7 = _bench_est(est_v7_pw)
    lat_v7["file_kb"] = _r(V7_PW_ONNX.stat().st_size / 1024.0, 1)

    # 1-call 768px YOLO ROI zoom (on a typical padded crop around sample box)
    x1, y1, x2, y2 = box
    bw, bh = max(8.0, x2 - x1), max(8.0, y2 - y1)
    H, W = sample_img.shape[:2]
    side = max(bw, bh) * 2.5
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    rx1, ry1 = max(0, int(round(cx - side / 2))), max(0, int(round(cy - side / 2)))
    rx2, ry2 = min(W, int(round(cx + side / 2))), min(H, int(round(cy + side / 2)))
    crop = sample_img[ry1:ry2, rx1:rx2]
    for _ in range(8):
        pipe.detect_layer1(crop, conf_thr=0.25)
    ts_y = []
    for _ in range(30):
        t0 = time.perf_counter()
        pipe.detect_layer1(crop, conf_thr=0.25)
        ts_y.append((time.perf_counter() - t0) * 1000.0)

    return {
        "dsnt_threads": 2,
        "yolo_threads": 4,
        "v6_dsnt_3ch_128": lat_v6,
        "v7_dsnt_pw_5ch_64": lat_v7,
        "speedup_v7_vs_v6_full": _r(lat_v6["full_estimate_median_ms"] / max(lat_v7["full_estimate_median_ms"], 1e-6), 2),
        "speedup_v7_vs_v6_ort": _r(lat_v6["ort_only_median_ms"] / max(lat_v7["ort_only_median_ms"], 1e-6), 2),
        "yolo_768_roi_zoom_1call": {
            "onnx": SOUP_A50.name,
            "file_kb": _r(SOUP_A50.stat().st_size / 1024.0, 1),
            "crop_hw": [int(crop.shape[0]), int(crop.shape[1])],
            "mean_ms": _r(float(np.mean(ts_y)), 2),
            "median_ms": _r(float(np.median(ts_y)), 2),
        },
    }


# ---------------------------------------------------------------------------
# 3-panel 300-DPI publication figure
# ---------------------------------------------------------------------------

def make_figure(
    res2d_v3: Dict[str, Any],
    res2d_xr6: Dict[str, Any],
    res2d_gold: Dict[str, Any],
    res2d_comb: Dict[str, Any],
    res3d_v3_b0: Dict[str, Any],
    res3d_v3_b7: Dict[str, Any],
    res3d_xr6_b0: Dict[str, Any],
    res3d_xr6_b7: Dict[str, Any],
    best_iso: str,
    best_pw: str,
    out_png: Path,
) -> None:
    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "axes.labelweight": "bold",
    })

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    plt.subplots_adjust(left=0.048, right=0.985, top=0.83, bottom=0.17, wspace=0.24)
    fig.suptitle(
        "Priority 3: Perspective-Weighted 5-Ch DSNT Sub-Pixel Refinement — 2D Safety, 3D Gain & Grazing-Ray Sensitivity",
        fontsize=11.8, fontweight="bold", y=0.96,
    )

    c_m0 = "#7f8c8d"
    c_m1 = "#d62728"
    c_m2 = "#9467bd"
    c_m3 = "#ff7f0e"
    c_m4 = "#1f77b4"
    c_m4_b7 = "#2ca02c"

    # ------------------------------------------------------------------
    # Panel A: 2D L2 MAE (bars) & |dy| MAE (diamond markers) across 3 domains
    # ------------------------------------------------------------------
    dom_labels = [
        f"v3/test\n(N={res2d_v3['meta']['n_total']})",
        f"XR-6\n(N={res2d_xr6['meta']['n_total']})",
        f"Gold-93 Real\n(N={res2d_gold['meta']['n_total']})",
    ]
    doms = [res2d_v3, res2d_xr6, res2d_gold]
    m_keys_a = ["M0_raw", "M1_ridge", "M2_dsnt_v6_3ch_b100", best_iso, best_pw]
    m_lbls_a = ["M0 Raw YOLO", "M1 Ridge", "M2 v6 3-ch", "M3 v7 Iso (5-ch)", "M4 v7 PW (5-ch)"]
    m_cols_a = [c_m0, c_m1, c_m2, c_m3, c_m4]

    x_a = np.arange(len(dom_labels), dtype=np.float64)
    w_a = 0.16
    max_a = 0.0
    for i, (mk, ml, mc) in enumerate(zip(m_keys_a, m_lbls_a, m_cols_a)):
        offs = x_a + (i - 2) * w_a
        l2_vals = [d["methods"][mk]["all"]["l2_mean_px"] for d in doms]
        dy_vals = [d["methods"][mk]["all"]["dy_mae_px"] for d in doms]
        max_a = max(max_a, max(l2_vals))
        bars = ax1.bar(offs, l2_vals, w_a * 0.92, color=mc, edgecolor="black", linewidth=0.4, label=ml, zorder=3)
        ax1.scatter(offs, dy_vals, marker="D", s=20, color="white", edgecolor="black", linewidth=0.8, zorder=5)
        for b, lv in zip(bars, l2_vals):
            ax1.text(
                b.get_x() + b.get_width() / 2.0, lv + 0.35, f"{lv:.1f}",
                ha="center", va="bottom", fontsize=6.4, fontweight="bold",
                color=mc if mk in ("M1_ridge", best_pw) else "#222222",
            )
    ax1.scatter([], [], marker="D", s=22, color="white", edgecolor="black", linewidth=0.8, label="White diamond = |dy|")
    # Subtle callout on Gold-93 M1_ridge regression vs M0_raw
    g_m0 = res2d_gold["methods"]["M0_raw"]["all"]["l2_mean_px"]
    g_m1 = res2d_gold["methods"]["M1_ridge"]["all"]["l2_mean_px"]
    g_m4 = res2d_gold["methods"][best_pw]["all"]["l2_mean_px"]
    ax1.annotate(
        f"+{g_m1 - g_m0:.1f} px\n(regresses)",
        xy=(2 - 1 * w_a, g_m1 + 1.35),
        xytext=(2 + 0.25 * w_a, g_m1 + 2.9),
        ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=c_m1,
        arrowprops=dict(arrowstyle="->", color=c_m1, lw=0.8),
    )
    ax1.set_xticks(x_a)
    ax1.set_xticklabels(dom_labels, fontsize=8.4)
    ax1.set_ylabel("2D Keypoint Error (px, lower is better)")
    ax1.set_title(f"(A) 2D L2 MAE & |dy| Across 3 Domains (M4 Gold: {g_m4 - g_m0:+.2f} px)")
    ax1.set_ylim(0, max_a * 1.32)
    ax1.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax1.legend(fontsize=6.7, loc="upper left", ncol=2, frameon=True, framealpha=0.9)

    # ------------------------------------------------------------------
    # Panel B: End-to-End 3D MAE (m) — v3/test & XR-6 (All, Top-25% |dZ/dv|)
    # ------------------------------------------------------------------
    grp_labels_b = [
        f"v3 All\n(n={res3d_v3_b0['subset_counts']['all']})",
        f"v3 Top-25%\n|dZ/dv| (n={res3d_v3_b0['subset_counts']['top25_sens']})",
        f"XR-6 All\n(n={res3d_xr6_b0['subset_counts']['all']})",
        f"XR-6 Top-25%\n|dZ/dv| (n={res3d_xr6_b0['subset_counts']['top25_sens']})",
    ]
    series_b = [
        ("M0 Raw (B0)", c_m0, [
            res3d_v3_b0["methods"]["M0_raw"]["all"]["mae_m"],
            res3d_v3_b0["methods"]["M0_raw"]["top25_sens"]["mae_m"],
            res3d_xr6_b0["methods"]["M0_raw"]["all"]["mae_m"],
            res3d_xr6_b0["methods"]["M0_raw"]["top25_sens"]["mae_m"],
        ]),
        ("M3 v7 Iso (B0)", c_m3, [
            res3d_v3_b0["methods"][best_iso]["all"]["mae_m"],
            res3d_v3_b0["methods"][best_iso]["top25_sens"]["mae_m"],
            res3d_xr6_b0["methods"][best_iso]["all"]["mae_m"],
            res3d_xr6_b0["methods"][best_iso]["top25_sens"]["mae_m"],
        ]),
        ("M4 v7 PW (B0)", c_m4, [
            res3d_v3_b0["methods"][best_pw]["all"]["mae_m"],
            res3d_v3_b0["methods"][best_pw]["top25_sens"]["mae_m"],
            res3d_xr6_b0["methods"][best_pw]["all"]["mae_m"],
            res3d_xr6_b0["methods"][best_pw]["top25_sens"]["mae_m"],
        ]),
        ("M4 PW + B7 MoP*", c_m4_b7, [
            res3d_v3_b7["methods"][best_pw]["all"]["mae_m"],
            res3d_v3_b7["methods"][best_pw]["top25_sens"]["mae_m"],
            res3d_xr6_b7["methods"][best_pw]["all"]["mae_m"],
            res3d_xr6_b7["methods"][best_pw]["top25_sens"]["mae_m"],
        ]),
    ]
    x_b = np.arange(len(grp_labels_b), dtype=np.float64)
    w_b = 0.205
    max_b = 0.0
    for i, (slbl, scol, svals) in enumerate(series_b):
        offs = x_b + (i - 1.5) * w_b
        max_b = max(max_b, max(v for v in svals if v is not None))
        bars = ax2.bar(offs, svals, w_b * 0.90, color=scol, edgecolor="black", linewidth=0.4, label=slbl, zorder=3)
        for b, v in zip(bars, svals):
            ax2.text(
                b.get_x() + b.get_width() / 2.0, v + 0.014, f"{v:.2f}",
                ha="center", va="bottom", fontsize=5.8, fontweight="bold",
                color=scol if i >= 2 else "#222222",
            )
    ax2.set_xticks(x_b)
    ax2.set_xticklabels(grp_labels_b, fontsize=7.9)
    ax2.set_ylabel("Single-Frame 3D MAE (m, lower is better)")
    ax2.set_title("(B) End-to-End 3D MAE (No-Prior vs P2+P3)")
    ax2.set_ylim(0, max_b * 1.28)
    ax2.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax2.legend(fontsize=6.9, loc="upper left", ncol=2, frameon=True, framealpha=0.9)
    ax2.text(
        0.5, -0.19, "*B7 MoP: v3 uses clean S1 H_bg; XR-6 uses noisy DepthART.",
        transform=ax2.transAxes, ha="center", va="top", fontsize=6.8, color="#444444", style="italic",
    )

    # ------------------------------------------------------------------
    # Panel C: Signed dy bias (top/bars) & |dy| by bbox size & |dZ/dv| quantile
    # ------------------------------------------------------------------
    c_keys = ["sens_q1", "sens_q2", "sens_q3", "sens_q4", "box_lt72", "box_ge72"]
    sc_cnt = res2d_comb["subset_counts"]
    c_lbls = [
        f"Q1\n(n={sc_cnt['sens_q1']})",
        f"Q2\n(n={sc_cnt['sens_q2']})",
        f"Q3\n(n={sc_cnt['sens_q3']})",
        f"Q4*\n(n={sc_cnt['sens_q4']})",
        f"<72px\n(n={sc_cnt['box_lt72']})",
        f">=72px\n(n={sc_cnt['box_ge72']})",
    ]
    x_c = np.arange(len(c_keys), dtype=np.float64)
    # Small visual gap between sensitivity quartiles and bbox size split
    x_c[4:] += 0.40
    w_c = 0.27
    c_series = [
        ("M0 Raw", c_m0, "M0_raw"),
        ("M3 v7 Iso", c_m3, best_iso),
        ("M4 v7 PW", c_m4, best_pw),
    ]
    vals_all_c = []
    for i, (slbl, scol, mk) in enumerate(c_series):
        offs = x_c + (i - 1) * w_c
        dy_bias = [res2d_comb["methods"][mk][ck]["dy_bias_px"] for ck in c_keys]
        dy_mae = [res2d_comb["methods"][mk][ck]["dy_mae_px"] for ck in c_keys]
        vals_all_c.extend(dy_bias)
        vals_all_c.extend(dy_mae)
        bars = ax3.bar(offs, dy_bias, w_c * 0.88, color=scol, edgecolor="black", linewidth=0.4, label=f"{slbl} bias", zorder=3)
        ax3.scatter(offs, dy_mae, marker="^", s=20, color=scol, edgecolor="black", linewidth=0.6, zorder=5)
        for b, bv, mv in zip(bars, dy_bias, dy_mae):
            if bv < 0:
                y_txt, va = bv - 0.14, "top"
            elif (mv - bv) < 0.75:
                y_txt, va = max(bv, mv) + 0.22, "bottom"
            else:
                y_txt, va = bv + 0.12, "bottom"
            ax3.text(
                b.get_x() + b.get_width() / 2.0, y_txt, f"{bv:+.1f}",
                ha="center", va=va, fontsize=5.1, color="#222222",
            )
    ax3.axhline(0.0, color="black", linewidth=0.8, zorder=2)
    ax3.axvline(3.70, color="#888888", linestyle=":", linewidth=1.0, zorder=1)
    ax3.scatter([], [], marker="^", s=22, color="#666666", edgecolor="black", linewidth=0.6, label="Triangle = |dy| MAE")
    ax3.set_xticks(x_c)
    ax3.set_xticklabels(c_lbls, fontsize=7.8)
    ax3.set_ylabel("Vertical Error / Signed dy Bias (px)")
    ax3.set_title("(C) Signed dy Bias & |dy| (v3 + XR-6, N=322)")
    lo_c = min(0.0, min(vals_all_c)) - 1.0
    hi_c = max(vals_all_c) * 1.24 + 0.5
    ax3.set_ylim(lo_c, hi_c)
    ax3.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax3.legend(fontsize=6.6, loc="upper left", ncol=2, frameon=True, framealpha=0.9)
    ax3.text(
        0.5, -0.19, "Q1–Q4: |dZ/dv| quartiles (*Q4 = top-25% grazing). Positive dy = downward bias.",
        transform=ax3.transAxes, ha="center", va="top", fontsize=6.8, color="#444444", style="italic",
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Console printing helpers
# ---------------------------------------------------------------------------

def _print_2d_table(title: str, res2d: Dict[str, Any], subset: str = "all") -> None:
    print(f"\n--- {title} [{subset}, n={res2d['subset_counts'][subset]}] ---")
    print(f"  {'Method':24s} {'|dx|':>6s} {'|dy|':>6s} {'dyBias':>7s} {'L2_mn':>6s} {'L2_md':>6s} {'L2_p95':>6s} {'App%':>5s}")
    for mname, _, _ in METHOD_SPECS:
        r = res2d["methods"][mname][subset]
        print(
            f"  {mname:24s} {r['dx_mae_px']:6.2f} {r['dy_mae_px']:6.2f} {r['dy_bias_px']:+7.2f} "
            f"{r['l2_mean_px']:6.2f} {r['l2_median_px']:6.2f} {r['l2_p95_px']:6.2f} {r['applied_pct']:5.1f}"
        )


def _print_3d_table(title: str, res3d: Dict[str, Any]) -> None:
    sc = res3d["subset_counts"]
    print(f"\n--- {title} (N_common={sc['all']} [fl={sc['floor']}, el={sc['elevated']}, top25={sc['top25_sens']}]) ---")
    print(f"  {'Method':24s} {'All':>6s} {'Floor':>6s} {'Elev':>6s} {'Top25%':>6s} {'<72px':>6s} {'>=72px':>6s}")
    for mname, _, _ in METHOD_SPECS:
        m = res3d["methods"][mname]
        def _f(k):
            v = m[k]["mae_m"]
            return f"{v:6.3f}" if v is not None else f"{'n/a':>6s}"
        print(
            f"  {mname:24s} {_f('all')} {_f('floor')} {_f('elevated')} "
            f"{_f('top25_sens')} {_f('box_lt72')} {_f('box_ge72')}"
        )


def _choose_highlighted_blends() -> Tuple[str, str, str]:
    """Read v7_dsnt_training_report.json for any val-chosen blend; otherwise default to 1.0."""
    best_iso = "M3_dsnt_v7_iso_b100"
    best_pw = "M4_dsnt_v7_pw_b100"
    reason = "default blend=1.00 (no blend override in v7_dsnt_training_report.json)"
    if V7_REPORT_JSON.exists():
        rep = json.loads(V7_REPORT_JSON.read_text(encoding="utf-8"))
        b_map = {0.5: "b050", 0.75: "b075", 1.0: "b100"}
        bi = rep.get("recommended_blend_iso") or rep.get("best_blend_iso")
        bp = rep.get("recommended_blend_pw") or rep.get("best_blend_pw")
        if bi in b_map and bp in b_map:
            best_iso = f"M3_dsnt_v7_iso_{b_map[float(bi)]}"
            best_pw = f"M4_dsnt_v7_pw_{b_map[float(bp)]}"
            reason = f"val-chosen from v7_dsnt_training_report.json (iso={bi}, pw={bp})"
    return best_iso, best_pw, reason


def main() -> None:
    print("=" * 88)
    print("  PRIORITY-3 BENCHMARK: ROI Zoom Sub-Pixel + Perspective-Weighted 5-Ch DSNT Refiner")
    print("=" * 88)

    for p in (DEFAULT_DSNT_ONNX, V7_ISO_ONNX, V7_PW_ONNX, DEFAULT_PFIRE_CORRECTOR_PATH, SOUP_A50, WEIGHTS_LEGACY, WEIGHTS_HETERO_2S):
        if not Path(p).exists():
            raise FileNotFoundError(f"Required artifact missing: {p}")

    # Load refiners & detector
    ridge = PFireAdaptiveCorrector.load(DEFAULT_PFIRE_CORRECTOR_PATH)
    est_v6 = DSNTUncertaintyEstimator(DEFAULT_DSNT_ONNX, refine_blend=1.0, num_threads=2)
    est_v7_iso = DSNTUncertaintyEstimator(V7_ISO_ONNX, refine_blend=1.0, num_threads=2)
    est_v7_pw = DSNTUncertaintyEstimator(V7_PW_ONNX, refine_blend=1.0, num_threads=2)
    print(f"Loaded v6     : in_ch={est_v6.in_channels}, crop={est_v6.crop_size}")
    print(f"Loaded v7_iso : in_ch={est_v7_iso.in_channels}, crop={est_v7_iso.crop_size}")
    print(f"Loaded v7_pw  : in_ch={est_v7_pw.in_channels}, crop={est_v7_pw.crop_size}")
    estimators = {"v6": est_v6, "v7_iso": est_v7_iso, "v7_pw": est_v7_pw}

    cam_dummy = CameraCalibrationProfile.from_fov(640, 640, 65.0, 2.8, 20.0)
    pipe = FireCCTV4LayerPipeline(SOUP_A50, cam_dummy, lifting_weights=None, conf_thr=0.50, num_threads=4)

    # Load datasets
    print("\nLoading datasets (v3/test, XR-6, Gold-93)...")
    v3_vis, v3_items, v3_imgs = load_v3_detected()
    xr6_vis, xr6_items, xr6_imgs = load_xr6_detected()
    gold_items, gold_imgs, gold_audit = load_gold93_detected(pipe)
    print(
        f"  v3/test: {len(v3_items)}/{len(v3_vis)} det | "
        f"XR-6: {len(xr6_items)}/{len(xr6_vis)} det | "
        f"Gold-93: {len(gold_items)}/93 det (SOUP box match max_d={gold_audit['max_soup_kpt_match_dist_px']} px, "
        f"fallback={gold_audit['n_fp32_cache_fallback']})"
    )

    # 1. 2D evaluation
    print("\nRunning 2D refinement methods across all 3 domains...")
    v3_preds = run_2d_methods(v3_items, v3_imgs, ridge, estimators)
    xr6_preds = run_2d_methods(xr6_items, xr6_imgs, ridge, estimators)
    gold_preds = run_2d_methods(gold_items, gold_imgs, ridge, estimators)

    res2d_v3 = evaluate_2d_domain(v3_items, v3_preds, has_geometry=True)
    res2d_xr6 = evaluate_2d_domain(xr6_items, xr6_preds, has_geometry=True)
    res2d_gold = evaluate_2d_domain(gold_items, gold_preds, has_geometry=False)

    # Combined synthetic (prefix sample_id to avoid any collision)
    comb_items: List[Dict[str, Any]] = []
    comb_preds: Dict[str, Dict[str, Dict[str, Any]]] = {m[0]: {} for m in METHOD_SPECS}
    for prefix, items_src, preds_src in (("v3:", v3_items, v3_preds), ("xr6:", xr6_items, xr6_preds)):
        for it in items_src:
            cit = dict(it)
            cit["sample_id"] = prefix + it["sample_id"]
            comb_items.append(cit)
            for mname, _, _ in METHOD_SPECS:
                comb_preds[mname][cit["sample_id"]] = preds_src[mname][it["sample_id"]]
    res2d_comb = evaluate_2d_domain(comb_items, comb_preds, has_geometry=True, include_quartiles=True)

    _print_2d_table("2D v3/test", res2d_v3, "all")
    _print_2d_table("2D v3/test", res2d_v3, "floor")
    _print_2d_table("2D v3/test", res2d_v3, "elevated")
    _print_2d_table("2D XR-6", res2d_xr6, "all")
    _print_2d_table("2D Gold-93 (REAL)", res2d_gold, "all")
    _print_2d_table("2D Combined Synth", res2d_comb, "top25_sens")

    # 2. End-to-end 3D evaluation
    print("\nLoading lifting heads & building priors for 3D evaluation...")
    head_legacy = CCTVDirectLiftingHead(WEIGHTS_LEGACY, elev_thresh=None)
    head_het2s = CCTVDirectLiftingHead(WEIGHTS_HETERO_2S, elev_thresh=None)
    v3_s1_priors, v3_s1_inl = build_v3_s1_priors(get_scene_reps(v3_vis))
    xr6_da_priors, xr6_da_inl = build_cached_depth_priors(
        CACHE_DEPTHART_ML, get_scene_reps(xr6_vis), is_disparity=True, backend_name="DepthART-MNV4-S"
    )
    print(f"  v3 S1 floor inliers={v3_s1_inl:.3f} | XR-6 DepthART floor inliers={xr6_da_inl:.3f}")

    res3d_v3_b3, raw_v3_b3 = evaluate_3d_regime(v3_items, v3_imgs, v3_preds, "B3_oracle_z_plane")
    res3d_v3_b0, raw_v3_b0 = evaluate_3d_regime(
        v3_items, v3_imgs, v3_preds, "B0_legacy_noprior", head=head_legacy
    )
    res3d_v3_b7, raw_v3_b7 = evaluate_3d_regime(
        v3_items, v3_imgs, v3_preds, "B7_het2s_s1_mop",
        head=head_het2s, priors_by_scene=v3_s1_priors,
        use_plane_mixture=True, use_heteroscedastic_fusion=True,
    )

    res3d_xr6_b3, _ = evaluate_3d_regime(xr6_items, xr6_imgs, xr6_preds, "B3_oracle_z_plane")
    res3d_xr6_b0, _ = evaluate_3d_regime(
        xr6_items, xr6_imgs, xr6_preds, "B0_legacy_noprior", head=head_legacy
    )
    res3d_xr6_b7, _ = evaluate_3d_regime(
        xr6_items, xr6_imgs, xr6_preds, "B7_het2s_depthart_mop",
        head=head_het2s, priors_by_scene=xr6_da_priors,
        use_plane_mixture=True, use_heteroscedastic_fusion=True,
    )

    _print_3d_table("3D v3/test — B3 Oracle-Z Plane", res3d_v3_b3)
    _print_3d_table("3D v3/test — B0 Legacy No-Prior", res3d_v3_b0)
    _print_3d_table("3D v3/test — B7 Het2S + S1 MoP", res3d_v3_b7)
    _print_3d_table("3D XR-6 — B0 Legacy No-Prior", res3d_xr6_b0)
    _print_3d_table("3D XR-6 — B7 Het2S + Noisy DepthART MoP", res3d_xr6_b7)

    highlights = build_highlight_scenes(v3_items, v3_preds, raw_v3_b3, raw_v3_b0, raw_v3_b7)
    print("\n--- Highlighted v3/test Scenes (b=1.00 for DSNT) ---")
    for hr in highlights:
        print(
            f"  {hr['scene_id']} ({hr['surface_group']}, {hr['fire_surface']}, "
            f"sens_v={hr['mean_sens_v_m_per_px']:.3f} m/px, box={hr['mean_max_box_px']:.1f}px)"
        )
        for mk in ("M0_raw", "M1_ridge", "M2_dsnt_v6_3ch_b100", "M3_dsnt_v7_iso_b100", "M4_dsnt_v7_pw_b100"):
            mm = hr["methods"][mk]
            b3s = f"{mm['B3_oracle_z_mae_m']:.3f}" if mm["B3_oracle_z_mae_m"] is not None else "n/a"
            b0s = f"{mm['B0_legacy_mae_m']:.3f}" if mm["B0_legacy_mae_m"] is not None else "n/a"
            b7s = f"{mm['B7_het2s_s1_mae_m']:.3f}" if mm["B7_het2s_s1_mae_m"] is not None else "n/a"
            print(f"    {mk:22s}: L2={mm['l2_mae_px']:5.2f}px |dy|={mm['dy_mae_px']:5.2f}px (bias {mm['dy_bias_px']:+5.2f}) | B3={b3s}m B0={b0s}m B7={b7s}m")

    # 3. CPU latency
    print("\nBenchmarking warmed CPU latency...")
    lat_item = next((it for it in v3_items if it["scene_id"] == "scene_00208"), v3_items[0])
    latency = benchmark_latency(lat_item, v3_imgs[lat_item["sample_id"]], est_v6, est_v7_pw, pipe)
    print(
        f"  v6 3-ch 128px  : full={latency['v6_dsnt_3ch_128']['full_estimate_median_ms']:.3f} ms "
        f"(ORT={latency['v6_dsnt_3ch_128']['ort_only_median_ms']:.3f} ms, {latency['v6_dsnt_3ch_128']['file_kb']} KB)"
    )
    print(
        f"  v7 PW 5-ch 64px: full={latency['v7_dsnt_pw_5ch_64']['full_estimate_median_ms']:.3f} ms "
        f"(ORT={latency['v7_dsnt_pw_5ch_64']['ort_only_median_ms']:.3f} ms, {latency['v7_dsnt_pw_5ch_64']['file_kb']} KB) "
        f"[{latency['speedup_v7_vs_v6_full']}x faster full / {latency['speedup_v7_vs_v6_ort']}x ORT]"
    )
    print(
        f"  YOLO 768 ROI   : median={latency['yolo_768_roi_zoom_1call']['median_ms']:.2f} ms "
        f"(crop={latency['yolo_768_roi_zoom_1call']['crop_hw']}, {latency['yolo_768_roi_zoom_1call']['onnx']})"
    )

    best_iso, best_pw, blend_reason = _choose_highlighted_blends()
    print(f"\nHighlighted figure blends: iso={best_iso}, pw={best_pw} ({blend_reason})")

    # Save JSON
    payload = {
        "metadata": {
            "v6_dsnt_onnx": str(DEFAULT_DSNT_ONNX),
            "v7_iso_onnx": str(V7_ISO_ONNX),
            "v7_pw_onnx": str(V7_PW_ONNX),
            "pfire_ridge_json": str(DEFAULT_PFIRE_CORRECTOR_PATH),
            "soup_a50_onnx": str(SOUP_A50),
            "dsnt_params": {
                "pad_ratio": est_v7_pw.pad_ratio,
                "min_peak_for_refine": est_v7_pw.min_peak_for_refine,
                "max_shift_for_refine_px": est_v7_pw.max_shift_for_refine_px,
                "clamp_to_box": bool(getattr(est_v7_pw, "clamp_to_box", False)),
            },
            "use_temporal_filter": False,
            "s1_distortion": S1_DISTORTION,
            "v3_s1_mean_floor_inlier_ratio": _r(v3_s1_inl, 3),
            "xr6_depthart_mean_floor_inlier_ratio": _r(xr6_da_inl, 3),
            "gold93_bbox_recovery": gold_audit,
            "highlighted_blends": {
                "iso": best_iso,
                "pw": best_pw,
                "reason": blend_reason,
            },
        },
        "eval_2d": {
            "v3_test": res2d_v3,
            "xr6": res2d_xr6,
            "gold93": res2d_gold,
            "combined_synth": res2d_comb,
        },
        "eval_3d": {
            "v3_test": {
                "B3_oracle_z_plane": res3d_v3_b3,
                "B0_legacy_noprior": res3d_v3_b0,
                "B7_het2s_s1_mop": res3d_v3_b7,
            },
            "xr6": {
                "B3_oracle_z_plane": res3d_xr6_b3,
                "B0_legacy_noprior": res3d_xr6_b0,
                "B7_het2s_depthart_mop": res3d_xr6_b7,
            },
        },
        "highlight_scenes_v3": highlights,
        "latency_cpu": latency,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nSaved JSON -> {OUT_JSON}")

    # Save 3-panel 300-DPI figure
    make_figure(
        res2d_v3, res2d_xr6, res2d_gold, res2d_comb,
        res3d_v3_b0, res3d_v3_b7, res3d_xr6_b0, res3d_xr6_b7,
        best_iso, best_pw, OUT_PNG,
    )
    print(f"Saved PNG  -> {OUT_PNG}")


if __name__ == "__main__":
    main()

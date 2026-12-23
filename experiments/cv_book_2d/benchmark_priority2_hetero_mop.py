"""
Priority-2 Benchmark: Heteroscedastic 32-D Lifting Head + Bayesian Mixture of Planes
====================================================================================
Evaluates 6 configurations (single-frame, use_temporal_filter=False, zero-fabrication,
exact paired N_common):
  B0_legacy_3out             : cctv_lifting_head_ctx.npz (no prior)
  B1_hetero_5out_legacy_fuse : cctv_lifting_head_ctx_hetero.npz, use_heteroscedastic_fusion=False
  B2_hetero_5out_iv_fuse     : cctv_lifting_head_ctx_hetero.npz, use_heteroscedastic_fusion=True
  B3_legacy_heuristic_prior  : cctv_lifting_head_ctx.npz + prior, use_plane_mixture=False
  B4_legacy_bayesian_mop     : cctv_lifting_head_ctx.npz + prior, use_plane_mixture=True
  B5_hetero_bayesian_mop     : cctv_lifting_head_ctx_hetero.npz + prior,
                               use_plane_mixture=True, use_heteroscedastic_fusion=True

Across 4 regimes:
  (a) v3/test (92 visible, frozen W1 detections `direction_b_frozen_2d.json`), no prior (B0-B2),
      plus per-scene elevated table highlighting scene_00236, scene_00220, scene_00208.
  (b) v3/test with controlled S1 H_bg prior (mesh-derived depth + mild drift) AND noisy real
      cached DAv2-Small / DepthART MNV4-S priors (`.cache_dav2_v3_scenes.npz`,
      `.cache_depthart_v3_scenes.npz`).
  (c) XR-6 (6 unseen cross-room layouts, `test_cross_room.jsonl`, n=231, cached
      `.cache_v6_fp32_ml_test.json`): B0-B2 (both joint and zero-shot 24-room heads) plus
      noisy `.cache_depthart_ml_scenes.npz` (B3 vs B4/B5).
  (d) Uncertainty calibration (Gaussian NLL, Spearman/Pearson r(|err|, sigma), 1-sigma/2-sigma
      empirical coverage) and pure-NumPy CPU latency (us/call).

Saves:
  - experiments/cv_book_2d/output/paper_priority2_hetero_mop.json
  - experiments/cv_book_2d/output/paper_priority2_hetero_mop.png  (300 DPI)
"""

from __future__ import annotations

import json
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

from benchmark_static_elevation_prior import render_mesh_depth_map  # noqa: E402
from cctv_geometry_3d import (  # noqa: E402
    CCTVDirectLiftingHead,
    CCTVGroundPlaneLocalizer,
    DEFAULT_LIFTING_WEIGHTS,
)
from static_elevation_prior import StaticRoomElevationPrior  # noqa: E402

SAM_ROOT = Path(r"D:\LAB\SAM_Experiment")
DS_V3 = Path(os.environ.get("FIREGROUNDER_DS_V3", str(SAM_ROOT / "working/synthetic_fire_3d_v3")))
DS_ML = Path(os.environ.get("FIREGROUNDER_DS_ML", str(SAM_ROOT / "working/synthetic_fire_3d_multilayout")))

FROZEN_W1_JSON = HERE / "output" / "direction_b_frozen_2d.json"
CACHE_V6_ML = HERE / "output" / ".cache_v6_fp32_ml_test.json"
CACHE_DAV2_V3 = HERE / "output" / ".cache_dav2_v3_scenes.npz"
CACHE_DEPTHART_V3 = HERE / "output" / ".cache_depthart_v3_scenes.npz"
CACHE_DEPTHART_ML = HERE / "output" / ".cache_depthart_ml_scenes.npz"

WEIGHTS_LEGACY = Path(DEFAULT_LIFTING_WEIGHTS)
WEIGHTS_HETERO = DEPTH3D_DIR / "weights" / "cctv_lifting_head_ctx_hetero.npz"
WEIGHTS_HETERO_2S = DEPTH3D_DIR / "weights" / "cctv_lifting_head_ctx_hetero_2stage.npz"
WEIGHTS_LEGACY_24R = HERE / "output" / "cctv_lifting_head_ctx_24rooms_only.npz"
WEIGHTS_HETERO_24R = HERE / "output" / "cctv_lifting_head_ctx_hetero_24rooms.npz"
WEIGHTS_HETERO_2S_24R = HERE / "output" / "cctv_lifting_head_ctx_hetero_2stage_24rooms.npz"

OUT_JSON = HERE / "output" / "paper_priority2_hetero_mop.json"
OUT_PNG = HERE / "output" / "paper_priority2_hetero_mop.png"

S1_DISTORTION = {"scale": 1.35, "inv_shift": -0.02, "rel_noise": 0.03, "seed": 2026}
HIGHLIGHT_SCENES = ("scene_00236", "scene_00220", "scene_00208")

CONFIG_NAMES_NOPRIOR = (
    "B0_legacy_3out",
    "B1_hetero_5out_legacy_fuse",
    "B2_hetero_5out_iv_fuse",
    "B6_het2s_iv",
)
CONFIG_NAMES_ALL = (
    "B0_legacy_3out",
    "B1_hetero_5out_legacy_fuse",
    "B2_hetero_5out_iv_fuse",
    "B6_het2s_iv",
    "B3_legacy_heuristic_prior",
    "B4_legacy_bayesian_mop",
    "B5_hetero_bayesian_mop",
    "B7_het2s_mop",
)


# ---------------------------------------------------------------------------
# Pure-NumPy statistics helpers
# ---------------------------------------------------------------------------

def _rankdata_avg(x: np.ndarray) -> np.ndarray:
    """Pure-NumPy average ranks for ties (matches scipy.stats.rankdata)."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    if n == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    sx = x[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and sx[j] == sx[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def pearson_r(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2:
        return None
    dx = x - x.mean()
    dy = y - y.mean()
    denom = float(np.sqrt(np.dot(dx, dx) * np.dot(dy, dy)))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(dx, dy) / denom)


def spearman_r(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2:
        return None
    return pearson_r(_rankdata_avg(x), _rankdata_avg(y))


def _r(val: Optional[float], nd: int = 4) -> Optional[float]:
    if val is None or not np.isfinite(val):
        return None
    return round(float(val), nd)


def summarize_errors(errs: Sequence[float]) -> Dict[str, Any]:
    if not errs:
        return {
            "n": 0,
            "mae_m": None,
            "median_m": None,
            "p90_m": None,
            "p95_m": None,
            "max_m": None,
            "within_0_5m_pct": None,
            "within_1_0m_pct": None,
        }
    arr = np.asarray(errs, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mae_m": _r(float(np.mean(arr)), 4),
        "median_m": _r(float(np.median(arr)), 4),
        "p90_m": _r(float(np.percentile(arr, 90.0)), 4),
        "p95_m": _r(float(np.percentile(arr, 95.0)), 4),
        "max_m": _r(float(np.max(arr)), 4),
        "within_0_5m_pct": _r(float(np.mean(arr <= 0.5) * 100.0), 1),
        "within_1_0m_pct": _r(float(np.mean(arr <= 1.0) * 100.0), 1),
    }


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_v3_frozen() -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray]]:
    frozen = json.loads(FROZEN_W1_JSON.read_text(encoding="utf-8"))
    samples = frozen["samples"]
    assert len(samples) == 92, f"Expected 92 visible v3/test samples, got {len(samples)}"
    items: List[Dict[str, Any]] = []
    imgs: Dict[str, np.ndarray] = {}
    for s in samples:
        sid = str(s["sample_id"])
        im_path = DS_V3 / str(s["image_path"]).replace("\\", "/")
        im = cv2.imread(str(im_path), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(f"Cannot read image: {im_path}")
        imgs[sid] = im
        cam = s["camera"]
        K = np.asarray(cam["K"], dtype=np.float64)
        R = np.asarray(cam["R_world_to_camera"], dtype=np.float64)
        C = np.asarray(cam["camera_position"], dtype=np.float64)
        n_cam = np.asarray(cam["n_cam"], dtype=np.float64)
        height_m = float(cam["height_m"])
        gt_w = np.asarray(s["fire_xyz_world"], dtype=np.float64)
        gt_cam = np.asarray(s["fire_xyz_cam_gt"], dtype=np.float64)
        detected = bool(s.get("detected")) and s.get("prediction") is not None
        pred = s["prediction"] if detected else None
        items.append({
            "sample_id": sid,
            "scene_id": str(s["scene_id"]),
            "frame_index": int(s["frame_index"]),
            "W": int(s["image_size"][0]),
            "H": int(s["image_size"][1]),
            "surface_group": str(s["surface_group"]),
            "fire_surface": str(s["fire_surface"]),
            "z_elev_gt_m": float(s["z_elev_gt_m"]),
            "K": K,
            "R": R,
            "C": C,
            "n_cam": n_cam,
            "height_m": height_m,
            "gt_w": gt_w,
            "gt_cam": gt_cam,
            "detected": detected,
            "kx": float(pred["kx"]) if pred else None,
            "ky": float(pred["ky"]) if pred else None,
            "box_xyxy": [float(v) for v in pred["box_xyxy"]] if pred else None,
            "err_2d_px": float(pred["err_2d_px"]) if pred and pred.get("err_2d_px") is not None else None,
        })
    return items, imgs


def load_xr6() -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray]]:
    rows = [
        json.loads(ln)
        for ln in (DS_ML / "test_cross_room.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    det_cache = json.loads(CACHE_V6_ML.read_text(encoding="utf-8"))
    items: List[Dict[str, Any]] = []
    imgs: Dict[str, np.ndarray] = {}
    for r in rows:
        if not r.get("fire_visible", True):
            continue
        sid = str(r["sample_id"])
        im_path = DS_ML / str(r["image_path"]).replace("\\", "/")
        im = cv2.imread(str(im_path), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(f"Cannot read image: {im_path}")
        imgs[sid] = im
        cam = r["camera"]
        K = np.asarray(cam["K"], dtype=np.float64)
        R = np.asarray(cam["R_world_to_camera"], dtype=np.float64)
        C = np.asarray(cam["camera_position"], dtype=np.float64)
        n_cam = R[:, 2] / np.linalg.norm(R[:, 2])
        height_m = float(C[2])
        gt_w = np.asarray(r["fire_xyz_world"], dtype=np.float64)
        gt_cam = R @ (gt_w - C)
        is_elev = str(r.get("fire_surface", "floor")) != "floor"
        ds = det_cache.get(sid, [])
        d0 = ds[0] if ds else None
        gt_px = r.get("p_fire_pixel")
        err_2d = (
            float(np.hypot(float(d0["kx"]) - float(gt_px[0]), float(d0["ky"]) - float(gt_px[1])))
            if (d0 is not None and gt_px is not None)
            else None
        )
        items.append({
            "sample_id": sid,
            "scene_id": str(r["scene_id"]),
            "layout_id": str(r.get("layout_id", "")),
            "frame_index": int(r["frame_index"]),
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
            "detected": d0 is not None,
            "kx": float(d0["kx"]) if d0 else None,
            "ky": float(d0["ky"]) if d0 else None,
            "box_xyxy": [float(v) for v in d0["box_xyxy"]] if d0 else None,
            "err_2d_px": err_2d,
        })
    return items, imgs


# ---------------------------------------------------------------------------
# Prior construction (exact S1 mesh-derived + cached real depth maps)
# ---------------------------------------------------------------------------

def get_scene_reps(items: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    reps: Dict[str, Dict[str, Any]] = {}
    for it in items:
        sid = it["scene_id"]
        if sid not in reps or it["frame_index"] < reps[sid]["frame_index"]:
            reps[sid] = it
    return reps


def build_v3_s1_priors(scene_reps: Dict[str, Dict[str, Any]]) -> Tuple[Dict[str, StaticRoomElevationPrior], float]:
    rm = json.loads((DS_V3 / "room_mesh.json").read_text(encoding="utf-8"))
    verts = np.asarray(rm["vertices"], dtype=np.float64)
    faces = np.asarray(rm["faces"], dtype=np.int32)
    sc = S1_DISTORTION["scale"]
    sh = S1_DISTORTION["inv_shift"]
    noise_std = S1_DISTORTION["rel_noise"]
    rng = np.random.default_rng(S1_DISTORTION["seed"])
    priors: Dict[str, StaticRoomElevationPrior] = {}
    inliers: List[float] = []
    for sid, r in sorted(scene_reps.items()):
        zg = render_mesh_depth_map(
            verts, faces, r["K"], r["R"], r["C"],
            H=160, W=160, orig_H=r["H"], orig_W=r["W"],
        )
        inv_c = (1.0 / np.clip(zg, 0.4, 25.0) - sh) / sc
        inv_c = inv_c * (1.0 + rng.normal(0.0, noise_std, size=inv_c.shape))
        z_corrupt = (1.0 / np.clip(inv_c, 0.015, 4.0)).astype(np.float32)
        p = StaticRoomElevationPrior.from_raw_depth_map(
            z_corrupt, r["K"], r["height_m"], r["n_cam"],
            is_disparity=False, backend_name="S1_Mild_Drift",
        )
        priors[sid] = p
        inliers.append(float(p.floor_inlier_ratio))
    return priors, float(np.mean(inliers)) if inliers else 0.0


def build_cached_depth_priors(
    cache_path: Path,
    scene_reps: Dict[str, Dict[str, Any]],
    is_disparity: bool,
    backend_name: str,
) -> Tuple[Dict[str, StaticRoomElevationPrior], float]:
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing cached depth maps: {cache_path}")
    z_npz = np.load(str(cache_path))
    priors: Dict[str, StaticRoomElevationPrior] = {}
    inliers: List[float] = []
    for sid, r in sorted(scene_reps.items()):
        if sid not in z_npz:
            continue
        d_map = z_npz[sid].astype(np.float32)
        p = StaticRoomElevationPrior.from_raw_depth_map(
            d_map, r["K"], r["height_m"], r["n_cam"],
            is_disparity=is_disparity, backend_name=backend_name,
        )
        priors[sid] = p
        inliers.append(float(p.floor_inlier_ratio))
    return priors, float(np.mean(inliers)) if inliers else 0.0


# ---------------------------------------------------------------------------
# Single-frame evaluation & paired N_common aggregation
# ---------------------------------------------------------------------------

def run_config(
    items: Sequence[Dict[str, Any]],
    imgs: Dict[str, np.ndarray],
    head: CCTVDirectLiftingHead,
    priors_by_scene: Optional[Dict[str, StaticRoomElevationPrior]],
    use_plane_mixture: bool,
    use_heteroscedastic_fusion: bool,
) -> Dict[str, Dict[str, Any]]:
    per_sample: Dict[str, Dict[str, Any]] = {}
    for it in items:
        if not it["detected"]:
            continue
        sid = it["sample_id"]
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
        res = loc.localize(
            it["kx"], it["ky"],
            box_xyxy=it["box_xyxy"],
            image_size=(it["W"], it["H"]),
            use_temporal_filter=False,
            frame_bgr=imgs[sid],
        )
        if res is None or res.xyz_cam is None or not np.all(np.isfinite(res.xyz_cam)):
            per_sample[sid] = {"localized": False}
            continue
        err_3d = float(np.linalg.norm(res.xyz_cam - it["gt_cam"]))
        post = getattr(res, "plane_posterior", None)
        per_sample[sid] = {
            "localized": True,
            "scene_id": it["scene_id"],
            "surface_group": it["surface_group"],
            "fire_surface": it["fire_surface"],
            "z_elev_gt_m": it["z_elev_gt_m"],
            "err_3d_m": err_3d,
            "source": str(res.source),
            "elev_prob": float(getattr(res, "elev_prob", 0.0)),
            "z_elev_m": float(getattr(res, "z_elev_m", 0.0)),
            "sigma_z_elev_m": getattr(res, "sigma_z_elev_m", None),
            "sigma_z_direct_m": getattr(res, "sigma_z_direct_m", None),
            "w_out": float(post.outlier_weight) if post is not None else None,
            "z_post_m": float(post.z_mean_m) if post is not None else None,
        }
    return per_sample


def aggregate_paired(
    items: Sequence[Dict[str, Any]],
    results_by_cfg: Dict[str, Dict[str, Dict[str, Any]]],
    cfg_names: Sequence[str],
    legacy_thresh: float = 0.5,
) -> Dict[str, Any]:
    item_map = {it["sample_id"]: it for it in items}
    n_visible = len(items)
    n_detected = sum(1 for it in items if it["detected"])

    common_ids = None
    for cname in cfg_names:
        ok_ids = {sid for sid, rec in results_by_cfg[cname].items() if rec.get("localized", False)}
        common_ids = ok_ids if common_ids is None else (common_ids & ok_ids)
    common_list = sorted(common_ids or set())
    common_fl = [sid for sid in common_list if item_map[sid]["surface_group"] == "floor"]
    common_el = [sid for sid in common_list if item_map[sid]["surface_group"] == "elevated"]

    out_cfgs: Dict[str, Any] = {}
    for cname in cfg_names:
        rmap = results_by_cfg[cname]
        n_loc = sum(1 for rec in rmap.values() if rec.get("localized", False))
        e_all = [rmap[sid]["err_3d_m"] for sid in common_list]
        e_fl = [rmap[sid]["err_3d_m"] for sid in common_fl]
        e_el = [rmap[sid]["err_3d_m"] for sid in common_el]
        w_outs_el = [rmap[sid]["w_out"] for sid in common_el if rmap[sid]["w_out"] is not None]
        w_outs_all = [rmap[sid]["w_out"] for sid in common_list if rmap[sid]["w_out"] is not None]
        ze_abs_el = [abs(rmap[sid]["z_elev_m"] - item_map[sid]["z_elev_gt_m"]) for sid in common_el]
        s_all = summarize_errors(e_all)
        s_fl = summarize_errors(e_fl)
        s_el = summarize_errors(e_el)
        out_cfgs[cname] = {
            "n_localized": n_loc,
            "all": s_all,
            "floor": s_fl,
            "elevated": s_el,
            "all_mae_m": s_all["mae_m"],
            "all_med_m": s_all["median_m"],
            "all_p95_m": s_all["p95_m"],
            "floor_mae_m": s_fl["mae_m"],
            "elev_mae_m": s_el["mae_m"],
            "elev_med_m": s_el["median_m"],
            "elev_p95_m": s_el["p95_m"],
            "elev_max_m": s_el["max_m"],
            "elev_ze_mae_m": _r(float(np.mean(ze_abs_el)), 4) if ze_abs_el else None,
            "mean_w_out_elev": _r(float(np.mean(w_outs_el)), 4) if w_outs_el else None,
            "mean_w_out_all": _r(float(np.mean(w_outs_all)), 4) if w_outs_all else None,
            "n_post_elev": len(w_outs_el),
        }

    return {
        "n_visible": n_visible,
        "n_detected": n_detected,
        "n_common": len(common_list),
        "n_common_floor": len(common_fl),
        "n_common_elevated": len(common_el),
        "configs": out_cfgs,
    }


def evaluate_regime(
    items: Sequence[Dict[str, Any]],
    imgs: Dict[str, np.ndarray],
    head_legacy: CCTVDirectLiftingHead,
    head_hetero: CCTVDirectLiftingHead,
    priors_by_scene: Optional[Dict[str, StaticRoomElevationPrior]],
    include_prior_configs: bool = True,
    head_hetero_2s: Optional[CCTVDirectLiftingHead] = None,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Dict[str, Any]]]]:
    cfg_specs = [
        ("B0_legacy_3out", head_legacy, None, False, False),
        ("B1_hetero_5out_legacy_fuse", head_hetero, None, False, False),
        ("B2_hetero_5out_iv_fuse", head_hetero, None, False, True),
    ]
    if head_hetero_2s is not None:
        cfg_specs.append(("B6_het2s_iv", head_hetero_2s, None, False, True))
    if include_prior_configs and priors_by_scene is not None:
        cfg_specs.extend([
            ("B3_legacy_heuristic_prior", head_legacy, priors_by_scene, False, False),
            ("B4_legacy_bayesian_mop", head_legacy, priors_by_scene, True, False),
            ("B5_hetero_bayesian_mop", head_hetero, priors_by_scene, True, True),
        ])
        if head_hetero_2s is not None:
            cfg_specs.append(("B7_het2s_mop", head_hetero_2s, priors_by_scene, True, True))
    raw: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for cname, hd, pr, use_mop, use_iv in cfg_specs:
        raw[cname] = run_config(items, imgs, hd, pr, use_mop, use_iv)
    names = [c[0] for c in cfg_specs]
    summary = aggregate_paired(items, raw, names)
    return summary, raw


def build_per_scene_elev_table(
    items: Sequence[Dict[str, Any]],
    raw_noprior: Dict[str, Dict[str, Dict[str, Any]]],
    raw_s1: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
) -> List[Dict[str, Any]]:
    by_scene: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in items:
        if it["surface_group"] == "elevated" and it["detected"]:
            by_scene[it["scene_id"]].append(it)

    table: List[Dict[str, Any]] = []
    for sid in sorted(by_scene.keys()):
        s_items = by_scene[sid]
        gt_z = float(np.mean([it["z_elev_gt_m"] for it in s_items]))
        surf = s_items[0]["fire_surface"]
        row: Dict[str, Any] = {
            "scene_id": sid,
            "highlight": sid in HIGHLIGHT_SCENES,
            "fire_surface": surf,
            "n_elev": len(s_items),
            "gt_z_m": _r(gt_z, 3),
        }
        for cname in CONFIG_NAMES_NOPRIOR:
            if cname not in raw_noprior:
                continue
            vals = [raw_noprior[cname][it["sample_id"]]["err_3d_m"] for it in s_items if raw_noprior[cname][it["sample_id"]].get("localized")]
            z_vals = [raw_noprior[cname][it["sample_id"]]["z_elev_m"] for it in s_items if raw_noprior[cname][it["sample_id"]].get("localized")]
            row[f"{cname}_mae_m"] = _r(float(np.mean(vals)), 4) if vals else None
            row[f"{cname}_z_pred_m"] = _r(float(np.mean(z_vals)), 3) if z_vals else None
        if raw_s1 is not None:
            for cname in ("B3_legacy_heuristic_prior", "B4_legacy_bayesian_mop", "B5_hetero_bayesian_mop", "B7_het2s_mop"):
                if cname not in raw_s1:
                    continue
                vals = [raw_s1[cname][it["sample_id"]]["err_3d_m"] for it in s_items if raw_s1[cname][it["sample_id"]].get("localized")]
                w_outs = [raw_s1[cname][it["sample_id"]]["w_out"] for it in s_items if raw_s1[cname][it["sample_id"]].get("w_out") is not None]
                z_posts = [raw_s1[cname][it["sample_id"]]["z_post_m"] for it in s_items if raw_s1[cname][it["sample_id"]].get("z_post_m") is not None]
                row[f"S1_{cname}_mae_m"] = _r(float(np.mean(vals)), 4) if vals else None
                if z_posts:
                    row[f"S1_{cname}_z_post_m"] = _r(float(np.mean(z_posts)), 3)
                if w_outs:
                    row[f"S1_{cname}_w_out"] = _r(float(np.mean(w_outs)), 3)
        table.append(row)
    table.sort(key=lambda r: (r["B0_legacy_3out_mae_m"] or -1.0), reverse=True)
    return table


# ---------------------------------------------------------------------------
# Uncertainty calibration
# ---------------------------------------------------------------------------

def _calib_stats(errs: np.ndarray, sigmas: np.ndarray) -> Dict[str, Any]:
    if errs.size == 0:
        return {"n": 0}
    sig = np.maximum(sigmas, 1e-6)
    abs_e = np.abs(errs)
    nll = float(np.mean(0.5 * np.log(2.0 * np.pi * sig * sig) + 0.5 * (errs / sig) ** 2))
    # Homoscedastic oracle-std reference NLL for comparison
    rms = max(float(np.sqrt(np.mean(errs ** 2))), 1e-6)
    nll_homo_oracle = float(0.5 * np.log(2.0 * np.pi * rms * rms) + 0.5)
    return {
        "n": int(errs.size),
        "mae": _r(float(np.mean(abs_e)), 4),
        "rmse": _r(rms, 4),
        "mean_sigma": _r(float(np.mean(sig)), 4),
        "median_sigma": _r(float(np.median(sig)), 4),
        "min_sigma": _r(float(np.min(sig)), 4),
        "max_sigma": _r(float(np.max(sig)), 4),
        "gaussian_nll": _r(nll, 4),
        "homoscedastic_oracle_nll": _r(nll_homo_oracle, 4),
        "spearman_r": _r(spearman_r(abs_e, sig), 4),
        "pearson_r": _r(pearson_r(abs_e, sig), 4),
        "cov_1sigma_pct": _r(float(np.mean(abs_e <= sig) * 100.0), 1),
        "cov_2sigma_pct": _r(float(np.mean(abs_e <= 2.0 * sig) * 100.0), 1),
    }


def evaluate_calibration(
    items: Sequence[Dict[str, Any]],
    imgs: Dict[str, np.ndarray],
    head_hetero: CCTVDirectLiftingHead,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    ze_errs, ze_sigs = [], []
    lz_errs, lz_sigs = [], []
    zd_errs, zd_sigs = [], []
    cls_ok, cls_el_ok, cls_fl_ok = [], [], []

    for it in items:
        if not it["detected"]:
            continue
        ep, ze, zd, sig_ze, sig_zd = head_hetero.predict_with_uncertainty(
            it["kx"], it["ky"], it["box_xyxy"], it["W"], it["H"],
            it["K"], it["height_m"], it["n_cam"], frame_bgr=imgs[it["sample_id"]],
        )
        is_el = it["surface_group"] == "elevated"
        pred_el = float(ep) >= float(head_hetero.elev_thresh)
        ok = 1.0 if (pred_el == is_el) else 0.0
        cls_ok.append(ok)
        (cls_el_ok if is_el else cls_fl_ok).append(ok)
        if not is_el:
            continue
        if sig_ze is not None:
            ze_errs.append(float(ze) - it["z_elev_gt_m"])
            ze_sigs.append(float(sig_ze))
        if sig_zd is not None and zd > 1e-4 and it["gt_cam"][2] > 1e-4:
            sig_lz = float(sig_zd) / float(zd)
            lz_errs.append(float(np.log(zd) - np.log(it["gt_cam"][2])))
            lz_sigs.append(sig_lz)
            zd_errs.append(float(zd - it["gt_cam"][2]))
            zd_sigs.append(float(sig_zd))

    arrays = {
        "ze_abs_err": np.abs(np.asarray(ze_errs, dtype=np.float64)),
        "ze_sigma": np.asarray(ze_sigs, dtype=np.float64),
        "lz_abs_err": np.abs(np.asarray(lz_errs, dtype=np.float64)),
        "lz_sigma": np.asarray(lz_sigs, dtype=np.float64),
    }
    stats = {
        "cls_acc_pct": _r(float(np.mean(cls_ok) * 100.0), 1) if cls_ok else None,
        "cls_floor_acc_pct": _r(float(np.mean(cls_fl_ok) * 100.0), 1) if cls_fl_ok else None,
        "cls_elev_acc_pct": _r(float(np.mean(cls_el_ok) * 100.0), 1) if cls_el_ok else None,
        "z_elev": _calib_stats(np.asarray(ze_errs, dtype=np.float64), np.asarray(ze_sigs, dtype=np.float64)),
        "log_z": _calib_stats(np.asarray(lz_errs, dtype=np.float64), np.asarray(lz_sigs, dtype=np.float64)),
        "z_direct_m": _calib_stats(np.asarray(zd_errs, dtype=np.float64), np.asarray(zd_sigs, dtype=np.float64)),
    }
    return stats, arrays


def benchmark_runtime(
    sample_item: Dict[str, Any],
    sample_img: np.ndarray,
    head_hetero: CCTVDirectLiftingHead,
    sample_prior: StaticRoomElevationPrior,
) -> Dict[str, Any]:
    kx, ky, box = sample_item["kx"], sample_item["ky"], sample_item["box_xyxy"]
    W, H = sample_item["W"], sample_item["H"]
    K, h_cam, n_cam = sample_item["K"], sample_item["height_m"], sample_item["n_cam"]

    # 1. predict_with_uncertainty (full call including 32-D feature extraction with frame_bgr)
    for _ in range(100):
        head_hetero.predict_with_uncertainty(kx, ky, box, W, H, K, h_cam, n_cam, frame_bgr=sample_img)
    n_pred = 2000
    t0 = time.perf_counter()
    for _ in range(n_pred):
        head_hetero.predict_with_uncertainty(kx, ky, box, W, H, K, h_cam, n_cam, frame_bgr=sample_img)
    pred_with_img_us = (time.perf_counter() - t0) * 1e6 / n_pred

    # 1b. predict_with_uncertainty (22-D geometry only, frame_bgr=None)
    for _ in range(100):
        head_hetero.predict_with_uncertainty(kx, ky, box, W, H, K, h_cam, n_cam, frame_bgr=None)
    t0 = time.perf_counter()
    for _ in range(n_pred):
        head_hetero.predict_with_uncertainty(kx, ky, box, W, H, K, h_cam, n_cam, frame_bgr=None)
    pred_geom_only_us = (time.perf_counter() - t0) * 1e6 / n_pred

    # 2. extract_plane_modes (1-time setup per room)
    t0 = time.perf_counter()
    for _ in range(5):
        if hasattr(sample_prior, "_plane_modes"):
            sample_prior._plane_modes = None
        sample_prior.extract_plane_modes()
    extract_ms = (time.perf_counter() - t0) * 1e3 / 5.0

    # 3. infer_elevation_posterior (cached plane modes)
    pq = sample_prior.query(kx, ky)
    for _ in range(200):
        sample_prior.infer_elevation_posterior(1.12, 0.12, prior_q=pq)
    n_post = 5000
    t0 = time.perf_counter()
    for _ in range(n_post):
        sample_prior.infer_elevation_posterior(1.12, 0.12, prior_q=pq)
    post_us = (time.perf_counter() - t0) * 1e6 / n_post

    return {
        "predict_with_uncertainty_32d_us": _r(pred_with_img_us, 2),
        "predict_with_uncertainty_no_img_us": _r(pred_geom_only_us, 2),
        "extract_plane_modes_ms": _r(extract_ms, 2),
        "infer_elevation_posterior_us": _r(post_us, 2),
        "n_calls_predict": n_pred,
        "n_calls_posterior": n_post,
    }


# ---------------------------------------------------------------------------
# Publication Figure (3-panel horizontal, 300 DPI)
# ---------------------------------------------------------------------------

def _norm_pdf(z: np.ndarray, mu: float, sig: float) -> np.ndarray:
    s = max(float(sig), 1e-4)
    return np.exp(-0.5 * ((z - mu) / s) ** 2) / (s * np.sqrt(2.0 * np.pi))


def make_figure(
    res_v3_s1: Dict[str, Any],
    res_v3_da: Dict[str, Any],
    res_xr6_da: Dict[str, Any],
    cal_v3: Dict[str, Any],
    cal_xr6: Dict[str, Any],
    arr_v3: Dict[str, np.ndarray],
    arr_xr6: Dict[str, np.ndarray],
    case_236: Dict[str, Any],
    out_png: Path,
    cal_label: str = "1S",
    cal_v3_alt: Optional[Dict[str, Any]] = None,
    cal_xr6_alt: Optional[Dict[str, Any]] = None,
    alt_label: str = "1S",
    arr_v3_alt: Optional[Dict[str, np.ndarray]] = None,
    arr_xr6_alt: Optional[Dict[str, np.ndarray]] = None,
) -> None:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.labelweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(16.5, 5.1), dpi=300)
    fig.subplots_adjust(left=0.048, right=0.985, top=0.84, bottom=0.14, wspace=0.26)

    # ---- Panel A: Elevated 3D MAE across 3 regimes ----
    regimes = [
        ("v3/test\n(clean S1)", res_v3_s1),
        ("v3/test\n(noisy DepthART)", res_v3_da),
        ("XR-6\n(noisy DepthART)", res_xr6_da),
    ]
    has_b7 = "B7_het2s_mop" in res_v3_s1["configs"]
    bar_cfgs = [
        ("B0_legacy_3out", "B0 Legacy (no prior)", "#6c757d"),
        ("B3_legacy_heuristic_prior", "B3 Legacy Heuristic", "#d62728"),
        ("B4_legacy_bayesian_mop", "B4 Legacy + MoP", "#ff7f0e"),
        ("B5_hetero_bayesian_mop", "B5 Het-1S + MoP", "#1f77b4"),
    ]
    if has_b7:
        bar_cfgs.append(("B7_het2s_mop", "B7 Het-2S + MoP", "#2ca02c"))
    else:
        bar_cfgs.insert(1, ("B2_hetero_5out_iv_fuse", "B2 Hetero IV (no prior)", "#2ca02c"))
    x = np.arange(len(regimes))
    w = 0.155
    offsets = (np.arange(len(bar_cfgs)) - 0.5 * (len(bar_cfgs) - 1)) * w
    max_val = 0.0
    for j, (ckey, label, color) in enumerate(bar_cfgs):
        vals = [float(reg["configs"][ckey]["elev_mae_m"] or 0.0) for _, reg in regimes]
        max_val = max(max_val, max(vals))
        bars = ax_a.bar(x + offsets[j], vals, width=w * 0.92, label=label, color=color, edgecolor="white", linewidth=0.5, zorder=3)
        for b, v in zip(bars, vals):
            ax_a.text(
                b.get_x() + b.get_width() * 0.5,
                v + 0.035,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.9,
                fontweight="bold",
                color=color if color != "#6c757d" else "#333333",
                rotation=0,
            )
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([r[0] for r in regimes], fontsize=9.0)
    ax_a.set_ylabel("Elevated 3D MAE (m)")
    ax_a.set_ylim(0.0, max(1.0, max_val * 1.24))
    ax_a.set_title("(A) Elevated 3D Error: Clean vs. Noisy $H_{bg}$", pad=10)
    ax_a.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.9, ncol=1)

    # ---- Panel B: Uncertainty reliability scatter |z_pred - z_gt| vs sigma_z_elev ----
    sv = arr_v3["ze_sigma"]
    ev = arr_v3["ze_abs_err"]
    sx = arr_xr6["ze_sigma"]
    ex = arr_xr6["ze_abs_err"]
    s_parts = [sv, sx]
    e_parts = [ev, ex]
    if arr_xr6_alt is not None and arr_v3_alt is not None:
        sa = np.concatenate([arr_xr6_alt["ze_sigma"], arr_v3_alt["ze_sigma"]])
        ea = np.concatenate([arr_xr6_alt["ze_abs_err"], arr_v3_alt["ze_abs_err"]])
        ax_b.scatter(sa, ea, s=18, alpha=0.40, color="#1f77b4", marker="s", edgecolors="none", label=f"Het-{alt_label} (all elev, n={sa.size})", zorder=2)
        s_parts.append(sa)
        e_parts.append(ea)
    ax_b.scatter(sx, ex, s=22, alpha=0.68, color="#2ca02c", edgecolors="none", label=f"Het-{cal_label} XR-6 (n={sx.size})", zorder=3)
    ax_b.scatter(sv, ev, s=38, alpha=0.92, color="#d62728", marker="^", edgecolors="white", linewidths=0.4, label=f"Het-{cal_label} v3/test (n={sv.size})", zorder=4)

    all_s = np.concatenate([p for p in s_parts if p.size])
    all_e = np.concatenate([p for p in e_parts if p.size])
    s_lim = max(0.24, float(np.max(all_s)) * 1.12) if all_s.size else 0.30
    e_lim = max(0.65, float(np.max(all_e)) * 1.15) if all_e.size else 0.80
    xs = np.linspace(0.0, s_lim, 100)
    ax_b.plot(xs, xs, "--", color="#2ca02c", lw=1.2, label=r"$|e| = 1\sigma$ (68% target)", zorder=2)
    ax_b.plot(xs, 2.0 * xs, ":", color="#ff7f0e", lw=1.3, label=r"$|e| = 2\sigma$ (95% target)", zorder=2)
    ax_b.set_xlim(0.0, s_lim)
    ax_b.set_ylim(0.0, e_lim)
    ax_b.set_xlabel(r"Predicted $\sigma_{z_{\mathrm{elev}}}$ (m)")
    ax_b.set_ylabel(r"Absolute Error $|z_{\mathrm{pred}} - z_{\mathrm{gt}}|$ (m)")
    title_b = rf"(B) $z_{{\mathrm{{elev}}}}$ Uncertainty (Het-{cal_label} vs. {alt_label})" if arr_xr6_alt is not None else rf"(B) $z_{{\mathrm{{elev}}}}$ Uncertainty Calibration (Het-{cal_label})"
    ax_b.set_title(title_b, pad=10)
    ax_b.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.92)

    lines_b = [
        f"v3 {cal_label}: $\\rho_s$={cal_v3['z_elev'].get('spearman_r'):.3f}, "
        f"1$\\sigma$={cal_v3['z_elev'].get('cov_1sigma_pct'):.1f}%, "
        f"2$\\sigma$={cal_v3['z_elev'].get('cov_2sigma_pct'):.1f}%",
        f"XR {cal_label}: $\\rho_s$={cal_xr6['z_elev'].get('spearman_r'):.3f}, "
        f"1$\\sigma$={cal_xr6['z_elev'].get('cov_1sigma_pct'):.1f}%, "
        f"2$\\sigma$={cal_xr6['z_elev'].get('cov_2sigma_pct'):.1f}%",
    ]
    if cal_v3_alt is not None and cal_xr6_alt is not None:
        lines_b.append(
            f"v3 {alt_label}: $\\rho_s$={cal_v3_alt['z_elev'].get('spearman_r'):.3f}, "
            f"1$\\sigma$={cal_v3_alt['z_elev'].get('cov_1sigma_pct'):.1f}%"
        )
        lines_b.append(
            f"XR {alt_label}: $\\rho_s$={cal_xr6_alt['z_elev'].get('spearman_r'):.3f}, "
            f"1$\\sigma$={cal_xr6_alt['z_elev'].get('cov_1sigma_pct'):.1f}%"
        )
    txt = "\n".join(lines_b)
    ax_b.text(
        0.97, 0.96, txt, transform=ax_b.transAxes,
        ha="right", va="top", fontsize=6.9, family="monospace",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f8f9fa", edgecolor="#adb5bd", alpha=0.94),
    )

    # ---- Panel C: scene_00236 Bayesian MoP posterior snapping ----
    z_grid = np.linspace(0.30, 2.35, 500)
    z_pred = float(case_236["z_pred_m"])
    sig_pred = float(case_236["sigma_z_pred_m"])
    z_gt = float(case_236["z_gt_m"])
    z_post = float(case_236["z_post_m"])
    sig_post = float(case_236["sigma_z_post_m"])
    w_out = float(case_236["w_out"])
    modes = case_236["modes"]

    y_raw = _norm_pdf(z_grid, z_pred, sig_pred)
    y_raw_n = y_raw / max(float(y_raw.max()), 1e-6)
    ax_c.plot(z_grid, y_raw_n, color="#1f77b4", lw=2.0, label=f"Raw head: {z_pred:.2f}±{sig_pred:.2f} m", zorder=4)
    ax_c.fill_between(z_grid, 0.0, y_raw_n, color="#1f77b4", alpha=0.14, zorder=2)

    # Show elevated H_bg extracted plane modes (normalized among elevated modes used by MoP)
    elev_modes = [m for m in modes if 0.20 <= float(m["height_m"]) <= 2.30]
    y_modes = np.zeros_like(z_grid)
    for m in elev_modes:
        y_modes += float(m["weight"]) * _norm_pdf(z_grid, float(m["height_m"]), float(m["sigma_m"]))
    if y_modes.max() > 1e-6:
        y_modes_n = 0.72 * y_modes / float(y_modes.max())
        ax_c.plot(z_grid, y_modes_n, color="#8c564b", lw=1.5, ls="--", label=r"Elevated $H_{bg}$ modes", zorder=3)
    for m in elev_modes:
        hm = float(m["height_m"])
        pk = float(np.interp(hm, z_grid, y_modes_n)) if y_modes.max() > 1e-6 else 0.5
        ax_c.axvline(hm, color="#8c564b", alpha=0.28, lw=1.0, zorder=1)
        ax_c.text(hm, min(pk + 0.03, 0.90), f"{hm:.2f}m", ha="center", va="bottom", fontsize=7.0, color="#6d4239", fontweight="bold")

    # Posterior Gaussian approximation
    y_post = _norm_pdf(z_grid, z_post, sig_post)
    y_post_n = y_post / max(float(y_post.max()), 1e-6)
    ax_c.plot(z_grid, y_post_n, color="#2ca02c", lw=2.2, label=f"MoP post: {z_post:.2f}±{sig_post:.2f} m", zorder=5)
    ax_c.fill_between(z_grid, 0.0, y_post_n, color="#2ca02c", alpha=0.18, zorder=2)

    ax_c.axvline(z_gt, color="#d62728", lw=2.0, ls="-.", label=f"GT cabinet: {z_gt:.2f} m", zorder=6)

    ax_c.set_xlim(0.35, 2.30)
    ax_c.set_ylim(0.0, 1.18)
    ax_c.set_xlabel("Elevation Above Floor $z$ (m)")
    ax_c.set_ylabel("Normalized Density")
    ax_c.set_title("(C) scene_00236 Bayesian MoP Snapping (S1)", pad=10)
    ax_c.legend(loc="upper right", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.92)

    note_lines = [
        f"S1 clean: $w_{{out}}$ = {w_out:.3f}",
        f"  MAP mode = {float(case_236['map_height_m']):.2f} m",
    ]
    if case_236.get("noisy_depthart_w_out") is not None:
        note_lines.append(f"Noisy DepthART: $w_{{out}}$ = {case_236['noisy_depthart_w_out']:.3f}")
        note_lines.append(f"  $z_{{post}}$ = {case_236['noisy_depthart_z_post_m']:.2f} m")
    if case_236.get("noisy_dav2_w_out") is not None:
        note_lines.append(f"Noisy DAv2: $w_{{out}}$ = {case_236['noisy_dav2_w_out']:.3f}")
    ax_c.text(
        0.97, 0.62, "\n".join(note_lines), transform=ax_c.transAxes,
        ha="right", va="top", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f8f9fa", edgecolor="#adb5bd", alpha=0.94),
    )

    fig.suptitle(
        "Priority-2 Evaluation: Heteroscedastic 32-D Lifting Head + Bayesian Mixture of Planes",
        fontsize=12.5, fontweight="bold", y=0.955,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _print_table(title: str, summary: Dict[str, Any]) -> None:
    print(
        f"\n--- {title} "
        f"(vis={summary['n_visible']}, det={summary['n_detected']}, "
        f"N_common={summary['n_common']} [fl={summary['n_common_floor']}, el={summary['n_common_elevated']}]) ---"
    )
    print(f"  {'Config':30s} {'All':>6s} {'Floor':>6s} {'Elev':>6s} {'ElMed':>6s} {'ElP95':>6s} {'zE_MAE':>6s} {'w_out':>6s}")
    for cname, c in summary["configs"].items():
        def _f(v):
            return f"{v:6.3f}" if v is not None else f"{'n/a':>6s}"
        print(
            f"  {cname:30s} {_f(c['all_mae_m'])} {_f(c['floor_mae_m'])} "
            f"{_f(c['elev_mae_m'])} {_f(c['elev_med_m'])} {_f(c['elev_p95_m'])} "
            f"{_f(c['elev_ze_mae_m'])} {_f(c['mean_w_out_elev'])}"
        )


def main() -> None:
    print("=" * 84)
    print("  PRIORITY-2 BENCHMARK: Heteroscedastic Lifting Head + Bayesian Mixture of Planes")
    print("=" * 84)

    for wp in (WEIGHTS_LEGACY, WEIGHTS_HETERO):
        if not wp.exists():
            raise FileNotFoundError(f"Required weight file missing: {wp}")

    head_legacy = CCTVDirectLiftingHead(WEIGHTS_LEGACY, elev_thresh=None)
    head_hetero = CCTVDirectLiftingHead(WEIGHTS_HETERO, elev_thresh=None)
    has_2s = WEIGHTS_HETERO_2S.exists()
    head_hetero_2s = CCTVDirectLiftingHead(WEIGHTS_HETERO_2S, elev_thresh=None) if has_2s else None
    assert not head_legacy.is_heteroscedastic, "Expected legacy head to be 3-output"
    assert head_hetero.is_heteroscedastic, "Expected hetero head to be 5-output"
    print(f"Loaded legacy head    ({WEIGHTS_LEGACY.name}, out_dim={head_legacy.out_dim}, thr={head_legacy.elev_thresh:.3f})")
    print(f"Loaded hetero-1S head ({WEIGHTS_HETERO.name}, out_dim={head_hetero.out_dim}, thr={head_hetero.elev_thresh:.3f})")
    if head_hetero_2s is not None:
        assert head_hetero_2s.is_heteroscedastic, "Expected 2-stage hetero head to be 5-output"
        print(f"Loaded hetero-2S head ({WEIGHTS_HETERO_2S.name}, out_dim={head_hetero_2s.out_dim}, thr={head_hetero_2s.elev_thresh:.3f})")

    has_zs_legacy = WEIGHTS_LEGACY_24R.exists()
    has_zs_hetero = WEIGHTS_HETERO_24R.exists()
    has_zs_2s = WEIGHTS_HETERO_2S_24R.exists()
    head_legacy_24r = CCTVDirectLiftingHead(WEIGHTS_LEGACY_24R, elev_thresh=None) if has_zs_legacy else None
    head_hetero_24r = CCTVDirectLiftingHead(WEIGHTS_HETERO_24R, elev_thresh=None) if has_zs_hetero else None
    head_hetero_2s_24r = CCTVDirectLiftingHead(WEIGHTS_HETERO_2S_24R, elev_thresh=None) if has_zs_2s else None

    print("Loading v3/test (frozen W1) and XR-6 datasets...")
    v3_items, v3_imgs = load_v3_frozen()
    xr6_items, xr6_imgs = load_xr6()
    v3_reps = get_scene_reps(v3_items)
    xr6_reps = get_scene_reps(xr6_items)
    print(f"  v3/test: {len(v3_items)} visible, {len(v3_reps)} scenes | XR-6: {len(xr6_items)} visible, {len(xr6_reps)} scenes")

    # (a) v3/test NO PRIOR (B0-B2, B6)
    res_v3_np, raw_v3_np = evaluate_regime(
        v3_items, v3_imgs, head_legacy, head_hetero, None, include_prior_configs=False, head_hetero_2s=head_hetero_2s
    )
    _print_table("(a) v3/test — NO PRIOR", res_v3_np)

    # (b) v3/test S1, DAv2, DepthART
    print("\nBuilding v3/test priors (S1 mesh-derived, cached DAv2, cached DepthART)...")
    v3_s1_priors, v3_s1_inl = build_v3_s1_priors(v3_reps)
    v3_dav2_priors, v3_dav2_inl = build_cached_depth_priors(CACHE_DAV2_V3, v3_reps, is_disparity=False, backend_name="DAv2-Metric-Indoor-Small")
    v3_da_priors, v3_da_inl = build_cached_depth_priors(CACHE_DEPTHART_V3, v3_reps, is_disparity=True, backend_name="DepthART-MNV4-S")

    res_v3_s1, raw_v3_s1 = evaluate_regime(v3_items, v3_imgs, head_legacy, head_hetero, v3_s1_priors, True, head_hetero_2s=head_hetero_2s)
    res_v3_s1["mean_floor_inlier_ratio"] = _r(v3_s1_inl, 3)
    res_v3_s1["distortion"] = S1_DISTORTION
    _print_table(f"(b1) v3/test — Controlled S1 H_bg (inliers={v3_s1_inl:.3f})", res_v3_s1)

    res_v3_dav2, raw_v3_dav2 = evaluate_regime(v3_items, v3_imgs, head_legacy, head_hetero, v3_dav2_priors, True, head_hetero_2s=head_hetero_2s)
    res_v3_dav2["mean_floor_inlier_ratio"] = _r(v3_dav2_inl, 3)
    _print_table(f"(b2) v3/test — Noisy Cached DAv2 (inliers={v3_dav2_inl:.3f})", res_v3_dav2)

    res_v3_da, raw_v3_da = evaluate_regime(v3_items, v3_imgs, head_legacy, head_hetero, v3_da_priors, True, head_hetero_2s=head_hetero_2s)
    res_v3_da["mean_floor_inlier_ratio"] = _r(v3_da_inl, 3)
    _print_table(f"(b3) v3/test — Noisy Cached DepthART (inliers={v3_da_inl:.3f})", res_v3_da)

    per_scene_v3 = build_per_scene_elev_table(v3_items, raw_v3_np, raw_v3_s1)
    print("\n--- v3/test Per-Scene Elevated Table (no-prior + S1 B4/B5/B7) ---")
    print(f"  {'Scene':12s} {'Surf':16s} {'gt_z':>5s} {'B0':>6s} {'B2':>6s} {'B6':>6s} {'S1_B4':>6s} {'S1_B5':>6s} {'S1_B7':>6s} {'z_p7':>6s} {'w_o7':>6s}")
    for r in per_scene_v3:
        mark = "*" if r["highlight"] else " "
        def _f(v):
            return f"{v:6.3f}" if v is not None else f"{'n/a':>6s}"
        print(
            f" {mark}{r['scene_id']:12s} {r['fire_surface']:16s} {r['gt_z_m']:5.2f} "
            f"{_f(r['B0_legacy_3out_mae_m'])} {_f(r.get('B2_hetero_5out_iv_fuse_mae_m'))} "
            f"{_f(r.get('B6_het2s_iv_mae_m'))} {_f(r.get('S1_B4_legacy_bayesian_mop_mae_m'))} "
            f"{_f(r.get('S1_B5_hetero_bayesian_mop_mae_m'))} {_f(r.get('S1_B7_het2s_mop_mae_m'))} "
            f"{_f(r.get('S1_B7_het2s_mop_z_post_m'))} {_f(r.get('S1_B7_het2s_mop_w_out'))}"
        )

    # (c) XR-6: joint heads + zero-shot 24-room heads + noisy DepthART
    res_xr6_np, _ = evaluate_regime(
        xr6_items, xr6_imgs, head_legacy, head_hetero, None, include_prior_configs=False, head_hetero_2s=head_hetero_2s
    )
    _print_table("(c1) XR-6 — NO PRIOR (Joint heads)", res_xr6_np)

    res_xr6_zs_np = None
    if head_legacy_24r is not None and head_hetero_24r is not None:
        res_xr6_zs_np, _ = evaluate_regime(
            xr6_items, xr6_imgs, head_legacy_24r, head_hetero_24r, None, include_prior_configs=False, head_hetero_2s=head_hetero_2s_24r
        )
        _print_table("(c2) XR-6 — NO PRIOR (Zero-Shot 24-room heads)", res_xr6_zs_np)
    elif head_hetero_24r is not None:
        res_xr6_zs_np, _ = evaluate_regime(
            xr6_items, xr6_imgs, head_legacy, head_hetero_24r, None, include_prior_configs=False, head_hetero_2s=head_hetero_2s_24r
        )
        res_xr6_zs_np["note"] = "Legacy 24-room head missing; B0 uses joint legacy head."
        _print_table("(c2) XR-6 — NO PRIOR (Zero-Shot 24-room hetero vs joint legacy)", res_xr6_zs_np)

    print("\nBuilding XR-6 cached DepthART priors...")
    xr6_da_priors, xr6_da_inl = build_cached_depth_priors(CACHE_DEPTHART_ML, xr6_reps, is_disparity=True, backend_name="DepthART-MNV4-S")
    res_xr6_da, _ = evaluate_regime(
        xr6_items, xr6_imgs, head_legacy, head_hetero, xr6_da_priors, True, head_hetero_2s=head_hetero_2s
    )
    res_xr6_da["mean_floor_inlier_ratio"] = _r(xr6_da_inl, 3)
    _print_table(f"(c3) XR-6 — Noisy Cached DepthART (Joint, inliers={xr6_da_inl:.3f})", res_xr6_da)

    res_xr6_zs_da = None
    res_xr6_zs_da_thr05 = None
    if head_legacy_24r is not None and head_hetero_24r is not None:
        res_xr6_zs_da, _ = evaluate_regime(
            xr6_items, xr6_imgs, head_legacy_24r, head_hetero_24r, xr6_da_priors, True, head_hetero_2s=head_hetero_2s_24r
        )
        res_xr6_zs_da["mean_floor_inlier_ratio"] = _r(xr6_da_inl, 3)
        res_xr6_zs_da["hetero_24r_elev_thresh"] = _r(float(head_hetero_24r.elev_thresh), 4)
        _print_table(f"(c4) XR-6 — Noisy Cached DepthART (Zero-Shot 24r, thr={head_hetero_24r.elev_thresh:.3f}, inliers={xr6_da_inl:.3f})", res_xr6_zs_da)

        # Also check default elev_thresh=0.50 to isolate threshold interaction
        head_hetero_24r_t05 = CCTVDirectLiftingHead(WEIGHTS_HETERO_24R, elev_thresh=0.50)
        head_hetero_2s_24r_t05 = CCTVDirectLiftingHead(WEIGHTS_HETERO_2S_24R, elev_thresh=0.50) if has_zs_2s else None
        res_xr6_zs_da_thr05, _ = evaluate_regime(
            xr6_items, xr6_imgs, head_legacy_24r, head_hetero_24r_t05, xr6_da_priors, True, head_hetero_2s=head_hetero_2s_24r_t05
        )
        res_xr6_zs_da_thr05["mean_floor_inlier_ratio"] = _r(xr6_da_inl, 3)
        res_xr6_zs_da_thr05["hetero_24r_elev_thresh"] = 0.50
        _print_table(f"(c4b) XR-6 — Noisy Cached DepthART (Zero-Shot 24r, thr=0.500, inliers={xr6_da_inl:.3f})", res_xr6_zs_da_thr05)

    # (d) Uncertainty calibration & CPU runtime
    cal_v3, arr_v3 = evaluate_calibration(v3_items, v3_imgs, head_hetero)
    cal_xr6, arr_xr6 = evaluate_calibration(xr6_items, xr6_imgs, head_hetero)
    cal_xr6_zs = evaluate_calibration(xr6_items, xr6_imgs, head_hetero_24r)[0] if head_hetero_24r is not None else None
    cal_v3_2s, arr_v3_2s = (evaluate_calibration(v3_items, v3_imgs, head_hetero_2s) if head_hetero_2s is not None else (None, None))
    cal_xr6_2s, arr_xr6_2s = (evaluate_calibration(xr6_items, xr6_imgs, head_hetero_2s) if head_hetero_2s is not None else (None, None))
    cal_xr6_zs_2s = (evaluate_calibration(xr6_items, xr6_imgs, head_hetero_2s_24r)[0] if head_hetero_2s_24r is not None else None)

    print("\n--- (d) Uncertainty Calibration ---")
    for lbl, cal in (
        ("v3/test 1S (joint)", cal_v3),
        ("XR-6    1S (joint)", cal_xr6),
        ("XR-6    1S (24r ZS)", cal_xr6_zs),
        ("v3/test 2S (joint)", cal_v3_2s),
        ("XR-6    2S (joint)", cal_xr6_2s),
        ("XR-6    2S (24r ZS)", cal_xr6_zs_2s),
    ):
        if cal is None:
            continue
        ze = cal["z_elev"]
        lz = cal["log_z"]
        print(
            f"  {lbl:22s} | cls={cal['cls_acc_pct']}% | "
            f"z_elev(n={ze['n']}): MAE={ze['mae']}, NLL={ze['gaussian_nll']} (homo={ze['homoscedastic_oracle_nll']}), "
            f"r_s={ze['spearman_r']}, r_p={ze['pearson_r']}, 1s={ze['cov_1sigma_pct']}%, 2s={ze['cov_2sigma_pct']}%"
        )
        print(
            f"  {'':22s} | {'':10s} | "
            f"log_z (n={lz['n']}): MAE={lz['mae']}, NLL={lz['gaussian_nll']} (homo={lz['homoscedastic_oracle_nll']}), "
            f"r_s={lz['spearman_r']}, r_p={lz['pearson_r']}, 1s={lz['cov_1sigma_pct']}%, 2s={lz['cov_2sigma_pct']}%"
        )

    # Representative scene_00236 frame 0 for runtime & Panel C (prefer 2-stage if present)
    head_fig = head_hetero_2s if head_hetero_2s is not None else head_hetero
    it_236 = next(it for it in v3_items if it["scene_id"] == "scene_00236" and it["detected"])
    rt = benchmark_runtime(it_236, v3_imgs[it_236["sample_id"]], head_fig, v3_s1_priors["scene_00236"])
    print(
        f"\n--- CPU Runtime ---\n"
        f"  predict_with_uncertainty (32-D w/ img): {rt['predict_with_uncertainty_32d_us']:.2f} us/call\n"
        f"  predict_with_uncertainty (no img)     : {rt['predict_with_uncertainty_no_img_us']:.2f} us/call\n"
        f"  extract_plane_modes (1-time setup)    : {rt['extract_plane_modes_ms']:.2f} ms/room\n"
        f"  infer_elevation_posterior (cached)    : {rt['infer_elevation_posterior_us']:.2f} us/call"
    )

    # Panel C diagnostic data for scene_00236
    _, ze_236, _, sig_ze_236, _ = head_fig.predict_with_uncertainty(
        it_236["kx"], it_236["ky"], it_236["box_xyxy"], it_236["W"], it_236["H"],
        it_236["K"], it_236["height_m"], it_236["n_cam"], frame_bgr=v3_imgs[it_236["sample_id"]],
    )
    p236_s1 = v3_s1_priors["scene_00236"]
    modes_236 = p236_s1.extract_plane_modes()
    pq_236_s1 = p236_s1.query(it_236["kx"], it_236["ky"])
    post_236_s1 = p236_s1.infer_elevation_posterior(float(ze_236), float(sig_ze_236), prior_q=pq_236_s1)

    p236_da = v3_da_priors["scene_00236"]
    pq_236_da = p236_da.query(it_236["kx"], it_236["ky"])
    post_236_da = p236_da.infer_elevation_posterior(float(ze_236), float(sig_ze_236), prior_q=pq_236_da)

    p236_dv = v3_dav2_priors["scene_00236"]
    pq_236_dv = p236_dv.query(it_236["kx"], it_236["ky"])
    post_236_dv = p236_dv.infer_elevation_posterior(float(ze_236), float(sig_ze_236), prior_q=pq_236_dv)

    case_236 = {
        "sample_id": it_236["sample_id"],
        "z_gt_m": _r(it_236["z_elev_gt_m"], 3),
        "z_pred_m": _r(float(ze_236), 4),
        "sigma_z_pred_m": _r(float(sig_ze_236), 4),
        "s1_prior_query_z_elev_m": _r(float(pq_236_s1.z_elev_m), 4),
        "s1_prior_query_conf": _r(float(pq_236_s1.confidence), 4),
        "z_post_m": _r(float(post_236_s1.z_mean_m), 4),
        "sigma_z_post_m": _r(float(post_236_s1.sigma_m), 4),
        "w_out": _r(float(post_236_s1.outlier_weight), 4),
        "map_height_m": _r(float(post_236_s1.map_height_m), 4),
        "modes": [
            {"height_m": _r(float(m.height_m), 4), "weight": _r(float(m.weight), 4), "sigma_m": _r(float(m.sigma_m), 4)}
            for m in modes_236
        ],
        "noisy_depthart_z_post_m": _r(float(post_236_da.z_mean_m), 4),
        "noisy_depthart_w_out": _r(float(post_236_da.outlier_weight), 4),
        "noisy_depthart_conf": _r(float(pq_236_da.confidence), 4),
        "noisy_dav2_z_post_m": _r(float(post_236_dv.z_mean_m), 4),
        "noisy_dav2_w_out": _r(float(post_236_dv.outlier_weight), 4),
        "noisy_dav2_conf": _r(float(pq_236_dv.confidence), 4),
    }

    # Save JSON
    payload = {
        "metadata": {
            "weights_legacy": str(WEIGHTS_LEGACY),
            "weights_hetero": str(WEIGHTS_HETERO),
            "weights_hetero_2stage": str(WEIGHTS_HETERO_2S) if has_2s else None,
            "weights_legacy_24rooms": str(WEIGHTS_LEGACY_24R) if has_zs_legacy else None,
            "weights_hetero_24rooms": str(WEIGHTS_HETERO_24R) if has_zs_hetero else None,
            "weights_hetero_2stage_24rooms": str(WEIGHTS_HETERO_2S_24R) if has_zs_2s else None,
            "v3_detections": str(FROZEN_W1_JSON),
            "xr6_detections": str(CACHE_V6_ML),
            "use_temporal_filter": False,
            "s1_distortion": S1_DISTORTION,
        },
        "regime_a_v3_no_prior": res_v3_np,
        "regime_b_v3_priors": {
            "S1_mild_drift": res_v3_s1,
            "noisy_dav2": res_v3_dav2,
            "noisy_depthart": res_v3_da,
        },
        "v3_per_scene_elevated": per_scene_v3,
        "regime_c_xr6": {
            "joint_no_prior": res_xr6_np,
            "zeroshot_24r_no_prior": res_xr6_zs_np,
            "joint_noisy_depthart": res_xr6_da,
            "zeroshot_24r_noisy_depthart": res_xr6_zs_da,
            "zeroshot_24r_noisy_depthart_thr05": res_xr6_zs_da_thr05,
        },
        "regime_d_calibration": {
            "v3_joint": cal_v3,
            "xr6_joint": cal_xr6,
            "xr6_zeroshot_24r": cal_xr6_zs,
            "v3_joint_2stage": cal_v3_2s,
            "xr6_joint_2stage": cal_xr6_2s,
            "xr6_zeroshot_24r_2stage": cal_xr6_zs_2s,
        },
        "runtime_cpu": rt,
        "case_study_scene_00236": case_236,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nSaved JSON -> {OUT_JSON}")

    # Generate 3-panel figure (prefer 2-stage frozen-mean in Panel B/C when available)
    if cal_v3_2s is not None and arr_v3_2s is not None and cal_xr6_2s is not None and arr_xr6_2s is not None:
        make_figure(
            res_v3_s1, res_v3_da, res_xr6_da,
            cal_v3_2s, cal_xr6_2s, arr_v3_2s, arr_xr6_2s, case_236, OUT_PNG,
            cal_label="2S", cal_v3_alt=cal_v3, cal_xr6_alt=cal_xr6, alt_label="1S",
            arr_v3_alt=arr_v3, arr_xr6_alt=arr_xr6,
        )
    else:
        make_figure(res_v3_s1, res_v3_da, res_xr6_da, cal_v3, cal_xr6, arr_v3, arr_xr6, case_236, OUT_PNG, cal_label="1S")
    print(f"Saved PNG  -> {OUT_PNG}")


if __name__ == "__main__":
    main()

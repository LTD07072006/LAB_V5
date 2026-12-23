"""
Priority-6 Phase 2: C0-C3 Ablation Benchmark (Quad5 H_bg Alignment + Area-Weighted MoP)
======================================================================================
Evaluates 4 paired ablation configs (single-frame, use_temporal_filter=False,
head Het-2S + Bayesian MoP B7: use_plane_mixture=True, use_heteroscedastic_fusion=True):

  - C0_P2_baseline   : alignment_mode="affine2", default_area_weighted=False
  - C1_quad5_only    : alignment_mode="quad5",   default_area_weighted=False
  - C2_area_only     : alignment_mode="affine2", default_area_weighted=True
  - C3_P6_quad5_area : alignment_mode="quad5",   default_area_weighted=True

Across BOTH 2D keypoint sources:
  - M0_raw             (apples-to-apples with Priority 2)
  - M4_dsnt_v7_pw_b100 (apples-to-apples with Priority 3 / Priority 5)

And across 5 regime-head evaluations:
  - v3/test (N=91: 63 floor / 28 elevated):
      * S1_mild_drift  (mesh depth + S1_DISTORTION)
      * noisy_dav2     (.cache_dav2_v3_scenes.npz, is_disparity=False)
      * noisy_depthart (.cache_depthart_v3_scenes.npz, is_disparity=True)
  - XR-6 (N=231):
      * noisy_depthart (.cache_depthart_ml_scenes.npz, is_disparity=True) with:
          - joint  (cctv_lifting_head_ctx_hetero_2stage.npz)
          - 24r ZS (cctv_lifting_head_ctx_hetero_2stage_24rooms.npz)

Saves:
  - experiments/cv_book_2d/output/paper_priority6_hbg_quad.json
  - experiments/cv_book_2d/output/paper_priority6_hbg_quad.png (300 DPI, 3-panel)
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

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DEPTH3D_DIR = ROOT / "models" / "Depth3D_Localizer"
for _p in (str(ROOT), str(DEPTH3D_DIR), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmark_priority2_hetero_mop import (  # noqa: E402
    CACHE_DAV2_V3,
    CACHE_DEPTHART_ML,
    CACHE_DEPTHART_V3,
    DS_V3,
    S1_DISTORTION,
    WEIGHTS_HETERO_2S,
    WEIGHTS_HETERO_2S_24R,
    get_scene_reps,
)
from benchmark_priority3_roi_dsnt import (  # noqa: E402
    V7_PW_ONNX,
    load_v3_detected,
    load_xr6_detected,
)
from benchmark_static_elevation_prior import render_mesh_depth_map  # noqa: E402
from cctv_geometry_3d import CCTVDirectLiftingHead, CCTVGroundPlaneLocalizer  # noqa: E402
from dsnt_uncertainty import DSNTUncertaintyEstimator  # noqa: E402
from static_elevation_prior import StaticRoomElevationPrior  # noqa: E402

OUT_JSON = HERE / "output" / "paper_priority6_hbg_quad.json"
OUT_PNG = HERE / "output" / "paper_priority6_hbg_quad.png"

ABLATION_CONFIGS: List[Tuple[str, str, bool]] = [
    ("C0_P2_baseline", "affine2", False),
    ("C1_quad5_only", "quad5", False),
    ("C2_area_only", "affine2", True),
    ("C3_P6_quad5_area", "quad5", True),
]
CFG_NAMES = [c[0] for c in ABLATION_CONFIGS]
CASE_SCENE = "scene_00236"


def _r(val: Any, nd: int = 4) -> Any:
    if isinstance(val, np.ndarray):
        return [_r(v, nd) for v in val.tolist()]
    if isinstance(val, (np.floating, np.integer)):
        v = val.item()
        if isinstance(v, float):
            return round(v, nd) if math.isfinite(v) else None
        return v
    if isinstance(val, dict):
        return {str(k): _r(v, nd) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_r(v, nd) for v in val]
    if isinstance(val, float):
        return round(val, nd) if math.isfinite(val) else None
    return val


def summarize_errors(errs: Sequence[float]) -> Dict[str, Any]:
    if not errs:
        return {"n": 0, "mae_m": None, "median_m": None, "p95_m": None, "max_m": None}
    arr = np.asarray(errs, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mae_m": float(np.mean(arr)),
        "median_m": float(np.median(arr)),
        "p95_m": float(np.percentile(arr, 95.0)),
        "max_m": float(np.max(arr)),
    }


def build_raw_s1_maps(scene_reps: Dict[str, Dict[str, Any]]) -> Dict[str, np.ndarray]:
    """Generate raw S1 corrupted mesh depth maps once per scene (identical across configs)."""
    rm = json.loads((DS_V3 / "room_mesh.json").read_text(encoding="utf-8"))
    verts = np.asarray(rm["vertices"], dtype=np.float64)
    faces = np.asarray(rm["faces"], dtype=np.int32)
    sc = S1_DISTORTION["scale"]
    sh = S1_DISTORTION["inv_shift"]
    noise_std = S1_DISTORTION["rel_noise"]
    rng = np.random.default_rng(S1_DISTORTION["seed"])
    raw_maps: Dict[str, np.ndarray] = {}
    for sid, r in sorted(scene_reps.items()):
        zg = render_mesh_depth_map(
            verts, faces, r["K"], r["R"], r["C"],
            H=160, W=160, orig_H=r["H"], orig_W=r["W"],
        )
        inv_c = (1.0 / np.clip(zg, 0.4, 25.0) - sh) / sc
        inv_c = inv_c * (1.0 + rng.normal(0.0, noise_std, size=inv_c.shape))
        raw_maps[sid] = (1.0 / np.clip(inv_c, 0.015, 4.0)).astype(np.float32)
    return raw_maps


def load_cached_raw_maps(cache_path: Path, scene_reps: Dict[str, Dict[str, Any]]) -> Dict[str, np.ndarray]:
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing cached depth maps: {cache_path}")
    z_npz = np.load(str(cache_path))
    raw_maps: Dict[str, np.ndarray] = {}
    for sid in sorted(scene_reps.keys()):
        if sid in z_npz:
            raw_maps[sid] = z_npz[sid].astype(np.float32)
    return raw_maps


def build_priors_from_raw(
    raw_maps: Dict[str, np.ndarray],
    scene_reps: Dict[str, Dict[str, Any]],
    *,
    is_disparity: bool,
    backend_name: str,
    alignment_mode: str,
    default_area_weighted: bool,
) -> Tuple[Dict[str, StaticRoomElevationPrior], Dict[str, Any]]:
    priors: Dict[str, StaticRoomElevationPrior] = {}
    inliers: List[float] = []
    rel_maes: List[float] = []
    quad_accepted: List[float] = []
    for sid, d_map in sorted(raw_maps.items()):
        r = scene_reps[sid]
        p = StaticRoomElevationPrior.from_raw_depth_map(
            d_map,
            r["K"],
            r["height_m"],
            r["n_cam"],
            is_disparity=is_disparity,
            backend_name=backend_name,
            alignment_mode=alignment_mode,
            default_area_weighted=default_area_weighted,
        )
        # Warm/extract plane modes immediately with prior's default_area_weighted
        p.extract_plane_modes()
        priors[sid] = p
        inliers.append(float(p.floor_inlier_ratio))
        rel_maes.append(float(p.floor_rel_mae))
        quad_accepted.append(1.0 if p.alignment_mode == "quad5" else 0.0)
    stats = {
        "n_scenes": len(priors),
        "mean_floor_inlier_ratio": float(np.mean(inliers)) if inliers else 0.0,
        "mean_floor_rel_mae": float(np.mean(rel_maes)) if rel_maes else 0.0,
        "quad5_accepted_rate": float(np.mean(quad_accepted)) if quad_accepted else 0.0,
        "n_quad5_accepted": int(sum(quad_accepted)),
        "n_affine2_final": int(len(quad_accepted) - sum(quad_accepted)),
    }
    return priors, stats


def precompute_dsnt_xy(
    items: Sequence[Dict[str, Any]],
    imgs: Dict[str, np.ndarray],
    dsnt: DSNTUncertaintyEstimator,
) -> Dict[str, Tuple[float, float, Optional[np.ndarray]]]:
    """Compute M4_dsnt_v7_pw_b100 refined (kx, ky, cov_2d_px) once per sample."""
    dsnt.refine_blend = 1.0
    out: Dict[str, Tuple[float, float, Optional[np.ndarray]]] = {}
    for it in items:
        sid = it["sample_id"]
        u = dsnt.estimate(imgs[sid], it["box_xyxy"], it["kx"], it["ky"])
        if u is not None and u.refinement_applied:
            kx_r, ky_r = float(u.refined_xy[0]), float(u.refined_xy[1])
        else:
            kx_r, ky_r = float(it["kx"]), float(it["ky"])
        cov2 = (
            np.asarray(u.cov_2d_px, dtype=np.float64)
            if (u is not None and u.cov_2d_px is not None)
            else None
        )
        out[sid] = (kx_r, ky_r, cov2)
    return out


def eval_single_config(
    items: Sequence[Dict[str, Any]],
    imgs: Dict[str, np.ndarray],
    head: CCTVDirectLiftingHead,
    priors_by_scene: Dict[str, StaticRoomElevationPrior],
    xy_override: Optional[Dict[str, Tuple[float, float, Optional[np.ndarray]]]] = None,
) -> Dict[str, Dict[str, Any]]:
    per_sample: Dict[str, Dict[str, Any]] = {}
    for it in items:
        sid = it["sample_id"]
        if xy_override is not None:
            kx, ky, cov2 = xy_override[sid]
        else:
            kx, ky, cov2 = float(it["kx"]), float(it["ky"]), None
        prior = priors_by_scene.get(it["scene_id"])
        loc = CCTVGroundPlaneLocalizer(
            height_m=it["height_m"],
            K=it["K"],
            n_cam=it["n_cam"],
            lifting_head=head,
            plane_rel_sigma=1.4,
            min_grazing_cos=0.05,
            elevation_prior=prior,
            use_plane_mixture=True,
            use_heteroscedastic_fusion=True,
        )
        res = loc.localize(
            kx, ky,
            box_xyxy=it["box_xyxy"],
            image_size=(it["W"], it["H"]),
            use_temporal_filter=False,
            frame_bgr=imgs[sid],
            cov_2d_px=cov2,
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
            "z_elev_gt_m": float(it["z_elev_gt_m"]),
            "err_3d_m": err_3d,
            "source": str(res.source),
            "z_elev_m": float(getattr(res, "z_elev_m", 0.0)),
            "w_out": float(post.outlier_weight) if post is not None else None,
            "z_post_m": float(post.z_mean_m) if post is not None else None,
        }
    return per_sample


def aggregate_paired(
    items: Sequence[Dict[str, Any]],
    results_by_cfg: Dict[str, Dict[str, Dict[str, Any]]],
    prior_stats_by_cfg: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    item_map = {it["sample_id"]: it for it in items}
    common_ids = None
    for cname in CFG_NAMES:
        ok = {sid for sid, rec in results_by_cfg[cname].items() if rec.get("localized", False)}
        common_ids = ok if common_ids is None else (common_ids & ok)
    common_list = sorted(common_ids or set())
    common_fl = [sid for sid in common_list if item_map[sid]["surface_group"] == "floor"]
    common_el = [sid for sid in common_list if item_map[sid]["surface_group"] == "elevated"]

    out_cfgs: Dict[str, Any] = {}
    for cname in CFG_NAMES:
        rmap = results_by_cfg[cname]
        s_all = summarize_errors([rmap[sid]["err_3d_m"] for sid in common_list])
        s_fl = summarize_errors([rmap[sid]["err_3d_m"] for sid in common_fl])
        s_el = summarize_errors([rmap[sid]["err_3d_m"] for sid in common_el])
        w_el = [rmap[sid]["w_out"] for sid in common_el if rmap[sid]["w_out"] is not None]
        ze_el = [abs(rmap[sid]["z_elev_m"] - item_map[sid]["z_elev_gt_m"]) for sid in common_el]
        pstats = prior_stats_by_cfg[cname]
        out_cfgs[cname] = {
            **pstats,
            "all": s_all,
            "floor": s_fl,
            "elevated": s_el,
            "all_mae_m": s_all["mae_m"],
            "all_p95_m": s_all["p95_m"],
            "floor_mae_m": s_fl["mae_m"],
            "floor_p95_m": s_fl["p95_m"],
            "elev_mae_m": s_el["mae_m"],
            "elev_p95_m": s_el["p95_m"],
            "elev_ze_mae_m": float(np.mean(ze_el)) if ze_el else None,
            "mean_w_out_elev": float(np.mean(w_el)) if w_el else None,
            "n_post_elev": len(w_el),
        }

    return {
        "n_common": len(common_list),
        "n_common_floor": len(common_fl),
        "n_common_elevated": len(common_el),
        "configs": out_cfgs,
    }


def extract_cabinet_mode_info(prior: StaticRoomElevationPrior) -> Dict[str, Any]:
    modes = prior.extract_plane_modes()
    mode_list = [
        {"height_m": float(m.height_m), "weight": float(m.weight), "sigma_m": float(m.sigma_m)}
        for m in modes
    ]
    # Cabinet height in scene_00236 is ~1.30-1.35 m; capture both strict [1.30, 1.35] and nearby [1.18, 1.48]
    w_strict = sum(m["weight"] for m in mode_list if 1.30 <= m["height_m"] <= 1.35)
    w_band = sum(m["weight"] for m in mode_list if 1.18 <= m["height_m"] <= 1.48)
    elev_modes = [m for m in mode_list if m["height_m"] >= 0.80]
    closest = min(elev_modes, key=lambda m: abs(m["height_m"] - 1.325)) if elev_modes else None
    return {
        "alignment_mode_final": prior.alignment_mode,
        "default_area_weighted": prior.default_area_weighted,
        "floor_inlier_ratio": float(prior.floor_inlier_ratio),
        "floor_rel_mae": float(prior.floor_rel_mae),
        "modes": mode_list,
        "cabinet_weight_130_135": float(w_strict),
        "cabinet_weight_118_148": float(w_band),
        "closest_mode_to_1325": closest,
    }


def build_scene236_case_study(
    items_v3: Sequence[Dict[str, Any]],
    priors_by_regime: Dict[str, Dict[str, Dict[str, StaticRoomElevationPrior]]],
    results_by_regime: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]],
) -> Dict[str, Any]:
    s_items = [it for it in items_v3 if it["scene_id"] == CASE_SCENE]
    out: Dict[str, Any] = {
        "scene_id": CASE_SCENE,
        "n_samples": len(s_items),
        "gt_z_elev_m": float(np.mean([it["z_elev_gt_m"] for it in s_items])) if s_items else None,
        "regimes": {},
    }
    for rkey in ("v3_s1_m0", "v3_s1_m4", "v3_depthart_m0", "v3_depthart_m4"):
        p_regime = "v3_s1" if "s1" in rkey else "v3_depthart"
        reg_out: Dict[str, Any] = {}
        for cname in CFG_NAMES:
            p = priors_by_regime[p_regime][cname][CASE_SCENE]
            cab = extract_cabinet_mode_info(p)
            rmap = results_by_regime[rkey][cname]
            recs = [rmap[it["sample_id"]] for it in s_items if rmap.get(it["sample_id"], {}).get("localized")]
            errs = [r["err_3d_m"] for r in recs]
            z_posts = [r["z_post_m"] for r in recs if r["z_post_m"] is not None]
            w_outs = [r["w_out"] for r in recs if r["w_out"] is not None]
            reg_out[cname] = {
                **cab,
                "mean_3d_err_m": float(np.mean(errs)) if errs else None,
                "mean_z_post_m": float(np.mean(z_posts)) if z_posts else None,
                "mean_w_out": float(np.mean(w_outs)) if w_outs else None,
            }
        out["regimes"][rkey] = reg_out
    return out


def benchmark_runtime(
    raw_map: np.ndarray,
    scene_rep: Dict[str, Any],
) -> Dict[str, Any]:
    K = scene_rep["K"]
    h_cam = scene_rep["height_m"]
    n_cam = scene_rep["n_cam"]

    # 1. from_raw_depth_map setup (ms)
    def _bench_setup(mode: str, n_runs: int = 20) -> float:
        for _ in range(3):
            StaticRoomElevationPrior.from_raw_depth_map(
                raw_map, K, h_cam, n_cam, is_disparity=True, alignment_mode=mode,
            )
        t0 = time.perf_counter()
        for _ in range(n_runs):
            StaticRoomElevationPrior.from_raw_depth_map(
                raw_map, K, h_cam, n_cam, is_disparity=True, alignment_mode=mode,
            )
        return (time.perf_counter() - t0) * 1000.0 / n_runs

    ms_setup_aff = _bench_setup("affine2")
    ms_setup_q5 = _bench_setup("quad5")

    # 2. extract_plane_modes (ms, uncached)
    p = StaticRoomElevationPrior.from_raw_depth_map(
        raw_map, K, h_cam, n_cam, is_disparity=True, alignment_mode="quad5", default_area_weighted=True,
    )

    def _bench_modes(area_w: bool, n_runs: int = 200) -> float:
        for _ in range(10):
            p._plane_modes = None
            p.extract_plane_modes(area_weighted=area_w)
        t0 = time.perf_counter()
        for _ in range(n_runs):
            p._plane_modes = None
            p.extract_plane_modes(area_weighted=area_w)
        return (time.perf_counter() - t0) * 1000.0 / n_runs

    ms_modes_px = _bench_modes(False)
    ms_modes_area = _bench_modes(True)

    # 3. infer_elevation_posterior (us, cached modes)
    p.extract_plane_modes(area_weighted=True)
    kx, ky = float(scene_rep["W"]) * 0.5, float(scene_rep["H"]) * 0.5
    pq = p.query(kx, ky)
    for _ in range(200):
        p.infer_elevation_posterior(0.85, 0.25, prior_q=pq)
    n_post = 2000
    t0 = time.perf_counter()
    for _ in range(n_post):
        p.infer_elevation_posterior(0.85, 0.25, prior_q=pq)
    us_post = (time.perf_counter() - t0) * 1e6 / n_post

    return {
        "from_raw_depth_map_affine2_ms": ms_setup_aff,
        "from_raw_depth_map_quad5_ms": ms_setup_q5,
        "extract_plane_modes_pixel_ms": ms_modes_px,
        "extract_plane_modes_area_ms": ms_modes_area,
        "infer_elevation_posterior_us": us_post,
    }


def make_figure(report: Dict[str, Any], out_path: Path) -> None:
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), constrained_layout=True)

    # -----------------------------------------------------------------------
    # Panel (A): floor_inlier_ratio & w_out (Affine2 vs Quad5)
    # -----------------------------------------------------------------------
    ax = axes[0]
    p_regs = [
        ("DAv2\nv3/test", "v3_dav2_m4"),
        ("DepthART\nv3/test", "v3_depthart_m4"),
        ("DepthART\nXR-6", "xr6_depthart_joint_m4"),
    ]
    x = np.arange(len(p_regs))
    w = 0.19
    inl_c0 = [report["regimes"][rk]["configs"]["C0_P2_baseline"]["mean_floor_inlier_ratio"] for _, rk in p_regs]
    inl_c1 = [report["regimes"][rk]["configs"]["C1_quad5_only"]["mean_floor_inlier_ratio"] for _, rk in p_regs]
    wo_c0 = [report["regimes"][rk]["configs"]["C0_P2_baseline"]["mean_w_out_elev"] for _, rk in p_regs]
    wo_c3 = [report["regimes"][rk]["configs"]["C3_P6_quad5_area"]["mean_w_out_elev"] for _, rk in p_regs]

    b1 = ax.bar(x - 1.5 * w, inl_c0, w, label="Floor inlier (Affine2)", color="#6c8ebf")
    b2 = ax.bar(x - 0.5 * w, inl_c1, w, label="Floor inlier (Quad5)", color="#1f4e79")
    b3 = ax.bar(x + 0.5 * w, wo_c0, w, label="Elev $w_{out}$ (C0)", color="#f4b183")
    b4 = ax.bar(x + 1.5 * w, wo_c3, w, label="Elev $w_{out}$ (C3)", color="#c55a11")
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() * 0.5, hv + 0.015, f"{hv:.2f}",
                    ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in p_regs])
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("Ratio / Weight [0, 1]")
    ax.set_title("(A) Floor Alignment Inlier & Elev $w_{out}$")
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.92)

    # -----------------------------------------------------------------------
    # Panel (B): All & Elevated 3D MAE (C0-C3 with M4_v7_pw)
    # -----------------------------------------------------------------------
    ax = axes[1]
    b_regs = [
        ("v3 S1\n(All)", "v3_s1_m4", "all_mae_m"),
        ("v3 S1\n(Elev)", "v3_s1_m4", "elev_mae_m"),
        ("v3 DepthART\n(All)", "v3_depthart_m4", "all_mae_m"),
        ("v3 DepthART\n(Elev)", "v3_depthart_m4", "elev_mae_m"),
        ("XR-6 DepthART\n(All)", "xr6_depthart_joint_m4", "all_mae_m"),
    ]
    xb = np.arange(len(b_regs))
    wb = 0.19
    cfg_meta = [
        ("C0_P2_baseline", "C0 (Affine2)", "#9e9e9e"),
        ("C1_quad5_only", "C1 (Quad5)", "#5b9bd5"),
        ("C2_area_only", "C2 (Area)", "#70ad47"),
        ("C3_P6_quad5_area", "C3 (Quad5+Area)", "#c55a11"),
    ]
    ymax_b = 0.0
    for idx, (cname, clabel, col) in enumerate(cfg_meta):
        vals = [report["regimes"][rk]["configs"][cname][field] for _, rk, field in b_regs]
        ymax_b = max(ymax_b, max(vals))
        bars = ax.bar(xb + (idx - 1.5) * wb, vals, wb, label=clabel, color=col)
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() * 0.5, hv + 0.012, f"{hv:.3f}",
                    ha="center", va="bottom", fontsize=5.8, rotation=90)
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for lbl, _, _ in b_regs], fontsize=7.4)
    ax.set_ylim(0.0, ymax_b * 1.28)
    ax.set_ylabel("3D MAE (m) — M4_v7_pw b=1.00")
    ax.set_title("(B) C0–C3 3D Localization MAE (Single-Frame)")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92)

    # -----------------------------------------------------------------------
    # Panel (C): scene_00236 cabinet mode weight & 3D error (C0-C3)
    # -----------------------------------------------------------------------
    ax = axes[2]
    ax2 = ax.twinx()
    s236 = report["scene_00236_case_study"]["regimes"]["v3_depthart_m4"]
    xc = np.arange(len(CFG_NAMES))
    short_labels = ["C0\nAffine2", "C1\nQuad5", "C2\nArea", "C3\nQuad5+Area"]
    cab_w = [s236[c]["cabinet_weight_118_148"] for c in CFG_NAMES]
    errs_236 = [s236[c]["mean_3d_err_m"] for c in CFG_NAMES]

    wc = 0.34
    bars_w = ax.bar(xc - wc * 0.5, cab_w, wc, label="Cabinet mode wt (1.18–1.48 m)", color="#2e75b6")
    bars_e = ax2.bar(xc + wc * 0.5, errs_236, wc, label="Mean 3D error (m)", color="#d9534f", alpha=0.88)
    for bar in bars_w:
        hv = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() * 0.5, hv + 0.008, f"{hv:.3f}",
                ha="center", va="bottom", fontsize=7.0, color="#1f4e79")
    for bar in bars_e:
        hv = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() * 0.5, hv + 0.015, f"{hv:.3f}",
                 ha="center", va="bottom", fontsize=7.0, color="#a94442")

    ax.set_xticks(xc)
    ax.set_xticklabels(short_labels)
    ax.set_ylabel("Cabinet Mode Weight", color="#1f4e79")
    ax2.set_ylabel("Mean 3D Error (m)", color="#a94442")
    ax.set_ylim(0.0, max(max(cab_w) * 1.45, 0.25))
    ax2.set_ylim(0.0, max(max(errs_236) * 1.38, 0.5))
    ax2.grid(False)
    ax.set_title("(C) scene_00236 (DepthART, M4_v7_pw)")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.92)

    fig.suptitle(
        "Priority 6 Ablation: Quad5 Regularized H_bg Alignment & Metric-Area Weighted MoP",
        fontsize=12, fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t_start = time.perf_counter()
    print("=== Priority-6 Phase 2: C0-C3 Ablation Benchmark ===")

    # 1. Load datasets & scene reps
    v3_all_vis, v3_det, v3_imgs = load_v3_detected()
    xr6_all_vis, xr6_det, xr6_imgs = load_xr6_detected()
    v3_reps = get_scene_reps(v3_all_vis)
    xr6_reps = get_scene_reps(xr6_all_vis)
    print(f"Loaded v3/test: det={len(v3_det)} (scenes={len(v3_reps)}), "
          f"XR-6: det={len(xr6_det)} (scenes={len(xr6_reps)})")

    # 2. Load heads & DSNT v7_pw
    head_joint = CCTVDirectLiftingHead(WEIGHTS_HETERO_2S, elev_thresh=None)
    head_24r = CCTVDirectLiftingHead(WEIGHTS_HETERO_2S_24R, elev_thresh=None)
    dsnt_pw = DSNTUncertaintyEstimator(V7_PW_ONNX, refine_blend=1.0, num_threads=2)
    print(f"Loaded DSNT v7_pw: in_ch={dsnt_pw.in_channels}, crop={dsnt_pw.crop_size}")

    print("Precomputing M4_dsnt_v7_pw_b100 refined keypoints...")
    v3_xy_m4 = precompute_dsnt_xy(v3_det, v3_imgs, dsnt_pw)
    xr6_xy_m4 = precompute_dsnt_xy(xr6_det, xr6_imgs, dsnt_pw)

    # 3. Load raw depth maps once
    print("Loading raw depth maps (S1 mesh, cached DAv2 v3, DepthART v3, DepthART XR-6)...")
    raw_v3_s1 = build_raw_s1_maps(v3_reps)
    raw_v3_dav2 = load_cached_raw_maps(CACHE_DAV2_V3, v3_reps)
    raw_v3_da = load_cached_raw_maps(CACHE_DEPTHART_V3, v3_reps)
    raw_xr6_da = load_cached_raw_maps(CACHE_DEPTHART_ML, xr6_reps)

    # 4. Build priors for all 4 C0-C3 configs on each prior source
    prior_sources = [
        ("v3_s1", raw_v3_s1, v3_reps, False, "S1_Mild_Drift"),
        ("v3_dav2", raw_v3_dav2, v3_reps, False, "DAv2_Small"),
        ("v3_depthart", raw_v3_da, v3_reps, True, "DepthART_MNV4S"),
        ("xr6_depthart", raw_xr6_da, xr6_reps, True, "DepthART_MNV4S"),
    ]
    priors_by_src: Dict[str, Dict[str, Dict[str, StaticRoomElevationPrior]]] = {}
    pstats_by_src: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for pkey, rmaps, reps, is_disp, bname in prior_sources:
        priors_by_src[pkey] = {}
        pstats_by_src[pkey] = {}
        for cname, amode, area_w in ABLATION_CONFIGS:
            pr, st = build_priors_from_raw(
                rmaps, reps,
                is_disparity=is_disp,
                backend_name=bname,
                alignment_mode=amode,
                default_area_weighted=area_w,
            )
            priors_by_src[pkey][cname] = pr
            pstats_by_src[pkey][cname] = st
        c1 = pstats_by_src[pkey]["C1_quad5_only"]
        c0 = pstats_by_src[pkey]["C0_P2_baseline"]
        print(
            f"  [{pkey:12s}] affine2 inl={c0['mean_floor_inlier_ratio']:.4f} mae={c0['mean_floor_rel_mae']:.4f} | "
            f"quad5 inl={c1['mean_floor_inlier_ratio']:.4f} mae={c1['mean_floor_rel_mae']:.4f} "
            f"(accepted {c1['n_quad5_accepted']}/{c1['n_scenes']} = {c1['quad5_accepted_rate']*100:.1f}%)"
        )

    # 5. Evaluate all regimes x {M0_raw, M4_v7_pw}
    eval_specs = [
        ("v3_s1_m0", v3_det, v3_imgs, head_joint, "v3_s1", None),
        ("v3_s1_m4", v3_det, v3_imgs, head_joint, "v3_s1", v3_xy_m4),
        ("v3_dav2_m0", v3_det, v3_imgs, head_joint, "v3_dav2", None),
        ("v3_dav2_m4", v3_det, v3_imgs, head_joint, "v3_dav2", v3_xy_m4),
        ("v3_depthart_m0", v3_det, v3_imgs, head_joint, "v3_depthart", None),
        ("v3_depthart_m4", v3_det, v3_imgs, head_joint, "v3_depthart", v3_xy_m4),
        ("xr6_depthart_joint_m0", xr6_det, xr6_imgs, head_joint, "xr6_depthart", None),
        ("xr6_depthart_joint_m4", xr6_det, xr6_imgs, head_joint, "xr6_depthart", xr6_xy_m4),
        ("xr6_depthart_24r_m0", xr6_det, xr6_imgs, head_24r, "xr6_depthart", None),
        ("xr6_depthart_24r_m4", xr6_det, xr6_imgs, head_24r, "xr6_depthart", xr6_xy_m4),
    ]
    raw_results: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {}
    regime_summaries: Dict[str, Dict[str, Any]] = {}
    for rkey, items, imgs, hd, pkey, xy_ov in eval_specs:
        raw_results[rkey] = {}
        for cname in CFG_NAMES:
            raw_results[rkey][cname] = eval_single_config(
                items, imgs, hd, priors_by_src[pkey][cname], xy_override=xy_ov,
            )
        regime_summaries[rkey] = aggregate_paired(items, raw_results[rkey], pstats_by_src[pkey])
        s = regime_summaries[rkey]
        print(f"\n[{rkey}] N={s['n_common']} (fl={s['n_common_floor']}, el={s['n_common_elevated']})")
        for cname in CFG_NAMES:
            c = s["configs"][cname]
            print(
                f"  {cname:16s} | All={c['all_mae_m']:.4f} (P95={c['all_p95_m']:.4f}) | "
                f"Fl={c['floor_mae_m']:.4f} | El={c['elev_mae_m']:.4f} (P95={c['elev_p95_m']:.4f}) | "
                f"ze={c['elev_ze_mae_m']:.4f} | w_out={c['mean_w_out_elev']:.4f}"
            )

    # 6. scene_00236 case study
    s236_study = build_scene236_case_study(v3_det, priors_by_src, raw_results)
    print("\n[scene_00236 case study — v3_depthart_m4]")
    for cname in CFG_NAMES:
        c = s236_study["regimes"]["v3_depthart_m4"][cname]
        cm = c["closest_mode_to_1325"]
        cm_str = f"{cm['height_m']:.3f}m:{cm['weight']:.4f}" if cm else "none"
        print(
            f"  {cname:16s} | mode={c['alignment_mode_final']:7s} | inl={c['floor_inlier_ratio']:.4f} | "
            f"cab_w(1.30-1.35)={c['cabinet_weight_130_135']:.4f} cab_w(1.18-1.48)={c['cabinet_weight_118_148']:.4f} "
            f"closest={cm_str} | z_post={c['mean_z_post_m']:.4f} | w_out={c['mean_w_out']:.4f} | err={c['mean_3d_err_m']:.4f}"
        )

    # 7. CPU Runtime benchmark on scene_00236 DepthART
    rt = benchmark_runtime(raw_v3_da[CASE_SCENE], v3_reps[CASE_SCENE])
    print(
        f"\n[CPU Runtime ({CASE_SCENE} DepthART)] "
        f"setup affine2={rt['from_raw_depth_map_affine2_ms']:.2f} ms, "
        f"quad5={rt['from_raw_depth_map_quad5_ms']:.2f} ms | "
        f"extract_plane_modes px={rt['extract_plane_modes_pixel_ms']:.3f} ms, "
        f"area={rt['extract_plane_modes_area_ms']:.3f} ms | "
        f"infer_elevation_posterior={rt['infer_elevation_posterior_us']:.2f} us"
    )

    report = {
        "benchmark": "priority6_hbg_quad_ablation",
        "protocol": {
            "single_frame": True,
            "use_temporal_filter": False,
            "head_joint": str(WEIGHTS_HETERO_2S.name),
            "head_24r": str(WEIGHTS_HETERO_2S_24R.name),
            "dsnt_m4": str(V7_PW_ONNX.name),
            "dsnt_blend": 1.0,
            "ablation_configs": [
                {"name": n, "alignment_mode": m, "default_area_weighted": a}
                for n, m, a in ABLATION_CONFIGS
            ],
        },
        "prior_stats": pstats_by_src,
        "regimes": regime_summaries,
        "scene_00236_case_study": s236_study,
        "runtime_cpu": rt,
        "elapsed_s": time.perf_counter() - t_start,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(_r(report, 4), indent=2), encoding="utf-8")
    make_figure(report, OUT_PNG)
    print(f"\nSaved JSON: {OUT_JSON}")
    print(f"Saved PNG : {OUT_PNG}")
    print(f"Total elapsed: {report['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()

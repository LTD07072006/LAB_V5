"""
Priority-7 Phase 2: Ablation Benchmark on v3/test & XR-6
========================================================
Evaluates 4 paired single-frame ablation configs (use_temporal_filter=False,
P6 winning default alignment_mode="quad5", default_area_weighted=False):

  - P6_Baseline          : Het-2S + quad5 + use_joint_surface_mop=False
  - P7a_Epistemic_Ens_OOD: Epistemic Ens+OOD (K=5) + quad5 + use_joint_surface_mop=False
  - P7b_JointFloorMoP    : Het-2S + quad5 + use_joint_surface_mop=True
  - P7_Full              : Epistemic Ens+OOD (K=5) + quad5 + use_joint_surface_mop=True

Across BOTH 2D keypoint sources:
  - M0_raw
  - M4_v7_pw_b100

Across 5 regime-head evaluations:
  - v3/test (N=91: 63 floor / 28 elevated):
      * S1_mild_drift  (mesh depth + S1_DISTORTION)
      * noisy_dav2     (.cache_dav2_v3_scenes.npz, is_disparity=False)
      * noisy_depthart (.cache_depthart_v3_scenes.npz, is_disparity=True)
  - XR-6 (N=231: 97 floor / 134 elevated):
      * noisy_depthart (.cache_depthart_ml_scenes.npz, is_disparity=True) with:
          - joint  weights
          - 24r ZS weights

Saves:
  - experiments/cv_book_2d/output/paper_priority7_epistemic_mop.json
  - experiments/cv_book_2d/output/paper_priority7_epistemic_mop.png (300 DPI, 3-panel)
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
from scipy.stats import spearmanr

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
    WEIGHTS_HETERO_2S,
    WEIGHTS_HETERO_2S_24R,
    get_scene_reps,
)
from benchmark_priority3_roi_dsnt import (  # noqa: E402
    V7_PW_ONNX,
    load_v3_detected,
    load_xr6_detected,
)
from benchmark_priority6_hbg_quad import (  # noqa: E402
    CASE_SCENE,
    build_priors_from_raw,
    build_raw_s1_maps,
    load_cached_raw_maps,
    precompute_dsnt_xy,
)
from cctv_geometry_3d import (  # noqa: E402
    CCTVDirectLiftingHead,
    CCTVGroundPlaneLocalizer,
    DEFAULT_LIFTING_EPISTEMIC_WEIGHTS,
)
from dsnt_uncertainty import DSNTUncertaintyEstimator  # noqa: E402
from static_elevation_prior import StaticRoomElevationPrior  # noqa: E402

WEIGHTS_EPISTEMIC_JOINT = DEFAULT_LIFTING_EPISTEMIC_WEIGHTS
WEIGHTS_EPISTEMIC_24R = HERE / "output" / "cctv_lifting_head_ctx_epistemic_ens_24rooms.npz"

OUT_JSON = HERE / "output" / "paper_priority7_epistemic_mop.json"
OUT_PNG = HERE / "output" / "paper_priority7_epistemic_mop.png"

ABLATION_CONFIGS: List[Tuple[str, str, bool]] = [
    ("P6_Baseline", "het2s", False),
    ("P7a_Epistemic_Ens_OOD", "epistemic", False),
    ("P7b_JointFloorMoP", "het2s", True),
    ("P7_Full", "epistemic", True),
]
CFG_NAMES = [c[0] for c in ABLATION_CONFIGS]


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
        return {
            "n": 0,
            "mae_m": None,
            "median_m": None,
            "p95_m": None,
            "max_m": None,
            "within_0_5m_pct": None,
            "within_1_0m_pct": None,
        }
    arr = np.asarray(errs, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mae_m": float(np.mean(arr)),
        "median_m": float(np.median(arr)),
        "p95_m": float(np.percentile(arr, 95.0)),
        "max_m": float(np.max(arr)),
        "within_0_5m_pct": float(np.mean(arr <= 0.5) * 100.0),
        "within_1_0m_pct": float(np.mean(arr <= 1.0) * 100.0),
    }


def compute_uncertainty_stats(
    errs: Sequence[float],
    sigmas: Sequence[float],
    ood_d2s: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    if not errs or not sigmas:
        return {
            "n": 0,
            "mae": None,
            "cov_1sigma": None,
            "cov_2sigma": None,
            "gaussian_nll": None,
            "spearman_rho": None,
            "mean_sigma": None,
            "mean_ood_d2": None,
        }
    e = np.asarray(errs, dtype=np.float64)
    s = np.clip(np.asarray(sigmas, dtype=np.float64), 1e-6, None)
    abs_e = np.abs(e)
    z = abs_e / s
    nll = 0.5 * np.log(2.0 * np.pi * s * s) + 0.5 * z * z
    if e.size >= 3 and np.std(abs_e) > 1e-12 and np.std(s) > 1e-12:
        rho_val = float(spearmanr(abs_e, s).statistic)
        rho = rho_val if math.isfinite(rho_val) else 0.0
    else:
        rho = 0.0
    mean_ood = float(np.mean(ood_d2s)) if (ood_d2s is not None and len(ood_d2s) > 0) else None
    return {
        "n": int(e.size),
        "mae": float(np.mean(abs_e)),
        "cov_1sigma": float(np.mean(z <= 1.0)),
        "cov_2sigma": float(np.mean(z <= 2.0)),
        "gaussian_nll": float(np.mean(nll)),
        "spearman_rho": rho,
        "mean_sigma": float(np.mean(s)),
        "mean_ood_d2": mean_ood,
    }


def compute_head_calibration(
    items: Sequence[Dict[str, Any]],
    imgs: Dict[str, np.ndarray],
    head: CCTVDirectLiftingHead,
    xy_override: Optional[Dict[str, Tuple[float, float, Optional[np.ndarray]]]] = None,
) -> Dict[str, Any]:
    ze_errs: List[float] = []
    ze_sigs: List[float] = []
    ze_oods: List[float] = []

    zd_errs_all: List[float] = []
    zd_sigs_all: List[float] = []
    lz_errs_all: List[float] = []
    lz_sigs_all: List[float] = []
    all_oods: List[float] = []

    zd_errs_el: List[float] = []
    zd_sigs_el: List[float] = []
    lz_errs_el: List[float] = []
    lz_sigs_el: List[float] = []

    for it in items:
        sid = it["sample_id"]
        if xy_override is not None:
            kx, ky, _ = xy_override[sid]
        else:
            kx, ky = float(it["kx"]), float(it["ky"])
        _, z_elev_m, z_direct_m, sig_ze, sig_zd = head.predict_with_uncertainty(
            kx, ky, it["box_xyxy"], it["W"], it["H"], it["K"], it["height_m"], it["n_cam"],
            frame_bgr=imgs[sid],
        )
        d2 = None
        if head.has_ood:
            x_n = head._build_features_norm(
                kx, ky, it["box_xyxy"], it["W"], it["H"], it["K"], it["height_m"], it["n_cam"],
                frame_bgr=imgs[sid],
            )
            d2 = float(head.compute_ood_mahal_d2(x_n))
            all_oods.append(d2)

        gt_z_cam = float(it["gt_cam"][2])
        is_el = it["surface_group"] == "elevated"

        if sig_zd is not None and z_direct_m > 1e-4 and gt_z_cam > 1e-4:
            zd_errs_all.append(float(z_direct_m - gt_z_cam))
            zd_sigs_all.append(float(sig_zd))
            lz_errs_all.append(float(math.log(z_direct_m) - math.log(gt_z_cam)))
            lz_sigs_all.append(float(sig_zd / z_direct_m))
            if is_el:
                zd_errs_el.append(float(z_direct_m - gt_z_cam))
                zd_sigs_el.append(float(sig_zd))
                lz_errs_el.append(float(math.log(z_direct_m) - math.log(gt_z_cam)))
                lz_sigs_el.append(float(sig_zd / z_direct_m))

        if is_el and sig_ze is not None:
            ze_errs.append(float(z_elev_m - float(it["z_elev_gt_m"])))
            ze_sigs.append(float(sig_ze))
            if d2 is not None:
                ze_oods.append(d2)

    return {
        "head_elev_thresh": float(head.elev_thresh),
        "is_ensemble": bool(head.is_ensemble),
        "has_ood": bool(head.has_ood),
        "mean_ood_d2_all": float(np.mean(all_oods)) if all_oods else None,
        "z_elev_elevated": compute_uncertainty_stats(ze_errs, ze_sigs, ze_oods if ze_oods else None),
        "z_direct_all": compute_uncertainty_stats(zd_errs_all, zd_sigs_all, all_oods if all_oods else None),
        "z_direct_elevated": compute_uncertainty_stats(zd_errs_el, zd_sigs_el, ze_oods if ze_oods else None),
        "log_z_all": compute_uncertainty_stats(lz_errs_all, lz_sigs_all, all_oods if all_oods else None),
        "log_z_elevated": compute_uncertainty_stats(lz_errs_el, lz_sigs_el, ze_oods if ze_oods else None),
    }


def eval_single_config(
    items: Sequence[Dict[str, Any]],
    imgs: Dict[str, np.ndarray],
    head: CCTVDirectLiftingHead,
    priors_by_scene: Dict[str, StaticRoomElevationPrior],
    use_joint_surface_mop: bool,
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
            use_joint_surface_mop=use_joint_surface_mop,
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
        src = str(res.source)
        post = getattr(res, "plane_posterior", None)
        per_sample[sid] = {
            "localized": True,
            "scene_id": it["scene_id"],
            "surface_group": it["surface_group"],
            "z_elev_gt_m": float(it["z_elev_gt_m"]),
            "err_3d_m": err_3d,
            "source": src,
            "pred_is_elev": src.startswith("elev"),
            "z_elev_m": float(getattr(res, "z_elev_m", 0.0)),
            "w_out": float(post.outlier_weight) if post is not None else None,
            "p_elev_prior": float(post.p_elev_prior) if (post is not None and post.p_elev_prior is not None) else None,
            "p_elev_post": float(post.p_elev_post) if (post is not None and post.p_elev_post is not None) else None,
        }
    return per_sample


def aggregate_paired(
    items: Sequence[Dict[str, Any]],
    results_by_cfg: Dict[str, Dict[str, Dict[str, Any]]],
    cal_by_head: Dict[str, Dict[str, Any]],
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
    for cname, hkind, use_jmop in ABLATION_CONFIGS:
        rmap = results_by_cfg[cname]
        s_all = summarize_errors([rmap[sid]["err_3d_m"] for sid in common_list])
        s_fl = summarize_errors([rmap[sid]["err_3d_m"] for sid in common_fl])
        s_el = summarize_errors([rmap[sid]["err_3d_m"] for sid in common_el])

        fp = sum(1 for sid in common_fl if rmap[sid]["pred_is_elev"])
        fn = sum(1 for sid in common_el if not rmap[sid]["pred_is_elev"])
        n_fl = len(common_fl)
        n_el = len(common_el)
        n_tot = len(common_list)
        cls_fl_acc = ((n_fl - fp) / n_fl * 100.0) if n_fl else None
        cls_el_acc = ((n_el - fn) / n_el * 100.0) if n_el else None
        cls_acc = (((n_fl - fp) + (n_el - fn)) / n_tot * 100.0) if n_tot else None

        w_el = [rmap[sid]["w_out"] for sid in common_el if rmap[sid]["w_out"] is not None]
        ze_el = [abs(rmap[sid]["z_elev_m"] - item_map[sid]["z_elev_gt_m"]) for sid in common_el]
        n_flips_fp = sum(
            1 for sid in common_fl
            if rmap[sid]["p_elev_prior"] is not None and rmap[sid]["p_elev_post"] is not None
            and (rmap[sid]["p_elev_prior"] < 0.5 <= rmap[sid]["p_elev_post"])
        )
        n_flips_fn = sum(
            1 for sid in common_el
            if rmap[sid]["p_elev_prior"] is not None and rmap[sid]["p_elev_post"] is not None
            and (rmap[sid]["p_elev_prior"] >= 0.5 > rmap[sid]["p_elev_post"])
        )
        cal = cal_by_head[hkind]
        out_cfgs[cname] = {
            "head_kind": hkind,
            "use_joint_surface_mop": use_jmop,
            "classification": {
                "cls_acc_pct": cls_acc,
                "cls_floor_acc_pct": cls_fl_acc,
                "cls_elev_acc_pct": cls_el_acc,
                "fp_floor_to_elev": int(fp),
                "fn_elev_to_floor": int(fn),
                "joint_mop_flips_floor_to_elev": int(n_flips_fp),
                "joint_mop_flips_elev_to_floor": int(n_flips_fn),
            },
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
            "calibration_z_elev": cal["z_elev_elevated"],
            "calibration_z_direct_all": cal["z_direct_all"],
            "calibration_z_direct_elevated": cal["z_direct_elevated"],
            "calibration_log_z_all": cal["log_z_all"],
            "mean_ood_d2_all": cal["mean_ood_d2_all"],
        }

    return {
        "n_common": len(common_list),
        "n_common_floor": len(common_fl),
        "n_common_elevated": len(common_el),
        "configs": out_cfgs,
    }


def benchmark_runtime(
    head_ens: CCTVDirectLiftingHead,
    head_het: CCTVDirectLiftingHead,
    prior: StaticRoomElevationPrior,
    sample: Dict[str, Any],
    frame_bgr: np.ndarray,
) -> Dict[str, float]:
    kx = float(sample["kx"])
    ky = float(sample["ky"])
    box = sample["box_xyxy"]
    W, H = sample["W"], sample["H"]
    K = sample["K"]
    h_cam = sample["height_m"]
    n_cam = sample["n_cam"]

    def _bench_head(hd: CCTVDirectLiftingHead, n_runs: int = 1000) -> float:
        for _ in range(50):
            hd.predict_with_uncertainty(kx, ky, box, W, H, K, h_cam, n_cam, frame_bgr=frame_bgr)
        t0 = time.perf_counter()
        for _ in range(n_runs):
            hd.predict_with_uncertainty(kx, ky, box, W, H, K, h_cam, n_cam, frame_bgr=frame_bgr)
        return (time.perf_counter() - t0) * 1e6 / n_runs

    us_ens = _bench_head(head_ens, 1000)
    us_het = _bench_head(head_het, 1000)

    # Also measure pure MLP forward (excluding context strip extraction) for clarity
    x_n = head_ens._build_features_norm(kx, ky, box, W, H, K, h_cam, n_cam, frame_bgr=frame_bgr)
    for _ in range(200):
        head_ens._forward_from_norm(x_n)
    n_fwd = 5000
    t0 = time.perf_counter()
    for _ in range(n_fwd):
        head_ens._forward_from_norm(x_n)
    us_ens_mlp_only = (time.perf_counter() - t0) * 1e6 / n_fwd

    prior.extract_plane_modes()
    pq = prior.query(kx, ky)
    for _ in range(200):
        prior.infer_joint_surface_posterior(0.45, 0.85, 0.20, prior_q=pq)
    n_post = 2000
    t0 = time.perf_counter()
    for _ in range(n_post):
        prior.infer_joint_surface_posterior(0.45, 0.85, 0.20, prior_q=pq)
    us_jmop = (time.perf_counter() - t0) * 1e6 / n_post

    return {
        "predict_with_uncertainty_epistemic_k5_ood_us": us_ens,
        "predict_with_uncertainty_het2s_us": us_het,
        "forward_mlp_only_epistemic_k5_us": us_ens_mlp_only,
        "infer_joint_surface_posterior_us": us_jmop,
    }


def make_figure(report: Dict[str, Any], out_path: Path) -> None:
    plt.rcParams.update({
        "font.size": 8.8,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.2,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.1), constrained_layout=True)

    cfg_meta = [
        ("P6_Baseline", "P6 Base\n(Het-2S)", "#7f7f7f"),
        ("P7a_Epistemic_Ens_OOD", "P7a\n(Ens+OOD)", "#4e79a7"),
        ("P7b_JointFloorMoP", "P7b\n(JointMoP)", "#f28e2b"),
        ("P7_Full", "P7 Full\n(Ens+JMoP)", "#2ca02c"),
    ]

    # -----------------------------------------------------------------------
    # Panel (A): XR-6 (M4_v7_pw, joint & 24r ZS) Floor / Elev / All 3D MAE
    # -----------------------------------------------------------------------
    ax = axes[0]
    a_groups = [
        ("Joint\nFloor", "xr6_depthart_joint_m4", "floor_mae_m"),
        ("Joint\nElev", "xr6_depthart_joint_m4", "elev_mae_m"),
        ("Joint\nAll", "xr6_depthart_joint_m4", "all_mae_m"),
        ("24r ZS\nFloor", "xr6_depthart_24r_m4", "floor_mae_m"),
        ("24r ZS\nElev", "xr6_depthart_24r_m4", "elev_mae_m"),
        ("24r ZS\nAll", "xr6_depthart_24r_m4", "all_mae_m"),
    ]
    xa = np.arange(len(a_groups))
    wa = 0.19
    ymax_a = 0.0
    for idx, (cname, clabel, col) in enumerate(cfg_meta):
        vals = [report["regimes"][rk]["configs"][cname][field] for _, rk, field in a_groups]
        ymax_a = max(ymax_a, max(vals))
        bars = ax.bar(xa + (idx - 1.5) * wa, vals, wa, label=clabel.replace("\n", " "), color=col)
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() * 0.5, hv + 0.015, f"{hv:.2f}",
                    ha="center", va="bottom", fontsize=5.8, rotation=90)
    ax.axvline(2.5, color="#444444", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.set_xticks(xa)
    ax.set_xticklabels([lbl for lbl, _, _ in a_groups], fontsize=7.6)
    ax.set_ylim(0.0, ymax_a * 1.32)
    ax.set_ylabel("3D MAE (m) — M4_v7_pw b=1.00")
    ax.set_title("(A) XR-6 DepthART: P6 → P7 Ablation")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92)

    # -----------------------------------------------------------------------
    # Panel (B): z_elev Uncertainty Calibration (cov_1sigma vs 68.3% + NLL)
    # -----------------------------------------------------------------------
    ax = axes[1]
    ax2 = ax.twinx()
    b_regs = [
        ("v3/test\n(M4)", "v3_depthart_m4"),
        ("XR-6 Joint\n(M4)", "xr6_depthart_joint_m4"),
        ("XR-6 24r ZS\n(M4)", "xr6_depthart_24r_m4"),
    ]
    xb = np.arange(len(b_regs))
    wb = 0.20
    c_p6 = [report["regimes"][rk]["configs"]["P6_Baseline"]["calibration_z_elev"]["cov_1sigma"] * 100.0 for _, rk in b_regs]
    c_p7 = [report["regimes"][rk]["configs"]["P7_Full"]["calibration_z_elev"]["cov_1sigma"] * 100.0 for _, rk in b_regs]
    nll_p6 = [report["regimes"][rk]["configs"]["P6_Baseline"]["calibration_z_elev"]["gaussian_nll"] for _, rk in b_regs]
    nll_p7 = [report["regimes"][rk]["configs"]["P7_Full"]["calibration_z_elev"]["gaussian_nll"] for _, rk in b_regs]

    b1 = ax.bar(xb - 1.0 * wb, c_p6, wb, label="cov@1σ P6 (Het-2S)", color="#9e9e9e")
    b2 = ax.bar(xb + 0.0 * wb, c_p7, wb, label="cov@1σ P7 (Ens+OOD)", color="#2ca02c")
    ax.axhline(68.27, color="#1f4e79", linestyle="--", linewidth=1.2, label="Nominal 68.3%")

    m1 = ax2.plot(xb + 0.85 * wb, nll_p6, "s--", color="#d62728", markersize=6.0, linewidth=1.3, label="NLL P6 (↓ better)")
    m2 = ax2.plot(xb + 0.85 * wb, nll_p7, "o-", color="#9467bd", markersize=6.5, linewidth=1.4, label="NLL P7 (↓ better)")

    for bar in b1:
        hv = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() * 0.5, hv + 1.2, f"{hv:.1f}%",
                ha="center", va="bottom", fontsize=6.4, color="#555555")
    for bar in b2:
        hv = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() * 0.5, hv + 1.2, f"{hv:.1f}%",
                ha="center", va="bottom", fontsize=6.4, color="#1e701e")

    all_nll = nll_p6 + nll_p7
    nll_lo, nll_hi = min(all_nll), max(all_nll)
    nll_pad = max(0.35, (nll_hi - nll_lo) * 0.45)
    ax2.set_ylim(nll_lo - nll_pad * 0.55, nll_hi + nll_pad * 0.85)
    ax2.grid(False)

    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for lbl, _ in b_regs])
    ax.set_ylim(0.0, 108.0)
    ax.set_ylabel("z_elev Coverage @ 1σ (%)")
    ax2.set_ylabel("Gaussian NLL (↓ better)", color="#5b3a7d")
    ax.set_title("(B) z_elev Calibration: cov@1σ & Gaussian NLL")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=6.5)

    # -----------------------------------------------------------------------
    # Panel (C): v3/test Safety Check (S1, DAv2, DepthART, M4_v7_pw)
    # -----------------------------------------------------------------------
    ax = axes[2]
    c_groups = [
        ("S1\nAll", "v3_s1_m4", "all_mae_m"),
        ("S1\nElev", "v3_s1_m4", "elev_mae_m"),
        ("DAv2\nAll", "v3_dav2_m4", "all_mae_m"),
        ("DAv2\nElev", "v3_dav2_m4", "elev_mae_m"),
        ("DepthART\nAll", "v3_depthart_m4", "all_mae_m"),
        ("DepthART\nElev", "v3_depthart_m4", "elev_mae_m"),
    ]
    xc = np.arange(len(c_groups))
    wc = 0.34
    v_p6 = [report["regimes"][rk]["configs"]["P6_Baseline"][field] for _, rk, field in c_groups]
    v_p7 = [report["regimes"][rk]["configs"]["P7_Full"][field] for _, rk, field in c_groups]
    ymax_c = max(max(v_p6), max(v_p7))

    bc1 = ax.bar(xc - wc * 0.5, v_p6, wc, label="P6 Baseline (Het-2S)", color="#7f7f7f")
    bc2 = ax.bar(xc + wc * 0.5, v_p7, wc, label="P7 Full (Ens+OOD+JMoP)", color="#2ca02c")
    for bars in (bc1, bc2):
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() * 0.5, hv + 0.006, f"{hv:.3f}",
                    ha="center", va="bottom", fontsize=6.1, rotation=90)
    ax.axvline(1.5, color="#444444", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.axvline(3.5, color="#444444", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for lbl, _, _ in c_groups], fontsize=7.6)
    ax.set_ylim(0.0, ymax_c * 1.32)
    ax.set_ylabel("3D MAE (m) — M4_v7_pw b=1.00")
    ax.set_title("(C) v3/test Safety Check (P6 vs P7 Full)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.suptitle(
        "Priority 7 Ablation: K=5 Epistemic Ensemble + Mahalanobis OOD + Joint Floor-Included MoP (quad5, px-wt)",
        fontsize=11.6, fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t_start = time.perf_counter()
    print("=== Priority-7 Phase 2: Epistemic Ensemble + Joint Floor MoP Ablation ===")

    # 1. Load datasets & scene reps (reusing exact P2/P3/P6 loaders)
    v3_all_vis, v3_det, v3_imgs = load_v3_detected()
    xr6_all_vis, xr6_det, xr6_imgs = load_xr6_detected()
    v3_reps = get_scene_reps(v3_all_vis)
    xr6_reps = get_scene_reps(xr6_all_vis)
    print(f"Loaded v3/test: det={len(v3_det)} (scenes={len(v3_reps)}), "
          f"XR-6: det={len(xr6_det)} (scenes={len(xr6_reps)})")

    # 2. Load heads (elev_thresh=None uses saved calibrated threshold in each .npz)
    head_het_joint = CCTVDirectLiftingHead(WEIGHTS_HETERO_2S, elev_thresh=None)
    head_het_24r = CCTVDirectLiftingHead(WEIGHTS_HETERO_2S_24R, elev_thresh=None)
    head_ens_joint = CCTVDirectLiftingHead(WEIGHTS_EPISTEMIC_JOINT, elev_thresh=None)
    head_ens_24r = CCTVDirectLiftingHead(WEIGHTS_EPISTEMIC_24R, elev_thresh=None)
    print(
        f"Loaded heads: het_joint(th={head_het_joint.elev_thresh:.3f}), "
        f"het_24r(th={head_het_24r.elev_thresh:.3f}), "
        f"ens_joint(ens={head_ens_joint.is_ensemble}, ood={head_ens_joint.has_ood}, th={head_ens_joint.elev_thresh:.3f}), "
        f"ens_24r(ens={head_ens_24r.is_ensemble}, ood={head_ens_24r.has_ood}, th={head_ens_24r.elev_thresh:.3f})"
    )

    # 3. Precompute M4_v7_pw_b100 refined keypoints
    dsnt_pw = DSNTUncertaintyEstimator(V7_PW_ONNX, refine_blend=1.0, num_threads=2)
    print("Precomputing M4_v7_pw_b100 refined keypoints...")
    v3_xy_m4 = precompute_dsnt_xy(v3_det, v3_imgs, dsnt_pw)
    xr6_xy_m4 = precompute_dsnt_xy(xr6_det, xr6_imgs, dsnt_pw)

    # 4. Build P6-winning quad5, pixel-weighted priors once per depth source
    print("Building quad5 (default_area_weighted=False) priors...")
    raw_v3_s1 = build_raw_s1_maps(v3_reps)
    raw_v3_dav2 = load_cached_raw_maps(CACHE_DAV2_V3, v3_reps)
    raw_v3_da = load_cached_raw_maps(CACHE_DEPTHART_V3, v3_reps)
    raw_xr6_da = load_cached_raw_maps(CACHE_DEPTHART_ML, xr6_reps)

    priors_by_src: Dict[str, Dict[str, StaticRoomElevationPrior]] = {}
    pstats_by_src: Dict[str, Dict[str, Any]] = {}
    for pkey, rmaps, reps, is_disp, bname in (
        ("v3_s1", raw_v3_s1, v3_reps, False, "S1_Mild_Drift"),
        ("v3_dav2", raw_v3_dav2, v3_reps, False, "DAv2_Small"),
        ("v3_depthart", raw_v3_da, v3_reps, True, "DepthART_MNV4S"),
        ("xr6_depthart", raw_xr6_da, xr6_reps, True, "DepthART_MNV4S"),
    ):
        pr, st = build_priors_from_raw(
            rmaps, reps,
            is_disparity=is_disp,
            backend_name=bname,
            alignment_mode="quad5",
            default_area_weighted=False,
        )
        priors_by_src[pkey] = pr
        pstats_by_src[pkey] = st
        print(f"  [{pkey:12s}] quad5 inl={st['mean_floor_inlier_ratio']:.4f} "
              f"mae={st['mean_floor_rel_mae']:.4f} "
              f"accepted={st['n_quad5_accepted']}/{st['n_scenes']}")

    # 5. Compute head-level uncertainty calibration once per (dataset, kp_source, head_set)
    cal_cache: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}
    for ds_key, items, imgs, xy_ov, h_het, h_ens in (
        ("v3_m0", v3_det, v3_imgs, None, head_het_joint, head_ens_joint),
        ("v3_m4", v3_det, v3_imgs, v3_xy_m4, head_het_joint, head_ens_joint),
        ("xr6_joint_m0", xr6_det, xr6_imgs, None, head_het_joint, head_ens_joint),
        ("xr6_joint_m4", xr6_det, xr6_imgs, xr6_xy_m4, head_het_joint, head_ens_joint),
        ("xr6_24r_m0", xr6_det, xr6_imgs, None, head_het_24r, head_ens_24r),
        ("xr6_24r_m4", xr6_det, xr6_imgs, xr6_xy_m4, head_het_24r, head_ens_24r),
    ):
        cal_cache[(ds_key, "all")] = {
            "het2s": compute_head_calibration(items, imgs, h_het, xy_ov),
            "epistemic": compute_head_calibration(items, imgs, h_ens, xy_ov),
        }

    # 6. Evaluate all 5 regime-head combinations x {M0_raw, M4_v7_pw_b100} x 4 configs
    eval_specs = [
        ("v3_s1_m0", v3_det, v3_imgs, head_het_joint, head_ens_joint, "v3_s1", None, "v3_m0"),
        ("v3_s1_m4", v3_det, v3_imgs, head_het_joint, head_ens_joint, "v3_s1", v3_xy_m4, "v3_m4"),
        ("v3_dav2_m0", v3_det, v3_imgs, head_het_joint, head_ens_joint, "v3_dav2", None, "v3_m0"),
        ("v3_dav2_m4", v3_det, v3_imgs, head_het_joint, head_ens_joint, "v3_dav2", v3_xy_m4, "v3_m4"),
        ("v3_depthart_m0", v3_det, v3_imgs, head_het_joint, head_ens_joint, "v3_depthart", None, "v3_m0"),
        ("v3_depthart_m4", v3_det, v3_imgs, head_het_joint, head_ens_joint, "v3_depthart", v3_xy_m4, "v3_m4"),
        ("xr6_depthart_joint_m0", xr6_det, xr6_imgs, head_het_joint, head_ens_joint, "xr6_depthart", None, "xr6_joint_m0"),
        ("xr6_depthart_joint_m4", xr6_det, xr6_imgs, head_het_joint, head_ens_joint, "xr6_depthart", xr6_xy_m4, "xr6_joint_m4"),
        ("xr6_depthart_24r_m0", xr6_det, xr6_imgs, head_het_24r, head_ens_24r, "xr6_depthart", None, "xr6_24r_m0"),
        ("xr6_depthart_24r_m4", xr6_det, xr6_imgs, head_het_24r, head_ens_24r, "xr6_depthart", xr6_xy_m4, "xr6_24r_m4"),
    ]

    regime_summaries: Dict[str, Dict[str, Any]] = {}
    for rkey, items, imgs, h_het, h_ens, pkey, xy_ov, ckey in eval_specs:
        hd_map = {"het2s": h_het, "epistemic": h_ens}
        res_by_cfg: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for cname, hkind, use_jmop in ABLATION_CONFIGS:
            res_by_cfg[cname] = eval_single_config(
                items, imgs, hd_map[hkind], priors_by_src[pkey],
                use_joint_surface_mop=use_jmop,
                xy_override=xy_ov,
            )
        s = aggregate_paired(items, res_by_cfg, cal_cache[(ckey, "all")])
        regime_summaries[rkey] = s
        print(f"\n[{rkey}] N={s['n_common']} (fl={s['n_common_floor']}, el={s['n_common_elevated']})")
        for cname in CFG_NAMES:
            c = s["configs"][cname]
            cl = c["classification"]
            cz = c["calibration_z_elev"]
            ood_s = f"{cz['mean_ood_d2']:.2f}" if cz["mean_ood_d2"] is not None else "n/a"
            print(
                f"  {cname:21s} | cls={cl['cls_acc_pct']:5.1f}% (FP={cl['fp_floor_to_elev']:2d},FN={cl['fn_elev_to_floor']:2d}) | "
                f"All={c['all_mae_m']:.4f} Fl={c['floor_mae_m']:.4f} El={c['elev_mae_m']:.4f} (P95={c['all_p95_m']:.4f}) | "
                f"ze: c1={cz['cov_1sigma']*100:4.1f}% c2={cz['cov_2sigma']*100:4.1f}% nll={cz['gaussian_nll']:+.3f} "
                f"rho={cz['spearman_rho']:+.3f} ood={ood_s}"
            )

    # 7. CPU latency benchmark on scene_00236
    sample_236 = next(it for it in v3_det if it["scene_id"] == CASE_SCENE)
    rt = benchmark_runtime(
        head_ens_joint, head_het_joint,
        priors_by_src["v3_depthart"][CASE_SCENE],
        sample_236, v3_imgs[sample_236["sample_id"]],
    )
    print(
        f"\n[CPU Latency ({CASE_SCENE} DepthART)] "
        f"predict_with_uncertainty(K=5 Ens+OOD)={rt['predict_with_uncertainty_epistemic_k5_ood_us']:.2f} us | "
        f"het2s={rt['predict_with_uncertainty_het2s_us']:.2f} us | "
        f"mlp_only_k5={rt['forward_mlp_only_epistemic_k5_us']:.2f} us | "
        f"infer_joint_surface_posterior={rt['infer_joint_surface_posterior_us']:.2f} us"
    )

    report = {
        "benchmark": "priority7_epistemic_mop_ablation",
        "protocol": {
            "single_frame": True,
            "use_temporal_filter": False,
            "alignment_mode": "quad5",
            "default_area_weighted": False,
            "head_het_joint": str(WEIGHTS_HETERO_2S.name),
            "head_het_24r": str(WEIGHTS_HETERO_2S_24R.name),
            "head_epistemic_joint": str(WEIGHTS_EPISTEMIC_JOINT.name),
            "head_epistemic_24r": str(WEIGHTS_EPISTEMIC_24R.name),
            "dsnt_m4": str(V7_PW_ONNX.name),
            "dsnt_blend": 1.0,
            "ablation_configs": [
                {"name": n, "head_kind": h, "use_joint_surface_mop": jm}
                for n, h, jm in ABLATION_CONFIGS
            ],
        },
        "prior_stats": pstats_by_src,
        "regimes": regime_summaries,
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

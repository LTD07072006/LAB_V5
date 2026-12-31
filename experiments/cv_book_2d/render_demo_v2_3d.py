"""
Render 3D World-Space Visualizations for the 4 Calibrated Demo Scenes
=====================================================================
Plots `(X_w, Y_w, Z_w)` room coordinates, camera ray, floor plane (`Z_w=0`),
elevated support plane, GT 3D star, FireGrounder-4L v2 prediction, naive Z=0
intersection, and the 3D Mondrian Conformal 95% ellipsoid.

Saves:
  - experiments/cv_book_2d/output/demo_v2_3d_scenes.png
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DEPTH3D_DIR = ROOT / "models" / "Depth3D_Localizer"
for _p in (str(ROOT), str(DEPTH3D_DIR), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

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
)
from conformal_3d_ellipsoid import MondrianConformal3DCalibrator  # noqa: E402
from dsnt_uncertainty import DEFAULT_DSNT_PW_ONNX, DSNTUncertaintyEstimator  # noqa: E402

OUT_PNG = HERE / "output" / "demo_v2_3d_scenes.png"

TARGET_IDS = [
    ("v3", "scene_00234_frame_000", "(1) v3/test (S1) | Floor"),
    ("v3", "scene_00232_frame_003", "(2) v3/test (S1) | Elevated"),
    ("xr6", "L24_scene_0013_f00", "(3) XR-6 Unseen (DepthART) | Floor"),
    ("xr6", "L28_scene_0114_f00", "(4) XR-6 Unseen (DepthART) | Elevated"),
]


def _ellipsoid_mesh(center: np.ndarray, cov_w: np.ndarray, q_radius: float, n_u: int = 28, n_v: int = 18):
    c_spd = 0.5 * (cov_w + cov_w.T)
    vals, vecs = np.linalg.eigh(c_spd)
    vals = np.maximum(vals, 1e-8)
    radii = float(q_radius) * np.sqrt(vals)

    u = np.linspace(0.0, 2.0 * np.pi, n_u)
    v = np.linspace(0.0, np.pi, n_v)
    xs = np.outer(np.cos(u), np.sin(v))
    ys = np.outer(np.sin(u), np.sin(v))
    zs = np.outer(np.ones_like(u), np.cos(v))
    sphere = np.stack([xs, ys, zs], axis=-1)  # (n_u, n_v, 3)
    pts = np.einsum("ij,j,uvj->uvi", vecs, radii, sphere) + center[None, None, :]
    return pts[..., 0], pts[..., 1], pts[..., 2], radii


def _set_axes_equal_3d(ax, pts: np.ndarray, pad_xy: float = 1.0, z_max_min: float = 3.2) -> None:
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    ax.set_xlim(float(lo[0]) - pad_xy, float(hi[0]) + pad_xy)
    ax.set_ylim(float(lo[1]) - pad_xy, float(hi[1]) + pad_xy)
    ax.set_zlim(0.0, max(z_max_min, float(hi[2]) + 0.5))


def main() -> None:
    dsnt = DSNTUncertaintyEstimator(
        DEFAULT_DSNT_PW_ONNX,
        calib_scale=0.65,
        disagreement_weight=0.30,
        sigma_min_px=1.5,
        refine_blend=1.0,
        adaptive_scale_gate=True,
    )
    head = CCTVDirectLiftingHead(DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS)
    cal = MondrianConformal3DCalibrator.load_json(CONFORMAL_V2_PATH)

    v3_vis, v3_items, v3_imgs = load_v3_detected()
    v3_priors, _ = build_v3_s1_priors(get_scene_reps(v3_vis))
    v3_by_id = {it["sample_id"]: it for it in v3_items}

    xr_vis, xr_items, xr_imgs = load_xr6_detected()
    xr_priors, _ = build_cached_depth_priors(CACHE_DEPTHART_ML, get_scene_reps(xr_vis), True, "DepthART-MNV4S")
    xr_by_id = {it["sample_id"]: it for it in xr_items}

    fig = plt.figure(figsize=(15.5, 11.2), dpi=220, facecolor="white")

    for idx, (dom, sid, title) in enumerate(TARGET_IDS, 1):
        ax = fig.add_subplot(2, 2, idx, projection="3d")
        if dom == "v3":
            it = v3_by_id[sid]
            im = v3_imgs[sid]
            prior = v3_priors.get(it["scene_id"])
        else:
            it = xr_by_id[sid]
            im = xr_imgs[sid]
            prior = xr_priors.get(it["scene_id"])

        H, W = im.shape[:2]
        dres = dsnt.estimate(im, it["box_xyxy"], it["kx"], it["ky"])
        assert dres is not None
        kx_r, ky_r = float(dres.refined_xy[0]), float(dres.refined_xy[1])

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
            conformal_calibrator=cal,
            conformal_alpha=0.05,
        )
        lres = loc.localize(
            kx_r, ky_r, box_xyxy=it["box_xyxy"], image_size=(W, H),
            frame_bgr=im, cov_2d_px=dres.cov_2d_px, use_temporal_filter=False,
        )
        xyz_fl, _ = loc.intersect_floor(kx_r, ky_r)

        R_cw = np.asarray(it["R"], dtype=np.float64)
        R_wc = R_cw.T
        C_w = np.asarray(it["C"], dtype=np.float64)
        P_gt = np.asarray(it["gt_w"], dtype=np.float64)
        P_pred = C_w + R_wc @ np.asarray(lres.xyz_cam, dtype=np.float64)
        P_z0 = C_w + R_wc @ np.asarray(xyz_fl, dtype=np.float64)

        gt_cam = np.asarray(it["gt_cam"], dtype=np.float64)
        ell = lres.conformal_ellipsoid
        reg2 = float(getattr(cal, "reg_sigma_m", 0.015)) ** 2
        cov_w = R_wc @ (np.asarray(ell.cov_3d_m, dtype=np.float64) + reg2 * np.eye(3)) @ R_wc.T
        ex, ey, ez, radii = _ellipsoid_mesh(P_pred, cov_w, float(ell.q_radius))
        hit = bool(ell.contains(gt_cam))
        err_4l = float(np.linalg.norm(P_pred - P_gt))
        err_z0 = float(np.linalg.norm(P_z0 - P_gt))

        # Scene bounds (include P_z0 so ray-to-floor mistake on elevated fires is visibly dramatic!)
        key_pts = np.vstack([C_w, P_gt, P_pred, P_z0])
        lo = key_pts.min(axis=0)
        hi = key_pts.max(axis=0)
        fx_grid = np.linspace(lo[0] - 1.5, hi[0] + 1.5, 8)
        fy_grid = np.linspace(lo[1] - 1.5, hi[1] + 1.5, 8)
        FX, FY = np.meshgrid(fx_grid, fy_grid)
        FZ = np.zeros_like(FX)
        ax.plot_surface(FX, FY, FZ, color="#ECEFF1", alpha=0.55, edgecolor="#B0BEC5", linewidth=0.35, shade=False)

        # Elevated support patch around GT
        if float(it["z_elev_gt_m"]) > 0.05:
            z_g = float(it["z_elev_gt_m"])
            px_g = np.array([P_gt[0] - 0.65, P_gt[0] + 0.65])
            py_g = np.array([P_gt[1] - 0.65, P_gt[1] + 0.65])
            PX, PY = np.meshgrid(px_g, py_g)
            PZ = np.full_like(PX, z_g)
            ax.plot_surface(PX, PY, PZ, color="#66BB6A", alpha=0.32, edgecolor="#2E7D32", linewidth=0.8, shade=False)

        # Camera + nadir drop-line
        ax.scatter([C_w[0]], [C_w[1]], [C_w[2]], color="#111111", marker="^", s=110, depthshade=False, zorder=10)
        ax.plot([C_w[0], C_w[0]], [C_w[1], C_w[1]], [0.0, C_w[2]], color="#455A64", linestyle=":", linewidth=1.1)

        # Viewing ray from camera through prediction to naive floor Z=0
        ax.plot([C_w[0], P_z0[0]], [C_w[1], P_z0[1]], [C_w[2], P_z0[2]], color="#FB8C00", linestyle="--", linewidth=1.4, alpha=0.85)

        # Vertical drop-lines from GT and prediction to floor
        ax.plot([P_gt[0], P_gt[0]], [P_gt[1], P_gt[1]], [0.0, P_gt[2]], color="#00ACC1", linestyle="--", linewidth=1.0, alpha=0.75)
        ax.plot([P_pred[0], P_pred[0]], [P_pred[1], P_pred[1]], [0.0, P_pred[2]], color="#E53935", linestyle="-", linewidth=1.0, alpha=0.75)

        # 3D Conformal 95% ellipsoid
        ax.plot_surface(ex, ey, ez, color="#EF5350", alpha=0.20, edgecolor="#C62828", linewidth=0.22, shade=False)

        # 3D points
        ax.scatter([P_gt[0]], [P_gt[1]], [P_gt[2]], color="#00BCD4", edgecolor="#004D40", marker="*", s=180, depthshade=False, zorder=12)
        ax.scatter([P_pred[0]], [P_pred[1]], [P_pred[2]], color="#E53935", edgecolor="white", marker="o", s=72, depthshade=False, zorder=11)
        ax.scatter([P_z0[0]], [P_z0[1]], [P_z0[2]], color="#FB8C00", marker="x", s=95, linewidths=2.2, depthshade=False, zorder=10)

        # Annotate heights near camera & target
        ax.text(C_w[0], C_w[1], C_w[2] + 0.18, f"CCTV\nh={C_w[2]:.2f}m", fontsize=7.5, ha="center", color="#263238", fontweight="bold")
        if err_z0 > 0.5:
            ax.text(P_z0[0], P_z0[1], 0.18, f"Z=0\nerr={err_z0:.2f}m", fontsize=7.3, ha="center", color="#E65100", fontweight="bold")

        _set_axes_equal_3d(ax, key_pts, pad_xy=1.2, z_max_min=max(3.2, C_w[2] + 0.6))
        ax.view_init(elev=22, azim=-58)
        ax.set_xlabel("X_w (m)", fontsize=8.5, labelpad=4)
        ax.set_ylabel("Y_w (m)", fontsize=8.5, labelpad=4)
        ax.set_zlabel("Z_w (m)", fontsize=8.5, labelpad=4)
        ax.tick_params(labelsize=7.2)

        hit_s = "HIT" if hit else "MISS"
        ax.set_title(
            f"{title} [{sid}]\n"
            f"Err 4L={err_4l:.3f}m vs Z=0={err_z0:.2f}m | z_elev={lres.z_elev_m:.2f}m (GT {it['z_elev_gt_m']:.2f}m) | "
            f"Conf95={hit_s} (vol={float(ell.volume_m3):.3f}m³)",
            fontsize=9.3,
            fontweight="bold",
            pad=6,
        )
        print(f"  [{idx}/4] {sid:22s} err4L={err_4l:.4f}m errZ0={err_z0:.4f}m hit={hit} vol={float(ell.volume_m3):.4f}m3 radii={np.round(radii, 3).tolist()}")

    legend_handles = [
        Line2D([0], [0], marker="^", color="w", label="Fixed CCTV camera C_w", markerfacecolor="#111111", markersize=9),
        Line2D([0], [0], marker="*", color="w", label="Ground Truth 3D (P_gt)", markerfacecolor="#00BCD4", markeredgecolor="#004D40", markersize=12),
        Line2D([0], [0], marker="o", color="w", label="FireGrounder-4L v2 (P_pred)", markerfacecolor="#E53935", markeredgecolor="white", markersize=8),
        Line2D([0], [0], marker="x", color="#FB8C00", linestyle="--", label="Naive Z=0 floor ray hit", markersize=8, markeredgewidth=2),
        Patch(facecolor="#EF5350", edgecolor="#C62828", alpha=0.28, label="Mondrian Conformal 95% ellipsoid"),
        Patch(facecolor="#66BB6A", edgecolor="#2E7D32", alpha=0.35, label="True elevated support plane"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=True, fontsize=8.8, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(
        "FireGrounder-4L v2 — 3D World-Space Localization & Conformal 95% Ellipsoids (Exact Demo Scenes)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.065, 1.0, 0.955])
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(OUT_PNG), dpi=220)
    plt.close(fig)
    print(f"SAVED 3D FIGURE: {OUT_PNG}")


if __name__ == "__main__":
    main()

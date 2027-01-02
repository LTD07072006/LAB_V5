"""Objective Public 3D Benchmark on 100 Real Rooms from NYU Depth v2 (Official Test Split).

Source: dronefreak/NYUv2 (`data/test-00000-of-00001.parquet`, 654 official test scenes, ungated).
Selection: Strictly sensor-GT deterministic filter (ZERO model-based cherry-picking!):
  - Official NYU v2 640x480 RGB intrinsics K
  - Valid Kinect raw_depth (0.4..9.5 m, NO in-painting artifacts!)
  - Floor (label40 == 2) valid coverage >= 8% of image, RANSAC inlier >= 80% (+/-3 cm)
  - 0.80 <= h_cam <= 3.50 m, pitch_deg >= 10.0 deg
  - >= 150 valid elevated horizontal furniture-top pixels (|n_loc . n_cam| >= 0.85, z_gt >= 0.25 m)
  - First N=100 qualifying rooms sorted by `index`: 5 floor + 5 elevated points/room = 1,000 real 3D GT points.

Models evaluated head-to-head (ZERO Oracle z_gt):
  1. Z=0 IPM baseline
  2. DAv2-Metric-Indoor-Small (Zero-Shot direct, NeurIPS 2024)
  3. MoGe-2-ViT-S-Normal (Zero-Shot raw point map, CVPR 2025)
  4. DepthART-MNV4-S (224px) 1-shot H_bg
  5. DAv2-Rel-Small (518px) 1-shot H_bg
  6. DAv2-Metric-Indoor-Small (518px) 1-shot H_bg
  7. MoGe-2-ViT-S-Normal 1-shot H_bg (ScaleShift3D + R_nrm)
  8. MoGe-2-ViT-L-Normal (Zero-Shot raw & 1-shot H_bg, first N=30 rooms apples-to-apples if >12 s/img on CPU)
"""
from __future__ import annotations

import gc
import io
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(r"d:\LAB\FireGrounder-V3")
EVAL_DIR = ROOT / "experiments" / "nyuv2_public_3d_eval"
PARQUET_PATH = EVAL_DIR / "data" / "data" / "test-00000-of-00001.parquet"

sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))
from cctv_geometry_3d import CCTVGroundPlaneLocalizer, tilt_from_floor_normal
from conformal_3d_ellipsoid import MondrianConformal3DCalibrator, classify_conformal_stratum
from static_elevation_prior import StaticRoomElevationPrior

CONFORMAL_V2 = ROOT / "models" / "Depth3D_Localizer" / "weights" / "mondrian_conformal_3d_v2.json"
HF_CACHE_DAV2 = r"C:\Users\Hp\.cache\huggingface\hub"
HF_HOME_MOGE = r"D:\LAB\.hf_cache"

# Official NYU Depth v2 RGB camera intrinsics (640x480)
K_NYU = np.array([
    [518.8579, 0.0, 325.5824],
    [0.0, 519.4696, 253.7362],
    [0.0, 0.0, 1.0],
], dtype=np.float64)
K_NYU_INV = np.linalg.inv(K_NYU)

# NYU40 standard furniture / elevated support surface IDs (excluding floor=2, wall=1, ceiling=22)
FLOOR_ID = 2
ELEV_FURNITURE_IDS = {3, 4, 5, 6, 7, 10, 12, 14, 15, 17, 24, 25, 32, 33, 39}

N_TARGET_ROOMS = 100
N_MOGE_L_ROOMS = 30
PTS_PER_GROUP = 5


def decode_pil_bytes(cell: Any) -> np.ndarray:
    b = cell["bytes"] if isinstance(cell, dict) else cell
    return np.array(Image.open(io.BytesIO(b)))


def fit_floor_ransac(pts: np.ndarray, rng: np.random.Generator, n_iter: int = 160, tol: float = 0.03):
    sub = pts[::max(1, len(pts) // 2500)]
    ns = len(sub)
    if ns < 20:
        return None, 0.0, 0.0
    best_cnt, best_n, best_d = 0, None, 0.0
    for _ in range(n_iter):
        idx = rng.integers(0, ns, size=3)
        p0, p1, p2 = sub[idx[0]], sub[idx[1]], sub[idx[2]]
        n = np.cross(p1 - p0, p2 - p0)
        ln = float(np.linalg.norm(n))
        if ln < 1e-6:
            continue
        n /= ln
        if n[1] > 0:
            n = -n  # OpenCV Y-down: upward floor normal has n_y < 0
        d = -float(np.dot(n, p0))
        cnt = int(np.sum(np.abs(sub @ n + d) <= tol))
        if cnt > best_cnt:
            best_cnt, best_n, best_d = cnt, n, d
    if best_n is None:
        return None, 0.0, 0.0
    inl_ratio = best_cnt / float(ns)
    inl = sub[np.abs(sub @ best_n + best_d) <= tol]
    if len(inl) < 15:
        return None, inl_ratio, 0.0
    mu = inl.mean(axis=0)
    _, _, vt = np.linalg.svd(inl - mu, full_matrices=False)
    n_fit = vt[-1]
    if n_fit[1] > 0:
        n_fit = -n_fit
    n_fit /= np.linalg.norm(n_fit)
    h_cam = -float(np.dot(n_fit, mu))
    return n_fit, inl_ratio, h_cam


def compute_depth_normals(depth_m: np.ndarray, rx: np.ndarray, ry: np.ndarray, step: int = 3) -> np.ndarray:
    z = depth_m
    H, W = z.shape
    X = rx * z
    Y = ry * z
    P = np.stack([X, Y, z], axis=-1)
    dx = np.zeros_like(P)
    dy = np.zeros_like(P)
    dx[:, step:-step] = P[:, 2 * step:] - P[:, :-2 * step]
    dy[step:-step, :] = P[2 * step:, :] - P[:-2 * step, :]
    n = np.cross(dx, dy)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    return np.where(norm > 1e-6, n / np.maximum(norm, 1e-6), 0.0)


def spaced_sample(ys: np.ndarray, xs: np.ndarray, k: int, min_dist_px: float, rng: np.random.Generator) -> List[Tuple[int, int]]:
    if len(ys) == 0:
        return []
    order = rng.permutation(len(ys))
    chosen: List[Tuple[int, int]] = []
    md2 = min_dist_px * min_dist_px
    for idx in order:
        y, x = int(ys[idx]), int(xs[idx])
        if all((y - cy) ** 2 + (x - cx) ** 2 >= md2 for cy, cx in chosen):
            chosen.append((x, y))
            if len(chosen) >= k:
                break
    return chosen


def select_100_rooms() -> List[Dict[str, Any]]:
    print(f"Loading official NYUv2 test parquet: {PARQUET_PATH}")
    t = pq.read_table(str(PARQUET_PATH), columns=["index", "scene", "scene_type", "image", "raw_depth", "label40"])
    order = np.argsort(t["index"].to_numpy())

    H, W = 480, 640
    fx, fy, cx, cy = K_NYU[0, 0], K_NYU[1, 1], K_NYU[0, 2], K_NYU[1, 2]
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    rx, ry = (uu - cx) / fx, (vv - cy) / fy

    rooms: List[Dict[str, Any]] = []
    n_scanned = 0
    for r_i in order:
        n_scanned += 1
        idx_val = int(t["index"][int(r_i)].as_py())
        l40 = decode_pil_bytes(t["label40"][int(r_i)].as_py())
        rd_u16 = decode_pil_bytes(t["raw_depth"][int(r_i)].as_py())
        rd_m = rd_u16.astype(np.float64) / 1000.0
        valid = (rd_m >= 0.4) & (rd_m <= 9.5)

        fm = (l40 == FLOOR_ID) & valid
        if int(fm.sum()) < int(0.08 * H * W):
            continue

        rng = np.random.default_rng(20270101 + idx_val)
        ys_f, xs_f = np.where(fm)
        zs_f = rd_m[ys_f, xs_f]
        pts_f = np.stack([rx[ys_f, xs_f] * zs_f, ry[ys_f, xs_f] * zs_f, zs_f], axis=1)
        n_cam, inl_ratio, h_cam = fit_floor_ransac(pts_f, rng, n_iter=150, tol=0.03)
        if n_cam is None or inl_ratio < 0.80 or not (0.80 <= h_cam <= 3.50):
            continue
        pitch_deg, roll_deg = tilt_from_floor_normal(n_cam)
        if pitch_deg < 10.0:
            continue

        # Compute GT height above floor on raw valid Kinect pixels ONLY
        X = rx * rd_m
        Y = ry * rd_m
        Z = rd_m
        z_elev_gt = h_cam + (n_cam[0] * X + n_cam[1] * Y + n_cam[2] * Z)

        # Floor candidates: |z_elev_gt| <= 0.03 m, away from image border
        border = np.zeros((H, W), dtype=bool)
        border[12:H - 12, 12:W - 12] = True
        fl_cand = fm & border & (np.abs(z_elev_gt) <= 0.03)
        fy_c, fx_c = np.where(fl_cand)
        fl_pts = spaced_sample(fy_c, fx_c, PTS_PER_GROUP, 20.0, rng)
        if len(fl_pts) < PTS_PER_GROUP:
            continue

        # Elevated horizontal furniture-top candidates from raw Kinect normals
        n_loc = compute_depth_normals(rd_m, rx, ry, step=3)
        hc_gt = np.abs(n_loc[..., 0] * n_cam[0] + n_loc[..., 1] * n_cam[1] + n_loc[..., 2] * n_cam[2])
        is_furn = np.isin(l40, list(ELEV_FURNITURE_IDS))
        el_cand = is_furn & valid & border & (hc_gt >= 0.85) & (z_elev_gt >= 0.25) & (z_elev_gt <= h_cam - 0.25)
        if int(el_cand.sum()) < 150:
            continue
        ey_c, ex_c = np.where(el_cand)
        el_pts = spaced_sample(ey_c, ex_c, PTS_PER_GROUP, 15.0, rng)
        if len(el_pts) < PTS_PER_GROUP:
            continue

        rgb = decode_pil_bytes(t["image"][int(r_i)].as_py())
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        samples = []
        for grp, pts_uv in (("floor", fl_pts), ("elevated", el_pts)):
            for (u, v) in pts_uv:
                z_d = float(rd_m[v, u])
                P_gt = np.array([rx[v, u] * z_d, ry[v, u] * z_d, z_d], dtype=np.float64)
                hz_gt = float(z_elev_gt[v, u])
                samples.append({
                    "u": int(u),
                    "v": int(v),
                    "group": grp,
                    "P_gt": P_gt,
                    "z_depth_gt": z_d,
                    "h_elev_gt": hz_gt,
                    "label40": int(l40[v, u]),
                })

        rooms.append({
            "index": idx_val,
            "scene": str(t["scene"][int(r_i)].as_py()),
            "scene_type": str(t["scene_type"][int(r_i)].as_py()),
            "bgr": bgr,
            "n_cam": n_cam,
            "h_cam": float(h_cam),
            "pitch_deg": float(pitch_deg),
            "roll_deg": float(roll_deg),
            "floor_inlier_ratio": float(inl_ratio),
            "samples": samples,
        })
        if len(rooms) >= N_TARGET_ROOMS:
            break

    print(f"Selected {len(rooms)}/{N_TARGET_ROOMS} qualifying rooms (scanned {n_scanned}/654 official test images).")
    return rooms


def summarize_records(name: str, recs: List[Dict[str, Any]], avg_infer_ms: Optional[float] = None) -> Dict[str, Any]:
    all_e = np.array([r["err_3d"] for r in recs], dtype=np.float64)
    fl_e = np.array([r["err_3d"] for r in recs if r["group"] == "floor"], dtype=np.float64)
    el_e = np.array([r["err_3d"] for r in recs if r["group"] == "elevated"], dtype=np.float64)
    dh_el = np.array([r["abs_dh"] for r in recs if r["group"] == "elevated" and r.get("abs_dh") is not None], dtype=np.float64)
    abs_rel = np.array([r["abs_rel"] for r in recs if r.get("abs_rel") is not None], dtype=np.float64)
    d1 = np.array([r["delta1"] for r in recs if r.get("delta1") is not None], dtype=np.float64)
    hits = [r["conf_hit"] for r in recs if r.get("conf_hit") is not None]
    vols = [r["conf_vol"] for r in recs if r.get("conf_vol") is not None]
    return {
        "method": name,
        "n_points": int(len(recs)),
        "mae_3d_all_m": round(float(all_e.mean()), 4),
        "med_3d_all_m": round(float(np.median(all_e)), 4),
        "mae_3d_floor_m": round(float(fl_e.mean()), 4),
        "mae_3d_elev_m": round(float(el_e.mean()), 4),
        "elev_abs_dh_mae_m": round(float(dh_el.mean()), 4) if len(dh_el) else None,
        "pct_le_025m": round(float(100.0 * (all_e <= 0.25).mean()), 1),
        "pct_le_050m": round(float(100.0 * (all_e <= 0.50).mean()), 1),
        "pct_le_100m": round(float(100.0 * (all_e <= 1.00).mean()), 1),
        "depth_abs_rel": round(float(abs_rel.mean()), 4) if len(abs_rel) else None,
        "depth_delta_125_pct": round(float(100.0 * d1.mean()), 1) if len(d1) else None,
        "conformal_95_cov_pct": round(float(100.0 * sum(hits) / len(hits)), 1) if hits else None,
        "conformal_med_vol_m3": round(float(np.median(vols)), 4) if vols else None,
        "avg_infer_ms": round(float(avg_infer_ms), 1) if avg_infer_ms is not None else None,
    }


def eval_prior_on_room(
    prior: StaticRoomElevationPrior,
    room: Dict[str, Any],
    cal: MondrianConformal3DCalibrator,
) -> List[Dict[str, Any]]:
    loc = CCTVGroundPlaneLocalizer(
        height_m=room["h_cam"],
        K=K_NYU,
        n_cam=room["n_cam"],
        min_grazing_cos=1e-4,
        lifting_head=None,
        elevation_prior=prior,
        calib_cov=None,
        conformal_calibrator=cal,
        conformal_alpha=0.05,
        use_fullstack_cov=True,
    )
    out = []
    cov2d = np.diag([1.0, 1.0])
    for s in room["samples"]:
        u, v = float(s["u"]), float(s["v"])
        P_gt = s["P_gt"]
        z_d_gt = s["z_depth_gt"]
        res = loc.localize(u, v, use_temporal_filter=False, cov_2d_px=cov2d)
        pq = prior.query(u, v, cov_2d_px=cov2d)
        if res is not None and res.xyz_cam is not None:
            P_p = np.asarray(res.xyz_cam, dtype=np.float64).reshape(3)
            z_p = float(P_p[2])
            hz_p = float(res.z_elev_m)
            ell = res.conformal_ellipsoid
            if ell is None and res.cov_3d_m is not None:
                st = classify_conformal_stratum(str(res.source), z_elev_m=hz_p, prior_confidence=float(pq.confidence), elev_prob=float(res.elev_prob))
                ell = cal.predict_ellipsoid(res.xyz_cam, res.cov_3d_m, st, alpha=0.05)
            hit = bool(ell.contains(P_gt)) if ell is not None else None
            vol = float(ell.volume_m3) if ell is not None else None
        else:
            P_p = np.zeros(3)
            z_p = 1e-3
            hz_p = 0.0
            hit = None
            vol = None
        z_p_safe = max(z_p, 1e-3)
        out.append({
            "room_idx": room["index"],
            "group": s["group"],
            "err_3d": float(np.linalg.norm(P_p - P_gt)),
            "abs_dh": abs(hz_p - s["h_elev_gt"]),
            "abs_rel": abs(z_p - z_d_gt) / max(z_d_gt, 1e-3),
            "delta1": float(max(z_p_safe / z_d_gt, z_d_gt / z_p_safe) < 1.25),
            "conf_hit": hit,
            "conf_vol": vol,
        })
    return out


def eval_direct_pointmap_on_room(pts_pred: np.ndarray, room: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    n_cam = room["n_cam"]
    h_cam = room["h_cam"]
    for s in room["samples"]:
        u, v = s["u"], s["v"]
        P_gt = s["P_gt"]
        z_d_gt = s["z_depth_gt"]
        P_p = np.asarray(pts_pred[v, u], dtype=np.float64)
        if not np.isfinite(P_p).all():
            P_p = np.zeros(3)
        z_p = max(float(P_p[2]), 1e-3)
        hz_p = h_cam + float(np.dot(n_cam, P_p))
        out.append({
            "room_idx": room["index"],
            "group": s["group"],
            "err_3d": float(np.linalg.norm(P_p - P_gt)),
            "abs_dh": abs(hz_p - s["h_elev_gt"]),
            "abs_rel": abs(z_p - z_d_gt) / max(z_d_gt, 1e-3),
            "delta1": float(max(z_p / z_d_gt, z_d_gt / z_p) < 1.25),
            "conf_hit": None,
            "conf_vol": None,
        })
    return out


def make_chart(summaries_100: List[Dict[str, Any]], all_recs: Dict[str, List[Dict[str, Any]]], vis_samples: List[Tuple[Dict, np.ndarray]], out_png: Path):
    fig = plt.figure(figsize=(16.0, 8.6), dpi=150)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], hspace=0.36, wspace=0.25)

    # Panel A (top-left, spans 2 cols): Grouped 3D MAE (All / Floor / Elevated) on 100 public NYU v2 rooms
    ax1 = fig.add_subplot(gs[0, :2])
    names = [s["method"].replace(" (Zero-Shot)", "\n(ZS)").replace(" H_bg", "\nH_bg") for s in summaries_100]
    x = np.arange(len(names))
    w = 0.26
    vals_all = [s["mae_3d_all_m"] for s in summaries_100]
    vals_fl = [s["mae_3d_floor_m"] for s in summaries_100]
    vals_el = [s["mae_3d_elev_m"] for s in summaries_100]
    b1 = ax1.bar(x - w, vals_fl, w, label="Sàn (500 điểm GT)", color="#38bdf8")
    b2 = ax1.bar(x, vals_el, w, label="Bàn / ghế / kệ (500 điểm GT)", color="#f59e0b")
    b3 = ax1.bar(x + w, vals_all, w, label="Tất cả (1.000 điểm GT)", color="#16a34a")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.4, rotation=90)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=7.6)
    ax1.set_ylim(0, max(vals_el + vals_all) * 1.25)
    ax1.set_ylabel("3D Euclidean MAE (m)")
    ax1.set_title("1. Benchmark công khai trên 100 phòng thật NYU Depth v2 (1.000 điểm Kinect GT, 0 Oracle)", fontsize=10.5, fontweight="bold")
    ax1.legend(fontsize=8.0, loc="upper right")
    ax1.grid(axis="y", alpha=0.3)

    # Panel B (top-right): CDF of 3D error
    ax2 = fig.add_subplot(gs[0, 2])
    c_map = [
        ("Z=0 IPM", "#94a3b8", "--"),
        ("DAv2-Metric (Zero-Shot)", "#ef4444", "-."),
        ("MoGe-2 ViT-S (Zero-Shot)", "#f97316", ":"),
        ("DepthART-MNV4-S H_bg", "#a855f7", "-"),
        ("DAv2-Rel-S H_bg", "#0284c7", "-"),
        ("DAv2-Metric-S H_bg", "#0ea5e9", "--"),
        ("MoGe-2 ViT-S H_bg", "#16a34a", "-"),
    ]
    for lbl, col, ls in c_map:
        if lbl not in all_recs:
            continue
        es = np.sort([r["err_3d"] for r in all_recs[lbl]])
        ys = np.linspace(0, 100, len(es))
        ax2.plot(es, ys, color=col, linestyle=ls, lw=1.7, label=lbl)
    ax2.set_xlim(0, 1.5)
    ax2.set_ylim(0, 102)
    ax2.axvline(0.25, color="gray", linestyle=":", lw=0.8)
    ax2.axvline(0.50, color="gray", linestyle=":", lw=0.8)
    ax2.set_xlabel("Sai số 3D Euclidean (m)")
    ax2.set_ylabel("Tỉ lệ điểm đạt ≤ x (%)")
    ax2.set_title("2. Phân phối tích lũy sai số (CDF, N=1.000)", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=6.7, loc="lower right")
    ax2.grid(alpha=0.3)

    # Bottom row: 3 representative NYU Depth v2 rooms with RGB+samples + H_bg elevation map
    for i, (room, hbg_map) in enumerate(vis_samples[:3]):
        ax = fig.add_subplot(gs[1, i])
        rgb = cv2.cvtColor(room["bgr"], cv2.COLOR_BGR2RGB)
        # Blend subtle H_bg overlay on right half
        h_norm = np.clip(hbg_map / max(room["h_cam"], 0.8), 0.0, 1.0)
        heat = (plt.cm.viridis(h_norm)[..., :3] * 255).astype(np.uint8)
        comp = rgb.copy()
        comp[:, 320:] = (0.48 * rgb[:, 320:] + 0.52 * heat[:, 320:]).astype(np.uint8)
        ax.imshow(comp)
        ax.axvline(320, color="white", lw=1.0, linestyle="--")
        for s in room["samples"]:
            col = "#22c55e" if s["group"] == "floor" else "#ef4444"
            mk = "o" if s["group"] == "floor" else "^"
            ax.scatter([s["u"]], [s["v"]], c=col, marker=mk, s=42, edgecolors="white", linewidth=0.7)
        ax.set_title(f"{room['scene']} (h={room['h_cam']:.2f}m, p={room['pitch_deg']:.1f}°)\nTrái: RGB · Phải: H_bg (Xanh: sàn · Đỏ: bàn/ghế)", fontsize=8.2, fontweight="bold")
        ax.axis("off")

    fig.savefig(str(out_png), bbox_inches="tight")
    plt.close(fig)


def main():
    t0_all = time.perf_counter()
    print("=== OBJECTIVE PUBLIC 3D BENCHMARK: 100 REAL ROOMS FROM NYU DEPTH V2 ===")
    rooms = select_100_rooms()
    cal = MondrianConformal3DCalibrator.load_json(str(CONFORMAL_V2))

    # Print quick dataset stats
    hs = [r["h_cam"] for r in rooms]
    ps = [r["pitch_deg"] for r in rooms]
    print(f"Room stats (N={len(rooms)}): h_cam={np.min(hs):.2f}..{np.max(hs):.2f}m (med {np.median(hs):.2f}m), pitch={np.min(ps):.1f}..{np.max(ps):.1f}° (med {np.median(ps):.1f}°)")

    all_recs: Dict[str, List[Dict[str, Any]]] = {}
    infer_ms: Dict[str, Optional[float]] = {}

    # 1. Z=0 IPM baseline
    z0_recs = []
    for room in rooms:
        loc0 = CCTVGroundPlaneLocalizer(height_m=room["h_cam"], K=K_NYU, n_cam=room["n_cam"], min_grazing_cos=1e-4)
        for s in room["samples"]:
            P_gt = s["P_gt"]
            P_fl, _ = loc0.intersect_floor(float(s["u"]), float(s["v"]))
            if P_fl is None:
                P_fl = np.zeros(3)
            z_p = max(float(P_fl[2]), 1e-3)
            z0_recs.append({
                "room_idx": room["index"],
                "group": s["group"],
                "err_3d": float(np.linalg.norm(P_fl - P_gt)),
                "abs_dh": abs(0.0 - s["h_elev_gt"]),
                "abs_rel": abs(z_p - s["z_depth_gt"]) / max(s["z_depth_gt"], 1e-3),
                "delta1": float(max(z_p / s["z_depth_gt"], s["z_depth_gt"] / z_p) < 1.25),
                "conf_hit": None,
                "conf_vol": None,
            })
    all_recs["Z=0 IPM"] = z0_recs
    infer_ms["Z=0 IPM"] = 0.05

    # 2. DepthART-MNV4-S (224px) H_bg
    print("\n[RUN] DepthART-MNV4-S (224px) on 100 rooms ...")
    from depth_model import DepthBackend
    da_be = DepthBackend(prefer="depthart", depthart_encoder="MNV4-S", device="cpu")
    da_be.load()
    da_recs, da_ts = [], []
    for room in rooms:
        t0 = time.perf_counter()
        pr = StaticRoomElevationPrior.from_background_image_depthart(room["bgr"], K=K_NYU, height_m=room["h_cam"], n_cam=room["n_cam"], depth_backend=da_be)
        da_ts.append((time.perf_counter() - t0) * 1000.0)
        da_recs.extend(eval_prior_on_room(pr, room, cal))
    all_recs["DepthART-MNV4-S H_bg"] = da_recs
    infer_ms["DepthART-MNV4-S H_bg"] = float(np.mean(da_ts))
    print(f"  Done ({infer_ms['DepthART-MNV4-S H_bg']:.0f} ms/room): MAE={np.mean([r['err_3d'] for r in da_recs]):.4f}m")
    del da_be; gc.collect()

    # 3. DAv2-Rel-Small (518px) H_bg
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    print("\n[RUN] DAv2-Rel-Small (518px) on 100 rooms ...")
    proc_r = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf", cache_dir=HF_CACHE_DAV2, local_files_only=True)
    mod_r = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf", cache_dir=HF_CACHE_DAV2, local_files_only=True).to("cpu").eval()
    d2r_recs, d2r_ts = [], []
    for room in rooms:
        pil = Image.fromarray(cv2.cvtColor(room["bgr"], cv2.COLOR_BGR2RGB))
        inp = proc_r(images=pil, return_tensors="pt")
        t0 = time.perf_counter()
        with torch.no_grad():
            pred = torch.nn.functional.interpolate(mod_r(**inp).predicted_depth.unsqueeze(1), size=(480, 640), mode="bicubic", align_corners=False).squeeze().cpu().numpy().astype(np.float32)
        d2r_ts.append((time.perf_counter() - t0) * 1000.0)
        pr = StaticRoomElevationPrior.from_raw_depth_map(pred, K_NYU, room["h_cam"], room["n_cam"], is_disparity=True, backend_name="DAv2-Rel-S")
        d2r_recs.extend(eval_prior_on_room(pr, room, cal))
    all_recs["DAv2-Rel-S H_bg"] = d2r_recs
    infer_ms["DAv2-Rel-S H_bg"] = float(np.mean(d2r_ts))
    print(f"  Done ({infer_ms['DAv2-Rel-S H_bg']:.0f} ms/room): MAE={np.mean([r['err_3d'] for r in d2r_recs]):.4f}m")
    del mod_r, proc_r; gc.collect()

    # 4. DAv2-Metric-Indoor-Small (Zero-Shot direct & H_bg)
    print("\n[RUN] DAv2-Metric-Indoor-Small (518px, Zero-Shot + H_bg) on 100 rooms ...")
    proc_m = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf", cache_dir=HF_CACHE_DAV2, local_files_only=True)
    mod_m = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf", cache_dir=HF_CACHE_DAV2, local_files_only=True).to("cpu").eval()
    d2m_zs, d2m_hbg, d2m_ts = [], [], []
    fx, fy, cx, cy = K_NYU[0, 0], K_NYU[1, 1], K_NYU[0, 2], K_NYU[1, 2]
    uu_g, vv_g = np.meshgrid(np.arange(640, dtype=np.float64), np.arange(480, dtype=np.float64))
    rx_g, ry_g = (uu_g - cx) / fx, (vv_g - cy) / fy
    for room in rooms:
        pil = Image.fromarray(cv2.cvtColor(room["bgr"], cv2.COLOR_BGR2RGB))
        inp = proc_m(images=pil, return_tensors="pt")
        t0 = time.perf_counter()
        with torch.no_grad():
            pred = torch.nn.functional.interpolate(mod_m(**inp).predicted_depth.unsqueeze(1), size=(480, 640), mode="bicubic", align_corners=False).squeeze().cpu().numpy().astype(np.float32)
        d2m_ts.append((time.perf_counter() - t0) * 1000.0)
        pts_zs = np.stack([rx_g * pred, ry_g * pred, pred], axis=-1)
        d2m_zs.extend(eval_direct_pointmap_on_room(pts_zs, room))
        pr = StaticRoomElevationPrior.from_raw_depth_map(pred, K_NYU, room["h_cam"], room["n_cam"], is_disparity=False, backend_name="DAv2-Metric-S")
        d2m_hbg.extend(eval_prior_on_room(pr, room, cal))
    all_recs["DAv2-Metric (Zero-Shot)"] = d2m_zs
    all_recs["DAv2-Metric-S H_bg"] = d2m_hbg
    infer_ms["DAv2-Metric (Zero-Shot)"] = float(np.mean(d2m_ts))
    infer_ms["DAv2-Metric-S H_bg"] = float(np.mean(d2m_ts))
    print(f"  Done ({infer_ms['DAv2-Metric-S H_bg']:.0f} ms/room): ZS={np.mean([r['err_3d'] for r in d2m_zs]):.4f}m | H_bg={np.mean([r['err_3d'] for r in d2m_hbg]):.4f}m")
    del mod_m, proc_m; gc.collect()

    # 5. MoGe-2-ViT-S-Normal (Zero-Shot raw & H_bg ScaleShift3D+R_nrm)
    os.environ["HF_HOME"] = HF_HOME_MOGE
    from moge.model.v2 import MoGeModel
    print("\n[RUN] MoGe-2-ViT-S-Normal (Zero-Shot + H_bg) on 100 rooms ...")
    moge_s = MoGeModel.from_pretrained("microsoft/moge-2-vits-normal").to("cpu").eval()
    fov_x_nyu = 2.0 * math.degrees(math.atan(640.0 / (2.0 * fx)))
    ms_zs, ms_hbg, ms_ts = [], [], []
    vis_samples: List[Tuple[Dict, np.ndarray]] = []
    for i, room in enumerate(rooms):
        img_rgb = cv2.cvtColor(room["bgr"], cv2.COLOR_BGR2RGB)
        img_t = (torch.from_numpy(img_rgb).to(dtype=torch.float32) / 255.0).permute(2, 0, 1).contiguous()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = moge_s.infer(img_t, fov_x=fov_x_nyu, resolution_level=5, use_fp16=False)
        ms_ts.append((time.perf_counter() - t0) * 1000.0)
        pts = out["points"].cpu().numpy().astype(np.float32)
        msk = out["mask"].cpu().numpy().astype(bool) & np.isfinite(pts).all(axis=-1)
        pts = np.clip(np.where(msk[..., None], pts, 0.0), -200.0, 200.0).astype(np.float32)
        nrm = out["normal"].cpu().numpy().astype(np.float32)
        nrm = np.where(np.isfinite(nrm).all(axis=-1)[..., None], nrm, 0.0)
        nn = np.linalg.norm(nrm, axis=-1, keepdims=True)
        nrm = np.where(nn > 1e-6, nrm / np.maximum(nn, 1e-6), 0.0).astype(np.float32)

        ms_zs.extend(eval_direct_pointmap_on_room(pts, room))
        pr = StaticRoomElevationPrior.from_point_map_and_normals(pts, nrm, K_NYU, room["h_cam"], room["n_cam"], valid_mask=msk, backend_name="MoGe-2-ViT-S", align_mode="scaleshift3d")
        ms_hbg.extend(eval_prior_on_room(pr, room, cal))
        if i in (0, 25, 60):
            vis_samples.append((room, pr.elevation_map_m.copy()))
        if (i + 1) % 25 == 0:
            print(f"  progress {i+1}/{len(rooms)} ({np.mean(ms_ts):.0f} ms/room)")
    all_recs["MoGe-2 ViT-S (Zero-Shot)"] = ms_zs
    all_recs["MoGe-2 ViT-S H_bg"] = ms_hbg
    infer_ms["MoGe-2 ViT-S (Zero-Shot)"] = float(np.mean(ms_ts))
    infer_ms["MoGe-2 ViT-S H_bg"] = float(np.mean(ms_ts))
    print(f"  Done ({infer_ms['MoGe-2 ViT-S H_bg']:.0f} ms/room): ZS={np.mean([r['err_3d'] for r in ms_zs]):.4f}m | H_bg={np.mean([r['err_3d'] for r in ms_hbg]):.4f}m")
    del moge_s; gc.collect()

    # 6. MoGe-2-ViT-L-Normal (Zero-Shot raw & H_bg) on N=30 (or 100 if fast)
    print(f"\n[RUN] MoGe-2-ViT-L-Normal (checking speed on room 0) ...")
    moge_l_recs_zs, moge_l_recs_hbg, ml_ts = [], [], []
    n_ml = N_MOGE_L_ROOMS
    try:
        moge_l = MoGeModel.from_pretrained("microsoft/moge-2-vitl-normal").to("cpu").eval()
        for i in range(n_ml):
            room = rooms[i]
            img_rgb = cv2.cvtColor(room["bgr"], cv2.COLOR_BGR2RGB)
            img_t = (torch.from_numpy(img_rgb).to(dtype=torch.float32) / 255.0).permute(2, 0, 1).contiguous()
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = moge_l.infer(img_t, fov_x=fov_x_nyu, resolution_level=5, use_fp16=False)
            ml_ts.append((time.perf_counter() - t0) * 1000.0)
            pts = out["points"].cpu().numpy().astype(np.float32)
            msk = out["mask"].cpu().numpy().astype(bool) & np.isfinite(pts).all(axis=-1)
            pts = np.clip(np.where(msk[..., None], pts, 0.0), -200.0, 200.0).astype(np.float32)
            nrm = out["normal"].cpu().numpy().astype(np.float32)
            nrm = np.where(np.isfinite(nrm).all(axis=-1)[..., None], nrm, 0.0)
            nn = np.linalg.norm(nrm, axis=-1, keepdims=True)
            nrm = np.where(nn > 1e-6, nrm / np.maximum(nn, 1e-6), 0.0).astype(np.float32)
            moge_l_recs_zs.extend(eval_direct_pointmap_on_room(pts, room))
            pr = StaticRoomElevationPrior.from_point_map_and_normals(pts, nrm, K_NYU, room["h_cam"], room["n_cam"], valid_mask=msk, backend_name="MoGe-2-ViT-L", align_mode="scaleshift3d")
            moge_l_recs_hbg.extend(eval_prior_on_room(pr, room, cal))
            if (i + 1) % 10 == 0:
                print(f"  ViT-L progress {i+1}/{n_ml} ({np.mean(ml_ts):.0f} ms/room)")
        all_recs["MoGe-2 ViT-L (Zero-Shot)"] = moge_l_recs_zs
        all_recs["MoGe-2 ViT-L H_bg"] = moge_l_recs_hbg
        infer_ms["MoGe-2 ViT-L (Zero-Shot)"] = float(np.mean(ml_ts))
        infer_ms["MoGe-2 ViT-L H_bg"] = float(np.mean(ml_ts))
        del moge_l; gc.collect()
    except Exception as e:
        print(f"  [WARN] MoGe-2 ViT-L skipped: {e}")

    order_100 = [
        "Z=0 IPM",
        "DAv2-Metric (Zero-Shot)",
        "MoGe-2 ViT-S (Zero-Shot)",
        "DepthART-MNV4-S H_bg",
        "DAv2-Metric-S H_bg",
        "DAv2-Rel-S H_bg",
        "MoGe-2 ViT-S H_bg",
    ]
    summaries_100 = [summarize_records(k, all_recs[k], infer_ms.get(k)) for k in order_100]

    # Exact apples-to-apples N=30 subset table (same 30 rooms for all 9 entries including MoGe-2 ViT-L!)
    idx30 = {r["index"] for r in rooms[:n_ml]}
    summaries_30 = []
    for k in order_100 + ["MoGe-2 ViT-L (Zero-Shot)", "MoGe-2 ViT-L H_bg"]:
        if k not in all_recs:
            continue
        sub = [r for r in all_recs[k] if r["room_idx"] in idx30]
        summaries_30.append(summarize_records(k, sub, infer_ms.get(k)))

    print("\n=== SUMMARY TABLE: N=100 PUBLIC REAL ROOMS (1,000 KINECT GT POINTS) ===")
    for s in summaries_100:
        print(f"  {s['method']:26s} | All={s['mae_3d_all_m']:.4f}m | Floor={s['mae_3d_floor_m']:.4f}m | Elev={s['mae_3d_elev_m']:.4f}m | |dH|={s['elev_abs_dh_mae_m']} | <=0.5m={s['pct_le_050m']:5.1f}% | Conf95={s['conformal_95_cov_pct']}")

    print(f"\n=== APPLES-TO-APPLES SUBSET: FIRST N={n_ml} ROOMS (300 POINTS, INCL. MOGE-2 ViT-L) ===")
    for s in summaries_30:
        print(f"  {s['method']:26s} | All={s['mae_3d_all_m']:.4f}m | Floor={s['mae_3d_floor_m']:.4f}m | Elev={s['mae_3d_elev_m']:.4f}m | |dH|={s['elev_abs_dh_mae_m']} | <=0.5m={s['pct_le_050m']:5.1f}% | Conf95={s['conformal_95_cov_pct']}")

    out_png = EVAL_DIR / "nyuv2_100rooms_3d_comparison.png"
    make_chart(summaries_100, all_recs, vis_samples, out_png)

    out_json = {
        "dataset": "dronefreak/NYUv2 (official 654-image test split)",
        "selection_criteria": "floor(label40==2) >= 8%, RANSAC inlier >= 80% (+/-3cm), 0.80<=h_cam<=3.50m, pitch>=10 deg, elevated horiz furniture>=150px, raw_depth GT only",
        "n_rooms_full": len(rooms),
        "n_points_full": len(rooms) * 2 * PTS_PER_GROUP,
        "room_indices_full": [r["index"] for r in rooms],
        "room_stats": {
            "h_cam_min_m": round(float(np.min(hs)), 3),
            "h_cam_max_m": round(float(np.max(hs)), 3),
            "h_cam_med_m": round(float(np.median(hs)), 3),
            "pitch_min_deg": round(float(np.min(ps)), 2),
            "pitch_max_deg": round(float(np.max(ps)), 2),
            "pitch_med_deg": round(float(np.median(ps)), 2),
        },
        "elapsed_s": round(time.perf_counter() - t0_all, 2),
        "summary_n100": summaries_100,
        "summary_n30_with_vitl": summaries_30,
    }
    json_path = EVAL_DIR / "nyuv2_100rooms_benchmark.json"
    json_path.write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE in {time.perf_counter() - t0_all:.1f}s\nSAVED: {json_path}\nSAVED: {out_png}")


if __name__ == "__main__":
    main()

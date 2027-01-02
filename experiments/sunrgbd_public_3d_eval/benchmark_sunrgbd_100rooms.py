"""Objective Multi-Sensor Public 3D Benchmark on 100 Real Rooms from SUN RGB-D (Official Test Split).

Source: dronefreak/SUN-RGBD (`data/test-0000{1,2,3}-of-00004.parquet`, ungated, 1.14 GB total).
Stratified Selection (Strictly sensor-GT deterministic filter — ZERO model-based cherry-picking!):
  - 4 real RGB-D sensors: `kv1` (strictly `source == "b3dodata"` -> 0% overlap with NYUv2!),
    `kv2`, `realsense`, `xtion` -> 25 qualifying rooms per sensor = 100 rooms total.
  - Per-frame official `K` (intrinsics) and `(H, W)`.
  - Official 16-bit SUN RGB-D depth un-bitshift: `((d >> 3) | (d << 13)).astype(uint16) / 1000.0` (raw `depth/`, NO in-painting).
  - Floor (`semantic37 == 2`) valid coverage >= 8% of image (`0.4 <= d <= 9.5 m`), RANSAC inlier >= 80% (+/-3 cm),
    cross-checked against `extrinsics` gravity normal `-R[1, :]` (`angle <= 5.0 deg`).
  - `0.80 <= h_cam <= 3.50 m`, `pitch_deg >= 10.0 deg`.
  - >= 150 valid elevated horizontal furniture-top pixels (`|n_loc . n_cam| >= 0.85`, `0.25 <= z_elev_gt <= h_cam - 0.25`).
  - 5 floor + 5 elevated points/room = 1,000 real 3D GT points (250 per sensor).

Models evaluated head-to-head (ZERO Oracle z_gt, exact NYUv2 metric parity + per-sensor breakdown):
  1. Z=0 IPM baseline
  2. DAv2-Metric-Indoor-Small (Zero-Shot direct, NeurIPS 2024)
  3. MoGe-2-ViT-S-Normal (Zero-Shot raw point map, CVPR 2025)
  4. DepthART-MNV4-S (224px) 1-shot H_bg
  5. DAv2-Metric-Indoor-Small (518px) 1-shot H_bg
  6. DAv2-Rel-Small (518px) 1-shot H_bg
  7. MoGe-2-ViT-S-Normal 1-shot H_bg (ScaleShift3D + R_nrm + Z_proj)
"""
from __future__ import annotations

import argparse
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
EVAL_DIR = ROOT / "experiments" / "sunrgbd_public_3d_eval"
DATA_DIR = EVAL_DIR / "data" / "data"
CACHE_DIR = EVAL_DIR / "cache_100rooms"
CKPT_DIR = EVAL_DIR / "checkpoints"

sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))
from cctv_geometry_3d import CCTVGroundPlaneLocalizer, tilt_from_floor_normal
from conformal_3d_ellipsoid import MondrianConformal3DCalibrator, classify_conformal_stratum
from static_elevation_prior import StaticRoomElevationPrior

CONFORMAL_V2 = ROOT / "models" / "Depth3D_Localizer" / "weights" / "mondrian_conformal_3d_v2.json"
HF_CACHE_DAV2 = r"C:\Users\Hp\.cache\huggingface\hub"
HF_HOME_MOGE = r"D:\LAB\.hf_cache"

# SUN RGB-D semantic37 class IDs (identical to NYU40 classes 1..37)
FLOOR_ID = 2
ELEV_FURNITURE_IDS = {3, 4, 5, 6, 7, 10, 12, 14, 15, 17, 24, 25, 32, 33}

SENSORS = ["kv1", "kv2", "realsense", "xtion"]
TARGET_PER_SENSOR = 25
PTS_PER_GROUP = 5

SHARD_FILES = [
    "test-00001-of-00004.parquet",
    "test-00002-of-00004.parquet",
    "test-00003-of-00004.parquet",
]


def decode_pil_bytes(cell: Any) -> np.ndarray:
    b = cell["bytes"] if isinstance(cell, dict) else cell
    return np.array(Image.open(io.BytesIO(b)))


def decode_sunrgbd_depth_m(d_raw: np.ndarray) -> np.ndarray:
    """Official SUN RGB-D 16-bit bit-shift decoding -> metric depth in meters."""
    d_u16 = np.asarray(d_raw, dtype=np.uint16)
    d_unshifted = np.bitwise_or(np.right_shift(d_u16, 3), np.left_shift(d_u16, 13))
    return d_unshifted.astype(np.float64) / 1000.0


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


def prepare_and_cache_100_rooms(force: bool = False) -> List[Dict[str, Any]]:
    manifest_path = CACHE_DIR / "manifest.json"
    if manifest_path.exists() and not force:
        print(f"Loading cached 100 stratified SUN RGB-D rooms from {CACHE_DIR}")
        return load_cached_rooms()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    rooms_by_sensor: Dict[str, List[Dict[str, Any]]] = {s: [] for s in SENSORS}
    stats: Dict[str, Dict[str, int]] = {
        s: {"scanned": 0, "floor_cov": 0, "ransac": 0, "extrinsics_ang": 0, "pitch": 0, "fl_pts": 0, "el_cand": 0, "el_pts": 0, "accepted": 0}
        for s in SENSORS
    }

    for shard_name in SHARD_FILES:
        shard_path = DATA_DIR / shard_name
        if not shard_path.exists():
            raise FileNotFoundError(f"Missing parquet shard: {shard_path}")
        print(f"\nScanning shard: {shard_name} ...")
        # First read lightweight metadata columns to sort deterministically by path
        meta_tbl = pq.read_table(str(shard_path), columns=["sensor", "source", "scene", "path", "intrinsics", "extrinsics"])
        sensors_col = meta_tbl["sensor"].to_pylist()
        sources_col = meta_tbl["source"].to_pylist()
        paths_col = meta_tbl["path"].to_pylist()

        # Find candidate row indices in this shard for sensors that still need rooms
        cand_rows = []
        for i, (sens, src, pth) in enumerate(zip(sensors_col, sources_col, paths_col)):
            if sens not in rooms_by_sensor:
                continue
            if len(rooms_by_sensor[sens]) >= TARGET_PER_SENSOR:
                continue
            # Strictly exclude NYUdata from kv1 to guarantee 0% overlap with NYUv2 benchmark!
            if sens == "kv1" and src != "b3dodata":
                continue
            cand_rows.append((pth, i, sens, src))

        cand_rows.sort(key=lambda x: x[0])
        if not cand_rows:
            print(f"  No needed sensors in {shard_name}, skipping.")
            continue

        print(f"  Candidate rows in {shard_name}: {len(cand_rows)}")
        # Load image/depth/semantic37 columns for this shard
        img_tbl = pq.read_table(str(shard_path), columns=["image", "depth", "semantic37"])
        scenes_col = meta_tbl["scene"].to_pylist()
        intr_col = meta_tbl["intrinsics"].to_pylist()
        extr_col = meta_tbl["extrinsics"].to_pylist()

        for (pth, row_i, sens, src) in cand_rows:
            if len(rooms_by_sensor[sens]) >= TARGET_PER_SENSOR:
                continue
            st = stats[sens]
            st["scanned"] += 1

            s37 = decode_pil_bytes(img_tbl["semantic37"][row_i].as_py())
            d_raw = decode_pil_bytes(img_tbl["depth"][row_i].as_py())
            if s37.shape[:2] != d_raw.shape[:2]:
                continue
            H, W = d_raw.shape[:2]
            rd_m = decode_sunrgbd_depth_m(d_raw)
            valid = (rd_m >= 0.4) & (rd_m <= 9.5)

            fm = (s37 == FLOOR_ID) & valid
            if int(fm.sum()) < int(0.08 * H * W):
                st["floor_cov"] += 1
                continue

            K = np.asarray(intr_col[row_i], dtype=np.float64).reshape(3, 3)
            E = np.asarray(extr_col[row_i], dtype=np.float64).reshape(3, 4)
            R_ext = E[:, :3]
            fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
            if fx <= 10.0 or fy <= 10.0:
                continue

            uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
            rx, ry = (uu - cx) / fx, (vv - cy) / fy

            # Deterministic seed per scene path
            seed = 20270102 + (abs(hash(pth)) % (2**31 - 1000))
            # Use stable CRC32 instead of Python hash() (hash is salted across runs!)
            import zlib
            seed = 20270102 + (zlib.crc32(pth.encode("utf-8")) & 0x7FFFFFFF)
            rng = np.random.default_rng(seed)

            ys_f, xs_f = np.where(fm)
            zs_f = rd_m[ys_f, xs_f]
            pts_f = np.stack([rx[ys_f, xs_f] * zs_f, ry[ys_f, xs_f] * zs_f, zs_f], axis=1)
            n_cam, inl_ratio, h_cam = fit_floor_ransac(pts_f, rng, n_iter=150, tol=0.03)
            if n_cam is None or inl_ratio < 0.80 or not (0.80 <= h_cam <= 3.50):
                st["ransac"] += 1
                continue

            # Cross-check RANSAC normal against official extrinsics gravity normal (-R[1, :])
            n_ext = -R_ext[1, :].astype(np.float64)
            n_ext_norm = float(np.linalg.norm(n_ext))
            if n_ext_norm < 1e-6:
                st["extrinsics_ang"] += 1
                continue
            n_ext /= n_ext_norm
            ext_ang_deg = float(math.degrees(math.acos(np.clip(float(np.dot(n_cam, n_ext)), -1.0, 1.0))))
            if ext_ang_deg > 5.0:
                st["extrinsics_ang"] += 1
                continue

            pitch_deg, roll_deg = tilt_from_floor_normal(n_cam)
            if pitch_deg < 10.0:
                st["pitch"] += 1
                continue

            # GT height above floor on raw valid depth pixels ONLY
            X = rx * rd_m
            Y = ry * rd_m
            Z = rd_m
            z_elev_gt = h_cam + (n_cam[0] * X + n_cam[1] * Y + n_cam[2] * Z)

            border = np.zeros((H, W), dtype=bool)
            border[12:H - 12, 12:W - 12] = True
            fl_cand = fm & border & (np.abs(z_elev_gt) <= 0.03)
            fy_c, fx_c = np.where(fl_cand)
            fl_pts = spaced_sample(fy_c, fx_c, PTS_PER_GROUP, 20.0, rng)
            if len(fl_pts) < PTS_PER_GROUP:
                st["fl_pts"] += 1
                continue

            n_loc = compute_depth_normals(rd_m, rx, ry, step=3)
            hc_gt = np.abs(n_loc[..., 0] * n_cam[0] + n_loc[..., 1] * n_cam[1] + n_loc[..., 2] * n_cam[2])
            is_furn = np.isin(s37, list(ELEV_FURNITURE_IDS))
            el_cand = is_furn & valid & border & (hc_gt >= 0.85) & (z_elev_gt >= 0.25) & (z_elev_gt <= h_cam - 0.25)
            if int(el_cand.sum()) < 150:
                st["el_cand"] += 1
                continue
            ey_c, ex_c = np.where(el_cand)
            el_pts = spaced_sample(ey_c, ex_c, PTS_PER_GROUP, 15.0, rng)
            if len(el_pts) < PTS_PER_GROUP:
                st["el_pts"] += 1
                continue

            rgb = decode_pil_bytes(img_tbl["image"][row_i].as_py())
            if rgb.shape[:2] != (H, W):
                continue
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            samples = []
            for grp, pts_uv in (("floor", fl_pts), ("elevated", el_pts)):
                for (u, v) in pts_uv:
                    z_d = float(rd_m[v, u])
                    P_gt = [float(rx[v, u] * z_d), float(ry[v, u] * z_d), z_d]
                    hz_gt = float(z_elev_gt[v, u])
                    samples.append({
                        "u": int(u),
                        "v": int(v),
                        "group": grp,
                        "P_gt": P_gt,
                        "z_depth_gt": z_d,
                        "h_elev_gt": hz_gt,
                        "label37": int(s37[v, u]),
                    })

            room_idx = len(rooms_by_sensor[sens])
            room_id = f"{sens}_{room_idx:02d}"
            img_path = CACHE_DIR / f"{room_id}.png"
            cv2.imwrite(str(img_path), bgr)

            rooms_by_sensor[sens].append({
                "room_id": room_id,
                "sensor": sens,
                "source": src,
                "scene": str(scenes_col[row_i]),
                "path": pth,
                "shard": shard_name,
                "width": int(W),
                "height": int(H),
                "K": K.tolist(),
                "n_cam": n_cam.tolist(),
                "h_cam": float(h_cam),
                "pitch_deg": float(pitch_deg),
                "roll_deg": float(roll_deg),
                "floor_inlier_ratio": float(inl_ratio),
                "extrinsics_angle_deg": round(ext_ang_deg, 3),
                "img_file": img_path.name,
                "samples": samples,
            })
            st["accepted"] += 1

        del meta_tbl, img_tbl
        gc.collect()
        print("  Counts so far:", {s: len(rooms_by_sensor[s]) for s in SENSORS})

    print("\nSelection diagnostics per sensor:")
    for s in SENSORS:
        print(f"  {s:10s}: {stats[s]}")

    all_rooms = []
    for s in SENSORS:
        all_rooms.extend(rooms_by_sensor[s])

    manifest = {
        "dataset": "dronefreak/SUN-RGBD (official test split, shards 1-3)",
        "target_per_sensor": TARGET_PER_SENSOR,
        "counts_per_sensor": {s: len(rooms_by_sensor[s]) for s in SENSORS},
        "total_rooms": len(all_rooms),
        "total_points": sum(len(r["samples"]) for r in all_rooms),
        "selection_stats": stats,
        "rooms": all_rooms,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {len(all_rooms)} rooms ({manifest['total_points']} GT points) to {manifest_path}")
    return load_cached_rooms()


def load_cached_rooms() -> List[Dict[str, Any]]:
    manifest = json.loads((CACHE_DIR / "manifest.json").read_text(encoding="utf-8"))
    rooms = []
    for r in manifest["rooms"]:
        bgr = cv2.imread(str(CACHE_DIR / r["img_file"]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Missing cached image: {CACHE_DIR / r['img_file']}")
        rr = dict(r)
        rr["bgr"] = bgr
        rr["K_np"] = np.asarray(r["K"], dtype=np.float64).reshape(3, 3)
        rr["n_cam_np"] = np.asarray(r["n_cam"], dtype=np.float64).reshape(3)
        rr["samples"] = [
            {**s, "P_gt": np.asarray(s["P_gt"], dtype=np.float64)}
            for s in r["samples"]
        ]
        rooms.append(rr)
    return rooms


def summarize_records(name: str, recs: List[Dict[str, Any]], avg_infer_ms: Optional[float] = None) -> Dict[str, Any]:
    all_e = np.array([r["err_3d"] for r in recs], dtype=np.float64)
    fl_e = np.array([r["err_3d"] for r in recs if r["group"] == "floor"], dtype=np.float64)
    el_e = np.array([r["err_3d"] for r in recs if r["group"] == "elevated"], dtype=np.float64)
    dh_el = np.array([r["abs_dh"] for r in recs if r["group"] == "elevated" and r.get("abs_dh") is not None], dtype=np.float64)
    abs_rel = np.array([r["abs_rel"] for r in recs if r.get("abs_rel") is not None], dtype=np.float64)
    d1 = np.array([r["delta1"] for r in recs if r.get("delta1") is not None], dtype=np.float64)

    hits_all = [r["conf_hit"] for r in recs if r.get("conf_hit") is not None]
    hits_fl = [r["conf_hit"] for r in recs if r["group"] == "floor" and r.get("conf_hit") is not None]
    hits_el = [r["conf_hit"] for r in recs if r["group"] == "elevated" and r.get("conf_hit") is not None]
    vols_all = [r["conf_vol"] for r in recs if r.get("conf_vol") is not None]
    vols_el = [r["conf_vol"] for r in recs if r["group"] == "elevated" and r.get("conf_vol") is not None]

    return {
        "method": name,
        "n_points": int(len(recs)),
        "mae_3d_all_m": round(float(all_e.mean()), 4) if len(all_e) else None,
        "med_3d_all_m": round(float(np.median(all_e)), 4) if len(all_e) else None,
        "mae_3d_floor_m": round(float(fl_e.mean()), 4) if len(fl_e) else None,
        "mae_3d_elev_m": round(float(el_e.mean()), 4) if len(el_e) else None,
        "elev_abs_dh_mae_m": round(float(dh_el.mean()), 4) if len(dh_el) else None,
        "pct_le_025m": round(float(100.0 * (all_e <= 0.25).mean()), 1) if len(all_e) else None,
        "pct_le_050m": round(float(100.0 * (all_e <= 0.50).mean()), 1) if len(all_e) else None,
        "pct_le_100m": round(float(100.0 * (all_e <= 1.00).mean()), 1) if len(all_e) else None,
        "depth_abs_rel": round(float(abs_rel.mean()), 4) if len(abs_rel) else None,
        "depth_delta_125_pct": round(float(100.0 * d1.mean()), 1) if len(d1) else None,
        "conformal_95_cov_pct": round(float(100.0 * sum(hits_all) / len(hits_all)), 1) if hits_all else None,
        "conf95_all": round(float(100.0 * sum(hits_all) / len(hits_all)), 1) if hits_all else None,
        "conf95_floor": round(float(100.0 * sum(hits_fl) / len(hits_fl)), 1) if hits_fl else None,
        "conf95_elev": round(float(100.0 * sum(hits_el) / len(hits_el)), 1) if hits_el else None,
        "conformal_med_vol_m3": round(float(np.median(vols_all)), 4) if vols_all else None,
        "med_vol_elev_m3": round(float(np.median(vols_el)), 4) if vols_el else None,
        "avg_infer_ms": round(float(avg_infer_ms), 1) if avg_infer_ms is not None else None,
    }


def eval_prior_on_room(
    prior: StaticRoomElevationPrior,
    room: Dict[str, Any],
    cal: MondrianConformal3DCalibrator,
) -> List[Dict[str, Any]]:
    loc = CCTVGroundPlaneLocalizer(
        height_m=room["h_cam"],
        K=room["K_np"],
        n_cam=room["n_cam_np"],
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
            "room_id": room["room_id"],
            "sensor": room["sensor"],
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
    n_cam = room["n_cam_np"]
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
            "room_id": room["room_id"],
            "sensor": room["sensor"],
            "group": s["group"],
            "err_3d": float(np.linalg.norm(P_p - P_gt)),
            "abs_dh": abs(hz_p - s["h_elev_gt"]),
            "abs_rel": abs(z_p - z_d_gt) / max(z_d_gt, 1e-3),
            "delta1": float(max(z_p / z_d_gt, z_d_gt / z_p) < 1.25),
            "conf_hit": None,
            "conf_vol": None,
        })
    return out


def save_ckpt(key: str, recs: List[Dict[str, Any]], avg_ms: float) -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    safe = key.replace(" ", "_").replace("=", "").replace("(", "").replace(")", "").replace("/", "_")
    p = CKPT_DIR / f"{safe}.json"
    p.write_text(json.dumps({"method": key, "avg_infer_ms": avg_ms, "records": recs}, ensure_ascii=False), encoding="utf-8")


def load_all_ckpts() -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, float]]:
    all_recs, infer_ms = {}, {}
    if not CKPT_DIR.exists():
        return all_recs, infer_ms
    for p in sorted(CKPT_DIR.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        all_recs[d["method"]] = d["records"]
        infer_ms[d["method"]] = float(d["avg_infer_ms"])
    return all_recs, infer_ms


def run_non_moge(rooms: List[Dict[str, Any]], cal: MondrianConformal3DCalibrator) -> None:
    # 1. Z=0 IPM
    print("\n[RUN 1/4] Z=0 IPM baseline ...")
    z0_recs = []
    for room in rooms:
        loc0 = CCTVGroundPlaneLocalizer(height_m=room["h_cam"], K=room["K_np"], n_cam=room["n_cam_np"], min_grazing_cos=1e-4)
        for s in room["samples"]:
            P_gt = s["P_gt"]
            P_fl, _ = loc0.intersect_floor(float(s["u"]), float(s["v"]))
            if P_fl is None:
                P_fl = np.zeros(3)
            z_p = max(float(P_fl[2]), 1e-3)
            z0_recs.append({
                "room_id": room["room_id"],
                "sensor": room["sensor"],
                "group": s["group"],
                "err_3d": float(np.linalg.norm(P_fl - P_gt)),
                "abs_dh": abs(0.0 - s["h_elev_gt"]),
                "abs_rel": abs(z_p - s["z_depth_gt"]) / max(s["z_depth_gt"], 1e-3),
                "delta1": float(max(z_p / s["z_depth_gt"], s["z_depth_gt"] / z_p) < 1.25),
                "conf_hit": None,
                "conf_vol": None,
            })
    save_ckpt("Z=0 IPM", z0_recs, 0.05)
    print(f"  Done: MAE={np.mean([r['err_3d'] for r in z0_recs]):.4f}m")

    # 2. DepthART-MNV4-S (224px) H_bg
    print("\n[RUN 2/4] DepthART-MNV4-S (224px) H_bg ...")
    from depth_model import DepthBackend
    da_be = DepthBackend(prefer="depthart", depthart_encoder="MNV4-S", device="cpu")
    da_be.load()
    da_recs, da_ts = [], []
    for room in rooms:
        t0 = time.perf_counter()
        pr = StaticRoomElevationPrior.from_background_image_depthart(
            room["bgr"], K=room["K_np"], height_m=room["h_cam"], n_cam=room["n_cam_np"], depth_backend=da_be
        )
        da_ts.append((time.perf_counter() - t0) * 1000.0)
        da_recs.extend(eval_prior_on_room(pr, room, cal))
    save_ckpt("DepthART-MNV4-S H_bg", da_recs, float(np.mean(da_ts)))
    print(f"  Done ({np.mean(da_ts):.0f} ms/room): MAE={np.mean([r['err_3d'] for r in da_recs]):.4f}m")
    del da_be; gc.collect()

    # 3. DAv2-Rel-Small (518px) H_bg
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    print("\n[RUN 3/4] DAv2-Rel-Small (518px) H_bg ...")
    proc_r = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf", cache_dir=HF_CACHE_DAV2, local_files_only=True)
    mod_r = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf", cache_dir=HF_CACHE_DAV2, local_files_only=True).to("cpu").eval()
    d2r_recs, d2r_ts = [], []
    for room in rooms:
        H, W = room["height"], room["width"]
        pil = Image.fromarray(cv2.cvtColor(room["bgr"], cv2.COLOR_BGR2RGB))
        inp = proc_r(images=pil, return_tensors="pt")
        t0 = time.perf_counter()
        with torch.no_grad():
            pred = torch.nn.functional.interpolate(
                mod_r(**inp).predicted_depth.unsqueeze(1), size=(H, W), mode="bicubic", align_corners=False
            ).squeeze().cpu().numpy().astype(np.float32)
        d2r_ts.append((time.perf_counter() - t0) * 1000.0)
        pr = StaticRoomElevationPrior.from_raw_depth_map(pred, room["K_np"], room["h_cam"], room["n_cam_np"], is_disparity=True, backend_name="DAv2-Rel-S")
        d2r_recs.extend(eval_prior_on_room(pr, room, cal))
    save_ckpt("DAv2-Rel-S H_bg", d2r_recs, float(np.mean(d2r_ts)))
    print(f"  Done ({np.mean(d2r_ts):.0f} ms/room): MAE={np.mean([r['err_3d'] for r in d2r_recs]):.4f}m")
    del mod_r, proc_r; gc.collect()

    # 4. DAv2-Metric-Indoor-Small (Zero-Shot + H_bg)
    print("\n[RUN 4/4] DAv2-Metric-Indoor-Small (518px, Zero-Shot + H_bg) ...")
    proc_m = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf", cache_dir=HF_CACHE_DAV2, local_files_only=True)
    mod_m = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf", cache_dir=HF_CACHE_DAV2, local_files_only=True).to("cpu").eval()
    d2m_zs, d2m_hbg, d2m_ts = [], [], []
    for room in rooms:
        H, W = room["height"], room["width"]
        K = room["K_np"]
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        uu_g, vv_g = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        rx_g, ry_g = (uu_g - cx) / fx, (vv_g - cy) / fy

        pil = Image.fromarray(cv2.cvtColor(room["bgr"], cv2.COLOR_BGR2RGB))
        inp = proc_m(images=pil, return_tensors="pt")
        t0 = time.perf_counter()
        with torch.no_grad():
            pred = torch.nn.functional.interpolate(
                mod_m(**inp).predicted_depth.unsqueeze(1), size=(H, W), mode="bicubic", align_corners=False
            ).squeeze().cpu().numpy().astype(np.float32)
        d2m_ts.append((time.perf_counter() - t0) * 1000.0)
        pts_zs = np.stack([rx_g * pred, ry_g * pred, pred], axis=-1)
        d2m_zs.extend(eval_direct_pointmap_on_room(pts_zs, room))
        pr = StaticRoomElevationPrior.from_raw_depth_map(pred, K, room["h_cam"], room["n_cam_np"], is_disparity=False, backend_name="DAv2-Metric-S")
        d2m_hbg.extend(eval_prior_on_room(pr, room, cal))
    save_ckpt("DAv2-Metric (Zero-Shot)", d2m_zs, float(np.mean(d2m_ts)))
    save_ckpt("DAv2-Metric-S H_bg", d2m_hbg, float(np.mean(d2m_ts)))
    print(f"  Done ({np.mean(d2m_ts):.0f} ms/room): ZS={np.mean([r['err_3d'] for r in d2m_zs]):.4f}m | H_bg={np.mean([r['err_3d'] for r in d2m_hbg]):.4f}m")
    del mod_m, proc_m; gc.collect()


def run_moge(rooms: List[Dict[str, Any]], cal: MondrianConformal3DCalibrator) -> None:
    import torch
    os.environ["HF_HOME"] = HF_HOME_MOGE
    from moge.model.v2 import MoGeModel

    print("\n[RUN MoGe-2] MoGe-2-ViT-S-Normal (Zero-Shot + H_bg ScaleShift3D+R_nrm+Z_proj) ...")
    moge_s = MoGeModel.from_pretrained("microsoft/moge-2-vits-normal").to("cpu").eval()
    ms_zs, ms_hbg, ms_ts = [], [], []
    for i, room in enumerate(rooms):
        K = room["K_np"]
        W = float(room["width"])
        fov_x = 2.0 * math.degrees(math.atan(W / (2.0 * float(K[0, 0]))))
        img_rgb = cv2.cvtColor(room["bgr"], cv2.COLOR_BGR2RGB)
        img_t = (torch.from_numpy(img_rgb).to(dtype=torch.float32) / 255.0).permute(2, 0, 1).contiguous()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = moge_s.infer(img_t, fov_x=fov_x, resolution_level=5, use_fp16=False)
        ms_ts.append((time.perf_counter() - t0) * 1000.0)
        pts = out["points"].cpu().numpy().astype(np.float32)
        msk = out["mask"].cpu().numpy().astype(bool) & np.isfinite(pts).all(axis=-1)
        pts = np.clip(np.where(msk[..., None], pts, 0.0), -200.0, 200.0).astype(np.float32)
        nrm = out["normal"].cpu().numpy().astype(np.float32)
        nrm = np.where(np.isfinite(nrm).all(axis=-1)[..., None], nrm, 0.0)
        nn = np.linalg.norm(nrm, axis=-1, keepdims=True)
        nrm = np.where(nn > 1e-6, nrm / np.maximum(nn, 1e-6), 0.0).astype(np.float32)

        ms_zs.extend(eval_direct_pointmap_on_room(pts, room))
        pr = StaticRoomElevationPrior.from_point_map_and_normals(
            pts, nrm, K, room["h_cam"], room["n_cam_np"], valid_mask=msk, backend_name="MoGe-2-ViT-S", align_mode="scaleshift3d"
        )
        ms_hbg.extend(eval_prior_on_room(pr, room, cal))
        if (i + 1) % 25 == 0:
            print(f"  progress {i+1}/{len(rooms)} ({np.mean(ms_ts):.0f} ms/room)", flush=True)

    save_ckpt("MoGe-2 ViT-S (Zero-Shot)", ms_zs, float(np.mean(ms_ts)))
    save_ckpt("MoGe-2 ViT-S H_bg", ms_hbg, float(np.mean(ms_ts)))
    print(f"  Done ({np.mean(ms_ts):.0f} ms/room): ZS={np.mean([r['err_3d'] for r in ms_zs]):.4f}m | H_bg={np.mean([r['err_3d'] for r in ms_hbg]):.4f}m")
    del moge_s; gc.collect()


def make_chart(summaries: List[Dict[str, Any]], by_sensor: Dict[str, List[Dict[str, Any]]], out_png: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.6), dpi=150)

    # Panel 1: Overall 3D MAE (Floor / Elevated / All)
    names = [s["method"].replace(" (Zero-Shot)", "\n(ZS)").replace(" H_bg", "\nH_bg") for s in summaries]
    x = np.arange(len(names))
    w = 0.26
    vals_fl = [s["mae_3d_floor_m"] for s in summaries]
    vals_el = [s["mae_3d_elev_m"] for s in summaries]
    vals_all = [s["mae_3d_all_m"] for s in summaries]
    b1 = ax1.bar(x - w, vals_fl, w, label="Floor (500 pts)", color="#38bdf8")
    b2 = ax1.bar(x, vals_el, w, label="Elevated (500 pts)", color="#f59e0b")
    b3 = ax1.bar(x + w, vals_all, w, label="All (1,000 pts)", color="#16a34a")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=7.8)
    ax1.set_ylim(0, max(vals_el + vals_all) * 1.25)
    ax1.set_ylabel("3D Euclidean MAE (m)")
    ax1.set_title("1. SUN RGB-D Multi-Sensor Benchmark (N=100 rooms, 4 sensors, 1,000 GT pts)", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=8.0)
    ax1.grid(axis="y", alpha=0.3)

    # Panel 2: Per-sensor All 3D MAE for key methods
    key_methods = [
        ("Z=0 IPM", "#94a3b8"),
        ("DAv2-Metric (Zero-Shot)", "#ef4444"),
        ("MoGe-2 ViT-S (Zero-Shot)", "#f97316"),
        ("DAv2-Rel-S H_bg", "#0284c7"),
        ("MoGe-2 ViT-S H_bg", "#16a34a"),
    ]
    present = [(m, c) for m, c in key_methods if any(s["method"] == m for s in summaries)]
    sx = np.arange(len(SENSORS))
    bw = 0.78 / max(1, len(present))
    for j, (m, col) in enumerate(present):
        ys = []
        for sens in SENSORS:
            row = next((s for s in by_sensor[sens] if s["method"] == m), None)
            ys.append(row["mae_3d_all_m"] if row else 0.0)
        offset = (j - (len(present) - 1) / 2.0) * bw
        bars = ax2.bar(sx + offset, ys, bw, label=m, color=col)
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax2.set_xticks(sx)
    ax2.set_xticklabels(["Kinect v1\n(B3DO)", "Kinect v2", "RealSense", "Asus Xtion"], fontsize=8.5)
    ax2.set_ylabel("All 3D Euclidean MAE (m)")
    ax2.set_title("2. Per-Sensor Breakdown (25 rooms / 250 GT pts per sensor)", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=7.2, loc="upper right")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(str(out_png), bbox_inches="tight")
    plt.close(fig)


def summarize_and_save() -> None:
    manifest = json.loads((CACHE_DIR / "manifest.json").read_text(encoding="utf-8"))
    rooms = manifest["rooms"]
    all_recs, infer_ms = load_all_ckpts()
    order = [
        "Z=0 IPM",
        "DAv2-Metric (Zero-Shot)",
        "MoGe-2 ViT-S (Zero-Shot)",
        "DepthART-MNV4-S H_bg",
        "DAv2-Metric-S H_bg",
        "DAv2-Rel-S H_bg",
        "MoGe-2 ViT-S H_bg",
    ]
    present_order = [k for k in order if k in all_recs]
    summaries_all = [summarize_records(k, all_recs[k], infer_ms.get(k)) for k in present_order]

    by_sensor: Dict[str, List[Dict[str, Any]]] = {}
    for sens in SENSORS:
        by_sensor[sens] = []
        for k in present_order:
            sub = [r for r in all_recs[k] if r["sensor"] == sens]
            by_sensor[sens].append(summarize_records(k, sub, infer_ms.get(k)))

    hs = [r["h_cam"] for r in rooms]
    ps = [r["pitch_deg"] for r in rooms]
    angs = [r["extrinsics_angle_deg"] for r in rooms]

    print(f"\n=== SUN RGB-D MULTI-SENSOR BENCHMARK (N={len(rooms)} ROOMS, {manifest['total_points']} GT POINTS) ===")
    for s in summaries_all:
        print(
            f"  {s['method']:26s} | All={s['mae_3d_all_m']:.4f}m | Med={s['med_3d_all_m']:.4f}m "
            f"| Fl={s['mae_3d_floor_m']:.4f}m | El={s['mae_3d_elev_m']:.4f}m | <=0.5m={s['pct_le_050m']:5.1f}% "
            f"| AbsRel={s['depth_abs_rel']} | d1={s['depth_delta_125_pct']}% | Conf95={s['conf95_all']}/{s['conf95_floor']}/{s['conf95_elev']}"
        )

    print("\n=== PER-SENSOR BREAKDOWN (ALL 3D MAE / ELEV MAE) ===")
    for sens in SENSORS:
        print(f"  [{sens}] ({manifest['counts_per_sensor'][sens]} rooms):")
        for s in by_sensor[sens]:
            print(f"    {s['method']:26s} | All={s['mae_3d_all_m']:.4f}m | Fl={s['mae_3d_floor_m']:.4f}m | El={s['mae_3d_elev_m']:.4f}m | <=0.5m={s['pct_le_050m']:5.1f}% | Conf95={s['conf95_all']}")

    out_png = EVAL_DIR / "sunrgbd_100rooms_3d_comparison.png"
    make_chart(summaries_all, by_sensor, out_png)

    out_json = {
        "dataset": "dronefreak/SUN-RGBD (official test split, shards 1-3, 4 real RGB-D sensors, 0% NYUv2 overlap)",
        "selection_criteria": (
            "25 rooms x 4 sensors (kv1=b3dodata only, kv2, realsense, xtion); "
            "floor(semantic37==2) >= 8%, RANSAC inlier >= 80% (+/-3cm), angle(n_ransac, -R[1,:]) <= 5 deg, "
            "0.80<=h_cam<=3.50m, pitch>=10 deg, elevated horiz furniture>=150px, raw un-bitshifted depth GT only"
        ),
        "counts_per_sensor": manifest["counts_per_sensor"],
        "n_rooms_full": len(rooms),
        "n_points_full": manifest["total_points"],
        "room_stats": {
            "h_cam_min_m": round(float(np.min(hs)), 3),
            "h_cam_max_m": round(float(np.max(hs)), 3),
            "h_cam_med_m": round(float(np.median(hs)), 3),
            "pitch_min_deg": round(float(np.min(ps)), 2),
            "pitch_max_deg": round(float(np.max(ps)), 2),
            "pitch_med_deg": round(float(np.median(ps)), 2),
            "extrinsics_angle_med_deg": round(float(np.median(angs)), 2),
            "extrinsics_angle_max_deg": round(float(np.max(angs)), 2),
        },
        "summary_overall": summaries_all,
        "summary_by_sensor": by_sensor,
    }
    json_path = EVAL_DIR / "sunrgbd_100rooms_benchmark.json"
    json_path.write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSAVED: {json_path}\nSAVED: {out_png}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["prep", "non_moge", "moge", "summarize", "all"], default="all")
    parser.add_argument("--force-prep", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.phase in ("prep", "all"):
        prepare_and_cache_100_rooms(force=args.force_prep)

    if args.phase in ("non_moge", "moge", "all"):
        rooms = load_cached_rooms()
        cal = MondrianConformal3DCalibrator.load_json(str(CONFORMAL_V2))
        if args.phase in ("non_moge", "all"):
            run_non_moge(rooms, cal)
        if args.phase in ("moge", "all"):
            run_moge(rooms, cal)

    if args.phase in ("summarize", "all"):
        summarize_and_save()

    print(f"\nPhase '{args.phase}' finished in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()

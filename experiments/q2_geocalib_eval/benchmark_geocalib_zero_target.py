"""Phase Q2 Benchmark: Zero-Target Camera Self-Calibration (GeoCalib + MoGe-2 / Tape h_cam).

Evaluates:
  1. `phong1` Real 1080p IMOU CCTV (steep pitch=44.4 deg, strong barrel distortion k1=-0.2385):
     - `pinhole` vs `distorted (simple_radial)` intrinsic & gravity accuracy vs 9-corner GT
     - Mode A (`GeoCalib + Tape h_cam=1.905 m`) & Mode B (`GeoCalib + MoGe-2 ViT-S auto-h_cam`)
     - Camera-frame 3D MAE & Conformal 95% coverage on 9 floor corners + 3 ArUco elevated markers
  2. `NYUv2 (N=30, 300 real Kinect GT points)` (reusing `cache_n30/` MoGe-2 ViT-S pointmaps):
     - `pinhole` vs `distorted (simple_radial)` intrinsic & gravity MAE vs Kinect RANSAC GT
     - Mode A (`GeoCalib + GT h_cam`) & Mode B (`GeoCalib + MoGe-2 ViT-S auto-h_cam`) vs Oracle Calib
     - Full 3D MAE (All / Floor / Elev), h_cam MAE, and Conformal 95% coverage & ellipsoid volumes

Saves structured JSON to `experiments/q2_geocalib_eval/geocalib_zero_target_benchmark.json`.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(r"d:\LAB\FireGrounder-V3")
OUT_DIR = ROOT / "experiments" / "q2_geocalib_eval"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_PHONG1 = OUT_DIR / "cache_phong1"
CACHE_PHONG1.mkdir(parents=True, exist_ok=True)

PHONG1_DIR = ROOT / "experiments" / "real_room_w5_w8" / "phong1"
NYU_EVAL_DIR = ROOT / "experiments" / "nyuv2_public_3d_eval"
NYU_CACHE_DIR = NYU_EVAL_DIR / "cache_n30"
CONFORMAL_V2 = ROOT / "models" / "Depth3D_Localizer" / "weights" / "mondrian_conformal_3d_v2.json"
HF_HOME_MOGE = r"D:\LAB\.hf_cache"

for _p in (str(ROOT / "models" / "Depth3D_Localizer"), str(ROOT / "tools"), str(NYU_EVAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import real_room_calib_geom as g
from real_room_hbg_eval import compute_calibration_cov_3x3
from cctv_geometry_3d import CCTVGroundPlaneLocalizer, tilt_from_floor_normal
from conformal_3d_ellipsoid import MondrianConformal3DCalibrator, classify_conformal_stratum
from geocalib_zero_target import (
    auto_estimate_camera_height_from_pointmap,
    build_geocalib_cov_3x3,
    calibrate_from_geocalib,
)
from static_elevation_prior import StaticRoomElevationPrior

L_TILE = 2.01 / 5.0
DARK_GROUT_SEEDS = {
    (1, 0): (804.0, 1022.0), (2, 0): (1071.0, 1018.0),
    (0, 1): (562.0, 804.0),  (1, 1): (811.0, 802.0),  (2, 1): (1055.0, 796.0), (3, 1): (1298.0, 789.0),
    (1, 2): (815.0, 615.0),  (2, 2): (1038.0, 611.0), (3, 2): (1258.0, 603.0),
}


def refine_grout_dark(gray_img: np.ndarray, u0: float, v0: float, rad: int = 8) -> Tuple[float, float]:
    H, W = gray_img.shape
    x0, x1 = max(0, int(u0 - rad)), min(W, int(u0 + rad + 1))
    y0, y1 = max(0, int(v0 - rad)), min(H, int(v0 + rad + 1))
    patch = cv2.GaussianBlur(gray_img[y0:y1, x0:x1], (3, 3), 0.7)
    bg_p = cv2.GaussianBlur(patch, (13, 13), 3.5)
    sig = np.clip(bg_p - patch, 0.0, None)
    rp, cp = sig.mean(axis=1), sig.mean(axis=0)

    def smax(p: np.ndarray) -> float:
        i = int(np.argmax(p))
        if 0 < i < len(p) - 1:
            a, b, c = float(p[i - 1]), float(p[i]), float(p[i + 1])
            d = a - 2.0 * b + c
            if abs(d) > 1e-6:
                return i + 0.5 * (a - c) / d
        return float(i)

    return float(x0 + smax(cp)), float(y0 + smax(rp))


_MOGE_MODEL = None


def _run_moge2_vits_cached(
    img_undist_bgr: np.ndarray,
    K: np.ndarray,
    cache_path: Path,
    resolution_level: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    global _MOGE_MODEL
    if cache_path.exists():
        d = np.load(str(cache_path))
        return d["pts"], d["nrm"], d["msk"].astype(bool), float(d["infer_s"])

    os.environ["HF_HOME"] = HF_HOME_MOGE
    import torch
    from moge.model.v2 import MoGeModel

    if _MOGE_MODEL is None:
        _MOGE_MODEL = MoGeModel.from_pretrained("microsoft/moge-2-vits-normal").to("cpu").eval()

    H, W = img_undist_bgr.shape[:2]
    fx = float(K[0, 0])
    fov_x_deg = 2.0 * math.degrees(math.atan(W / (2.0 * fx)))
    img_rgb = cv2.cvtColor(img_undist_bgr, cv2.COLOR_BGR2RGB)
    img_t = (torch.from_numpy(img_rgb).to(dtype=torch.float32) / 255.0).permute(2, 0, 1).contiguous()

    t0 = time.perf_counter()
    with torch.inference_mode():
        out = _MOGE_MODEL.infer(img_t, fov_x=fov_x_deg, resolution_level=resolution_level, use_fp16=False)
    infer_s = float(time.perf_counter() - t0)

    pts = out["points"].detach().cpu().numpy().astype(np.float32)
    msk = out["mask"].detach().cpu().numpy().astype(bool) & np.isfinite(pts).all(axis=-1)
    pts = np.clip(np.where(msk[..., None], pts, 0.0), -200.0, 200.0).astype(np.float32)
    nrm = out["normal"].detach().cpu().numpy().astype(np.float32)
    nrm = np.where(np.isfinite(nrm), nrm, 0.0).astype(np.float32)
    n_len = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = np.where(n_len > 1e-6, nrm / np.maximum(n_len, 1e-6), 0.0).astype(np.float32)

    np.savez_compressed(str(cache_path), pts=pts, nrm=nrm, msk=msk, infer_s=np.float32(infer_s))
    return pts, nrm, msk, infer_s


def _eval_phong1_variant(
    label: str,
    K: np.ndarray,
    dist: np.ndarray,
    n_cam: np.ndarray,
    h_cam: float,
    calib_cov: np.ndarray,
    markers9: List[Dict[str, Any]],
    aruco: List[Dict[str, Any]],
    R_cw_gt: np.ndarray,
    t_cw_gt: np.ndarray,
    cal: MondrianConformal3DCalibrator,
    cache_tag: str,
    sigma_f_rel: float = 0.0,
) -> Dict[str, Any]:
    cov_click = np.diag([1.0, 1.0])

    # 1. Floor corners (9 points, pure ray-floor intersection in camera frame)
    loc_fl = CCTVGroundPlaneLocalizer(
        height_m=h_cam, K=K, n_cam=n_cam, min_grazing_cos=1e-4,
        lifting_head=None, elevation_prior=None, calib_cov=calib_cov,
        sigma_f_rel=sigma_f_rel,
        conformal_calibrator=cal, conformal_alpha=0.05, use_fullstack_cov=True,
    )
    fl_errs, fl_hits, fl_vols = [], [], []
    for m in markers9:
        u_raw, v_raw = float(m["uv_px"][0]), float(m["uv_px"][1])
        uu, vv = g.undistort_uv((u_raw, v_raw), K, dist) if np.linalg.norm(dist) > 1e-12 else (u_raw, v_raw)
        gt_w = np.asarray(m["gt_xyz_m"], dtype=np.float64)
        gt_cam = R_cw_gt @ gt_w + t_cw_gt
        res = loc_fl.localize(float(uu), float(vv), use_temporal_filter=False, cov_2d_px=cov_click)
        if res is not None and res.xyz_cam is not None:
            fl_errs.append(float(np.linalg.norm(np.asarray(res.xyz_cam, dtype=np.float64) - gt_cam)))
            if res.conformal_ellipsoid is not None:
                fl_hits.append(bool(res.conformal_ellipsoid.contains(gt_cam)))
                fl_vols.append(float(res.conformal_ellipsoid.volume_m3))

    # 2. 3 ArUco elevated markers with MoGe-2 ViT-S H_bg built on undistorted marker frames
    el_errs, el_hits, el_vols, el_dh = [], [], [], []
    per_aruco = []
    for rec in aruco:
        raw_img = cv2.imread(str(PHONG1_DIR / rec["file"]))
        undist_img = g.undistort_image(raw_img, K, dist) if np.linalg.norm(dist) > 1e-12 else raw_img
        pts, nrm, msk, _ = _run_moge2_vits_cached(
            undist_img, K, CACHE_PHONG1 / f"moge2_vits_{cache_tag}_{rec['label']}.npz"
        )
        prior = StaticRoomElevationPrior.from_point_map_and_normals(
            pts, nrm, K, float(h_cam), np.asarray(n_cam, dtype=np.float64),
            valid_mask=msk, backend_name="MoGe-2-ViT-S-Normal", align_mode="scaleshift3d",
        )
        u_raw, v_raw = float(rec["uv_ctr"][0]), float(rec["uv_ctr"][1])
        uu, vv = g.undistort_uv((u_raw, v_raw), K, dist) if np.linalg.norm(dist) > 1e-12 else (u_raw, v_raw)
        gt_w = np.asarray(rec["P_w_aruco"], dtype=np.float64)
        gt_cam = R_cw_gt @ gt_w + t_cw_gt

        loc = CCTVGroundPlaneLocalizer(
            height_m=h_cam, K=K, n_cam=n_cam, min_grazing_cos=1e-4,
            lifting_head=None, elevation_prior=prior, calib_cov=calib_cov,
            sigma_f_rel=sigma_f_rel,
            conformal_calibrator=cal, conformal_alpha=0.05, use_fullstack_cov=True,
        )
        res = loc.localize(float(uu), float(vv), use_temporal_filter=False, cov_2d_px=cov_click)
        err = float(np.linalg.norm(np.asarray(res.xyz_cam, dtype=np.float64) - gt_cam))
        dh = abs(float(res.z_elev_m) - float(rec["z_gt_m"]))
        hit = bool(res.conformal_ellipsoid.contains(gt_cam)) if res.conformal_ellipsoid is not None else False
        vol = float(res.conformal_ellipsoid.volume_m3) if res.conformal_ellipsoid is not None else 0.0
        el_errs.append(err)
        el_dh.append(dh)
        el_hits.append(hit)
        el_vols.append(vol)
        per_aruco.append({
            "label": rec["label"],
            "z_gt_m": float(rec["z_gt_m"]),
            "z_elev_pred_m": round(float(res.z_elev_m), 4),
            "err_3d_cam_m": round(err, 4),
            "conformal_95_hit": hit,
            "conformal_vol_m3": round(vol, 5),
            "source": str(res.source),
        })

    all_errs = fl_errs + el_errs
    all_hits = fl_hits + el_hits
    return {
        "variant": label,
        "h_cam_used_m": round(float(h_cam), 4),
        "floor_9pt_mae_m": round(float(np.mean(fl_errs)), 4),
        "floor_9pt_conf95_pct": round(100.0 * sum(fl_hits) / max(len(fl_hits), 1), 1),
        "floor_9pt_med_vol_m3": round(float(np.median(fl_vols)), 5) if fl_vols else None,
        "aruco_3pt_mae_m": round(float(np.mean(el_errs)), 4),
        "aruco_3pt_abs_dh_mae_m": round(float(np.mean(el_dh)), 4),
        "aruco_3pt_conf95_pct": round(100.0 * sum(el_hits) / max(len(el_hits), 1), 1),
        "aruco_3pt_med_vol_m3": round(float(np.median(el_vols)), 5) if el_vols else None,
        "all_12pt_mae_m": round(float(np.mean(all_errs)), 4),
        "all_12pt_conf95_pct": round(100.0 * sum(all_hits) / max(len(all_hits), 1), 1),
        "per_aruco": per_aruco,
    }


def run_phong1_benchmark(cal: MondrianConformal3DCalibrator) -> Dict[str, Any]:
    print("=== PART 1: PHONG1 REAL 1080p IMOU CCTV (steep pitch=44.4 deg, k1=-0.2385) ===")
    full_json = json.loads((PHONG1_DIR / "phong1_full_models_benchmark.json").read_text(encoding="utf-8"))
    aruco = full_json["aruco_gt_markers"]
    h_gt_tape = float(full_json["calibration_9corner"]["h_cam_gt_m"])

    bg_clean = cv2.imread(str(PHONG1_DIR / "phong1_bg_clean.jpg"))
    H, W = bg_clean.shape[:2]
    gray = cv2.cvtColor(bg_clean, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ref = {k: refine_grout_dark(gray, u, v, rad=8) for k, (u, v) in DARK_GROUT_SEEDS.items()}
    markers9 = [
        {"id": f"C{i}", "uv_px": [ref[k][0], ref[k][1]], "gt_xyz_m": [k[0] * L_TILE, k[1] * L_TILE, 0.0]}
        for i, k in enumerate(sorted(DARK_GROUT_SEEDS.keys()), 1)
    ]
    K9, dist9, info9 = g.self_calibrate_from_floor_plane(markers9, (W, H), solve_k1=True)
    cov9 = compute_calibration_cov_3x3(info9, K9, markers9, sigma_click_px=1.0, dist=dist9)
    C_w_gt = np.asarray(info9["C_w"], dtype=np.float64)
    R_cw_gt = np.asarray(info9["R_c_from_w"], dtype=np.float64)
    t_cw_gt = np.asarray(info9["t_c_from_w"], dtype=np.float64).reshape(3)
    n_gt = np.asarray(info9["n_cam"], dtype=np.float64)
    p_gt, r_gt = tilt_from_floor_normal(n_gt)
    f_gt = float(K9[0, 0])
    k1_gt = float(dist9[0])

    print(f"  9-Corner GT: f={f_gt:.1f} px, k1={k1_gt:.4f}, pitch={p_gt:.2f} deg, roll={r_gt:.2f} deg, h_pnp={C_w_gt[2]:.3f} m (tape={h_gt_tape:.3f} m)")

    # Run GeoCalib pinhole vs distorted (cached for fast re-runs)
    gc_p1_cache = CACHE_PHONG1 / "geocalib_phong1.json"
    if gc_p1_cache.exists():
        d_gc = json.loads(gc_p1_cache.read_text(encoding="utf-8"))
        gc_pin = d_gc["pinhole_mode_a"]
        gc_dist_a = d_gc["distorted_mode_a"]
        gc_dist_b = d_gc["distorted_mode_b"]
    else:
        gc_pin = calibrate_from_geocalib(bg_clean, height_m=h_gt_tape, camera_model="pinhole", weights="pinhole")
        gc_dist_a = calibrate_from_geocalib(bg_clean, height_m=h_gt_tape, camera_model="simple_radial", weights="distorted")

        # Run MoGe-2 ViT-S on GeoCalib-distorted undistorted bg_clean for Mode B auto-h_cam
        K_d = np.asarray(gc_dist_a["K"], dtype=np.float64)
        dist_d = np.asarray(gc_dist_a["dist"], dtype=np.float64)
        bg_undist_d = g.undistort_image(bg_clean, K_d, dist_d)
        pts_bg_d, nrm_bg_d, msk_bg_d, _ = _run_moge2_vits_cached(
            bg_undist_d, K_d, CACHE_PHONG1 / "moge2_vits_gc_dist_bg.npz"
        )
        gc_dist_b = calibrate_from_geocalib(
            bg_clean, height_m=None, camera_model="simple_radial", weights="distorted",
            moge_prior_pts=pts_bg_d, moge_prior_nrm=nrm_bg_d, moge_prior_mask=msk_bg_d,
        )
        gc_p1_cache.write_text(
            json.dumps({"pinhole_mode_a": gc_pin, "distorted_mode_a": gc_dist_a, "distorted_mode_b": gc_dist_b}, indent=2),
            encoding="utf-8",
        )

    for tag, gc in [("pinhole/ModeA", gc_pin), ("distorted/ModeA", gc_dist_a), ("distorted/ModeB", gc_dist_b)]:
        print(
            f"  GeoCalib {tag:15s}: f={gc['f_px']:.1f}+/-{gc['sigma_f_px']:.1f} (err={gc['f_px']-f_gt:+.1f}), "
            f"k1={gc['k1']:.4f} (err={gc['k1']-k1_gt:+.4f}), "
            f"pitch={gc['pitch_deg']:.2f}+/-{gc['sigma_pitch_deg']:.2f} (err={gc['pitch_deg']-p_gt:+.2f}), "
            f"roll={gc['roll_deg']:.2f}+/-{gc['sigma_roll_deg']:.2f} (err={gc['roll_deg']-r_gt:+.2f}), "
            f"h={gc['height_m']:.3f}m ({gc['infer_time_sec']:.2f}s)"
        )

    # Evaluate 3D localization in camera frame
    ev_gt9 = _eval_phong1_variant(
        "9-Corner Tile Self-Calib (GT baseline)", K9, dist9, n_gt, float(C_w_gt[2]), cov9,
        markers9, aruco, R_cw_gt, t_cw_gt, cal, cache_tag="gt9", sigma_f_rel=0.0,
    )
    ev_pin_a = _eval_phong1_variant(
        "GeoCalib Pinhole + Tape h_cam (Mode A)",
        np.asarray(gc_pin["K"]), np.asarray(gc_pin["dist"]), np.asarray(gc_pin["n_cam"]),
        float(gc_pin["height_m"]), np.asarray(gc_pin["calib_cov"]),
        markers9, aruco, R_cw_gt, t_cw_gt, cal, cache_tag="gc_pin",
        sigma_f_rel=float(gc_pin["sigma_f_px"]) / max(float(gc_pin["f_px"]), 1e-3),
    )
    ev_dist_a = _eval_phong1_variant(
        "GeoCalib Distorted + Tape h_cam (Mode A)",
        np.asarray(gc_dist_a["K"]), np.asarray(gc_dist_a["dist"]), np.asarray(gc_dist_a["n_cam"]),
        float(gc_dist_a["height_m"]), np.asarray(gc_dist_a["calib_cov"]),
        markers9, aruco, R_cw_gt, t_cw_gt, cal, cache_tag="gc_dist",
        sigma_f_rel=float(gc_dist_a["sigma_f_px"]) / max(float(gc_dist_a["f_px"]), 1e-3),
    )
    ev_dist_b = _eval_phong1_variant(
        "GeoCalib Distorted + MoGe-2 Auto-h_cam (Mode B)",
        np.asarray(gc_dist_b["K"]), np.asarray(gc_dist_b["dist"]), np.asarray(gc_dist_b["n_cam"]),
        float(gc_dist_b["height_m"]), np.asarray(gc_dist_b["calib_cov"]),
        markers9, aruco, R_cw_gt, t_cw_gt, cal, cache_tag="gc_dist",
        sigma_f_rel=float(gc_dist_b["sigma_f_px"]) / max(float(gc_dist_b["f_px"]), 1e-3),
    )

    for ev in (ev_gt9, ev_pin_a, ev_dist_a, ev_dist_b):
        print(
            f"  {ev['variant']:48s} | All12={ev['all_12pt_mae_m']:.4f}m | Fl9={ev['floor_9pt_mae_m']:.4f}m | "
            f"ArUco3={ev['aruco_3pt_mae_m']:.4f}m | Conf95={ev['all_12pt_conf95_pct']:.1f}% (ArUco={ev['aruco_3pt_conf95_pct']:.1f}%)"
        )

    return {
        "gt_9corner": {
            "f_px": round(f_gt, 2),
            "k1": round(k1_gt, 5),
            "pitch_deg": round(p_gt, 2),
            "roll_deg": round(r_gt, 2),
            "h_cam_pnp_m": round(float(C_w_gt[2]), 4),
            "h_cam_tape_m": round(h_gt_tape, 4),
        },
        "geocalib_raw": {
            "pinhole_mode_a": gc_pin,
            "distorted_mode_a": gc_dist_a,
            "distorted_mode_b": gc_dist_b,
        },
        "localization_eval": [ev_gt9, ev_pin_a, ev_dist_a, ev_dist_b],
    }


def _eval_nyu_records(
    rooms: List[Dict[str, Any]],
    moge_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    cal: MondrianConformal3DCalibrator,
    mode: str,
    gc_by_idx: Optional[Dict[int, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    import benchmark_nyuv2_100rooms as bn

    recs = []
    h_errs: List[float] = []
    for rm in rooms:
        idx = int(rm["index"])
        pts, nrm, msk = moge_cache[idx]
        if mode == "oracle":
            K_use = bn.K_NYU
            n_use = rm["n_cam"]
            h_use = float(rm["h_cam"])
            ccov = None
            sf_rel = 0.0
            dist_use = np.zeros(5, dtype=np.float64)
        else:
            gc = gc_by_idx[idx]
            K_use = np.asarray(gc["K"], dtype=np.float64)
            dist_use = np.asarray(gc["dist"], dtype=np.float64)
            n_use = np.asarray(gc["n_cam"], dtype=np.float64)
            if mode.endswith("mode_a"):
                h_use = float(rm["h_cam"])
                sh_use = 0.03
            else:
                h_use, sh_use, _ = auto_estimate_camera_height_from_pointmap(
                    pts, n_use, nrm=nrm, valid_mask=msk
                )
                h_errs.append(abs(h_use - float(rm["h_cam"])))
            sf_rel = float(np.clip(float(gc["sigma_f_px"]) / max(float(gc["f_px"]), 1e-3), 0.0, 0.35))
            ccov = build_geocalib_cov_3x3(
                sigma_pitch_rad=float(gc["sigma_pitch_rad"]),
                sigma_roll_rad=float(gc["sigma_roll_rad"]),
                sigma_f_px=float(gc["sigma_f_px"]),
                f_px=float(gc["f_px"]),
                height_m=h_use,
                sigma_height_m=sh_use,
                fold_focal_into_h=False,
            )

        prior = StaticRoomElevationPrior.from_point_map_and_normals(
            pts, nrm, K_use, h_use, n_use,
            valid_mask=msk, backend_name="MoGe-2-ViT-S-Normal", align_mode="scaleshift3d",
        )
        loc = CCTVGroundPlaneLocalizer(
            height_m=h_use, K=K_use, n_cam=n_use, min_grazing_cos=0.02,
            lifting_head=None, elevation_prior=prior,
            calib_cov=ccov,
            sigma_f_rel=sf_rel,
            conformal_calibrator=cal, conformal_alpha=0.05, use_fullstack_cov=True,
        )
        cov_px = np.diag([1.0, 1.0])
        for pt in rm["samples"]:
            u, v = float(pt["u"]), float(pt["v"])
            if np.linalg.norm(dist_use) > 1e-12:
                u, v = g.undistort_uv((u, v), K_use, dist_use)
            gt_cam = np.asarray(pt["P_gt"], dtype=np.float64)
            res = loc.localize(u, v, use_temporal_filter=False, cov_2d_px=cov_px)
            if res is None or res.xyz_cam is None:
                continue
            pred_cam = np.asarray(res.xyz_cam, dtype=np.float64)
            err = float(np.linalg.norm(pred_cam - gt_cam))
            z_gt = float(gt_cam[2])
            z_pr = float(pred_cam[2])
            abs_rel = abs(z_pr - z_gt) / max(z_gt, 1e-6)
            d125 = max(z_pr / max(z_gt, 1e-6), z_gt / max(z_pr, 1e-6)) < 1.25
            hit = bool(res.conformal_ellipsoid.contains(gt_cam)) if res.conformal_ellipsoid is not None else None
            vol = float(res.conformal_ellipsoid.volume_m3) if res.conformal_ellipsoid is not None else None
            recs.append({
                "group": pt["group"],
                "err_3d_m": err,
                "abs_dh_m": abs(float(res.z_elev_m) - float(pt["h_elev_gt"])),
                "abs_rel": abs_rel,
                "d125": d125,
                "hit": hit,
                "vol": vol,
            })

    all_e = [r["err_3d_m"] for r in recs]
    fl_e = [r["err_3d_m"] for r in recs if r["group"] == "floor"]
    el_e = [r["err_3d_m"] for r in recs if r["group"] == "elevated"]
    hits_all = [r["hit"] for r in recs if r["hit"] is not None]
    hits_fl = [r["hit"] for r in recs if r["group"] == "floor" and r["hit"] is not None]
    hits_el = [r["hit"] for r in recs if r["group"] == "elevated" and r["hit"] is not None]
    vols_all = [r["vol"] for r in recs if r["vol"] is not None]
    vols_el = [r["vol"] for r in recs if r["group"] == "elevated" and r["vol"] is not None]
    return {
        "mode": mode,
        "n_points": len(recs),
        "mae_3d_all_m": round(float(np.mean(all_e)), 4),
        "med_3d_all_m": round(float(np.median(all_e)), 4),
        "mae_3d_floor_m": round(float(np.mean(fl_e)), 4),
        "mae_3d_elev_m": round(float(np.mean(el_e)), 4),
        "pct_le_050m": round(100.0 * sum(x <= 0.50 for x in all_e) / max(len(all_e), 1), 1),
        "depth_abs_rel": round(float(np.mean([r["abs_rel"] for r in recs])), 4),
        "depth_delta_125_pct": round(100.0 * sum(r["d125"] for r in recs) / max(len(recs), 1), 1),
        "conf95_all_pct": round(100.0 * sum(hits_all) / max(len(hits_all), 1), 1) if hits_all else None,
        "conf95_floor_pct": round(100.0 * sum(hits_fl) / max(len(hits_fl), 1), 1) if hits_fl else None,
        "conf95_elev_pct": round(100.0 * sum(hits_el) / max(len(hits_el), 1), 1) if hits_el else None,
        "med_vol_all_m3": round(float(np.median(vols_all)), 5) if vols_all else None,
        "med_vol_elev_m3": round(float(np.median(vols_el)), 5) if vols_el else None,
        "h_cam_mae_m": round(float(np.mean(h_errs)), 4) if h_errs else 0.0,
        "h_cam_med_err_m": round(float(np.median(h_errs)), 4) if h_errs else 0.0,
    }


def run_nyuv2_n30_benchmark(cal: MondrianConformal3DCalibrator) -> Dict[str, Any]:
    import benchmark_nyuv2_100rooms as bn

    print("\n=== PART 2: NYUv2 (N=30 rooms, 300 Kinect GT points, reusing cache_n30/) ===")
    bn.N_TARGET_ROOMS = 30
    rooms = bn.select_100_rooms()
    fx_gt = float(bn.K_NYU[0, 0])

    # Load cached MoGe-2 ViT-S pointmaps
    moge_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for rm in rooms:
        idx = int(rm["index"])
        d = np.load(str(NYU_CACHE_DIR / f"moge2_vits_{idx}.npz"))
        moge_cache[idx] = (d["pts"], d["nrm"], d["msk"].astype(bool))

    # Run or load cached GeoCalib predictions for pinhole & distorted
    gc_cache_path = OUT_DIR / "cache_nyuv2_n30.json"
    if gc_cache_path.exists():
        gc_cache = json.loads(gc_cache_path.read_text(encoding="utf-8"))
    else:
        gc_cache = {"pinhole": {}, "distorted": {}}
        for w_name, c_mod in [("pinhole", "pinhole"), ("distorted", "simple_radial")]:
            t0 = time.perf_counter()
            for rm in rooms:
                idx = str(rm["index"])
                gc = calibrate_from_geocalib(
                    rm["bgr"], height_m=float(rm["h_cam"]),
                    camera_model=c_mod, weights=w_name,
                )
                gc_cache[w_name][idx] = gc
            print(f"  GeoCalib {w_name}/{c_mod} on 30 NYUv2 rooms done in {time.perf_counter() - t0:.1f}s")
        gc_cache_path.write_text(json.dumps(gc_cache, indent=2), encoding="utf-8")

    # Intrinsic & gravity accuracy summary
    calib_accuracy: Dict[str, Any] = {}
    for w_name in ("pinhole", "distorted"):
        f_errs, f_rel_errs, p_errs, r_errs, k1_abs, times_s = [], [], [], [], [], []
        p_within_2sig, r_within_2sig = 0, 0
        for rm in rooms:
            gc = gc_cache[w_name][str(rm["index"])]
            p_gt, r_gt = tilt_from_floor_normal(rm["n_cam"])
            fe = abs(float(gc["f_px"]) - fx_gt)
            pe = abs(float(gc["pitch_deg"]) - p_gt)
            re = abs(float(gc["roll_deg"]) - r_gt)
            f_errs.append(fe)
            f_rel_errs.append(100.0 * fe / fx_gt)
            p_errs.append(pe)
            r_errs.append(re)
            k1_abs.append(abs(float(gc["k1"])))
            times_s.append(float(gc["infer_time_sec"]))
            if pe <= 2.0 * float(gc["sigma_pitch_deg"]):
                p_within_2sig += 1
            if re <= 2.0 * float(gc["sigma_roll_deg"]):
                r_within_2sig += 1
        calib_accuracy[w_name] = {
            "f_mae_px": round(float(np.mean(f_errs)), 2),
            "f_rel_mae_pct": round(float(np.mean(f_rel_errs)), 2),
            "pitch_mae_deg": round(float(np.mean(p_errs)), 2),
            "pitch_med_err_deg": round(float(np.median(p_errs)), 2),
            "roll_mae_deg": round(float(np.mean(r_errs)), 2),
            "roll_med_err_deg": round(float(np.median(r_errs)), 2),
            "mean_abs_k1": round(float(np.mean(k1_abs)), 4),
            "pitch_within_2sigma_pct": round(100.0 * p_within_2sig / len(rooms), 1),
            "roll_within_2sigma_pct": round(100.0 * r_within_2sig / len(rooms), 1),
            "avg_infer_sec": round(float(np.mean(times_s)), 3),
        }
        ca = calib_accuracy[w_name]
        print(
            f"  NYUv2 N=30 {w_name:9s} calib: f_MAE={ca['f_mae_px']:.1f}px ({ca['f_rel_mae_pct']:.1f}%), "
            f"pitch_MAE={ca['pitch_mae_deg']:.2f}deg, roll_MAE={ca['roll_mae_deg']:.2f}deg, "
            f"|k1|={ca['mean_abs_k1']:.4f}, <=2sig(p/r)={ca['pitch_within_2sigma_pct']:.0f}%/{ca['roll_within_2sigma_pct']:.0f}%"
        )

    gc_pin_map = {int(k): v for k, v in gc_cache["pinhole"].items()}
    gc_dist_map = {int(k): v for k, v in gc_cache["distorted"].items()}

    loc_results = [
        _eval_nyu_records(rooms, moge_cache, cal, "oracle", None),
        _eval_nyu_records(rooms, moge_cache, cal, "geocalib_pinhole_mode_a", gc_pin_map),
        _eval_nyu_records(rooms, moge_cache, cal, "geocalib_distorted_mode_a", gc_dist_map),
        _eval_nyu_records(rooms, moge_cache, cal, "geocalib_pinhole_mode_b", gc_pin_map),
        _eval_nyu_records(rooms, moge_cache, cal, "geocalib_distorted_mode_b", gc_dist_map),
    ]
    for r in loc_results:
        print(
            f"  {r['mode']:26s} | All={r['mae_3d_all_m']:.4f}m (Fl={r['mae_3d_floor_m']:.4f}m, El={r['mae_3d_elev_m']:.4f}m) | "
            f"Med={r['med_3d_all_m']:.4f}m | <=0.5m={r['pct_le_050m']:.1f}% | h_MAE={r['h_cam_mae_m']:.3f}m | "
            f"Conf95={r['conf95_all_pct']:.1f}% (Fl={r['conf95_floor_pct']:.1f}%, El={r['conf95_elev_pct']:.1f}%) | MedVol={r['med_vol_all_m3']}"
        )

    return {
        "n_rooms": len(rooms),
        "n_points": 300,
        "calib_accuracy": calib_accuracy,
        "localization_eval": loc_results,
    }


def main() -> None:
    t0 = time.perf_counter()
    cal = MondrianConformal3DCalibrator.load_json(str(CONFORMAL_V2))
    res_phong1 = run_phong1_benchmark(cal)
    res_nyu = run_nyuv2_n30_benchmark(cal)

    payload = {
        "elapsed_sec": round(float(time.perf_counter() - t0), 2),
        "phong1": res_phong1,
        "nyuv2_n30": res_nyu,
    }
    out_path = OUT_DIR / "geocalib_zero_target_benchmark.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark results to {out_path} ({payload['elapsed_sec']:.1f}s)")


if __name__ == "__main__":
    main()

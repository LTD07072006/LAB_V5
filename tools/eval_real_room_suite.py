"""Plug-and-Play Multi-Scene Real-Room W5-W8 & 4-Layer CCTV Evaluation Suite.

Usage:
    python tools/eval_real_room_suite.py \
        --manifest experiments/q4_multiscene_eval/phong1_manifest.json \
        --out experiments/q4_multiscene_eval/phong1_suite_out.json \
        --preset q3_default

Supports:
  1. Flexible Calibration Input:
       (a) pre-saved `calib.json` (`--calib-mode saved`)
       (b) 6/9-tile floor self-calibration in manifest (`--calib-mode floor_tiles`)
       (c) checkerboard folder Gold-K 5-fold CV (`--checkerboard-dir` / `--calib-mode checkerboard`)
       (d) zero-target GeoCalib (`--calib-mode geocalib`)
  2. 1-Shot H_bg Prior Caching (`moge2_vitl`, `moge2_vits`, `dav2_rel`, `depthart`).
  3. Standardized 3-Table Report (JSON + companion Markdown summary):
       - Table 1: Calibration (h_cam_m, pitch_deg, reproj_rmse_px, floor_mae_cm, floor_max_cm)
       - Table 2: 2D & Edge Efficiency (recall_pct, idle_fp_count, idle_total_frames, med_base_px_err, active_cpu_fps, idle_cpu_fps)
       - Table 3: 3D Full 4-Layer (alert_rate_pct, mae_3d_cm, med_3d_cm, p95_3d_cm, height_mae_cm, conf95_cov_pct, med_vol_m3)
  4. Preset Support: `--preset q3_default` vs `--preset q4_edge_dtaci`.
"""
from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
LOCALIZER_DIR = ROOT / "models" / "Depth3D_Localizer"
for _p in (str(ROOT), str(TOOLS_DIR), str(LOCALIZER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import real_room_calib_geom as rgeom  # noqa: E402
from real_room_hbg_eval import (  # noqa: E402
    build_prior_depthart,
    build_prior_moge2,
    compute_calibration_cov_3x3,
)
from cctv_geometry_3d import (  # noqa: E402
    CCTVGroundPlaneLocalizer,
    tilt_from_floor_normal,
)
from conformal_3d_ellipsoid import MondrianConformal3DCalibrator  # noqa: E402
from static_elevation_prior import StaticRoomElevationPrior  # noqa: E402

# Default frozen production weights (read-only)
DEFAULT_YOLO_768 = (
    ROOT / "experiments" / "cv_book_2d" / "output" / "mixed_int8_models" / "v6_soup_a50_M3_StemAndHeadFP32.onnx"
)
DEFAULT_YOLO_384 = (
    ROOT / "experiments" / "cv_book_2d" / "output" / "mixed_int8_models" / "v6_soup_a50_384_M3_StemAndHeadFP32.onnx"
)
DEFAULT_STAGE2_MICRO = LOCALIZER_DIR / "weights" / "stage2_roi_verifier_micro_v2.onnx"
DEFAULT_DSNT_V8B = LOCALIZER_DIR / "weights" / "v8_dsnt_pw_compact.onnx"
DEFAULT_LIFTING_COMPACT = LOCALIZER_DIR / "weights" / "cctv_lifting_head_ctx_hetero_compact.npz"
DEFAULT_CONFORMAL_V2 = LOCALIZER_DIR / "weights" / "mondrian_conformal_3d_v2.json"

HF_CACHE_DAV2 = r"C:\Users\Hp\.cache\huggingface\hub"
HF_HOME_MOGE = r"D:\LAB\.hf_cache"


def _resolve_path(path_str: Optional[str], base_dir: Path) -> Optional[Path]:
    if not path_str:
        return None
    p = Path(path_str)
    if p.is_absolute():
        return p
    cand_base = base_dir / p
    if cand_base.exists():
        return cand_base
    cand_root = ROOT / p
    if cand_root.exists():
        return cand_root
    return cand_base


def _imread_unicode(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img


def _refine_grout_dark(gray_img: np.ndarray, u0: float, v0: float, rad: int = 8) -> Tuple[float, float]:
    H, W = gray_img.shape[:2]
    x0, x1 = max(0, int(u0 - rad)), min(W, int(u0 + rad + 1))
    y0, y1 = max(0, int(v0 - rad)), min(H, int(v0 + rad + 1))
    patch = cv2.GaussianBlur(gray_img[y0:y1, x0:x1], (3, 3), 0.7)
    bg_p = cv2.GaussianBlur(patch, (13, 13), 3.5)
    sig = np.clip(bg_p - patch, 0.0, None)
    rp, cp = sig.mean(axis=1), sig.mean(axis=0)

    def _smax(prof: np.ndarray) -> float:
        i = int(np.argmax(prof))
        if 0 < i < len(prof) - 1:
            a, b, c = float(prof[i - 1]), float(prof[i]), float(prof[i + 1])
            d = a - 2.0 * b + c
            if abs(d) > 1e-6:
                return i + 0.5 * (a - c) / d
        return float(i)

    return float(x0 + _smax(cp)), float(y0 + _smax(rp))


def _ray_intersect_z_world(
    uv_px: Sequence[float],
    K: np.ndarray,
    dist: Optional[np.ndarray],
    R_wc: Sequence[Sequence[float]] | np.ndarray,
    C_w: Sequence[float] | np.ndarray,
    z_world: float = 0.0,
    undistort: bool = True,
) -> np.ndarray:
    u, v = float(uv_px[0]), float(uv_px[1])
    K_mat = np.asarray(K, dtype=np.float64).reshape(3, 3)
    R_mat = np.asarray(R_wc, dtype=np.float64).reshape(3, 3)
    C_vec = np.asarray(C_w, dtype=np.float64).reshape(3)
    if undistort and dist is not None and float(np.linalg.norm(dist)) > 1e-12:
        und = cv2.undistortPoints(np.array([[[u, v]]], dtype=np.float64), K_mat, np.asarray(dist, dtype=np.float64)).reshape(2)
        ray_c = np.array([und[0], und[1], 1.0], dtype=np.float64)
    else:
        ray_c = np.linalg.inv(K_mat) @ np.array([u, v, 1.0], dtype=np.float64)
    ray_w = R_mat.T @ ray_c
    denom = float(ray_w[2])
    if abs(denom) < 1e-6:
        denom = -1e-6
    lam = (float(z_world) - float(C_vec[2])) / denom
    return C_vec + lam * ray_w


def _project_world_to_undist_uv(
    P_w: np.ndarray,
    K: np.ndarray,
    R_c_from_w: np.ndarray,
    t_c_from_w: np.ndarray,
) -> Tuple[float, float]:
    P_c = R_c_from_w @ np.asarray(P_w, dtype=np.float64).reshape(3) + np.asarray(t_c_from_w, dtype=np.float64).reshape(3)
    z = max(float(P_c[2]), 1e-6)
    u = float(K[0, 0] * (P_c[0] / z) + K[0, 2])
    v = float(K[1, 1] * (P_c[1] / z) + K[1, 2])
    return u, v


# ---------------------------------------------------------------------------
# 1. Flexible Calibration (saved / floor_tiles / checkerboard 5-fold / geocalib)
# ---------------------------------------------------------------------------

def calibrate_checkerboard_5fold(
    cb_dir: Path,
    pattern_str: str = "9x6",
    square_size_m: float = 0.03,
    n_folds: int = 5,
) -> Dict[str, Any]:
    """Run Gold-K checkerboard calibration with 5-fold cross-validation."""
    from calibrate_camera import CHESSBOARD_PATTERNS, IMAGE_EXTS, collect_corner_observations

    if pattern_str in CHESSBOARD_PATTERNS:
        pattern_size = CHESSBOARD_PATTERNS[pattern_str]
    else:
        cols_s, rows_s = pattern_str.lower().split("x")
        pattern_size = (int(cols_s), int(rows_s))

    img_paths = sorted(
        p for p in cb_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not img_paths:
        raise FileNotFoundError(f"No checkerboard images found in {cb_dir}")

    objpoints, imgpoints, img_sizes, accepted = collect_corner_observations(
        img_paths, pattern_size, verbose=False
    )
    n_ok = len(objpoints)
    if n_ok < 3:
        raise ValueError(f"Need >= 3 valid checkerboard views, got {n_ok} in {cb_dir}")

    # Scale object points to meters
    objpoints_m = [op * float(square_size_m) for op in objpoints]
    W, H = img_sizes[0]

    # Full fit
    rms_full, K_full, dist_full, _, _ = cv2.calibrateCamera(
        objpoints_m, imgpoints, (W, H), None, None
    )

    # K-fold CV
    k_eff = min(int(n_folds), n_ok)
    fold_rmses: List[float] = []
    if k_eff >= 2:
        indices = np.arange(n_ok)
        folds = np.array_split(indices, k_eff)
        for fi in range(k_eff):
            val_idx = set(int(x) for x in folds[fi])
            tr_obj = [objpoints_m[i] for i in range(n_ok) if i not in val_idx]
            tr_img = [imgpoints[i] for i in range(n_ok) if i not in val_idx]
            if len(tr_obj) < 2:
                continue
            _, K_f, dist_f, _, _ = cv2.calibrateCamera(tr_obj, tr_img, (W, H), None, None)
            sq_errs: List[float] = []
            for vi in val_idx:
                ok_pnp, rv, tv = cv2.solvePnP(objpoints_m[vi], imgpoints[vi], K_f, dist_f)
                if not ok_pnp:
                    continue
                proj, _ = cv2.projectPoints(objpoints_m[vi], rv, tv, K_f, dist_f)
                diff = proj.reshape(-1, 2) - imgpoints[vi].reshape(-1, 2)
                sq_errs.extend(np.sum(diff * diff, axis=1).tolist())
            if sq_errs:
                fold_rmses.append(float(math.sqrt(np.mean(sq_errs))))

    return {
        "K": np.asarray(K_full, dtype=np.float64),
        "dist": np.asarray(dist_full, dtype=np.float64).reshape(-1),
        "image_size": (int(W), int(H)),
        "n_images_total": len(img_paths),
        "n_images_used": n_ok,
        "full_reproj_rmse_px": float(rms_full),
        "cv_reproj_rmse_px": float(np.mean(fold_rmses)) if fold_rmses else float(rms_full),
        "cv_fold_rmses_px": [round(x, 4) for x in fold_rmses],
    }


def _solve_floor_pnp_with_known_K(
    markers: Sequence[Dict[str, Any]],
    K: np.ndarray,
    dist: np.ndarray,
) -> Dict[str, Any]:
    obj_pts = np.array([m["gt_xyz_m"] for m in markers], dtype=np.float64).reshape(-1, 3)
    img_pts = np.array([m["uv_px"] for m in markers], dtype=np.float64).reshape(-1, 2)
    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise RuntimeError("solvePnP failed with Gold-K checkerboard intrinsics.")
    R_cw, _ = cv2.Rodrigues(rvec)
    t_cw = tvec.reshape(3)
    C_w = -R_cw.T @ t_cw
    n_cam = R_cw[:, 2]
    n_cam = n_cam / max(float(np.linalg.norm(n_cam)), 1e-12)
    if n_cam[1] > 0.0:
        n_cam = -n_cam
    pitch_deg, roll_deg = tilt_from_floor_normal(n_cam)
    proj, _ = cv2.projectPoints(obj_pts.reshape(-1, 1, 3), rvec, tvec, K, dist)
    err = proj.reshape(-1, 2) - img_pts
    rmse = float(math.sqrt(np.mean(np.sum(err * err, axis=1))))
    return {
        "method": "pnp_gold_k",
        "self_calib": False,
        "R_c_from_w": R_cw,
        "R_w_from_c": R_cw.T,
        "t_c_from_w": t_cw,
        "C_w": C_w,
        "n_cam": n_cam,
        "pitch_deg": float(pitch_deg),
        "roll_deg": float(roll_deg),
        "reproj_rmse_px": rmse,
    }


def _parse_floor_markers(
    calib_spec: Dict[str, Any],
    bg_img: Optional[np.ndarray],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Parse floor_corners into (all_markers, fast_subset_markers)."""
    tile_size_m = float(calib_spec.get("tile_size_m", 0.0))
    refine = bool(calib_spec.get("refine_dark_grout", False))
    gray = cv2.cvtColor(bg_img, cv2.COLOR_BGR2GRAY).astype(np.float32) if (refine and bg_img is not None) else None

    all_markers: List[Dict[str, Any]] = []
    for i, c in enumerate(calib_spec.get("floor_corners", []), start=1):
        cid = str(c.get("id", f"C{i}"))
        u, v = float(c["uv_px"][0]), float(c["uv_px"][1])
        if gray is not None:
            u, v = _refine_grout_dark(gray, u, v, rad=int(calib_spec.get("grout_refine_rad", 8)))
        if "gt_xyz_m" in c:
            xyz = [float(x) for x in c["gt_xyz_m"]]
        else:
            gx, gy = float(c["grid_xy"][0]), float(c["grid_xy"][1])
            xyz = [gx * tile_size_m, gy * tile_size_m, 0.0]
        all_markers.append({"id": cid, "uv_px": [u, v], "gt_xyz_m": xyz})

    fast_ids = set(str(x) for x in calib_spec.get("fast_subset_ids", []))
    fast_markers = [m for m in all_markers if m["id"] in fast_ids] if fast_ids else []
    return all_markers, fast_markers


def calibrate_scene(
    scene: Dict[str, Any],
    base_dir: Path,
    *,
    calib_mode_override: str = "auto",
    checkerboard_dir_override: Optional[str] = None,
    checkerboard_pattern: str = "9x6",
    checkerboard_square_m: float = 0.03,
    geocalib_weights: str = "distorted",
    geocalib_model: str = "simple_radial",
    device: str = "cpu",
) -> Dict[str, Any]:
    """Calibrate one scene using saved JSON, floor tiles, checkerboard Gold-K, or GeoCalib."""
    calib_spec = scene.get("calibration", {})
    bg_path = _resolve_path(scene.get("bg_image") or scene.get("prefire_bg_image"), base_dir)
    if bg_path is None or not bg_path.exists():
        raise FileNotFoundError(f"Scene {scene['scene_id']}: missing bg_image / prefire_bg_image")
    bg_img = _imread_unicode(bg_path)
    H, W = bg_img.shape[:2]

    mode = calib_mode_override if calib_mode_override != "auto" else str(calib_spec.get("mode", "floor_tiles"))
    cb_dir_str = checkerboard_dir_override or calib_spec.get("checkerboard_dir")
    if calib_mode_override == "auto" and cb_dir_str:
        cb_p = _resolve_path(cb_dir_str, base_dir)
        if cb_p is not None and cb_p.exists():
            mode = "checkerboard"

    h_gt = calib_spec.get("camera_height_gt_m")
    h_gt_f = float(h_gt) if h_gt is not None else None
    floor_mae_cm: Optional[float] = None
    floor_max_cm: Optional[float] = None
    extra_diag: Dict[str, Any] = {}
    sigma_f_rel = 0.0

    if mode == "saved":
        saved_p = _resolve_path(calib_spec.get("calib_json"), base_dir)
        if saved_p is None or not saved_p.exists():
            raise FileNotFoundError(f"Saved calib_json not found for scene {scene['scene_id']}: {saved_p}")
        raw = json.loads(saved_p.read_text(encoding="utf-8"))
        K = np.asarray(raw["K"], dtype=np.float64).reshape(3, 3)
        dist = np.asarray(raw.get("dist", raw.get("dist_coeffs", np.zeros(5))), dtype=np.float64).reshape(-1)
        R_cw = np.asarray(raw["R_c_from_w"], dtype=np.float64).reshape(3, 3)
        t_cw = np.asarray(raw["t_c_from_w"], dtype=np.float64).reshape(3)
        C_w = np.asarray(raw.get("C_w", -R_cw.T @ t_cw), dtype=np.float64).reshape(3)
        n_cam = np.asarray(raw.get("n_cam", R_cw[:, 2]), dtype=np.float64).reshape(3)
        n_cam = n_cam / max(float(np.linalg.norm(n_cam)), 1e-12)
        if n_cam[1] > 0:
            n_cam = -n_cam
        pitch_deg = float(raw.get("pitch_deg", tilt_from_floor_normal(n_cam)[0]))
        roll_deg = float(raw.get("roll_deg", tilt_from_floor_normal(n_cam)[1]))
        reproj_rmse = float(raw.get("reproj_rmse_px", 0.0))
        calib_cov = np.asarray(raw["calib_cov_3x3"], dtype=np.float64).reshape(3, 3) if "calib_cov_3x3" in raw else np.diag([math.radians(1.0)**2, math.radians(1.0)**2, 0.03**2])
        info = {
            "method": "saved_json",
            "R_c_from_w": R_cw,
            "R_w_from_c": R_cw.T,
            "t_c_from_w": t_cw,
            "C_w": C_w,
            "n_cam": n_cam,
            "pitch_deg": pitch_deg,
            "roll_deg": roll_deg,
            "reproj_rmse_px": reproj_rmse,
        }
        floor_mae_cm = raw.get("floor_mae_cm")
        floor_max_cm = raw.get("floor_max_cm")

    elif mode == "geocalib":
        from geocalib_zero_target import calibrate_from_geocalib

        gc_res = calibrate_from_geocalib(
            bg_img,
            height_m=h_gt_f,
            camera_model=geocalib_model,
            weights=geocalib_weights,
            device=device,
        )
        K = np.asarray(gc_res["K"], dtype=np.float64).reshape(3, 3)
        dist = np.asarray(gc_res["dist_coeffs"], dtype=np.float64).reshape(-1)
        n_cam = np.asarray(gc_res["n_cam"], dtype=np.float64).reshape(3)
        h_cam = float(gc_res["height_m"])
        pitch_deg = float(gc_res["pitch_deg"])
        roll_deg = float(gc_res["roll_deg"])
        calib_cov = np.asarray(gc_res["calib_cov"], dtype=np.float64).reshape(3, 3)
        sigma_f_rel = float(gc_res.get("sigma_f_rel", 0.0))

        # Construct a canonical camera-anchored world frame (Z_w = 0 floor, camera at [0, 0, h_cam])
        z_axis_c = n_cam / max(float(np.linalg.norm(n_cam)), 1e-12)
        if z_axis_c[1] > 0:
            z_axis_c = -z_axis_c
        # Build right-handed R_c_from_w where column 2 is upward floor normal in camera frame
        ref_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        x_axis_c = ref_x - float(np.dot(ref_x, z_axis_c)) * z_axis_c
        x_axis_c /= max(float(np.linalg.norm(x_axis_c)), 1e-12)
        y_axis_c = np.cross(z_axis_c, x_axis_c)
        R_cw = np.column_stack([x_axis_c, y_axis_c, z_axis_c])
        C_w = np.array([0.0, 0.0, h_cam], dtype=np.float64)
        t_cw = -R_cw @ C_w
        info = {
            "method": "geocalib",
            "R_c_from_w": R_cw,
            "R_w_from_c": R_cw.T,
            "t_c_from_w": t_cw,
            "C_w": C_w,
            "n_cam": n_cam,
            "pitch_deg": pitch_deg,
            "roll_deg": roll_deg,
            "reproj_rmse_px": 0.0,
            "sigma_f_rel": sigma_f_rel,
        }
        extra_diag["geocalib"] = {
            "weights": geocalib_weights,
            "camera_model": geocalib_model,
            "mode": gc_res.get("geocalib_mode"),
            "sigma_f_rel": round(sigma_f_rel, 4),
            "infer_time_sec": round(float(gc_res.get("infer_time_sec", 0.0)), 3),
        }

    elif mode == "checkerboard":
        cb_p = _resolve_path(cb_dir_str, base_dir)
        if cb_p is None or not cb_p.exists():
            raise FileNotFoundError(f"Checkerboard directory not found: {cb_dir_str}")
        cb_res = calibrate_checkerboard_5fold(
            cb_p,
            pattern_str=str(calib_spec.get("checkerboard_pattern", checkerboard_pattern)),
            square_size_m=float(calib_spec.get("checkerboard_square_m", checkerboard_square_m)),
        )
        K = cb_res["K"]
        dist = cb_res["dist"]
        extra_diag["checkerboard_5fold_cv"] = {
            "n_images_total": cb_res["n_images_total"],
            "n_images_used": cb_res["n_images_used"],
            "full_reproj_rmse_px": round(cb_res["full_reproj_rmse_px"], 4),
            "cv_reproj_rmse_px": round(cb_res["cv_reproj_rmse_px"], 4),
            "cv_fold_rmses_px": cb_res["cv_fold_rmses_px"],
        }
        all_markers, fast_markers = _parse_floor_markers(calib_spec, bg_img)
        if len(all_markers) < 4:
            raise ValueError(f"Checkerboard mode needs >= 4 floor_corners in manifest to anchor extrinsics, got {len(all_markers)}")
        info = _solve_floor_pnp_with_known_K(all_markers, K, dist)
        calib_cov = compute_calibration_cov_3x3(info, K, all_markers, sigma_click_px=1.0, dist=dist)
        eval_markers = [m for m in all_markers if m["id"] not in {x["id"] for x in fast_markers}] if fast_markers else all_markers
        errs_m = [
            float(np.linalg.norm(_ray_intersect_z_world(m["uv_px"], K, dist, info["R_c_from_w"], info["C_w"], 0.0, True) - np.asarray(m["gt_xyz_m"])))
            for m in eval_markers
        ]
        floor_mae_cm = float(np.mean(errs_m) * 100.0)
        floor_max_cm = float(np.max(errs_m) * 100.0)

    else:  # "floor_tiles"
        all_markers, fast_markers = _parse_floor_markers(calib_spec, bg_img)
        if len(all_markers) < 4:
            raise ValueError(f"floor_tiles mode needs >= 4 floor_corners, got {len(all_markers)}")
        solve_k1 = bool(calib_spec.get("solve_k1", True))
        K, dist, info = rgeom.self_calibrate_from_floor_plane(all_markers, (W, H), solve_k1=solve_k1)
        calib_cov = compute_calibration_cov_3x3(info, K, all_markers, sigma_click_px=1.0, dist=dist)

        # Evaluate held-out floor error using fast 6-corner subset if provided, else in-sample
        if len(fast_markers) >= 4 and len(fast_markers) < len(all_markers):
            K_fast, dist_fast, info_fast = rgeom.self_calibrate_from_floor_plane(fast_markers, (W, H), solve_k1=solve_k1)
            fast_id_set = {m["id"] for m in fast_markers}
            held_out = [m for m in all_markers if m["id"] not in fast_id_set]
            ho_errs = [
                float(np.linalg.norm(_ray_intersect_z_world(m["uv_px"], K_fast, dist_fast, info_fast["R_c_from_w"], info_fast["C_w"], 0.0, True) - np.asarray(m["gt_xyz_m"])))
                for m in held_out
            ]
            floor_mae_cm = float(np.mean(ho_errs) * 100.0)
            floor_max_cm = float(np.max(ho_errs) * 100.0)
            extra_diag["fast_subset_calib"] = {
                "n_corners": len(fast_markers),
                "n_held_out": len(held_out),
                "f_px": round(float(K_fast[0, 0]), 2),
                "k1": round(float(dist_fast[0]), 5),
                "h_cam_m": round(float(info_fast["C_w"][2]), 4),
                "reproj_rmse_px": round(float(info_fast["reproj_rmse_px"]), 3),
                "held_out_floor_mae_cm": round(floor_mae_cm, 3),
                "held_out_floor_max_cm": round(floor_max_cm, 3),
            }
        else:
            in_errs = [
                float(np.linalg.norm(_ray_intersect_z_world(m["uv_px"], K, dist, info["R_c_from_w"], info["C_w"], 0.0, True) - np.asarray(m["gt_xyz_m"])))
                for m in all_markers
            ]
            floor_mae_cm = float(np.mean(in_errs) * 100.0)
            floor_max_cm = float(np.max(in_errs) * 100.0)

    C_w = np.asarray(info["C_w"], dtype=np.float64).reshape(3)
    R_cw = np.asarray(info["R_c_from_w"], dtype=np.float64).reshape(3, 3)
    t_cw = np.asarray(info["t_c_from_w"], dtype=np.float64).reshape(3)
    n_cam = np.asarray(info["n_cam"], dtype=np.float64).reshape(3)
    h_cam = float(C_w[2])
    h_err_cm = round(abs(h_cam - h_gt_f) * 100.0, 2) if h_gt_f is not None else None

    return {
        "mode": mode,
        "image_size": (W, H),
        "K": K,
        "dist": dist,
        "R_c_from_w": R_cw,
        "t_c_from_w": t_cw,
        "C_w": C_w,
        "n_cam": n_cam,
        "h_cam_m": h_cam,
        "h_cam_gt_m": h_gt_f,
        "h_cam_err_cm": h_err_cm,
        "pitch_deg": float(info["pitch_deg"]),
        "roll_deg": float(info["roll_deg"]),
        "f_px": float(K[0, 0]),
        "k1": float(dist[0]) if dist.size > 0 else 0.0,
        "reproj_rmse_px": float(info.get("reproj_rmse_px", 0.0)),
        "floor_mae_cm": round(floor_mae_cm, 3) if floor_mae_cm is not None else None,
        "floor_max_cm": round(floor_max_cm, 3) if floor_max_cm is not None else None,
        "calib_cov": calib_cov,
        "sigma_f_rel": float(sigma_f_rel),
        "extra_diag": extra_diag,
    }


# ---------------------------------------------------------------------------
# 2. 1-Shot H_bg Prior Caching (MoGe-2 ViT-L/S, DAv2-Rel, DepthART)
# ---------------------------------------------------------------------------

def _build_prior_dav2_rel(
    img_undist_bgr: np.ndarray,
    K: np.ndarray,
    h_cam: float,
    n_cam: np.ndarray,
    *,
    device: str = "cpu",
    save_path: Optional[Path] = None,
) -> Tuple[StaticRoomElevationPrior, float]:
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    model_id = "depth-anything/Depth-Anything-V2-Small-hf"
    processor = AutoImageProcessor.from_pretrained(model_id, cache_dir=HF_CACHE_DAV2, local_files_only=True)
    model = AutoModelForDepthEstimation.from_pretrained(model_id, cache_dir=HF_CACHE_DAV2, local_files_only=True).to(device).eval()

    H, W = img_undist_bgr.shape[:2]
    pil = Image.fromarray(cv2.cvtColor(img_undist_bgr, cv2.COLOR_BGR2RGB))
    inputs = processor(images=pil, return_tensors="pt").to(device)
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model(**inputs)
        pred = torch.nn.functional.interpolate(
            out.predicted_depth.unsqueeze(1), size=(H, W), mode="bicubic", align_corners=False
        ).squeeze().detach().cpu().numpy().astype(np.float32)
    dt = float(time.perf_counter() - t0)

    prior = StaticRoomElevationPrior.from_raw_depth_map(
        raw_map=pred,
        K=K,
        height_m=float(h_cam),
        n_cam=n_cam,
        is_disparity=True,
        backend_name="DAv2-Rel-S",
        build_plane_instances=True,
    )
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        prior.save(save_path)
    return prior, dt


def load_or_build_prior(
    backend_key: str,
    prefire_bg_und: np.ndarray,
    calib: Dict[str, Any],
    scene: Dict[str, Any],
    base_dir: Path,
    *,
    force_rebuild: bool = False,
    device: str = "cpu",
) -> Tuple[StaticRoomElevationPrior, float, str]:
    """Load cached H_bg prior .npz if available, else build 1-shot and cache it."""
    key = backend_key.strip().lower()
    cache_map = scene.get("prior_cache_map", {})
    explicit_cache = _resolve_path(cache_map.get(key), base_dir) if key in cache_map else None

    if explicit_cache is not None and explicit_cache.exists() and not force_rebuild:
        t0 = time.perf_counter()
        pr = StaticRoomElevationPrior.load(explicit_cache)
        return pr, float(time.perf_counter() - t0), f"cached:{explicit_cache.name}"

    cache_dir = _resolve_path(scene.get("prior_cache_dir", "priors"), base_dir) or (base_dir / "priors")
    cache_dir.mkdir(parents=True, exist_ok=True)
    save_p = explicit_cache if explicit_cache is not None else (cache_dir / f"{scene['scene_id']}_{key}_prefire_bg.npz")

    if save_p.exists() and not force_rebuild:
        t0 = time.perf_counter()
        pr = StaticRoomElevationPrior.load(save_p)
        return pr, float(time.perf_counter() - t0), f"cached:{save_p.name}"

    K = calib["K"]
    h_cam = calib["h_cam_m"]
    n_cam = calib["n_cam"]

    if key in ("moge2_vitl", "moge2_vits", "moge2_vitb"):
        alias = key.split("_")[1]
        pr, dt = build_prior_moge2(
            prefire_bg_und, K, h_cam, n_cam, model_id=alias, device=device, hf_home=HF_HOME_MOGE, save_path=save_p
        )
        return pr, dt, f"built:{save_p.name}"
    if key == "dav2_rel":
        pr, dt = _build_prior_dav2_rel(prefire_bg_und, K, h_cam, n_cam, device=device, save_path=save_p)
        return pr, dt, f"built:{save_p.name}"
    if key == "depthart":
        pr, dt = build_prior_depthart(prefire_bg_und, K, h_cam, n_cam, device=device, save_path=save_p)
        return pr, dt, f"built:{save_p.name}"
    raise ValueError(f"Unsupported prior backend: {backend_key!r}")


# ---------------------------------------------------------------------------
# 3. Pipeline Factory (Preset q3_default vs q4_edge_dtaci)
# ---------------------------------------------------------------------------

def build_4layer_pipeline(
    preset: str,
    calib: Dict[str, Any],
    elevation_prior: Optional[StaticRoomElevationPrior],
    bg_und: Optional[np.ndarray],
    *,
    yolo_768: Path = DEFAULT_YOLO_768,
    yolo_384: Path = DEFAULT_YOLO_384,
    stage2_onnx: Path = DEFAULT_STAGE2_MICRO,
    dsnt_onnx: Path = DEFAULT_DSNT_V8B,
    lifting_npz: Path = DEFAULT_LIFTING_COMPACT,
    conformal_json: Path = DEFAULT_CONFORMAL_V2,
) -> Tuple[Any, Dict[str, Any]]:
    """Instantiate FireCCTV4LayerPipeline cleanly for q3_default or q4_edge_dtaci."""
    from cctv_4layer_pipeline import (
        AdaptiveLayer1Config,
        CameraCalibrationProfile,
        FireCCTV4LayerPipeline,
    )
    from dsnt_uncertainty import DSNTUncertaintyEstimator
    from static_bg_foreground_gate import StaticBackgroundForegroundGate
    from temporal_layer4 import Layer4Config

    cam_prof = CameraCalibrationProfile(
        K=calib["K"],
        height_m=float(calib["h_cam_m"]),
        pitch_deg=float(calib["pitch_deg"]),
        roll_deg=float(calib["roll_deg"]),
        n_cam=calib["n_cam"],
        R_world_to_camera=calib["R_c_from_w"],
        camera_position=calib["C_w"],
        dist_coeffs=None,
        calib_cov=calib["calib_cov"],
    )

    l4_fields = {f.name for f in dataclasses.fields(Layer4Config)}
    l4_kwargs: Dict[str, Any] = {"calib_cov": calib["calib_cov"]}
    if "sigma_f_rel" in l4_fields:
        l4_kwargs["sigma_f_rel"] = float(calib.get("sigma_f_rel", 0.0))

    preset_meta: Dict[str, Any] = {"requested_preset": preset, "q4_features_active": False}

    if preset == "q4_edge_dtaci":
        # Adaptive Layer 1 config: use edge_q4() if available
        if hasattr(AdaptiveLayer1Config, "edge_q4"):
            adaptive_cfg = AdaptiveLayer1Config.edge_q4()
            preset_meta["adaptive_preset"] = "edge_q4"
        else:
            adaptive_cfg = AdaptiveLayer1Config.fast_edge_cpu()
            preset_meta["adaptive_preset"] = "fast_edge_cpu_fallback"

        # Layer 4 config: use production_cctv_q4 or enable_sr_ac3d/enable_dtaci if available
        if hasattr(Layer4Config, "production_cctv_q4"):
            sig = inspect.signature(Layer4Config.production_cctv_q4)
            pq4_kwargs = {k: v for k, v in l4_kwargs.items() if k in sig.parameters}
            l4_cfg = Layer4Config.production_cctv_q4(**pq4_kwargs)
            preset_meta["layer4_preset"] = "production_cctv_q4"
            preset_meta["q4_features_active"] = True
        else:
            if "enable_sr_ac3d" in l4_fields:
                l4_kwargs["enable_sr_ac3d"] = True
                preset_meta["q4_features_active"] = True
            if "enable_dtaci" in l4_fields:
                l4_kwargs["enable_dtaci"] = True
                preset_meta["q4_features_active"] = True
            l4_cfg = Layer4Config(**l4_kwargs)
            preset_meta["layer4_preset"] = "layer4_kwargs"
    else:
        adaptive_cfg = AdaptiveLayer1Config.fast_edge_cpu()
        l4_cfg = Layer4Config(**l4_kwargs)
        preset_meta["adaptive_preset"] = "fast_edge_cpu"
        preset_meta["layer4_preset"] = "q3_default"

    fg_gate = StaticBackgroundForegroundGate(bg_und) if bg_und is not None else None
    dsnt = DSNTUncertaintyEstimator(str(dsnt_onnx), refine_blend=1.0, adaptive_scale_gate=True) if dsnt_onnx.exists() else None

    pipe = FireCCTV4LayerPipeline(
        onnx_path=yolo_768,
        fast_onnx_path=yolo_384 if yolo_384.exists() else None,
        fast_imgsz=384,
        imgsz=768,
        camera=cam_prof,
        lifting_weights=lifting_npz if lifting_npz.exists() else None,
        elevation_prior=elevation_prior,
        foreground_gate=fg_gate,
        roi_verifier_path=stage2_onnx if stage2_onnx.exists() else None,
        dsnt_estimator=dsnt,
        layer4_cfg=l4_cfg,
        adaptive_cfg=adaptive_cfg,
        conformal_calibrator_path=conformal_json if conformal_json.exists() else None,
    )
    return pipe, preset_meta


# ---------------------------------------------------------------------------
# 4. Scene Evaluation (ArUco static + Idle video + Active Fire video)
# ---------------------------------------------------------------------------

def evaluate_aruco_markers(
    scene: Dict[str, Any],
    calib: Dict[str, Any],
    prior: StaticRoomElevationPrior,
    base_dir: Path,
    *,
    preset: str = "q3_default",
) -> Optional[Dict[str, Any]]:
    markers = scene.get("aruco_markers", [])
    if not markers:
        return None

    K = calib["K"]
    dist = calib["dist"]
    R_cw = calib["R_c_from_w"]
    t_cw = calib["t_c_from_w"]
    C_w = calib["C_w"]
    n_cam = calib["n_cam"]
    h_cam = calib["h_cam_m"]

    cal = MondrianConformal3DCalibrator.load_json(DEFAULT_CONFORMAL_V2)
    if preset == "q4_edge_dtaci" and hasattr(cal, "with_sr_ac3d"):
        cal = cal.with_sr_ac3d(True)

    loc = CCTVGroundPlaneLocalizer(
        height_m=h_cam,
        K=K,
        n_cam=n_cam,
        min_grazing_cos=1e-4,
        lifting_head=None,
        elevation_prior=prior,
        calib_cov=calib["calib_cov"],
        conformal_calibrator=cal,
        conformal_alpha=0.05,
        use_fullstack_cov=True,
        sigma_f_rel=float(calib.get("sigma_f_rel", 0.0)),
    )
    cov_2d = np.diag([1.0, 1.0])

    rows: List[Dict[str, Any]] = []
    errs_3d, dh_errs, hits, vols = [], [], [], []
    for m in markers:
        uv_raw = m.get("uv_ctr")
        gt_w = np.asarray(m["P_w_aruco"], dtype=np.float64)
        z_gt = float(m.get("z_gt_m", gt_w[2]))
        if uv_raw is not None:
            uu, vv = rgeom.undistort_uv(tuple(uv_raw), K, dist)
        else:
            uu, vv = _project_world_to_undist_uv(gt_w, K, R_cw, t_cw)
        gt_cam = R_cw @ gt_w + t_cw

        res = loc.localize(float(uu), float(vv), use_temporal_filter=False, cov_2d_px=cov_2d)
        if res is None or res.xyz_cam is None:
            continue
        pred_w = C_w + R_cw.T @ np.asarray(res.xyz_cam, dtype=np.float64)
        err_3d = float(np.linalg.norm(pred_w - gt_w))
        dh = abs(float(res.z_elev_m) - z_gt)
        ell = res.conformal_ellipsoid
        hit = bool(ell.contains(gt_cam)) if ell is not None else None
        vol = float(ell.volume_m3) if ell is not None else None

        errs_3d.append(err_3d)
        dh_errs.append(dh)
        if hit is not None:
            hits.append(hit)
        if vol is not None:
            vols.append(vol)
        rows.append({
            "label": str(m.get("label", "marker")),
            "z_gt_m": z_gt,
            "z_pred_m": round(float(res.z_elev_m), 4),
            "abs_dh_cm": round(dh * 100.0, 2),
            "err_3d_cm": round(err_3d * 100.0, 2),
            "conf95_hit": hit,
            "vol_m3": round(vol, 5) if vol is not None else None,
        })

    return {
        "n_markers": len(rows),
        "mae_3d_cm": round(float(np.mean(errs_3d) * 100.0), 2) if errs_3d else None,
        "height_mae_cm": round(float(np.mean(dh_errs) * 100.0), 2) if dh_errs else None,
        "conf95_cov_pct": round(100.0 * sum(hits) / len(hits), 1) if hits else None,
        "med_vol_m3": round(float(np.median(vols)), 5) if vols else None,
        "markers": rows,
    }


def evaluate_idle_video(
    video_path: Path,
    bg_und: np.ndarray,
    calib: Dict[str, Any],
    preset: str,
    map1: Optional[np.ndarray],
    map2: Optional[np.ndarray],
    *,
    max_frames: int = 0,
) -> Dict[str, Any]:
    pipe, preset_meta = build_4layer_pipeline(preset, calib, elevation_prior=None, bg_und=bg_und)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open idle video: {video_path}")

    n_frames = 0
    t_pipe = 0.0
    confirmed_fp = 0
    candidate_frames = 0
    max_conf = 0.0

    while True:
        ok, fr = cap.read()
        if not ok:
            break
        n_frames += 1
        fr_u = cv2.remap(fr, map1, map2, cv2.INTER_LINEAR) if (map1 is not None and map2 is not None) else fr
        t0 = time.perf_counter()
        outs = pipe.process_frame(fr_u)
        t_pipe += time.perf_counter() - t0
        for o in outs:
            if o.detection is not None and float(o.detection.conf) > max_conf:
                max_conf = float(o.detection.conf)
            if o.alert:
                confirmed_fp += 1
            else:
                candidate_frames += 1
        if max_frames > 0 and n_frames >= max_frames:
            break
    cap.release()

    return {
        "video": video_path.name,
        "preset_meta": preset_meta,
        "idle_total_frames": n_frames,
        "idle_fp_count": confirmed_fp,
        "candidate_only_frames": candidate_frames,
        "max_conf_seen": round(max_conf, 4),
        "idle_cpu_fps": round(n_frames / max(t_pipe, 1e-6), 2),
        "avg_ms_per_frame": round(1000.0 * t_pipe / max(n_frames, 1), 2),
        "adaptive_gate_stats": pipe.adaptive_gate.stats if pipe.adaptive_gate is not None else {},
    }


def evaluate_fire_video(
    frames_und: List[np.ndarray],
    fps_vid: float,
    prefire_bg_und: np.ndarray,
    calib: Dict[str, Any],
    prior: StaticRoomElevationPrior,
    preset: str,
    *,
    fire_gt_xyz_m: Optional[Sequence[float]] = None,
    steady_start_s: Optional[float] = None,
    active_fire_start_s: float = 0.0,
) -> Dict[str, Any]:
    pipe, preset_meta = build_4layer_pipeline(preset, calib, elevation_prior=prior, bg_und=prefire_bg_und)

    gt_w = np.asarray(fire_gt_xyz_m, dtype=np.float64).reshape(3) if fire_gt_xyz_m is not None else None
    gt_cam = (calib["R_c_from_w"] @ gt_w + calib["t_c_from_w"]) if gt_w is not None else None
    gt_uv = _project_world_to_undist_uv(gt_w, calib["K"], calib["R_c_from_w"], calib["t_c_from_w"]) if gt_w is not None else None

    n_frames = len(frames_und)
    n_active_window = 0
    n_det_frames = 0
    n_alert_frames = 0
    first_alert_s: Optional[float] = None

    px_errs: List[float] = []
    errs_3d: List[float] = []
    errs_3d_steady: List[float] = []
    dh_errs: List[float] = []
    hits_all: List[bool] = []
    hits_steady: List[bool] = []
    vols_all: List[float] = []
    vols_steady: List[float] = []
    dtaci_qs: List[float] = []
    sources: Dict[str, int] = {}
    strata: Dict[str, int] = {}

    t0 = time.perf_counter()
    for idx, fr in enumerate(frames_und):
        ts = idx / max(fps_vid, 1e-6)
        in_active = ts >= float(active_fire_start_s)
        if in_active:
            n_active_window += 1

        outs = pipe.process_frame(fr)
        if not outs:
            continue

        has_det = any(o.detection is not None for o in outs)
        if has_det and in_active:
            n_det_frames += 1

        for o in outs:
            if o.detection is not None and gt_uv is not None:
                # Track base pixel error on steady frames (or all frames if no steady_start_s)
                if steady_start_s is None or ts >= float(steady_start_s):
                    px_errs.append(math.hypot(float(o.detection.kx) - gt_uv[0], float(o.detection.ky) - gt_uv[1]))

            if not o.alert or o.location_3d is None:
                continue

            if in_active:
                n_alert_frames += 1
            if first_alert_s is None:
                first_alert_s = round(ts, 2)

            src = str(o.location_3d.source)
            sources[src] = sources.get(src, 0) + 1

            # Check DtACI metadata if present on output or track
            q_val = getattr(o, "dtaci_q_t", None)
            if q_val is not None:
                dtaci_qs.append(float(q_val))

            ell = o.location_3d.conformal_ellipsoid
            vol = float(ell.volume_m3) if ell is not None else None
            if vol is not None:
                vols_all.append(vol)
                strata[str(ell.stratum)] = strata.get(str(ell.stratum), 0) + 1

            if gt_w is not None and o.xyz_world is not None:
                pw = np.asarray(o.xyz_world, dtype=np.float64)
                err = float(np.linalg.norm(pw - gt_w))
                errs_3d.append(err)
                dh_errs.append(abs(float(o.location_3d.z_elev_m) - float(gt_w[2])))
                hit = bool(ell.contains(gt_cam)) if (ell is not None and gt_cam is not None) else None
                if hit is not None:
                    hits_all.append(hit)
                if steady_start_s is not None and ts >= float(steady_start_s):
                    errs_3d_steady.append(err)
                    if hit is not None:
                        hits_steady.append(hit)
                    if vol is not None:
                        vols_steady.append(vol)
            break  # primary fire track
    dt = time.perf_counter() - t0

    denom = max(n_active_window, 1)
    return {
        "preset_meta": preset_meta,
        "total_frames": n_frames,
        "active_window_frames": n_active_window,
        "detected_frames": n_det_frames,
        "alert_frames": n_alert_frames,
        "first_alert_s": first_alert_s,
        "frame_recall_pct": round(100.0 * n_det_frames / denom, 1),
        "alert_rate_pct": round(100.0 * n_alert_frames / denom, 1),
        "active_cpu_fps": round(n_frames / max(dt, 1e-6), 2),
        "avg_ms_per_frame": round(1000.0 * dt / max(n_frames, 1), 2),
        "med_base_px_err": round(float(np.median(px_errs)), 2) if px_errs else None,
        "mae_3d_cm": round(float(np.mean(errs_3d) * 100.0), 2) if errs_3d else None,
        "med_3d_cm": round(float(np.median(errs_3d) * 100.0), 2) if errs_3d else None,
        "p95_3d_cm": round(float(np.percentile(errs_3d, 95) * 100.0), 2) if errs_3d else None,
        "steady_mae_3d_cm": round(float(np.mean(errs_3d_steady) * 100.0), 2) if errs_3d_steady else None,
        "height_mae_cm": round(float(np.mean(dh_errs) * 100.0), 2) if dh_errs else None,
        "conf95_cov_pct": round(100.0 * sum(hits_all) / len(hits_all), 1) if hits_all else None,
        "steady_conf95_cov_pct": round(100.0 * sum(hits_steady) / len(hits_steady), 1) if hits_steady else None,
        "med_vol_m3": round(float(np.median(vols_all)), 5) if vols_all else None,
        "steady_med_vol_m3": round(float(np.median(vols_steady)), 5) if vols_steady else None,
        "dtaci_q_mean": round(float(np.mean(dtaci_qs)), 4) if dtaci_qs else None,
        "sources": sources,
        "strata": strata,
        "adaptive_gate_stats": pipe.adaptive_gate.stats if pipe.adaptive_gate is not None else {},
    }


# ---------------------------------------------------------------------------
# 5. Standardized 3-Table Report Formatter (JSON + Markdown)
# ---------------------------------------------------------------------------

def _fmt(val: Any, suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{val}{suffix}"


def build_standardized_tables(report: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
    """Assemble standardized Table 1, Table 2, Table 3 dicts and a clean Markdown summary."""
    t1_rows: List[Dict[str, Any]] = []
    t2_rows: List[Dict[str, Any]] = []
    t3_rows: List[Dict[str, Any]] = []

    for sc in report["scenes"]:
        sid = sc["scene_id"]
        cal = sc["calibration"]
        t1_rows.append({
            "scene_id": sid,
            "calib_mode": cal["mode"],
            "h_cam_m": round(cal["h_cam_m"], 4),
            "h_cam_err_cm": cal["h_cam_err_cm"],
            "pitch_deg": round(cal["pitch_deg"], 2),
            "reproj_rmse_px": round(cal["reproj_rmse_px"], 3),
            "floor_mae_cm": cal["floor_mae_cm"],
            "floor_max_cm": cal["floor_max_cm"],
        })

        idle = sc.get("idle_eval") or {}
        fire_by_be = sc.get("fire_eval_by_prior") or {}
        # Pick primary prior (first in list) for Table 2 2D/edge summary
        first_be = next(iter(fire_by_be.values()), {}) if fire_by_be else {}
        t2_rows.append({
            "scene_id": sid,
            "preset": report["preset"],
            "recall_pct": first_be.get("frame_recall_pct"),
            "alert_rate_pct": first_be.get("alert_rate_pct"),
            "idle_fp_count": idle.get("idle_fp_count"),
            "idle_total_frames": idle.get("idle_total_frames"),
            "med_base_px_err": first_be.get("med_base_px_err"),
            "active_cpu_fps": first_be.get("active_cpu_fps"),
            "idle_cpu_fps": idle.get("idle_cpu_fps"),
        })

        for be_key, fres in fire_by_be.items():
            t3_rows.append({
                "scene_id": sid,
                "prior_backend": be_key,
                "preset": report["preset"],
                "alert_rate_pct": fres.get("alert_rate_pct"),
                "mae_3d_cm": fres.get("mae_3d_cm"),
                "med_3d_cm": fres.get("med_3d_cm"),
                "p95_3d_cm": fres.get("p95_3d_cm"),
                "steady_mae_3d_cm": fres.get("steady_mae_3d_cm"),
                "height_mae_cm": fres.get("height_mae_cm"),
                "conf95_cov_pct": fres.get("conf95_cov_pct"),
                "steady_conf95_cov_pct": fres.get("steady_conf95_cov_pct"),
                "med_vol_m3": fres.get("med_vol_m3"),
            })

    tables = {
        "table1_calibration": t1_rows,
        "table2_2d_edge_efficiency": t2_rows,
        "table3_3d_full_4layer": t3_rows,
    }

    lines = [
        f"# Real-Room Multi-Scene Evaluation Report (`{report['preset']}`)",
        "",
        f"- **Manifest:** `{report['manifest']}`",
        f"- **Scenes evaluated:** `{len(report['scenes'])}`",
        f"- **Elapsed:** `{report['elapsed_s']} s`",
        "",
        "## Table 1 — Camera Calibration",
        "| Scene | Mode | `h_cam (m)` | `|dh| (cm)` | `pitch (°)` | `reproj_rmse (px)` | `floor_mae (cm)` | `floor_max (cm)` |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in t1_rows:
        lines.append(
            f"| `{r['scene_id']}` | `{r['calib_mode']}` | {_fmt(r['h_cam_m'])} | {_fmt(r['h_cam_err_cm'])} | "
            f"{_fmt(r['pitch_deg'])} | {_fmt(r['reproj_rmse_px'])} | {_fmt(r['floor_mae_cm'])} | {_fmt(r['floor_max_cm'])} |"
        )

    lines += [
        "",
        "## Table 2 — 2D Detection & Edge CPU Efficiency",
        "| Scene | Preset | `recall (%)` | `alert_rate (%)` | `idle_fp / total` | `med_base_px_err` | `active_cpu_fps` | `idle_cpu_fps` |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in t2_rows:
        idle_str = f"{r['idle_fp_count']} / {r['idle_total_frames']}" if r["idle_total_frames"] is not None else "—"
        lines.append(
            f"| `{r['scene_id']}` | `{r['preset']}` | {_fmt(r['recall_pct'], '%')} | {_fmt(r['alert_rate_pct'], '%')} | "
            f"{idle_str} | {_fmt(r['med_base_px_err'], ' px')} | {_fmt(r['active_cpu_fps'])} | {_fmt(r['idle_cpu_fps'])} |"
        )

    lines += [
        "",
        "## Table 3 — 3D Full 4-Layer Localization & Conformal Coverage",
        "| Scene | Prior | `alert_rate (%)` | `mae_3d (cm)` | `med_3d (cm)` | `p95_3d (cm)` | `steady_mae (cm)` | `height_mae (cm)` | `conf95 (%)` | `steady_conf95 (%)` | `med_vol (m³)` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in t3_rows:
        lines.append(
            f"| `{r['scene_id']}` | `{r['prior_backend']}` | {_fmt(r['alert_rate_pct'], '%')} | {_fmt(r['mae_3d_cm'])} | "
            f"{_fmt(r['med_3d_cm'])} | {_fmt(r['p95_3d_cm'])} | {_fmt(r['steady_mae_3d_cm'])} | {_fmt(r['height_mae_cm'])} | "
            f"{_fmt(r['conf95_cov_pct'], '%')} | {_fmt(r['steady_conf95_cov_pct'], '%')} | {_fmt(r['med_vol_m3'])} |"
        )

    return tables, "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint
# ---------------------------------------------------------------------------

def run_suite(args: argparse.Namespace) -> Dict[str, Any]:
    t0_all = time.perf_counter()
    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_dir = _resolve_path(manifest.get("base_dir"), manifest_path.parent) or manifest_path.parent

    default_priors = manifest.get("default_prior_backends", ["dav2_rel", "moge2_vitl"])
    if args.prior_backend:
        if args.prior_backend.lower() == "all":
            cli_priors = ["dav2_rel", "moge2_vitl", "depthart"]
        else:
            cli_priors = [x.strip() for x in args.prior_backend.split(",") if x.strip()]
    else:
        cli_priors = None

    scene_reports: List[Dict[str, Any]] = []

    for scene in manifest.get("scenes", []):
        sid = str(scene["scene_id"])
        print(f"\n=== SCENE: {sid} (preset={args.preset}, calib={args.calib_mode}) ===")

        # 1. Calibrate
        calib = calibrate_scene(
            scene,
            base_dir,
            calib_mode_override=args.calib_mode,
            checkerboard_dir_override=args.checkerboard_dir,
            checkerboard_pattern=args.checkerboard_pattern,
            checkerboard_square_m=args.checkerboard_square_m,
            geocalib_weights=args.geocalib_weights,
            geocalib_model=args.geocalib_model,
            device=args.device,
        )
        W, H = calib["image_size"]
        has_dist = float(np.linalg.norm(calib["dist"])) > 1e-12
        map1, map2 = (
            cv2.initUndistortRectifyMap(calib["K"], calib["dist"], None, calib["K"], (W, H), cv2.CV_32FC1)
            if has_dist
            else (None, None)
        )
        print(
            f"  [Calib:{calib['mode']}] h={calib['h_cam_m']:.4f}m pitch={calib['pitch_deg']:.2f}deg "
            f"reproj={calib['reproj_rmse_px']:.3f}px floor_mae={calib['floor_mae_cm']}cm"
        )

        # Load undistorted background images
        bg_path = _resolve_path(scene.get("bg_image") or scene.get("prefire_bg_image"), base_dir)
        bg_raw = _imread_unicode(bg_path)
        bg_und = cv2.remap(bg_raw, map1, map2, cv2.INTER_LINEAR) if has_dist else bg_raw

        prefire_path = _resolve_path(scene.get("prefire_bg_image") or scene.get("bg_image"), base_dir)
        prefire_raw = _imread_unicode(prefire_path)
        prefire_is_undist = bool(scene.get("prefire_bg_already_undistorted", False))
        prefire_bg_und = prefire_raw if (prefire_is_undist or not has_dist) else cv2.remap(prefire_raw, map1, map2, cv2.INTER_LINEAR)

        # 2. Idle Video Evaluation
        idle_eval = None
        idle_vid_p = _resolve_path(scene.get("idle_video"), base_dir)
        if not args.skip_idle and idle_vid_p is not None and idle_vid_p.exists():
            print(f"  [Idle] Running {idle_vid_p.name} ...")
            idle_eval = evaluate_idle_video(
                idle_vid_p, bg_und, calib, args.preset, map1, map2, max_frames=args.max_frames
            )
            print(
                f"    -> {idle_eval['idle_cpu_fps']:.2f} FPS | FP={idle_eval['idle_fp_count']}/{idle_eval['idle_total_frames']}"
            )

        # 3. Pre-decode Fire Video frames once (reused across prior backends)
        fire_vid_p = _resolve_path(scene.get("fire_video"), base_dir)
        frames_und: List[np.ndarray] = []
        fps_vid = 25.0
        if not args.skip_fire and fire_vid_p is not None and fire_vid_p.exists():
            cap = cv2.VideoCapture(str(fire_vid_p))
            fps_vid = cap.get(cv2.CAP_PROP_FPS) or 25.0
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                frames_und.append(cv2.remap(fr, map1, map2, cv2.INTER_LINEAR) if has_dist else fr)
                if args.max_frames > 0 and len(frames_und) >= args.max_frames:
                    break
            cap.release()
            print(f"  [Fire] Loaded {len(frames_und)} frames from {fire_vid_p.name} ({fps_vid:.1f} fps)")

        # 4. Evaluate each requested H_bg prior backend
        prior_backends = cli_priors if cli_priors is not None else scene.get("prior_backends", default_priors)
        fire_eval_by_prior: Dict[str, Any] = {}
        aruco_eval_by_prior: Dict[str, Any] = {}
        prior_load_info: Dict[str, Any] = {}

        for be_key in prior_backends:
            prior, p_dt, p_src = load_or_build_prior(
                be_key,
                prefire_bg_und,
                calib,
                scene,
                base_dir,
                force_rebuild=args.force_rebuild_priors,
                device=args.device,
            )
            prior_load_info[be_key] = {"source": p_src, "load_or_build_s": round(p_dt, 3)}
            print(f"  [Prior:{be_key}] {p_src} ({p_dt:.2f}s)")

            if not args.skip_aruco and scene.get("aruco_markers"):
                aruco_eval_by_prior[be_key] = evaluate_aruco_markers(
                    scene, calib, prior, base_dir, preset=args.preset
                )

            if frames_und:
                fres = evaluate_fire_video(
                    frames_und,
                    fps_vid,
                    prefire_bg_und,
                    calib,
                    prior,
                    args.preset,
                    fire_gt_xyz_m=scene.get("fire_gt_xyz_m"),
                    steady_start_s=scene.get("steady_start_s"),
                    active_fire_start_s=float(scene.get("active_fire_start_s", 0.0)),
                )
                fire_eval_by_prior[be_key] = fres
                print(
                    f"    -> {fres['active_cpu_fps']:.2f} FPS | alert={fres['alert_rate_pct']}% "
                    f"| MAE={fres['mae_3d_cm']}cm (steady={fres['steady_mae_3d_cm']}cm) "
                    f"| Conf95={fres['conf95_cov_pct']}% (steady={fres['steady_conf95_cov_pct']}%)"
                )

        # JSON-safe calibration summary
        calib_out = {
            k: v for k, v in calib.items()
            if k not in ("K", "dist", "R_c_from_w", "t_c_from_w", "C_w", "n_cam", "calib_cov")
        }
        calib_out["C_w"] = [round(float(x), 4) for x in calib["C_w"]]
        scene_reports.append({
            "scene_id": sid,
            "calibration": calib_out,
            "prior_load_info": prior_load_info,
            "idle_eval": idle_eval,
            "fire_eval_by_prior": fire_eval_by_prior,
            "aruco_eval_by_prior": aruco_eval_by_prior,
        })

    report: Dict[str, Any] = {
        "manifest": str(manifest_path),
        "preset": args.preset,
        "calib_mode": args.calib_mode,
        "elapsed_s": round(time.perf_counter() - t0_all, 2),
        "scenes": scene_reports,
    }
    tables, md_text = build_standardized_tables(report)
    report["tables"] = tables

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path = out_path.with_suffix(".md")
    md_path.write_text(md_text, encoding="utf-8")

    print(f"\nSaved JSON report: {out_path}")
    print(f"Saved Markdown summary: {md_path}")
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="FireGrounder-V3 Multi-Scene Real-Room Evaluation Suite (W5-W8)")
    ap.add_argument("--manifest", required=True, help="Path to multi-scene JSON manifest.")
    ap.add_argument("--out", required=True, help="Output JSON report path (companion .md is also written).")
    ap.add_argument("--preset", default="q3_default", choices=["q3_default", "q4_edge_dtaci"], help="Pipeline preset.")
    ap.add_argument("--prior-backend", default=None, help="Comma-separated backends: dav2_rel,moge2_vitl,depthart or 'all'.")
    ap.add_argument("--calib-mode", default="auto", choices=["auto", "saved", "floor_tiles", "checkerboard", "geocalib"])
    ap.add_argument("--checkerboard-dir", default=None, help="Optional folder of checkerboard images for Gold-K 5-fold CV.")
    ap.add_argument("--checkerboard-pattern", default="9x6", help="Checkerboard inner corners pattern (default: 9x6).")
    ap.add_argument("--checkerboard-square-m", type=float, default=0.03, help="Checkerboard square size in meters.")
    ap.add_argument("--geocalib-weights", default="distorted", choices=["distorted", "pinhole"])
    ap.add_argument("--geocalib-model", default="simple_radial", choices=["simple_radial", "pinhole"])
    ap.add_argument("--max-frames", type=int, default=0, help="Cap frames per video for quick smoke test (0=full).")
    ap.add_argument("--skip-idle", action="store_true")
    ap.add_argument("--skip-fire", action="store_true")
    ap.add_argument("--skip-aruco", action="store_true")
    ap.add_argument("--force-rebuild-priors", action="store_true")
    ap.add_argument("--device", default="cpu")
    return ap.parse_args(argv)


if __name__ == "__main__":
    run_suite(parse_args())

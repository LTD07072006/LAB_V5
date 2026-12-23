"""Geometry calibration, undistortion, and marker localization for real-room W4 check."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_LOCALIZER_DIR = str(ROOT / "models" / "Depth3D_Localizer")
if _LOCALIZER_DIR not in sys.path:
    sys.path.insert(0, _LOCALIZER_DIR)

from cctv_geometry_3d import (  # noqa: E402
    CCTVGroundPlaneLocalizer,
    calibrate_from_two_floor_points,
    tilt_from_floor_normal,
)


def _unit(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-12 else vec


def _rotation_c_from_w(rvec: np.ndarray) -> np.ndarray:
    R_cw, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    return R_cw


def _project_points_zero_dist(
    pts_w: np.ndarray,
    R_c_from_w: np.ndarray,
    t_c_from_w: np.ndarray,
    K: np.ndarray,
) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(np.asarray(R_c_from_w, dtype=np.float64))
    proj, _ = cv2.projectPoints(
        np.asarray(pts_w, dtype=np.float64).reshape(-1, 1, 3),
        rvec,
        np.asarray(t_c_from_w, dtype=np.float64).reshape(3, 1),
        np.asarray(K, dtype=np.float64),
        None,
    )
    return proj.reshape(-1, 2)


def load_intrinsics_and_dist(
    path: str | Path,
    dist_override: Optional[str] = None,
    target_size: Optional[Tuple[int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[Tuple[int, int]], Dict[str, Any]]:
    """Load camera matrix K and distortion coeffs from calibrate_camera.py or {K, dist} JSON."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "K" in data:
        K = np.asarray(data["K"], dtype=np.float64).reshape(3, 3)
        raw_dist = data.get("dist", data.get("dist_coeffs", []))
    else:
        K = np.array(
            [
                [float(data["fx"]), 0.0, float(data["cx"])],
                [0.0, float(data["fy"]), float(data["cy"])],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        raw_dist = data.get("dist_coeffs", data.get("dist", []))

    if dist_override is not None and str(dist_override).strip():
        dist = np.array([float(x.strip()) for x in str(dist_override).split(",") if x.strip()], dtype=np.float64)
    elif raw_dist is not None and len(raw_dist) > 0:
        dist = np.asarray(raw_dist, dtype=np.float64).reshape(-1)
    else:
        dist = np.zeros(5, dtype=np.float64)

    w = data.get("width")
    h = data.get("height")
    orig_size = (int(w), int(h)) if (w is not None and h is not None) else None

    if target_size is not None and orig_size is not None:
        tw, th = int(target_size[0]), int(target_size[1])
        ow, oh = orig_size
        if (tw, th) != (ow, oh) and ow > 0 and oh > 0:
            sx, sy = tw / float(ow), th / float(oh)
            K[0, 0] *= sx
            K[0, 2] *= sx
            K[1, 1] *= sy
            K[1, 2] *= sy

    return K, dist, orig_size, data


def undistort_image(img_bgr: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Rectify room image to pinhole geometry keeping camera matrix K."""
    return cv2.undistort(img_bgr, K, dist, None, K)


def undistort_uv(uv: Sequence[float], K: np.ndarray, dist: np.ndarray) -> List[float]:
    """Map raw distorted pixel (u, v) to undistorted pinhole coordinates under K."""
    pts = np.array([[[float(uv[0]), float(uv[1])]]], dtype=np.float64)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 40, 1e-12)
    out = cv2.undistortPoints(pts, K, dist, None, K, criteria=crit)
    return [float(out[0, 0, 0]), float(out[0, 0, 1])]


def _evaluate_calib_fit(
    K: np.ndarray,
    C_w: np.ndarray,
    n_cam: np.ndarray,
    R_w_from_c: np.ndarray,
    R_c_from_w: np.ndarray,
    t_c_from_w: np.ndarray,
    calib_markers: Sequence[Dict[str, Any]],
) -> Tuple[float, float]:
    localizer = CCTVGroundPlaneLocalizer(
        height_m=float(C_w[2]),
        K=K,
        n_cam=n_cam,
        min_grazing_cos=1e-4,
    )
    obj_pts = np.array([m["gt_xyz_m"] for m in calib_markers], dtype=np.float64).reshape(-1, 3)
    img_pts = np.array([m["uv_px"] for m in calib_markers], dtype=np.float64).reshape(-1, 2)
    proj = _project_points_zero_dist(obj_pts, R_c_from_w, t_c_from_w, K)
    px_errs = np.linalg.norm(proj - img_pts, axis=1)
    reproj_rmse_px = float(np.sqrt(np.mean(px_errs**2))) if px_errs.size else 0.0

    errs_3d: List[float] = []
    for m in calib_markers:
        uv = m["uv_px"]
        P_gt = np.asarray(m["gt_xyz_m"], dtype=np.float64).reshape(3)
        xyz_cam, _ = localizer.intersect_plane(float(uv[0]), float(uv[1]), plane_height_m=float(P_gt[2]))
        if xyz_cam is not None:
            P_est = C_w + R_w_from_c @ xyz_cam
            errs_3d.append(float(np.linalg.norm(P_est - P_gt)))
    calib_3d_rmse_m = float(np.sqrt(np.mean(np.square(errs_3d)))) if errs_3d else 0.0
    return reproj_rmse_px, calib_3d_rmse_m


def calibrate_2pt_room(
    K: np.ndarray,
    cam_xyz_m: Sequence[float],
    calib_markers: Sequence[Dict[str, Any]],
    pair_indices: Tuple[int, int] = (0, 1),
) -> Dict[str, Any]:
    """Calibrate pitch, roll, and exact 1-DOF world yaw from camera XYZ + 2 floor markers."""
    C_w = np.asarray(cam_xyz_m, dtype=np.float64).reshape(3)
    h_cam = float(C_w[2])
    if h_cam <= 0.1:
        raise ValueError(f"Camera height h_cam must be > 0.1 m, got {h_cam}")

    i1, i2 = pair_indices
    m1, m2 = calib_markers[i1], calib_markers[i2]
    P1 = np.asarray(m1["gt_xyz_m"], dtype=np.float64).reshape(3)
    P2 = np.asarray(m2["gt_xyz_m"], dtype=np.float64).reshape(3)
    uv1 = [float(m1["uv_px"][0]), float(m1["uv_px"][1])]
    uv2 = [float(m2["uv_px"][0]), float(m2["uv_px"][1])]

    d1 = math.hypot(P1[0] - C_w[0], P1[1] - C_w[1])
    d2 = math.hypot(P2[0] - C_w[0], P2[1] - C_w[1])
    d12 = math.hypot(P1[0] - P2[0], P1[1] - P2[1])

    n_cam, _, pitch_deg, roll_deg, rms_calib_m = calibrate_from_two_floor_points(
        uv1,
        uv2,
        K,
        height_m=h_cam,
        dist1_m=d1,
        dist2_m=d2,
        pair_dist_m=d12,
        slant_dist=False,
        solve_focal=False,
    )
    loc = CCTVGroundPlaneLocalizer(height_m=h_cam, K=K, n_cam=n_cam, min_grazing_cos=1e-4)
    Xc1, _ = loc.intersect_floor(uv1[0], uv1[1])
    Xc2, _ = loc.intersect_floor(uv2[0], uv2[1])
    if Xc1 is None or Xc2 is None:
        raise RuntimeError("2-point calibration floor intersection failed for selected markers.")

    u_z = _unit(n_cam)
    ex = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(ex, u_z))) > 0.9:
        ex = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u_x = _unit(ex - float(np.dot(ex, u_z)) * u_z)
    u_y = np.cross(u_z, u_x)
    R0 = np.vstack([u_x, u_y, u_z])

    a1 = (R0 @ Xc1)[:2]
    a2 = (R0 @ Xc2)[:2]
    b1 = P1[:2] - C_w[:2]
    b2 = P2[:2] - C_w[:2]
    num = float(a1[0] * b1[1] - a1[1] * b1[0] + a2[0] * b2[1] - a2[1] * b2[0])
    den = float(a1[0] * b1[0] + a1[1] * b1[1] + a2[0] * b2[0] + a2[1] * b2[1])
    psi = math.atan2(num, den)

    c_psi, s_psi = math.cos(psi), math.sin(psi)
    Rz = np.array([[c_psi, -s_psi, 0.0], [s_psi, c_psi, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_w_from_c = Rz @ R0
    if abs(float(np.linalg.det(R_w_from_c)) - 1.0) >= 1e-6:
        raise AssertionError("R_w_from_c determinant must be +1.")

    R_c_from_w = R_w_from_c.T
    t_c_from_w = -R_c_from_w @ C_w
    reproj_rmse_px, calib_3d_rmse_m = _evaluate_calib_fit(
        K, C_w, u_z, R_w_from_c, R_c_from_w, t_c_from_w, calib_markers
    )
    return {
        "method": "2pt_floor_plan",
        "C_w": [float(v) for v in C_w],
        "n_cam": [float(v) for v in u_z],
        "R_w_from_c": R_w_from_c.tolist(),
        "R_c_from_w": R_c_from_w.tolist(),
        "t_c_from_w": [float(v) for v in t_c_from_w],
        "pitch_deg": float(pitch_deg),
        "roll_deg": float(roll_deg),
        "rms_calib_m": float(rms_calib_m),
        "reproj_rmse_px": reproj_rmse_px,
        "calib_3d_rmse_m": calib_3d_rmse_m,
        "calib_markers_used": [str(m1["id"]), str(m2["id"])],
    }


def calibrate_4pt_pnp_room(K: np.ndarray, calib_markers: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Calibrate full 6-DOF extrinsics from >=4 floor markers via IPPE PnP + LM refinement."""
    if len(calib_markers) < 4:
        raise ValueError(f"4-point PnP requires >= 4 markers, got {len(calib_markers)}")

    obj_pts = np.array([m["gt_xyz_m"] for m in calib_markers], dtype=np.float64).reshape(-1, 3)
    img_pts = np.array([m["uv_px"] for m in calib_markers], dtype=np.float64).reshape(-1, 2)

    best_sol = None
    best_rmse = float("inf")
    for flag in (cv2.SOLVEPNP_IPPE, cv2.SOLVEPNP_ITERATIVE):
        try:
            ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                obj_pts.reshape(-1, 1, 3),
                img_pts.reshape(-1, 1, 2),
                K,
                None,
                flags=flag,
            )
        except cv2.error:
            continue
        if not ok or not rvecs:
            continue
        for rv, tv in zip(rvecs, tvecs):
            rv_arr = np.asarray(rv, dtype=np.float64).reshape(3, 1)
            tv_arr = np.asarray(tv, dtype=np.float64).reshape(3)
            R_cw = _rotation_c_from_w(rv_arr)
            C_w = -R_cw.T @ tv_arr
            n_cand = _unit(R_cw[:, 2])
            depths = (R_cw @ obj_pts.T).T[:, 2] + tv_arr[2]
            if C_w[2] <= 0.1 or n_cand[1] >= 0.0 or np.any(depths <= 0.0):
                continue
            proj = _project_points_zero_dist(obj_pts, R_cw, tv_arr, K)
            rmse = float(np.sqrt(np.mean(np.sum((proj - img_pts) ** 2, axis=1))))
            if rmse < best_rmse:
                best_rmse = rmse
                best_sol = (rv_arr, tv_arr.reshape(3, 1))

    if best_sol is None:
        raise RuntimeError("solvePnPGeneric produced no physically valid camera pose.")

    rvec_ref, tvec_ref = cv2.solvePnPRefineLM(
        obj_pts.reshape(-1, 1, 3),
        img_pts.reshape(-1, 1, 2),
        K,
        None,
        best_sol[0],
        best_sol[1],
    )
    R_cw = _rotation_c_from_w(rvec_ref)
    t_cw = np.asarray(tvec_ref, dtype=np.float64).reshape(3)
    C_w = -R_cw.T @ t_cw
    R_w_from_c = R_cw.T
    n_cam = _unit(R_cw[:, 2])
    pitch_deg, roll_deg = tilt_from_floor_normal(n_cam)
    reproj_rmse_px, calib_3d_rmse_m = _evaluate_calib_fit(
        K, C_w, n_cam, R_w_from_c, R_cw, t_cw, calib_markers
    )
    return {
        "method": "4pt_floor_pnp",
        "C_w": [float(v) for v in C_w],
        "n_cam": [float(v) for v in n_cam],
        "R_w_from_c": R_w_from_c.tolist(),
        "R_c_from_w": R_cw.tolist(),
        "t_c_from_w": [float(v) for v in t_cw],
        "pitch_deg": float(pitch_deg),
        "roll_deg": float(roll_deg),
        "rms_calib_m": 0.0,
        "reproj_rmse_px": reproj_rmse_px,
        "calib_3d_rmse_m": calib_3d_rmse_m,
        "calib_markers_used": [str(m["id"]) for m in calib_markers],
    }


def _stats_from_errors(n_total: int, errors: Sequence[float]) -> Dict[str, Any]:
    n_loc = len(errors)
    n_unloc = n_total - n_loc
    cov = (100.0 * n_loc / n_total) if n_total > 0 else 0.0
    if n_loc == 0:
        return {
            "n": n_total,
            "n_localized": 0,
            "n_unlocalized": n_unloc,
            "coverage_pct": cov,
            "mae_m": None,
            "median_m": None,
            "p95_m": None,
            "max_m": None,
        }
    arr = np.asarray(errors, dtype=np.float64)
    return {
        "n": n_total,
        "n_localized": n_loc,
        "n_unlocalized": n_unloc,
        "coverage_pct": float(cov),
        "mae_m": float(np.mean(arr)),
        "median_m": float(np.median(arr)),
        "p95_m": float(np.percentile(arr, 95.0)),
        "max_m": float(np.max(arr)),
    }


def summarize_group_metrics(
    rows: Sequence[Dict[str, Any]],
    err_key: str = "err_3d_m",
    loc_key: str = "localized",
) -> Dict[str, Dict[str, Any]]:
    """Aggregate localization accuracy stats over floor, elevated, and all markers."""
    subsets = {
        "floor": [r for r in rows if r.get("surface_group") == "floor"],
        "elevated": [r for r in rows if r.get("surface_group") == "elevated"],
        "all": list(rows),
    }
    out: Dict[str, Dict[str, Any]] = {}
    for name, srows in subsets.items():
        errs = [
            float(r[err_key])
            for r in srows
            if r.get(loc_key, False) and r.get(err_key) is not None
        ]
        out[name] = _stats_from_errors(len(srows), errs)
    return out


def evaluate_calibration_on_markers(
    calib: Dict[str, Any],
    K: np.ndarray,
    test_markers: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Project clicked test markers with measured height z_meas and compare vs Z=0 baseline."""
    C_w = np.asarray(calib["C_w"], dtype=np.float64).reshape(3)
    n_cam = np.asarray(calib["n_cam"], dtype=np.float64).reshape(3)
    R_w_from_c = np.asarray(calib["R_w_from_c"], dtype=np.float64).reshape(3, 3)
    R_c_from_w = np.asarray(calib["R_c_from_w"], dtype=np.float64).reshape(3, 3)
    t_c_from_w = np.asarray(calib["t_c_from_w"], dtype=np.float64).reshape(3)

    loc = CCTVGroundPlaneLocalizer(height_m=float(C_w[2]), K=K, n_cam=n_cam, min_grazing_cos=1e-4)
    per_marker: List[Dict[str, Any]] = []

    for m in test_markers:
        uv = [float(m["uv_px"][0]), float(m["uv_px"][1])]
        gt = np.asarray(m["gt_xyz_m"], dtype=np.float64).reshape(3)
        z_meas = float(m.get("z_meas_m", gt[2]))
        cam_dist = float(np.linalg.norm(gt - C_w))

        xyz_cam, _ = loc.intersect_plane(uv[0], uv[1], plane_height_m=z_meas)
        if xyz_cam is not None:
            pred = C_w + R_w_from_c @ xyz_cam
            diff = pred - gt
            err_3d = float(np.linalg.norm(diff))
            err_xy = float(math.hypot(diff[0], diff[1]))
            rel_pct = float(100.0 * err_3d / cam_dist) if cam_dist > 1e-6 else 0.0
            localized = True
            pred_list: Optional[List[float]] = [float(v) for v in pred]
            dx_m, dy_m, dz_m = float(diff[0]), float(diff[1]), float(diff[2])
        else:
            localized = False
            pred_list = None
            dx_m = dy_m = dz_m = err_3d = err_xy = rel_pct = None

        xyz_floor, _ = loc.intersect_floor(uv[0], uv[1])
        if xyz_floor is not None:
            pred_f = C_w + R_w_from_c @ xyz_floor
            fb_loc = True
            fb_xyz: Optional[List[float]] = [float(v) for v in pred_f]
            fb_err: Optional[float] = float(np.linalg.norm(pred_f - gt))
        else:
            fb_loc = False
            fb_xyz = None
            fb_err = None

        reproj = _project_points_zero_dist(gt.reshape(1, 3), R_c_from_w, t_c_from_w, K)
        per_marker.append(
            {
                "id": str(m["id"]),
                "surface_group": str(m["surface_group"]),
                "surface_label": str(m.get("surface_label", m["surface_group"])),
                "uv_undist": uv,
                "gt_xyz_m": [float(v) for v in gt],
                "z_meas_m": z_meas,
                "localized": localized,
                "pred_xyz_m": pred_list,
                "dx_m": dx_m,
                "dy_m": dy_m,
                "dz_m": dz_m,
                "err_3d_m": err_3d,
                "err_xy_m": err_xy,
                "rel_err_pct": rel_pct,
                "gt_reproj_uv": [float(reproj[0, 0]), float(reproj[0, 1])],
                "floor_baseline_localized": fb_loc,
                "floor_baseline_xyz_m": fb_xyz,
                "floor_baseline_err_3d_m": fb_err,
            }
        )

    return {
        "method": calib["method"],
        "per_marker": per_marker,
        "summary": summarize_group_metrics(per_marker, err_key="err_3d_m", loc_key="localized"),
        "floor_baseline_summary": summarize_group_metrics(
            per_marker, err_key="floor_baseline_err_3d_m", loc_key="floor_baseline_localized"
        ),
    }


def _build_common_comparison(
    eval_2pt: Optional[Dict[str, Any]],
    eval_4pt: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    if eval_2pt is None:
        return {}
    rows2 = {r["id"]: r for r in eval_2pt["per_marker"]}
    rows4 = {r["id"]: r for r in eval_4pt["per_marker"]} if eval_4pt is not None else None
    out: Dict[str, Any] = {}
    for group in ("floor", "elevated", "all"):
        ids_g = [
            r["id"]
            for r in eval_2pt["per_marker"]
            if group == "all" or r["surface_group"] == group
        ]
        common_ids = [
            mid
            for mid in ids_g
            if rows2[mid]["localized"]
            and rows2[mid]["floor_baseline_localized"]
            and (rows4 is None or rows4[mid]["localized"])
        ]
        res_g: Dict[str, Any] = {
            "n_total": len(ids_g),
            "n_common": len(common_ids),
            "2pt_floor": _stats_from_errors(len(common_ids), [rows2[i]["err_3d_m"] for i in common_ids]),
            "floor_Z0_baseline": _stats_from_errors(
                len(common_ids), [rows2[i]["floor_baseline_err_3d_m"] for i in common_ids]
            ),
        }
        if rows4 is not None:
            res_g["4pt_pnp"] = _stats_from_errors(len(common_ids), [rows4[i]["err_3d_m"] for i in common_ids])
        out[group] = res_g
    return out


def run_verification_pipeline(
    K: np.ndarray,
    dist: np.ndarray,
    image_size: Tuple[int, int],
    cam_xyz_m: Optional[Sequence[float]],
    calib_markers: Sequence[Dict[str, Any]],
    test_markers: Sequence[Dict[str, Any]],
    apply_undistort: bool = True,
    coords_are_undistorted: bool = True,
    pair_indices: Tuple[int, int] = (0, 1),
) -> Dict[str, Any]:
    """Run full 2-pt vs 4-pt PnP verification pipeline on calibration + test markers."""
    K_mat = np.asarray(K, dtype=np.float64).reshape(3, 3)
    dist_vec = np.asarray(dist, dtype=np.float64).reshape(-1)

    def _prep(markers: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        prepped: List[Dict[str, Any]] = []
        for m in markers:
            item = dict(m)
            uv = [float(m["uv_px"][0]), float(m["uv_px"][1])]
            if apply_undistort and not coords_are_undistorted:
                uv = undistort_uv(uv, K_mat, dist_vec)
            item["uv_px"] = uv
            prepped.append(item)
        return prepped

    c_prepped = _prep(calib_markers)
    t_prepped = _prep(test_markers)

    calib_2pt: Optional[Dict[str, Any]] = None
    eval_2pt: Optional[Dict[str, Any]] = None
    calib_4pt: Optional[Dict[str, Any]] = None
    eval_4pt: Optional[Dict[str, Any]] = None

    if len(c_prepped) >= 4:
        calib_4pt = calibrate_4pt_pnp_room(K_mat, c_prepped)
        eval_4pt = evaluate_calibration_on_markers(calib_4pt, K_mat, t_prepped)

    if cam_xyz_m is not None and len(c_prepped) >= 2:
        calib_2pt = calibrate_2pt_room(K_mat, cam_xyz_m, c_prepped, pair_indices=pair_indices)
        eval_2pt = evaluate_calibration_on_markers(calib_2pt, K_mat, t_prepped)

    extrinsic_cmp: Optional[Dict[str, Any]] = None
    if calib_2pt is not None and calib_4pt is not None:
        cw2 = np.asarray(calib_2pt["C_w"], dtype=np.float64)
        cw4 = np.asarray(calib_4pt["C_w"], dtype=np.float64)
        extrinsic_cmp = {
            "pitch_diff_deg": abs(float(calib_2pt["pitch_deg"]) - float(calib_4pt["pitch_deg"])),
            "roll_diff_deg": abs(float(calib_2pt["roll_deg"]) - float(calib_4pt["roll_deg"])),
            "cw_diff_m": float(np.linalg.norm(cw2 - cw4)),
            "height_diff_m": abs(float(cw2[2]) - float(cw4[2])),
        }

    return {
        "apply_undistort": bool(apply_undistort),
        "K": K_mat.tolist(),
        "dist": [float(v) for v in dist_vec],
        "image_size": [int(image_size[0]), int(image_size[1])],
        "camera_world_xyz_input": [float(v) for v in cam_xyz_m] if cam_xyz_m is not None else None,
        "calib_markers": c_prepped,
        "calibrations": {"2pt_floor": calib_2pt, "4pt_pnp": calib_4pt},
        "evaluations": {"2pt_floor": eval_2pt, "4pt_pnp": eval_4pt},
        "extrinsic_comparison": extrinsic_cmp,
        "common_comparison": _build_common_comparison(eval_2pt, eval_4pt),
    }

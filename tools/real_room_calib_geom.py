"""Geometry calibration, undistortion, and marker localization for real-room W4 check."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares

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


A4_SHORT_M: float = 0.210
A4_LONG_M: float = 0.297


def elevated_xyz_from_tile_corner(
    ix: float,
    iy: float,
    z_meas_m: float,
    tile_size_m: float,
) -> List[float]:
    """Compute world XYZ [m] of an elevated point above tile-grid corner (ix, iy)."""
    ts = float(tile_size_m)
    z = float(z_meas_m)
    if ts <= 0.0:
        raise ValueError(f"tile_size_m must be > 0.0, got {ts}")
    if z < 0.0:
        raise ValueError(f"z_meas_m must be >= 0.0, got {z}")
    return [float(ix) * ts, float(iy) * ts, z]


def build_planar_rect_points(
    origin_xy: Tuple[float, float],
    width_x_m: float,
    depth_y_m: float,
    z_m: float = 0.0,
) -> List[List[float]]:
    """Return 4 rectangle corners [BL, BR, TR, TL] in right-handed frame (+X right, +Y deep, +Z up)."""
    w = float(width_x_m)
    d = float(depth_y_m)
    if w <= 0.0:
        raise ValueError(f"width_x_m must be > 0.0, got {w}")
    if d <= 0.0:
        raise ValueError(f"depth_y_m must be > 0.0, got {d}")
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    z = float(z_m)
    return [
        [ox, oy, z],
        [ox + w, oy, z],
        [ox + w, oy + d, z],
        [ox, oy + d, z],
    ]


def build_two_a4_floor_points(
    dx_m: float,
    dy_m: float,
    orientation: str = "landscape",
    origin_xy: Tuple[float, float] = (0.0, 0.0),
    rect_wh_m: Optional[Tuple[float, float]] = None,
) -> List[List[float]]:
    """Return 8 floor corners [C1..C4 Sheet 1, C5..C8 Sheet 2] for two A4 (or custom) sheets."""
    if rect_wh_m is not None:
        w, d = float(rect_wh_m[0]), float(rect_wh_m[1])
    else:
        orient = str(orientation).strip().lower()
        if orient == "landscape":
            w, d = A4_LONG_M, A4_SHORT_M
        elif orient == "portrait":
            w, d = A4_SHORT_M, A4_LONG_M
        else:
            raise ValueError(f"Unknown orientation {orientation!r}; expected 'landscape' or 'portrait'.")

    dx, dy = float(dx_m), float(dy_m)
    if math.hypot(dx, dy) < 1e-3:
        raise ValueError(f"Sheet offset hypot(dx_m, dy_m) must be >= 1e-3 m, got {math.hypot(dx, dy):.6f}")

    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    sheet1 = build_planar_rect_points((ox, oy), w, d, z_m=0.0)
    sheet2 = build_planar_rect_points((ox + dx, oy + dy), w, d, z_m=0.0)
    return sheet1 + sheet2


def validate_floor_quad_winding_uv(uv_quad: Sequence[Sequence[float]]) -> bool:
    """Return True iff world-CCW floor quad BL->BR->TR->TL projects with valid OpenCV (+u,+v) winding."""
    pts = np.asarray(uv_quad, dtype=np.float64)
    if pts.ndim != 2 or pts.shape != (4, 2):
        return False
    x = pts[:, 0]
    y = pts[:, 1]
    signed_area = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return signed_area < -1.0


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


def self_calibrate_from_floor_plane(
    calib_markers: Sequence[Dict[str, Any]],
    image_size: Tuple[int, int],
    solve_k1: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Recover (f, k1) and 6-DOF extrinsics directly from >=4 floor tile corners (0 checkerboard, 0 plumb line)."""
    if len(calib_markers) < 4:
        raise ValueError(f"Floor self-calibration requires >= 4 floor markers, got {len(calib_markers)}")

    W, H = int(image_size[0]), int(image_size[1])
    if W <= 0 or H <= 0:
        raise ValueError(f"Invalid image_size: {image_size}")
    cx, cy = W / 2.0, H / 2.0

    def _make_K(f_val: float) -> np.ndarray:
        return np.array([[f_val, 0.0, cx], [0.0, f_val, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    obj_pts = np.array([m["gt_xyz_m"] for m in calib_markers], dtype=np.float64).reshape(-1, 3)
    img_pts = np.array([m["uv_px"] for m in calib_markers], dtype=np.float64).reshape(-1, 2)
    xy_w = obj_pts[:, :2].astype(np.float64)

    H_mat, _ = cv2.findHomography(xy_w, img_pts, method=0)
    if H_mat is None:
        raise RuntimeError("cv2.findHomography failed on floor calibration markers (check collinearity).")

    # Shift principal point to (W/2, H/2) and solve closed-form Zhang / Liebowitz-Zisserman IAC equation
    T_shift = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    H_c = T_shift @ H_mat
    h1x, h1y, h1z = float(H_c[0, 0]), float(H_c[1, 0]), float(H_c[2, 0])
    h2x, h2y, h2z = float(H_c[0, 1]), float(H_c[1, 1]), float(H_c[2, 1])

    a1 = h1x * h2x + h1y * h2y
    b1 = h1z * h2z
    a2 = (h1x * h1x + h1y * h1y) - (h2x * h2x + h2y * h2y)
    b2 = h1z * h1z - h2z * h2z
    u_hat = -(a1 * b1 + a2 * b2) / max(a1 * a1 + a2 * a2, 1e-18)

    f_fallback = 0.85 * float(max(W, H))
    f_init = f_fallback
    iac_fallback = True
    if u_hat > 0.0:
        f_cand = 1.0 / math.sqrt(u_hat)
        fov_h_cand = math.degrees(2.0 * math.atan(W / (2.0 * f_cand)))
        if 35.0 <= fov_h_cand <= 120.0:
            f_init = f_cand
            iac_fallback = False

    K_init = _make_K(f_init)
    try:
        calib_init = calibrate_4pt_pnp_room(K_init, calib_markers)
    except RuntimeError:
        f_init = f_fallback
        iac_fallback = True
        K_init = _make_K(f_init)
        calib_init = calibrate_4pt_pnp_room(K_init, calib_markers)

    f_est = f_init
    k1_est = 0.0
    refined_8dof = False

    if len(calib_markers) >= 6 and solve_k1:
        R_init = np.asarray(calib_init["R_c_from_w"], dtype=np.float64).reshape(3, 3)
        t_init = np.asarray(calib_init["t_c_from_w"], dtype=np.float64).reshape(3)
        rvec_init, _ = cv2.Rodrigues(R_init)

        f_lo, f_hi = 0.3 * float(W), 3.0 * float(W)
        k1_lo, k1_hi = -0.6, 0.3
        f0 = float(np.clip(f_init, f_lo + 1e-3, f_hi - 1e-3))
        x0 = np.array(
            [f0, 0.0, float(rvec_init[0, 0]), float(rvec_init[1, 0]), float(rvec_init[2, 0]),
             float(t_init[0]), float(t_init[1]), float(t_init[2])],
            dtype=np.float64,
        )
        lb = np.array([f_lo, k1_lo, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf], dtype=np.float64)
        ub = np.array([f_hi, k1_hi, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf], dtype=np.float64)
        obj_3d = obj_pts.reshape(-1, 1, 3)

        def _residuals(params: np.ndarray) -> np.ndarray:
            K_p = _make_K(float(params[0]))
            dist_p = np.array([float(params[1]), 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            rvec_p = params[2:5].reshape(3, 1)
            tvec_p = params[5:8].reshape(3, 1)
            proj, _ = cv2.projectPoints(obj_3d, rvec_p, tvec_p, K_p, dist_p)
            return (proj.reshape(-1, 2) - img_pts).reshape(-1)

        res = least_squares(
            _residuals,
            x0,
            bounds=(lb, ub),
            method="trf",
            loss="soft_l1",
            f_scale=2.0,
            x_scale="jac",
            max_nfev=2000,
        )
        f_cand = float(res.x[0])
        k1_cand = float(res.x[1])
        R_cand = _rotation_c_from_w(res.x[2:5])
        t_cand = np.asarray(res.x[5:8], dtype=np.float64).reshape(3)
        C_w_cand = -R_cand.T @ t_cand
        n_cand = _unit(R_cand[:, 2])
        depths = (R_cand @ obj_pts.T).T[:, 2] + t_cand[2]
        if C_w_cand[2] > 0.1 and n_cand[1] < 0.0 and bool(np.all(depths > 0.0)):
            f_est = f_cand
            k1_est = k1_cand
            refined_8dof = True

    K_est = _make_K(f_est)
    dist_est = np.array([k1_est, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    calib_undist: List[Dict[str, Any]] = []
    for m in calib_markers:
        item = dict(m)
        uv = [float(m["uv_px"][0]), float(m["uv_px"][1])]
        if abs(k1_est) > 1e-12:
            uv = undistort_uv(uv, K_est, dist_est)
        item["uv_px"] = uv
        calib_undist.append(item)

    calib_4pt = calibrate_4pt_pnp_room(K_est, calib_undist)
    fov_h_est = math.degrees(2.0 * math.atan(W / (2.0 * f_est)))
    calib_4pt["self_calib"] = True
    calib_4pt["self_calib_f_px"] = float(f_est)
    calib_4pt["self_calib_k1"] = float(k1_est)
    calib_4pt["self_calib_fov_h_deg"] = float(fov_h_est)
    calib_4pt["self_calib_iac_f_init_px"] = float(f_init)
    calib_4pt["self_calib_iac_fallback"] = bool(iac_fallback)
    calib_4pt["self_calib_refined_8dof"] = bool(refined_8dof)
    return K_est, dist_est, calib_4pt


def trilaterate_elevated_xy(
    a_xy: Sequence[float],
    b_xy: Sequence[float],
    s1_m: float,
    s2_m: float,
    z_meas_m: float,
    side: int = 1,
) -> Tuple[float, float]:
    """2-anchor slant-tape trilateration from floor corners A, B to elevated marker at height z_meas_m."""
    if side not in (1, -1):
        raise ValueError(f"side must be +1 or -1, got {side}")
    z = float(z_meas_m)
    s1 = float(s1_m)
    s2 = float(s2_m)
    if z < 0.0:
        raise ValueError(f"Marker height z_meas_m must be >= 0, got {z}")

    tol_s = 1e-3
    if s1 < z - tol_s:
        raise ValueError(f"Slant distance s1 ({s1:.4f} m) cannot be shorter than height z ({z:.4f} m).")
    if s2 < z - tol_s:
        raise ValueError(f"Slant distance s2 ({s2:.4f} m) cannot be shorter than height z ({z:.4f} m).")

    r1 = math.sqrt(max(0.0, s1 * s1 - z * z))
    r2 = math.sqrt(max(0.0, s2 * s2 - z * z))

    ax, ay = float(a_xy[0]), float(a_xy[1])
    bx, by = float(b_xy[0]), float(b_xy[1])
    dx, dy = bx - ax, by - ay
    d = math.hypot(dx, dy)
    if d < 1e-6:
        raise ValueError("Anchor points A and B must be distinct (distance > 0).")

    tol_tri = 5e-3
    if r1 + r2 < d - tol_tri:
        raise ValueError(
            f"Impossible triangle: horizontal radii r1+r2 ({r1 + r2:.4f} m) < baseline AB ({d:.4f} m)."
        )
    if abs(r1 - r2) > d + tol_tri:
        raise ValueError(
            f"Impossible triangle: |r1-r2| ({abs(r1 - r2):.4f} m) > baseline AB ({d:.4f} m)."
        )

    ex, ey = dx / d, dy / d
    nx, ny = -ey, ex
    a = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d)
    h_sq = r1 * r1 - a * a
    h = math.sqrt(max(0.0, h_sq))

    px = ax + a * ex + float(side) * h * nx
    py = ay + a * ey + float(side) * h * ny
    return float(px), float(py)


def save_intrinsics_json(
    out_path: str | Path,
    K: np.ndarray,
    dist: np.ndarray,
    image_size: Tuple[int, int],
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save camera intrinsics JSON compatible with calibrate_camera.py and load_intrinsics_and_dist()."""
    K_mat = np.asarray(K, dtype=np.float64).reshape(3, 3)
    dist_vec = np.asarray(dist, dtype=np.float64).reshape(-1)
    w, h = int(image_size[0]), int(image_size[1])
    payload: Dict[str, Any] = {
        "fx": float(K_mat[0, 0]),
        "fy": float(K_mat[1, 1]),
        "cx": float(K_mat[0, 2]),
        "cy": float(K_mat[1, 2]),
        "width": w,
        "height": h,
        "dist_coeffs": [float(v) for v in dist_vec],
        "K": K_mat.tolist(),
        "dist": [float(v) for v in dist_vec],
        "fov_h_deg": float(math.degrees(2.0 * math.atan(w / (2.0 * max(float(K_mat[0, 0]), 1e-9))))),
    }
    if extra:
        payload.update(extra)
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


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
    primary = eval_2pt if eval_2pt is not None else eval_4pt
    if primary is None:
        return {}
    rows2 = {r["id"]: r for r in eval_2pt["per_marker"]} if eval_2pt is not None else None
    rows4 = {r["id"]: r for r in eval_4pt["per_marker"]} if eval_4pt is not None else None
    rows_p = {r["id"]: r for r in primary["per_marker"]}
    out: Dict[str, Any] = {}
    for group in ("floor", "elevated", "all"):
        ids_g = [
            r["id"]
            for r in primary["per_marker"]
            if group == "all" or r["surface_group"] == group
        ]
        common_ids = [
            mid
            for mid in ids_g
            if rows_p[mid]["floor_baseline_localized"]
            and (rows2 is None or rows2[mid]["localized"])
            and (rows4 is None or rows4[mid]["localized"])
        ]
        res_g: Dict[str, Any] = {
            "n_total": len(ids_g),
            "n_common": len(common_ids),
            "floor_Z0_baseline": _stats_from_errors(
                len(common_ids), [rows_p[i]["floor_baseline_err_3d_m"] for i in common_ids]
            ),
        }
        if rows2 is not None:
            res_g["2pt_floor"] = _stats_from_errors(len(common_ids), [rows2[i]["err_3d_m"] for i in common_ids])
        if rows4 is not None:
            res_g["4pt_pnp"] = _stats_from_errors(len(common_ids), [rows4[i]["err_3d_m"] for i in common_ids])
        out[group] = res_g
    return out


def run_verification_pipeline(
    K: Optional[np.ndarray],
    dist: Optional[np.ndarray],
    image_size: Tuple[int, int],
    cam_xyz_m: Optional[Sequence[float]],
    calib_markers: Sequence[Dict[str, Any]],
    test_markers: Sequence[Dict[str, Any]],
    apply_undistort: bool = True,
    coords_are_undistorted: bool = True,
    pair_indices: Tuple[int, int] = (0, 1),
    solve_k1: bool = True,
) -> Dict[str, Any]:
    """Run full 2-pt vs 4-pt PnP verification pipeline (supports K=None fast floor self-calibration)."""
    self_calibrated = K is None
    calib_2pt: Optional[Dict[str, Any]] = None
    eval_2pt: Optional[Dict[str, Any]] = None
    calib_4pt: Optional[Dict[str, Any]] = None
    eval_4pt: Optional[Dict[str, Any]] = None

    if self_calibrated:
        K_mat, dist_vec, calib_4pt = self_calibrate_from_floor_plane(
            calib_markers,
            image_size,
            solve_k1=bool(solve_k1 and apply_undistort),
        )
        need_undist = bool(apply_undistort and float(np.linalg.norm(dist_vec)) > 1e-12)
    else:
        K_mat = np.asarray(K, dtype=np.float64).reshape(3, 3)
        dist_vec = (
            np.asarray(dist, dtype=np.float64).reshape(-1)
            if dist is not None
            else np.zeros(5, dtype=np.float64)
        )
        need_undist = bool(apply_undistort and not coords_are_undistorted)

    def _prep(markers: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        prepped: List[Dict[str, Any]] = []
        for m in markers:
            item = dict(m)
            uv = [float(m["uv_px"][0]), float(m["uv_px"][1])]
            if need_undist:
                uv = undistort_uv(uv, K_mat, dist_vec)
            item["uv_px"] = uv
            prepped.append(item)
        return prepped

    c_prepped = _prep(calib_markers)
    t_prepped = _prep(test_markers)

    if self_calibrated:
        eval_4pt = evaluate_calibration_on_markers(calib_4pt, K_mat, t_prepped)
    elif len(c_prepped) >= 4:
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
        "self_calibrated": bool(self_calibrated),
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

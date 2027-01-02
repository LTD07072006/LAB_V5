"""
1-Camera CCTV 3D Fire Localization via Ground-Plane Geometry (h + pitch/roll)
+ Optional Pure-NumPy 2D-to-3D Direct Lifting Head for Elevated Fires.

Zero room mesh, zero PnP, zero chessboard required at runtime.
Supports:
  1. Pure ground-plane ray intersection from mounting height `h` + camera tilt (`pitch_deg`, `roll_deg`)
     or explicit camera-frame floor normal `n_cam`.
  2. Strict floor-ray preservation: DepthART/relative depth is fallback-only when `xyz_floor is None`
     by default (`depth_fallback_only=True`), so valid floor rays always keep pure geometric accuracy.
  3. Pure-NumPy `CCTVDirectLiftingHead` (<0.05 ms CPU, no PyTorch needed at runtime) using 22-D
     physics-informed features from `(kx, ky, box_xyxy, K, h, n_cam)` to classify floor vs elevated
     and predict `z_elev` + direct depth for tables, cabinets, shelves, and near-horizon rays.
  4. Analytical pixel-to-3D sensitivity Jacobian ||dP/d(u,v)||_F + Sensitivity-Weighted EMA
     + Temporal Outlier Gate (`jump_gate_m=0.85`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import inspect
import math

from anisotropic_3d_filter import (
    Anisotropic3DInformationFilter,
    AnisotropicFilterConfig,
    build_full_rank_measurement_cov,
)
from conformal_3d_ellipsoid import classify_conformal_stratum
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np


def _call_build_full_rank_cov(
    cov_ray_3d: Optional[np.ndarray],
    n_cam: np.ndarray,
    xyz_cam: np.ndarray,
    *,
    is_elevated: bool = False,
    cfg: Optional[AnisotropicFilterConfig] = None,
    sigma_z_elev_m: Optional[float] = None,
    sigma_z_direct_m: Optional[float] = None,
    cov_calib_3d: Optional[np.ndarray] = None,
    elev_source: Optional[str] = None,
    elev_prob: Optional[float] = None,
    xyz_alt_diff: Optional[np.ndarray] = None,
    extra_radial_sigma_m: float = 0.0,
) -> np.ndarray:
    """Crash-proof wrapper forwarding optional mixture/radial kwargs when supported."""
    params = inspect.signature(build_full_rank_measurement_cov).parameters
    kwargs: dict[str, Any] = {
        "is_elevated": is_elevated,
        "cfg": cfg,
        "sigma_z_elev_m": sigma_z_elev_m,
        "sigma_z_direct_m": sigma_z_direct_m,
        "cov_calib_3d": cov_calib_3d,
        "elev_source": elev_source,
    }
    if "elev_prob" in params:
        kwargs["elev_prob"] = elev_prob
    if "xyz_alt_diff" in params:
        kwargs["xyz_alt_diff"] = xyz_alt_diff
    if "extra_radial_sigma_m" in params:
        kwargs["extra_radial_sigma_m"] = float(extra_radial_sigma_m)
    return build_full_rank_measurement_cov(cov_ray_3d, n_cam, xyz_cam, **kwargs)


LEG_EPS_DIST = 1e-12
LEGACY_LIFTING_WEIGHTS = Path(__file__).parent / "weights" / "cctv_lifting_head.npz"
LEGACY_CTX_LIFTING_WEIGHTS = Path(__file__).parent / "weights" / "cctv_lifting_head_ctx.npz"
DEFAULT_LIFTING_HETERO_2S_WEIGHTS = (
    Path(__file__).parent / "weights" / "cctv_lifting_head_ctx_hetero_2stage.npz"
)
DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS = (
    Path(__file__).parent / "weights" / "cctv_lifting_head_ctx_hetero_compact.npz"
)
DEFAULT_LIFTING_WEIGHTS = DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS


def _has_distortion(dist_coeffs: Optional[Sequence[float]]) -> bool:
    if dist_coeffs is None:
        return False
    arr = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
    return bool(arr.size > 0 and np.any(np.abs(arr) > LEG_EPS_DIST))


def _undistort_pixel(
    u: float,
    v: float,
    K: np.ndarray,
    dist_coeffs: Sequence[float],
) -> Tuple[float, float]:
    """Map a single raw pixel (u, v) to undistorted pinhole coordinates under K."""
    import cv2

    pts = np.array([[[float(u), float(v)]]], dtype=np.float64)
    dist = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 40, 1e-12)
    out = cv2.undistortPoints(pts, np.asarray(K, dtype=np.float64), dist, None, np.asarray(K, dtype=np.float64), criteria=crit)
    return float(out[0, 0, 0]), float(out[0, 0, 1])


def _undistort_kpt_and_box(
    kx: float,
    ky: float,
    box_xyxy: Sequence[float],
    K: np.ndarray,
    dist_coeffs: Sequence[float],
) -> Tuple[float, float, Tuple[float, float, float, float]]:
    """Batched 5-point undistortion for keypoint and box edge midpoints under K."""
    import cv2

    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bcx, bcy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    pts = np.array(
        [[[kx, ky]], [[x1, bcy]], [[x2, bcy]], [[bcx, y1]], [[bcx, y2]]],
        dtype=np.float64,
    )
    dist = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
    Ka = np.asarray(K, dtype=np.float64)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 40, 1e-12)
    out = cv2.undistortPoints(pts, Ka, dist, None, Ka, criteria=crit).reshape(5, 2)
    gx1, gx2 = min(float(out[1, 0]), float(out[2, 0])), max(float(out[1, 0]), float(out[2, 0]))
    gy1, gy2 = min(float(out[3, 1]), float(out[4, 1])), max(float(out[3, 1]), float(out[4, 1]))
    return float(out[0, 0]), float(out[0, 1]), (gx1, gy1, gx2, gy2)


def floor_normal_from_tilt(pitch_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """
    Compute unit floor normal in OpenCV camera frame (X right, Y down, Z forward)
    from camera downward pitch (degrees, >0 means tilted down toward floor) and roll (degrees).
    """
    p = np.deg2rad(pitch_deg)
    r = np.deg2rad(roll_deg)
    n = np.array(
        [
            np.sin(r) * np.cos(p),
            -np.cos(r) * np.cos(p),
            -np.sin(p),
        ],
        dtype=np.float64,
    )
    return n / np.linalg.norm(n)


def tilt_from_floor_normal(n_cam: np.ndarray) -> Tuple[float, float]:
    """Return (pitch_deg, roll_deg) from unit camera-frame floor normal n_cam."""
    n = np.asarray(n_cam, dtype=np.float64)
    n = n / np.linalg.norm(n)
    pitch_deg = float(np.rad2deg(np.arcsin(np.clip(-n[2], -1.0, 1.0))))
    roll_deg = float(np.rad2deg(np.arctan2(n[0], -n[1])))
    return pitch_deg, roll_deg


def estimate_roll_from_vertical_vp(
    bgr: np.ndarray,
    K: np.ndarray,
    seed: int = 42,
) -> Optional[float]:
    """
    Estimate camera roll (degrees) from near-vertical scene lines via OpenCV LSD + RANSAC.
    Returns None if too few vertical structural segments are found.
    """
    import cv2

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines, _, _, _ = lsd.detect(gray)
    if lines is None or len(lines) < 4:
        return None

    H, _ = gray.shape
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    great_circles, weights = [], []

    for ln in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = [float(v) for v in ln]
        dx, dy = x2 - x1, y2 - y1
        length = float(np.hypot(dx, dy))
        if length < max(18.0, 0.03 * H):
            continue
        if np.rad2deg(np.arctan2(abs(dx), abs(dy) + 1e-9)) > 18.0:
            continue
        p1 = np.array([(x1 - cx) / fx, (y1 - cy) / fy, 1.0], dtype=np.float64)
        p2 = np.array([(x2 - cx) / fx, (y2 - cy) / fy, 1.0], dtype=np.float64)
        gc = np.cross(p1, p2)
        gn = np.linalg.norm(gc)
        if gn < 1e-8:
            continue
        great_circles.append(gc / gn)
        weights.append(length)

    if len(great_circles) < 3:
        return None

    G = np.array(great_circles, dtype=np.float64)
    W_arr = np.array(weights, dtype=np.float64)
    M = len(G)
    rng = np.random.default_rng(seed)
    ang_thresh = np.sin(np.deg2rad(1.5))
    best_score, best_inliers = -1.0, None

    for _ in range(min(300, M * (M - 1) // 2 + 1)):
        i, j = rng.choice(M, size=2, replace=False)
        v = np.cross(G[i], G[j])
        vn = np.linalg.norm(v)
        if vn < 1e-8:
            continue
        v = v / vn
        if abs(v[1]) < 0.75:
            continue
        if v[1] > 0:
            v = -v
        inliers = np.abs(G @ v) < ang_thresh
        score = float((W_arr * inliers).sum())
        if score > best_score:
            best_score = score
            best_inliers = inliers

    if best_inliers is None or best_inliers.sum() < 3:
        return None

    G_in = G[best_inliers] * np.sqrt(W_arr[best_inliers])[:, None]
    _, _, vt = np.linalg.svd(G_in, full_matrices=False)
    v_ref = vt[-1]
    if v_ref[1] > 0:
        v_ref = -v_ref
    v_ref /= np.linalg.norm(v_ref)
    _, roll_deg = tilt_from_floor_normal(v_ref)
    return roll_deg


def estimate_floor_normal_from_depth(
    depth_map: np.ndarray,
    K: np.ndarray,
    v_min: float = 0.62,
    n_iter: int = 250,
    seed: int = 42,
) -> Optional[np.ndarray]:
    """
    Estimate camera-frame floor normal n_cam via RANSAC plane fitting on near-floor depth pixels.
    Only extracts orientation n_cam; ignores depth scale completely.
    """
    H, W = depth_map.shape
    vs = np.linspace(int(v_min * H), int(0.96 * H), 44, dtype=int)
    us = np.linspace(int(0.06 * W), int(0.94 * W), 60, dtype=int)
    uu, vv = np.meshgrid(us, vs)
    uu = uu.ravel().astype(np.float64)
    vv = vv.ravel().astype(np.float64)
    zz = depth_map[vv.astype(int), uu.astype(int)].astype(np.float64)
    valid = np.isfinite(zz) & (zz > 0.3)
    uu, vv, zz = uu[valid], vv[valid], zz[valid]
    if len(zz) < 50:
        return None

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    pts = np.stack([(uu - cx) / fx * zz, (vv - cy) / fy * zz, zz], axis=1)

    rng = np.random.default_rng(seed)
    N = len(pts)
    best_inliers, best_cnt = None, -1
    thresh = max(0.05, 0.035 * float(np.median(zz)))

    for _ in range(n_iter):
        idx = rng.choice(N, size=3, replace=False)
        p0, p1, p2 = pts[idx[0]], pts[idx[1]], pts[idx[2]]
        n = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(n)
        if norm < 1e-6:
            continue
        n = n / norm
        if abs(n[1]) < 0.65:
            continue
        if n[1] > 0:
            n = -n
        d = -float(np.dot(n, p0))
        if d <= 0.3:
            continue
        inliers = np.abs(pts @ n + d) < thresh
        cnt = int(inliers.sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_inliers = inliers

    if best_inliers is None or best_cnt < 25:
        return None
    in_pts = pts[best_inliers]
    centroid = in_pts.mean(axis=0)
    _, _, vt = np.linalg.svd(in_pts - centroid, full_matrices=False)
    n = vt[-1]
    if n[1] > 0:
        n = -n
    return n / np.linalg.norm(n)


def auto_estimate_floor_normal(
    depth_map: np.ndarray,
    K: np.ndarray,
    bgr: Optional[np.ndarray] = None,
    v_min: float = 0.62,
    pitch_bias_deg: float = 0.0,
) -> Optional[np.ndarray]:
    """
    1-shot CCTV auto-tilt estimator: gets pitch from depth RANSAC and optionally
    refines roll from vertical vanishing point (more accurate roll than depth).
    """
    n_depth = estimate_floor_normal_from_depth(depth_map, K, v_min=v_min)
    if n_depth is None:
        return None
    pitch_deg, roll_deg = tilt_from_floor_normal(n_depth)
    pitch_deg = float(np.clip(pitch_deg - pitch_bias_deg, 1.0, 60.0))
    if bgr is not None:
        roll_vp = estimate_roll_from_vertical_vp(bgr, K)
        if roll_vp is not None and abs(roll_vp - roll_deg) < 8.0:
            roll_deg = roll_vp
    return floor_normal_from_tilt(pitch_deg, roll_deg)


def estimate_floor_normal_geocalib(
    image_path: Path | str,
    fx_prior: Optional[float] = None,
    device: str = "cpu",
    geocalib_model=None,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    1-shot CCTV auto-calibration via GeoCalib (Veicht et al., ECCV 2024).
    Lazy-imports `geocalib` so pure-NumPy runtime remains dependency-free.

    Returns:
        (n_cam, K_pred, pitch_deg, roll_deg)
    """
    import torch
    from geocalib import GeoCalib

    model = geocalib_model if geocalib_model is not None else GeoCalib().to(device).eval()
    img = model.load_image(str(image_path)).to(device)
    H, W = int(img.shape[-2]), int(img.shape[-1])
    priors = None
    if fx_prior is not None:
        priors = {"focal": torch.tensor([float(fx_prior)], dtype=torch.float32, device=device)}

    with torch.no_grad():
        res = model.calibrate(img, priors=priors)

    rp_deg = torch.rad2deg(res["gravity"].rp).detach().cpu().numpy().reshape(2)
    roll_deg = float(rp_deg[0])
    # GeoCalib positive pitch corresponds to downward camera tilt; clamp to physical CCTV range
    pitch_deg = float(np.clip(abs(float(rp_deg[1])), 1.0, 60.0))
    f_vals = res["camera"].f.detach().cpu().numpy().reshape(-1)
    fx = float(f_vals[0])
    fy = float(f_vals[1]) if len(f_vals) > 1 else fx
    K_pred = np.array([[fx, 0.0, W / 2.0], [0.0, fy, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    n_cam = floor_normal_from_tilt(pitch_deg, roll_deg)
    return n_cam, K_pred, pitch_deg, roll_deg


def calibrate_from_two_floor_points(
    uv1: Sequence[float],
    uv2: Sequence[float],
    K: np.ndarray,
    height_m: float,
    dist1_m: float,
    dist2_m: float,
    pair_dist_m: Optional[float] = None,
    slant_dist: bool = False,
    solve_focal: bool = False,
    dist_coeffs: Optional[Sequence[float]] = None,
    return_cov: bool = False,
    sigma_tape_m: float = 0.03,
    sigma_height_m: float = 0.03,
    sigma_click_px: float = 1.5,
) -> Union[
    Tuple[np.ndarray, np.ndarray, float, float, float],
    Tuple[np.ndarray, np.ndarray, float, float, float, np.ndarray],
]:
    """
    Practical zero-chessboard 2-Point Field Calibration for fixed indoor CCTV cameras.

    An installer clicks 2 visible floor reference points (u1, v1), (u2, v2) and enters:
      - height_m: tape-measured camera mounting height above the floor (m)
      - dist1_m, dist2_m: horizontal floor distances from camera nadir to point 1 & 2
        (or 3D camera-to-point laser distances if `slant_dist=True`)
      - pair_dist_m (optional): tape-measured floor distance between point 1 and point 2.
        If `pair_dist_m` is provided, the system is over-determined (3 equations for 2 angles)
        and can optionally solve `fx` jointly (`solve_focal=True`, zero datasheet FOV needed).
      - return_cov: if True, also return a (3, 3) SPD calibration covariance matrix in
        `(pitch_rad, roll_rad, height_m)` units.

    Returns:
        `(n_cam, K_out, pitch_deg, roll_deg, rms_residual_m)` when `return_cov=False`,
        or `(n_cam, K_out, pitch_deg, roll_deg, rms_residual_m, calib_cov)` when `return_cov=True`.
    """
    from scipy.optimize import least_squares

    K_base = np.asarray(K, dtype=np.float64).copy()
    u1, v1 = float(uv1[0]), float(uv1[1])
    u2, v2 = float(uv2[0]), float(uv2[1])
    if _has_distortion(dist_coeffs):
        u1, v1 = _undistort_pixel(u1, v1, K_base, dist_coeffs)
        u2, v2 = _undistort_pixel(u2, v2, K_base, dist_coeffs)
    cx, cy = float(K_base[0, 2]), float(K_base[1, 2])
    fx0 = float(K_base[0, 0])
    aspect = float(K_base[1, 1]) / max(fx0, 1e-6)
    h = float(height_m)

    if solve_focal and pair_dist_m is None:
        raise ValueError("solve_focal=True requires pair_dist_m for 3-equation identifiability.")

    def _eval_pts(pitch_deg: float, roll_deg: float, fx: float):
        fy = fx * aspect
        n = floor_normal_from_tilt(pitch_deg, roll_deg)
        d1 = np.array([(u1 - cx) / fx, (v1 - cy) / fy, 1.0], dtype=np.float64)
        d2 = np.array([(u2 - cx) / fx, (v2 - cy) / fy, 1.0], dtype=np.float64)
        den1 = float(np.dot(n, d1))
        den2 = float(np.dot(n, d2))
        if den1 >= -0.015 or den2 >= -0.015:
            return None, None
        X1 = (-h / den1) * d1
        X2 = (-h / den2) * d2
        return X1, X2

    def _residuals(params: np.ndarray) -> np.ndarray:
        pitch_deg = float(params[0])
        roll_deg = float(params[1])
        fx = float(params[2]) if solve_focal else fx0
        X1, X2 = _eval_pts(pitch_deg, roll_deg, fx)
        if X1 is None or X2 is None:
            return np.full(3 if pair_dist_m is not None else 2, 50.0, dtype=np.float64)
        if slant_dist:
            r1 = float(np.linalg.norm(X1)) - float(dist1_m)
            r2 = float(np.linalg.norm(X2)) - float(dist2_m)
        else:
            r1 = float(np.sqrt(max(0.0, float(np.dot(X1, X1)) - h * h))) - float(dist1_m)
            r2 = float(np.sqrt(max(0.0, float(np.dot(X2, X2)) - h * h))) - float(dist2_m)
        if pair_dist_m is not None:
            r3 = float(np.linalg.norm(X1 - X2)) - float(pair_dist_m)
            return np.array([r1, r2, r3], dtype=np.float64)
        return np.array([r1, r2], dtype=np.float64)

    best_sol = None
    lb = [1.0, -25.0, 0.4 * fx0] if solve_focal else [1.0, -25.0]
    ub = [75.0, 25.0, 2.5 * fx0] if solve_focal else [75.0, 25.0]

    for p_init in (8.0, 18.0, 32.0):
        x0 = np.array([p_init, 0.0, fx0], dtype=np.float64) if solve_focal else np.array([p_init, 0.0], dtype=np.float64)
        sol = least_squares(_residuals, x0, bounds=(lb, ub), method="trf", ftol=1e-10, xtol=1e-10, max_nfev=200)
        if best_sol is None or sol.cost < best_sol.cost:
            best_sol = sol

    pitch_hat = float(best_sol.x[0])
    roll_hat = float(best_sol.x[1])
    fx_hat = float(best_sol.x[2]) if solve_focal else fx0
    K_out = K_base.copy()
    K_out[0, 0] = fx_hat
    K_out[1, 1] = fx_hat * aspect
    n_cam = floor_normal_from_tilt(pitch_hat, roll_hat)
    rms_m = float(np.sqrt(np.mean(best_sol.fun ** 2)))
    if not return_cov:
        return n_cam, K_out, pitch_hat, roll_hat, rms_m

    max_var_rad = float(np.radians(5.0)) ** 2
    min_var_rad = 1e-10
    var_h = max(float(sigma_height_m) ** 2, 1e-10)
    var_tape = max(float(sigma_tape_m) ** 2, 1e-10)
    var_click = max(float(sigma_click_px) ** 2, 1e-10)

    # Exact Implicit Function Theorem (IFT) covariance propagation:
    #   theta = [alpha_rad, rho_rad (, fx)]
    #   y     = [d1, d2, (d12,) u1, v1, u2, v2, h]
    #   A     = -(J_theta^T J_theta + 1e-8 I)^-1 J_theta^T J_y
    #   M     = vstack([A[:2, :], e_h^T])
    #   calib_cov = M @ Sigma_y @ M^T
    has_pair = pair_dist_m is not None

    def _eval_res_ift(theta_rad: np.ndarray, y_vec: np.ndarray) -> np.ndarray:
        a_deg = float(np.rad2deg(theta_rad[0]))
        r_deg = float(np.rad2deg(theta_rad[1]))
        fx_v = float(theta_rad[2]) if solve_focal else fx0
        fy_v = fx_v * aspect
        if has_pair:
            d1_v, d2_v, d12_v, u1_v, v1_v, u2_v, v2_v, h_v = [float(v) for v in y_vec]
        else:
            d1_v, d2_v, u1_v, v1_v, u2_v, v2_v, h_v = [float(v) for v in y_vec]
            d12_v = 0.0
        n_v = floor_normal_from_tilt(a_deg, r_deg)
        ray1 = np.array([(u1_v - cx) / fx_v, (v1_v - cy) / fy_v, 1.0], dtype=np.float64)
        ray2 = np.array([(u2_v - cx) / fx_v, (v2_v - cy) / fy_v, 1.0], dtype=np.float64)
        den1 = float(np.dot(n_v, ray1))
        den2 = float(np.dot(n_v, ray2))
        if den1 >= -0.015 or den2 >= -0.015:
            return np.full(3 if has_pair else 2, np.nan, dtype=np.float64)
        X1_v = (-h_v / den1) * ray1
        X2_v = (-h_v / den2) * ray2
        if slant_dist:
            res1 = float(np.linalg.norm(X1_v)) - d1_v
            res2 = float(np.linalg.norm(X2_v)) - d2_v
        else:
            res1 = float(np.sqrt(max(1e-12, float(np.dot(X1_v, X1_v)) - h_v * h_v))) - d1_v
            res2 = float(np.sqrt(max(1e-12, float(np.dot(X2_v, X2_v)) - h_v * h_v))) - d2_v
        if has_pair:
            res3 = float(np.linalg.norm(X1_v - X2_v)) - d12_v
            return np.array([res1, res2, res3], dtype=np.float64)
        return np.array([res1, res2], dtype=np.float64)

    theta_opt = (
        np.array([np.deg2rad(pitch_hat), np.deg2rad(roll_hat), fx_hat], dtype=np.float64)
        if solve_focal
        else np.array([np.deg2rad(pitch_hat), np.deg2rad(roll_hat)], dtype=np.float64)
    )
    if has_pair:
        y_opt = np.array([float(dist1_m), float(dist2_m), float(pair_dist_m), u1, v1, u2, v2, h], dtype=np.float64)
        sig_y_sq = np.array([var_tape, var_tape, var_tape, var_click, var_click, var_click, var_click, var_h], dtype=np.float64)
        eps_y = np.array([1e-5, 1e-5, 1e-5, 1e-3, 1e-3, 1e-3, 1e-3, 1e-5], dtype=np.float64)
    else:
        y_opt = np.array([float(dist1_m), float(dist2_m), u1, v1, u2, v2, h], dtype=np.float64)
        sig_y_sq = np.array([var_tape, var_tape, var_click, var_click, var_click, var_click, var_h], dtype=np.float64)
        eps_y = np.array([1e-5, 1e-5, 1e-3, 1e-3, 1e-3, 1e-3, 1e-5], dtype=np.float64)

    eps_theta = (
        np.array([1e-6, 1e-6, max(1e-3, 1e-5 * fx_hat)], dtype=np.float64)
        if solve_focal
        else np.array([1e-6, 1e-6], dtype=np.float64)
    )

    m_eq = 3 if has_pair else 2
    p_dim = int(theta_opt.size)
    n_y = int(y_opt.size)
    J_theta = np.empty((m_eq, p_dim), dtype=np.float64)
    J_y = np.empty((m_eq, n_y), dtype=np.float64)
    ift_ok = True
    for j in range(p_dim):
        dt = np.zeros(p_dim, dtype=np.float64)
        dt[j] = eps_theta[j]
        rp = _eval_res_ift(theta_opt + dt, y_opt)
        rm = _eval_res_ift(theta_opt - dt, y_opt)
        if not (np.all(np.isfinite(rp)) and np.all(np.isfinite(rm))):
            ift_ok = False
            break
        J_theta[:, j] = (rp - rm) / (2.0 * eps_theta[j])

    if ift_ok:
        for j in range(n_y):
            dy = np.zeros(n_y, dtype=np.float64)
            dy[j] = eps_y[j]
            rp = _eval_res_ift(theta_opt, y_opt + dy)
            rm = _eval_res_ift(theta_opt, y_opt - dy)
            if not (np.all(np.isfinite(rp)) and np.all(np.isfinite(rm))):
                ift_ok = False
                break
            J_y[:, j] = (rp - rm) / (2.0 * eps_y[j])

    if ift_ok and np.all(np.isfinite(J_theta)) and np.all(np.isfinite(J_y)):
        H_tt = J_theta.T @ J_theta + 1e-8 * np.eye(p_dim, dtype=np.float64)
        try:
            H_inv_Jt = np.linalg.solve(H_tt, J_theta.T)
            A_full = -(H_inv_Jt @ J_y)
            e_h = np.zeros((1, n_y), dtype=np.float64)
            e_h[0, -1] = 1.0
            M = np.vstack([A_full[:2, :], e_h])  # (3, n_y)
            calib_cov = (M * sig_y_sq[None, :]) @ M.T

            # Residual-based variance scale inflation when over-determined (m > 2, dof = max(1, m - 2))
            if m_eq > p_dim:
                dof = max(1, m_eq - p_dim)
                r_hat = _eval_res_ift(theta_opt, y_opt)
                if np.all(np.isfinite(r_hat)):
                    rss = float(np.dot(r_hat, r_hat))
                    P_perp = np.eye(m_eq, dtype=np.float64) - J_theta @ H_inv_Jt
                    exp_res_cov = P_perp @ ((J_y * sig_y_sq[None, :]) @ J_y.T) @ P_perp.T
                    exp_rss_per_dof = float(np.trace(exp_res_cov)) / float(dof)
                    obs_rss_per_dof = rss / float(dof)
                    if exp_rss_per_dof > 1e-10 and obs_rss_per_dof > exp_rss_per_dof:
                        inflate = float(np.clip(obs_rss_per_dof / exp_rss_per_dof, 1.0, 4.0))
                        # Scale angle block (and its height cross-covariance by sqrt(inflate)) while keeping var_h exact
                        s_ang = float(np.sqrt(inflate))
                        S_inf = np.diag([s_ang, s_ang, 1.0])
                        calib_cov = S_inf @ calib_cov @ S_inf

            calib_cov = 0.5 * (calib_cov + calib_cov.T)
            # Cap extreme degenerate angle variances at (5 deg)^2 while preserving height variance & correlation
            for idx_a in (0, 1):
                if calib_cov[idx_a, idx_a] > max_var_rad:
                    sc = float(np.sqrt(max_var_rad / calib_cov[idx_a, idx_a]))
                    calib_cov[idx_a, :] *= sc
                    calib_cov[:, idx_a] *= sc
            eigvals, eigvecs = np.linalg.eigh(calib_cov)
            eigvals = np.maximum(eigvals, min_var_rad)
            calib_cov = (eigvecs * eigvals) @ eigvecs.T
            calib_cov = 0.5 * (calib_cov + calib_cov.T)
        except np.linalg.LinAlgError:
            calib_cov = np.diag([max_var_rad, max_var_rad, var_h]).astype(np.float64)
    else:
        calib_cov = np.diag([max_var_rad, max_var_rad, var_h]).astype(np.float64)

    return n_cam, K_out, pitch_hat, roll_hat, rms_m, calib_cov


def extract_lifting_features(
    kx: float,
    ky: float,
    box_xyxy: Sequence[float],
    W: int,
    H: int,
    K: np.ndarray,
    h_cam: float,
    n_cam: np.ndarray,
) -> np.ndarray:
    """
    22-D physics-informed geometric feature vector from 2D detection + 1-CCTV (h, tilt, K).
    Zero room mesh, zero AI depth, zero camera (x, y, yaw).
    """
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bw = max(x2 - x1, 1.0)
    bh = max(y2 - y1, 1.0)
    bcx = 0.5 * (x1 + x2)
    bcy = 0.5 * (y1 + y2)

    r_base = np.array([(kx - cx) / fx, (ky - cy) / fy, 1.0], dtype=np.float64)
    r_base_u = r_base / np.linalg.norm(r_base)
    r_top = np.array([(bcx - cx) / fx, (y1 - cy) / fy, 1.0], dtype=np.float64)
    r_top_u = r_top / np.linalg.norm(r_top)
    r_bot = np.array([(bcx - cx) / fx, (y2 - cy) / fy, 1.0], dtype=np.float64)
    r_bot_u = r_bot / np.linalg.norm(r_bot)

    denom_base = float(np.dot(n_cam, r_base))
    inv_z_floor = -denom_base / max(h_cam, 0.2)
    sin_dep_base = -float(np.dot(n_cam, r_base_u))
    sin_dep_top = -float(np.dot(n_cam, r_top_u))
    sin_dep_bot = -float(np.dot(n_cam, r_bot_u))

    ang_w = bw / fx
    ang_h = bh / fy
    z_floor_clip = float(np.clip(-h_cam / denom_base, 0.5, 40.0)) if denom_base < -0.02 else 40.0
    implied_h = np.log1p(z_floor_clip * ang_h)
    implied_w = np.log1p(z_floor_clip * ang_w)

    return np.array(
        [
            (kx - cx) / fx,
            (ky - cy) / fy,
            (bcx - cx) / fx,
            (bcy - cy) / fy,
            kx / W,
            ky / H,
            bw / W,
            bh / H,
            np.log(ang_w + 1e-4),
            np.log(ang_h + 1e-4),
            np.log(bw / bh + 1e-4),
            (ky - y2) / bh,
            h_cam,
            float(n_cam[0]),
            float(n_cam[1]),
            float(n_cam[2]),
            inv_z_floor,
            sin_dep_base,
            sin_dep_top,
            sin_dep_bot,
            implied_h,
            implied_w,
        ],
        dtype=np.float32,
    )


def extract_underbase_surface_context(
    frame_bgr: Optional[np.ndarray],
    kx: float,
    ky: float,
    box_xyxy: Sequence[float],
    K: np.ndarray,
    h_cam: float,
    n_cam: Optional[np.ndarray] = None,
    dist_coeffs: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """
    10-D Vectorized Row-Background-Subtracted Under-Base Facade & Criminisi Single-View Metrology
    descriptor (<0.10 ms CPU, pure NumPy).

    Subtracting the global row-wise median background cancels room horizon lines and wall shading
    gradients, isolating only the local supporting furniture facade directly beneath the flame base
    (skipping flame-glow pixels). From the facade termination row `v_bot`, computes exact Single-View
    Vertical Metrology:
        z_front    = -h_cam / (n_cam . r_bot)
        z_elev_svm = h_cam * (1 - (n_cam . r_top) / (n_cam . r_bot))
    Zero room mesh, zero memorized room coordinates, purely local appearance + calibrated geometry.
    """
    if frame_bgr is None or frame_bgr.size == 0 or n_cam is None:
        return np.zeros(10, dtype=np.float32)

    H, W = frame_bgr.shape[:2]
    x1, _, x2, y2 = [float(v) for v in box_xyxy]
    bw = max(8.0, x2 - x1)
    half_w = max(3, min(10, int(round(0.18 * bw))))
    cx_i = int(np.clip(round(kx), half_w, W - 1 - half_w))

    # Start just below the flame base while clearing the bright flame-base rim
    y_start = int(np.clip(round(max(ky + 5.0, min(y2 + 2.0, ky + 14.0))), 0, max(0, H - 12)))
    y_end = min(H - 4, y_start + int(0.48 * H))
    if y_end <= y_start + 10:
        return np.zeros(10, dtype=np.float32)

    # Fast row-wise room background median across 32 full-width columns (cancels horizon line!)
    xs_bg = np.linspace(8, max(9, W - 9), 32, dtype=int)
    bg_rows = np.median(frame_bgr[y_start:y_end, xs_bg].astype(np.float32), axis=1)  # (L, 3)

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    roll_active = n_cam is not None and abs(float(n_cam[0])) > 0.017
    slope_x = 0.0
    if roll_active:
        roll_rad = float(np.arctan2(float(n_cam[0]), -float(n_cam[1])))
        slope_x = -(fx / max(fy, 1e-6)) * float(np.tan(roll_rad))
        ys = np.arange(y_start, y_end, dtype=np.float64)
        cxs = np.clip(np.rint(kx + (ys - ky) * slope_x).astype(np.int64), half_w, W - 1 - half_w)
        offsets = np.arange(-half_w, half_w + 1, dtype=np.int64)
        strip = frame_bgr[ys.astype(np.int64)[:, None], cxs[:, None] + offsets[None, :]].astype(np.float32)
    else:
        strip = frame_bgr[y_start:y_end, cx_i - half_w : cx_i + half_w + 1].astype(np.float32)
    prof = np.median(strip, axis=1)  # (L, 3) in BGR
    L = len(prof)

    # Skip any residual flame-glow rows at top of strip (RGB warm glow or IR bright luma excess)
    strip_chroma = float(np.mean(np.abs(prof[:, 2] - prof[:, 1]) + np.abs(prof[:, 1] - prof[:, 0])))
    if strip_chroma < 8.0:
        bg_luma = bg_rows[:, 1] if bg_rows is not None else float(np.median(prof[L // 2 :, 1]))
        is_flame_row = (prof[:, 1] > 185.0) & ((prof[:, 1] - bg_luma) > 45.0)
    else:
        is_flame_row = ((prof[:, 2] - prof[:, 0]) > 45.0) & (prof[:, 2] > 130.0)
    start_off = 0
    while start_off < min(12, L - 10) and bool(is_flame_row[start_off]):
        start_off += 1
    if start_off > 0:
        y_start += start_off
        prof = prof[start_off:]
        bg_rows = bg_rows[start_off:]
        L = len(prof)

    anom = np.linalg.norm(prof - bg_rows, axis=1)  # (L,) foreground facade anomaly vs room bg

    # Vectorized sliding-window vertical step gradient (win=4, ~50x faster than Python loop)
    win = 4
    cs = np.vstack([np.zeros((1, 3), dtype=np.float32), np.cumsum(prof, axis=0)])
    grad = np.zeros(L, dtype=np.float32)
    if L > 2 * win:
        above = (cs[win : L - win] - cs[0 : L - 2 * win]) / float(win)
        below = (cs[2 * win : L] - cs[win : L - win]) / float(win)
        grad[win : L - win] = np.linalg.norm(below - above, axis=1)

    top_anom = float(np.median(anom[: min(8, L)]))
    bg_thr = max(10.0, 0.38 * top_anom)
    in_facade = anom >= bg_thr

    # Candidate 1: Background-subtracted facade termination row `v_bg_idx`
    v_bg_idx = 0
    if top_anom >= 10.0:
        false_run = 0
        for i in range(4, L):
            if not in_facade[i]:
                false_run += 1
                if false_run >= 3:
                    v_bg_idx = i - 2
                    break
            else:
                false_run = 0
        if v_bg_idx == 0:
            v_bg_idx = int(np.argmax(grad))
        lo_i = max(4, v_bg_idx - 5)
        hi_i = min(L - 4, v_bg_idx + 6)
        if hi_i > lo_i:
            v_bg_idx = lo_i + int(np.argmax(grad[lo_i:hi_i]))

    # Candidate 2: Global peak vertical gradient on background-subtracted anomaly profile
    anom_grad = np.zeros(L, dtype=np.float32)
    if L > 2 * win:
        cs_a = np.concatenate([[0.0], np.cumsum(anom)])
        a_above = (cs_a[win : L - win] - cs_a[0 : L - 2 * win]) / float(win)
        a_below = (cs_a[2 * win : L] - cs_a[win : L - win]) / float(win)
        anom_grad[win : L - win] = np.maximum(0.0, a_above - a_below)  # drop from facade -> bg
    peak_i = int(np.argmax(anom_grad))
    peak_drop = float(anom_grad[peak_i])

    has_dist = _has_distortion(dist_coeffs)
    kx_m, ky_m = _undistort_pixel(kx, ky, K, dist_coeffs) if has_dist else (kx, ky)
    r_top = np.array([(kx_m - cx) / fx, (ky_m - cy) / fy, 1.0], dtype=np.float64)
    den_top = float(np.dot(n_cam, r_top))

    def _metrology(idx: int) -> Tuple[float, float, float]:
        if idx < 4:
            return 0.0, 0.0, 0.0
        v_bot = float(y_start + idx)
        u_bot = (kx + (v_bot - ky) * slope_x) if roll_active else kx
        dv_norm = (math.hypot(u_bot - kx, v_bot - ky) if roll_active else (v_bot - ky)) / float(H)
        u_bm, v_bm = _undistort_pixel(u_bot, v_bot, K, dist_coeffs) if has_dist else (u_bot, v_bot)
        r_bot = np.array([(u_bm - cx) / fx, (v_bm - cy) / fy, 1.0], dtype=np.float64)
        den_bot = float(np.dot(n_cam, r_bot))
        if den_bot < -0.02 and v_bot > ky + 6.0:
            z_front = float(np.clip(-h_cam / den_bot, 0.5, 35.0))
            z_el = float(np.clip(h_cam * (1.0 - den_top / den_bot), 0.0, max(0.2, h_cam - 0.15)))
            log_z = float(np.log(z_front + 0.45))
        else:
            z_el = 0.0
            log_z = 0.0
        return dv_norm, z_el, log_z

    dv1, ze1, logz1 = _metrology(v_bg_idx)
    dv2, ze2, logz2 = _metrology(peak_i if peak_drop >= 6.0 else 0)

    # Facade uniformity & background-subtracted support confidence
    seg_end = max(6, min(L, v_bg_idx if v_bg_idx >= 6 else 12))
    prof_gray = 0.114 * prof[:, 0] + 0.587 * prof[:, 1] + 0.299 * prof[:, 2]
    facade_uniformity = float(1.0 / (1.0 + float(np.std(prof_gray[:seg_end])) / 10.0))
    top_anom_norm = float(np.clip(top_anom / 40.0, 0.0, 2.5))
    peak_drop_norm = float(np.clip(peak_drop / 30.0, 0.0, 2.5))
    has_facade = float(1.0 if (top_anom >= 10.0 and v_bg_idx >= 5) else 0.0)

    return np.array(
        [dv1, ze1, logz1, dv2, ze2, logz2, top_anom_norm, peak_drop_norm, facade_uniformity, has_facade],
        dtype=np.float32,
    )


class CCTVDirectLiftingHead:
    """Pure-NumPy 2-layer MLP exported from `train_cctv_lifting_head.py` (<0.05 ms CPU).
    Automatically supports both 22-D geometry-only weights and 32-D context-aware weights.
    """

    def __init__(self, weights_path: Path | str = DEFAULT_LIFTING_WEIGHTS, elev_thresh: Optional[float] = None):
        data = np.load(str(weights_path))
        self.feat_mean = data["feat_mean"].astype(np.float32)
        self.feat_std = data["feat_std"].astype(np.float32)
        self.in_dim = int(self.feat_mean.shape[0])
        self.w0 = data["w0"].astype(np.float32)
        self.b0 = data["b0"].astype(np.float32)
        self.w1 = data["w1"].astype(np.float32)
        self.b1 = data["b1"].astype(np.float32)
        self.w2 = data["w2"].astype(np.float32)
        self.b2 = data["b2"].astype(np.float32)
        self.out_dim = int(self.w2.shape[0])
        self.is_heteroscedastic = bool(self.out_dim >= 5)
        self.temp_ze = float(np.asarray(data["temp_ze"]).reshape(-1)[0]) if "temp_ze" in data else 1.0
        self.temp_lz = float(np.asarray(data["temp_lz"]).reshape(-1)[0]) if "temp_lz" in data else 1.0
        if "log_var_ze_bounds" in data:
            b_ze = np.asarray(data["log_var_ze_bounds"], dtype=np.float64).reshape(-1)
            self.log_var_ze_bounds = (float(b_ze[0]), float(b_ze[1]))
        else:
            self.log_var_ze_bounds = (-6.0, 0.5)
        if "log_var_lz_bounds" in data:
            b_lz = np.asarray(data["log_var_lz_bounds"], dtype=np.float64).reshape(-1)
            self.log_var_lz_bounds = (float(b_lz[0]), float(b_lz[1]))
        else:
            self.log_var_lz_bounds = (-6.5, 0.0)
        saved_t = float(data["elev_thresh"][0]) if "elev_thresh" in data else 0.5
        self.elev_thresh = float(saved_t if elev_thresh is None else elev_thresh)

    def _build_features_norm(
        self,
        kx: float,
        ky: float,
        box_xyxy: Sequence[float],
        W: int,
        H: int,
        K: np.ndarray,
        h_cam: float,
        n_cam: np.ndarray,
        frame_bgr: Optional[np.ndarray] = None,
        dist_coeffs: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        if _has_distortion(dist_coeffs):
            kx_g, ky_g, box_g = _undistort_kpt_and_box(kx, ky, box_xyxy, K, dist_coeffs)
        else:
            kx_g, ky_g, box_g = kx, ky, box_xyxy
        x_geom = extract_lifting_features(kx_g, ky_g, box_g, W, H, K, h_cam, n_cam)
        if self.in_dim == 32:
            x_ctx = extract_underbase_surface_context(
                frame_bgr, kx, ky, box_xyxy, K, h_cam, n_cam, dist_coeffs=dist_coeffs
            )
            x = np.concatenate([x_geom, x_ctx], axis=0)
        else:
            x = x_geom
        safe_std = np.where(self.feat_std > 1e-3, self.feat_std, 1.0)
        x_n = np.where(self.feat_std > 1e-3, (x - self.feat_mean) / safe_std, 0.0)
        return np.clip(x_n, -8.0, 8.0).astype(np.float32)

    def _forward_from_norm(self, x_n: np.ndarray) -> np.ndarray:
        h0 = np.maximum(0.0, self.w0 @ x_n + self.b0)
        h1 = np.maximum(0.0, self.w1 @ h0 + self.b1)
        return self.w2 @ h1 + self.b2

    def _forward_raw(
        self,
        kx: float,
        ky: float,
        box_xyxy: Sequence[float],
        W: int,
        H: int,
        K: np.ndarray,
        h_cam: float,
        n_cam: np.ndarray,
        frame_bgr: Optional[np.ndarray] = None,
        dist_coeffs: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        x_n = self._build_features_norm(
            kx, ky, box_xyxy, W, H, K, h_cam, n_cam, frame_bgr=frame_bgr, dist_coeffs=dist_coeffs
        )
        return self._forward_from_norm(x_n)

    def predict(
        self,
        kx: float,
        ky: float,
        box_xyxy: Sequence[float],
        W: int,
        H: int,
        K: np.ndarray,
        h_cam: float,
        n_cam: np.ndarray,
        frame_bgr: Optional[np.ndarray] = None,
        dist_coeffs: Optional[Sequence[float]] = None,
    ) -> Tuple[float, float, float]:
        """Returns (elev_prob, z_elev_m, z_cam_direct_m)."""
        elev_prob, z_elev_m, z_direct_m, _, _ = self.predict_with_uncertainty(
            kx, ky, box_xyxy, W, H, K, h_cam, n_cam, frame_bgr=frame_bgr, dist_coeffs=dist_coeffs
        )
        return elev_prob, z_elev_m, z_direct_m

    def predict_with_uncertainty(
        self,
        kx: float,
        ky: float,
        box_xyxy: Sequence[float],
        W: int,
        H: int,
        K: np.ndarray,
        h_cam: float,
        n_cam: np.ndarray,
        frame_bgr: Optional[np.ndarray] = None,
        dist_coeffs: Optional[Sequence[float]] = None,
    ) -> Tuple[float, float, float, Optional[float], Optional[float]]:
        """Returns (elev_prob, z_elev_m, z_direct_m, sigma_z_elev_m, sigma_z_direct_m).
        For legacy 3-output weights (out_dim < 5), the two sigma entries are (None, None).
        """
        x_n = self._build_features_norm(
            kx, ky, box_xyxy, W, H, K, h_cam, n_cam, frame_bgr=frame_bgr, dist_coeffs=dist_coeffs
        )
        out = self._forward_from_norm(x_n)
        elev_prob = float(1.0 / (1.0 + np.exp(-float(np.clip(out[0], -30.0, 30.0)))))
        z_elev_m = float(out[1])
        z_direct_m = float(np.clip(np.exp(float(np.clip(out[2], -2.0, 4.0))), 0.5, 35.0))
        if not self.is_heteroscedastic:
            return elev_prob, z_elev_m, z_direct_m, None, None
        ze_lo, ze_hi = self.log_var_ze_bounds
        lz_lo, lz_hi = self.log_var_lz_bounds
        sigma_z_elev_m = float(np.exp(0.5 * np.clip(out[3], ze_lo, ze_hi)))
        sigma_log_z = float(np.exp(0.5 * np.clip(out[4], lz_lo, lz_hi)))
        sigma_z_direct_m = float(z_direct_m * sigma_log_z)
        return elev_prob, z_elev_m, z_direct_m, sigma_z_elev_m, sigma_z_direct_m


@dataclass
class CCTVLocation3D:
    xyz_cam: np.ndarray
    distance_m: float
    sensitivity_m_per_px: float
    source: str  # "floor_geom" | "elev_plane_fused" | "elev_direct_depth" | "depth_fallback" | "gated_hold"
    z_elev_m: float = 0.0
    elev_prob: float = 0.0
    sigma_xyz_m: Optional[Tuple[float, float, float]] = None
    cov_3d_m: Optional[np.ndarray] = None
    cov_2d_px: Optional[np.ndarray] = None
    mahal_dist: Optional[float] = None
    k_lateral: Optional[float] = None
    k_depth: Optional[float] = None
    conformal_ellipsoid: Optional[object] = None
    sigma_z_elev_m: Optional[float] = None
    sigma_z_direct_m: Optional[float] = None
    plane_posterior: Optional[object] = None


class CCTVGroundPlaneLocalizer:
    """
    3D localizer for a fixed 1-camera CCTV knowing only mounting height `h` and tilt (`n_cam` or pitch/roll).
    """

    def __init__(
        self,
        height_m: float,
        K: np.ndarray,
        n_cam: Optional[np.ndarray] = None,
        pitch_deg: float = 20.0,
        roll_deg: float = 0.0,
        min_grazing_cos: float = 0.05,
        jump_gate_m: Optional[float] = 0.85,
        confirm_frames: int = 2,
        ema_alpha: float = 0.65,
        lifting_head: Optional[CCTVDirectLiftingHead] = None,
        blend_direct_thresh: float = 0.08,
        plane_rel_sigma: float = 1.4,
        elevation_prior=None,
        temporal_mode: str = "anisotropic_info",
        aniso_filter_cfg: Optional[AnisotropicFilterConfig] = None,
        fps: float = 10.0,
        dist_coeffs: Optional[Sequence[float]] = None,
        conformal_calibrator=None,
        conformal_alpha: float = 0.05,
        use_plane_mixture: bool = True,
        use_heteroscedastic_fusion: bool = True,
        calib_cov: Optional[np.ndarray] = None,
        sigma_f_rel: float = 0.0,
        use_fullstack_cov: bool = True,
        elev_median_window: int = 0,
        use_joint_surface_mop: bool = True,
    ):
        self.height_m = float(height_m)
        self.K = np.asarray(K, dtype=np.float64)
        if n_cam is not None:
            n = np.asarray(n_cam, dtype=np.float64)
            self.n_cam = n / np.linalg.norm(n)
        else:
            self.n_cam = floor_normal_from_tilt(pitch_deg, roll_deg)
        self.min_grazing_cos = float(min_grazing_cos)
        self.jump_gate_m = jump_gate_m
        self.confirm_frames = int(confirm_frames)
        self.ema_alpha = float(ema_alpha)
        self.lifting_head = lifting_head
        self.blend_direct_thresh = float(blend_direct_thresh)
        self.plane_rel_sigma = float(plane_rel_sigma)
        self.elevation_prior = elevation_prior
        self.temporal_mode = str(temporal_mode)
        self.fps = float(fps)
        self.dist_coeffs = (
            np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
            if dist_coeffs is not None
            else None
        )
        self.conformal_calibrator = conformal_calibrator
        self.conformal_alpha = float(conformal_alpha)
        self.use_plane_mixture = bool(use_plane_mixture)
        self.use_heteroscedastic_fusion = bool(use_heteroscedastic_fusion)
        self.use_joint_surface_mop = bool(use_joint_surface_mop)
        self.calib_cov = (
            np.asarray(calib_cov, dtype=np.float64).reshape(3, 3)
            if calib_cov is not None
            else None
        )
        self.sigma_f_rel = float(max(0.0, sigma_f_rel))
        self.use_fullstack_cov = bool(use_fullstack_cov)
        self.elev_median_window = int(elev_median_window)
        self._elev_prob_hist: deque = deque(maxlen=max(1, int(elev_median_window)))
        self._z_elev_hist: deque = deque(maxlen=max(1, int(elev_median_window)))
        self._aniso_filter: Optional[Anisotropic3DInformationFilter] = None
        if self.temporal_mode in ("anisotropic_info", "isotropic_kalman"):
            cfg_use = aniso_filter_cfg
            if cfg_use is None:
                cfg_use = AnisotropicFilterConfig(
                    isotropic_r_ablation=(self.temporal_mode == "isotropic_kalman")
                )
            self._aniso_filter = Anisotropic3DInformationFilter(cfg_use)

        # Temporal track state
        self._stable_xyz: Optional[np.ndarray] = None
        self._pending_xyz: Optional[np.ndarray] = None
        self._pending_count: int = 0
        self._last_z_elev_m: float = 0.0
        self._last_elev_prob: float = 0.0
        self._last_accepted_src: str = "floor_geom"

    def reset_track(self) -> None:
        self._stable_xyz = None
        self._pending_xyz = None
        self._pending_count = 0
        self._last_z_elev_m = 0.0
        self._last_elev_prob = 0.0
        self._last_accepted_src = "floor_geom"
        self._elev_prob_hist.clear()
        self._z_elev_hist.clear()
        if self._aniso_filter is not None:
            self._aniso_filter.reset()

    def _ray(self, u: float, v: float) -> np.ndarray:
        if _has_distortion(self.dist_coeffs):
            u, v = _undistort_pixel(u, v, self.K, self.dist_coeffs)
        fx, fy = float(self.K[0, 0]), float(self.K[1, 1])
        cx, cy = float(self.K[0, 2]), float(self.K[1, 2])
        return np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=np.float64)

    def _compute_calib_cov_3d(
        self,
        kx_geom: float,
        ky_geom: float,
        eff_h: float,
    ) -> Optional[np.ndarray]:
        """Compute 3x3 calibration covariance J_calib @ calib_cov @ J_calib.T + optional focal Jacobian."""
        if self.calib_cov is None and self.sigma_f_rel <= 0.0:
            return None
        h = max(0.25, float(eff_h))
        n = self.n_cam
        fx, fy = float(self.K[0, 0]), float(self.K[1, 1])
        cx, cy = float(self.K[0, 2]), float(self.K[1, 2])
        rx = (float(kx_geom) - cx) / fx
        ry = (float(ky_geom) - cy) / fy
        ray = np.array([rx, ry, 1.0], dtype=np.float64)
        d = float(np.dot(n, ray))
        d_safe = min(d, -0.02)
        cov_c = np.zeros((3, 3), dtype=np.float64)
        if self.calib_cov is not None:
            p = float(np.arcsin(np.clip(-n[2], -1.0, 1.0)))
            r = float(np.arctan2(n[0], -n[1]))
            sin_p, cos_p = float(np.sin(p)), float(np.cos(p))
            sin_r, cos_r = float(np.sin(r)), float(np.cos(r))
            dn_dp = np.array([-sin_r * sin_p, cos_r * sin_p, -cos_p], dtype=np.float64)
            dn_dr = np.array([cos_r * cos_p, sin_r * cos_p, 0.0], dtype=np.float64)
            inv_d2_h = h / (d_safe * d_safe)
            J_alpha = inv_d2_h * float(np.dot(dn_dp, ray)) * ray
            J_roll = inv_d2_h * float(np.dot(dn_dr, ray)) * ray
            J_h = -(1.0 / d_safe) * ray
            J_calib = np.column_stack([J_alpha, J_roll, J_h])
            cov_c += J_calib @ self.calib_cov @ J_calib.T
        if self.sigma_f_rel > 0.0:
            # Exact analytical Jacobian d(z * ray) / d(ln f) for unknown-f self-calibration
            z = -h / d_safe
            dr_dlogf = np.array([-rx, -ry, 0.0], dtype=np.float64)
            dz_dlogf = -(z / d_safe) * float(np.dot(n, dr_dlogf))
            J_logf = dz_dlogf * ray + z * dr_dlogf
            sf = float(min(self.sigma_f_rel, 0.35))
            cov_c += (sf * sf) * np.outer(J_logf, J_logf)
            # Bounded transverse uncalibrated-intrinsics pointing floor (principal-point / k1 residual)
            r_hat = ray / max(float(np.linalg.norm(ray)), 1e-9)
            P_perp = np.eye(3, dtype=np.float64) - np.outer(r_hat, r_hat)
            sig_trans = z * min(0.015, 0.12 * sf)
            cov_c += (sig_trans * sig_trans) * P_perp
        return 0.5 * (cov_c + cov_c.T)

    def _plane_jacobian_3x2(
        self,
        kx_geom: float,
        ky_geom: float,
        eff_h: float,
    ) -> Optional[np.ndarray]:
        """Analytical 3x2 ray-plane intersection Jacobian dP/d(u, v)."""
        if eff_h <= 0.1:
            return None
        fx, fy = float(self.K[0, 0]), float(self.K[1, 1])
        cx, cy = float(self.K[0, 2]), float(self.K[1, 2])
        ray = np.array([(float(kx_geom) - cx) / fx, (float(ky_geom) - cy) / fy, 1.0], dtype=np.float64)
        denom = float(np.dot(self.n_cam, ray))
        if denom >= -0.02:
            return None
        z = -float(eff_h) / denom
        dr_du = np.array([1.0 / fx, 0.0, 0.0], dtype=np.float64)
        dr_dv = np.array([0.0, 1.0 / fy, 0.0], dtype=np.float64)
        dz_du = -z * float(np.dot(self.n_cam, dr_du)) / denom
        dz_dv = -z * float(np.dot(self.n_cam, dr_dv)) / denom
        return np.column_stack([z * dr_du + dz_du * ray, z * dr_dv + dz_dv * ray])

    def _direct_jacobian_3x2(self, z_direct: float) -> np.ndarray:
        """Analytical 3x2 direct-depth angular Jacobian d(z_direct * ray)/d(u, v)."""
        fx, fy = float(self.K[0, 0]), float(self.K[1, 1])
        zd = float(z_direct)
        return np.array(
            [
                [zd / fx, 0.0],
                [0.0, zd / fy],
                [0.0, 0.0],
            ],
            dtype=np.float64,
        )

    def intersect_plane(self, u: float, v: float, plane_height_m: float = 0.0) -> Tuple[Optional[np.ndarray], float]:
        """
        Intersect pixel ray (u, v) with horizontal plane at world height `plane_height_m`
        (n_cam^T X + (height_m - plane_height_m) = 0).
        Returns (xyz_cam, sensitivity_m_per_px). Returns (None, inf) if ray misses plane.
        """
        eff_h = self.height_m - float(plane_height_m)
        if eff_h <= 0.1:
            return None, float("inf")
        ray = self._ray(u, v)
        denom = float(np.dot(self.n_cam, ray))
        if denom >= -self.min_grazing_cos:
            return None, float("inf")

        z = -eff_h / denom
        xyz = z * ray

        fx, fy = float(self.K[0, 0]), float(self.K[1, 1])
        dray_du = np.array([1.0 / fx, 0.0, 0.0], dtype=np.float64)
        dray_dv = np.array([0.0, 1.0 / fy, 0.0], dtype=np.float64)

        dz_du = (eff_h / (denom * denom)) * float(np.dot(self.n_cam, dray_du))
        dz_dv = (eff_h / (denom * denom)) * float(np.dot(self.n_cam, dray_dv))

        dP_du = dz_du * ray + z * dray_du
        dP_dv = dz_dv * ray + z * dray_dv
        sens = float(np.sqrt(np.dot(dP_du, dP_du) + np.dot(dP_dv, dP_dv)))
        return xyz, sens

    def intersect_floor(self, u: float, v: float) -> Tuple[Optional[np.ndarray], float]:
        """Intersect pixel ray (u, v) with floor plane z_world = 0."""
        return self.intersect_plane(u, v, plane_height_m=0.0)

    def fit_disparity_to_floor(
        self,
        rel_disparity: np.ndarray,
        v_min_frac: float = 0.55,
        v_max_frac: float = 0.95,
    ) -> Optional[Tuple[float, float]]:
        """
        Fit linear inverse-depth model: 1 / Z_floor(u, v) ≈ a * rel_disparity(u, v) + b
        using analytical floor depths from (height_m, n_cam) on the lower image region.
        """
        H, W = rel_disparity.shape
        vs = np.linspace(int(v_min_frac * H), int(v_max_frac * H), 32, dtype=int)
        us = np.linspace(int(0.08 * W), int(0.92 * W), 48, dtype=int)
        uu, vv = np.meshgrid(us, vs)
        uu = uu.ravel()
        vv = vv.ravel()

        inv_z_list = []
        disp_list = []
        for u, v in zip(uu, vv):
            xyz, sens = self.intersect_floor(float(u), float(v))
            if xyz is None or xyz[2] <= 0.3 or xyz[2] > 40.0 or sens > 0.5:
                continue
            d_val = float(rel_disparity[v, u])
            if not np.isfinite(d_val):
                continue
            inv_z_list.append(1.0 / float(xyz[2]))
            disp_list.append(d_val)

        if len(inv_z_list) < 30:
            return None

        x = np.array(disp_list, dtype=np.float64)
        y = np.array(inv_z_list, dtype=np.float64)
        A = np.stack([x, np.ones_like(x)], axis=1)

        coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        res = np.abs(A @ coef - y)
        keep = res <= np.percentile(res, 65)
        if keep.sum() < 20:
            return float(coef[0]), float(coef[1])
        coef2, _, _, _ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
        return float(coef2[0]), float(coef2[1])

    def _localize_from_static_prior(
        self,
        kx: float,
        ky: float,
        prior,
        prior_q,
        xyz_floor: Optional[np.ndarray],
        sens: float,
        use_temporal_filter: bool = False,
    ):
        """Continuous soft-transition 1-shot H_bg localization (no hard 0.28 m cliff)."""
        ray = self._ray(kx, ky)
        denom = float(np.dot(self.n_cam, ray))
        thr_p = float(getattr(prior, "elev_floor_thr_m", 0.28))
        soft_lo = min(0.14, 0.5 * thr_p)
        z_raw = float(prior_q.z_elev_m)
        glitch_depth = False
        if use_temporal_filter and self.elev_median_window >= 3:
            self._z_elev_hist.append(z_raw)
            self._elev_prob_hist.append(float(prior_q.confidence) if z_raw >= soft_lo else 0.0)
            if len(self._z_elev_hist) >= 3:
                z_med = float(np.median(self._z_elev_hist))
                glitch_depth = abs(z_med - z_raw) > 0.25
                z_raw = z_med
        z_plane_diag: Optional[float] = None
        z_direct_diag: Optional[float] = None
        xyz_alt_diff: Optional[np.ndarray] = None

        if z_raw < soft_lo and xyz_floor is not None:
            return xyz_floor, "floor_geom", 0.0, 0.0, 1.0, z_plane_diag, z_direct_diag, xyz_alt_diff, sens, None, None

        h_cap = max(0.3, self.height_m - 0.12)
        if z_raw < thr_p:
            w_soft = (z_raw - soft_lo) / max(thr_p - soft_lo, 1e-6)
            w_soft = float(np.clip(w_soft, 0.0, 1.0))
            z_elev_c = float(np.clip(w_soft * z_raw, 0.05, h_cap))
            elev_prob_out = float(prior_q.confidence) * w_soft
        else:
            z_elev_c = float(np.clip(z_raw, 0.14, h_cap))
            elev_prob_out = float(prior_q.confidence)

        z_elev_out = z_elev_c
        eff_h = self.height_m - z_elev_c
        z_bg = float(np.clip(prior_q.z_depth_m, 0.4, 35.0))
        z_direct_diag = z_bg
        if denom < -self.blend_direct_thresh and eff_h > 0.12:
            z_plane = -eff_h / denom
            z_plane_diag = z_plane
            if glitch_depth and 0.4 <= z_plane <= 35.0:
                w_plane_used = 1.0
                xyz = z_plane * ray
                src = "elev_static_prior"
            elif 0.4 <= z_plane <= 35.0 and abs(z_plane - z_bg) < 5.0:
                dz = abs(denom) * z_bg
                r = self.plane_rel_sigma
                w_plane = (dz * dz) / (dz * dz + r * r) if r > 0.0 else 0.5
                w_plane_used = float(w_plane)
                xyz = (w_plane * z_plane + (1.0 - w_plane) * z_bg) * ray
                src = "elev_static_prior"
            else:
                w_plane_used = 0.0
                xyz = z_bg * ray
                src = "elev_static_prior_depth"
        else:
            w_plane_used = 0.0
            xyz = z_bg * ray
            src = "elev_static_prior_depth"

        inst_sig = 0.0
        pid_q = int(getattr(prior_q, "plane_id", 0))
        if pid_q >= 2:
            p_map = getattr(prior, "_plane_by_id", None)
            if isinstance(p_map, dict) and pid_q in p_map:
                inst_sig = float(p_map[pid_q].sigma_m)
        sigma_local = max(0.7413 * float(getattr(prior_q, "h_iqr_m", 0.0)), inst_sig)
        rel_mae_p = float(getattr(prior, "floor_rel_mae", 0.03))
        sigma_align = rel_mae_p * max(eff_h, 0.3)
        conf_q = float(np.clip(getattr(prior_q, "confidence", 0.5), 0.25, 1.0))
        sigma_conf = 0.06 / conf_q
        sigma_z_elev_out = float(
            np.clip(
                math.sqrt(
                    sigma_local * sigma_local
                    + sigma_align * sigma_align
                    + sigma_conf * sigma_conf
                ),
                0.05,
                0.45,
            )
        )
        sigma_z_direct_out = float(
            np.clip(max(0.06, rel_mae_p + 0.03 / conf_q) * z_bg, 0.08, 2.5)
        )

        if xyz_floor is not None and 0.02 < elev_prob_out < 0.98:
            xyz_alt_diff = xyz - xyz_floor
        if not np.isfinite(sens):
            sens = 0.1
        return (
            xyz,
            src,
            z_elev_out,
            elev_prob_out,
            w_plane_used,
            z_plane_diag,
            z_direct_diag,
            xyz_alt_diff,
            sens,
            sigma_z_elev_out,
            sigma_z_direct_out,
        )

    def localize(
        self,
        kx: float,
        ky: float,
        box_xyxy: Optional[Sequence[float]] = None,
        image_size: Optional[Tuple[int, int]] = None,
        rel_disparity: Optional[np.ndarray] = None,
        disp_ab: Optional[Tuple[float, float]] = None,
        depth_fallback_only: bool = True,
        elev_margin_m: float = 0.5,
        use_temporal_filter: bool = True,
        frame_bgr: Optional[np.ndarray] = None,
        elevation_prior=None,
        cov_2d_px: Optional[np.ndarray] = None,
        dt_sec: Optional[float] = None,
    ) -> Optional[CCTVLocation3D]:
        """
        Localize fire base keypoint (kx, ky) in 3D camera coordinates.

        Priority:
          1. If `elevation_prior` (`StaticRoomElevationPrior`, 0.01 ms lookup) is attached:
             - Standalone (no `lifting_head`): floor pixels -> Pure Geometry (`floor_geom`),
               elevated pixels -> Inverse-Variance fusion of `z_plane(H_bg)` & `Z_bg`.
             - Hybrid (with `lifting_head`): fuses precomputed static elevation prior with
               the 32-D Lifting Head weighted by floor-alignment confidence.
          2. If `lifting_head` is attached and `(box_xyxy, image_size)` are given:
             - Floor (`elev_prob < elev_thresh`) -> Pure Geometry (`floor_geom`).
             - Elevated -> Inverse-Variance fusion of `z_plane` & `z_direct`.
          3. Otherwise -> Pure Geometry `intersect_floor(kx, ky)` for all valid floor rays.
        """
        kx_geom, ky_geom = (
            _undistort_pixel(kx, ky, self.K, self.dist_coeffs)
            if _has_distortion(self.dist_coeffs)
            else (kx, ky)
        )
        xyz_floor, sens = self.intersect_floor(kx, ky)
        xyz = xyz_floor
        src = "floor_geom"
        z_elev_out = 0.0
        elev_prob_out = 0.0
        sigma_z_elev_out: Optional[float] = None
        sigma_z_direct_out: Optional[float] = None
        plane_post_out: Optional[object] = None
        w_plane_used: float = 1.0
        z_plane_diag: Optional[float] = None
        z_direct_diag: Optional[float] = None
        xyz_alt_diff: Optional[np.ndarray] = None
        has_elev_model = False
        cov_2d_eff = (
            np.asarray(cov_2d_px, dtype=np.float64).reshape(2, 2)
            if cov_2d_px is not None
            else np.diag([3.0 ** 2, 2.0 ** 2])
        )
        cached_plane_J: Optional[Tuple[float, Optional[np.ndarray]]] = None
        cached_calib_cov: Optional[Tuple[float, Optional[np.ndarray]]] = None
        prior = elevation_prior if elevation_prior is not None else self.elevation_prior
        prior_q = prior.query(kx, ky, cov_2d_px=cov_2d_eff) if prior is not None else None

        # Branch 1A: Standalone 1-Shot Static Background Elevation Prior OR automatic steep-mount OOD delegation
        # (Lifting head was trained on pitch 6-25°; when pitch >= 36° and H_bg is confident, delegate to H_bg directly.)
        cam_pitch_deg = abs(float(tilt_from_floor_normal(self.n_cam)[0]))
        prior_floor_ok = (
            prior is not None
            and prior_q is not None
            and (
                float(prior_q.confidence) >= 0.45
                or (
                    float(getattr(prior, "floor_inlier_ratio", 0.0)) >= 0.60
                    and float(getattr(prior, "floor_rel_mae", 1.0)) <= 0.05
                )
            )
        )
        w_ood_pitch = (
            float(np.clip((cam_pitch_deg - 28.0) / 8.0, 0.0, 1.0))
            if prior_floor_ok
            else 0.0
        )
        if prior_q is not None and (
            self.lifting_head is None
            or box_xyxy is None
            or image_size is None
            or w_ood_pitch >= 0.95
        ):
            has_elev_model = True
            (
                xyz,
                src,
                z_elev_out,
                elev_prob_out,
                w_plane_used,
                z_plane_diag,
                z_direct_diag,
                xyz_alt_diff,
                sens,
                sigma_z_elev_out,
                sigma_z_direct_out,
            ) = self._localize_from_static_prior(
                kx, ky, prior, prior_q, xyz_floor, sens, use_temporal_filter=use_temporal_filter
            )

        # Branch 1B: 2D-to-3D Direct Lifting Head (optionally fused with 1-Shot Static Elevation Prior)
        elif self.lifting_head is not None and box_xyxy is not None and image_size is not None:
            has_elev_model = True
            W, H = int(image_size[0]), int(image_size[1])
            if _has_distortion(self.dist_coeffs):
                if isinstance(self.lifting_head, CCTVDirectLiftingHead):
                    elev_prob, z_elev_pred, z_direct, sigma_z_elev_m, sigma_z_direct_m = (
                        self.lifting_head.predict_with_uncertainty(
                            kx, ky, box_xyxy, W, H, self.K, self.height_m, self.n_cam,
                            frame_bgr=frame_bgr, dist_coeffs=self.dist_coeffs,
                        )
                    )
                else:
                    kx_lh, ky_lh, box_lh = _undistort_kpt_and_box(kx, ky, box_xyxy, self.K, self.dist_coeffs)
                    elev_prob, z_elev_pred, z_direct, sigma_z_elev_m, sigma_z_direct_m = (
                        self.lifting_head.predict_with_uncertainty(
                            kx_lh, ky_lh, box_lh, W, H, self.K, self.height_m, self.n_cam, frame_bgr=frame_bgr
                        )
                    )
            else:
                elev_prob, z_elev_pred, z_direct, sigma_z_elev_m, sigma_z_direct_m = (
                    self.lifting_head.predict_with_uncertainty(
                        kx, ky, box_xyxy, W, H, self.K, self.height_m, self.n_cam, frame_bgr=frame_bgr
                    )
                )
            sigma_z_elev_eff = sigma_z_elev_m if sigma_z_elev_m is not None else 0.12
            sigma_z_elev_out = sigma_z_elev_m
            sigma_z_direct_out = sigma_z_direct_m

            # Fuse with StaticRoomElevationPrior (Bayesian Mixture of Planes or legacy linear blend)
            if prior is not None and prior_q is not None:
                prior_clean_far = bool(
                    getattr(prior, "has_clean_far_floor_alignment", None)
                    if hasattr(prior, "has_clean_far_floor_alignment")
                    else (
                        float(getattr(prior, "fit_shift_b", 0.0)) <= 0.025
                        and float(getattr(prior, "fit_shift_b", 0.0)) >= -0.05
                        and float(getattr(prior, "floor_inlier_ratio", 0.0)) >= 0.55
                        and float(getattr(prior, "floor_rel_mae", 1.0)) <= 0.08
                    )
                )
                if self.use_plane_mixture and hasattr(prior, "infer_elevation_posterior"):
                    post = None
                    used_joint_mop = False
                    if self.use_joint_surface_mop and hasattr(prior, "infer_joint_surface_posterior"):
                        sig_z_in = sigma_z_elev_m if sigma_z_elev_m is not None else 0.12
                        post = prior.infer_joint_surface_posterior(
                            elev_prob, z_elev_pred, sig_z_in, prior_q=prior_q
                        )
                        if post is not None and post.p_elev_post is not None:
                            elev_prob = float(post.p_elev_post)
                            used_joint_mop = True
                        if prior_clean_far and prior_q.confidence >= 0.25 and post is not None:
                            z_elev_pred = post.z_mean_m
                            sigma_z_elev_eff = post.sigma_m
                            sigma_z_elev_out = post.sigma_m
                            plane_post_out = post
                    elif prior_clean_far and prior_q.confidence >= 0.25:
                        sig_z_in = sigma_z_elev_m if sigma_z_elev_m is not None else 0.12
                        post = prior.infer_elevation_posterior(z_elev_pred, sig_z_in, prior_q=prior_q)
                        z_elev_pred = post.z_mean_m
                        sigma_z_elev_eff = post.sigma_m
                        sigma_z_elev_out = post.sigma_m
                        plane_post_out = post
                    # Gate Z_bg blending strictly on clean far-floor alignment + high confidence & consistency
                    if prior_clean_far and prior_q.is_elevated and prior_q.confidence >= 0.70:
                        sig_zd_gate = max(
                            sigma_z_direct_m if sigma_z_direct_m is not None else (0.14 * z_direct),
                            0.5,
                        )
                        max_zbg_diff = min(2.5 * sig_zd_gate, max(1.0, 0.15 * z_direct))
                        if abs(prior_q.z_depth_m - z_direct) <= max_zbg_diff:
                            w_p = float(np.clip(0.40 * prior_q.confidence, 0.15, 0.40))
                            z_direct = (1.0 - w_p) * z_direct + w_p * prior_q.z_depth_m
                    # Gate elev_prob adjustment on confidence >= 0.55 and inlier agreement (legacy path)
                    if not used_joint_mop and prior_clean_far and prior_q.confidence >= 0.55 and (post is None or post.outlier_weight <= 0.85):
                        w_p = float(np.clip(0.55 * prior_q.confidence, 0.15, 0.55))
                        if prior_q.is_elevated:
                            thr_el = float(self.lifting_head.elev_thresh)
                            boosted = float(np.clip((1.0 - w_p) * elev_prob + w_p * 0.90, 0.0, 1.0))
                            if elev_prob < thr_el and not (
                                elev_prob >= 0.5 * thr_el and prior_q.confidence >= 0.70
                            ):
                                cap = max(elev_prob, thr_el - 0.02)
                                if cap >= thr_el:
                                    cap = elev_prob
                                boosted = min(boosted, cap)
                            elev_prob = boosted
                        else:
                            elev_prob = float(np.clip((1.0 - 0.35 * prior_q.confidence) * elev_prob, 0.0, 1.0))
                elif prior_q.confidence >= 0.40:
                    w_p = float(np.clip(0.55 * prior_q.confidence, 0.15, 0.55))
                    if prior_q.is_elevated:
                        elev_prob = float(np.clip((1.0 - w_p) * elev_prob + w_p * 0.90, 0.0, 1.0))
                        z_elev_pred = (1.0 - w_p) * z_elev_pred + w_p * prior_q.z_elev_m
                        if prior_clean_far:
                            z_direct = (1.0 - w_p) * z_direct + w_p * prior_q.z_depth_m
                    else:
                        # Prior strongly agrees this pixel is flat floor -> dampen spurious elevated flips
                        elev_prob = float(np.clip((1.0 - 0.35 * prior_q.confidence) * elev_prob, 0.0, 1.0))

            # Smooth pitch-OOD blend in transition zone (28° < pitch < 36°)
            if 0.0 < w_ood_pitch < 0.95 and prior is not None and prior_q is not None:
                thr_p_ood = float(getattr(prior, "elev_floor_thr_m", 0.28))
                soft_lo_ood = min(0.14, 0.5 * thr_p_ood)
                z_raw_ood = float(prior_q.z_elev_m)
                ws = float(np.clip((z_raw_ood - soft_lo_ood) / max(thr_p_ood - soft_lo_ood, 1e-6), 0.0, 1.0))
                p_hbg_ood = ws
                z_hbg_ood = ws * z_raw_ood if z_raw_ood < thr_p_ood else z_raw_ood
                elev_prob = (1.0 - w_ood_pitch) * elev_prob + w_ood_pitch * p_hbg_ood
                z_elev_pred = (1.0 - w_ood_pitch) * z_elev_pred + w_ood_pitch * z_hbg_ood

            # Median-lock BEFORE floor-vs-elevated branch, ray-plane XYZ, cov_3d, and temporal filter
            if use_temporal_filter and self.elev_median_window >= 3:
                self._elev_prob_hist.append(float(elev_prob))
                self._z_elev_hist.append(float(z_elev_pred))
                if len(self._elev_prob_hist) >= 3:
                    elev_prob = float(np.median(self._elev_prob_hist))
                    z_elev_pred = float(np.median(self._z_elev_hist))

            elev_prob_out = elev_prob
            ray = self._ray(kx, ky)
            denom = float(np.dot(self.n_cam, ray))
            z_direct_diag = float(z_direct)

            if elev_prob < self.lifting_head.elev_thresh and xyz_floor is not None:
                # Floor fire -> strictly preserve Pure Geometry
                xyz = xyz_floor
                src = "floor_geom"
                z_elev_out = 0.0
                w_plane_used = 1.0
                if 0.02 < elev_prob < 0.98:
                    # Estimate alternate elevated hypothesis for exact Law-of-Total-Variance mixture cov
                    z_el_alt = float(np.clip(z_elev_pred, 0.2, max(0.3, self.height_m - 0.35)))
                    eff_h_alt = self.height_m - z_el_alt
                    if denom < -self.blend_direct_thresh and eff_h_alt > 0.35:
                        z_pl_alt = -eff_h_alt / denom
                        z_use_alt = (
                            0.5 * (z_pl_alt + z_direct)
                            if (0.5 <= z_pl_alt <= 30.0 and abs(z_pl_alt - z_direct) < 4.0)
                            else z_direct
                        )
                    else:
                        z_use_alt = z_direct
                    xyz_alt_diff = (z_use_alt * ray) - xyz_floor
            else:
                z_elev_c = float(np.clip(z_elev_pred, 0.2, max(0.3, self.height_m - 0.35)))
                z_elev_out = z_elev_c
                eff_h = self.height_m - z_elev_c
                # Compute calibration covariance BEFORE fusion so noisy calibration down-weights z_plane
                cov_calib_pre = self._compute_calib_cov_3d(kx_geom, ky_geom, eff_h)
                cached_calib_cov = (eff_h, cov_calib_pre)
                var_z_calib = float(cov_calib_pre[2, 2]) if cov_calib_pre is not None else 0.0

                if denom < -self.blend_direct_thresh and eff_h > 0.35:
                    z_plane = -eff_h / denom
                    z_plane_diag = float(z_plane)
                    if 0.5 <= z_plane <= 30.0 and abs(z_plane - z_direct) < 4.0:
                        # Analytical Inverse-Variance Fusion (cached Jacobian so propagated once per frame):
                        #   sigma_plane^2 = (sigma_h / |denom|)^2 + sigma_{Z,pix}^2 + sigma_{Z,calib}^2
                        #   sigma_direct^2 = sigma_z_direct_m^2
                        J_pl = self._plane_jacobian_3x2(kx_geom, ky_geom, eff_h)
                        cached_plane_J = (eff_h, J_pl)
                        var_z_pix = 0.0
                        if cov_2d_px is not None and J_pl is not None:
                            var_z_pix = float((J_pl[2, :] @ cov_2d_eff) @ J_pl[2, :])
                        if self.use_heteroscedastic_fusion and (
                            sigma_z_elev_m is not None and sigma_z_direct_m is not None
                        ):
                            var_plane = (sigma_z_elev_eff / max(abs(denom), 1e-4)) ** 2 + var_z_pix + var_z_calib
                            var_direct = max(sigma_z_direct_m, 0.08) ** 2
                            w_plane = var_direct / max(var_plane + var_direct, 1e-12)
                        else:
                            dz = abs(denom) * z_direct
                            r = self.plane_rel_sigma
                            var_plane_rel = (r * r) / max(dz * dz, 1e-6) if r > 0.0 else 1.0
                            sigma_direct_m = max(0.20, 0.14 * z_direct)
                            if (var_z_pix + var_z_calib) > 0.0:
                                var_plane_rel += (var_z_pix + var_z_calib) / (sigma_direct_m * sigma_direct_m)
                            w_plane = 1.0 / (1.0 + var_plane_rel) if r > 0.0 else 0.5
                        w_plane_used = float(np.clip(w_plane, 0.0, 1.0))
                        z_use = w_plane_used * z_plane + (1.0 - w_plane_used) * z_direct
                        xyz = z_use * ray
                        src = "elev_plane_fused"
                    else:
                        w_plane_used = 0.0
                        xyz = z_direct * ray
                        src = "elev_direct_depth"
                else:
                    w_plane_used = 0.0
                    xyz = z_direct * ray
                    src = "elev_direct_depth"
                if xyz_floor is not None and 0.02 < elev_prob < 0.98:
                    xyz_alt_diff = xyz - xyz_floor
                if not np.isfinite(sens):
                    sens = 0.1

        # Branch 2: Optional DepthART / Relative-Depth fallback
        if rel_disparity is not None and disp_ab is not None:
            need_depth = (xyz is None) or (not depth_fallback_only and self.lifting_head is None)
            if need_depth:
                a, b = disp_ab
                H_d, W_d = rel_disparity.shape
                px = int(np.clip(round(kx), 0, W_d - 1))
                py = int(np.clip(round(ky), 0, H_d - 1))
                inv_z = a * float(rel_disparity[py, px]) + b
                if inv_z > 0.02:
                    z_disp = float(np.clip(1.0 / inv_z, 0.3, 40.0))
                    xyz_disp = z_disp * self._ray(kx, ky)
                    if xyz is None:
                        xyz = xyz_disp
                        src = "depth_fallback"
                        w_plane_used = 0.0
                        sens = 0.1
                    else:
                        h_above = float(np.dot(self.n_cam, xyz_disp)) + self.height_m
                        if h_above > elev_margin_m and z_disp < float(xyz[2]) - elev_margin_m:
                            xyz = xyz_disp
                            src = "depth_fallback"
                            w_plane_used = 0.0

        if xyz is None:
            return None

        # Analytical 3x2 Jacobian covariance propagation matching the ACTUAL observation model:
        #   - floor_geom: J_plane (ray-plane intersection)
        #   - elev_direct_depth / depth_fallback / elev_static_prior_depth: J_dir (direct angular, no 1/denom^2 blowup!)
        #   - elev_plane_fused / elev_static_prior: exact blended J = w_plane * J_plane + (1 - w_plane) * J_dir
        sigma_xyz = None
        cov_3d = None
        sigma_3d_norm = None
        cov_calib_3d = None
        try:
            eff_h = max(0.25, self.height_m - z_elev_out)
            direct_only_src = src in ("elev_direct_depth", "elev_static_prior_depth", "depth_fallback")
            fused_src = src in ("elev_plane_fused", "elev_static_prior")

            if direct_only_src:
                J_obs = self._direct_jacobian_3x2(float(xyz[2]))
                cov_3d = J_obs @ cov_2d_eff @ J_obs.T
            elif fused_src:
                if cached_plane_J is not None and abs(cached_plane_J[0] - eff_h) < 1e-6:
                    J_pl = cached_plane_J[1]
                else:
                    J_pl = self._plane_jacobian_3x2(kx_geom, ky_geom, eff_h)
                z_dir_eff = z_direct_diag if z_direct_diag is not None else float(xyz[2])
                J_dir = self._direct_jacobian_3x2(z_dir_eff)
                if J_pl is not None:
                    J_obs = w_plane_used * J_pl + (1.0 - w_plane_used) * J_dir
                else:
                    J_obs = J_dir
                cov_3d = J_obs @ cov_2d_eff @ J_obs.T
            else:
                if cached_plane_J is not None and abs(cached_plane_J[0] - eff_h) < 1e-6:
                    J_pl = cached_plane_J[1]
                else:
                    J_pl = self._plane_jacobian_3x2(kx_geom, ky_geom, eff_h)
                if J_pl is not None:
                    cov_3d = J_pl @ cov_2d_eff @ J_pl.T

            if cov_3d is not None:
                cov_3d = 0.5 * (cov_3d + cov_3d.T)
                sigma_xyz = tuple(float(np.sqrt(max(cov_3d[i, i], 1e-9))) for i in range(3))
                if cov_2d_px is not None:
                    sigma_3d_norm = float(np.sqrt(max(float(np.trace(cov_3d)), 1e-9)))

            if self.calib_cov is not None or self.sigma_f_rel > 0.0:
                if direct_only_src:
                    cov_calib_3d = None
                else:
                    if cached_calib_cov is not None and abs(cached_calib_cov[0] - eff_h) < 1e-6:
                        raw_ccov = cached_calib_cov[1]
                    else:
                        raw_ccov = self._compute_calib_cov_3d(kx_geom, ky_geom, eff_h)
                    if raw_ccov is not None:
                        scale_cc = (w_plane_used * w_plane_used) if fused_src else 1.0
                        cov_calib_3d = scale_cc * raw_ccov if scale_cc > 0.0 else None

                # For direct/fused sources under unknown focal length (sigma_f_rel > 0), the
                # transverse ray-angle error affects the ENTIRE ray z_eff * ray (not just w_plane).
                if self.sigma_f_rel > 0.0 and (direct_only_src or fused_src):
                    fx_d, fy_d = float(self.K[0, 0]), float(self.K[1, 1])
                    cx_d, cy_d = float(self.K[0, 2]), float(self.K[1, 2])
                    rx_d = (float(kx_geom) - cx_d) / fx_d
                    ry_d = (float(ky_geom) - cy_d) / fy_d
                    z_eff = float(xyz[2])
                    sf_d = float(min(self.sigma_f_rel, 0.35))
                    w_rem = 1.0 if direct_only_src else max(0.0, 1.0 - float(w_plane_used))
                    z_rem = w_rem * z_eff
                    J_fd = np.array([-z_rem * rx_d, -z_rem * ry_d, 0.0], dtype=np.float64)
                    r_d = np.array([rx_d, ry_d, 1.0], dtype=np.float64)
                    r_hat_d = r_d / max(float(np.linalg.norm(r_d)), 1e-9)
                    P_perp_d = np.eye(3, dtype=np.float64) - np.outer(r_hat_d, r_hat_d)
                    sig_trans_d = z_rem * min(0.015, 0.12 * sf_d)
                    cov_f_rem = (sf_d * sf_d) * np.outer(J_fd, J_fd) + (sig_trans_d * sig_trans_d) * P_perp_d
                    cov_calib_3d = cov_f_rem if cov_calib_3d is None else (cov_calib_3d + cov_f_rem)
        except Exception:
            sigma_xyz = None
            cov_3d = None
            cov_calib_3d = None

        is_elevated = (z_elev_out >= 0.05) or ("elev" in src) or (src == "depth_fallback")
        # Observable disagreement + cross-room radial uncertainty floor
        extra_radial_sigma_m = 0.0
        if is_elevated:
            extra_rad_var = 0.0
            if z_plane_diag is not None and z_direct_diag is not None:
                d_dis = min(abs(z_plane_diag - z_direct_diag), 8.0)
                extra_rad_var += (0.35 * d_dis) ** 2
            r_norm_cur = float(np.linalg.norm(xyz))
            if src in ("elev_direct_depth", "elev_static_prior_depth", "depth_fallback"):
                extra_rad_var += (0.04 * r_norm_cur) ** 2
            if prior_q is None or prior_q.confidence < 0.50:
                extra_rad_var += (0.025 * r_norm_cur) ** 2
            extra_radial_sigma_m = float(np.sqrt(extra_rad_var))

        elev_prob_cov: Optional[float] = float(elev_prob_out) if has_elev_model else None

        mahal_dist = None
        k_lat = None
        k_dep = None
        if use_temporal_filter and self._aniso_filter is not None:
            R_meas = _call_build_full_rank_cov(
                cov_3d,
                self.n_cam,
                xyz,
                is_elevated=is_elevated,
                cfg=self._aniso_filter.cfg,
                sigma_z_elev_m=sigma_z_elev_out,
                sigma_z_direct_m=sigma_z_direct_out,
                cov_calib_3d=cov_calib_3d,
                elev_source=src,
                elev_prob=elev_prob_cov,
                xyz_alt_diff=xyz_alt_diff,
                extra_radial_sigma_m=extra_radial_sigma_m,
            )
            dt_steps = max(0.25, float(dt_sec) * self.fps) if dt_sec is not None else 1.0
            aniso_out = self._aniso_filter.update(
                xyz,
                R_meas,
                self.n_cam,
                src=src,
                dt_steps=dt_steps,
                jump_gate_m=self.jump_gate_m,
                confirm_frames=self.confirm_frames,
            )
            xyz = np.asarray(aniso_out.xyz, dtype=np.float64)
            src = aniso_out.source
            cov_3d = aniso_out.cov_3d
            sigma_xyz = aniso_out.sigma_xyz
            sigma_3d_norm = float(np.sqrt(max(float(np.trace(cov_3d)), 1e-9)))
            mahal_dist = aniso_out.mahal_dist
            k_lat = aniso_out.k_lateral
            k_dep = aniso_out.k_depth
        elif use_temporal_filter:
            xyz, src = self._apply_temporal(xyz, sens, src, sigma_3d_norm=sigma_3d_norm)
        elif cov_3d is not None and self.use_fullstack_cov:
            cov_3d = _call_build_full_rank_cov(
                cov_3d,
                self.n_cam,
                xyz,
                is_elevated=is_elevated,
                cfg=self._aniso_filter.cfg if self._aniso_filter is not None else None,
                sigma_z_elev_m=sigma_z_elev_out,
                sigma_z_direct_m=sigma_z_direct_out,
                cov_calib_3d=cov_calib_3d,
                elev_source=src,
                elev_prob=elev_prob_cov,
                xyz_alt_diff=xyz_alt_diff,
                extra_radial_sigma_m=extra_radial_sigma_m,
            )
            diag = np.maximum(np.diag(cov_3d), 0.0)
            sigma_xyz = (
                float(np.sqrt(diag[0])),
                float(np.sqrt(diag[1])),
                float(np.sqrt(diag[2])),
            )
            sigma_3d_norm = float(np.sqrt(max(float(np.trace(cov_3d)), 1e-9)))

        stratum_src = src
        if use_temporal_filter:
            if src == "gated_hold":
                z_elev_out = self._last_z_elev_m
                elev_prob_out = self._last_elev_prob
                stratum_src = self._last_accepted_src
            else:
                self._last_z_elev_m = float(z_elev_out)
                self._last_elev_prob = float(elev_prob_out)
                self._last_accepted_src = str(src)
                stratum_src = src

        conformal_ell = None
        if self.conformal_calibrator is not None and cov_3d is not None:
            alpha_eff = self.conformal_alpha
            prior_conf = (
                None
                if src == "gated_hold"
                else (float(prior_q.confidence) if prior_q is not None else None)
            )
            stratum = classify_conformal_stratum(
                stratum_src,
                z_elev_m=z_elev_out,
                prior_confidence=prior_conf,
                elev_prob=elev_prob_cov,
            )
            eff_dof = 3 if self.sigma_f_rel > 0.0 else None
            if hasattr(self.conformal_calibrator, "group_q"):
                try:
                    conformal_ell = self.conformal_calibrator.predict_ellipsoid(
                        xyz, cov_3d, group=stratum, alpha=alpha_eff, effective_dof=eff_dof
                    )
                except TypeError:
                    conformal_ell = self.conformal_calibrator.predict_ellipsoid(
                        xyz, cov_3d, group=stratum, alpha=alpha_eff
                    )
            elif hasattr(self.conformal_calibrator, "predict_ellipsoid"):
                conformal_ell = self.conformal_calibrator.predict_ellipsoid(
                    xyz, cov_3d, alpha=alpha_eff
                )

        return CCTVLocation3D(
            xyz_cam=xyz,
            distance_m=float(np.linalg.norm(xyz)),
            sensitivity_m_per_px=sens,
            source=src,
            z_elev_m=z_elev_out,
            elev_prob=elev_prob_out,
            sigma_xyz_m=sigma_xyz,
            cov_3d_m=cov_3d,
            cov_2d_px=np.asarray(cov_2d_px, dtype=np.float64).reshape(2, 2) if cov_2d_px is not None else None,
            mahal_dist=mahal_dist,
            k_lateral=k_lat,
            k_depth=k_dep,
            conformal_ellipsoid=conformal_ell,
            sigma_z_elev_m=sigma_z_elev_out,
            sigma_z_direct_m=sigma_z_direct_out,
            plane_posterior=plane_post_out,
        )

    def _apply_temporal(
        self,
        xyz: np.ndarray,
        sens: float,
        src: str,
        sigma_3d_norm: Optional[float] = None,
    ) -> Tuple[np.ndarray, str]:
        if self._stable_xyz is None:
            self._stable_xyz = xyz.copy()
            self._pending_xyz = None
            self._pending_count = 0
            return self._stable_xyz.copy(), src

        dist = float(np.linalg.norm(xyz - self._stable_xyz))
        if self.jump_gate_m is not None and dist > self.jump_gate_m:
            if self._pending_xyz is not None and float(np.linalg.norm(xyz - self._pending_xyz)) <= self.jump_gate_m:
                self._pending_count += 1
            else:
                self._pending_xyz = xyz.copy()
                self._pending_count = 1
            if self._pending_count >= self.confirm_frames:
                self._stable_xyz = xyz.copy()
                self._pending_xyz = None
                self._pending_count = 0
                return self._stable_xyz.copy(), src
            return self._stable_xyz.copy(), "gated_hold"

        self._pending_xyz = None
        self._pending_count = 0
        if sigma_3d_norm is not None:
            # Closed-loop precision-weighted EMA driven by propagated 3D uncertainty sigma_3D (m):
            # crisp frames (sigma_3D <= 0.15m) update at ema_alpha; smoky/blurred frames drop to ~0.08!
            w = self.ema_alpha / (1.0 + max(0.0, sigma_3d_norm - 0.15) * 4.5)
            w = float(np.clip(w, 0.08, self.ema_alpha))
        else:
            w = self.ema_alpha / (1.0 + max(0.0, sens - 0.05) * 4.0)
            w = float(np.clip(w, 0.15, self.ema_alpha))
        self._stable_xyz = (1.0 - w) * self._stable_xyz + w * xyz
        return self._stable_xyz.copy(), src

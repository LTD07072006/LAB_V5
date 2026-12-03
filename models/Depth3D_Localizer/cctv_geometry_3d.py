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

from dataclasses import dataclass

from anisotropic_3d_filter import (
    Anisotropic3DInformationFilter,
    AnisotropicFilterConfig,
    build_full_rank_measurement_cov,
)
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np


LEGACY_LIFTING_WEIGHTS = Path(__file__).parent / "weights" / "cctv_lifting_head.npz"
DEFAULT_LIFTING_WEIGHTS = Path(__file__).parent / "weights" / "cctv_lifting_head_ctx.npz"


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
) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """
    Practical zero-chessboard 2-Point Field Calibration for fixed indoor CCTV cameras.

    An installer clicks 2 visible floor reference points (u1, v1), (u2, v2) and enters:
      - height_m: tape-measured camera mounting height above the floor (m)
      - dist1_m, dist2_m: horizontal floor distances from camera nadir to point 1 & 2
        (or 3D camera-to-point laser distances if `slant_dist=True`)
      - pair_dist_m (optional): tape-measured floor distance between point 1 and point 2.
        If `pair_dist_m` is provided, the system is over-determined (3 equations for 2 angles)
        and can optionally solve `fx` jointly (`solve_focal=True`, zero datasheet FOV needed).

    Returns:
        (n_cam, K_out, pitch_deg, roll_deg, rms_residual_m)
    """
    from scipy.optimize import least_squares

    K_base = np.asarray(K, dtype=np.float64).copy()
    u1, v1 = float(uv1[0]), float(uv1[1])
    u2, v2 = float(uv2[0]), float(uv2[1])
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
    return n_cam, K_out, pitch_hat, roll_hat, rms_m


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
    n_cam: np.ndarray,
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
    if frame_bgr is None or frame_bgr.size == 0:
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

    strip = frame_bgr[y_start:y_end, cx_i - half_w : cx_i + half_w + 1].astype(np.float32)
    prof = np.median(strip, axis=1)  # (L, 3) in BGR
    L = len(prof)

    # Skip any residual warm orange/yellow flame-glow rows at top of strip (R - B > 45 & R > 130)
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

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    r_top = np.array([(kx - cx) / fx, (ky - cy) / fy, 1.0], dtype=np.float64)
    den_top = float(np.dot(n_cam, r_top))

    def _metrology(idx: int) -> Tuple[float, float, float]:
        if idx < 4:
            return 0.0, 0.0, 0.0
        v_bot = float(y_start + idx)
        dv_norm = (v_bot - ky) / float(H)
        r_bot = np.array([(kx - cx) / fx, (v_bot - cy) / fy, 1.0], dtype=np.float64)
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

    def __init__(self, weights_path: Path | str = DEFAULT_LIFTING_WEIGHTS, elev_thresh: Optional[float] = 0.5):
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
        saved_t = float(data["elev_thresh"][0]) if "elev_thresh" in data else 0.5
        self.elev_thresh = float(saved_t if elev_thresh is None else elev_thresh)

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
    ) -> Tuple[float, float, float]:
        """Returns (elev_prob, z_elev_m, z_cam_direct_m)."""
        x_geom = extract_lifting_features(kx, ky, box_xyxy, W, H, K, h_cam, n_cam)
        if self.in_dim == 32:
            x_ctx = extract_underbase_surface_context(frame_bgr, kx, ky, box_xyxy, K, h_cam, n_cam)
            x = np.concatenate([x_geom, x_ctx], axis=0)
        else:
            x = x_geom
        x = np.clip((x - self.feat_mean) / self.feat_std, -8.0, 8.0)
        h0 = np.maximum(0.0, self.w0 @ x + self.b0)
        h1 = np.maximum(0.0, self.w1 @ h0 + self.b1)
        out = self.w2 @ h1 + self.b2
        elev_prob = float(1.0 / (1.0 + np.exp(-float(np.clip(out[0], -30.0, 30.0)))))
        z_elev_m = float(out[1])
        z_direct_m = float(np.clip(np.exp(float(np.clip(out[2], -2.0, 4.0))), 0.5, 35.0))
        return elev_prob, z_elev_m, z_direct_m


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
        temporal_mode: str = "scalar_ema",
        aniso_filter_cfg: Optional[AnisotropicFilterConfig] = None,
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

    def reset_track(self) -> None:
        self._stable_xyz = None
        self._pending_xyz = None
        self._pending_count = 0
        if self._aniso_filter is not None:
            self._aniso_filter.reset()

    def _ray(self, u: float, v: float) -> np.ndarray:
        fx, fy = float(self.K[0, 0]), float(self.K[1, 1])
        cx, cy = float(self.K[0, 2]), float(self.K[1, 2])
        return np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=np.float64)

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
        xyz_floor, sens = self.intersect_floor(kx, ky)
        xyz = xyz_floor
        src = "floor_geom"
        z_elev_out = 0.0
        elev_prob_out = 0.0
        prior = elevation_prior if elevation_prior is not None else self.elevation_prior
        prior_q = prior.query(kx, ky) if prior is not None else None

        # Branch 1A: Standalone 1-Shot Static Background Elevation Prior (0.01 ms, zero training!)
        if prior_q is not None and (self.lifting_head is None or box_xyxy is None or image_size is None):
            ray = self._ray(kx, ky)
            denom = float(np.dot(self.n_cam, ray))
            elev_prob_out = float(prior_q.confidence) if prior_q.is_elevated else 0.0
            if not prior_q.is_elevated and xyz_floor is not None:
                xyz = xyz_floor
                src = "floor_geom"
                z_elev_out = 0.0
            else:
                z_elev_c = float(np.clip(prior_q.z_elev_m, 0.2, max(0.3, self.height_m - 0.15)))
                z_elev_out = z_elev_c
                eff_h = self.height_m - z_elev_c
                z_bg = float(np.clip(prior_q.z_depth_m, 0.5, 35.0))
                if denom < -self.blend_direct_thresh and eff_h > 0.20:
                    z_plane = -eff_h / denom
                    if 0.5 <= z_plane <= 35.0 and abs(z_plane - z_bg) < 5.0:
                        dz = abs(denom) * z_bg
                        r = self.plane_rel_sigma
                        w_plane = (dz * dz) / (dz * dz + r * r) if r > 0.0 else 0.5
                        xyz = (w_plane * z_plane + (1.0 - w_plane) * z_bg) * ray
                        src = "elev_static_prior"
                    else:
                        xyz = z_bg * ray
                        src = "elev_static_prior_depth"
                else:
                    xyz = z_bg * ray
                    src = "elev_static_prior_depth"
                if not np.isfinite(sens):
                    sens = 0.1

        # Branch 1B: 2D-to-3D Direct Lifting Head (optionally fused with 1-Shot Static Elevation Prior)
        elif self.lifting_head is not None and box_xyxy is not None and image_size is not None:
            W, H = int(image_size[0]), int(image_size[1])
            elev_prob, z_elev_pred, z_direct = self.lifting_head.predict(
                kx, ky, box_xyxy, W, H, self.K, self.height_m, self.n_cam, frame_bgr=frame_bgr
            )
            # If a high-confidence StaticRoomElevationPrior is present, fuse elevation & depth priors
            if prior_q is not None and prior_q.confidence >= 0.40:
                w_p = float(np.clip(0.55 * prior_q.confidence, 0.15, 0.55))
                if prior_q.is_elevated:
                    elev_prob = float(np.clip((1.0 - w_p) * elev_prob + w_p * 0.90, 0.0, 1.0))
                    z_elev_pred = (1.0 - w_p) * z_elev_pred + w_p * prior_q.z_elev_m
                    z_direct = (1.0 - w_p) * z_direct + w_p * prior_q.z_depth_m
                else:
                    # Prior strongly agrees this pixel is flat floor -> dampen spurious elevated flips
                    elev_prob = float(np.clip((1.0 - 0.35 * prior_q.confidence) * elev_prob, 0.0, 1.0))

            elev_prob_out = elev_prob
            ray = self._ray(kx, ky)
            denom = float(np.dot(self.n_cam, ray))

            if elev_prob < self.lifting_head.elev_thresh and xyz_floor is not None:
                # Floor fire -> strictly preserve Pure Geometry
                xyz = xyz_floor
                src = "floor_geom"
                z_elev_out = 0.0
            else:
                z_elev_c = float(np.clip(z_elev_pred, 0.2, max(0.3, self.height_m - 0.35)))
                z_elev_out = z_elev_c
                eff_h = self.height_m - z_elev_c
                if denom < -self.blend_direct_thresh and eff_h > 0.35:
                    z_plane = -eff_h / denom
                    if 0.5 <= z_plane <= 30.0 and abs(z_plane - z_direct) < 4.0:
                        # Analytical Inverse-Variance Fusion:
                        #   sigma_plane^2 = (sigma_h / |denom|)^2 + sigma_{Z,pix}^2  (from DSNT Sigma_2D if given!)
                        #   sigma_direct^2 = (sigma_rel * z_direct)^2
                        dz = abs(denom) * z_direct
                        r = self.plane_rel_sigma
                        var_plane_rel = (r * r) / max(dz * dz, 1e-6) if r > 0.0 else 1.0
                        if cov_2d_px is not None:
                            try:
                                from pfire_bridge import propagate_pfire_covariance_3d
                                c_pl = propagate_pfire_covariance_3d(
                                    kx, ky, self.K, self.n_cam, eff_h, cov_2d_px=cov_2d_px
                                )
                                if c_pl is not None:
                                    # Add pixel-induced depth variance scaled relative to direct-depth variance
                                    sigma_direct_m = max(0.20, 0.14 * z_direct)
                                    var_plane_rel += float(c_pl[0][2, 2]) / (sigma_direct_m * sigma_direct_m)
                            except Exception:
                                pass
                        w_plane = 1.0 / (1.0 + var_plane_rel) if r > 0.0 else 0.5
                        z_use = w_plane * z_plane + (1.0 - w_plane) * z_direct
                        xyz = z_use * ray
                        src = "elev_plane_fused"
                    else:
                        xyz = z_direct * ray
                        src = "elev_direct_depth"
                else:
                    xyz = z_direct * ray
                    src = "elev_direct_depth"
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
                        sens = 0.1
                    else:
                        h_above = float(np.dot(self.n_cam, xyz_disp)) + self.height_m
                        if h_above > elev_margin_m and z_disp < float(xyz[2]) - elev_margin_m:
                            xyz = xyz_disp
                            src = "depth_fallback"

        if xyz is None:
            return None

        # Analytical 3x2 Jacobian covariance propagation: Sigma_3D = J @ Sigma_2D @ J.T
        sigma_xyz = None
        cov_3d = None
        sigma_3d_norm = None
        try:
            from pfire_bridge import propagate_pfire_covariance_3d
            eff_h = max(0.25, self.height_m - z_elev_out)
            cov_res = propagate_pfire_covariance_3d(
                kx, ky, self.K, self.n_cam, eff_h, cov_2d_px=cov_2d_px
            )
            if cov_res is not None:
                cov_3d, sigma_xyz = cov_res
                if cov_2d_px is not None:
                    sigma_3d_norm = float(np.sqrt(max(float(np.trace(cov_3d)), 1e-9)))
        except Exception:
            sigma_xyz = None
            cov_3d = None

        mahal_dist = None
        k_lat = None
        k_dep = None
        if use_temporal_filter and self._aniso_filter is not None:
            R_meas = build_full_rank_measurement_cov(
                cov_3d,
                self.n_cam,
                xyz,
                is_elevated=(z_elev_out > 0.05),
                cfg=self._aniso_filter.cfg,
            )
            aniso_out = self._aniso_filter.update(
                xyz,
                R_meas,
                self.n_cam,
                src=src,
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

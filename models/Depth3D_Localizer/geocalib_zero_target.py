"""Zero-Target 1-Shot Camera Self-Calibration via GeoCalib (ECCV 2024) + Optional MoGe-2 Auto-h_cam.

Eliminates floor-tile, A4-sheet, and chessboard requirements on arbitrary real rooms.
Supports two operating modes:
  - Mode A (`GeoCalib + Tape h_cam`): 1 static room image + 1 tape measurement `height_m` (±0.03 m).
  - Mode B (`GeoCalib + MoGe-2 / Metric-Depth Auto-h_cam`): Truly 0-measurement zero-target calibration,
    recovering `height_m` via asymmetric horizontal-floor envelope projection onto GeoCalib's `n_cam`.

STRICT lazy-import contract:
  Zero top-level imports of `torch`, `geocalib`, or `moge`. Pure-NumPy runtime remains dependency-free.

Coordinate convention verified against `cvg/GeoCalib` (`geocalib/gravity.py` L40):
  - GeoCalib `gravity.vec3d = [-sin(r_gc)*cos(p_gc), -cos(r_gc)*cos(p_gc), +sin(p_gc)]`
  - FireGrounder `n_cam     = [+sin(r)*cos(p),       -cos(r)*cos(p),       -sin(p)]`
  - Therefore `n_cam = gravity.vec3d` directly (upward floor normal in OpenCV camera frame, `n_y < 0`),
    with `pitch_deg = -rad2deg(p_gc)` and `roll_deg = -rad2deg(r_gc)`.
  - GeoCalib `simple_radial` distortion: `r' = r * (1 + k1 * r^2)` in normalized camera coordinates,
    which matches OpenCV `dist_coeffs = [k1, 0.0, 0.0, 0.0, 0.0]` identically.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from anisotropic_3d_filter import ensure_spd
from cctv_geometry_3d import floor_normal_from_tilt, tilt_from_floor_normal

_GEOCALIB_CACHE: Dict[Tuple[str, str], Any] = {}


def _get_geocalib_model(weights: str = "distorted", device: str = "cpu") -> Any:
    """Lazy-load and cache GeoCalib model by (weights, device)."""
    key = (str(weights), str(device))
    if key not in _GEOCALIB_CACHE:
        from geocalib import GeoCalib

        _GEOCALIB_CACHE[key] = GeoCalib(weights=str(weights)).to(str(device)).eval()
    return _GEOCALIB_CACHE[key]


def _clip_diag_preserve_corr(
    cov: np.ndarray,
    lo: Sequence[float],
    hi: Sequence[float],
) -> np.ndarray:
    c = 0.5 * (np.asarray(cov, dtype=np.float64) + np.asarray(cov, dtype=np.float64).T)
    diag = np.diag(c).copy()
    scale = np.ones_like(diag)
    for i in range(diag.size):
        d = float(diag[i])
        d_safe = max(d, 1e-18)
        d_clip = float(np.clip(d, float(lo[i]), float(hi[i])))
        if d <= 0.0:
            scale[i] = 0.0
            c[i, :] = 0.0
            c[:, i] = 0.0
            c[i, i] = d_clip
        elif d_clip != d:
            scale[i] = math.sqrt(d_clip / d_safe)
    c = (scale[:, None] * c) * scale[None, :]
    for i in range(diag.size):
        c[i, i] = float(np.clip(c[i, i], float(lo[i]), float(hi[i])))
    return 0.5 * (c + c.T)


def calibrate_geocalib_uncertainties(
    sigma_pitch_rad: float,
    sigma_roll_rad: float,
    sigma_f_px: float,
    f_px: float,
    camera_model: str = "simple_radial",
    k1: float = 0.0,
) -> Tuple[float, float, float]:
    """Physics-balanced GeoCalib LM Hessian uncertainty regularization (Phase Q3 SR-AC3D).

    - `pinhole`: LM Hessian omits `k1` and under-estimates `sigma_f_rel` and `sigma_pitch`;
      adds quadrature unmodeled-distortion floors (`0.06` focal rel, `1.5 deg` pitch).
    - `simple_radial` / distorted: `f-k1` collinearity inflates marginal `sigma_f` on
      near-pinhole scenes (`|k1| ~ 0`); applies `min(sf, 0.12 + 0.5 * |k1|, 0.35)`.
    """
    sp = float(max(abs(sigma_pitch_rad), 1e-5))
    sr = float(max(abs(sigma_roll_rad), 1e-5))
    sf_raw = (
        float(np.clip(float(sigma_f_px) / max(float(f_px), 1e-3), 0.0, 0.35))
        if float(f_px) > 1e-3 and float(sigma_f_px) > 0.0
        else 0.0
    )
    if str(camera_model).lower() == "pinhole":
        sf_eff = float(min(math.hypot(sf_raw, 0.06), 0.35))
        sp_eff = float(math.hypot(sp, math.radians(1.5)))
    else:
        sf_cap = float(min(0.12 + 0.5 * abs(float(k1)), 0.35))
        sf_eff = float(min(sf_raw, sf_cap))
        sp_eff = sp
    return sp_eff, sr, sf_eff


def build_geocalib_cov_3x3(
    sigma_pitch_rad: float,
    sigma_roll_rad: float,
    sigma_f_px: float,
    f_px: float,
    height_m: float,
    sigma_height_m: float,
    *,
    fold_focal_into_h: bool = True,
    max_angle_std_deg: float = 8.0,
    max_h_std_m: float = 0.65,
    camera_model: Optional[str] = None,
    k1: float = 0.0,
) -> np.ndarray:
    """Map GeoCalib LM Hessian uncertainties into (3, 3) SPD `calib_cov` in `(pitch_rad, roll_rad, height_m)`.

    Because `CCTVGroundPlaneLocalizer._compute_calib_cov_3d()` propagates a 3-parameter
    `(pitch, roll, h)` covariance matrix, focal-length uncertainty `sigma_f_px` is conservatively
    folded into `var_h` via first-order radial scaling equivalence (`dZ/Z ~ df/f ~ dh/h`),
    preserving full API compatibility with Layer 4 and Conformal 3D ellipsoids.
    """
    if camera_model is not None:
        sp, sr, rel_f = calibrate_geocalib_uncertainties(
            sigma_pitch_rad=sigma_pitch_rad,
            sigma_roll_rad=sigma_roll_rad,
            sigma_f_px=sigma_f_px,
            f_px=f_px,
            camera_model=camera_model,
            k1=k1,
        )
    else:
        sp = float(max(abs(sigma_pitch_rad), 1e-5))
        sr = float(max(abs(sigma_roll_rad), 1e-5))
        rel_f = (
            float(np.clip(float(sigma_f_px) / float(f_px), 0.0, 0.35))
            if f_px > 1e-3 and sigma_f_px > 0.0
            else 0.0
        )
    sh = float(max(abs(sigma_height_m), 1e-4))
    h_safe = float(max(abs(height_m), 0.25))

    var_p = sp * sp
    var_r = sr * sr
    var_h = sh * sh

    if fold_focal_into_h and rel_f > 0.0:
        var_h += (h_safe * rel_f) ** 2

    cov = np.diag([var_p, var_r, var_h]).astype(np.float64)
    max_ang_rad = math.radians(float(max_angle_std_deg))
    cov = _clip_diag_preserve_corr(
        cov,
        lo=(1e-10, 1e-10, 1e-8),
        hi=(max_ang_rad * max_ang_rad, max_ang_rad * max_ang_rad, float(max_h_std_m) ** 2),
    )
    return ensure_spd(cov, min_eig=1e-10)


def auto_estimate_camera_height_from_pointmap(
    pts: np.ndarray,
    n_cam: np.ndarray,
    *,
    nrm: Optional[np.ndarray] = None,
    valid_mask: Optional[np.ndarray] = None,
    min_horiz_cos: float = 0.85,
    v_min_frac: float = 0.35,
) -> Tuple[float, float, Dict[str, Any]]:
    """Estimate camera mounting height `h_cam` [m] from a 1-shot metric 3D pointmap + `n_cam`.

    Uses an asymmetric horizontal-floor envelope:
      For any 3D point `P` on a horizontal surface at world height `z_elev >= 0`,
      `d(P) = -n_cam . P = h_cam - z_elev <= h_cam`.
      Therefore the true floor (`z_elev = 0`) is the *uppermost* dense horizontal mode of `d(P)`,
      preventing tables/desks/stools above the floor from biasing `h_cam` downward.
    """
    pts_arr = np.asarray(pts, dtype=np.float64)
    if pts_arr.ndim != 3 or pts_arr.shape[-1] != 3:
        raise ValueError(f"Expected pointmap shape (H, W, 3), got {pts_arr.shape}")
    H, W, _ = pts_arr.shape

    n = np.asarray(n_cam, dtype=np.float64).reshape(3)
    n_norm = float(np.linalg.norm(n))
    if n_norm < 1e-9:
        raise ValueError("n_cam must be non-zero")
    n = n / n_norm
    if n[1] > 0.0:
        n = -n

    valid = np.isfinite(pts_arr).all(axis=-1) & (pts_arr[..., 2] > 0.30) & (pts_arr[..., 2] < 15.0)
    if valid_mask is not None:
        valid = valid & np.asarray(valid_mask, dtype=bool)

    d_map = -(pts_arr[..., 0] * n[0] + pts_arr[..., 1] * n[1] + pts_arr[..., 2] * n[2])
    valid = valid & np.isfinite(d_map) & (d_map >= 0.45) & (d_map <= 7.50)

    v_start = int(round(float(v_min_frac) * H))
    lower_mask = np.zeros((H, W), dtype=bool)
    lower_mask[v_start:, :] = True

    used_normals = False
    horiz_mask = valid & lower_mask
    if nrm is not None:
        nrm_arr = np.asarray(nrm, dtype=np.float64)
        if nrm_arr.shape == pts_arr.shape:
            nrm_len = np.linalg.norm(nrm_arr, axis=-1)
            nrm_ok = np.isfinite(nrm_arr).all(axis=-1) & (nrm_len > 0.5)
            dot_n = np.abs(
                (nrm_arr[..., 0] * n[0] + nrm_arr[..., 1] * n[1] + nrm_arr[..., 2] * n[2])
                / np.maximum(nrm_len, 1e-6)
            )
            cand = valid & lower_mask & nrm_ok & (dot_n >= float(min_horiz_cos))
            if int(np.sum(cand)) >= 80:
                horiz_mask = cand
                used_normals = True
            else:
                cand_all = valid & nrm_ok & (dot_n >= float(min_horiz_cos))
                if int(np.sum(cand_all)) >= 80:
                    horiz_mask = cand_all
                    used_normals = True

    d_vals = d_map[horiz_mask]
    if d_vals.size < 30:
        d_vals = d_map[valid]
    if d_vals.size < 10:
        raise RuntimeError("Insufficient valid 3D points to estimate camera height h_cam.")

    # Subsample deterministically for fast 1D mode/envelope estimation
    if d_vals.size > 8000:
        step = max(1, d_vals.size // 8000)
        d_sub = d_vals[::step]
    else:
        d_sub = d_vals

    # Asymmetric upper-envelope mode search: floor is the uppermost substantial horizontal cluster
    q55 = float(np.percentile(d_sub, 55.0))
    q98 = float(np.percentile(d_sub, 98.0))
    band = d_sub[(d_sub >= q55) & (d_sub <= q98)]
    if band.size < 20:
        band = d_sub

    tol = max(0.04, 0.03 * float(np.median(band)))
    grid = np.linspace(float(np.min(band)), float(np.max(band)), 48)
    counts = np.array([int(np.sum(np.abs(d_sub - c) <= tol)) for c in grid], dtype=np.int64)
    max_cnt = int(np.max(counts)) if counts.size else 0

    # Pick the highest-d (lowest physical elevation = floor) mode with >= 35% of peak support
    best_c = float(np.percentile(d_sub, 85.0))
    if max_cnt >= 15:
        strong = np.where(counts >= max(15, int(round(0.35 * max_cnt))))[0]
        if strong.size > 0:
            # Among strong candidates, prefer the largest d (true floor below any desk/table)
            # while avoiding tiny tail spikes by picking the local peak near the top
            top_idx = int(strong[-1])
            best_c = float(grid[top_idx])

    inliers = d_sub[np.abs(d_sub - best_c) <= 1.5 * tol]
    if inliers.size < 10:
        inliers = band

    h_est = float(np.median(inliers))
    mad_m = float(1.4826 * np.median(np.abs(inliers - h_est)))
    # Calibrated uncertainty: combine empirical ~8% monocular scale uncertainty with plane MAD
    sigma_h = float(max(0.08 * h_est, mad_m, 0.06))
    diag = {
        "n_candidates": int(d_vals.size),
        "n_inliers": int(inliers.size),
        "inlier_frac": float(inliers.size / max(d_sub.size, 1)),
        "used_normals": bool(used_normals),
        "mad_m": mad_m,
        "q55_m": q55,
        "q98_m": q98,
    }
    return h_est, sigma_h, diag


def auto_estimate_camera_height_from_depth(
    depth_m: np.ndarray,
    K: np.ndarray,
    n_cam: np.ndarray,
    *,
    v_min_frac: float = 0.40,
) -> Tuple[float, float, Dict[str, Any]]:
    """Estimate `h_cam` [m] from a metric depth map (H, W) + `K` + `n_cam`."""
    d_arr = np.asarray(depth_m, dtype=np.float64)
    H, W = d_arr.shape[:2]
    K_mat = np.asarray(K, dtype=np.float64).reshape(3, 3)
    fx, fy = float(K_mat[0, 0]), float(K_mat[1, 1])
    cx, cy = float(K_mat[0, 2]), float(K_mat[1, 2])
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    pts = np.stack([(uu - cx) / fx * d_arr, (vv - cy) / fy * d_arr, d_arr], axis=-1)
    h_est, sigma_h, diag = auto_estimate_camera_height_from_pointmap(
        pts, n_cam, nrm=None, valid_mask=np.isfinite(d_arr) & (d_arr > 0.3), v_min_frac=v_min_frac
    )
    # Depth-only (e.g. DAv2-Metric) has higher scale drift (~15%) than MoGe-2 (~8%)
    sigma_h = float(max(sigma_h, 0.14 * h_est))
    return h_est, sigma_h, diag


def calibrate_from_geocalib(
    img_bgr: np.ndarray,
    height_m: Optional[float] = None,
    *,
    camera_model: str = "simple_radial",
    weights: str = "distorted",
    device: str = "cpu",
    fx_prior: Optional[float] = None,
    sigma_height_m: Optional[float] = None,
    moge_prior_pts: Optional[np.ndarray] = None,
    moge_prior_nrm: Optional[np.ndarray] = None,
    moge_prior_mask: Optional[np.ndarray] = None,
    metric_depth_m: Optional[np.ndarray] = None,
    geocalib_model: Any = None,
    pitch_clip_deg: Tuple[float, float] = (1.0, 75.0),
) -> Dict[str, Any]:
    """Run 1-shot zero-target GeoCalib camera calibration (Mode A or Mode B).

    Args:
        img_bgr: Static background room image in OpenCV BGR uint8 format `(H, W, 3)`.
        height_m: Tape-measured camera height [m] for **Mode A**. If `None`, activates **Mode B**
            using `moge_prior_pts` (preferred) or `metric_depth_m`.
        camera_model: GeoCalib camera model (`"pinhole"`, `"simple_radial"`, `"radial"`, `"simple_divisional"`).
        weights: GeoCalib checkpoint (`"pinhole"` or `"distorted"`).
        device: `"cpu"` or `"cuda"`.
        fx_prior: Optional known focal length [px] prior (e.g. from EXIF/datasheet).
        sigma_height_m: Optional override for height std [m] (defaults to `0.03` for Mode A).
        moge_prior_pts: Optional `(H, W, 3)` MoGe-2 camera-frame metric pointmap for Mode B auto-`h_cam`
            (or Mode A sanity check when both `height_m` and `moge_prior_pts` are provided).
        moge_prior_nrm: Optional `(H, W, 3)` MoGe-2 surface normals for floor filtering.
        moge_prior_mask: Optional `(H, W)` validity mask for `moge_prior_pts`.
        metric_depth_m: Optional `(H, W)` metric depth map fallback for Mode B.
        geocalib_model: Optional pre-loaded `GeoCalib` instance.

    Returns:
        Calibration dict compatible with `real_room_hbg_eval.compute_calibration_cov_3x3`
        and `CameraCalibrationProfile`.
    """
    import torch

    if img_bgr is None or img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        raise ValueError("img_bgr must be an (H, W, 3) BGR image.")

    H, W = int(img_bgr.shape[0]), int(img_bgr.shape[1])
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_t = torch.from_numpy(img_rgb).to(device=str(device), dtype=torch.float32) / 255.0
    img_t = img_t.permute(2, 0, 1).contiguous()

    model = geocalib_model if geocalib_model is not None else _get_geocalib_model(weights=weights, device=device)

    priors = None
    if fx_prior is not None and float(fx_prior) > 0.0:
        priors = {"focal": torch.tensor([float(fx_prior)], dtype=torch.float32, device=str(device))}

    t0 = time.perf_counter()
    with torch.inference_mode():
        res = model.calibrate(img_t, camera_model=str(camera_model), priors=priors)
    infer_time_sec = float(time.perf_counter() - t0)

    cam = res["camera"]
    grav = res["gravity"]

    f_vals = cam.f.detach().cpu().numpy().reshape(-1)
    fx = float(f_vals[0])
    fy = float(f_vals[1]) if f_vals.size > 1 else fx
    cx, cy = W / 2.0, H / 2.0
    K_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    k1 = float(cam.k1.detach().cpu().numpy().reshape(-1)[0]) if hasattr(cam, "k1") else 0.0
    k2 = float(cam.k2.detach().cpu().numpy().reshape(-1)[0]) if hasattr(cam, "k2") else 0.0
    if not np.isfinite(k1):
        k1 = 0.0
    if not np.isfinite(k2):
        k2 = 0.0
    dist_vec = np.array([k1, k2, 0.0, 0.0, 0.0], dtype=np.float64)

    # Exact convention from geocalib/gravity.py: gravity.vec3d IS our upward floor normal n_cam (n_y < 0)
    g_vec = grav.vec3d.detach().cpu().numpy().astype(np.float64).reshape(3)
    g_norm = float(np.linalg.norm(g_vec))
    n_cam = g_vec / g_norm if g_norm > 1e-9 else np.array([0.0, -1.0, 0.0], dtype=np.float64)
    if n_cam[1] > 0.0:
        n_cam = -n_cam

    pitch_raw_deg, roll_deg = tilt_from_floor_normal(n_cam)
    pitch_deg = float(np.clip(pitch_raw_deg, float(pitch_clip_deg[0]), float(pitch_clip_deg[1])))
    if abs(pitch_deg - pitch_raw_deg) > 1e-6:
        n_cam = floor_normal_from_tilt(pitch_deg, roll_deg)

    def _scalar(key: str, default: float) -> float:
        t = res.get(key)
        if t is None:
            return float(default)
        v = float(t.detach().cpu().numpy().reshape(-1)[0])
        return v if np.isfinite(v) else float(default)

    sigma_roll_rad = _scalar("roll_uncertainty", math.radians(1.5))
    sigma_pitch_rad = _scalar("pitch_uncertainty", math.radians(2.5))
    sigma_f_px = _scalar("focal_uncertainty", 0.10 * fx)
    sigma_vfov_rad = _scalar("vfov_uncertainty", math.radians(4.0))

    # Optional Mode B auto-h_cam or Mode A sanity check
    auto_h_est: Optional[float] = None
    auto_sigma_h: Optional[float] = None
    auto_h_diag: Optional[Dict[str, Any]] = None
    if moge_prior_pts is not None:
        auto_h_est, auto_sigma_h, auto_h_diag = auto_estimate_camera_height_from_pointmap(
            moge_prior_pts, n_cam, nrm=moge_prior_nrm, valid_mask=moge_prior_mask
        )
    elif metric_depth_m is not None:
        auto_h_est, auto_sigma_h, auto_h_diag = auto_estimate_camera_height_from_depth(
            metric_depth_m, K_mat, n_cam
        )

    if height_m is not None:
        h_final = float(height_m)
        if h_final <= 0.1:
            raise ValueError(f"height_m must be > 0.1 m, got {h_final}")
        sh_final = float(sigma_height_m) if sigma_height_m is not None else 0.03
        mode = "mode_a_tape"
    elif auto_h_est is not None and auto_sigma_h is not None:
        h_final = float(auto_h_est)
        sh_final = float(sigma_height_m) if sigma_height_m is not None else float(auto_sigma_h)
        mode = "mode_b_auto_hcam"
    else:
        raise ValueError(
            "Provide `height_m` (Mode A) or `moge_prior_pts` / `metric_depth_m` (Mode B auto-h_cam)."
        )

    h_sanity_rel_diff: Optional[float] = None
    h_sanity_warn = False
    if height_m is not None and auto_h_est is not None and h_final > 1e-6:
        h_sanity_rel_diff = float(abs(h_final - auto_h_est) / h_final)
        h_sanity_warn = bool(h_sanity_rel_diff > 0.25)

    sigma_pitch_eff, sigma_roll_eff, sigma_f_rel = calibrate_geocalib_uncertainties(
        sigma_pitch_rad=sigma_pitch_rad,
        sigma_roll_rad=sigma_roll_rad,
        sigma_f_px=sigma_f_px,
        f_px=fx,
        camera_model=str(camera_model),
        k1=k1,
    )
    calib_cov = build_geocalib_cov_3x3(
        sigma_pitch_rad=sigma_pitch_eff,
        sigma_roll_rad=sigma_roll_eff,
        sigma_f_px=sigma_f_px,
        f_px=fx,
        height_m=h_final,
        sigma_height_m=sh_final,
        fold_focal_into_h=False,
    )
    sigma_f_rel_raw = float(np.clip(sigma_f_px / max(fx, 1e-3), 0.0, 0.35))

    fov_h_deg = float(math.degrees(2.0 * math.atan(W / (2.0 * max(fx, 1e-6)))))
    return {
        "method": "geocalib",
        "mode": mode,
        "weights": str(weights),
        "camera_model": str(camera_model),
        "image_size": [W, H],
        "K": K_mat.tolist(),
        "dist": dist_vec.tolist(),
        "f_px": fx,
        "fy_px": fy,
        "k1": k1,
        "k2": k2,
        "fov_h_deg": fov_h_deg,
        "n_cam": [float(v) for v in n_cam],
        "pitch_deg": float(pitch_deg),
        "pitch_raw_deg": float(pitch_raw_deg),
        "roll_deg": float(roll_deg),
        "height_m": h_final,
        "C_w": [0.0, 0.0, h_final],
        "sigma_pitch_rad": float(sigma_pitch_eff),
        "sigma_pitch_raw_rad": float(sigma_pitch_rad),
        "sigma_roll_rad": float(sigma_roll_eff),
        "sigma_pitch_deg": float(math.degrees(sigma_pitch_eff)),
        "sigma_roll_deg": float(math.degrees(sigma_roll_eff)),
        "sigma_f_px": float(sigma_f_px),
        "sigma_f_rel": float(sigma_f_rel),
        "sigma_f_rel_raw": float(sigma_f_rel_raw),
        "sigma_vfov_rad": float(sigma_vfov_rad),
        "sigma_height_m": float(sh_final),
        "calib_cov": [[float(x) for x in row] for row in calib_cov],
        "auto_hcam_est_m": auto_h_est,
        "auto_hcam_sigma_m": auto_sigma_h,
        "auto_hcam_diag": auto_h_diag,
        "h_sanity_rel_diff": h_sanity_rel_diff,
        "h_sanity_warn": h_sanity_warn,
        "infer_time_sec": infer_time_sec,
    }

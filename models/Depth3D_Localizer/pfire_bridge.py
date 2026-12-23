"""
Bridge connecting & upgrading key `p_fire` modules from `D:\LAB\SAM_Experiment`
into the 4-Layer 1-Camera CCTV 3D Fire Localization architecture:

  1. PFireFootprintGuard (upgraded from `bbox_constrained_cascade.py`):
     - Physical lower-footprint clamping [x1-0.05w, x2+0.05w] x [y2-0.35h, y2+0.05h].
     - Geometry-aware ceiling-light filter using Layer 2 floor normal (`n_cam . ray > +0.05`)
       instead of a fragile hardcoded `y < 0.12*H` cut.
  2. PFireAdaptiveCorrector (upgraded from `adaptive_pixel_correction.py`):
     - Resolution-invariant 7-D normalized geometric features (no single-resolution lock!).
     - Regularized Ridge residual correction fit strictly on `train` (zero test leakage),
       with safe footprint clamping so corrected `p_fire` never escapes the fire base.
  3. PFire2DOutlierGuard (upgraded from `temporal_outlier_guard.py`):
     - Per-track 2D `p_fire` isolated-jump suppressor using consecutive frame similarity
       BEFORE Layer 3 ray-casting amplifies a 2D glitch into a multi-metre 3D error.
  4. propagate_pfire_covariance_3d (upgraded from `flame_foot_grounder.py`):
     - Full 3x2 analytical Jacobian propagation Sigma_3D = J @ diag(sx^2, sy^2) @ J.T
       yielding metric per-axis uncertainty (sigma_X, sigma_Y, sigma_Z) in metres.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple

import cv2
import numpy as np


DEFAULT_PFIRE_CORRECTOR_PATH = Path(__file__).parent / "weights" / "pfire_adaptive_v6.json"


def clamp_pfire_to_footprint(
    kx: float,
    ky: float,
    box_xyxy: Sequence[float],
    bottom_ratio: float = 0.35,
    margin_ratio: float = 0.05,
) -> Tuple[float, float, bool]:
    """Confine 2D `p_fire` keypoint to the physical lower contact region of the flame bbox."""
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = float(np.clip(float(kx), x1 - margin_ratio * bw, x2 + margin_ratio * bw))
    cy = float(np.clip(float(ky), y2 - bottom_ratio * bh, y2 + margin_ratio * bh))
    was_clamped = (abs(cx - kx) > 1e-4) or (abs(cy - ky) > 1e-4)
    return cx, cy, was_clamped


def is_above_horizon_ceiling_light(
    kx: float,
    ky: float,
    K: Optional[np.ndarray],
    n_cam: Optional[np.ndarray],
    max_upward_cos: float = 0.05,
) -> bool:
    """
    Geometry-aware ceiling filter (upgrades SAM_Experiment's hardcoded y < 0.12*H):
    If Layer 2 camera geometry (K, n_cam) is available, a ray pointing strictly upward
    above the camera horizon (`n_cam . ray_unit > +max_upward_cos`) cannot be a floor/table fire.
    Note: in OpenCV frame, n_cam points UPWARD (world +Z), so floor rays have n_cam . ray < 0.
    """
    if K is None or n_cam is None:
        return False
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    ray = np.array([(kx - cx) / fx, (ky - cy) / fy, 1.0], dtype=np.float64)
    ray /= np.linalg.norm(ray)
    n = np.asarray(n_cam, dtype=np.float64)
    n = n / np.linalg.norm(n)
    return float(np.dot(n, ray)) > float(max_upward_cos)


def extract_pfire_residual_features(
    kx: float,
    ky: float,
    box_xyxy: Sequence[float],
    image_size: Tuple[int, int],
) -> np.ndarray:
    """7-D resolution-invariant geometric features for systematic `p_fire` bias estimation."""
    W, H = max(1.0, float(image_size[0])), max(1.0, float(image_size[1]))
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    bcx = 0.5 * (x1 + x2)
    return np.array(
        [
            bw / W,
            bh / H,
            kx / W,
            ky / H,
            (y2 - ky) / bh,
            (bcx - kx) / bw,
            bw / bh,
        ],
        dtype=np.float64,
    )


class PFireAdaptiveCorrector:
    """
    Resolution-invariant regularized Ridge residual corrector for `p_fire` (kx, ky).
    Predicts normalized residual (dx/W, dy/H) so it transfers cleanly across image resolutions.
    """

    def __init__(
        self,
        center: np.ndarray,
        scale: np.ndarray,
        coefficients: np.ndarray,
        max_shift_norm: Tuple[float, float] = (0.025, 0.025),
        clamp_footprint: bool = True,
        bottom_ratio: float = 0.35,
    ):
        self.center = np.asarray(center, dtype=np.float64)
        self.scale = np.maximum(np.asarray(scale, dtype=np.float64), 1e-4)
        self.coefficients = np.asarray(coefficients, dtype=np.float64)  # (8, 2) predicting (dx/W, dy/H)
        self.max_shift_norm = (float(max_shift_norm[0]), float(max_shift_norm[1]))
        self.clamp_footprint = bool(clamp_footprint)
        self.bottom_ratio = float(bottom_ratio)

    def correct(
        self,
        kx: float,
        ky: float,
        box_xyxy: Sequence[float],
        image_size: Tuple[int, int],
    ) -> Tuple[float, float, Tuple[float, float]]:
        """Returns (corrected_kx, corrected_ky, (dx_px, dy_px))."""
        W, H = max(1.0, float(image_size[0])), max(1.0, float(image_size[1]))
        feats = extract_pfire_residual_features(kx, ky, box_xyxy, image_size)
        z = np.clip((feats - self.center) / self.scale, -3.0, 3.0)
        res_norm = np.r_[1.0, z] @ self.coefficients
        dx_norm = float(np.clip(res_norm[0], -self.max_shift_norm[0], self.max_shift_norm[0]))
        dy_norm = float(np.clip(res_norm[1], -self.max_shift_norm[1], self.max_shift_norm[1]))
        nx = float(np.clip(kx - dx_norm * W, 0.0, W - 1.0))
        ny = float(np.clip(ky - dy_norm * H, 0.0, H - 1.0))
        if self.clamp_footprint:
            nx, ny, _ = clamp_pfire_to_footprint(nx, ny, box_xyxy, bottom_ratio=self.bottom_ratio)
        return nx, ny, (kx - nx, ky - ny)

    def save(self, path: Path | str) -> None:
        payload = {
            "feature_names": ["bw/W", "bh/H", "kx/W", "ky/H", "(y2-ky)/bh", "(bcx-kx)/bw", "bw/bh"],
            "center": self.center.tolist(),
            "scale": self.scale.tolist(),
            "coefficients": self.coefficients.tolist(),
            "max_shift_norm": list(self.max_shift_norm),
            "clamp_footprint": self.clamp_footprint,
            "bottom_ratio": self.bottom_ratio,
        }
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str = DEFAULT_PFIRE_CORRECTOR_PATH) -> "PFireAdaptiveCorrector":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            center=np.asarray(d["center"], dtype=np.float64),
            scale=np.asarray(d["scale"], dtype=np.float64),
            coefficients=np.asarray(d["coefficients"], dtype=np.float64),
            max_shift_norm=tuple(d.get("max_shift_norm", (0.025, 0.025))),
            clamp_footprint=bool(d.get("clamp_footprint", True)),
            bottom_ratio=float(d.get("bottom_ratio", 0.35)),
        )

    @classmethod
    def fit_ridge(
        cls,
        features: np.ndarray,
        residuals_norm: np.ndarray,
        ridge_lambda: float = 50.0,
        max_shift_norm: Tuple[float, float] = (0.025, 0.025),
    ) -> "PFireAdaptiveCorrector":
        center = features.mean(axis=0)
        scale = np.maximum(features.std(axis=0), 1e-4)
        Z = np.hstack([np.ones((len(features), 1)), np.clip((features - center) / scale, -3.0, 3.0)])
        reg = float(ridge_lambda) * np.eye(Z.shape[1])
        reg[0, 0] = 0.0  # Do not penalize intercept bias
        coef = np.linalg.solve(Z.T @ Z + reg, Z.T @ residuals_norm)
        return cls(center=center, scale=scale, coefficients=coef, max_shift_norm=max_shift_norm)


@dataclass
class PFireGuardDecision:
    kx: float
    ky: float
    replaced: bool
    reason: str
    jump_px: float = 0.0
    frame_diff: float = 0.0


class PFire2DOutlierGuard:
    """
    Per-track label-free 2D `p_fire` temporal jump guard (upgraded from SAM_Experiment's
    `TemporalCoarseOutlierGuard`). Suppresses isolated 1-frame 2D keypoint spikes when the
    scene itself hasn't jumped (`frame_diff <= max_frame_diff`), preventing massive 3D glitches.
    """

    def __init__(
        self,
        max_jump_px: float = 28.0,
        max_frame_diff: float = 25.0,
        confirm_jump_frames: int = 2,
    ):
        self.max_jump_px = float(max_jump_px)
        self.max_frame_diff = float(max_frame_diff)
        self.confirm_jump_frames = max(1, int(confirm_jump_frames))
        self.reset()

    def reset(self) -> None:
        self._last_pt: Optional[np.ndarray] = None
        self._pending_pt: Optional[np.ndarray] = None
        self._pending_count: int = 0
        self._last_thumb: Optional[np.ndarray] = None

    @staticmethod
    def _thumb(frame_bgr: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        # Tiny 64x36 grayscale thumbnail makes scene-cut check < 0.05 ms
        g = frame_bgr[::8, ::8].mean(axis=2) if frame_bgr.ndim == 3 else frame_bgr[::8, ::8]
        return g.astype(np.float32)

    def update(
        self,
        kx: float,
        ky: float,
        frame_bgr: Optional[np.ndarray] = None,
    ) -> PFireGuardDecision:
        curr = np.array([float(kx), float(ky)], dtype=np.float64)
        thumb = self._thumb(frame_bgr)

        if self._last_pt is None:
            self._last_pt = curr
            self._last_thumb = thumb
            return PFireGuardDecision(kx, ky, False, "initialized")

        jump = float(np.linalg.norm(curr - self._last_pt))
        if thumb is not None and self._last_thumb is not None and thumb.shape == self._last_thumb.shape:
            fdiff = float(np.mean(np.abs(thumb - self._last_thumb)))
        else:
            fdiff = 0.0

        # If a large 2D jump occurs while the visual scene is continuous -> gate for confirm_jump_frames
        if jump >= self.max_jump_px and fdiff <= self.max_frame_diff:
            if self._pending_pt is not None and float(np.linalg.norm(curr - self._pending_pt)) < self.max_jump_px:
                self._pending_count += 1
            else:
                self._pending_pt = curr.copy()
                self._pending_count = 1

            if self._pending_count >= self.confirm_jump_frames:
                self._last_pt = curr
                self._pending_pt = None
                self._pending_count = 0
                self._last_thumb = thumb
                return PFireGuardDecision(kx, ky, False, "jump_confirmed", jump, fdiff)

            self._last_thumb = thumb
            return PFireGuardDecision(
                float(self._last_pt[0]), float(self._last_pt[1]), True, "isolated_2d_jump_replaced", jump, fdiff
            )

        self._last_pt = curr
        self._pending_pt = None
        self._pending_count = 0
        self._last_thumb = thumb
        return PFireGuardDecision(kx, ky, False, "accepted", jump, fdiff)


def propagate_pfire_covariance_3d(
    kx: float,
    ky: float,
    K: np.ndarray,
    n_cam: np.ndarray,
    eff_height_m: float,
    sigma_u_px: float = 3.0,
    sigma_v_px: float = 2.0,
    cov_2d_px: Optional[np.ndarray] = None,
) -> Optional[Tuple[np.ndarray, Tuple[float, float, float]]]:
    """
    Analytical 3x2 Jacobian propagation of 2D `FlameFoot` covariance into 3D camera-frame
    covariance ellipsoid:
        Sigma_3D = J @ Sigma_2D @ J.T
    Supports BOTH a full 2x2 anisotropic matrix `cov_2d_px` (e.g. from DSNTUncertaintyEstimator)
    and the fallback diagonal `diag(sigma_u_px^2, sigma_v_px^2)`.
    Returns (cov_3x3, (sigma_x_m, sigma_y_m, sigma_z_m)).
    """
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    ray = np.array([(kx - cx) / fx, (ky - cy) / fy, 1.0], dtype=np.float64)
    n = np.asarray(n_cam, dtype=np.float64)
    n = n / np.linalg.norm(n)
    denom = float(np.dot(n, ray))
    if denom >= -0.02 or eff_height_m <= 0.1:
        return None

    z = -eff_height_m / denom
    dr_du = np.array([1.0 / fx, 0.0, 0.0], dtype=np.float64)
    dr_dv = np.array([0.0, 1.0 / fy, 0.0], dtype=np.float64)
    dz_du = -z * float(np.dot(n, dr_du)) / denom
    dz_dv = -z * float(np.dot(n, dr_dv)) / denom
    dP_du = z * dr_du + dz_du * ray
    dP_dv = z * dr_dv + dz_dv * ray

    J = np.stack([dP_du, dP_dv], axis=1)  # (3, 2)
    if cov_2d_px is not None:
        cov_2d = np.asarray(cov_2d_px, dtype=np.float64).reshape(2, 2)
    else:
        cov_2d = np.diag([float(sigma_u_px) ** 2, float(sigma_v_px) ** 2])
    cov_3d = J @ cov_2d @ J.T
    sigmas = tuple(float(np.sqrt(max(cov_3d[i, i], 1e-9))) for i in range(3))
    return cov_3d, sigmas


def compute_calib_jacobian_3d(
    kx: float,
    ky: float,
    K: np.ndarray,
    n_cam: np.ndarray,
    eff_height_m: float,
) -> Optional[np.ndarray]:
    """
    Analytical 3x3 calibration Jacobian [J_alpha, J_roll, J_h] for ray-plane intersection
    P = (-h_eff / (n_cam . ray)) * ray with respect to theta = [pitch_rad, roll_rad, h_eff_m].

    Recovers (pitch_rad, roll_rad) from normalized `n_cam` matching `floor_normal_from_tilt`:
        n(p, r) = [sin(r)*cos(p), -cos(r)*cos(p), -sin(p)]
    Returns None if geometry is degenerate or non-finite (d >= -0.02 or eff_height_m <= 0).
    """
    K_arr = np.asarray(K, dtype=np.float64)
    n_arr = np.asarray(n_cam, dtype=np.float64).reshape(3)
    h = float(eff_height_m)
    if (
        K_arr.shape != (3, 3)
        or not np.all(np.isfinite(K_arr))
        or not np.all(np.isfinite(n_arr))
        or not np.isfinite(h)
        or not np.isfinite(float(kx))
        or not np.isfinite(float(ky))
        or h <= 0.0
    ):
        return None

    n_norm = float(np.linalg.norm(n_arr))
    if n_norm <= 1e-12:
        return None
    n = n_arr / n_norm

    p = float(np.arcsin(np.clip(-n[2], -1.0, 1.0)))
    r = float(np.arctan2(n[0], -n[1]))

    sin_p, cos_p = float(np.sin(p)), float(np.cos(p))
    sin_r, cos_r = float(np.sin(r)), float(np.cos(r))
    dn_dp = np.array([-sin_r * sin_p, cos_r * sin_p, -cos_p], dtype=np.float64)
    dn_dr = np.array([cos_r * cos_p, sin_r * cos_p, 0.0], dtype=np.float64)

    try:
        ray = np.linalg.solve(K_arr, np.array([float(kx), float(ky), 1.0], dtype=np.float64))
    except np.linalg.LinAlgError:
        return None

    if not np.all(np.isfinite(ray)):
        return None
    d = float(np.dot(n, ray))
    if not np.isfinite(d) or d >= -0.02:
        return None

    inv_d2_h = h / (d * d)
    J_alpha = inv_d2_h * float(np.dot(dn_dp, ray)) * ray
    J_roll = inv_d2_h * float(np.dot(dn_dr, ray)) * ray
    J_h = -(1.0 / d) * ray
    return np.column_stack([J_alpha, J_roll, J_h])


def default_field_calib_cov(
    pitch_deg_std: float = 0.5,
    roll_deg_std: float = 0.5,
    height_m_std: float = 0.05,
) -> np.ndarray:
    """Return diagonal (3, 3) float64 calibration covariance in (rad^2, rad^2, m^2)."""
    sp = float(np.deg2rad(float(pitch_deg_std)))
    sr = float(np.deg2rad(float(roll_deg_std)))
    sh = float(height_m_std)
    return np.diag([sp * sp, sr * sr, sh * sh]).astype(np.float64)


@dataclass
class DualBranchFireSemantics:
    """
    Parallel Dual-Branch output combining:
      - Branch 1 (`FlameFoot`): Physical base contact point -> metric 3D (X, Y, Z) with zero parallax.
      - Branch 2 (`p_fire`): Optical centroid of flame body -> flame height (m), severity, tilt axis,
        and dual-anchor motion ratio (real flames oscillate more at p_fire than at anchored flame_foot).
    """
    flame_foot_2d: Tuple[float, float]
    p_fire_2d: Tuple[float, float]
    flame_axis_vec_px: Tuple[float, float]   # Vector from flame_foot -> p_fire (dx, dy)
    apparent_flame_height_px: float          # Vertical span from flame_foot to bbox top y1
    flame_height_m: Optional[float]          # Estimated physical flame height in metres
    fire_severity: str                       # "SMALL" | "MEDIUM" | "LARGE" | "UNKNOWN"
    estimated_parallax_error_m: Optional[float] = None
    p_fire_motion_ratio: Optional[float] = None  # std(p_fire) / max(std(flame_foot), 1.0)


def compute_parallel_pfire_branch(
    frame_bgr: Optional[np.ndarray],
    box_xyxy: Sequence[float],
    flame_foot_xy: Tuple[float, float],
    xyz_cam: Optional[np.ndarray] = None,
    K: Optional[np.ndarray] = None,
    n_cam: Optional[np.ndarray] = None,
    height_m: Optional[float] = None,
    external_pfire_fn: Optional[Callable[[np.ndarray, Sequence[float]], Tuple[float, float]]] = None,
) -> DualBranchFireSemantics:
    """
    Compute the parallel optical-centroid `p_fire` branch alongside `FlameFoot` (< 0.1 ms CPU).
    Never alters `flame_foot_xy` or its 3D ground projection; enriches alerts with physical
    flame height, severity tier, tilt vector, and parallax diagnostic.
    """
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    kx, ky = float(flame_foot_xy[0]), float(flame_foot_xy[1])
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    # Default geometric optical centroid (upper/middle flame body, matching SAM_Experiment PFireBranch)
    px = 0.5 * (x1 + x2)
    py = y1 + 0.50 * bh

    if external_pfire_fn is not None and frame_bgr is not None:
        epx, epy = external_pfire_fn(frame_bgr, box_xyxy)
        px, py = float(epx), float(epy)
    elif frame_bgr is not None and frame_bgr.size > 0:
        H, W = frame_bgr.shape[:2]
        ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
        ix2, iy2 = min(W, int(round(x2))), min(H, int(round(y2)))
        if ix2 - ix1 >= 3 and iy2 - iy1 >= 3:
            roi = frame_bgr[iy1:iy2, ix1:ix2]
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
            # Check color vs IR grayscale
            b_ch, g_ch, r_ch = roi[..., 0].astype(np.float32), roi[..., 1].astype(np.float32), roi[..., 2].astype(np.float32)
            chroma = float(np.mean(np.abs(r_ch - g_ch) + np.abs(g_ch - b_ch)))
            if chroma >= 8.0:
                # Warm luminous flame weight: high brightness + red/orange dominance
                warm_boost = np.clip((r_ch - b_ch) / 255.0, 0.0, 1.0)
                weight = np.maximum(0.0, gray - float(np.percentile(gray, 55))) * (0.5 + warm_boost)
            else:
                # IR grayscale night scene: luminous core weight
                weight = np.maximum(0.0, gray - float(np.percentile(gray, 60)))

            w_sum = float(weight.sum())
            if w_sum > 1e-3:
                yy, xx = np.mgrid[iy1:iy2, ix1:ix2]
                cx_mass = float((weight * xx).sum() / w_sum)
                cy_mass = float((weight * yy).sum() / w_sum)
                # Smooth 60/40 blend with geometric center for robustness
                px = 0.6 * cx_mass + 0.4 * px
                py = 0.6 * cy_mass + 0.4 * py

    axis_vec = (round(px - kx, 2), round(py - ky, 2))
    apparent_h_px = max(1.0, ky - y1)

    flame_h_m: Optional[float] = None
    severity = "UNKNOWN"
    parallax_m: Optional[float] = None

    if xyz_cam is not None and K is not None:
        z_cam = float(xyz_cam[2])
        fy = float(K[1, 1])
        if z_cam > 0.2 and fy > 1.0:
            flame_h_m = round(float((apparent_h_px / fy) * z_cam), 3)
            if flame_h_m < 0.30:
                severity = "SMALL"
            elif flame_h_m < 1.00:
                severity = "MEDIUM"
            else:
                severity = "LARGE"

        # Diagnostic: how much parallax error would occur if p_fire were projected directly onto floor Z=0
        if n_cam is not None and height_m is not None and height_m > 0.2:
            fx, cx, cy = float(K[0, 0]), float(K[0, 2]), float(K[1, 2])
            ray_p = np.array([(px - cx) / fx, (py - cy) / fy, 1.0], dtype=np.float64)
            n = np.asarray(n_cam, dtype=np.float64)
            n = n / np.linalg.norm(n)
            denom_p = float(np.dot(n, ray_p))
            if denom_p < -0.05:
                p_floor_xyz = (-float(height_m) / denom_p) * ray_p
                parallax_m = round(float(np.linalg.norm(p_floor_xyz - np.asarray(xyz_cam, dtype=np.float64))), 3)

    return DualBranchFireSemantics(
        flame_foot_2d=(round(kx, 2), round(ky, 2)),
        p_fire_2d=(round(px, 2), round(py, 2)),
        flame_axis_vec_px=axis_vec,
        apparent_flame_height_px=round(apparent_h_px, 2),
        flame_height_m=flame_h_m,
        fire_severity=severity,
        estimated_parallax_error_m=parallax_m,
    )


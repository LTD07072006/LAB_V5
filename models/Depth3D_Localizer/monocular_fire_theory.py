from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

import numpy as np

try:
    from .cctv_geometry_3d import floor_normal_from_tilt
except ImportError:
    from cctv_geometry_3d import floor_normal_from_tilt


@dataclass
class RayPlaneJacobianAnalysis:
    xyz_cam: np.ndarray
    range_m: float
    grazing_angle_rad: float
    grazing_angle_deg: float
    J_pix: np.ndarray
    J_alpha: np.ndarray
    J_h: np.ndarray
    lateral_sens_m_per_px: float
    vertical_sens_m_per_px: float
    anisotropy_ratio_exact: float
    anisotropy_ratio_asymptotic: float
    principal_axis_std_ratio: float
    J_roll: Optional[np.ndarray] = None


@dataclass
class ElevationIdentifiabilityAnalysis:
    xyz_true: np.ndarray
    xyz_floor_proj: np.ndarray
    r_true_m: float
    r_floor_m: float
    grazing_angle_rad: float
    overshoot_m: float
    theoretical_overshoot_r: float
    theoretical_overshoot_sin: float
    identifiability_locus: Callable[[Any], np.ndarray]
    strict_gain_condition_met: bool
    expected_error_reduction_ratio: float


def _ray(kx: float, ky: float, K: np.ndarray) -> np.ndarray:
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    return np.linalg.solve(K, np.array([float(kx), float(ky), 1.0]))


def _normal(n_cam: np.ndarray) -> np.ndarray:
    n = np.asarray(n_cam, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(n))
    if norm <= 1e-12:
        raise ValueError("n_cam must have nonzero norm")
    return n / norm


def _intersect(
    kx: float,
    ky: float,
    K: np.ndarray,
    n_cam: np.ndarray,
    h_eff_m: float,
) -> np.ndarray:
    r = _ray(kx, ky, K)
    d = float(_normal(n_cam) @ r)
    if d >= -1e-9:
        raise ValueError("ray does not intersect the support plane")
    return (-float(h_eff_m) / d) * r


def compute_ray_plane_jacobians(
    kx: float,
    ky: float,
    K: np.ndarray,
    n_cam: np.ndarray,
    h_eff_m: float,
    roll_deg: Optional[float] = None,
) -> RayPlaneJacobianAnalysis:
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    n = _normal(n_cam)
    h = float(h_eff_m)
    if h <= 0.0:
        raise ValueError("h_eff_m must be positive")

    r = _ray(kx, ky, K)
    d = float(n @ r)
    if d >= -1e-9:
        raise ValueError("ray-plane denominator must be < -1e-9")

    s = -h / d
    X = s * r
    invK = np.linalg.inv(K)
    drdu = invK[:, 0]
    drdv = invK[:, 1]
    projector = np.eye(3) - np.outer(r, n) / d
    J_pix = s * np.column_stack(
        (projector @ drdu, projector @ drdv)
    )

    pitch_deg, inferred_roll_deg = _normal_to_tilt(n)
    roll = inferred_roll_deg if roll_deg is None else float(roll_deg)
    if not np.isfinite(roll):
        roll = inferred_roll_deg

    p = np.deg2rad(pitch_deg)
    q = np.deg2rad(roll)
    dn_dp = np.array(
        [
            -np.sin(q) * np.sin(p),
            np.cos(q) * np.sin(p),
            -np.cos(p),
        ],
        dtype=np.float64,
    )
    dn_dr = np.array(
        [
            np.cos(q) * np.cos(p),
            np.sin(q) * np.cos(p),
            0.0,
        ],
        dtype=np.float64,
    )
    J_alpha = (h / (d * d)) * float(dn_dp @ r) * r
    J_roll = (h / (d * d)) * float(dn_dr @ r) * r
    J_h = -r / d

    rhat = r / np.linalg.norm(r)
    sin_theta = float(np.clip(-n @ rhat, 0.0, 1.0))
    if sin_theta <= 0.0:
        raise ValueError("invalid grazing angle")
    theta = float(np.arcsin(sin_theta))
    col_norms = np.linalg.norm(J_pix, axis=0)
    sv = np.linalg.svd(J_pix, compute_uv=False)
    nonzero = sv[sv > max(sv[0], 1.0) * 1e-14]
    ratio = (
        float(nonzero[0] / nonzero[-1])
        if len(nonzero) >= 2
        else float("inf")
    )

    return RayPlaneJacobianAnalysis(
        xyz_cam=X,
        range_m=float(np.linalg.norm(X)),
        grazing_angle_rad=theta,
        grazing_angle_deg=float(np.rad2deg(theta)),
        J_pix=J_pix,
        J_alpha=J_alpha,
        J_h=J_h,
        lateral_sens_m_per_px=float(col_norms[0]),
        vertical_sens_m_per_px=float(col_norms[1]),
        anisotropy_ratio_exact=float(col_norms[1] / col_norms[0]),
        anisotropy_ratio_asymptotic=float(1.0 / sin_theta),
        principal_axis_std_ratio=ratio,
        J_roll=J_roll,
    )


def _normal_to_tilt(n: np.ndarray) -> tuple[float, float]:
    pitch = float(np.rad2deg(np.arcsin(np.clip(-n[2], -1.0, 1.0))))
    roll = float(np.rad2deg(np.arctan2(n[0], -n[1])))
    return pitch, roll


def compute_crlb_3d(
    analysis: RayPlaneJacobianAnalysis,
    cov_2d_px: np.ndarray,
    sigma_pitch_rad: float = 0.0,
    sigma_h_m: float = 0.0,
) -> Dict[str, Any]:
    C2 = np.asarray(cov_2d_px, dtype=np.float64).reshape(2, 2)
    cov_pix = analysis.J_pix @ C2 @ analysis.J_pix.T
    cov_pitch = float(sigma_pitch_rad) ** 2 * np.outer(
        analysis.J_alpha, analysis.J_alpha
    )
    cov_h = float(sigma_h_m) ** 2 * np.outer(analysis.J_h, analysis.J_h)
    cov_total = cov_pix + cov_pitch + cov_h
    cov_total = 0.5 * (cov_total + cov_total.T)
    tr = float(np.trace(cov_total))
    shares = np.array(
        [np.trace(cov_pix), np.trace(cov_pitch), np.trace(cov_h)]
    )
    pct = 100.0 * shares / tr if tr > 0.0 else np.zeros(3)
    return {
        "cov_total": cov_total,
        "cov_pix": cov_pix,
        "cov_pitch": cov_pitch,
        "cov_h": cov_h,
        "crlb_rmse_m": float(np.sqrt(max(tr, 0.0))),
        "pix_share_pct": float(pct[0]),
        "pitch_share_pct": float(pct[1]),
        "height_share_pct": float(pct[2]),
        "eigvals_desc": np.linalg.eigvalsh(cov_total)[::-1],
    }


def verify_jacobians_finite_diff(
    kx, ky, K, tilt_deg, roll_deg, h_eff_m,
    eps_px=1e-4, eps_rad=1e-6, eps_h=1e-5
) -> Dict[str, float]:
    n = floor_normal_from_tilt(tilt_deg, roll_deg)
    a = compute_ray_plane_jacobians(kx, ky, K, n, h_eff_m, roll_deg)

    def f(u, v, p, h, r=roll_deg):
        nn = floor_normal_from_tilt(np.rad2deg(p), np.rad2deg(r))
        return _intersect(u, v, K, nn, h)

    r0 = np.deg2rad(roll_deg)
    du = (
        f(kx + eps_px, ky, np.deg2rad(tilt_deg), h_eff_m, r0)
        - f(kx - eps_px, ky, np.deg2rad(tilt_deg), h_eff_m, r0)
    ) / (2 * eps_px)
    dv = (
        f(kx, ky + eps_px, np.deg2rad(tilt_deg), h_eff_m, r0)
        - f(kx, ky - eps_px, np.deg2rad(tilt_deg), h_eff_m, r0)
    ) / (2 * eps_px)
    da = (
        f(kx, ky, np.deg2rad(tilt_deg) + eps_rad, h_eff_m, r0)
        - f(kx, ky, np.deg2rad(tilt_deg) - eps_rad, h_eff_m, r0)
    ) / (2 * eps_rad)
    dr = (
        f(kx, ky, np.deg2rad(tilt_deg), h_eff_m, r0 + eps_rad)
        - f(kx, ky, np.deg2rad(tilt_deg), h_eff_m, r0 - eps_rad)
    ) / (2 * eps_rad)
    dh = (
        f(kx, ky, np.deg2rad(tilt_deg), h_eff_m + eps_h, r0)
        - f(kx, ky, np.deg2rad(tilt_deg), h_eff_m - eps_h, r0)
    ) / (2 * eps_h)

    def err(x, y):
        return float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-15))

    return {
        "rel_err_J_pix": max(
            err(du, a.J_pix[:, 0]), err(dv, a.J_pix[:, 1])
        ),
        "rel_err_J_alpha": err(da, a.J_alpha),
        "rel_err_J_roll": err(dr, a.J_roll),
        "rel_err_J_h": err(dh, a.J_h),
    }


def analyze_elevation_identifiability(
    kx, ky, K, n_cam, camera_height_m, true_z_elev_m, sigma_z_elev_m=0.0
) -> ElevationIdentifiabilityAnalysis:
    H = float(camera_height_m)
    z = float(true_z_elev_m)
    if H <= 0 or z < 0 or z >= H:
        raise ValueError("require 0 <= true_z_elev_m < camera_height_m")
    n = _normal(n_cam)
    r = _ray(kx, ky, K)
    d = float(n @ r)
    if d >= -1e-9:
        raise ValueError("ray does not intersect the support planes")
    xyz_true = (-((H - z) / d)) * r
    xyz_floor = (-(H / d)) * r
    r_true = float(np.linalg.norm(xyz_true))
    r_floor = float(np.linalg.norm(xyz_floor))
    theta = float(
        np.arcsin(np.clip(-n @ (r / np.linalg.norm(r)), 0.0, 1.0))
    )

    def locus(z_grid):
        zg = np.asarray(z_grid, dtype=np.float64).reshape(-1)
        return np.array(
            [-(H - zz) / d * r for zz in zg], dtype=np.float64
        )

    return ElevationIdentifiabilityAnalysis(
        xyz_true=xyz_true,
        xyz_floor_proj=xyz_floor,
        r_true_m=r_true,
        r_floor_m=r_floor,
        grazing_angle_rad=theta,
        overshoot_m=float(np.linalg.norm(xyz_floor - xyz_true)),
        theoretical_overshoot_r=float(z / (H - z) * r_true),
        theoretical_overshoot_sin=float(z / np.sin(theta)),
        identifiability_locus=locus,
        strict_gain_condition_met=bool(float(sigma_z_elev_m) < z),
        expected_error_reduction_ratio=float(
            1.0 - float(sigma_z_elev_m) / max(z, 1e-9)
        ),
    )


def run_monte_carlo_theory_validation(
    K,
    height_m=2.8,
    tilt_deg=18.0,
    pixel_sigma_px=1.5,
    n_trials=4000,
    seed=42,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    height_m = float(height_m)
    pixel_sigma_px = float(pixel_sigma_px)
    n_trials = int(n_trials)

    p = np.deg2rad(float(tilt_deg))
    n = floor_normal_from_tilt(tilt_deg, 0.0)
    e_fwd = np.array(
        [0.0, -np.sin(p), np.cos(p)],
        dtype=np.float64,
    )

    if not np.isclose(float(n @ e_fwd), 0.0, atol=1e-12):
        raise ValueError("forward floor direction is not tangent to the floor")
    if e_fwd[2] <= 0.0 or not np.isclose(
        np.linalg.norm(e_fwd), 1.0, atol=1e-12
    ):
        raise ValueError("invalid forward floor direction")

    invK = np.linalg.inv(K)
    rows = []

    for target_range in np.linspace(4.0, 20.0, 9):
        target_range = float(target_range)
        if target_range <= height_m:
            raise ValueError("target_range must exceed height_m")

        floor_distance = np.sqrt(target_range**2 - height_m**2)
        X_true = -height_m * n + floor_distance * e_fwd

        projected = K @ X_true
        uv = projected[:2] / projected[2]

        a = compute_ray_plane_jacobians(
            uv[0], uv[1], K, n, height_m
        )
        linear = float(
            np.sqrt(
                np.trace(
                    a.J_pix
                    @ (pixel_sigma_px**2 * np.eye(2))
                    @ a.J_pix.T
                )
            )
        )

        noise = rng.normal(
            0.0, pixel_sigma_px, (n_trials, 2)
        )
        pix_h = np.column_stack(
            [
                uv[0] + noise[:, 0],
                uv[1] + noise[:, 1],
                np.ones(n_trials),
            ]
        )
        rays = (invK @ pix_h.T).T
        denoms = rays @ n
        valid = denoms < -1e-4

        if np.any(valid):
            X_mc = (-height_m / denoms[valid, None]) * rays[valid]
            err = X_mc - X_true[None, :]
            mc_rmse = float(
                np.sqrt(np.mean(np.sum(err**2, axis=1)))
            )
            directional_std = float(np.std(err @ e_fwd))
            lateral_std = float(np.std(err[:, 0]))
            mc_anisotropy = directional_std / max(lateral_std, 1e-12)
        else:
            mc_rmse = float("nan")
            mc_anisotropy = float("nan")

        rows.append(
            {
                "range_m": target_range,
                "grazing_angle_deg": a.grazing_angle_deg,
                "analytical_rmse_m": linear,
                "monte_carlo_rmse_m": mc_rmse,
                "relative_difference_pct": (
                    100.0 * abs(mc_rmse - linear) / max(linear, 1e-12)
                ),
                "anisotropy_exact": a.anisotropy_ratio_exact,
                "anisotropy_asymptotic": a.anisotropy_ratio_asymptotic,
                "mc_anisotropy": mc_anisotropy,
                "valid_trial_pct": 100.0 * float(np.mean(valid)),
            }
        )

    return {
        "n_trials": n_trials,
        "pixel_sigma_px": pixel_sigma_px,
        "sweep": rows,
        "agreement_target_pct": 3.0,
        "horizon_nonlinearity_note": (
            "Second-order effects become material below 8 degrees "
            "grazing angle."
        ),
        "linear_regime_within_3pct": bool(
            all(
                x["relative_difference_pct"] < 3.0
                for x in rows
                if x["grazing_angle_deg"] >= 10.0
            )
        ),
        "all_within_3pct": bool(
            all(x["relative_difference_pct"] < 3.0 for x in rows)
        ),
    }
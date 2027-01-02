from dataclasses import dataclass
import math
from typing import Optional, Tuple

import numpy as np


_EYE3 = np.eye(3, dtype=np.float64)


@dataclass
class AnisotropicFilterConfig:
    q_tangential_m: float = 0.045
    q_normal_m: float = 0.012
    sigma_n_floor_m: float = 0.025
    sigma_n_elev_m: float = 0.16
    sigma_ray_elev_rel: float = 0.03
    mahal_huber_thr: float = 2.795
    mahal_hard_gate: float = 12.0
    max_huber_scale: float = 16.0
    min_cov_eig: float = 1e-6
    isotropic_r_ablation: bool = False
    mode_switch_sigma_n_m: float = 0.80
    mode_switch_sigma_ray_rel: float = 0.35
    mode_switch_sigma_ray_min_m: float = 0.75


@dataclass
class AnisotropicFilterOutput:
    xyz: np.ndarray
    cov_3d: np.ndarray
    sigma_xyz: Tuple[float, float, float]
    mahal_dist: float
    huber_scale: float
    k_lateral: float
    k_depth: float
    source: str


def _is_spd_3x3_above(A: np.ndarray, min_eig: float) -> bool:
    m = float(min_eig)
    b00 = float(A[0, 0]) - m
    b01 = float(A[0, 1])
    b02 = float(A[0, 2])
    b11 = float(A[1, 1]) - m
    b12 = float(A[1, 2])
    b22 = float(A[2, 2]) - m
    if b00 <= 0.0:
        return False
    minor2 = b00 * b11 - b01 * b01
    if minor2 <= 0.0:
        return False
    det = (
        b00 * (b11 * b22 - b12 * b12)
        - b01 * (b01 * b22 - b12 * b02)
        + b02 * (b01 * b12 - b11 * b02)
    )
    return det > 0.0


def ensure_spd(M: np.ndarray, min_eig: float = 1e-6) -> np.ndarray:
    A = np.asarray(M, dtype=np.float64)
    A = 0.5 * (A + A.T)
    if A.shape == (3, 3) and _is_spd_3x3_above(A, min_eig):
        return A
    eigvals, eigvecs = np.linalg.eigh(A)
    eigvals = np.maximum(eigvals, float(min_eig))
    return (eigvecs * eigvals) @ eigvecs.T


def _inv_spd_3x3(S: np.ndarray) -> np.ndarray:
    a = float(S[0, 0])
    b = float(S[0, 1])
    c = float(S[0, 2])
    d = float(S[1, 1])
    e = float(S[1, 2])
    f = float(S[2, 2])

    c00 = d * f - e * e
    c01 = c * e - b * f
    c02 = b * e - c * d
    c11 = a * f - c * c
    c12 = b * c - a * e
    c22 = a * d - b * b
    det = a * c00 + b * c01 + c * c02

    if det <= 1e-24:
        return np.linalg.inv(S)

    inv_det = 1.0 / det
    return np.array(
        [
            [c00 * inv_det, c01 * inv_det, c02 * inv_det],
            [c01 * inv_det, c11 * inv_det, c12 * inv_det],
            [c02 * inv_det, c12 * inv_det, c22 * inv_det],
        ],
        dtype=np.float64,
    )


def build_anisotropic_process_cov(
    n_cam: np.ndarray,
    q_tangential_m: float,
    q_normal_m: float,
    dt_steps: float = 1.0,
) -> np.ndarray:
    nx = float(n_cam[0])
    ny = float(n_cam[1])
    nz = float(n_cam[2])
    norm = math.sqrt(nx * nx + ny * ny + nz * nz)
    if norm <= 1e-12:
        nx, ny, nz = 0.0, 0.0, 1.0
    else:
        inv = 1.0 / norm
        nx *= inv
        ny *= inv
        nz *= inv
    dt = float(dt_steps)
    qt2 = dt * float(q_tangential_m) ** 2
    diff = dt * float(q_normal_m) ** 2 - qt2
    return np.array(
        [
            [qt2 + diff * nx * nx, diff * nx * ny, diff * nx * nz],
            [diff * nx * ny, qt2 + diff * ny * ny, diff * ny * nz],
            [diff * nx * nz, diff * ny * nz, qt2 + diff * nz * nz],
        ],
        dtype=np.float64,
    )


def _build_ray_basis(xyz: np.ndarray, n_cam: np.ndarray) -> np.ndarray:
    """Build right-handed orthonormal ray basis B = [e_lat, e_up, r_hat] in SO(3),
    anchored consistently to n_cam so e_up . n_cam >= 0."""
    x0, x1, x2 = float(xyz[0]), float(xyz[1]), float(xyz[2])
    r_norm = math.sqrt(x0 * x0 + x1 * x1 + x2 * x2)
    if r_norm > 1e-12:
        inv_r = 1.0 / r_norm
        rx, ry, rz = x0 * inv_r, x1 * inv_r, x2 * inv_r
    else:
        rx, ry, rz = 0.0, 0.0, 1.0

    nx, ny, nz = float(n_cam[0]), float(n_cam[1]), float(n_cam[2])
    # e_lat = n_cam x r_hat
    lx = ny * rz - nz * ry
    ly = nz * rx - nx * rz
    lz = nx * ry - ny * rx
    lat_norm = math.sqrt(lx * lx + ly * ly + lz * lz)
    if lat_norm <= 1e-8:
        if abs(rx) > 0.9:
            # ref = (0, 1, 0)
            lx, ly, lz = -ry * rx, 1.0 - ry * ry, -ry * rz
        else:
            # ref = (1, 0, 0)
            lx, ly, lz = 1.0 - rx * rx, -rx * ry, -rx * rz
        lat_norm = math.sqrt(lx * lx + ly * ly + lz * lz)
    inv_l = 1.0 / max(lat_norm, 1e-12)
    lx *= inv_l
    ly *= inv_l
    lz *= inv_l

    # e_up = r_hat x e_lat
    ux = ry * lz - rz * ly
    uy = rz * lx - rx * lz
    uz = rx * ly - ry * lx
    up_norm = math.sqrt(ux * ux + uy * uy + uz * uz)
    if up_norm > 1e-12:
        inv_u = 1.0 / up_norm
        ux *= inv_u
        uy *= inv_u
        uz *= inv_u
    return np.array(
        [[lx, ux, rx], [ly, uy, ry], [lz, uz, rz]],
        dtype=np.float64,
    )


def build_full_rank_measurement_cov(
    cov_ray_3d: Optional[np.ndarray],
    n_cam: np.ndarray,
    xyz_cam: np.ndarray,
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
    if cfg is None:
        cfg = AnisotropicFilterConfig()

    n = np.asarray(n_cam, dtype=np.float64).reshape(3)
    n_norm = float(np.linalg.norm(n))
    if n_norm <= 1e-12:
        n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        n = n / n_norm

    xyz = np.asarray(xyz_cam, dtype=np.float64).reshape(3)
    nn = np.outer(n, n)

    if cov_ray_3d is None:
        R = (0.12 ** 2) * _EYE3
    else:
        R = np.asarray(cov_ray_3d, dtype=np.float64).reshape(3, 3).copy()

    if cov_calib_3d is not None:
        C = np.asarray(cov_calib_3d, dtype=np.float64).reshape(3, 3)
        R = R + 0.5 * (C + C.T)

    if is_elevated and (
        sigma_z_elev_m is not None or sigma_z_direct_m is not None
    ):
        sigma_n = (
            float(np.clip(sigma_z_elev_m, 0.03, 0.80))
            if sigma_z_elev_m is not None
            else float(cfg.sigma_n_elev_m)
        )
        r_norm = float(np.linalg.norm(xyz))
        r_hat = xyz / max(r_norm, 1e-6)
        cos_g = max(abs(float(np.dot(n, r_hat))), 0.08)
        sigma_r_plane = float(np.clip(sigma_n / cos_g, 0.03, 2.5))
        if sigma_z_direct_m is not None and sigma_z_direct_m > 0:
            sigma_r_direct = float(
                np.clip(
                    sigma_z_direct_m * (r_norm / max(abs(float(xyz[2])), 1e-3)),
                    0.03,
                    2.5,
                )
            )
            if elev_source in ("elev_direct_depth", "elev_static_prior_depth"):
                sigma_r_elev = sigma_r_direct
            else:
                sigma_r_elev = float(
                    1.0
                    / np.sqrt(
                        1.0 / (sigma_r_plane ** 2) + 1.0 / (sigma_r_direct ** 2)
                    )
                )
        else:
            sigma_r_elev = sigma_r_plane
        R = R + (sigma_n ** 2) * nn + (sigma_r_elev ** 2) * np.outer(r_hat, r_hat)
    else:
        sigma_n = float(cfg.sigma_n_elev_m if is_elevated else cfg.sigma_n_floor_m)
        R = R + (sigma_n ** 2) * nn
        if is_elevated:
            radius = float(np.linalg.norm(xyz))
            if radius > 1e-12:
                r_hat = xyz / radius
                R = R + (float(cfg.sigma_ray_elev_rel) * radius) ** 2 * np.outer(
                    r_hat, r_hat
                )

    # Exact Law-of-Total-Variance mixture term across floor vs elevated hypotheses
    if elev_prob is not None:
        p = float(np.clip(elev_prob, 0.0, 1.0))
        if 0.02 < p < 0.98 and xyz_alt_diff is not None:
            diff = np.asarray(xyz_alt_diff, dtype=np.float64).reshape(3)
            diff_norm = float(np.linalg.norm(diff))
            if np.isfinite(diff_norm) and diff_norm > 1e-9:
                if diff_norm > 6.0:
                    diff = diff * (6.0 / diff_norm)
                R = R + (p * (1.0 - p)) * np.outer(diff, diff)
        elif xyz_alt_diff is None and (not is_elevated) and p > 0.02:
            R = R + p * (0.35 ** 2) * nn

    # Optional extra radial uncertainty (e.g., plane/direct disagreement or low prior confidence)
    if extra_radial_sigma_m is not None and float(extra_radial_sigma_m) > 0.0:
        r_norm_e = float(np.linalg.norm(xyz))
        if r_norm_e > 1e-12:
            r_hat_e = xyz / r_norm_e
            s_rad = float(extra_radial_sigma_m)
            R = R + (s_rad * s_rad) * np.outer(r_hat_e, r_hat_e)

    if cfg.isotropic_r_ablation:
        R = (float(np.trace(R)) / 3.0) * _EYE3

    return ensure_spd(R, cfg.min_cov_eig)


class Anisotropic3DInformationFilter:
    def __init__(
        self,
        cfg: Optional[AnisotropicFilterConfig] = None,
        jump_gate_m: Optional[float] = None,
    ):
        self.cfg = cfg if cfg is not None else AnisotropicFilterConfig()
        self._legacy_jump_gate_m = jump_gate_m
        self.reset()

    def reset(self) -> None:
        self._x: Optional[np.ndarray] = None
        self._P: Optional[np.ndarray] = None
        self._B_prev: Optional[np.ndarray] = None
        self._pending_count = 0
        self._pending_z: Optional[np.ndarray] = None
        self._pending_R: Optional[np.ndarray] = None
        self._last_is_elev: Optional[bool] = None

    @staticmethod
    def _is_elevated_source(src: str) -> bool:
        s = str(src or "").lower()
        return ("elev" in s or s == "depth_fallback") and ("floor" not in s)

    @property
    def state_xyz(self) -> Optional[np.ndarray]:
        return None if self._x is None else self._x.copy()

    @property
    def state_cov(self) -> Optional[np.ndarray]:
        return None if self._P is None else self._P.copy()

    def _output(
        self,
        xyz: np.ndarray,
        cov: np.ndarray,
        mahal: float,
        huber: float,
        k_lat: float,
        k_depth: float,
        source: str,
    ) -> AnisotropicFilterOutput:
        sigma = tuple(float(np.sqrt(max(cov[i, i], 0.0))) for i in range(3))
        return AnisotropicFilterOutput(
            xyz=xyz.copy(),
            cov_3d=cov.copy(),
            sigma_xyz=sigma,
            mahal_dist=float(mahal),
            huber_scale=float(huber),
            k_lateral=float(k_lat),
            k_depth=float(k_depth),
            source=source,
        )

    def update(
        self,
        z_meas: np.ndarray,
        R_meas: np.ndarray,
        n_cam: np.ndarray,
        src: str = "floor_geom",
        dt_steps: float = 1.0,
        jump_gate_m: Optional[float] = 0.85,
        confirm_frames: int = 2,
    ) -> AnisotropicFilterOutput:
        z = np.asarray(z_meas, dtype=np.float64).reshape(3)
        R = ensure_spd(
            np.asarray(R_meas, dtype=np.float64).reshape(3, 3),
            self.cfg.min_cov_eig,
        )

        n = np.asarray(n_cam, dtype=np.float64).reshape(3)
        n_norm = float(np.linalg.norm(n))
        n = n / n_norm if n_norm > 1e-12 else np.array(
            [0.0, 0.0, 1.0], dtype=np.float64
        )
        B_cur = _build_ray_basis(z, n)

        is_elev = self._is_elevated_source(src)
        if self._x is None:
            self._x = z.copy()
            self._P = R.copy()
            self._B_prev = B_cur
            self._pending_count = 0
            self._pending_z = None
            self._pending_R = None
            self._last_is_elev = is_elev
            return self._output(z, R, 0.0, 1.0, 1.0, 1.0, src)

        Q = build_anisotropic_process_cov(
            n, self.cfg.q_tangential_m, self.cfg.q_normal_m, dt_steps
        )
        # Ray-Basis Covariance Transport: align prior covariance P_prev to current
        # ray basis B_cur (never rotating self._x) to eliminate phantom stereo-triangulation collapse.
        if self._B_prev is not None:
            Rot = B_cur @ self._B_prev.T
            P_rot = Rot @ self._P @ Rot.T
        else:
            P_rot = self._P
        P_pred = ensure_spd(P_rot + Q, self.cfg.min_cov_eig)
        # Rank-2 manifold-switch jump covariance in span(n, r_hat) for rapid floor <-> elev convergence
        if self._last_is_elev is not None and is_elev != self._last_is_elev:
            r_norm = float(np.linalg.norm(z))
            r_hat = z / max(r_norm, 1e-6)
            s_n = float(self.cfg.mode_switch_sigma_n_m)
            s_r = max(
                float(self.cfg.mode_switch_sigma_ray_min_m),
                float(self.cfg.mode_switch_sigma_ray_rel) * r_norm,
            )
            Q_switch = (s_n * s_n) * np.outer(n, n) + (s_r * s_r) * np.outer(r_hat, r_hat)
            P_pred = ensure_spd(P_pred + Q_switch, self.cfg.min_cov_eig)

        y = z - self._x
        S = 0.5 * (P_pred + R + P_pred.T + R.T)
        S_inv = _inv_spd_3x3(S)
        d_mahal = float(np.sqrt(max(0.0, float(y @ (S_inv @ y)))))

        # Mahalanobis hard gate (replaces brittle fixed Euclidean jump_gate_m=0.85;
        # jump_gate_m=None disables hard gating for backward API compatibility).
        hard_gate_enabled = (
            jump_gate_m is not None
            and self.cfg.mahal_hard_gate is not None
            and float(self.cfg.mahal_hard_gate) > 0.0
        )
        if hard_gate_enabled and d_mahal > float(self.cfg.mahal_hard_gate):
            if self._pending_z is not None and self._pending_R is not None:
                y_pend = z - self._pending_z
                S_pend = ensure_spd(self._pending_R + R + Q, self.cfg.min_cov_eig)
                d_pend = float(
                    np.sqrt(
                        max(0.0, float(y_pend @ (_inv_spd_3x3(S_pend) @ y_pend)))
                    )
                )
                consistent = d_pend <= float(self.cfg.mahal_hard_gate)
            else:
                consistent = False

            if consistent:
                self._pending_count += 1
            else:
                self._pending_z = z.copy()
                self._pending_R = R.copy()
                self._pending_count = 1

            if self._pending_count >= max(1, int(confirm_frames)):
                self._x = z.copy()
                self._P = R.copy()
                self._B_prev = B_cur
                self._pending_count = 0
                self._pending_z = None
                self._pending_R = None
                self._last_is_elev = is_elev
                return self._output(z, R, d_mahal, 1.0, 1.0, 1.0, src)

            self._P = ensure_spd(self._P + Q, self.cfg.min_cov_eig)
            return self._output(
                self._x, self._P, d_mahal, 1.0, 0.0, 0.0, "gated_hold"
            )

        self._pending_count = 0
        self._pending_z = None
        self._pending_R = None

        if d_mahal > self.cfg.mahal_huber_thr:
            huber_scale = min(
                self.cfg.max_huber_scale,
                (d_mahal / self.cfg.mahal_huber_thr) ** 2,
            )
        else:
            huber_scale = 1.0

        if huber_scale == 1.0:
            R_eff = R
            S_eff_inv = S_inv
        else:
            R_eff = huber_scale * R
            R_eff = 0.5 * (R_eff + R_eff.T)
            S_eff = 0.5 * (P_pred + R_eff + P_pred.T + R_eff.T)
            S_eff_inv = _inv_spd_3x3(S_eff)

        K = P_pred @ S_eff_inv
        x_new = self._x + K @ y

        IK = _EYE3 - K
        P_new = IK @ P_pred @ IK.T + K @ R_eff @ K.T
        P_new = ensure_spd(P_new, self.cfg.min_cov_eig)

        e_lat = B_cur[:, 0]
        r_hat = B_cur[:, 2]
        k_lat = float(e_lat @ K @ e_lat)
        k_depth = float(r_hat @ K @ r_hat)

        self._x = x_new
        self._P = P_new
        self._B_prev = B_cur
        self._last_is_elev = is_elev
        return self._output(
            x_new, P_new, d_mahal, huber_scale, k_lat, k_depth, src
        )

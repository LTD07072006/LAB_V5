from dataclasses import dataclass
import math
from typing import Optional, Tuple

import numpy as np


_EYE3 = np.eye(3, dtype=np.float64)
_EYE6 = np.eye(6, dtype=np.float64)


@dataclass
class AnisotropicFilterConfig:
    q_tangential_m: float = 0.045
    q_normal_m: float = 0.012
    sigma_n_floor_m: float = 0.025
    sigma_n_elev_m: float = 0.16
    sigma_ray_elev_rel: float = 0.03
    mahal_huber_thr: float = 2.795
    mahal_hard_gate: float = 4.03
    max_huber_scale: float = 16.0
    min_cov_eig: float = 1e-6
    isotropic_r_ablation: bool = False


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
    n = np.asarray(n_cam, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(n))
    if norm <= 1e-12:
        n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        n = n / norm
    nn = np.outer(n, n)
    return float(dt_steps) * (
        float(q_tangential_m) ** 2 * (_EYE3 - nn)
        + float(q_normal_m) ** 2 * nn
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
            if elev_source == "elev_direct_depth":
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

    if cfg.isotropic_r_ablation:
        R = (float(np.trace(R)) / 3.0) * _EYE3

    return ensure_spd(R, cfg.min_cov_eig)


class Anisotropic3DInformationFilter:
    def __init__(self, cfg: Optional[AnisotropicFilterConfig] = None):
        self.cfg = cfg if cfg is not None else AnisotropicFilterConfig()
        self.reset()

    def reset(self) -> None:
        self._x: Optional[np.ndarray] = None
        self._P: Optional[np.ndarray] = None
        self._pending_count = 0
        self._pending_z: Optional[np.ndarray] = None

    @property
    def state_xyz(self) -> Optional[np.ndarray]:
        return None if self._x is None else self._x.copy()

    @property
    def state_cov(self) -> Optional[np.ndarray]:
        return None if self._P is None else self._P.copy()

    @staticmethod
    def _output(
        xyz: np.ndarray,
        cov: np.ndarray,
        mahal: float,
        huber: float,
        k_lat: float,
        k_depth: float,
        source: str,
    ) -> AnisotropicFilterOutput:
        cov = ensure_spd(cov)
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

        if self._x is None:
            self._x = z.copy()
            self._P = R.copy()
            self._pending_count = 0
            self._pending_z = None
            return self._output(z, R, 0.0, 1.0, 1.0, 1.0, src)

        n = np.asarray(n_cam, dtype=np.float64).reshape(3)
        n_norm = float(np.linalg.norm(n))
        n = n / n_norm if n_norm > 1e-12 else np.array(
            [0.0, 0.0, 1.0], dtype=np.float64
        )

        Q = build_anisotropic_process_cov(
            n, self.cfg.q_tangential_m, self.cfg.q_normal_m, dt_steps
        )
        P_pred = 0.5 * (self._P + Q + self._P.T + Q.T)
        y = z - self._x
        S = 0.5 * (P_pred + R + P_pred.T + R.T)
        S_inv = _inv_spd_3x3(S)
        d_mahal = float(np.sqrt(max(0.0, float(y @ (S_inv @ y)))))

        jump = float(np.linalg.norm(y))
        if jump_gate_m is not None and jump > float(jump_gate_m):
            if (
                self._pending_z is not None
                and float(np.linalg.norm(z - self._pending_z))
                <= float(jump_gate_m)
            ):
                self._pending_count += 1
            else:
                self._pending_z = z.copy()
                self._pending_count = 1

            if self._pending_count >= max(1, int(confirm_frames)):
                self._x = z.copy()
                self._P = R.copy()
                self._pending_count = 0
                self._pending_z = None
                return self._output(z, R, d_mahal, 1.0, 1.0, 1.0, src)

            self._P = P_pred
            return self._output(
                self._x, self._P, d_mahal, 1.0, 0.0, 0.0, "gated_hold"
            )

        self._pending_count = 0
        self._pending_z = None

        if d_mahal > self.cfg.mahal_huber_thr:
            huber_scale = min(
                self.cfg.max_huber_scale,
                (d_mahal / self.cfg.mahal_huber_thr) ** 2,
            )
        else:
            huber_scale = 1.0

        if huber_scale == 1.0:
            S_eff_inv = S_inv
        else:
            R_eff = huber_scale * R
            R_eff = 0.5 * (R_eff + R_eff.T)
            S_eff = 0.5 * (P_pred + R_eff + P_pred.T + R_eff.T)
            S_eff_inv = _inv_spd_3x3(S_eff)
        R_eff = R if huber_scale == 1.0 else R_eff

        K = P_pred @ S_eff_inv
        x_new = self._x + K @ y

        IK = _EYE3 - K
        P_new = IK @ P_pred @ IK.T + K @ R_eff @ K.T
        P_new = ensure_spd(P_new, self.cfg.min_cov_eig)

        e_depth = z - float(n @ z) * n
        depth_norm = float(np.linalg.norm(e_depth))
        if depth_norm <= 1e-12:
            ref = np.array([1.0, 0.0, 0.0])
            if abs(float(n @ ref)) > 0.9:
                ref = np.array([0.0, 1.0, 0.0])
            e_depth = ref - float(n @ ref) * n
            depth_norm = float(np.linalg.norm(e_depth))
        e_depth /= max(depth_norm, 1e-12)

        e_lat = np.cross(n, e_depth)
        lat_norm = float(np.linalg.norm(e_lat))
        if lat_norm <= 1e-12:
            e_lat = np.array([1.0, 0.0, 0.0])
        else:
            e_lat /= lat_norm

        k_lat = float(e_lat @ K @ e_lat)
        k_depth = float(e_depth @ K @ e_depth)

        self._x = x_new
        self._P = P_new
        return self._output(
            x_new, P_new, d_mahal, huber_scale, k_lat, k_depth, src
        )

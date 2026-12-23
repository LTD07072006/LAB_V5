"""
Priority-12 (8A) Phase 2: 2-Mode Anisotropic IMM Benchmark & 3-Panel Figure
===========================================================================
Evaluates `AnisotropicIMM3DFilter` (M2) against:
  - M0_AnisoInfo: `Anisotropic3DInformationFilter` (stationary random-walk)
  - M1_SingleCV : single damped constant-velocity 6D Kalman filter (same R_meas, sigma_a=0.55)

Experiments:
  - Exp A: Real `v3/test` stationary sequences (N=91, 23 scenes, Clean + Smoke Blur f_pos==2)
           reusing `benchmark_priority5_fullstack.py` setup with P5 full-stack R_meas.
  - Exp B: 7 spreading & smoke stress scenarios (40 trials x 30 frames, dt=0.5s, Z=8m):
           clean_stat, smoke_stat (+1.4m 2f), cv_0.25, cv_0.50, cv_1.00,
           step_onset (10f stat -> 0.50 m/s), curved_spread (turning horizontal spread).
  - Exp C: CPU latency (imm_update_us_per_step median & p95, N>=1000) and
           P10+P12 multi-fire moving crossing through Layer4TemporalEngine.

Outputs:
  - experiments/cv_book_2d/output/paper_priority12_imm_2mode.json
  - experiments/cv_book_2d/output/paper_priority12_imm_2mode.png (300 DPI)
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DEPTH3D_DIR = ROOT / "models" / "Depth3D_Localizer"
for _p in (str(ROOT), str(DEPTH3D_DIR), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from anisotropic_3d_filter import (  # noqa: E402
    Anisotropic3DInformationFilter,
    AnisotropicFilterConfig,
    AnisotropicIMM3DFilter,
    AnisotropicIMMConfig,
    _EYE3,
    _EYE6,
    _inv_logdet_spd_3x3,
    ensure_spd,
)
from benchmark_anisotropic_3d_filter import apply_transient_smoke_blur  # noqa: E402
from benchmark_priority2_hetero_mop import (  # noqa: E402
    WEIGHTS_HETERO_2S,
    build_v3_s1_priors,
    get_scene_reps,
)
from benchmark_priority3_roi_dsnt import (  # noqa: E402
    V7_PW_ONNX,
    load_v3_detected,
)
from benchmark_priority5_fullstack import (  # noqa: E402
    gaussian_nll_3d,
    refine_xy_dsnt,
)
from cctv_geometry_3d import (  # noqa: E402
    CCTVDirectLiftingHead,
    CCTVGroundPlaneLocalizer,
    floor_normal_from_tilt,
)
from conformal_3d_ellipsoid import mahalanobis_score  # noqa: E402
from dsnt_uncertainty import DSNTUncertaintyEstimator  # noqa: E402
from temporal_layer4 import Layer1Detection, Layer4Config, Layer4TemporalEngine  # noqa: E402

OUT_JSON = HERE / "output" / "paper_priority12_imm_2mode.json"
OUT_PNG = HERE / "output" / "paper_priority12_imm_2mode.png"
CHI2_95_DOF3 = float(chi2.ppf(0.95, 3))
SQRT_CHI2_95 = math.sqrt(CHI2_95_DOF3)


def _r(x: Any, nd: int = 4) -> Any:
    if isinstance(x, np.ndarray):
        return [_r(v, nd) for v in x.tolist()]
    if isinstance(x, (np.floating, np.integer)):
        v = x.item()
        if isinstance(v, float):
            return round(v, nd) if math.isfinite(v) else None
        return v
    if isinstance(x, dict):
        return {str(k): _r(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_r(v, nd) for v in x]
    if isinstance(x, float):
        return round(x, nd) if math.isfinite(x) else None
    return x


@dataclass
class _SingleCVOutput:
    xyz: np.ndarray
    vel_3d_mps: np.ndarray
    cov_3d: np.ndarray
    mahal_dist: float
    huber_scale: float
    speed_mps: float


class SingleCV3DFilter:
    """Single damped constant-velocity 6D Kalman baseline with same R_meas and sigma_a=0.55."""

    def __init__(
        self,
        sigma_a_mps2: float = 0.55,
        alpha_vel: float = 0.95,
        q_pos_floor_m: float = 0.015,
        init_vel_sigma_mps: float = 0.50,
        mahal_huber_thr: float = 2.795,
        max_huber_scale: float = 16.0,
        min_cov_eig: float = 1e-6,
    ):
        self.sigma_a_mps2 = float(sigma_a_mps2)
        self.alpha_vel = float(alpha_vel)
        self.q_pos_floor_m = float(q_pos_floor_m)
        self.init_vel_sigma_mps = float(init_vel_sigma_mps)
        self.mahal_huber_thr = float(mahal_huber_thr)
        self.max_huber_scale = float(max_huber_scale)
        self.min_cov_eig = float(min_cov_eig)
        self.reset()

    def reset(self) -> None:
        self._x: Optional[np.ndarray] = None
        self._P: Optional[np.ndarray] = None

    def update(self, xyz_meas: np.ndarray, R_meas: np.ndarray, dt_sec: float = 0.5) -> _SingleCVOutput:
        z = np.asarray(xyz_meas, dtype=np.float64).reshape(3)
        R = ensure_spd(np.asarray(R_meas, dtype=np.float64).reshape(3, 3), self.min_cov_eig)
        if self._x is None:
            x = np.zeros(6, dtype=np.float64)
            x[:3] = z
            P = np.zeros((6, 6), dtype=np.float64)
            P[:3, :3] = R
            vv = self.init_vel_sigma_mps ** 2
            P[3, 3] = vv
            P[4, 4] = vv
            P[5, 5] = vv
            self._x = x
            self._P = P
            return _SingleCVOutput(z.copy(), np.zeros(3), R.copy(), 0.0, 1.0, 0.0)

        dt = max(float(dt_sec), 1e-3)
        F = _EYE6.copy()
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        F[3, 3] = self.alpha_vel
        F[4, 4] = self.alpha_vel
        F[5, 5] = self.alpha_vel

        sa2 = self.sigma_a_mps2 ** 2
        S_a = sa2 * _EYE3
        dt2 = dt * dt
        dt3 = dt2 * dt
        Q = np.zeros((6, 6), dtype=np.float64)
        Q[:3, :3] = (dt3 / 3.0) * S_a + (self.q_pos_floor_m ** 2) * _EYE3
        Q_pv = (0.5 * dt2) * S_a
        Q[:3, 3:] = Q_pv
        Q[3:, :3] = Q_pv
        Q[3:, 3:] = dt * S_a

        xp = F @ self._x
        Pp = 0.5 * (F @ self._P @ F.T + Q + (F @ self._P @ F.T + Q).T)

        y = z - xp[:3]
        S = 0.5 * (Pp[:3, :3] + R + Pp[:3, :3].T + R.T)
        S_inv, _ = _inv_logdet_spd_3x3(S)
        d_mahal = math.sqrt(max(0.0, float(y @ (S_inv @ y))))

        if d_mahal > self.mahal_huber_thr:
            huber = min(self.max_huber_scale, (d_mahal / self.mahal_huber_thr) ** 2)
            R_eff = 0.5 * huber * (R + R.T)
            S_eff = 0.5 * (Pp[:3, :3] + R_eff + Pp[:3, :3].T + R_eff.T)
            S_eff_inv, _ = _inv_logdet_spd_3x3(S_eff)
        else:
            huber = 1.0
            R_eff = R
            S_eff_inv = S_inv

        K = Pp[:, :3] @ S_eff_inv
        xu = xp + K @ y
        IK = _EYE6.copy()
        IK[:, :3] -= K
        Pu = IK @ Pp @ IK.T + K @ R_eff @ K.T
        Pu = 0.5 * (Pu + Pu.T)

        self._x = xu
        self._P = Pu
        cov_3d = ensure_spd(Pu[:3, :3], self.min_cov_eig)
        vel = xu[3:].copy()
        return _SingleCVOutput(
            xyz=xu[:3].copy(),
            vel_3d_mps=vel,
            cov_3d=cov_3d,
            mahal_dist=d_mahal,
            huber_scale=huber,
            speed_mps=float(np.linalg.norm(vel)),
        )


def _summarize_exp_a(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    def _sub(recs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not recs:
            return {"n": 0}
        errs = np.array([float(np.linalg.norm(r["err"])) for r in recs], dtype=np.float64)
        nlls = np.array([gaussian_nll_3d(r["err"], r["cov"], 0.0) for r in recs], dtype=np.float64)
        cov95 = np.array(
            [mahalanobis_score(r["err"], r["cov"], 0.0) <= SQRT_CHI2_95 for r in recs],
            dtype=np.float64,
        )
        p_spr = [float(r["p_spreading"]) for r in recs if r["p_spreading"] is not None]
        is_spr = [bool(r["is_spreading"]) for r in recs if r["is_spreading"] is not None]
        return {
            "n": int(len(recs)),
            "mae_m": float(np.mean(errs)),
            "p95_m": float(np.percentile(errs, 95.0)),
            "nll_3d": float(np.mean(nlls)),
            "cov95_pct": float(100.0 * np.mean(cov95)),
            "mean_p_spreading": float(np.mean(p_spr)) if p_spr else None,
            "false_spread_rate_pct": float(100.0 * np.mean(is_spr)) if is_spr else None,
        }

    return {
        "all": _sub(records),
        "floor": _sub([r for r in records if r["group"] == "floor"]),
        "elevated": _sub([r for r in records if r["group"] == "elevated"]),
    }


def run_exp_a_v3_test() -> Dict[str, Any]:
    print("[Exp A] Loading v3/test with P5 full-stack front-end...")
    v3_vis, v3_det, v3_imgs = load_v3_detected()
    v3_priors, _ = build_v3_s1_priors(get_scene_reps(v3_vis))
    head_p5 = CCTVDirectLiftingHead(WEIGHTS_HETERO_2S)
    dsnt_p5 = DSNTUncertaintyEstimator(
        V7_PW_ONNX, calib_scale=0.65, disagreement_weight=0.30, sigma_min_px=1.5, refine_blend=1.0
    )

    scenes: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in v3_det:
        scenes[it["scene_id"]].append(it)
    for sc in scenes.values():
        sc.sort(key=lambda x: x["frame_index"])

    results: Dict[str, Any] = {"n_samples": len(v3_det), "n_scenes": len(scenes)}
    for cond_name, smoke_frame2 in (("clean", False), ("smoke_frame2", True)):
        buckets: Dict[str, List[Dict[str, Any]]] = {
            "M0_AnisoInfo": [],
            "M1_SingleCV": [],
            "M2_IMM_2Mode": [],
        }
        for scene_id, seq in sorted(scenes.items()):
            prior = v3_priors.get(scene_id)
            first_it = seq[0]
            # Extract per-frame P5 full-stack single-frame measurements (xyz_meas, R_meas)
            loc = CCTVGroundPlaneLocalizer(
                K=first_it["K"],
                height_m=first_it["height_m"],
                n_cam=first_it["n_cam"],
                lifting_head=head_p5,
                elevation_prior=prior,
                use_plane_mixture=True,
                use_heteroscedastic_fusion=True,
                use_fullstack_cov=True,
                temporal_mode="none",
                elev_median_window=3,
            )
            f0 = Anisotropic3DInformationFilter(AnisotropicFilterConfig())
            f1 = SingleCV3DFilter(sigma_a_mps2=0.55)
            f2 = AnisotropicIMM3DFilter(AnisotropicIMMConfig())

            for f_pos, it in enumerate(seq):
                loc.K = it["K"]
                loc.height_m = it["height_m"]
                loc.n_cam = it["n_cam"]
                im = v3_imgs[it["sample_id"]]
                kx_in, ky_in = it["kx"], it["ky"]
                if smoke_frame2 and f_pos == 2:
                    im = apply_transient_smoke_blur(im, it["box_xyxy"])
                    ky_in = max(float(it["box_xyxy"][1]), ky_in - 10.0)
                kx_r, ky_r, cov2 = refine_xy_dsnt(dsnt_p5, im, it["box_xyxy"], kx_in, ky_in, blend=1.0)
                res = loc.localize(
                    kx_r,
                    ky_r,
                    box_xyxy=it["box_xyxy"],
                    image_size=(it["W"], it["H"]),
                    frame_bgr=im,
                    cov_2d_px=cov2,
                    use_temporal_filter=False,
                )
                if res is None or res.cov_3d_m is None:
                    continue
                z_meas = np.asarray(res.xyz_cam, dtype=np.float64)
                R_meas = ensure_spd(np.asarray(res.cov_3d_m, dtype=np.float64), min_eig=1e-6)
                n_cam = np.asarray(it["n_cam"], dtype=np.float64)
                gt = np.asarray(it["gt_cam"], dtype=np.float64)
                grp = str(it["surface_group"])

                o0 = f0.update(z_meas, R_meas, n_cam, dt_steps=1.0)
                o1 = f1.update(z_meas, R_meas, dt_sec=0.5)
                o2 = f2.update(z_meas, R_meas, n_cam, dt_sec=0.5)

                buckets["M0_AnisoInfo"].append({
                    "group": grp,
                    "err": o0.xyz - gt,
                    "cov": o0.cov_3d,
                    "p_spreading": 0.0,
                    "is_spreading": False,
                })
                buckets["M1_SingleCV"].append({
                    "group": grp,
                    "err": o1.xyz - gt,
                    "cov": o1.cov_3d,
                    "p_spreading": None,
                    "is_spreading": bool(o1.speed_mps >= 0.12),
                })
                buckets["M2_IMM_2Mode"].append({
                    "group": grp,
                    "err": o2.xyz - gt,
                    "cov": o2.cov_3d,
                    "p_spreading": float(o2.p_spreading),
                    "is_spreading": bool(o2.is_spreading),
                })

        results[cond_name] = {k: _summarize_exp_a(v) for k, v in buckets.items()}
    return results


def _orthonormal_floor_basis(n_cam: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = np.asarray(n_cam, dtype=np.float64)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(n @ ref)) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = ref - float(n @ ref) * n
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    v = np.cross(n, u)
    v = v / max(float(np.linalg.norm(v)), 1e-12)
    return u, v, n


def _realistic_aniso_cov(
    xyz: np.ndarray,
    n_cam: np.ndarray,
    sigma_lat: float = 0.04,
    sigma_depth: float = 0.18,
    sigma_norm: float = 0.025,
) -> np.ndarray:
    n = n_cam / max(float(np.linalg.norm(n_cam)), 1e-12)
    e_depth = xyz - float(n @ xyz) * n
    dn = float(np.linalg.norm(e_depth))
    if dn < 1e-6:
        e_depth, e_lat, _ = _orthonormal_floor_basis(n)
    else:
        e_depth = e_depth / dn
        e_lat = np.cross(n, e_depth)
        e_lat = e_lat / max(float(np.linalg.norm(e_lat)), 1e-12)
    B = np.column_stack([e_lat, e_depth, n])
    D = np.diag([sigma_lat ** 2, sigma_depth ** 2, sigma_norm ** 2])
    return ensure_spd(B @ D @ B.T, min_eig=1e-6)


def _generate_trajectory(
    scenario: str,
    n_frames: int,
    dt: float,
    p0: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (pos_gt [T,3], vel_gt [T,3], extra_bias [T,3])."""
    pos = np.zeros((n_frames, 3), dtype=np.float64)
    vel = np.zeros((n_frames, 3), dtype=np.float64)
    bias = np.zeros((n_frames, 3), dtype=np.float64)

    theta = float(rng.uniform(0.0, 2.0 * math.pi))
    dir_h = math.cos(theta) * u + math.sin(theta) * v

    pos[0] = p0
    if scenario == "clean_stat":
        pos[:] = p0
    elif scenario == "smoke_stat":
        pos[:] = p0
        # 2-frame +1.4 m transient smoke pull along depth/viewing direction (v)
        bias[12] = 1.4 * v
        bias[13] = 1.4 * v
    elif scenario in ("cv_0.25", "cv_0.50", "cv_1.00"):
        speed = float(scenario.split("_")[1])
        v_const = speed * dir_h
        for t in range(n_frames):
            pos[t] = p0 + (t * dt) * v_const
            vel[t] = v_const
    elif scenario == "step_onset":
        v_on = 0.50 * dir_h
        for t in range(n_frames):
            if t < 10:
                pos[t] = p0
                vel[t] = 0.0
            else:
                pos[t] = p0 + ((t - 10) * dt) * v_on
                vel[t] = v_on
    elif scenario == "curved_spread":
        speed = 0.50
        omega = 0.15  # rad/s turning rate
        ang = theta
        for t in range(1, n_frames):
            ang_prev = ang
            ang += omega * dt
            h_prev = math.cos(ang_prev) * u + math.sin(ang_prev) * v
            vel[t - 1] = speed * h_prev
            pos[t] = pos[t - 1] + dt * vel[t - 1]
        vel[-1] = speed * (math.cos(ang) * u + math.sin(ang) * v)
    else:
        raise ValueError(f"Unknown scenario: {scenario}")
    return pos, vel, bias


def run_exp_b_scenarios(
    n_trials: int = 40,
    n_frames: int = 30,
    dt: float = 0.5,
    seed: int = 202612,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    print(f"[Exp B] Running 7 stress scenarios ({n_trials} trials x {n_frames} frames, dt={dt}s)...")
    rng = np.random.default_rng(seed)
    n_cam = floor_normal_from_tilt(20.0, 0.0)
    u, v, _ = _orthonormal_floor_basis(n_cam)
    p0 = np.array([0.0, 0.0, 8.0], dtype=np.float64)

    scenarios = [
        "clean_stat",
        "smoke_stat",
        "cv_0.25",
        "cv_0.50",
        "cv_1.00",
        "step_onset",
        "curved_spread",
    ]
    out: Dict[str, Any] = {}
    step_onset_series: Dict[str, np.ndarray] = {
        "M0_err": np.zeros((n_trials, n_frames), dtype=np.float64),
        "M1_err": np.zeros((n_trials, n_frames), dtype=np.float64),
        "M2_err": np.zeros((n_trials, n_frames), dtype=np.float64),
        "M2_p_spread": np.zeros((n_trials, n_frames), dtype=np.float64),
    }

    for sc in scenarios:
        stats: Dict[str, Dict[str, List[float]]] = {
            m: {"err": [], "nll": [], "cov95": [], "vel_err": [], "is_spr": []}
            for m in ("M0_AnisoInfo", "M1_SingleCV", "M2_IMM_2Mode")
        }
        onset_delays: List[float] = []
        is_stat = sc in ("clean_stat", "smoke_stat")

        for tr in range(n_trials):
            pos_gt, vel_gt, bias = _generate_trajectory(sc, n_frames, dt, p0, u, v, rng)
            f0 = Anisotropic3DInformationFilter(AnisotropicFilterConfig())
            f1 = SingleCV3DFilter(sigma_a_mps2=0.55)
            f2 = AnisotropicIMM3DFilter(AnisotropicIMMConfig())
            detected_onset: Optional[int] = None

            for t in range(n_frames):
                R_true = _realistic_aniso_cov(pos_gt[t], n_cam)
                noise = rng.multivariate_normal(np.zeros(3), R_true)
                z_meas = pos_gt[t] + noise + bias[t]

                o0 = f0.update(z_meas, R_true, n_cam, dt_steps=1.0)
                o1 = f1.update(z_meas, R_true, dt_sec=dt)
                o2 = f2.update(z_meas, R_true, n_cam, dt_sec=dt)

                for m_name, xyz_h, cov_h, vel_h, spr_h in (
                    ("M0_AnisoInfo", o0.xyz, o0.cov_3d, None, False),
                    ("M1_SingleCV", o1.xyz, o1.cov_3d, o1.vel_3d_mps, bool(o1.speed_mps >= 0.12)),
                    ("M2_IMM_2Mode", o2.xyz, o2.cov_3d, o2.vel_3d_mps, bool(o2.is_spreading)),
                ):
                    e = xyz_h - pos_gt[t]
                    stats[m_name]["err"].append(float(np.linalg.norm(e)))
                    stats[m_name]["nll"].append(gaussian_nll_3d(e, cov_h, 0.0))
                    stats[m_name]["cov95"].append(float(mahalanobis_score(e, cov_h, 0.0) <= SQRT_CHI2_95))
                    if vel_h is not None:
                        stats[m_name]["vel_err"].append(float(np.linalg.norm(vel_h - vel_gt[t])))
                    stats[m_name]["is_spr"].append(float(spr_h))

                if sc == "step_onset":
                    step_onset_series["M0_err"][tr, t] = float(np.linalg.norm(o0.xyz - pos_gt[t]))
                    step_onset_series["M1_err"][tr, t] = float(np.linalg.norm(o1.xyz - pos_gt[t]))
                    step_onset_series["M2_err"][tr, t] = float(np.linalg.norm(o2.xyz - pos_gt[t]))
                    step_onset_series["M2_p_spread"][tr, t] = float(o2.p_spreading)
                    if t >= 10 and detected_onset is None and o2.is_spreading:
                        detected_onset = t - 10

            if sc == "step_onset" and detected_onset is not None:
                onset_delays.append(float(detected_onset))

        sc_out: Dict[str, Any] = {}
        for m_name in ("M0_AnisoInfo", "M1_SingleCV", "M2_IMM_2Mode"):
            d = stats[m_name]
            sc_out[m_name] = {
                "mae_m": float(np.mean(d["err"])),
                "p95_m": float(np.percentile(d["err"], 95.0)),
                "nll_3d": float(np.mean(d["nll"])),
                "cov95_pct": float(100.0 * np.mean(d["cov95"])),
                "vel_mae_mps": float(np.mean(d["vel_err"])) if d["vel_err"] else None,
                "onset_delay_frames": (
                    float(np.mean(onset_delays))
                    if (sc == "step_onset" and m_name == "M2_IMM_2Mode" and onset_delays)
                    else None
                ),
                "onset_detect_rate_pct": (
                    float(100.0 * len(onset_delays) / n_trials)
                    if (sc == "step_onset" and m_name == "M2_IMM_2Mode")
                    else None
                ),
                "false_spread_rate_pct": float(100.0 * np.mean(d["is_spr"])) if is_stat else None,
            }
        out[sc] = sc_out

    series_summary = {
        "frames": list(range(n_frames)),
        "onset_frame": 10,
        "M0_mae_per_frame": np.mean(step_onset_series["M0_err"], axis=0).tolist(),
        "M1_mae_per_frame": np.mean(step_onset_series["M1_err"], axis=0).tolist(),
        "M2_mae_per_frame": np.mean(step_onset_series["M2_err"], axis=0).tolist(),
        "M2_p_spreading_per_frame": np.mean(step_onset_series["M2_p_spread"], axis=0).tolist(),
        "M2_p_spreading_p25": np.percentile(step_onset_series["M2_p_spread"], 25.0, axis=0).tolist(),
        "M2_p_spreading_p75": np.percentile(step_onset_series["M2_p_spread"], 75.0, axis=0).tolist(),
    }
    return out, series_summary


def _run_crossing_eval(temporal_3d_mode: str, enable_3d_mahal: bool) -> Dict[str, Any]:
    """
    2 moving fires crossing cleanly in 2D image space while separated in 3D depth/velocity.
    Near fire:  Z = 5.5 m, moves left->right (dx=+0.18 m/frame).
    Far fire:   Z = 10.5 m, moves right->left (dx=-0.34 m/frame).
    A 1-frame detection dropout right at the 2D crossing stresses 2D-only vs P10+P12 IMM prediction.
    """
    W, H = 640, 640
    fx = fy = 500.0
    cx, cy = 320.0, 320.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    height_m = 2.8
    n_cam = floor_normal_from_tilt(20.0, 0.0)

    def _project_fire(x_cam: float, z_cam: float, flame_h_m: float = 0.8) -> Layer1Detection:
        # Place base on floor: n_cam . [x, y, z] = -height_m
        y_base = (-height_m - n_cam[0] * x_cam - n_cam[2] * z_cam) / n_cam[1]
        u = fx * (x_cam / z_cam) + cx
        v = fy * (y_base / z_cam) + cy
        bh = max(14.0, fy * flame_h_m / z_cam)
        bw = max(10.0, 0.65 * bh)
        return Layer1Detection(
            box_xyxy=[u - bw / 2.0, v - bh, u + bw / 2.0, v],
            conf=0.90,
            kx=float(u),
            ky=float(v),
        )

    cfg = Layer4Config(
        min_hits=2,
        provisional_conf=0.50,
        enable_static_filter=False,
        fps=2.0,
        temporal_3d_mode=temporal_3d_mode,
        enable_3d_mahal_matching=enable_3d_mahal,
        max_miss=6,
        jump_gate_m=1.5,
    )
    engine = Layer4TemporalEngine(
        cfg=cfg,
        default_K=K,
        default_height_m=height_m,
        default_n_cam=n_cam,
    )

    n_frames = 25
    cross_t = 12
    prev_assigned: Dict[str, int] = {}
    id_switches = 0
    id_history: Dict[str, List[Optional[int]]] = {"near": [], "far": []}

    for t in range(n_frames):
        # 1-frame occlusion/swap ambiguity right at crossing frame
        if t == cross_t:
            engine.step([], image_size=(W, H), K=K, n_cam=n_cam, height_m=height_m)
            id_history["near"].append(None)
            id_history["far"].append(None)
            continue

        x_near = (t - cross_t) * 0.22
        z_near = 5.5
        x_far = -(t - cross_t) * 0.42
        z_far = 10.5

        d_near = _project_fire(x_near, z_near)
        d_far = _project_fire(x_far, z_far)
        # Swap input order after crossing to make sure Hungarian isn't aided by list ordering
        dets = [d_near, d_far] if t < cross_t else [d_far, d_near]
        gt_kpts = {
            "near": (d_near.kx, d_near.ky),
            "far": (d_far.kx, d_far.ky),
        }

        outputs = engine.step(dets, image_size=(W, H), K=K, n_cam=n_cam, height_m=height_m)
        active = [o for o in outputs if o.route in ("confirmed", "provisional") and o.detection is not None]
        for label, (gx, gy) in gt_kpts.items():
            best_tid = None
            best_dist = 1e9
            for o in active:
                dist = math.hypot(o.detection.kx - gx, o.detection.ky - gy)
                if dist < best_dist:
                    best_dist = dist
                    best_tid = o.track_id
            if best_dist < 8.0 and best_tid is not None:
                if label in prev_assigned and prev_assigned[label] != best_tid:
                    id_switches += 1
                prev_assigned[label] = best_tid
                id_history[label].append(best_tid)
            else:
                id_history[label].append(None)

    return {
        "temporal_3d_mode": temporal_3d_mode,
        "enable_3d_mahal_matching": enable_3d_mahal,
        "n_frames": n_frames,
        "id_switches": int(id_switches),
        "unique_ids_near": sorted({x for x in id_history["near"] if x is not None}),
        "unique_ids_far": sorted({x for x in id_history["far"] if x is not None}),
    }


def run_exp_c_latency_and_crossing() -> Dict[str, Any]:
    print("[Exp C] Measuring IMM CPU latency (N=2000) & multi-fire crossing...")
    n_cam = floor_normal_from_tilt(20.0, 0.0)
    rng = np.random.default_rng(7)
    R_meas = _realistic_aniso_cov(np.array([0.0, 0.0, 8.0]), n_cam)
    imm = AnisotropicIMM3DFilter(AnisotropicIMMConfig())
    # Warmup
    for i in range(50):
        imm.update(np.array([0.02 * i, 0.0, 8.0]), R_meas, n_cam, dt_sec=0.5)

    n_calls = 2000
    lat_us = np.empty(n_calls, dtype=np.float64)
    z_seq = np.array([0.1, -0.05, 8.0]) + rng.normal(0.0, 0.05, size=(n_calls, 3))
    for i in range(n_calls):
        t0 = time.perf_counter_ns()
        imm.update(z_seq[i], R_meas, n_cam, dt_sec=0.5)
        lat_us[i] = (time.perf_counter_ns() - t0) / 1000.0

    cross_base = _run_crossing_eval(temporal_3d_mode="anisotropic_info", enable_3d_mahal=False)
    cross_p12 = _run_crossing_eval(temporal_3d_mode="imm_2mode", enable_3d_mahal=True)
    return {
        "n_latency_calls": n_calls,
        "imm_update_us_per_step": {
            "median": float(np.median(lat_us)),
            "p95": float(np.percentile(lat_us, 95.0)),
            "mean": float(np.mean(lat_us)),
        },
        "crossing_baseline_2d_static": cross_base,
        "crossing_p10_p12_imm": cross_p12,
    }


def make_figure(result: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4), dpi=300)
    fig.subplots_adjust(left=0.052, right=0.955, bottom=0.19, top=0.83, wspace=0.30)

    c_m0 = "#7f8c8d"  # AnisoInfo (gray)
    c_m1 = "#E69F00"  # Single-CV (amber)
    c_m2 = "#0072B2"  # P12 2-Mode IMM (blue)
    c_prob = "#D55E00"  # p_spreading curve (vermilion)

    # Panel A: 3D MAE across all 7 scenarios
    ax = axes[0]
    scenarios = [
        ("clean_stat", "Clean\nStat"),
        ("smoke_stat", "Smoke\nStat"),
        ("cv_0.25", "CV\n0.25"),
        ("cv_0.50", "CV\n0.50"),
        ("cv_1.00", "CV\n1.00"),
        ("step_onset", "Step\nOnset"),
        ("curved_spread", "Curved\nSpread"),
    ]
    eb = result["exp_b_scenarios"]
    x = np.arange(len(scenarios))
    w = 0.26
    m0_vals = [eb[k]["M0_AnisoInfo"]["mae_m"] for k, _ in scenarios]
    m1_vals = [eb[k]["M1_SingleCV"]["mae_m"] for k, _ in scenarios]
    m2_vals = [eb[k]["M2_IMM_2Mode"]["mae_m"] for k, _ in scenarios]

    ax.bar(x - w, m0_vals, w, color=c_m0, label="M0 AnisoInfo")
    ax.bar(x, m1_vals, w, color=c_m1, label="M1 Single-CV")
    ax.bar(x + w, m2_vals, w, color=c_m2, label="M2 P12 IMM-2Mode")
    ax.set_xticks(x, [lbl for _, lbl in scenarios], fontsize=7.6)
    ax.set_ylabel("3D Position MAE (m)")
    ax.set_ylim(0, max(max(m0_vals), max(m1_vals), max(m2_vals)) * 1.18)
    ax.set_title("(A) 3D MAE Across 7 Stress Scenarios", fontsize=10.5, pad=10)
    ax.legend(loc="upper left", frameon=False, fontsize=7.6)

    # Panel B: step_onset time-series profile + dual-axis p_spreading
    ax = axes[1]
    ser = result["exp_b_step_onset_series"]
    frames = np.asarray(ser["frames"], dtype=np.int32)
    ax.axvline(ser["onset_frame"], color="#333", ls="--", lw=1.0, alpha=0.75)
    l0, = ax.plot(frames, ser["M0_mae_per_frame"], color=c_m0, lw=1.8, label="M0 AnisoInfo")
    l1, = ax.plot(frames, ser["M1_mae_per_frame"], color=c_m1, lw=1.8, ls="-.", label="M1 Single-CV")
    l2, = ax.plot(frames, ser["M2_mae_per_frame"], color=c_m2, lw=2.2, label="M2 P12 IMM")
    ax.set_xlabel("Frame (dt = 0.5 s)")
    ax.set_ylabel("Instantaneous 3D Error (m)")
    ymax_b = max(max(ser["M0_mae_per_frame"]), max(ser["M1_mae_per_frame"]), max(ser["M2_mae_per_frame"])) * 1.15
    ax.set_ylim(0, ymax_b)
    ax.text(ser["onset_frame"] + 0.4, ymax_b * 0.90, "Onset\n(0.50 m/s)", fontsize=7.0, color="#333")

    ax2 = ax.twinx()
    p_mean = np.asarray(ser["M2_p_spreading_per_frame"], dtype=np.float64)
    p25 = np.asarray(ser["M2_p_spreading_p25"], dtype=np.float64)
    p75 = np.asarray(ser["M2_p_spreading_p75"], dtype=np.float64)
    l3, = ax2.plot(frames, p_mean, color=c_prob, lw=1.7, ls=":", label="p_spreading (IMM)")
    ax2.fill_between(frames, p25, p75, color=c_prob, alpha=0.14)
    ax2.set_ylabel("IMM P(spreading)", color=c_prob)
    ax2.tick_params(axis="y", labelcolor=c_prob, labelsize=8)
    ax2.set_ylim(-0.02, 1.08)
    ax2.spines["top"].set_visible(False)

    ax.set_title("(B) Step Onset (10f Stat → 0.50 m/s)", fontsize=10.5, pad=10)
    lines = [l0, l1, l2, l3]
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left", frameon=True, facecolor="white", edgecolor="#eee", fontsize=7.0)

    # Panel C: Real v3/test (N=91) Clean & Smoke Blur summary
    ax = axes[2]
    ea = result["exp_a_v3_test"]
    conds = [("clean", "Clean"), ("smoke_frame2", "Smoke Blur\n(f_pos=2)")]
    xc = np.arange(len(conds))
    wc = 0.25
    bars = []
    for idx, (m_key, m_lbl, col) in enumerate([
        ("M0_AnisoInfo", "M0 AnisoInfo", c_m0),
        ("M1_SingleCV", "M1 Single-CV", c_m1),
        ("M2_IMM_2Mode", "M2 P12 IMM", c_m2),
    ]):
        vals = [ea[ck][m_key]["all"]["mae_m"] for ck, _ in conds]
        covs = [ea[ck][m_key]["all"]["cov95_pct"] for ck, _ in conds]
        b = ax.bar(xc + (idx - 1) * wc, vals, wc, color=col, label=m_lbl)
        for bar, v, cv in zip(b, vals, covs):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.015,
                f"{v:.3f}\n({cv:.0f}%)",
                ha="center",
                va="bottom",
                fontsize=6.5,
            )
        bars.append(b)
    ax.set_xticks(xc, [lbl for _, lbl in conds], fontsize=8.4)
    ax.set_ylabel("3D All MAE (m)  [Label: (cov95)]")
    ymax_c = max(
        ea[ck][mk]["all"]["mae_m"]
        for ck, _ in conds
        for mk in ("M0_AnisoInfo", "M1_SingleCV", "M2_IMM_2Mode")
    ) * 1.32
    ax.set_ylim(0, ymax_c)
    ax.set_title("(C) Real v3/test (N=91) Stationary", fontsize=10.5, pad=10)
    ax.legend(loc="upper left", frameon=False, fontsize=7.5)

    for a in axes:
        a.spines["top"].set_visible(False)
        if a is not axes[1]:
            a.spines["right"].set_visible(False)
        a.grid(axis="y", ls="--", alpha=0.25)
        a.tick_params(labelsize=8)

    lat = result["exp_c_latency_and_crossing"]["imm_update_us_per_step"]
    sw_p12 = result["exp_c_latency_and_crossing"]["crossing_p10_p12_imm"]["id_switches"]
    fig.suptitle(
        f"Priority-12 (8A): 2-Mode Anisotropic IMM  |  Latency {lat['median']:.1f} µs/step (p95 {lat['p95']:.1f} µs)  |  Crossing ID switches: {sw_p12}",
        fontsize=11.4,
        y=0.95,
    )
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    exp_a = run_exp_a_v3_test()
    exp_b, step_series = run_exp_b_scenarios(n_trials=40, n_frames=30, dt=0.5)
    exp_c = run_exp_c_latency_and_crossing()

    result = {
        "benchmark": "priority12_imm_2mode",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "exp_a_v3_test": _r(exp_a, 4),
        "exp_b_scenarios": _r(exp_b, 4),
        "exp_b_step_onset_series": _r(step_series, 4),
        "exp_c_latency_and_crossing": _r(exp_c, 4),
    }

    OUT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")
    make_figure(result)
    print(f"Saved JSON: {OUT_JSON}")
    print(f"Saved PNG : {OUT_PNG}")
    print(f"Done in {result['elapsed_s']:.2f}s")


if __name__ == "__main__":
    main()

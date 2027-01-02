"""
Unified 4-Layer 1-Camera CCTV 3D Fire Localization Pipeline:
  Layer 1: FireBase-YOLO26n-Pose V6-KD (ONNX Runtime, FP32 or INT8, zero PyTorch needed)
  Layer 2: Fixed CCTV Calibration Profile (K, height_m, pitch_deg, roll_deg / R, C)
  Layer 3: Ground-Plane Ray-Casting + Pure-NumPy Direct Lifting Head (<0.05 ms)
  Layer 4: Multi-Target Temporal Tracker + Anti-Static-FP Flicker Gate + 3D Stabilizer (<1 ms)
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from cctv_geometry_3d import (
    CCTVDirectLiftingHead,
    DEFAULT_LIFTING_HETERO_2S_WEIGHTS,
    DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS,
    DEFAULT_LIFTING_WEIGHTS,
    calibrate_from_two_floor_points,
    floor_normal_from_tilt,
)
from conformal_3d_ellipsoid import (
    DEFAULT_CONFORMAL_CALIBRATOR_PATH,
    DEFAULT_CONFORMAL_FULLSTACK_PATH,
    DEFAULT_CONFORMAL_V2_PATH,
    MondrianConformal3DCalibrator,
)
from dsnt_uncertainty import DEFAULT_DSNT_ONNX, DEFAULT_DSNT_PW_ONNX, DSNTUncertaintyEstimator
from dynamic_hbg_updater import DynamicHbgUpdater
from pfire_bridge import DEFAULT_PFIRE_CORRECTOR_PATH, DualBranchFireSemantics, PFireAdaptiveCorrector
from stage2_roi_verifier import (
    DEFAULT_STAGE2_VERIFIER_ONNX,
    Stage2ContextROIVerifier,
    Stage2VerifierConfig,
)
from static_bg_foreground_gate import (
    ForegroundGateConfig,
    StaticBackgroundForegroundGate,
)
from static_elevation_prior import StaticRoomElevationPrior
from temporal_layer4 import (
    Layer1Detection,
    Layer4Config,
    Layer4TemporalEngine,
    Layer4TrackOutput,
    TrackState,
    bbox_iou as _box_iou,
)


@dataclass
class CameraCalibrationProfile:
    """Layer 2 fixed CCTV camera parameters."""
    K: np.ndarray
    height_m: float
    pitch_deg: float = 20.0
    roll_deg: float = 0.0
    n_cam: Optional[np.ndarray] = None
    R_world_to_camera: Optional[np.ndarray] = None
    camera_position: Optional[np.ndarray] = None
    dist_coeffs: Optional[np.ndarray] = None
    calib_cov: Optional[np.ndarray] = None
    sigma_f_rel: float = 0.0

    def floor_normal(self) -> np.ndarray:
        if self.n_cam is not None:
            n = np.asarray(self.n_cam, dtype=np.float64)
            return n / np.linalg.norm(n)
        if self.R_world_to_camera is not None:
            n = np.asarray(self.R_world_to_camera, dtype=np.float64)[:, 2]
            return n / np.linalg.norm(n)
        return floor_normal_from_tilt(self.pitch_deg, self.roll_deg)

    @classmethod
    def from_fov(
        cls,
        width: int,
        height: int,
        hfov_deg: float,
        height_m: float,
        pitch_deg: float,
        roll_deg: float = 0.0,
        dist_coeffs: Optional[Sequence[float]] = None,
        calib_cov: Optional[np.ndarray] = None,
    ) -> "CameraCalibrationProfile":
        fx = (width / 2.0) / np.tan(np.deg2rad(hfov_deg / 2.0))
        K = np.array([[fx, 0.0, width / 2.0], [0.0, fx, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1) if dist_coeffs is not None else None
        ccov = np.asarray(calib_cov, dtype=np.float64).reshape(3, 3) if calib_cov is not None else None
        return cls(K=K, height_m=height_m, pitch_deg=pitch_deg, roll_deg=roll_deg, dist_coeffs=dist, calib_cov=ccov)

    @classmethod
    def from_two_floor_points(
        cls,
        width: int,
        height: int,
        height_m: float,
        uv1: Sequence[float],
        uv2: Sequence[float],
        dist1_m: float,
        dist2_m: float,
        pair_dist_m: Optional[float] = None,
        hfov_deg: float = 65.0,
        K_prior: Optional[np.ndarray] = None,
        slant_dist: bool = False,
        solve_focal: bool = False,
        dist_coeffs: Optional[Sequence[float]] = None,
        sigma_tape_m: float = 0.03,
        sigma_height_m: float = 0.03,
    ) -> "CameraCalibrationProfile":
        """Zero-chessboard 2-Point Field Calibration constructor for fixed CCTV cameras."""
        if K_prior is not None:
            K_init = np.asarray(K_prior, dtype=np.float64)
        else:
            fx = (width / 2.0) / np.tan(np.deg2rad(hfov_deg / 2.0))
            K_init = np.array([[fx, 0.0, width / 2.0], [0.0, fx, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        n_cam, K_out, pitch_deg, roll_deg, _, calib_cov = calibrate_from_two_floor_points(
            uv1=uv1,
            uv2=uv2,
            K=K_init,
            height_m=height_m,
            dist1_m=dist1_m,
            dist2_m=dist2_m,
            pair_dist_m=pair_dist_m,
            slant_dist=slant_dist,
            solve_focal=solve_focal,
            dist_coeffs=dist_coeffs,
            return_cov=True,
            sigma_tape_m=sigma_tape_m,
            sigma_height_m=sigma_height_m,
        )
        dist = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1) if dist_coeffs is not None else None
        return cls(
            K=K_out,
            height_m=float(height_m),
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            n_cam=n_cam,
            dist_coeffs=dist,
            calib_cov=calib_cov,
        )

    @classmethod
    def from_geocalib(
        cls,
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
        geocalib_model: Optional[object] = None,
    ) -> "CameraCalibrationProfile":
        """Zero-target 1-shot camera self-calibration via GeoCalib (Mode A tape or Mode B auto-h_cam)."""
        from geocalib_zero_target import calibrate_from_geocalib

        res = calibrate_from_geocalib(
            img_bgr,
            height_m=height_m,
            camera_model=camera_model,
            weights=weights,
            device=device,
            fx_prior=fx_prior,
            sigma_height_m=sigma_height_m,
            moge_prior_pts=moge_prior_pts,
            moge_prior_nrm=moge_prior_nrm,
            moge_prior_mask=moge_prior_mask,
            metric_depth_m=metric_depth_m,
            geocalib_model=geocalib_model,
        )
        dist_arr = np.asarray(res["dist"], dtype=np.float64).reshape(-1)
        dist_out = dist_arr if float(np.linalg.norm(dist_arr)) > 1e-12 else None
        return cls(
            K=np.asarray(res["K"], dtype=np.float64),
            height_m=float(res["height_m"]),
            pitch_deg=float(res["pitch_deg"]),
            roll_deg=float(res["roll_deg"]),
            n_cam=np.asarray(res["n_cam"], dtype=np.float64),
            dist_coeffs=dist_out,
            calib_cov=np.asarray(res["calib_cov"], dtype=np.float64).reshape(3, 3),
            sigma_f_rel=float(res.get("sigma_f_rel", 0.0)),
        )

    @classmethod
    def from_json(cls, path: Path | str) -> "CameraCalibrationProfile":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        raw_dist = d.get("dist_coeffs", d.get("dist"))
        return cls(
            K=np.asarray(d["K"], dtype=np.float64),
            height_m=float(d["height_m"]),
            pitch_deg=float(d.get("pitch_deg", 20.0)),
            roll_deg=float(d.get("roll_deg", 0.0)),
            n_cam=np.asarray(d["n_cam"], dtype=np.float64) if d.get("n_cam") is not None else None,
            R_world_to_camera=np.asarray(d["R_world_to_camera"], dtype=np.float64) if d.get("R_world_to_camera") is not None else None,
            camera_position=np.asarray(d["camera_position"], dtype=np.float64) if d.get("camera_position") is not None else None,
            dist_coeffs=np.asarray(raw_dist, dtype=np.float64).reshape(-1) if raw_dist is not None else None,
            calib_cov=np.asarray(d["calib_cov"], dtype=np.float64).reshape(3, 3) if d.get("calib_cov") is not None else None,
        )


def _letterbox(img_bgr: np.ndarray, new_shape: int = 768) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    H, W = img_bgr.shape[:2]
    r = min(new_shape / H, new_shape / W)
    nw, nh = int(round(W * r)), int(round(H * r))
    dw, dh = (new_shape - nw) / 2.0, (new_shape - nh) / 2.0
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
    return chw, r, (float(left), float(top))


def _floor_ray_sensitivity(
    K: np.ndarray, height_m: float, n_cam: np.ndarray, u: float, v: float
) -> Tuple[float, float]:
    """Return (sensitivity_m_per_px, denom) for floor-plane ray intersection at pixel (u, v)."""
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    ray = np.array([(float(u) - cx) / fx, (float(v) - cy) / fy, 1.0], dtype=np.float64)
    denom = float(np.dot(n_cam, ray))
    h = float(height_m)
    if denom >= -0.05 or h <= 0.1:
        return float("inf"), denom
    z = -h / denom
    dray_du = np.array([1.0 / fx, 0.0, 0.0], dtype=np.float64)
    dray_dv = np.array([0.0, 1.0 / fy, 0.0], dtype=np.float64)
    dz_du = (h / (denom * denom)) * float(np.dot(n_cam, dray_du))
    dz_dv = (h / (denom * denom)) * float(np.dot(n_cam, dray_dv))
    dP_du = dz_du * ray + z * dray_du
    dP_dv = dz_dv * ray + z * dray_dv
    sens = float(np.sqrt(np.dot(dP_du, dP_du) + np.dot(dP_dv, dP_dv)))
    return sens, denom


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45) -> List[int]:
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / (area_i + area_r - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return keep


@dataclass
class AdaptiveLayer1Config:
    """
    3-Tier Motion-Gated & Resolution-Adaptive Layer 1 Compute Cascade (A2 v2):
      - Tier 0 (~0.45 ms): 160x90 frame-diff motion + DYNAMIC flickering warm-flame cue +
                           flashover brightness-spike direct-to-Tier-2 trigger + periodic heartbeat.
      - Tier 1 (~100-185 ms): 384x384 or 512x512 M3_StemAndHeadFP32 fast full-frame scanner.
      - Tier 2 (~280-360 ms): 768x768 M3_StemAndHeadFP32 high-precision verification & FlameFoot,
                              with escalation hysteresis cooldown to preserve min_hits=2 continuity.
    """
    enabled: bool = True
    downscale_wh: Tuple[int, int] = (160, 90)
    motion_pixel_diff_thr: float = 18.0
    motion_area_ratio_thr: float = 0.004
    warm_cue_area_thr: float = 0.0010
    warm_diff_thr: float = 10.0           # Require warm pixels to actually change/flicker (ignores static yellow lamps!)
    flashover_white_thr: float = 0.004    # Sudden white-clipped pixel burst -> direct Tier 2 escalation
    heartbeat_interval: int = 5
    fast_conf_thr: float = 0.15           # Sensitive Tier-1 trigger to catch small distant flames (e.g. fire4)
    escalate_cooldown_frames: int = 2     # Keep Tier 2 warm for N frames after a Tier-1 candidate hit
    enable_small_roi_zoom: bool = False
    small_box_px: float = 72.0
    sens_trigger_m_per_px: Optional[float] = None
    # Tier-2 Tracking-by-ROI acceleration (runs fast_sess 384px on 2.4x track crops)
    enable_track_roi: bool = False
    roi_expand_scale: float = 2.4
    roi_min_side_px: int = 320
    roi_max_side_ratio: float = 0.78
    roi_max_tracks: int = 2
    roi_fullframe_interval: int = 8
    roi_check_outside_cue: bool = True
    # Tier-2 Track-ROI bottleneck fixes
    roi_allow_miss_frames: int = 0
    roi_track_conf: Optional[float] = None
    roi_outside_min_cc_px: int = 18        # Connected-component min area on 160x90 mask; <=1 falls back to legacy mean
    roi_outside_warm_diff_thr: float = 20.0
    roi_outside_min_r: int = 185           # Reject pale ceiling/wall fire-glow reflections (R-B=36..49, R-G=4..14)
    roi_outside_min_rb: int = 55
    roi_outside_min_rg: int = 15
    # Tier-2.5 Ultra-Fast DSNT Inter-Frame Tracking (zero YOLO calls)
    enable_dsnt_track: bool = False
    dsnt_track_min_hits: int = 3
    dsnt_track_max_streak: int = 5
    dsnt_track_max_tracks: int = 2
    dsnt_track_max_entropy: float = 0.72
    dsnt_track_max_sigma_ratio: float = 0.35
    dsnt_track_max_shift_ratio: float = 0.45
    dsnt_track_min_peak: float = 0.04
    dsnt_extinguish_min_frac: float = 0.015
    # Edge CPU scheduling optimizations (opt-in; legacy defaults preserve Tests 15/24/28/30)
    outside_cue_via_tier1: bool = False    # Run 384px full-frame sweep before escalating outside-ROI cue to 768px
    flashover_to_tier1: bool = False       # Route flashover_direct through 384px Tier-1 instead of direct 768px
    nonwarm_motion_subsample: int = 1      # 1 = legacy (every frame); >1 = check cool RGB motion 1/N frames
    # Phase Q4: Warm-Hotspot ROI-Zoom Recall & Track-ROI Candidate Confirmation (opt-in)
    enable_warm_roi_zoom: bool = False     # When Tier-1 misses despite warm/flicker cue, zoom 384px on top hotspot
    warm_roi_size_px: int = 480            # Crop side in full-frame px (resized to fast_imgsz=384px)
    warm_roi_min_cc_px: int = 2            # Min connected-component area on 160x90 dynamic warm mask
    warm_roi_conf_thr: Optional[float] = None  # Detection conf inside warm ROI crop (None -> thr)
    tier1_confirm_via_roi: bool = False    # Confirm small Tier-1 candidates via 384px ROI crop instead of 768px
    roi_include_candidates: bool = False   # Allow CANDIDATE tracks to confirm via tier2_track_roi (384px crop)
    # Phase A2: Layer-2 -> Layer-1 perspective scale map + 320x180->2x2 MaxPool + Warm-Collar White + Itti CS Tier-0
    enable_perspective_tier0: bool = False
    tier0_maxpool_diff_thr: int = 22
    tier0_itti_cs_thr: float = 30.0
    tier0_sal_peak_thr: float = 2500.0
    tier0_persp_ref_scale_px_m: float = 500.0
    tier0_persp_max_boost: float = 4.0
    warm_roi_min_side_px: int = 384
    warm_roi_max_side_px: int = 512

    @classmethod
    def fast_edge_cpu(cls) -> "AdaptiveLayer1Config":
        """Production-validated real-time CPU preset (18-25+ FPS active, 25-45+ FPS idle)."""
        return cls(
            enabled=True,
            heartbeat_interval=12,
            enable_track_roi=True,
            roi_allow_miss_frames=1,
            roi_track_conf=0.30,
            enable_dsnt_track=True,
            dsnt_track_max_streak=10,
            outside_cue_via_tier1=True,
            flashover_to_tier1=True,
            nonwarm_motion_subsample=2,
        )

    @classmethod
    def edge_q4(cls) -> "AdaptiveLayer1Config":
        """Phase Q4 edge CPU preset: Warm-Hotspot ROI-Zoom + Candidate Track-ROI + DSNT."""
        return cls(
            enabled=True,
            warm_cue_area_thr=0.0004,
            heartbeat_interval=12,
            escalate_cooldown_frames=1,
            enable_track_roi=True,
            roi_allow_miss_frames=1,
            roi_track_conf=0.30,
            roi_fullframe_interval=16,
            roi_include_candidates=True,
            enable_dsnt_track=True,
            dsnt_track_max_streak=12,
            outside_cue_via_tier1=True,
            flashover_to_tier1=True,
            nonwarm_motion_subsample=2,
            enable_warm_roi_zoom=True,
            warm_roi_size_px=480,
            tier1_confirm_via_roi=True,
            enable_perspective_tier0=True,
        )


class MotionGatedLayer1Gate:
    """Ultra-lightweight (~0.45 ms CPU) Tier-0 idle-frame suppressor with dynamic warm-flicker & flashover cues."""

    def __init__(self, cfg: AdaptiveLayer1Config, camera: Optional[CameraCalibrationProfile] = None):
        self.cfg = cfg
        self.camera: Optional[CameraCalibrationProfile] = camera
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_gray_hi: Optional[np.ndarray] = None
        self.last_sal_map: Optional[np.ndarray] = None
        self._persp_cache: Optional[
            Tuple[Tuple[int, int, int, int, int, float, float], Optional[CameraCalibrationProfile], np.ndarray, np.ndarray]
        ] = None
        self.frame_count: int = 0
        self.cooldown_left: int = 0
        self.last_small: Optional[np.ndarray] = None
        self.last_gray: Optional[np.ndarray] = None
        self.last_diff: Optional[np.ndarray] = None
        self.last_motion_mask: Optional[np.ndarray] = None
        self.last_outside_cue: bool = False
        self._cool_motion_count: int = 0
        self._outside_cue_cache: dict = {}
        self._k3_uint8 = np.ones((3, 3), dtype=np.uint8)
        self.stats = {
            "total_frames": 0,
            "tier0_skip": 0,
            "tier1_fast_only": 0,
            "tier2_highres": 0,
            "tier2_roi_zoom": 0,
            "tier2_warm_roi_zoom": 0,
            "tier2_track_roi": 0,
            "tier25_dsnt": 0,
            "reasons": {},
        }

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_gray_hi = None
        self.last_sal_map = None
        self._persp_cache = None
        self.frame_count = 0
        self.cooldown_left = 0
        self.last_small = None
        self.last_gray = None
        self.last_diff = None
        self.last_motion_mask = None
        self.last_outside_cue = False
        self._cool_motion_count = 0
        self._outside_cue_cache.clear()
        self.stats = {
            "total_frames": 0,
            "tier0_skip": 0,
            "tier1_fast_only": 0,
            "tier2_highres": 0,
            "tier2_roi_zoom": 0,
            "tier2_warm_roi_zoom": 0,
            "tier2_track_roi": 0,
            "tier25_dsnt": 0,
            "reasons": {},
        }

    def _get_perspective_maps(
        self,
        fw: int,
        fh: int,
        sw: int,
        sh: int,
        camera: Optional[CameraCalibrationProfile] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return cached (s_up_px_per_m, p_weight) on (sh, sw) grid from Layer-2 floor-plane geometry."""
        cam = camera if camera is not None else self.camera
        ref_s = float(self.cfg.tier0_persp_ref_scale_px_m)
        max_boost = float(self.cfg.tier0_persp_max_boost)
        key = (int(fw), int(fh), int(sw), int(sh), id(cam), ref_s, max_boost)
        cache = self._persp_cache
        if cache is not None and cache[0] == key and cache[1] is cam:
            return cache[2], cache[3]

        if cam is None:
            s_up = np.full((sh, sw), ref_s, dtype=np.float32)
            p_weight = np.ones((sh, sw), dtype=np.float32)
        else:
            K = np.asarray(cam.K, dtype=np.float64)
            fx, fy = max(1e-6, float(K[0, 0])), max(1e-6, float(K[1, 1]))
            cx, cy = float(K[0, 2]), float(K[1, 2])
            n_cam = cam.floor_normal()
            h_m = max(0.1, float(cam.height_m))
            us = (np.arange(sw, dtype=np.float64) + 0.5) * (float(fw) / float(max(1, sw)))
            vs = (np.arange(sh, dtype=np.float64) + 0.5) * (float(fh) / float(max(1, sh)))
            rx = (us - cx) / fx
            ry = (vs - cy) / fy
            denom = n_cam[0] * rx[None, :] + n_cam[1] * ry[:, None] + n_cam[2]
            below_horizon = denom < 0.05
            z_flr = -h_m / np.minimum(denom, -0.05)
            s_up = (fy / np.maximum(z_flr, 0.3)).astype(np.float32)
            p_weight = np.where(
                below_horizon,
                np.clip((ref_s / np.maximum(s_up, 80.0)) ** 1.5, 0.5, max_boost),
                0.0,
            ).astype(np.float32)

        self._persp_cache = (key, cam, s_up, p_weight)
        return s_up, p_weight

    def _bump_reason(self, reason: str) -> None:
        self.stats["reasons"][reason] = self.stats["reasons"].get(reason, 0) + 1

    def check(
        self,
        img_bgr: np.ndarray,
        has_active_track: bool = False,
        camera: Optional[CameraCalibrationProfile] = None,
    ) -> Tuple[bool, str]:
        self.frame_count += 1
        self.stats["total_frames"] += 1
        self.last_outside_cue = False
        self.last_sal_map = None
        self._outside_cue_cache.clear()
        fh, fw = img_bgr.shape[:2]
        w, h = self.cfg.downscale_wh
        use_persp = bool(self.cfg.enable_perspective_tier0)
        if use_persp:
            hi = cv2.resize(img_bgr, (2 * w, 2 * h), interpolation=cv2.INTER_NEAREST)
            small = hi[::2, ::2]
            gray_hi = cv2.cvtColor(hi, cv2.COLOR_BGR2GRAY)
            gray = gray_hi[::2, ::2]
            prev = self._prev_gray_hi
            self._prev_gray_hi = gray_hi
            self._prev_gray = gray
            self.last_small = small
            self.last_gray = gray
            if prev is not None and prev.shape == gray_hi.shape:
                diff_hi = cv2.absdiff(gray_hi, prev)
                diff = diff_hi[::2, ::2]
                self.last_diff = diff
                self.last_motion_mask = (diff >= self.cfg.motion_pixel_diff_thr).astype(np.uint8) * 255
            else:
                diff_hi = None
                diff = None
                self.last_diff = None
                self.last_motion_mask = None
        else:
            hi = None
            gray_hi = None
            diff_hi = None
            small = cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_NEAREST)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            prev = self._prev_gray
            self._prev_gray = gray
            self.last_small = small
            self.last_gray = gray
            if prev is not None:
                diff = cv2.absdiff(gray, prev)
                self.last_diff = diff
                self.last_motion_mask = (diff >= self.cfg.motion_pixel_diff_thr).astype(np.uint8) * 255
            else:
                diff = None
                self.last_diff = None
                self.last_motion_mask = None

        if has_active_track:
            self._bump_reason("active_track")
            return True, "active_track"
        if prev is None or diff is None:
            self._bump_reason("first_frame")
            return True, "first_frame"
        if self.cooldown_left > 0:
            self.cooldown_left -= 1
            self._bump_reason("cooldown_tier2")
            return True, "cooldown_tier2"

        # 1) Sudden flashover / white-clipped brightness burst -> escalate directly to Tier 2!
        white_burst = float(((gray >= 242) & (diff >= 25)).mean())
        if white_burst >= self.cfg.flashover_white_thr:
            self._bump_reason("flashover_direct")
            return True, "flashover_direct"

        if self.cfg.heartbeat_interval > 0 and (self.frame_count % self.cfg.heartbeat_interval == 0):
            self._bump_reason("heartbeat")
            return True, "heartbeat"

        # 2) Motion & dynamic warm-luminous flame cues (IR-safe; ignores static lamps!)
        motion_ratio = float((diff >= self.cfg.motion_pixel_diff_thr).mean())
        b_ch = small[..., 0].astype(np.int16)
        g_ch = small[..., 1].astype(np.int16)
        r_ch = small[..., 2].astype(np.int16)
        chroma = float(np.mean(np.abs(r_ch - g_ch) + np.abs(g_ch - b_ch)))
        is_ir = chroma < 8.0
        if is_ir:
            warm_dynamic = (gray >= 205.0) & (diff >= self.cfg.warm_diff_thr)
        else:
            warm_dynamic = (r_ch >= 185) & ((r_ch - b_ch) >= 40) & (r_ch >= (g_ch - 10)) & (diff >= self.cfg.warm_diff_thr)
        warm_ratio = float(warm_dynamic.mean())

        sal_hit = False
        if use_persp and hi is not None and gray_hi is not None and diff_hi is not None:
            dthr = max(1, int(self.cfg.tier0_maxpool_diff_thr))
            if is_ir:
                warm_pix_hi = gray_hi >= 210
            else:
                b_hi = hi[..., 0].astype(np.int16)
                g_hi = hi[..., 1].astype(np.int16)
                r_hi = hi[..., 2].astype(np.int16)
                warm_pix_hi = (r_hi >= 190) & ((r_hi - b_hi) >= 50) & ((g_hi - r_hi) <= 10)
            warm_diff_hi = np.where(warm_pix_hi & (diff_hi >= dthr), diff_hi, 0).astype(np.uint8)
            mp_warm_diff = np.maximum(
                np.maximum(warm_diff_hi[0::2, 0::2], warm_diff_hi[0::2, 1::2]),
                np.maximum(warm_diff_hi[1::2, 0::2], warm_diff_hi[1::2, 1::2]),
            )
            mp_warm_exist = (
                warm_pix_hi[0::2, 0::2]
                | warm_pix_hi[0::2, 1::2]
                | warm_pix_hi[1::2, 0::2]
                | warm_pix_hi[1::2, 1::2]
            ).astype(np.uint8)
            if np.any(mp_warm_exist):
                warm_collar = cv2.dilate(mp_warm_exist, self._k3_uint8) > 0
                white_dthr = max(22, dthr)
                white_diff_hi = np.where((gray_hi >= 238) & (diff_hi >= white_dthr), diff_hi, 0).astype(np.uint8)
                mp_white_diff = np.maximum(
                    np.maximum(white_diff_hi[0::2, 0::2], white_diff_hi[0::2, 1::2]),
                    np.maximum(white_diff_hi[1::2, 0::2], white_diff_hi[1::2, 1::2]),
                )
                mp_diff = np.maximum(mp_warm_diff, np.where(warm_collar, mp_white_diff, 0)).astype(np.float32)
            else:
                mp_diff = mp_warm_diff.astype(np.float32)

            if np.any(mp_diff > 0.0):
                mp_lum = np.maximum(
                    np.maximum(gray_hi[0::2, 0::2], gray_hi[0::2, 1::2]),
                    np.maximum(gray_hi[1::2, 0::2], gray_hi[1::2, 1::2]),
                ).astype(np.float32)
                bg_lum = cv2.boxFilter(mp_lum, cv2.CV_32F, (15, 15))
                itti_cs = np.maximum(np.float32(0.0), mp_lum - bg_lum)
                _, p_weight = self._get_perspective_maps(fw, fh, w, h, camera=camera)
                itti_thr = float(self.cfg.tier0_itti_cs_thr)
                sal = np.where(itti_cs >= itti_thr, itti_cs * mp_diff, np.float32(0.0)) * p_weight
                self.last_sal_map = sal
                sal_hit = float(sal.max()) >= float(self.cfg.tier0_sal_peak_thr)

        sub_n = int(self.cfg.nonwarm_motion_subsample)
        if sub_n > 1 and not is_ir:
            if sal_hit or warm_ratio >= self.cfg.warm_cue_area_thr:
                self._bump_reason("warm_cue")
                return True, "warm_cue"
            if motion_ratio >= self.cfg.motion_area_ratio_thr:
                # Loose warm + motion catches dim early fire onset (e.g. fire3 f=42)
                if warm_ratio >= 0.5 * self.cfg.warm_cue_area_thr:
                    self._bump_reason("warm_cue")
                    return True, "warm_cue"
                self._cool_motion_count += 1
                if (self._cool_motion_count % sub_n) == 1:
                    self._bump_reason("motion")
                    return True, "motion"
            self._bump_reason("skip_idle")
            return False, "skip_idle"

        if sal_hit:
            self._bump_reason("warm_cue")
            return True, "warm_cue"
        if motion_ratio >= self.cfg.motion_area_ratio_thr:
            self._bump_reason("motion")
            return True, "motion"
        if warm_ratio >= self.cfg.warm_cue_area_thr:
            self._bump_reason("warm_cue")
            return True, "warm_cue"

        self._bump_reason("skip_idle")
        return False, "skip_idle"

    def has_outside_roi_cue(
        self,
        frame_wh: Tuple[int, int],
        roi_crops: Sequence[Tuple[int, int, int, int]],
    ) -> bool:
        """Detect flashover or dynamic warm-flame cues outside tracked ROI crops (2nd-fire safety)."""
        if self.last_small is None or self.last_gray is None or self.last_diff is None:
            return False
        sh, sw = self.last_small.shape[:2]
        fw, fh = max(1, int(frame_wh[0])), max(1, int(frame_wh[1]))
        cache = getattr(self, "_outside_cue_cache", None)
        cache_key = (fw, fh, tuple((int(a), int(b), int(c), int(d)) for a, b, c, d in roi_crops))
        if cache is not None and cache_key in cache:
            res = bool(cache[cache_key])
            self.last_outside_cue = res
            return res
        outside = np.ones((sh, sw), dtype=bool)
        for rx1, ry1, rx2, ry2 in roi_crops:
            sx1 = max(0, int(np.floor(float(rx1) * sw / fw)))
            sy1 = max(0, int(np.floor(float(ry1) * sh / fh)))
            sx2 = min(sw, int(np.ceil(float(rx2) * sw / fw)))
            sy2 = min(sh, int(np.ceil(float(ry2) * sh / fh)))
            if sx2 > sx1 and sy2 > sy1:
                outside[sy1:sy2, sx1:sx2] = False
        if not np.any(outside):
            if cache is not None:
                cache[cache_key] = False
            return False

        b_ch = self.last_small[..., 0].astype(np.int16)
        g_ch = self.last_small[..., 1].astype(np.int16)
        r_ch = self.last_small[..., 2].astype(np.int16)
        is_ir = float(np.mean(np.abs(r_ch - g_ch) + np.abs(g_ch - b_ch))) < 8.0
        flash_map = (self.last_gray >= 245) & (self.last_diff >= 35)
        warm_diff_thr = float(self.cfg.roi_outside_warm_diff_thr)
        if is_ir:
            cue_map = ((self.last_gray >= 215) & (self.last_diff >= warm_diff_thr)) | flash_map
        else:
            warm_dynamic = (
                (r_ch >= int(self.cfg.roi_outside_min_r))
                & ((r_ch - b_ch) >= int(self.cfg.roi_outside_min_rb))
                & ((r_ch - g_ch) >= int(self.cfg.roi_outside_min_rg))
                & (self.last_diff >= warm_diff_thr)
            )
            cue_map = warm_dynamic | flash_map

        min_cc = int(self.cfg.roi_outside_min_cc_px)
        if min_cc <= 1:
            if float(np.mean(flash_map[outside])) >= self.cfg.flashover_white_thr:
                self.last_outside_cue = True
                if cache is not None:
                    cache[cache_key] = True
                return True
            if float(np.mean(cue_map[outside])) >= self.cfg.warm_cue_area_thr:
                self.last_outside_cue = True
                if cache is not None:
                    cache[cache_key] = True
                return True
            if cache is not None:
                cache[cache_key] = False
            return False

        masked = (outside & cue_map).astype(np.uint8)
        if not np.any(masked):
            if cache is not None:
                cache[cache_key] = False
            return False
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(masked, connectivity=8)
        for lbl in range(1, num_labels):
            if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_cc:
                self.last_outside_cue = True
                if cache is not None:
                    cache[cache_key] = True
                return True
        if cache is not None:
            cache[cache_key] = False
        return False

    def find_warm_hotspot_roi(
        self,
        frame_wh: Tuple[int, int],
        side_px: int = 480,
        min_cc_px: int = 2,
        excluded_boxes: Optional[Sequence[Sequence[float]]] = None,
        camera: Optional[CameraCalibrationProfile] = None,
    ) -> Optional[Tuple[int, int, int, int]]:
        """Locate top dynamic warm+motion hotspot from Tier-0 buffers and return a full-frame crop box."""
        fw, fh = max(1, int(frame_wh[0])), max(1, int(frame_wh[1]))
        if self.cfg.enable_perspective_tier0 and self.last_sal_map is not None:
            sal = self.last_sal_map.copy() if excluded_boxes else self.last_sal_map
            sh, sw = sal.shape[:2]
            if excluded_boxes:
                for eb in excluded_boxes:
                    sx1 = max(0, int(np.floor(float(eb[0]) * sw / fw)))
                    sy1 = max(0, int(np.floor(float(eb[1]) * sh / fh)))
                    sx2 = min(sw, int(np.ceil(float(eb[2]) * sw / fw)))
                    sy2 = min(sh, int(np.ceil(float(eb[3]) * sh / fh)))
                    if sx2 > sx1 and sy2 > sy1:
                        sal[sy1:sy2, sx1:sx2] = 0.0
            flat_idx = int(np.argmax(sal))
            py, px = divmod(flat_idx, sw)
            if float(sal[py, px]) >= float(self.cfg.tier0_sal_peak_thr):
                s_up, _ = self._get_perspective_maps(fw, fh, sw, sh, camera=camera)
                eff_side = int(
                    np.clip(
                        round(0.85 * float(s_up[py, px])),
                        int(self.cfg.warm_roi_min_side_px),
                        int(self.cfg.warm_roi_max_side_px),
                    )
                )
                eff_side = int(min(eff_side, fw, fh))
                cx = (float(px) + 0.5) * float(fw) / float(sw)
                cy = (float(py) + 0.5) * float(fh) / float(sh)
                rx1 = max(0, min(fw - eff_side, int(round(cx - 0.5 * eff_side))))
                ry1 = max(0, min(fh - eff_side, int(round(cy - 0.5 * eff_side))))
                rx2 = min(fw, rx1 + eff_side)
                ry2 = min(fh, ry1 + eff_side)
                if (rx2 - rx1) >= 64 and (ry2 - ry1) >= 64:
                    return (rx1, ry1, rx2, ry2)

        if self.last_small is None or self.last_gray is None or self.last_diff is None:
            return None
        sh, sw = self.last_small.shape[:2]

        b_ch = self.last_small[..., 0].astype(np.int16)
        g_ch = self.last_small[..., 1].astype(np.int16)
        r_ch = self.last_small[..., 2].astype(np.int16)
        is_ir = float(np.mean(np.abs(r_ch - g_ch) + np.abs(g_ch - b_ch))) < 8.0
        flash_map = (self.last_gray >= 242) & (self.last_diff >= 25)
        w_thr = float(self.cfg.warm_diff_thr)
        if is_ir:
            warm_dyn = ((self.last_gray >= 205) & (self.last_diff >= w_thr)) | flash_map
        else:
            warm_dyn = (
                (r_ch >= 185)
                & ((r_ch - b_ch) >= 40)
                & (r_ch >= (g_ch - 10))
                & (self.last_diff >= w_thr)
            ) | flash_map

        if excluded_boxes:
            mask = warm_dyn.copy()
            for eb in excluded_boxes:
                sx1 = max(0, int(np.floor(float(eb[0]) * sw / fw)))
                sy1 = max(0, int(np.floor(float(eb[1]) * sh / fh)))
                sx2 = min(sw, int(np.ceil(float(eb[2]) * sw / fw)))
                sy2 = min(sh, int(np.ceil(float(eb[3]) * sh / fh)))
                if sx2 > sx1 and sy2 > sy1:
                    mask[sy1:sy2, sx1:sx2] = False
            warm_dyn = mask

        masked = warm_dyn.astype(np.uint8)
        if not np.any(masked):
            return None
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(masked, connectivity=8)
        best_score = -1.0
        best_xy: Optional[Tuple[float, float]] = None
        min_area = max(1, int(min_cc_px))
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            comp_diff = float(np.mean(self.last_diff[labels == lbl]))
            score = float(area) * max(1.0, comp_diff)
            if score > best_score:
                best_score = score
                best_xy = (float(centroids[lbl, 0]), float(centroids[lbl, 1]))
        if best_xy is None:
            return None

        cx = (best_xy[0] + 0.5) * float(fw) / float(sw)
        cy = (best_xy[1] + 0.5) * float(fh) / float(sh)
        eff_side = int(min(max(128, int(side_px)), fw, fh))
        rx1 = int(round(cx - 0.5 * eff_side))
        ry1 = int(round(cy - 0.5 * eff_side))
        rx1 = max(0, min(fw - eff_side, rx1))
        ry1 = max(0, min(fh - eff_side, ry1))
        rx2 = min(fw, rx1 + eff_side)
        ry2 = min(fh, ry1 + eff_side)
        if (rx2 - rx1) < 64 or (ry2 - ry1) < 64:
            return None
        return (rx1, ry1, rx2, ry2)


class FireCCTV4LayerPipeline:
    """End-to-end 4-Layer CCTV 3D Fire Localization Pipeline (ONNX Runtime + Pure NumPy)."""

    def __init__(
        self,
        onnx_path: Path | str,
        camera: CameraCalibrationProfile,
        lifting_weights: Optional[Path | str] = DEFAULT_LIFTING_WEIGHTS,
        pfire_corrector_path: Optional[Path | str] = None,
        elevation_prior_path: Optional[Path | str] = None,
        elevation_prior: Optional[StaticRoomElevationPrior] = None,
        foreground_gate_path: Optional[Path | str] = None,
        foreground_gate: Optional[StaticBackgroundForegroundGate] = None,
        roi_verifier_path: Optional[Path | str] = None,
        roi_verifier: Optional[Stage2ContextROIVerifier] = None,
        roi_verifier_cfg: Optional[Stage2VerifierConfig] = None,
        dsnt_onnx_path: Optional[Path | str] = None,
        dsnt_estimator: Optional[DSNTUncertaintyEstimator] = None,
        layer4_cfg: Optional[Layer4Config] = None,
        fast_onnx_path: Optional[Path | str] = None,
        fast_imgsz: int = 512,
        adaptive_cfg: Optional[AdaptiveLayer1Config] = None,
        imgsz: int = 768,
        conf_thr: float = 0.50,
        iou_thr: float = 0.45,
        num_threads: Optional[int] = None,
        prefer_openvino: bool = False,
        conformal_calibrator_path: Optional[Path | str] = DEFAULT_CONFORMAL_CALIBRATOR_PATH,
        conformal_calibrator=None,
        dynamic_hbg_updater: Optional[DynamicHbgUpdater] = None,
    ):
        n_log = os.cpu_count() or 4
        if num_threads is None:
            eff_threads = max(1, min(4, n_log // 2)) if n_log >= 4 else n_log
            fast_threads = min(4, n_log)
        else:
            eff_threads = max(1, int(num_threads))
            fast_threads = eff_threads
        opts_main = ort.SessionOptions()
        opts_main.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts_main.intra_op_num_threads = eff_threads
        opts_main.inter_op_num_threads = 1
        opts_fast = ort.SessionOptions()
        opts_fast.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts_fast.intra_op_num_threads = fast_threads
        opts_fast.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        if prefer_openvino and "OpenVINOExecutionProvider" in ort.get_available_providers():
            providers = ["OpenVINOExecutionProvider", "CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=opts_main, providers=providers)
        self.input_name = self.sess.get_inputs()[0].name
        self.imgsz = int(imgsz)
        self.conf_thr = float(conf_thr)
        self.iou_thr = float(iou_thr)
        self.camera = camera

        # Optional Tier-1 Fast-Scan ONNX session (e.g., 384x384 or 512x512 M3_StemAndHeadFP32)
        if fast_onnx_path is not None and Path(fast_onnx_path).exists():
            self.fast_sess = ort.InferenceSession(str(fast_onnx_path), sess_options=opts_fast, providers=providers)
            self.fast_input_name = self.fast_sess.get_inputs()[0].name
            self.fast_imgsz = int(fast_imgsz)
        else:
            self.fast_sess = None
            self.fast_input_name = None
            self.fast_imgsz = int(fast_imgsz)

        self.adaptive_cfg = adaptive_cfg
        self.adaptive_gate = (
            MotionGatedLayer1Gate(adaptive_cfg, camera=camera)
            if (adaptive_cfg is not None and adaptive_cfg.enabled)
            else None
        )
        self._roi_streak: int = 0
        self._dsnt_streak: int = 0
        self._last_detect_fg_checked: bool = False
        self._last_detect_gncc: Optional[float] = None
        self._last_scan_skipped: bool = False
        sidecar_threads = max(1, min(2, eff_threads))

        self.lifting_head = CCTVDirectLiftingHead(lifting_weights) if lifting_weights is not None else None
        self.pfire_corrector = (
            PFireAdaptiveCorrector.load(pfire_corrector_path)
            if pfire_corrector_path is not None and Path(pfire_corrector_path).exists()
            else None
        )
        if elevation_prior is not None:
            self.elevation_prior: Optional[StaticRoomElevationPrior] = elevation_prior
        elif elevation_prior_path is not None and Path(elevation_prior_path).exists():
            self.elevation_prior = StaticRoomElevationPrior.load(elevation_prior_path)
        else:
            self.elevation_prior = None

        if foreground_gate is not None:
            self.foreground_gate: Optional[StaticBackgroundForegroundGate] = foreground_gate
        elif foreground_gate_path is not None and Path(foreground_gate_path).exists():
            self.foreground_gate = StaticBackgroundForegroundGate.load(foreground_gate_path)
        else:
            self.foreground_gate = None

        if roi_verifier is not None:
            self.roi_verifier: Optional[Stage2ContextROIVerifier] = roi_verifier
        elif roi_verifier_path is not None and Path(roi_verifier_path).exists():
            self.roi_verifier = Stage2ContextROIVerifier(
                roi_verifier_path, cfg=roi_verifier_cfg, num_threads=sidecar_threads
            )
        else:
            self.roi_verifier = None

        if dsnt_estimator is not None:
            self.dsnt_estimator: Optional[DSNTUncertaintyEstimator] = dsnt_estimator
        elif dsnt_onnx_path is not None and Path(dsnt_onnx_path).exists():
            est = DSNTUncertaintyEstimator(dsnt_onnx_path, num_threads=sidecar_threads)
            if est.in_channels == 5:
                est.refine_blend = 1.0
            self.dsnt_estimator = est
        elif (
            adaptive_cfg is not None
            and adaptive_cfg.enable_dsnt_track
            and DEFAULT_DSNT_PW_ONNX.exists()
        ):
            self.dsnt_estimator = DSNTUncertaintyEstimator(
                DEFAULT_DSNT_PW_ONNX, refine_blend=1.0, num_threads=sidecar_threads
            )
        else:
            self.dsnt_estimator = None

        if conformal_calibrator is not None:
            self.conformal_calibrator = conformal_calibrator
        elif conformal_calibrator_path is not None and Path(conformal_calibrator_path).exists():
            self.conformal_calibrator = MondrianConformal3DCalibrator.load_json(conformal_calibrator_path)
        else:
            self.conformal_calibrator = None

        self.dynamic_hbg_updater: Optional[DynamicHbgUpdater] = dynamic_hbg_updater

        self.layer4 = Layer4TemporalEngine(
            cfg=layer4_cfg or Layer4Config(),
            lifting_head=self.lifting_head,
            pfire_corrector=self.pfire_corrector,
            elevation_prior=self.elevation_prior,
            dsnt_estimator=self.dsnt_estimator,
            default_K=camera.K,
            default_height_m=camera.height_m,
            default_n_cam=camera.floor_normal(),
            default_dist_coeffs=camera.dist_coeffs,
            conformal_calibrator=self.conformal_calibrator,
            calib_cov=camera.calib_cov,
            sigma_f_rel=camera.sigma_f_rel,
        )

    @classmethod
    def from_p5_production_defaults(
        cls,
        onnx_path: Path | str,
        camera: CameraCalibrationProfile,
        enable_p9_smoke_recall: bool = False,
        **kwargs,
    ) -> "FireCCTV4LayerPipeline":
        """Construct pipeline pre-wired with P5 production weights & online ACI defaults."""
        req_threads = kwargs.get("num_threads")
        sidecar_threads = max(1, min(2, int(req_threads))) if req_threads is not None else 2
        if "lifting_weights" not in kwargs:
            if DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS.exists():
                kwargs["lifting_weights"] = DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS
            elif DEFAULT_LIFTING_HETERO_2S_WEIGHTS.exists():
                kwargs["lifting_weights"] = DEFAULT_LIFTING_HETERO_2S_WEIGHTS
            else:
                kwargs["lifting_weights"] = DEFAULT_LIFTING_WEIGHTS
        if "conformal_calibrator_path" not in kwargs and "conformal_calibrator" not in kwargs:
            if DEFAULT_CONFORMAL_V2_PATH.exists():
                kwargs["conformal_calibrator_path"] = DEFAULT_CONFORMAL_V2_PATH
            elif DEFAULT_CONFORMAL_FULLSTACK_PATH.exists():
                kwargs["conformal_calibrator_path"] = DEFAULT_CONFORMAL_FULLSTACK_PATH
            else:
                kwargs["conformal_calibrator_path"] = DEFAULT_CONFORMAL_CALIBRATOR_PATH
        if "dsnt_estimator" not in kwargs and "dsnt_onnx_path" not in kwargs:
            if DEFAULT_DSNT_PW_ONNX.exists():
                kwargs["dsnt_estimator"] = DSNTUncertaintyEstimator(
                    DEFAULT_DSNT_PW_ONNX, refine_blend=1.0, num_threads=sidecar_threads
                )
            elif DEFAULT_DSNT_ONNX.exists():
                kwargs["dsnt_onnx_path"] = DEFAULT_DSNT_ONNX
        if enable_p9_smoke_recall:
            if "layer4_cfg" not in kwargs:
                kwargs["layer4_cfg"] = Layer4Config.production_cctv(
                    calib_cov=camera.calib_cov,
                    sigma_f_rel=camera.sigma_f_rel,
                    enable_p9_smoke_recall=True,
                )
            if "roi_verifier" not in kwargs and "roi_verifier_path" not in kwargs:
                if DEFAULT_STAGE2_VERIFIER_ONNX.exists():
                    kwargs["roi_verifier"] = Stage2ContextROIVerifier(
                        DEFAULT_STAGE2_VERIFIER_ONNX,
                        cfg=Stage2VerifierConfig(
                            mode="soft_rescue",
                            high_conf_thr=0.50,
                            high_conf_ver_floor=0.25,
                            ver_thr=0.425,
                        ),
                        num_threads=sidecar_threads,
                    )
        elif "layer4_cfg" not in kwargs:
            kwargs["layer4_cfg"] = Layer4Config.production_cctv(
                calib_cov=camera.calib_cov,
                sigma_f_rel=camera.sigma_f_rel,
                enable_p9_smoke_recall=False,
            )
        if "adaptive_cfg" not in kwargs:
            kwargs["adaptive_cfg"] = AdaptiveLayer1Config.fast_edge_cpu()
        return cls(onnx_path=onnx_path, camera=camera, **kwargs)

    @classmethod
    def from_q4_production_defaults(
        cls,
        onnx_path: Path | str,
        camera: CameraCalibrationProfile,
        enable_p9_smoke_recall: bool = False,
        dynamic_hbg_updater: Optional[DynamicHbgUpdater] = None,
        **kwargs,
    ) -> "FireCCTV4LayerPipeline":
        """Construct pipeline pre-wired with Phase Q4 defaults (edge_q4 + SR-AC3D + live DtACI)."""
        if "layer4_cfg" not in kwargs:
            kwargs["layer4_cfg"] = Layer4Config.production_cctv_q4(
                calib_cov=camera.calib_cov,
                sigma_f_rel=camera.sigma_f_rel,
                enable_p9_smoke_recall=bool(enable_p9_smoke_recall),
            )
        if "adaptive_cfg" not in kwargs:
            kwargs["adaptive_cfg"] = AdaptiveLayer1Config.edge_q4()
        if dynamic_hbg_updater is not None and "dynamic_hbg_updater" not in kwargs:
            kwargs["dynamic_hbg_updater"] = dynamic_hbg_updater
        return cls.from_p5_production_defaults(
            onnx_path=onnx_path,
            camera=camera,
            enable_p9_smoke_recall=enable_p9_smoke_recall,
            **kwargs,
        )

    def set_static_background_reference(
        self,
        bg_bgr: np.ndarray,
        cfg: Optional[ForegroundGateConfig] = None,
        save_path: Optional[Path | str] = None,
    ) -> StaticBackgroundForegroundGate:
        """Attach 1-shot static background reference `I_bg` for Frame-1 static-FP veto (<0.25 ms/det)."""
        gate = StaticBackgroundForegroundGate(bg_bgr=bg_bgr, cfg=cfg)
        if save_path is not None:
            gate.save(save_path)
        self.foreground_gate = gate
        return gate

    def _hot_swap_elevation_prior(self, prior: StaticRoomElevationPrior) -> None:
        """Atomically update elevation_prior across pipeline, Layer 4 engine, and all active track localizers."""
        self.elevation_prior = prior
        if self.layer4 is not None:
            self.layer4.elevation_prior = prior
            for t in self.layer4.tracks:
                if t.localizer is not None:
                    t.localizer.elevation_prior = prior

    def build_static_elevation_prior(
        self,
        bg_bgr: np.ndarray,
        backend: str = "dav2",
        save_path: Optional[Path | str] = None,
        attach_foreground_gate: bool = True,
        foreground_gate_cfg: Optional[ForegroundGateConfig] = None,
        **kwargs,
    ) -> StaticRoomElevationPrior:
        """
        1-shot camera setup: build and attach a StaticRoomElevationPrior (and optionally the
        Frame-1 StaticBackgroundForegroundGate sharing the exact same `bg_bgr`!) from a single
        empty/background CCTV frame (`backend="dav2"` or `"depthart"`).
        """
        if backend == "depthart":
            prior = StaticRoomElevationPrior.from_background_image_depthart(
                bg_bgr, self.camera.K, self.camera.height_m, self.camera.floor_normal(), **kwargs
            )
        else:
            prior = StaticRoomElevationPrior.from_background_image_dav2(
                bg_bgr, self.camera.K, self.camera.height_m, self.camera.floor_normal(), **kwargs
            )
        if save_path is not None:
            prior.save(save_path)
        self._hot_swap_elevation_prior(prior)
        if attach_foreground_gate:
            self.set_static_background_reference(bg_bgr, cfg=foreground_gate_cfg)
        return prior

    def reset(self) -> None:
        self.layer4.reset()
        self._roi_streak = 0
        self._dsnt_streak = 0
        self._last_detect_fg_checked = False
        self._last_detect_gncc = None
        self._last_scan_skipped = False
        if self.adaptive_gate is not None:
            self.adaptive_gate.reset()
        if self.foreground_gate is not None:
            self.foreground_gate.reset_stats()
        if self.roi_verifier is not None:
            self.roi_verifier.reset_stats()
        if getattr(self, "dynamic_hbg_updater", None) is not None:
            self.dynamic_hbg_updater.reset()

    def _run_session(
        self,
        sess: ort.InferenceSession,
        input_name: str,
        imgsz: int,
        img_bgr: np.ndarray,
        conf_thr: float,
    ) -> List[Layer1Detection]:
        inp, r, (dw, dh) = _letterbox(img_bgr, imgsz)
        raw = sess.run(None, {input_name: inp})[0]
        preds = raw[0].T
        scores = preds[:, 4]
        mask = scores >= conf_thr
        if not np.any(mask):
            return []
        preds = preds[mask]
        scores = scores[mask]
        xc, yc, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        boxes = np.stack(
            [(xc - 0.5 * bw - dw) / r, (yc - 0.5 * bh - dh) / r, (xc + 0.5 * bw - dw) / r, (yc + 0.5 * bh - dh) / r],
            axis=1,
        )
        keep = _nms(boxes, scores, iou_thr=self.iou_thr)
        H, W = img_bgr.shape[:2]
        dets = []
        for idx in keep:
            b = boxes[idx]
            dets.append(
                Layer1Detection(
                    box_xyxy=[
                        float(np.clip(b[0], 0, W)), float(np.clip(b[1], 0, H)),
                        float(np.clip(b[2], 0, W)), float(np.clip(b[3], 0, H)),
                    ],
                    conf=float(scores[idx]),
                    kx=float(np.clip((preds[idx, 5] - dw) / r, 0, W - 1)),
                    ky=float(np.clip((preds[idx, 6] - dh) / r, 0, H - 1)),
                    kpt_vis=float(preds[idx, 7]),
                )
            )
        return dets

    def detect_layer1(self, img_bgr: np.ndarray, conf_thr: Optional[float] = None) -> List[Layer1Detection]:
        thr = self.conf_thr if conf_thr is None else float(conf_thr)
        return self._run_session(self.sess, self.input_name, self.imgsz, img_bgr, thr)

    def _refine_small_roi_zoom(self, img_bgr: np.ndarray, det: Layer1Detection, thr: float) -> Layer1Detection:
        """2x localized crop refinement for tiny distant fires (mapped cleanly back to full-frame coords)."""
        H, W = img_bgr.shape[:2]
        x1, y1, x2, y2 = det.box_xyxy
        bw, bh = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        side = min(max(W, H) * 0.5, max(320.0, 5.0 * max(bw, bh)))
        rx1 = int(max(0, round(cx - 0.5 * side)))
        ry1 = int(max(0, round(cy - 0.5 * side)))
        rx2 = int(min(W, round(cx + 0.5 * side)))
        ry2 = int(min(H, round(cy + 0.5 * side)))
        if rx2 - rx1 < 64 or ry2 - ry1 < 64:
            return det
        crop = img_bgr[ry1:ry2, rx1:rx2]
        sub = self._run_session(self.sess, self.input_name, self.imgsz, crop, thr)
        if not sub:
            return det
        max_center_dist = 0.75 * max(bw, bh)
        valid = []
        for cand in sub:
            cand_box = [
                cand.box_xyxy[0] + rx1,
                cand.box_xyxy[1] + ry1,
                cand.box_xyxy[2] + rx1,
                cand.box_xyxy[3] + ry1,
            ]
            ccx = 0.5 * (cand_box[0] + cand_box[2])
            ccy = 0.5 * (cand_box[1] + cand_box[3])
            cdist = float(np.hypot(ccx - cx, ccy - cy))
            if _box_iou(det.box_xyxy, cand_box) >= 0.20 or cdist <= max_center_dist:
                valid.append((cand, cand_box))
        if not valid:
            return det
        best, best_box = max(valid, key=lambda item: item[0].conf)
        if self.adaptive_gate is not None:
            self.adaptive_gate.stats["tier2_roi_zoom"] += 1
        return Layer1Detection(
            box_xyxy=best_box,
            conf=float(0.6 * det.conf + 0.4 * best.conf),
            kx=float(best.kx + rx1),
            ky=float(best.ky + ry1),
            kpt_vis=best.kpt_vis,
        )

    def _run_tier2_track_roi(
        self,
        img_bgr: np.ndarray,
        track_boxes: Sequence[Sequence[float]],
        thr: float,
    ) -> Optional[List[Layer1Detection]]:
        """Run Tier-2 verification on localized 3.2x track ROI crops using `fast_sess` (384px)."""
        cfg = self.adaptive_cfg
        if (
            self.fast_sess is None
            or cfg is None
            or not cfg.enable_track_roi
            or not (1 <= len(track_boxes) <= int(cfg.roi_max_tracks))
            or self._roi_streak >= int(cfg.roi_fullframe_interval)
        ):
            return None

        H, W = img_bgr.shape[:2]
        crops: List[Tuple[Sequence[float], Tuple[int, int, int, int], float, float, float]] = []
        max_dim = float(max(W, H))
        for tbox in track_boxes:
            x1, y1, x2, y2 = [float(v) for v in tbox]
            bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
            bmax = max(bw, bh)
            if bmax >= 0.50 * max_dim:
                return None
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            side = min(
                float(cfg.roi_max_side_ratio) * max_dim,
                max(float(cfg.roi_min_side_px), float(cfg.roi_expand_scale) * bmax),
            )
            rx1 = int(max(0, round(cx - 0.5 * side)))
            ry1 = int(max(0, round(cy - 0.5 * side)))
            rx2 = int(min(W, round(cx + 0.5 * side)))
            ry2 = int(min(H, round(cy + 0.5 * side)))
            if (rx2 - rx1) < 64 or (ry2 - ry1) < 64:
                return None
            crops.append((tbox, (rx1, ry1, rx2, ry2), cx, cy, bmax))

        if cfg.roi_check_outside_cue and self.adaptive_gate is not None:
            if self.adaptive_gate.has_outside_roi_cue((W, H), [c[1] for c in crops]):
                return None

        eff_thr = float(cfg.roi_track_conf) if cfg.roi_track_conf is not None else float(thr)
        merged: List[Layer1Detection] = []
        for tbox, (rx1, ry1, rx2, ry2), cx, cy, bmax in crops:
            sub = self._run_session(self.fast_sess, self.fast_input_name, self.fast_imgsz, img_bgr[ry1:ry2, rx1:rx2], eff_thr)
            if not sub:
                return None
            matched_track = False
            max_cdist = 0.90 * bmax
            for d in sub:
                md = Layer1Detection(
                    box_xyxy=[
                        d.box_xyxy[0] + rx1,
                        d.box_xyxy[1] + ry1,
                        d.box_xyxy[2] + rx1,
                        d.box_xyxy[3] + ry1,
                    ],
                    conf=d.conf,
                    kx=d.kx + rx1,
                    ky=d.ky + ry1,
                    kpt_vis=d.kpt_vis,
                )
                mcx = 0.5 * (md.box_xyxy[0] + md.box_xyxy[2])
                mcy = 0.5 * (md.box_xyxy[1] + md.box_xyxy[3])
                if _box_iou(tbox, md.box_xyxy) >= 0.15 or float(np.hypot(mcx - cx, mcy - cy)) <= max_cdist:
                    matched_track = True
                merged.append(md)
            if not matched_track:
                return None

        if len(merged) > 1:
            boxes_np = np.array([d.box_xyxy for d in merged], dtype=np.float64)
            scores_np = np.array([d.conf for d in merged], dtype=np.float64)
            keep = _nms(boxes_np, scores_np, iou_thr=self.iou_thr)
            merged = [merged[i] for i in keep]

        self._roi_streak += 1
        if self.adaptive_gate is not None:
            self.adaptive_gate.stats["tier2_track_roi"] += 1
            self.adaptive_gate._bump_reason("tier2_track_roi")
        return merged

    def _run_warm_hotspot_roi_zoom(
        self,
        img_bgr: np.ndarray,
        thr: float,
        rejected_static_boxes: Optional[Sequence[Sequence[float]]] = None,
        camera: Optional[CameraCalibrationProfile] = None,
    ) -> Optional[List[Layer1Detection]]:
        """Zoom fast_sess (384px) on top Tier-0 dynamic warm hotspot when Tier-1 full-frame misses small flames."""
        cfg = self.adaptive_cfg
        if (
            self.fast_sess is None
            or self.adaptive_gate is None
            or cfg is None
            or not cfg.enable_warm_roi_zoom
        ):
            return None
        H, W = img_bgr.shape[:2]
        crop_box = self.adaptive_gate.find_warm_hotspot_roi(
            (W, H),
            side_px=int(cfg.warm_roi_size_px),
            min_cc_px=int(cfg.warm_roi_min_cc_px),
            excluded_boxes=rejected_static_boxes,
            camera=camera,
        )
        if crop_box is None:
            return None
        rx1, ry1, rx2, ry2 = crop_box
        eff_thr = float(cfg.warm_roi_conf_thr) if cfg.warm_roi_conf_thr is not None else float(thr)
        sub = self._run_session(
            self.fast_sess, self.fast_input_name, self.fast_imgsz, img_bgr[ry1:ry2, rx1:rx2], eff_thr
        )
        mapped: List[Layer1Detection] = [
            Layer1Detection(
                box_xyxy=[
                    float(d.box_xyxy[0] + rx1),
                    float(d.box_xyxy[1] + ry1),
                    float(d.box_xyxy[2] + rx1),
                    float(d.box_xyxy[3] + ry1),
                ],
                conf=float(d.conf),
                kx=float(d.kx + rx1),
                ky=float(d.ky + ry1),
                kpt_vis=float(d.kpt_vis),
            )
            for d in sub
        ]
        self.adaptive_gate.stats["tier2_warm_roi_zoom"] += 1
        self.adaptive_gate._bump_reason("warm_roi_zoom")
        return mapped

    def _confirm_tier1_cands_via_roi(
        self,
        img_bgr: np.ndarray,
        fast_cands: Sequence[Layer1Detection],
        thr: float,
    ) -> Optional[List[Layer1Detection]]:
        """Confirm Tier-1 candidates via cropped fast_sess (384px) ROI zoom instead of 768px full-frame."""
        cfg = self.adaptive_cfg
        if (
            self.fast_sess is None
            or cfg is None
            or not cfg.tier1_confirm_via_roi
            or not (1 <= len(fast_cands) <= int(cfg.roi_max_tracks))
        ):
            return None
        H, W = img_bgr.shape[:2]
        max_dim = float(max(W, H))
        min_side = float(max(int(cfg.roi_min_side_px), int(cfg.warm_roi_size_px)))
        crops: List[Tuple[int, int, int, int]] = []
        for c in fast_cands:
            x1, y1, x2, y2 = [float(v) for v in c.box_xyxy]
            bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
            bmax = max(bw, bh)
            if bmax >= 0.50 * max_dim:
                return None
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            side = int(
                round(
                    min(
                        float(cfg.roi_max_side_ratio) * max_dim,
                        float(min(W, H)),
                        max(min_side, float(cfg.roi_expand_scale) * bmax),
                    )
                )
            )
            side = max(128, min(side, W, H))
            rx1 = max(0, min(W - side, int(round(cx - 0.5 * side))))
            ry1 = max(0, min(H - side, int(round(cy - 0.5 * side))))
            rx2 = min(W, rx1 + side)
            ry2 = min(H, ry1 + side)
            if (rx2 - rx1) < 64 or (ry2 - ry1) < 64:
                return None
            crops.append((rx1, ry1, rx2, ry2))

        merged: List[Layer1Detection] = []
        for rx1, ry1, rx2, ry2 in crops:
            sub = self._run_session(
                self.fast_sess, self.fast_input_name, self.fast_imgsz, img_bgr[ry1:ry2, rx1:rx2], thr
            )
            for d in sub:
                merged.append(
                    Layer1Detection(
                        box_xyxy=[
                            float(d.box_xyxy[0] + rx1),
                            float(d.box_xyxy[1] + ry1),
                            float(d.box_xyxy[2] + rx1),
                            float(d.box_xyxy[3] + ry1),
                        ],
                        conf=float(d.conf),
                        kx=float(d.kx + rx1),
                        ky=float(d.ky + ry1),
                        kpt_vis=float(d.kpt_vis),
                    )
                )
        if len(merged) > 1:
            boxes_np = np.array([d.box_xyxy for d in merged], dtype=np.float64)
            scores_np = np.array([d.conf for d in merged], dtype=np.float64)
            keep = _nms(boxes_np, scores_np, iou_thr=self.iou_thr)
            merged = [merged[i] for i in keep]

        if self.adaptive_gate is not None:
            self.adaptive_gate.stats["tier2_warm_roi_zoom"] += 1
            self.adaptive_gate._bump_reason("tier1_roi_confirm")
            if merged:
                self.adaptive_gate.cooldown_left = max(
                    self.adaptive_gate.cooldown_left,
                    int(cfg.escalate_cooldown_frames),
                )
            else:
                self.adaptive_gate.cooldown_left = 0
        return merged

    def _run_tier25_dsnt_track(
        self,
        img_bgr: np.ndarray,
        dsnt_tracks: Sequence[Tuple[Sequence[float], float, float, float]],
        thr: float,
    ) -> Optional[List[Layer1Detection]]:
        """Tier-2.5 ultra-fast DSNT inter-frame tracking (zero YOLO calls, <4 ms/frame)."""
        cfg = self.adaptive_cfg
        if (
            self.dsnt_estimator is None
            or cfg is None
            or not cfg.enable_dsnt_track
            or not (1 <= len(dsnt_tracks) <= int(cfg.dsnt_track_max_tracks))
        ):
            return None
        if self._dsnt_streak >= int(cfg.dsnt_track_max_streak):
            self._dsnt_streak = 0
            return None

        H, W = img_bgr.shape[:2]
        max_dim = float(max(W, H))

        if cfg.roi_check_outside_cue and self.adaptive_gate is not None:
            guard_crops: List[Tuple[int, int, int, int]] = []
            for item in dsnt_tracks:
                prev_box = item[0]
                x1, y1, x2, y2 = [float(v) for v in prev_box]
                bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
                bmax = max(bw, bh)
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                side = min(
                    float(cfg.roi_max_side_ratio) * max_dim,
                    max(float(cfg.roi_min_side_px), float(cfg.roi_expand_scale) * bmax),
                )
                rx1 = int(max(0, round(cx - 0.5 * side)))
                ry1 = int(max(0, round(cy - 0.5 * side)))
                rx2 = int(min(W, round(cx + 0.5 * side)))
                ry2 = int(min(H, round(cy + 0.5 * side)))
                guard_crops.append((rx1, ry1, rx2, ry2))
            if self.adaptive_gate.has_outside_roi_cue((W, H), guard_crops):
                self._dsnt_streak = 0
                return None

        fg_ready = False
        gncc: Optional[float] = None
        if self.foreground_gate is not None and self.foreground_gate.cfg.enabled:
            gncc = self.foreground_gate.check_global_alignment(img_bgr)
            self.foreground_gate.last_global_ncc = gncc
            self._last_detect_gncc = gncc
            fg_ready = gncc >= self.foreground_gate.cfg.min_global_ncc

        tracked: List[Layer1Detection] = []
        for t_idx, item in enumerate(dsnt_tracks):
            prev_box, kx_prev, ky_prev, prev_conf = item[0], item[1], item[2], item[3]
            ood_bias: Optional[Tuple[float, float]] = item[4] if len(item) >= 5 else None
            sg = (
                DSNTUncertaintyEstimator.compute_scale_gate(
                    prev_box,
                    W,
                    H,
                    max_frac_lo=getattr(self.dsnt_estimator, "scale_gate_max_frac_lo", 0.28),
                    max_frac_hi=getattr(self.dsnt_estimator, "scale_gate_max_frac_hi", 0.42),
                    area_frac_lo=getattr(self.dsnt_estimator, "scale_gate_area_frac_lo", 0.045),
                    area_frac_hi=getattr(self.dsnt_estimator, "scale_gate_area_frac_hi", 0.080),
                )
                if getattr(self.dsnt_estimator, "adaptive_scale_gate", False)
                else 1.0
            )
            x1, y1, x2, y2 = [float(v) for v in prev_box]
            bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
            bmax = max(bw, bh)

            # 1) Extinguish Guard (<0.3 ms)
            mx, my = 0.10 * bw, 0.10 * bh
            ex1 = int(max(0, np.floor(x1 - mx)))
            ey1 = int(max(0, np.floor(y1 - my)))
            ex2 = int(min(W, np.ceil(x2 + mx)))
            ey2 = int(min(H, np.ceil(y2 + my)))
            if (ex2 - ex1) < 4 or (ey2 - ey1) < 4:
                self._dsnt_streak = 0
                return None
            ecrop = img_bgr[ey1:ey2, ex1:ex2]
            eb = ecrop[..., 0].astype(np.int16)
            eg = ecrop[..., 1].astype(np.int16)
            er = ecrop[..., 2].astype(np.int16)
            egray = cv2.cvtColor(ecrop, cv2.COLOR_BGR2GRAY)
            chroma = float(np.mean(np.abs(er - eg) + np.abs(eg - eb)))
            if chroma >= 8.0:
                fire_px = ((er >= 175) & ((er - eb) >= 35)) | (egray >= 225)
            else:
                ox1 = int(max(0, np.floor(x1 - 0.50 * bw)))
                oy1 = int(max(0, np.floor(y1 - 0.50 * bh)))
                ox2 = int(min(W, np.ceil(x2 + 0.50 * bw)))
                oy2 = int(min(H, np.ceil(y2 + 0.50 * bh)))
                ogray = cv2.cvtColor(img_bgr[oy1:oy2, ox1:ox2], cv2.COLOR_BGR2GRAY)
                ring = np.ones(ogray.shape, dtype=bool)
                ring[(ey1 - oy1):(ey2 - oy1), (ex1 - ox1):(ex2 - ox1)] = False
                ring_p90 = (
                    float(np.percentile(ogray[ring], 90))
                    if np.any(ring)
                    else float(np.percentile(ogray, 90))
                )
                ir_thr = max(190.0, ring_p90 + 25.0)
                fire_px = egray >= ir_thr
            fire_cnt = int(np.count_nonzero(fire_px))
            fire_frac = float(fire_cnt) / max(1.0, float(fire_px.size))
            if fire_cnt < 4 or fire_frac < float(cfg.dsnt_extinguish_min_frac):
                self._dsnt_streak = 0
                return None

            if fg_ready and self.foreground_gate is not None:
                dec = self.foreground_gate.evaluate_detection(
                    img_bgr, prev_box, conf=float(prev_conf), global_ncc=gncc, update_stats=False
                )
                if (not dec.keep) and dec.reason == "veto_static_bg":
                    self.foreground_gate.stats["checked"] += 1
                    self.foreground_gate.stats["vetoed_static_bg"] += 1
                    self._dsnt_streak = 0
                    return None

            # 2) DSNT Estimate (~1-4 ms) with continuous scale-gated OOD bias anchoring:
            #    out(t) = mu(t) - (1 - sg) * (mu(t0) - k_ref(t0))
            #    - sg == 1.0 (CCTV): bit-identical raw mu(t)
            #    - sg == 0.0 (close-up OOD): k_yolo(t0) + [mu(t) - mu(t0)] -> zero sawtooth + <4 ms tracking
            u_res = self.dsnt_estimator.estimate(img_bgr, prev_box, float(kx_prev), float(ky_prev))
            if u_res is None:
                self._dsnt_streak = 0
                return None
            mu_u, mu_v = float(u_res.mu_u), float(u_res.mu_v)
            if sg < 1.0:
                if ood_bias is None:
                    cache = getattr(self, "_dsnt_ood_bias", None)
                    if self._dsnt_streak == 0 or not isinstance(cache, list) or len(cache) != len(dsnt_tracks):
                        cache = [None] * len(dsnt_tracks)
                        self._dsnt_ood_bias = cache
                    if cache[t_idx] is None:
                        cache[t_idx] = (mu_u - float(kx_prev), mu_v - float(ky_prev))
                    ood_bias = cache[t_idx]
                out_u = mu_u - (1.0 - sg) * float(ood_bias[0])
                out_v = mu_v - (1.0 - sg) * float(ood_bias[1])
            else:
                out_u, out_v = mu_u, mu_v

            # 3) Quality Gate (on debiased inter-frame shift)
            denom_b = max(bmax, 32.0)
            shift_px = float(np.hypot(out_u - float(kx_prev), out_v - float(ky_prev)))
            if (
                float(u_res.peak_prob) < float(cfg.dsnt_track_min_peak)
                or float(u_res.entropy_norm) > float(cfg.dsnt_track_max_entropy)
                or max(float(u_res.sigma_u_px), float(u_res.sigma_v_px))
                > float(cfg.dsnt_track_max_sigma_ratio) * denom_b
                or shift_px > float(cfg.dsnt_track_max_shift_ratio) * denom_b
            ):
                self._dsnt_streak = 0
                return None

            # 4) Smooth Box & Zero-Duplicate DSNT (cov_2d_px & ood_bias pre-populated)
            dx = out_u - float(kx_prev)
            dy = out_v - float(ky_prev)
            nx1 = float(np.clip(x1 + dx, 0.0, max(0.0, W - bw)))
            ny1 = float(np.clip(y1 + dy, 0.0, max(0.0, H - bh)))
            nx2 = float(min(float(W), nx1 + bw))
            ny2 = float(min(float(H), ny1 + bh))
            tracked.append(
                Layer1Detection(
                    box_xyxy=[nx1, ny1, nx2, ny2],
                    conf=float(max(float(thr), 0.96 * float(prev_conf))),
                    kx=float(np.clip(out_u, 0.0, max(0.0, W - 1.0))),
                    ky=float(np.clip(out_v, 0.0, max(0.0, H - 1.0))),
                    kpt_vis=1.0,
                    cov_2d_px=u_res.cov_2d_px,
                    dsnt_ood_bias_xy=ood_bias,
                )
            )

        self._dsnt_streak += 1
        if self.foreground_gate is not None and self.foreground_gate.cfg.enabled and tracked:
            self.foreground_gate.stats["checked"] += len(tracked)
            self.foreground_gate.stats["kept"] += len(tracked)
            if not fg_ready:
                self.foreground_gate.stats["failsafe_pass"] += len(tracked)
            self._last_detect_fg_checked = True
        if self.adaptive_gate is not None:
            self.adaptive_gate.stats["tier25_dsnt"] += 1
            self.adaptive_gate._bump_reason("tier25_dsnt")
        return tracked

    def detect_layer1_adaptive(
        self,
        img_bgr: np.ndarray,
        has_active_track: bool = False,
        conf_thr: Optional[float] = None,
        roi_track_boxes: Optional[List[Sequence[float]]] = None,
        dsnt_tracks: Optional[List[Tuple[Sequence[float], float, float, float]]] = None,
        rejected_static_boxes: Optional[Sequence[Sequence[float]]] = None,
        camera: Optional[CameraCalibrationProfile] = None,
    ) -> List[Layer1Detection]:
        """3-Tier Adaptive Cascade: Tier 0 Motion/Warm Gate -> Tier 1 384/512px Fast-Scan -> Tier 2.5 DSNT -> Tier 2 Track-ROI / 768px."""
        thr = self.conf_thr if conf_thr is None else float(conf_thr)
        self._last_detect_fg_checked = False
        self._last_detect_gncc = None
        self._last_scan_skipped = False
        if self.adaptive_gate is None or self.adaptive_cfg is None:
            return self.detect_layer1(img_bgr, conf_thr=thr)

        eff_cam = camera if camera is not None else getattr(self, "camera", None)
        should_scan, reason = self.adaptive_gate.check(
            img_bgr, has_active_track=has_active_track, camera=eff_cam
        )
        if not should_scan:
            self._last_scan_skipped = True
            self.adaptive_gate.stats["tier0_skip"] += 1
            return []

        # Direct Tier-2 fast-path for active tracks, flashover bursts (unless routed via Tier-1), or escalation cooldown
        flashover_direct = (reason == "flashover_direct") and (not bool(self.adaptive_cfg.flashover_to_tier1))
        direct_tier2 = has_active_track or flashover_direct or (reason == "cooldown_tier2")

        # Tier 1: Fast scan (384px or 512px) when not on direct Tier-2 path
        escalated_from_tier1 = False
        if self.fast_sess is not None and not direct_tier2:
            fast_cands = self._run_session(
                self.fast_sess, self.fast_input_name, self.fast_imgsz, img_bgr, self.adaptive_cfg.fast_conf_thr
            )
            if fast_cands and getattr(self, "foreground_gate", None) is not None and self.foreground_gate.cfg.enabled:
                gncc_t1 = self.foreground_gate.check_global_alignment(img_bgr)
                self.foreground_gate.last_global_ncc = gncc_t1
                self._last_detect_gncc = gncc_t1
                if gncc_t1 >= self.foreground_gate.cfg.min_global_ncc:
                    fast_cands = [
                        d for d in fast_cands
                        if self.foreground_gate.evaluate_detection(
                            img_bgr, d.box_xyxy, conf=d.conf, global_ncc=gncc_t1, update_stats=False
                        ).keep
                    ]
            elif fast_cands and rejected_static_boxes and self.adaptive_gate.last_diff is not None:
                diff_map = self.adaptive_gate.last_diff
                dh, dw = diff_map.shape[:2]
                fH, fW = img_bgr.shape[:2]
                kept_t1: List[Layer1Detection] = []
                for d in fast_cands:
                    suppress = False
                    for rb in rejected_static_boxes:
                        if _box_iou(d.box_xyxy, rb) >= 0.35:
                            sx1 = max(0, int(np.floor(float(d.box_xyxy[0]) * dw / max(1, fW))))
                            sy1 = max(0, int(np.floor(float(d.box_xyxy[1]) * dh / max(1, fH))))
                            sx2 = min(dw, int(np.ceil(float(d.box_xyxy[2]) * dw / max(1, fW))))
                            sy2 = min(dh, int(np.ceil(float(d.box_xyxy[3]) * dh / max(1, fH))))
                            if sx2 > sx1 and sy2 > sy1:
                                if float(np.percentile(diff_map[sy1:sy2, sx1:sx2], 95)) < float(self.adaptive_cfg.warm_diff_thr):
                                    suppress = True
                                    break
                    if not suppress:
                        kept_t1.append(d)
                fast_cands = kept_t1
            if not fast_cands:
                if (
                    self.adaptive_cfg.enable_warm_roi_zoom
                    and reason in ("warm_cue", "flashover_direct", "motion", "heartbeat")
                ):
                    zoom_dets = self._run_warm_hotspot_roi_zoom(
                        img_bgr, thr, rejected_static_boxes=rejected_static_boxes, camera=eff_cam
                    )
                    if zoom_dets is not None:
                        if zoom_dets:
                            self.adaptive_gate.cooldown_left = max(
                                self.adaptive_gate.cooldown_left,
                                int(self.adaptive_cfg.escalate_cooldown_frames),
                            )
                        return zoom_dets
                self.adaptive_gate.stats["tier1_fast_only"] += 1
                return []
            if self.adaptive_cfg.tier1_confirm_via_roi:
                roi_confirmed = self._confirm_tier1_cands_via_roi(img_bgr, fast_cands, thr)
                if roi_confirmed is not None:
                    return roi_confirmed
            # Defer cooldown arming until AFTER Tier-2 confirms non-empty detections
            escalated_from_tier1 = True

        # Tier 2.5 Fast-Path: Ultra-fast DSNT inter-frame tracking (zero YOLO calls)
        if direct_tier2 and (not flashover_direct) and dsnt_tracks:
            dsnt_dets = self._run_tier25_dsnt_track(img_bgr, dsnt_tracks, thr)
            if dsnt_dets is not None:
                return dsnt_dets

        # Tier 2 Fast-Path: Tracking-by-ROI using 384px fast_sess on confirmed track crops
        if direct_tier2 and (not flashover_direct) and roi_track_boxes:
            roi_dets = self._run_tier2_track_roi(img_bgr, roi_track_boxes, thr)
            if roi_dets is not None:
                self._dsnt_streak = 0
                return roi_dets

        # Outside-ROI 2nd-fire sweep via Tier-1 (384px full-frame) before escalating to 768px
        if (
            self.adaptive_cfg.outside_cue_via_tier1
            and self.fast_sess is not None
            and direct_tier2
            and (not flashover_direct)
            and self.adaptive_gate.last_outside_cue
            and roi_track_boxes
        ):
            fast_cands = self._run_session(
                self.fast_sess, self.fast_input_name, self.fast_imgsz, img_bgr, self.adaptive_cfg.fast_conf_thr
            )
            eff_roi_thr = (
                float(self.adaptive_cfg.roi_track_conf)
                if self.adaptive_cfg.roi_track_conf is not None
                else float(thr)
            )
            has_new_unmatched = False
            matched_dets: List[Layer1Detection] = []
            for d in fast_cands:
                matches_existing = any(_box_iou(tb, d.box_xyxy) >= 0.10 for tb in roi_track_boxes)
                if matches_existing:
                    if float(d.conf) >= eff_roi_thr:
                        matched_dets.append(d)
                else:
                    has_new_unmatched = True
                    break
            if (not has_new_unmatched) and matched_dets:
                self._dsnt_streak = 0
                self.adaptive_gate.stats["tier2_track_roi"] += 1
                self.adaptive_gate._bump_reason("outside_cue_fast_cleared")
                return matched_dets

        # Tier 2: Full 768px high-precision verification & exact FlameFoot keypoint
        self._roi_streak = 0
        self._dsnt_streak = 0
        self._last_detect_fg_checked = False
        self._last_detect_gncc = None
        self._last_scan_skipped = False
        self.adaptive_gate.stats["tier2_highres"] += 1
        dets = self._run_session(self.sess, self.input_name, self.imgsz, img_bgr, thr)
        if dets:
            if escalated_from_tier1:
                self.adaptive_gate.cooldown_left = max(
                    self.adaptive_gate.cooldown_left,
                    int(self.adaptive_cfg.escalate_cooldown_frames),
                )
        else:
            # False alarm cleared cleanly at Tier 2 -> drop cooldown immediately
            self.adaptive_gate.cooldown_left = 0
        if self.adaptive_cfg.enable_small_roi_zoom and dets:
            sens_thr = self.adaptive_cfg.sens_trigger_m_per_px
            n_cam_zoom = (
                self.camera.floor_normal()
                if (sens_thr is not None and self.camera is not None)
                else None
            )
            refined = []
            for d in dets:
                bw = d.box_xyxy[2] - d.box_xyxy[0]
                bh = d.box_xyxy[3] - d.box_xyxy[1]
                should_zoom = max(bw, bh) < self.adaptive_cfg.small_box_px
                if not should_zoom and sens_thr is not None and n_cam_zoom is not None:
                    sens, denom = _floor_ray_sensitivity(
                        self.camera.K, self.camera.height_m, n_cam_zoom, d.kx, d.ky
                    )
                    should_zoom = (denom >= -0.05) or (sens >= sens_thr)
                if should_zoom:
                    refined.append(self._refine_small_roi_zoom(img_bgr, d, thr))
                else:
                    refined.append(d)
            dets = refined
        return dets

    def process_frame(
        self,
        img_bgr: np.ndarray,
        camera_override: Optional[CameraCalibrationProfile] = None,
    ) -> List[Layer4TrackOutput]:
        cam = camera_override or self.camera
        has_active = any(
            t.state in (TrackState.CANDIDATE, TrackState.CONFIRMED, TrackState.STATIC_SUSPECT)
            for t in self.layer4.tracks
        )
        H, W = img_bgr.shape[:2]
        allow_miss = int(self.adaptive_cfg.roi_allow_miss_frames) if self.adaptive_cfg is not None else 0
        dsnt_min_hits = int(self.adaptive_cfg.dsnt_track_min_hits) if self.adaptive_cfg is not None else 3
        roi_inc_cand = bool(self.adaptive_cfg.roi_include_candidates) if self.adaptive_cfg is not None else False
        roi_boxes: List[List[float]] = []
        dsnt_tracks: List[Tuple[List[float], float, float, float]] = []
        for t in self.layer4.tracks:
            if t.last_det is None:
                continue
            is_conf = t.state == TrackState.CONFIRMED
            if (not is_conf) and not (
                roi_inc_cand and t.state in (TrackState.CANDIDATE, TrackState.STATIC_SUSPECT)
            ):
                continue
            if t.misses <= allow_miss:
                b = [float(v) for v in t.last_det.box_xyxy]
                vx = getattr(t, "vx", None)
                vy = getattr(t, "vy", None)
                if (
                    t.misses > 0
                    and vx is not None
                    and vy is not None
                    and math.hypot(float(vx), float(vy)) >= float(self.layer4.cfg.vel_2d_deadband_px)
                ):
                    bw, bh = max(1.0, b[2] - b[0]), max(1.0, b[3] - b[1])
                    bmax = max(bw, bh)
                    dx = float(np.clip(float(vx) * t.misses, -0.5 * bmax, 0.5 * bmax))
                    dy = float(np.clip(float(vy) * t.misses, -0.5 * bmax, 0.5 * bmax))
                    nx1 = float(np.clip(b[0] + dx, 0.0, max(0.0, W - bw)))
                    ny1 = float(np.clip(b[1] + dy, 0.0, max(0.0, H - bh)))
                    b = [nx1, ny1, float(min(W, nx1 + bw)), float(min(H, ny1 + bh))]
                else:
                    b = [
                        float(np.clip(b[0], 0.0, W)),
                        float(np.clip(b[1], 0.0, H)),
                        float(np.clip(b[2], 0.0, W)),
                        float(np.clip(b[3], 0.0, H)),
                    ]
                roi_boxes.append(b)
            if is_conf and t.misses == 0 and t.hits >= dsnt_min_hits:
                dsnt_tracks.append(
                    (
                        list(t.last_det.box_xyxy),
                        float(t.last_det.kx),
                        float(t.last_det.ky),
                        float(t.last_det.conf),
                        t.last_det.dsnt_ood_bias_xy,
                    )
                )
        l1_conf_thr = (
            float(self.layer4.cfg.dual_low_conf)
            if self.layer4.cfg.enable_dual_threshold
            else self.conf_thr
        )
        rejected_static_boxes = [
            list(t.last_det.box_xyxy)
            for t in self.layer4.tracks
            if t.state == TrackState.REJECTED_STATIC and t.last_det is not None
        ]
        dets = self.detect_layer1_adaptive(
            img_bgr,
            has_active_track=has_active,
            conf_thr=l1_conf_thr,
            roi_track_boxes=roi_boxes or None,
            dsnt_tracks=dsnt_tracks or None,
            rejected_static_boxes=rejected_static_boxes or None,
            camera=cam,
        )
        gncc: Optional[float] = getattr(self, "_last_detect_gncc", None)
        if self.foreground_gate is not None and dets and not getattr(self, "_last_detect_fg_checked", False):
            dets, _ = self.foreground_gate.filter_detections(img_bgr, dets)
            gncc = self.foreground_gate.last_global_ncc
        if self.roi_verifier is not None and dets:
            dets, _ = self.roi_verifier.filter_detections(img_bgr, dets)
        if dets:
            dets = self.layer4.condition_detections(
                dets,
                frame_bgr=img_bgr,
                image_size=(W, H),
                K=cam.K,
                n_cam=cam.floor_normal(),
                dist_coeffs=cam.dist_coeffs,
            )
        if not dets and self.adaptive_gate is not None:
            self.adaptive_gate.cooldown_left = 0
        dyn_hbg = getattr(self, "dynamic_hbg_updater", None)
        if dyn_hbg is not None:
            if dets:
                new_prior = dyn_hbg.check_and_refresh_on_fire(
                    img_bgr, dets, current_prior=self.elevation_prior
                )
                if new_prior is not None:
                    self._hot_swap_elevation_prior(new_prior)
            else:
                new_prior = dyn_hbg.observe_idle_frame(img_bgr, has_active_track=has_active)
                if new_prior is not None:
                    self._hot_swap_elevation_prior(new_prior)
                    if self.foreground_gate is not None:
                        self.foreground_gate.reseed(img_bgr)
        outputs = self.layer4.step(
            detections=dets,
            frame_bgr=img_bgr,
            image_size=(W, H),
            K=cam.K,
            n_cam=cam.floor_normal(),
            height_m=cam.height_m,
            R_world_to_camera=cam.R_world_to_camera,
            camera_position=cam.camera_position,
            dist_coeffs=cam.dist_coeffs,
            scan_skipped=getattr(self, "_last_scan_skipped", False),
            preconditioned=True,
            has_static_bg=(self.foreground_gate is not None),
        )
        if self.foreground_gate is not None and self.foreground_gate.cfg.ema_enabled:
            active_boxes = [d.box_xyxy for d in dets] + [
                t.last_det.box_xyxy
                for t in self.layer4.tracks
                if t.state in (TrackState.CANDIDATE, TrackState.CONFIRMED) and t.last_det is not None
            ]
            m_mask = self.adaptive_gate.last_motion_mask if self.adaptive_gate is not None else None
            self.foreground_gate.update(
                img_bgr,
                active_boxes=active_boxes,
                motion_mask=m_mask,
                global_ncc=gncc,
            )
        return outputs

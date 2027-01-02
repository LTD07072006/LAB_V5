"""
Layer 4 — Temporal Multi-Target Tracking, Anti-Static-FP Flicker Gate & Per-Track 3D Stabilization
for the 4-Layer 1-Camera CCTV 3D Fire Localization Architecture.

Capabilities (< 1 ms/frame CPU, pure NumPy + OpenCV):
  1. Multi-Target Data Association: Hungarian matching (with pure-NumPy greedy fallback)
     combining IoU and normalized BASE keypoint distance.
  2. 4-State Track Lifecycle + Provisional Routing:
       CANDIDATE -> CONFIRMED <-> STATIC_SUSPECT -> REJECTED_STATIC / LOST
     - Blocks 100% of 1-frame transient FPs (min_hits >= 2).
     - Supports zero-latency `provisional` 3D localization on high-confidence first observations
       (conf >= provisional_conf) with warm-start into confirmed tracking on frame 2.
  3. Dual-Cue Anti-Static-FP Flicker Gate:
     - Background-noise-calibrated ROI pixel flicker (MAD inside ROI minus border sensor noise MAD).
     - Bright-core area coefficient of variation (CV) and flame top-edge jitter.
     - Bbox normalized stability and confidence volatility.
     - Automatically IR/grayscale-safe (uses luminance + geometry on night IR scenes).
     - Recoverable: if a suspected static object suddenly flares/flickers, it immediately re-confirms.
  4. Per-Track 3D Stabilization:
     - Independent `CCTVGroundPlaneLocalizer` state per track (no cross-fire interference).
     - Running-median locking of `elev_prob` & `z_elev_m` to suppress floor<->elevated jitter.
     - Analytical Jacobian sensitivity-weighted 3D EMA + Jump Outlier Gate (`jump_gate_m`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from anisotropic_3d_filter import _EYE3, _inv_spd_3x3, ensure_spd
from cctv_geometry_3d import (
    CCTVDirectLiftingHead,
    CCTVGroundPlaneLocalizer,
    CCTVLocation3D,
    _has_distortion,
    _undistort_pixel,
    floor_normal_from_tilt,
)
from conformal_3d_ellipsoid import (
    DEFAULT_CONFORMAL_V2_PATH,
    DtACIConformal3D,
    MondrianConformal3DCalibrator,
    classify_conformal_stratum,
)
from pfire_bridge import (
    DualBranchFireSemantics,
    PFire2DOutlierGuard,
    PFireAdaptiveCorrector,
    clamp_pfire_to_footprint,
    compute_parallel_pfire_branch,
    is_above_horizon_ceiling_light,
)

try:
    from scipy.optimize import linear_sum_assignment as _hungarian
except Exception:  # pragma: no cover
    _hungarian = None


class TrackState(Enum):
    CANDIDATE = "candidate"
    CONFIRMED = "confirmed"
    STATIC_SUSPECT = "static_suspect"
    REJECTED_STATIC = "rejected_static"
    LOST = "lost"


@dataclass
class Layer1Detection:
    """Single 2D fire detection from Layer 1 (FireBase-YOLO26n-Pose)."""
    box_xyxy: List[float]
    conf: float
    kx: float
    ky: float
    kpt_vis: float = 1.0
    cov_2d_px: Optional[np.ndarray] = None
    dsnt_ood_bias_xy: Optional[Tuple[float, float]] = None


@dataclass
class FlickerMetrics:
    """Per-track temporal motion & flicker evidence over the recent window."""
    sample_count: int = 0
    roi_mad: float = 0.0             # Raw mean abs pixel diff inside ROI [0..255]
    border_mad: float = 0.0          # Sensor/compression noise floor outside ROI [0..255]
    excess_flicker_mad: float = 0.0  # max(0, roi_mad - border_mad)
    bright_area_cv: float = 0.0      # Coefficient of variation of bright-core area
    bbox_std_norm: float = 0.0       # Std of [x1,y1,x2,y2] normalized by bbox diagonal
    top_edge_jitter_norm: float = 0.0  # Std of flame top y1 normalized by bbox height
    conf_std: float = 0.0
    is_ir_gray: bool = False
    is_static_like: bool = False


@dataclass
class Layer4TrackOutput:
    """Published per-frame output for one active fire track."""
    track_id: int
    state: TrackState
    route: str  # "confirmed" | "provisional" | "pending" | "static_suspect" | "rejected_static" | "coasting"
    alert: bool
    detection: Optional[Layer1Detection]
    location_3d: Optional[CCTVLocation3D]
    xyz_world: Optional[np.ndarray]
    flicker: FlickerMetrics
    hits: int
    age: int
    misses: int
    velocity_3d_mps: Optional[np.ndarray] = None
    dual_branch: Optional[DualBranchFireSemantics] = None
    dtaci_alpha_t: Optional[float] = None
    dtaci_q_t: Optional[float] = None
    ellipsoid_radii_m: Optional[Tuple[float, float, float]] = None
    ellipsoid_vol_m3: Optional[float] = None


@dataclass
class Layer4Config:
    # Matching
    iou_threshold: float = 0.25
    kpt_dist_diag_ratio: float = 0.75  # Fallback match if BASE keypoint stays within 0.75 * diag
    # Lifecycle
    min_hits: int = 2
    max_miss: int = 5
    coast_min_hits: int = 4             # Only established tracks (hits >= 4) fire alert=True while coasting
    max_coast_alert_frames: int = 2     # Cap coasting alert duration (track stays alive up to max_miss for ID continuity)
    provisional_conf: Optional[float] = 0.75
    warm_start_3d: bool = True
    # Anti-static-FP flicker gate
    enable_static_filter: bool = True
    flicker_window: int = 6
    static_min_frames: int = 5         # Wait >= 5 frames before judging static
    static_reject_frames: int = 8      # Reject as static FP after >= 8 consecutive static frames
    static_max_conf: float = 0.995     # Even high-conf static LEDs (e.g. test_978 @0.983) are checked
    static_excess_mad_thr: float = 2.2       # Excess pixel diff below this -> no pixel flicker
    static_bright_cv_thr: float = 0.08       # Bright-core area variation below this -> steady lamp
    static_bbox_std_thr: float = 0.025       # Normalized bbox std below this -> frozen box
    static_top_jitter_thr: float = 0.028     # Normalized flame-tip y1 jitter below this -> no dancing flame
    static_conf_std_thr: float = 0.08        # Confidence fluctuation ceiling under sensor/JPEG noise
    static_rescue_mad_thr: float = 4.5       # Schmitt-trigger hysteresis: require clear flare to re-confirm
    static_rescue_bbox_thr: float = 0.045    # Or clear box growth/motion to re-confirm
    # 3D Stabilization per track
    jump_gate_m: Optional[float] = 0.85
    jump_confirm_frames: int = 2
    ema_alpha: float = 0.65
    elev_median_window: int = 5
    plane_rel_sigma: float = 1.4
    fps: float = 10.0
    temporal_3d_mode: str = "anisotropic_info"
    aniso_filter_cfg: Optional[object] = None
    conformal_alpha: float = 0.05
    calib_cov: Optional[np.ndarray] = None
    sigma_f_rel: float = 0.0
    # SAM_Experiment p_fire bridge options
    enable_pfire_footprint_clamp: bool = True
    pfire_bottom_ratio: float = 0.35
    enable_horizon_ceiling_filter: bool = True
    enable_pfire_2d_jump_guard: bool = True
    pfire_max_2d_jump_px: float = 28.0
    pfire_max_frame_diff: float = 25.0
    enable_parallel_pfire_branch: bool = True
    # Dual-threshold M-of-N confirmation (ByteTrack-style)
    enable_dual_threshold: bool = False
    dual_high_conf: float = 0.50
    dual_low_conf: float = 0.22
    confirm_window: int = 4
    candidate_max_miss: int = 2
    # IR-safe smoke-vs-flame core veto
    enable_smoke_core_veto: bool = False
    smoke_veto_max_conf: float = 0.85
    smoke_veto_min_peak_luma: float = 195.0
    smoke_veto_min_warm_frac: float = 0.005
    # P10: 3D Mahalanobis + depth-scale multi-fire association
    enable_3d_mahal_matching: bool = False
    mahal_3d_weight: float = 0.35
    scale_log_weight: float = 0.45
    mahal_3d_gate: float = 3.5
    mahal_3d_hard_reject: float = 8.0
    mahal_3d_reg_m: float = 0.20
    mahal_3d_miss_q_m: float = 0.15
    # Phase Q4: Live SR-AC3D + Unsupervised NIS DtACI
    enable_sr_ac3d: bool = False
    enable_dtaci: bool = False
    dtaci_alpha: float = 0.05
    # Track-ROI 2D velocity EMA
    vel_2d_ema_alpha: float = 0.35
    vel_2d_miss_decay: float = 0.55
    vel_2d_max_diag_ratio: float = 0.35
    vel_2d_max_px_per_frame: float = 80.0
    vel_2d_deadband_px: float = 1.5
    # No-static-BG pre-confirmation & optical-flow gate (dormant when has_static_bg=True)
    no_bg_min_hits: int = 5
    no_bg_confirm_window: int = 8
    no_bg_candidate_max_miss: int = 1
    no_bg_enable_motion_gate: bool = True
    no_bg_min_flow_ratio: float = 1.20
    no_bg_max_rel_fy: float = 0.05
    no_bg_min_flow_samples: int = 2
    no_bg_reject_fail_streak: int = 6

    @classmethod
    def production_cctv(
        cls,
        calib_cov: Optional[np.ndarray] = None,
        enable_p9_smoke_recall: bool = True,
        sigma_f_rel: float = 0.0,
        **overrides,
    ) -> "Layer4Config":
        """Recommended production preset enabling 3D Mahalanobis matching (and optional P9 guards)."""
        kw = dict(
            calib_cov=calib_cov,
            sigma_f_rel=float(max(0.0, sigma_f_rel)),
            enable_3d_mahal_matching=True,
            enable_dual_threshold=bool(enable_p9_smoke_recall),
            enable_smoke_core_veto=bool(enable_p9_smoke_recall),
        )
        kw.update(overrides)
        return cls(**kw)

    @classmethod
    def production_cctv_q4(
        cls,
        calib_cov: Optional[np.ndarray] = None,
        enable_p9_smoke_recall: bool = True,
        sigma_f_rel: float = 0.0,
        dtaci_alpha: float = 0.05,
        **overrides,
    ) -> "Layer4Config":
        """Phase Q4 production preset enabling 3D Mahalanobis matching + SR-AC3D + live DtACI."""
        kw = dict(
            calib_cov=calib_cov,
            sigma_f_rel=float(max(0.0, sigma_f_rel)),
            enable_3d_mahal_matching=True,
            enable_dual_threshold=bool(enable_p9_smoke_recall),
            enable_smoke_core_veto=bool(enable_p9_smoke_recall),
            enable_sr_ac3d=True,
            enable_dtaci=True,
            dtaci_alpha=float(dtaci_alpha),
            conformal_alpha=float(dtaci_alpha),
        )
        kw.update(overrides)
        return cls(**kw)


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 1e-9 else 0.0


def check_flame_core_luma(
    frame_bgr: np.ndarray,
    box_xyxy: Sequence[float],
    min_peak_luma: float = 195.0,
    min_warm_frac: float = 0.005,
) -> Tuple[bool, Dict[str, float]]:
    """
    Lightweight IR-safe flame-core luminance & warm-pixel check (< 0.2 ms CPU).
    Rejects cool gray smoke / dark false-positive boxes while bypassing empty,
    tiny (< 4 px), or grayscale/IR ROIs fail-safe.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return True, {"empty_bypass": 1.0}
    H, W = frame_bgr.shape[:2]
    x1 = max(0, min(W, int(round(float(box_xyxy[0])))))
    y1 = max(0, min(H, int(round(float(box_xyxy[1])))))
    x2 = max(0, min(W, int(round(float(box_xyxy[2])))))
    y2 = max(0, min(H, int(round(float(box_xyxy[3])))))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return True, {"empty_bypass": 1.0}

    if frame_bgr.ndim < 3 or frame_bgr.shape[2] < 3:
        return True, {"ir_bypass": 1.0, "chroma": 0.0}

    roi = frame_bgr[y1:y2, x1:x2]
    b = roi[..., 0].astype(np.float32)
    g = roi[..., 1].astype(np.float32)
    r = roi[..., 2].astype(np.float32)
    chroma = float(np.mean(np.abs(r - g) + np.abs(g - b)))
    if chroma < 8.0:
        return True, {"ir_bypass": 1.0, "chroma": chroma}

    gray = 0.114 * b + 0.587 * g + 0.299 * r
    flat_gray = gray.ravel()
    k98 = int(0.98 * (flat_gray.size - 1))
    v_peak = float(np.partition(flat_gray, k98)[k98])
    warm_or_white = ((r >= 180.0) & ((r - b) >= 35.0)) | (gray >= 238.0)
    warm_frac = float(np.mean(warm_or_white))
    stats = {"chroma": chroma, "v_peak": v_peak, "warm_frac": warm_frac}
    ok = (v_peak >= float(min_peak_luma)) and (warm_frac >= float(min_warm_frac))
    return ok, stats


def extract_roi_signature(
    frame_bgr: np.ndarray,
    box_xyxy: Sequence[float],
    patch_size: int = 32,
) -> Optional[dict]:
    """
    Extract lightweight luminance/HSV patch inside ROI plus a thin outer border ring
    to measure background sensor/JPEG noise independently of flame flicker.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    H, W = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None

    roi = frame_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    patch_gray = cv2.resize(gray, (patch_size, patch_size), interpolation=cv2.INTER_AREA).astype(np.float32)

    # Check if frame/ROI is grayscale/IR
    b_ch, g_ch, r_ch = roi[..., 0].astype(np.int16), roi[..., 1].astype(np.int16), roi[..., 2].astype(np.int16)
    chroma_diff = float(np.mean(np.abs(r_ch - g_ch) + np.abs(g_ch - b_ch)))
    is_ir = chroma_diff < 8.0

    # Bright-core ratio (adaptive threshold relative to ROI 90th percentile or >= 190)
    bright_thr = max(180.0, float(np.percentile(patch_gray, 75)))
    bright_ratio = float((patch_gray >= bright_thr).mean())

    # Outer border ring (expanded by 35% of box size, masked out inside ROI) for noise floor estimation
    bw, bh = x2 - x1, y2 - y1
    pad_x = max(8, int(round(0.35 * bw)))
    pad_y = max(8, int(round(0.35 * bh)))
    ox1, oy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    ox2, oy2 = min(W, x2 + pad_x), min(H, y2 + pad_y)
    outer_gray = cv2.cvtColor(frame_bgr[oy1:oy2, ox1:ox2], cv2.COLOR_BGR2GRAY)
    outer_patch = cv2.resize(outer_gray, (patch_size, patch_size), interpolation=cv2.INTER_AREA).astype(np.float32)

    # Build binary mask of border ring in resized outer_patch coordinates
    ow, oh = max(1, ox2 - ox1), max(1, oy2 - oy1)
    ix1 = int(np.floor((x1 - ox1) / ow * patch_size))
    iy1 = int(np.floor((y1 - oy1) / oh * patch_size))
    ix2 = int(np.ceil((x2 - ox1) / ow * patch_size))
    iy2 = int(np.ceil((y2 - oy1) / oh * patch_size))
    ring_mask = np.ones((patch_size, patch_size), dtype=bool)
    ring_mask[max(0, iy1):min(patch_size, iy2), max(0, ix1):min(patch_size, ix2)] = False
    if not np.any(ring_mask):
        ring_mask = np.ones((patch_size, patch_size), dtype=bool)

    return {
        "patch_gray": patch_gray,
        "outer_patch": outer_patch,
        "ring_mask": ring_mask,
        "bright_ratio": bright_ratio,
        "is_ir": is_ir,
        "anchor_box": (x1, y1, x2, y2),
    }


def _measure_no_bg_roi_flow(
    prev_bgr: np.ndarray,
    cur_bgr: np.ndarray,
    box_xyxy: Sequence[float],
    sz: int = 36,
) -> Optional[Tuple[float, float, float]]:
    """
    Lightweight camera-pan-invariant Farneback optical-flow check for no-static-BG mode.
    Returns (mean_rel_fy, mean_rel_mag, mean_bg_mag), or None on invalid/duplicate frames.
    """
    if prev_bgr is None or cur_bgr is None or prev_bgr.size == 0 or cur_bgr.size == 0:
        return None
    if prev_bgr.shape[:2] != cur_bgr.shape[:2]:
        return None
    H, W = cur_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    # 1.4x expanded crop clipped to image bounds
    ex1 = max(0, int(np.floor(cx - 0.7 * bw)))
    ey1 = max(0, int(np.floor(cy - 0.7 * bh)))
    ex2 = min(W, int(np.ceil(cx + 0.7 * bw)))
    ey2 = min(H, int(np.ceil(cy + 0.7 * bh)))
    if ex2 - ex1 < 6 or ey2 - ey1 < 6:
        return None

    c0 = prev_bgr[ey1:ey2, ex1:ex2]
    c1 = cur_bgr[ey1:ey2, ex1:ex2]
    g0 = cv2.cvtColor(c0, cv2.COLOR_BGR2GRAY) if c0.ndim == 3 else c0
    g1 = cv2.cvtColor(c1, cv2.COLOR_BGR2GRAY) if c1.ndim == 3 else c1
    g0 = cv2.resize(g0, (sz, sz), interpolation=cv2.INTER_AREA)
    g1 = cv2.resize(g1, (sz, sz), interpolation=cv2.INTER_AREA)

    # Skip duplicate frames (e.g. 15fps-in-30fps streams)
    if float(np.mean(cv2.absdiff(g1, g0))) < 0.5:
        return None

    flow = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 2, 7, 2, 5, 1.1, 0)
    fx = flow[..., 0]
    fy = flow[..., 1]

    # Outer ring (border 4 px on 36x36) median flow subtracted for camera-pan invariance
    border = min(4, max(1, sz // 6))
    ring_mask = np.ones((sz, sz), dtype=bool)
    ring_mask[border : sz - border, border : sz - border] = False
    inner_mask = ~ring_mask
    if not np.any(ring_mask) or not np.any(inner_mask):
        return None

    bg_fx = float(np.median(fx[ring_mask]))
    bg_fy = float(np.median(fy[ring_mask]))
    rel_fx = fx[inner_mask] - bg_fx
    rel_fy = fy[inner_mask] - bg_fy
    mean_rel_fy = float(np.mean(rel_fy))
    mean_rel_mag = float(np.mean(np.hypot(rel_fx, rel_fy)))
    mean_bg_mag = float(np.mean(np.hypot(fx[ring_mask], fy[ring_mask])))
    return mean_rel_fy, mean_rel_mag, mean_bg_mag


def _match_detections_to_tracks(
    detections: List[Layer1Detection],
    tracks: List["_FireTrack"],
    iou_thr: float,
    kpt_dist_diag_ratio: float,
    cfg: Optional[Layer4Config] = None,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    if not detections or not tracks:
        return [], list(range(len(detections))), list(range(len(tracks)))

    use_3d = cfg is not None and bool(cfg.enable_3d_mahal_matching)
    n_det, n_trk = len(detections), len(tracks)
    cost = np.full((n_det, n_trk), 1e3, dtype=np.float64)
    valid = np.zeros((n_det, n_trk), dtype=bool)

    for i, d in enumerate(detections):
        db = d.box_xyxy
        diag_d = float(np.hypot(max(1.0, db[2] - db[0]), max(1.0, db[3] - db[1]))) if use_3d else 0.0
        for j, t in enumerate(tracks):
            tb = t.last_det.box_xyxy
            iou = bbox_iou(db, tb)
            bw = max(1.0, tb[2] - tb[0])
            bh = max(1.0, tb[3] - tb[1])
            diag = float(np.hypot(bw, bh))
            kpt_dist = float(np.hypot(d.kx - t.last_det.kx, d.ky - t.last_det.ky))
            kpt_norm = kpt_dist / max(diag, 10.0)

            if not use_3d:
                if iou >= iou_thr or kpt_norm <= kpt_dist_diag_ratio:
                    valid[i, j] = True
                    # Lower cost = higher IoU + closer BASE keypoint
                    cost[i, j] = (1.0 - iou) + 0.35 * min(kpt_norm, 2.0)
                continue

            # 3D Mahalanobis + depth-scale consistency association
            s_log = abs(float(np.log(max(diag_d, 4.0) / max(diag, 4.0))))
            base_2d_cost = (1.0 - iou) + 0.35 * min(kpt_norm, 2.0)
            scale_cost = cfg.scale_log_weight * min(s_log, 2.0)

            loc_3d = t.last_loc_3d
            xyz_d = None
            if loc_3d is not None and loc_3d.xyz_cam is not None and t.localizer is not None:
                plane_height_m = float(loc_3d.z_elev_m)
                xyz_d, _ = t.localizer.intersect_plane(d.kx, d.ky, plane_height_m=plane_height_m)

            if xyz_d is not None:
                xyz_ref = np.asarray(loc_3d.xyz_cam, dtype=np.float64)
                cov_base = (
                    np.asarray(loc_3d.cov_3d_m, dtype=np.float64)
                    if loc_3d.cov_3d_m is not None
                    else (0.5 ** 2) * _EYE3
                )
                reg_var = float(cfg.mahal_3d_reg_m) ** 2 + float(t.misses) * (float(cfg.mahal_3d_miss_q_m) ** 2)
                S_t = ensure_spd(cov_base + reg_var * _EYE3)
                diff = xyz_d - xyz_ref
                quad = float(diff @ _inv_spd_3x3(S_t) @ diff)
                d_m3 = float(np.sqrt(max(0.0, quad)))

                is_valid = (
                    (iou >= iou_thr)
                    or (kpt_norm <= kpt_dist_diag_ratio)
                    or (d_m3 <= cfg.mahal_3d_gate)
                ) and not (d_m3 > cfg.mahal_3d_hard_reject and iou < 0.15)
                if is_valid:
                    valid[i, j] = True
                    cost[i, j] = base_2d_cost + cfg.mahal_3d_weight * min(d_m3 / 3.0, 2.5) + scale_cost
            else:
                if iou >= iou_thr or kpt_norm <= kpt_dist_diag_ratio:
                    valid[i, j] = True
                    cost[i, j] = base_2d_cost + scale_cost

    matches: List[Tuple[int, int]] = []
    if _hungarian is not None:
        r_idx, c_idx = _hungarian(cost)
        for r, c in zip(r_idx, c_idx):
            if valid[r, c]:
                matches.append((int(r), int(c)))
    else:
        # Pure-NumPy greedy fallback sorted by ascending cost
        pairs = [(cost[i, j], i, j) for i in range(n_det) for j in range(n_trk) if valid[i, j]]
        pairs.sort(key=lambda x: x[0])
        used_d, used_t = set(), set()
        for _, i, j in pairs:
            if i not in used_d and j not in used_t:
                matches.append((i, j))
                used_d.add(i)
                used_t.add(j)

    matched_d = {i for i, _ in matches}
    matched_t = {j for _, j in matches}
    unmatched_d = [i for i in range(n_det) if i not in matched_d]
    unmatched_t = [j for j in range(n_trk) if j not in matched_t]
    return matches, unmatched_d, unmatched_t


class _FireTrack:
    """Internal stateful representation for a single tracked fire source."""

    def __init__(
        self,
        track_id: int,
        det: Layer1Detection,
        frame_idx: int,
        cfg: Layer4Config,
        localizer: Optional[CCTVGroundPlaneLocalizer] = None,
    ):
        self.track_id = int(track_id)
        self.cfg = cfg
        self.state = TrackState.CANDIDATE
        self.last_det = det
        self.created_frame = frame_idx
        self.last_seen_frame = frame_idx
        self.age = 1
        self.hits = 1
        self.misses = 0
        self.static_streak = 0
        self.vx: float = 0.0
        self.vy: float = 0.0
        self._no_bg_flow_hist: Deque[Tuple[float, float, float]] = deque(maxlen=12)
        self._no_bg_fail_streak: int = 0
        self.flicker = FlickerMetrics()

        # Rolling history buffers
        win = max(3, cfg.flicker_window)
        self.det_hist: Deque[Layer1Detection] = deque(maxlen=win)
        self.roi_hist: Deque[dict] = deque(maxlen=win)
        self.pfire_hist: Deque[Tuple[float, float]] = deque(maxlen=win)
        self.foot_hist: Deque[Tuple[float, float]] = deque(maxlen=win)
        self.hit_frame_hist: Deque[int] = deque(
            maxlen=max(8, cfg.confirm_window + 2, cfg.no_bg_confirm_window + 2)
        )
        self.hit_frame_hist.append(frame_idx)
        self.last_dual_branch: Optional[DualBranchFireSemantics] = None
        self.det_hist.append(det)
        # Fixed integer pixel anchor for shift-free flicker measurement on tiny ROIs
        self._roi_anchor_box: List[float] = list(det.box_xyxy)

        # Per-track 3D localizer & 2D jump guard
        self.localizer = localizer
        self.pfire_2d_guard = PFire2DOutlierGuard(
            max_jump_px=cfg.pfire_max_2d_jump_px,
            max_frame_diff=cfg.pfire_max_frame_diff,
            confirm_jump_frames=cfg.jump_confirm_frames,
        ) if cfg.enable_pfire_2d_jump_guard else None
        self._last_accepted_cov_2d_px: Optional[np.ndarray] = (
            np.asarray(det.cov_2d_px, dtype=np.float64).reshape(2, 2).copy()
            if det.cov_2d_px is not None
            else None
        )
        self.last_loc_3d: Optional[CCTVLocation3D] = None
        self.last_xyz_world: Optional[np.ndarray] = None
        self.velocity_3d_mps: Optional[np.ndarray] = None
        self._provisional_obs: Optional[tuple] = None
        self.dtaci: Optional[DtACIConformal3D] = (
            DtACIConformal3D(
                localizer.conformal_calibrator,
                alpha=float(cfg.dtaci_alpha),
            )
            if (
                cfg.enable_dtaci
                and localizer is not None
                and localizer.conformal_calibrator is not None
            )
            else None
        )
        self.last_dtaci_alpha_t: Optional[float] = None
        self.last_dtaci_q_t: Optional[float] = None

    def _compute_flicker_metrics(self) -> FlickerMetrics:
        n_det = len(self.det_hist)
        m = FlickerMetrics(sample_count=n_det)
        if n_det < 2:
            return m

        boxes = np.array([d.box_xyxy for d in self.det_hist], dtype=np.float64)
        confs = np.array([d.conf for d in self.det_hist], dtype=np.float64)
        mean_bw = max(1.0, float(np.mean(boxes[:, 2] - boxes[:, 0])))
        mean_bh = max(1.0, float(np.mean(boxes[:, 3] - boxes[:, 1])))
        # Floor denominator at 48px so 0.5px YOLO quantization jitter on tiny 15px LEDs doesn't look like flame motion
        mean_diag = max(48.0, float(np.hypot(mean_bw, mean_bh)))

        m.bbox_std_norm = float(np.mean(np.std(boxes, axis=0)) / mean_diag)
        m.top_edge_jitter_norm = float(np.std(boxes[:, 1]) / max(32.0, mean_bh))
        m.conf_std = float(np.std(confs))

        if len(self.roi_hist) >= 2:
            roi_diffs, border_diffs, brights = [], [], []
            ir_flags = []
            hist_list = list(self.roi_hist)
            for idx in range(len(hist_list)):
                brights.append(hist_list[idx]["bright_ratio"])
                ir_flags.append(hist_list[idx]["is_ir"])
                if idx > 0:
                    prev, curr = hist_list[idx - 1], hist_list[idx]
                    roi_diffs.append(float(np.mean(np.abs(curr["patch_gray"] - prev["patch_gray"]))))
                    mask = curr["ring_mask"] & prev["ring_mask"]
                    if np.any(mask):
                        bdiff = float(np.mean(np.abs(curr["outer_patch"][mask] - prev["outer_patch"][mask])))
                    else:
                        bdiff = 0.0
                    border_diffs.append(bdiff)

            m.roi_mad = float(np.mean(roi_diffs)) if roi_diffs else 0.0
            m.border_mad = float(np.mean(border_diffs)) if border_diffs else 0.0
            m.excess_flicker_mad = max(0.0, m.roi_mad - m.border_mad)
            mean_b = float(np.mean(brights))
            m.bright_area_cv = float(np.std(brights) / max(mean_b, 1e-4))
            m.is_ir_gray = bool(np.mean(ir_flags) >= 0.5)

            # Static-object signature: BOTH geometry AND pixel interior are frozen
            geom_frozen = (
                m.bbox_std_norm < self.cfg.static_bbox_std_thr
                and m.top_edge_jitter_norm < self.cfg.static_top_jitter_thr
                and m.conf_std < self.cfg.static_conf_std_thr
            )
            pixel_frozen = (
                m.excess_flicker_mad < self.cfg.static_excess_mad_thr
                and m.bright_area_cv < self.cfg.static_bright_cv_thr
            )
            m.is_static_like = geom_frozen and pixel_frozen
        else:
            # Frame-only mode (no RGB frames passed): never judge pixel flicker without pixels
            m.is_static_like = False

        return m

    def _localize_3d(
        self,
        det: Layer1Detection,
        image_size: Optional[Tuple[int, int]],
        K: Optional[np.ndarray],
        n_cam: Optional[np.ndarray],
        height_m: Optional[float],
        R_world_to_camera: Optional[np.ndarray],
        camera_position: Optional[np.ndarray],
        use_temporal_filter: bool,
        frame_bgr: Optional[np.ndarray] = None,
        dist_coeffs: Optional[Sequence[float]] = None,
        dt_frames: Optional[int] = None,
    ) -> Tuple[Optional[CCTVLocation3D], Optional[np.ndarray]]:
        if self.localizer is None or image_size is None:
            return None, None

        # Update dynamic camera params if provided per frame
        if K is not None:
            self.localizer.K = np.asarray(K, dtype=np.float64)
        if height_m is not None:
            self.localizer.height_m = float(height_m)
        if n_cam is not None:
            n = np.asarray(n_cam, dtype=np.float64)
            self.localizer.n_cam = n / np.linalg.norm(n)
        if dist_coeffs is not None:
            self.localizer.dist_coeffs = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)

        # Step 1: Run Layer 3 localization (with closed-loop Sigma_2D if provided by DSNT!)
        had_kalman_state = (
            use_temporal_filter
            and self.localizer._aniso_filter is not None
            and self.localizer._aniso_filter.state_xyz is not None
        )
        steps = max(1, int(dt_frames)) if dt_frames is not None else max(1, self.misses + 1)
        dt_sec = steps / max(self.cfg.fps, 1e-3)
        res = self.localizer.localize(
            det.kx,
            det.ky,
            box_xyxy=det.box_xyxy,
            image_size=image_size,
            use_temporal_filter=use_temporal_filter,
            frame_bgr=frame_bgr,
            cov_2d_px=det.cov_2d_px,
            dt_sec=dt_sec,
        )
        if res is None:
            return None, None

        # Step 1b: Live unsupervised NIS DtACI adaptation (zero GT required at runtime)
        if self.dtaci is not None and res.cov_3d_m is not None:
            stratum = (
                res.conformal_ellipsoid.stratum
                if res.conformal_ellipsoid is not None
                else classify_conformal_stratum(
                    res.source, z_elev_m=res.z_elev_m, elev_prob=res.elev_prob
                )
            )
            eff_dof = (
                3
                if (self.localizer.sigma_f_rel > 0.0 or stratum != "floor")
                else 2
            )
            if (
                had_kalman_state
                and res.mahal_dist is not None
                and np.isfinite(res.mahal_dist)
            ):
                alpha_t = self.dtaci.update_unsupervised_nis(
                    float(res.mahal_dist), dof=eff_dof, group=stratum
                )
            else:
                alpha_t = self.dtaci.current_alpha(group=stratum)
            ell_live = self.dtaci.predict_ellipsoid(
                res.xyz_cam,
                res.cov_3d_m,
                group=stratum,
                effective_dof=eff_dof,
            )
            res.conformal_ellipsoid = ell_live
            self.last_dtaci_alpha_t = float(alpha_t)
            self.last_dtaci_q_t = float(ell_live.q_radius)

        xyz_world = None
        if R_world_to_camera is not None and camera_position is not None:
            R = np.asarray(R_world_to_camera, dtype=np.float64)
            C = np.asarray(camera_position, dtype=np.float64)
            xyz_world = R.T @ res.xyz_cam + C
            if self.last_xyz_world is not None and self.cfg.fps > 0:
                self.velocity_3d_mps = (xyz_world - self.last_xyz_world) / dt_sec
            self.last_xyz_world = xyz_world

        self.last_loc_3d = res
        return res, xyz_world

    def update(
        self,
        det: Layer1Detection,
        frame_idx: int,
        frame_bgr: Optional[np.ndarray],
        image_size: Optional[Tuple[int, int]],
        K: Optional[np.ndarray],
        n_cam: Optional[np.ndarray],
        height_m: Optional[float],
        R_world_to_camera: Optional[np.ndarray],
        camera_position: Optional[np.ndarray],
        is_first: bool = False,
        dist_coeffs: Optional[Sequence[float]] = None,
        has_static_bg: bool = True,
        prev_frame_bgr: Optional[np.ndarray] = None,
    ) -> Layer4TrackOutput:
        missed_before = int(self.misses)
        if not is_first:
            dt_f = max(1, int(frame_idx) - int(self.last_seen_frame))
            pb = self.last_det.box_xyxy
            nb = det.box_xyxy
            prev_cx = 0.5 * (float(pb[0]) + float(pb[2]))
            prev_cy = 0.5 * (float(pb[1]) + float(pb[3]))
            new_cx = 0.5 * (float(nb[0]) + float(nb[2]))
            new_cy = 0.5 * (float(nb[1]) + float(nb[3]))
            inst_vx = (new_cx - prev_cx) / float(dt_f)
            inst_vy = (new_cy - prev_cy) / float(dt_f)
            diag_prev = float(
                np.hypot(
                    max(1.0, float(pb[2]) - float(pb[0])),
                    max(1.0, float(pb[3]) - float(pb[1])),
                )
            )
            v_cap = min(
                float(self.cfg.vel_2d_max_px_per_frame),
                max(12.0, float(self.cfg.vel_2d_max_diag_ratio) * diag_prev),
            )
            speed = float(np.hypot(inst_vx, inst_vy))
            if speed > v_cap and speed > 1e-9:
                scale = v_cap / speed
                inst_vx *= scale
                inst_vy *= scale
            a = float(np.clip(self.cfg.vel_2d_ema_alpha, 0.0, 1.0))
            self.vx = (1.0 - a) * self.vx + a * inst_vx
            self.vy = (1.0 - a) * self.vy + a * inst_vy
            self.last_det = det
            self.last_seen_frame = frame_idx
            self.age += 1
            self.hits += 1
            self.misses = 0
            self.det_hist.append(det)
            self.hit_frame_hist.append(frame_idx)

        # Apply per-track 2D p_fire temporal jump guard BEFORE 3D ray-casting
        det_for_3d = det
        if self.pfire_2d_guard is not None:
            gd = self.pfire_2d_guard.update(det.kx, det.ky, frame_bgr=frame_bgr)
            if gd.replaced:
                # Inflate 2D covariance when holding a stale (gd.kx, gd.ky) instead of
                # copying the current frame's tight covariance onto a held stale point.
                stale_var = float(np.clip(max(36.0, (0.25 * float(gd.jump_px)) ** 2), 36.0, 400.0))
                base_cov = self._last_accepted_cov_2d_px if self._last_accepted_cov_2d_px is not None else det.cov_2d_px
                if base_cov is not None:
                    b = np.asarray(base_cov, dtype=np.float64).reshape(2, 2)
                    inflated_cov = 4.0 * 0.5 * (b + b.T) + stale_var * np.eye(2, dtype=np.float64)
                else:
                    inflated_cov = stale_var * np.eye(2, dtype=np.float64)
                det_for_3d = Layer1Detection(
                    box_xyxy=list(det.box_xyxy), conf=det.conf, kx=gd.kx, ky=gd.ky, kpt_vis=det.kpt_vis,
                    cov_2d_px=inflated_cov,
                )
            elif det.cov_2d_px is not None:
                self._last_accepted_cov_2d_px = np.asarray(det.cov_2d_px, dtype=np.float64).reshape(2, 2).copy()

        if frame_bgr is not None:
            # Keep fixed integer anchor box unless detection genuinely moves > 15% of diagonal;
            # prevents 0.5px YOLO jitter from creating fake pixel-shift flicker on tiny 15x15px LEDs
            ab = self._roi_anchor_box
            diag = max(10.0, float(np.hypot(ab[2] - ab[0], ab[3] - ab[1])))
            shift = float(np.max(np.abs(np.array(det.box_xyxy) - np.array(ab))))
            if shift > 0.15 * diag:
                self._roi_anchor_box = list(det.box_xyxy)
                self.roi_hist.clear()
            sig = extract_roi_signature(frame_bgr, self._roi_anchor_box)
            if sig is not None:
                is_dup = False
                if len(self.roi_hist) > 0:
                    prev_sig = self.roi_hist[-1]
                    patch_diff = float(np.mean(np.abs(sig["patch_gray"] - prev_sig["patch_gray"])))
                    ring_m = sig["ring_mask"] & prev_sig["ring_mask"]
                    if np.any(ring_m):
                        border_diff = float(
                            np.mean(np.abs(sig["outer_patch"][ring_m] - prev_sig["outer_patch"][ring_m]))
                        )
                    else:
                        border_diff = 0.0
                    if patch_diff < 0.3 and border_diff < 0.3:
                        is_dup = True
                if not is_dup:
                    self.roi_hist.append(sig)

        self.flicker = self._compute_flicker_metrics()

        # State transitions
        was_confirmed = self.state == TrackState.CONFIRMED
        if self.state == TrackState.CANDIDATE:
            if not has_static_bg:
                if (
                    self.cfg.no_bg_enable_motion_gate
                    and prev_frame_bgr is not None
                    and frame_bgr is not None
                ):
                    flow_sample = _measure_no_bg_roi_flow(
                        prev_frame_bgr, frame_bgr, det.box_xyxy
                    )
                    if flow_sample is not None:
                        self._no_bg_flow_hist.append(flow_sample)
                win_hits = sum(
                    1
                    for f in self.hit_frame_hist
                    if (frame_idx - f) <= (self.cfg.no_bg_confirm_window - 1)
                )
                if win_hits >= self.cfg.no_bg_min_hits:
                    if (
                        self.cfg.enable_static_filter
                        and len(self.roi_hist) >= 3
                        and self.flicker.is_static_like
                    ):
                        self._no_bg_fail_streak += 1
                    elif self.cfg.no_bg_enable_motion_gate and frame_bgr is not None:
                        if len(self._no_bg_flow_hist) >= self.cfg.no_bg_min_flow_samples:
                            arr_f = np.asarray(self._no_bg_flow_hist, dtype=np.float64)
                            mean_rel_fy = float(np.mean(arr_f[:, 0]))
                            mean_rel_mag = float(np.mean(arr_f[:, 1]))
                            mean_bg_mag = float(np.mean(arr_f[:, 2]))
                            flow_ratio = mean_rel_mag / (mean_bg_mag + 0.05)
                            if (
                                flow_ratio >= self.cfg.no_bg_min_flow_ratio
                                and mean_rel_fy <= self.cfg.no_bg_max_rel_fy
                            ):
                                self.state = TrackState.CONFIRMED
                                self._no_bg_fail_streak = 0
                            else:
                                self._no_bg_fail_streak += 1
                    else:
                        self.state = TrackState.CONFIRMED
                        self._no_bg_fail_streak = 0
                    if (
                        self.state == TrackState.CANDIDATE
                        and self._no_bg_fail_streak >= self.cfg.no_bg_reject_fail_streak
                    ):
                        self.state = TrackState.REJECTED_STATIC
            elif self.cfg.enable_dual_threshold:
                win_hits = sum(
                    1 for f in self.hit_frame_hist
                    if (frame_idx - f) <= (self.cfg.confirm_window - 1)
                )
                if win_hits >= self.cfg.min_hits:
                    self.state = TrackState.CONFIRMED
            elif self.hits >= self.cfg.min_hits:
                self.state = TrackState.CONFIRMED

        # Anti-static-FP evaluation (only when RGB frames are available and track has enough history)
        # In no-static-BG mode, never let pixel-motion strong_flare immediately undo a motion-gate rejection.
        no_bg_motion_rejected = (
            (not has_static_bg)
            and self.state == TrackState.REJECTED_STATIC
            and self._no_bg_fail_streak >= self.cfg.no_bg_reject_fail_streak
        )
        if (
            self.cfg.enable_static_filter
            and frame_bgr is not None
            and self.hits >= self.cfg.static_min_frames
            and det.conf <= self.cfg.static_max_conf
            and not no_bg_motion_rejected
        ):
            geom_flare = (
                self.flicker.bbox_std_norm >= self.cfg.static_rescue_bbox_thr
                or self.flicker.top_edge_jitter_norm >= self.cfg.static_rescue_bbox_thr
            )
            if len(self.roi_hist) < 2:
                # Hold static state across roi_hist.clear() unless geometry alone flares strongly
                if self.state in (TrackState.STATIC_SUSPECT, TrackState.REJECTED_STATIC) and geom_flare:
                    self.static_streak = 0
                    if self.hits >= self.cfg.min_hits:
                        self.state = TrackState.CONFIRMED
            elif self.flicker.is_static_like:
                self.static_streak += 1
                if self.static_streak >= (self.cfg.static_reject_frames - self.cfg.static_min_frames + 1):
                    self.state = TrackState.REJECTED_STATIC
                elif self.state == TrackState.CONFIRMED:
                    self.state = TrackState.STATIC_SUSPECT
            else:
                # Schmitt-trigger hysteresis: require clear flare/motion to rescue REJECTED_STATIC / STATIC_SUSPECT
                strong_flare = (
                    self.flicker.excess_flicker_mad >= self.cfg.static_rescue_mad_thr
                    or geom_flare
                )
                if self.state == TrackState.REJECTED_STATIC:
                    if strong_flare:
                        self.static_streak = 0
                        self.state = TrackState.CONFIRMED
                elif self.state == TrackState.STATIC_SUSPECT:
                    if strong_flare:
                        self.static_streak = 0
                        if self.hits >= self.cfg.min_hits:
                            self.state = TrackState.CONFIRMED
                    else:
                        self.static_streak = max(0, self.static_streak - 1)
                        if self.static_streak == 0 and self.hits >= self.cfg.min_hits:
                            self.state = TrackState.CONFIRMED
                else:
                    self.static_streak = 0

        # Determine routing & 3D localization
        confirmed = self.state == TrackState.CONFIRMED
        provisional = (
            self.state == TrackState.CANDIDATE
            and self.cfg.provisional_conf is not None
            and det.conf >= self.cfg.provisional_conf
        )

        # Warm-start 3D filter on exact frame when provisional promotes to confirmed
        if self.cfg.warm_start_3d and confirmed and not was_confirmed and self._provisional_obs is not None:
            p_det, p_sz, p_K, p_n, p_h, p_R, p_C, p_bgr, p_dist = self._provisional_obs
            if self.localizer is not None:
                self.localizer.reset_track()
            if self.dtaci is not None:
                self.dtaci.reset()
            self._localize_3d(
                p_det, p_sz, p_K, p_n, p_h, p_R, p_C,
                use_temporal_filter=True, frame_bgr=p_bgr, dist_coeffs=p_dist, dt_frames=1,
            )
            self._provisional_obs = None

        loc_3d, xyz_w = None, None
        if confirmed or provisional:
            loc_3d, xyz_w = self._localize_3d(
                det_for_3d, image_size, K, n_cam, height_m, R_world_to_camera, camera_position,
                use_temporal_filter=confirmed,
                frame_bgr=frame_bgr,
                dist_coeffs=dist_coeffs,
                dt_frames=max(1, missed_before + 1),
            )
            if provisional:
                self._provisional_obs = (
                    det_for_3d, image_size, K, n_cam, height_m, R_world_to_camera, camera_position, frame_bgr, dist_coeffs
                )
        else:
            self._provisional_obs = None

        if confirmed:
            route = "confirmed"
            alert = True
        elif provisional:
            route = "provisional"
            alert = False
        elif self.state == TrackState.STATIC_SUSPECT:
            route = "static_suspect"
            alert = False
        elif self.state == TrackState.REJECTED_STATIC:
            route = "rejected_static"
            alert = False
        else:
            route = "pending"
            alert = False

        # Parallel Dual-Branch p_fire optical centroid + metric flame height / severity (lazy when disabled)
        dual: Optional[DualBranchFireSemantics] = None
        if self.cfg.enable_parallel_pfire_branch:
            K_use = K if K is not None else (self.localizer.K if self.localizer is not None else None)
            n_use = n_cam if n_cam is not None else (self.localizer.n_cam if self.localizer is not None else None)
            h_use = height_m if height_m is not None else (self.localizer.height_m if self.localizer is not None else None)
            dual = compute_parallel_pfire_branch(
                frame_bgr=frame_bgr,
                box_xyxy=det_for_3d.box_xyxy,
                flame_foot_xy=(det_for_3d.kx, det_for_3d.ky),
                xyz_cam=loc_3d.xyz_cam if loc_3d is not None else None,
                K=K_use,
                n_cam=n_use,
                height_m=h_use,
            )
            self.pfire_hist.append(dual.p_fire_2d)
            self.foot_hist.append(dual.flame_foot_2d)
            if len(self.pfire_hist) >= 3:
                p_arr = np.asarray(self.pfire_hist, dtype=np.float64)
                f_arr = np.asarray(self.foot_hist, dtype=np.float64)
                p_std = float(np.linalg.norm(np.std(p_arr, axis=0)))
                f_std = float(np.linalg.norm(np.std(f_arr, axis=0)))
                dual.p_fire_motion_ratio = round(p_std / max(f_std, 1.0), 3)
            self.last_dual_branch = dual
        else:
            self.last_dual_branch = None

        ell_out = loc_3d.conformal_ellipsoid if loc_3d is not None else None
        return Layer4TrackOutput(
            track_id=self.track_id,
            state=self.state,
            route=route,
            alert=alert,
            detection=det_for_3d,
            location_3d=loc_3d,
            xyz_world=xyz_w,
            flicker=self.flicker,
            hits=self.hits,
            age=self.age,
            misses=self.misses,
            velocity_3d_mps=self.velocity_3d_mps,
            dual_branch=dual,
            dtaci_alpha_t=self.last_dtaci_alpha_t,
            dtaci_q_t=self.last_dtaci_q_t,
            ellipsoid_radii_m=ell_out.semi_axes_m if ell_out is not None else None,
            ellipsoid_vol_m3=float(ell_out.volume_m3) if ell_out is not None else None,
        )

    def mark_missed(self, has_static_bg: bool = True) -> Optional[Layer4TrackOutput]:
        self.age += 1
        self.misses += 1
        decay = float(self.cfg.vel_2d_miss_decay)
        self.vx *= decay
        self.vy *= decay
        if self.vx * self.vx + self.vy * self.vy < 0.25:
            self.vx = 0.0
            self.vy = 0.0
        self._provisional_obs = None
        if self.state == TrackState.CANDIDATE:
            if not has_static_bg:
                max_cand_miss = int(self.cfg.no_bg_candidate_max_miss)
            else:
                max_cand_miss = self.cfg.candidate_max_miss if self.cfg.enable_dual_threshold else 0
            if self.misses > max_cand_miss:
                self.state = TrackState.LOST
            return None
        if self.misses > self.cfg.max_miss:
            self.state = TrackState.LOST
            return None
        if self.state == TrackState.CONFIRMED:
            # Adaptive coasting: only established tracks keep alert=True during short occlusion
            coast_alert = (
                self.hits >= self.cfg.coast_min_hits
                and self.misses <= self.cfg.max_coast_alert_frames
            )
            ell_last = (
                self.last_loc_3d.conformal_ellipsoid
                if self.last_loc_3d is not None
                else None
            )
            return Layer4TrackOutput(
                track_id=self.track_id,
                state=self.state,
                route="coasting",
                alert=coast_alert,
                detection=self.last_det,
                location_3d=self.last_loc_3d,
                xyz_world=self.last_xyz_world,
                flicker=self.flicker,
                hits=self.hits,
                age=self.age,
                misses=self.misses,
                velocity_3d_mps=self.velocity_3d_mps,
                dual_branch=self.last_dual_branch,
                dtaci_alpha_t=self.last_dtaci_alpha_t,
                dtaci_q_t=self.last_dtaci_q_t,
                ellipsoid_radii_m=ell_last.semi_axes_m if ell_last is not None else None,
                ellipsoid_vol_m3=float(ell_last.volume_m3) if ell_last is not None else None,
            )
        return None


class Layer4TemporalEngine:
    """
    Production Layer 4 orchestrator for multi-target CCTV fire tracking,
    transient + static FP rejection, and per-track 3D localization stabilization.
    """

    def __init__(
        self,
        cfg: Optional[Layer4Config] = None,
        lifting_head: Optional[CCTVDirectLiftingHead] = None,
        pfire_corrector: Optional[PFireAdaptiveCorrector] = None,
        elevation_prior=None,
        dsnt_estimator=None,
        default_K: Optional[np.ndarray] = None,
        default_height_m: float = 2.8,
        default_n_cam: Optional[np.ndarray] = None,
        default_pitch_deg: float = 20.0,
        default_roll_deg: float = 0.0,
        default_dist_coeffs: Optional[Sequence[float]] = None,
        conformal_calibrator=None,
        calib_cov: Optional[np.ndarray] = None,
        sigma_f_rel: Optional[float] = None,
    ):
        self.cfg = cfg or Layer4Config()
        self.lifting_head = lifting_head
        self.pfire_corrector = pfire_corrector
        self.elevation_prior = elevation_prior
        self.dsnt_estimator = dsnt_estimator
        self.default_K = np.asarray(default_K, dtype=np.float64) if default_K is not None else None
        self.default_height_m = float(default_height_m)
        if default_n_cam is not None:
            n = np.asarray(default_n_cam, dtype=np.float64)
            self.default_n_cam = n / np.linalg.norm(n)
        else:
            self.default_n_cam = floor_normal_from_tilt(default_pitch_deg, default_roll_deg)
        self.default_dist_coeffs = (
            np.asarray(default_dist_coeffs, dtype=np.float64).reshape(-1)
            if default_dist_coeffs is not None
            else None
        )
        cal_use = conformal_calibrator
        if cal_use is None and (self.cfg.enable_sr_ac3d or self.cfg.enable_dtaci):
            if DEFAULT_CONFORMAL_V2_PATH.exists():
                cal_use = MondrianConformal3DCalibrator.load_json(DEFAULT_CONFORMAL_V2_PATH)
        if self.cfg.enable_sr_ac3d and cal_use is not None and hasattr(cal_use, "with_sr_ac3d"):
            cal_use = cal_use.with_sr_ac3d(True)
        self.conformal_calibrator = cal_use
        calib_cov_use = calib_cov if calib_cov is not None else self.cfg.calib_cov
        self.calib_cov = (
            np.asarray(calib_cov_use, dtype=np.float64).reshape(3, 3)
            if calib_cov_use is not None
            else None
        )
        self.sigma_f_rel = float(
            max(0.0, sigma_f_rel if sigma_f_rel is not None else self.cfg.sigma_f_rel)
        )

        self.tracks: List[_FireTrack] = []
        self._next_id = 1
        self.frame_idx = 0
        self.smoke_core_vetoed_total: int = 0
        self._prev_frame_bgr: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1
        self.frame_idx = 0
        self.smoke_core_vetoed_total = 0
        self._prev_frame_bgr = None

    def _spawn_localizer(
        self,
        K: Optional[np.ndarray],
        n_cam: Optional[np.ndarray],
        height_m: Optional[float],
        dist_coeffs: Optional[Sequence[float]] = None,
    ) -> Optional[CCTVGroundPlaneLocalizer]:
        K_use = K if K is not None else self.default_K
        if K_use is None:
            return None
        dist_use = dist_coeffs if dist_coeffs is not None else self.default_dist_coeffs
        return CCTVGroundPlaneLocalizer(
            height_m=float(height_m if height_m is not None else self.default_height_m),
            K=np.asarray(K_use, dtype=np.float64),
            n_cam=n_cam if n_cam is not None else self.default_n_cam,
            jump_gate_m=self.cfg.jump_gate_m,
            confirm_frames=self.cfg.jump_confirm_frames,
            ema_alpha=self.cfg.ema_alpha,
            lifting_head=self.lifting_head,
            plane_rel_sigma=self.cfg.plane_rel_sigma,
            elevation_prior=self.elevation_prior,
            temporal_mode=self.cfg.temporal_3d_mode,
            aniso_filter_cfg=self.cfg.aniso_filter_cfg,
            fps=self.cfg.fps,
            dist_coeffs=dist_use,
            conformal_calibrator=self.conformal_calibrator,
            conformal_alpha=(
                float(self.cfg.dtaci_alpha)
                if self.cfg.enable_dtaci
                else float(self.cfg.conformal_alpha)
            ),
            calib_cov=self.calib_cov,
            sigma_f_rel=self.sigma_f_rel,
            elev_median_window=self.cfg.elev_median_window,
        )

    def condition_detections(
        self,
        detections: List[Layer1Detection],
        frame_bgr: Optional[np.ndarray] = None,
        image_size: Optional[Tuple[int, int]] = None,
        K: Optional[np.ndarray] = None,
        n_cam: Optional[np.ndarray] = None,
        dist_coeffs: Optional[Sequence[float]] = None,
    ) -> List[Layer1Detection]:
        """
        Pre-Layer-4 detection conditioning (horizon ceiling filter, IR-safe smoke-core veto,
        DSNT uncertainty/refinement, and footprint clamping / p_fire correction).
        """
        if image_size is None and frame_bgr is not None:
            image_size = (int(frame_bgr.shape[1]), int(frame_bgr.shape[0]))
        K_eff = K if K is not None else self.default_K
        n_eff = n_cam if n_cam is not None else self.default_n_cam
        dist_eff = dist_coeffs if dist_coeffs is not None else self.default_dist_coeffs
        conditioned_dets: List[Layer1Detection] = []
        for d in detections:
            kx, ky = float(d.kx), float(d.ky)
            if self.cfg.enable_horizon_ceiling_filter:
                kx_h, ky_h = (
                    _undistort_pixel(kx, ky, K_eff, dist_eff)
                    if (K_eff is not None and _has_distortion(dist_eff))
                    else (kx, ky)
                )
                if is_above_horizon_ceiling_light(kx_h, ky_h, K_eff, n_eff):
                    continue
            if (
                self.cfg.enable_smoke_core_veto
                and frame_bgr is not None
                and d.conf < self.cfg.smoke_veto_max_conf
            ):
                ok_core, _ = check_flame_core_luma(
                    frame_bgr,
                    d.box_xyxy,
                    min_peak_luma=self.cfg.smoke_veto_min_peak_luma,
                    min_warm_frac=self.cfg.smoke_veto_min_warm_frac,
                )
                if not ok_core:
                    self.smoke_core_vetoed_total += 1
                    continue
            cov_2d = d.cov_2d_px
            ood_bias = d.dsnt_ood_bias_xy
            dsnt_mu_xy: Optional[Tuple[float, float]] = None
            dsnt_refined = False
            if cov_2d is None and self.dsnt_estimator is not None and frame_bgr is not None:
                u_res = self.dsnt_estimator.estimate(frame_bgr, d.box_xyxy, kx, ky)
                if u_res is not None:
                    cov_2d = u_res.cov_2d_px
                    dsnt_mu_xy = (float(u_res.mu_u), float(u_res.mu_v))
                    if u_res.refinement_applied:
                        kx, ky = float(u_res.refined_xy[0]), float(u_res.refined_xy[1])
                        dsnt_refined = True
            if dsnt_refined:
                if self.cfg.enable_pfire_footprint_clamp:
                    kx, ky, _ = clamp_pfire_to_footprint(
                        kx, ky, d.box_xyxy, bottom_ratio=self.cfg.pfire_bottom_ratio
                    )
                    if image_size is not None:
                        kx = float(np.clip(kx, 0.0, max(0.0, float(image_size[0]) - 1.0)))
                        ky = float(np.clip(ky, 0.0, max(0.0, float(image_size[1]) - 1.0)))
                else:
                    kx = float(np.clip(kx, d.box_xyxy[0], d.box_xyxy[2]))
                    ky = float(np.clip(ky, d.box_xyxy[1], d.box_xyxy[3]))
            elif self.pfire_corrector is not None and image_size is not None:
                kx, ky, _ = self.pfire_corrector.correct(kx, ky, d.box_xyxy, image_size)
            elif self.cfg.enable_pfire_footprint_clamp:
                kx, ky, _ = clamp_pfire_to_footprint(kx, ky, d.box_xyxy, bottom_ratio=self.cfg.pfire_bottom_ratio)
            if dsnt_mu_xy is not None:
                ood_bias = (dsnt_mu_xy[0] - float(kx), dsnt_mu_xy[1] - float(ky))
            conditioned_dets.append(
                Layer1Detection(
                    box_xyxy=list(d.box_xyxy),
                    conf=d.conf,
                    kx=kx,
                    ky=ky,
                    kpt_vis=d.kpt_vis,
                    cov_2d_px=cov_2d,
                    dsnt_ood_bias_xy=ood_bias,
                )
            )
        return conditioned_dets

    def step(
        self,
        detections: List[Layer1Detection],
        frame_bgr: Optional[np.ndarray] = None,
        image_size: Optional[Tuple[int, int]] = None,
        K: Optional[np.ndarray] = None,
        n_cam: Optional[np.ndarray] = None,
        height_m: Optional[float] = None,
        R_world_to_camera: Optional[np.ndarray] = None,
        camera_position: Optional[np.ndarray] = None,
        dist_coeffs: Optional[Sequence[float]] = None,
        scan_skipped: bool = False,
        preconditioned: bool = False,
        has_static_bg: bool = True,
    ) -> List[Layer4TrackOutput]:
        """Process one CCTV frame and return outputs for all active tracks."""
        self.frame_idx += 1
        if image_size is None and frame_bgr is not None:
            image_size = (int(frame_bgr.shape[1]), int(frame_bgr.shape[0]))

        dist_eff = dist_coeffs if dist_coeffs is not None else self.default_dist_coeffs
        if not preconditioned:
            detections = self.condition_detections(
                detections,
                frame_bgr=frame_bgr,
                image_size=image_size,
                K=K,
                n_cam=n_cam,
                dist_coeffs=dist_eff,
            )

        prev_frame_bgr = self._prev_frame_bgr if not has_static_bg else None
        outputs: List[Layer4TrackOutput] = []

        if self.cfg.enable_dual_threshold:
            high_dets = [d for d in detections if d.conf >= self.cfg.dual_high_conf]
            low_dets = [
                d for d in detections
                if self.cfg.dual_low_conf <= d.conf < self.cfg.dual_high_conf
            ]

            # Pass 1: match high-confidence detections against all active tracks
            matches_high, unmatched_hd, unmatched_t = _match_detections_to_tracks(
                high_dets, self.tracks, self.cfg.iou_threshold, self.cfg.kpt_dist_diag_ratio, cfg=self.cfg
            )

            # Pass 2: match low-confidence detections against unmatched active/static tracks
            low_cand_indices = [
                ti for ti in unmatched_t
                if self.tracks[ti].state in (
                    TrackState.CANDIDATE,
                    TrackState.CONFIRMED,
                    TrackState.STATIC_SUSPECT,
                    TrackState.REJECTED_STATIC,
                )
            ]
            low_cand_tracks = [self.tracks[ti] for ti in low_cand_indices]
            matches_low_local, _unmatched_ld, _unmatched_lct = _match_detections_to_tracks(
                low_dets, low_cand_tracks, self.cfg.iou_threshold, self.cfg.kpt_dist_diag_ratio, cfg=self.cfg
            )
            matches_low = [(li, low_cand_indices[lci]) for li, lci in matches_low_local]
            matched_t_set = {ti for _, ti in matches_high} | {ti for _, ti in matches_low}
            still_unmatched_t = [ti for ti in unmatched_t if ti not in matched_t_set]

            # 1a. Update Pass 1 matched tracks
            for di, ti in matches_high:
                out = self.tracks[ti].update(
                    high_dets[di], self.frame_idx, frame_bgr, image_size,
                    K, n_cam, height_m, R_world_to_camera, camera_position,
                    is_first=False, dist_coeffs=dist_eff,
                    has_static_bg=has_static_bg, prev_frame_bgr=prev_frame_bgr,
                )
                outputs.append(out)

            # 1b. Update Pass 2 matched tracks
            for li, ti in matches_low:
                out = self.tracks[ti].update(
                    low_dets[li], self.frame_idx, frame_bgr, image_size,
                    K, n_cam, height_m, R_world_to_camera, camera_position,
                    is_first=False, dist_coeffs=dist_eff,
                    has_static_bg=has_static_bg, prev_frame_bgr=prev_frame_bgr,
                )
                outputs.append(out)

            # 2. Spawn new candidate tracks ONLY from unmatched high_dets
            for di in unmatched_hd:
                loc = self._spawn_localizer(K, n_cam, height_m, dist_coeffs=dist_eff)
                trk = _FireTrack(self._next_id, high_dets[di], self.frame_idx, self.cfg, localizer=loc)
                self._next_id += 1
                out = trk.update(
                    high_dets[di], self.frame_idx, frame_bgr, image_size,
                    K, n_cam, height_m, R_world_to_camera, camera_position,
                    is_first=True, dist_coeffs=dist_eff,
                    has_static_bg=has_static_bg, prev_frame_bgr=prev_frame_bgr,
                )
                self.tracks.append(trk)
                outputs.append(out)

            # 3. Mark remaining unmatched tracks as missed / coasting / lost
            for ti in still_unmatched_t:
                trk = self.tracks[ti]
                if scan_skipped and trk.state in (TrackState.STATIC_SUSPECT, TrackState.REJECTED_STATIC):
                    trk.age += 1
                    continue
                coast_out = trk.mark_missed(has_static_bg=has_static_bg)
                if coast_out is not None:
                    outputs.append(coast_out)
        else:
            matches, unmatched_d, unmatched_t = _match_detections_to_tracks(
                detections, self.tracks, self.cfg.iou_threshold, self.cfg.kpt_dist_diag_ratio, cfg=self.cfg
            )

            # 1. Update matched tracks
            for di, ti in matches:
                out = self.tracks[ti].update(
                    detections[di], self.frame_idx, frame_bgr, image_size,
                    K, n_cam, height_m, R_world_to_camera, camera_position,
                    is_first=False, dist_coeffs=dist_eff,
                    has_static_bg=has_static_bg, prev_frame_bgr=prev_frame_bgr,
                )
                outputs.append(out)

            # 2. Spawn new candidate tracks for unmatched detections
            for di in unmatched_d:
                loc = self._spawn_localizer(K, n_cam, height_m, dist_coeffs=dist_eff)
                trk = _FireTrack(self._next_id, detections[di], self.frame_idx, self.cfg, localizer=loc)
                self._next_id += 1
                out = trk.update(
                    detections[di], self.frame_idx, frame_bgr, image_size,
                    K, n_cam, height_m, R_world_to_camera, camera_position,
                    is_first=True, dist_coeffs=dist_eff,
                    has_static_bg=has_static_bg, prev_frame_bgr=prev_frame_bgr,
                )
                self.tracks.append(trk)
                outputs.append(out)

            # 3. Mark unmatched tracks as missed / coasting / lost
            for ti in unmatched_t:
                trk = self.tracks[ti]
                if scan_skipped and trk.state in (TrackState.STATIC_SUSPECT, TrackState.REJECTED_STATIC):
                    trk.age += 1
                    continue
                coast_out = trk.mark_missed(has_static_bg=has_static_bg)
                if coast_out is not None:
                    outputs.append(coast_out)

        # 4. Prune LOST tracks (keep REJECTED_STATIC tracks alive as spatial suppressors while visible!)
        self.tracks = [t for t in self.tracks if t.state != TrackState.LOST]

        if not has_static_bg and frame_bgr is not None:
            self._prev_frame_bgr = frame_bgr

        # Sort outputs: confirmed alerts first, then provisional, by highest confidence
        outputs.sort(key=lambda o: (o.alert, o.route == "provisional", o.detection.conf if o.detection else 0.0), reverse=True)
        return outputs

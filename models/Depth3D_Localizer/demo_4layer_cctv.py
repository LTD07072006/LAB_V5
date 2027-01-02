"""
FireGrounder-4L — Live 4-Layer CCTV 3D Fire Localization Visual Demo (Video & Webcam)
======================================================================================
Showcases the complete 4-Layer CPU-only architecture in real time:
  - Layer 1: Unified `V6-Soup α=0.50 M3` (6.36 MB) + A2 v2 3-Tier Adaptive Cascade (`384->768`)
             + 1-Shot `StaticBackgroundForegroundGate` (`I_bg` Frame-1 Veto)
             + Optional `v6_dsnt_refiner` Closed-Loop 2D Uncertainty (`Sigma_2D`)
  - Layer 2: Fixed CCTV Profile (FOV / JSON / Interactive 2-Point Field Calibration)
             + Optional 1-Shot `StaticRoomElevationPrior` (`H_bg` map)
  - Layer 3: Ground-Plane Ray-Casting + 32-D Context Lifting Head + Closed-Loop `J Sigma_2D J^T`
  - Layer 4: Multi-Target Tracker + Anti-Static-FP Flicker Gate + Adaptive Coasting + Dual-Branch `p_fire`

Visual HUD:
  - Main CCTV feed with perspective floor distance grid, FlameFoot crosshair, p_fire optical
    centroid + flame height bar, 2D DSNT uncertainty ellipse, and track state callouts.
  - Right telemetry sidebar with live Bird's-Eye 3D Floor Radar (`X-Z` meters + 3D uncertainty
    ellipse), active A2 tier indicator (Tier-0/1/2), live FPS, and `I_bg` veto statistics.

Quick Examples:
  # 1. Run on a real CCTV video and save annotated MP4 (headless or with --display)
  python models/Depth3D_Localizer/demo_4layer_cctv.py --source fire2.mp4 --output demo_out.mp4 --display

  # 2. Run live on webcam (press 'b' to capture empty room I_bg, 'r' to reset, 'q' to quit)
  python models/Depth3D_Localizer/demo_4layer_cctv.py --source 0 --display --height 2.5 --pitch 18

  # 3. Interactive 2-Point Field Calibration + 1-Shot Static Elevation Prior
  python models/Depth3D_Localizer/demo_4layer_cctv.py --source fire2.mp4 --interactive-2pt --static-prior --display
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("HF_HOME", r"D:\LAB\.hf_cache")

import cv2
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cctv_4layer_pipeline import (
    AdaptiveLayer1Config,
    CameraCalibrationProfile,
    FireCCTV4LayerPipeline,
)
from cctv_geometry_3d import (
    DEFAULT_LIFTING_HETERO_2S_WEIGHTS,
    DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS,
    DEFAULT_LIFTING_WEIGHTS,
)
from conformal_3d_ellipsoid import DEFAULT_CONFORMAL_CALIBRATOR_PATH, DEFAULT_CONFORMAL_FULLSTACK_PATH
from dsnt_uncertainty import DEFAULT_DSNT_ONNX, DEFAULT_DSNT_PW_ONNX, DSNTUncertaintyEstimator
from stage2_roi_verifier import DEFAULT_STAGE2_VERIFIER_ONNX, Stage2ContextROIVerifier
from static_bg_foreground_gate import ForegroundGateConfig
from temporal_layer4 import Layer4Config, Layer4TrackOutput, TrackState

M3_DIR = REPO_ROOT / "experiments" / "cv_book_2d" / "output" / "mixed_int8_models"

PROFILES = {
    "balanced": {
        "label": "V6-Soup a50 M3 (Balanced)",
        "onnx_768": M3_DIR / "v6_soup_a50_M3_StemAndHeadFP32.onnx",
        "onnx_384": M3_DIR / "v6_soup_a50_384_M3_StemAndHeadFP32.onnx",
    },
    "zero_fp": {
        "label": "V6-12ep M3 (Zero-FP Strict)",
        "onnx_768": M3_DIR / "v6_12ep_M3_StemAndHeadFP32.onnx",
        "onnx_384": M3_DIR / "v6_12ep_384_M3_StemAndHeadFP32.onnx",
    },
    "high_recall": {
        "label": "V6-3ep M3 (High-Recall/3D)",
        "onnx_768": M3_DIR / "v6_3ep_M3_StemAndHeadFP32.onnx",
        "onnx_384": M3_DIR / "v6_3ep_384_M3_StemAndHeadFP32.onnx",
    },
}


# ---------------------------------------------------------------------------
# Drawing helpers (clean modern dark HUD + 3D floor grid + Bird's-Eye radar)
# ---------------------------------------------------------------------------

def draw_floor_grid(
    canvas: np.ndarray,
    cam: CameraCalibrationProfile,
    z_rings: Tuple[float, ...] = (2.0, 4.0, 6.0, 8.0, 10.0),
    x_lines: Tuple[float, ...] = (-3.0, -1.5, 0.0, 1.5, 3.0),
) -> None:
    """Project metric floor grid (X, Z) on z_world=0 onto CCTV image using Layer 2 (K, h, n_cam)."""
    H, W = canvas.shape[:2]
    K = cam.K
    h = cam.height_m
    n = cam.floor_normal()  # unit vector pointing UP in camera coords

    # Build orthonormal camera-aligned floor basis:
    #   e_up = n,  e_right = normalize((1,0,0) - (n_x)*n),  e_fwd = e_up x e_right (points into room)
    x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e_right = x_axis - np.dot(x_axis, n) * n
    if np.linalg.norm(e_right) < 1e-6:
        e_right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e_right /= np.linalg.norm(e_right)
    e_fwd = np.cross(e_right, n)  # forward along floor (+Z camera direction)
    if e_fwd[2] < 0:
        e_fwd = -e_fwd
    e_fwd /= np.linalg.norm(e_fwd)

    # Floor origin directly beneath camera: P0 = -h * n
    P0 = -h * n

    def proj(x_m: float, d_m: float) -> Optional[Tuple[int, int]]:
        P = P0 + x_m * e_right + d_m * e_fwd
        if P[2] <= 0.35:
            return None
        u = K[0, 0] * (P[0] / P[2]) + K[0, 2]
        v = K[1, 1] * (P[1] / P[2]) + K[1, 2]
        if -W * 0.25 <= u <= W * 1.25 and 0 <= v <= H * 1.1:
            return int(round(u)), int(round(v))
        return None

    overlay = canvas.copy()
    grid_col = (110, 175, 130)
    # Horizontal distance arcs/lines
    for d in z_rings:
        pts = []
        for xm in np.linspace(-4.5, 4.5, 25):
            pt = proj(float(xm), d)
            if pt is not None:
                pts.append(pt)
        if len(pts) >= 2:
            cv2.polylines(overlay, [np.array(pts, dtype=np.int32)], False, grid_col, 1, cv2.LINE_AA)
            lbl_pt = proj(0.0, d)
            if lbl_pt is not None and 20 <= lbl_pt[0] <= W - 55 and 25 <= lbl_pt[1] <= H - 10:
                cv2.putText(overlay, f"{d:.0f}m", (lbl_pt[0] + 4, lbl_pt[1] - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 235, 185), 1, cv2.LINE_AA)

    # Longitudinal floor lines
    for xm in x_lines:
        pts = []
        for d in np.linspace(1.5, 11.0, 20):
            pt = proj(xm, float(d))
            if pt is not None:
                pts.append(pt)
        if len(pts) >= 2:
            cv2.polylines(overlay, [np.array(pts, dtype=np.int32)], False, grid_col, 1, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.32, canvas, 0.68, 0.0, canvas)


def draw_cov_ellipse_2d(
    img: np.ndarray,
    center_xy: Tuple[float, float],
    cov_2x2: np.ndarray,
    color: Tuple[int, int, int],
    n_std: float = 2.0,
    thickness: int = 1,
) -> None:
    vals, vecs = np.linalg.eigh(cov_2x2)
    vals = np.maximum(vals, 1e-6)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    ax1 = int(np.clip(round(n_std * math.sqrt(float(vals[0]))), 2, 160))
    ax2 = int(np.clip(round(n_std * math.sqrt(float(vals[1]))), 2, 160))
    angle = math.degrees(math.atan2(float(vecs[1, 0]), float(vecs[0, 0])))
    cx, cy = int(round(center_xy[0])), int(round(center_xy[1]))
    cv2.ellipse(img, (cx, cy), (ax1, ax2), angle, 0, 360, color, thickness, cv2.LINE_AA)


def draw_tracks_on_frame(
    canvas: np.ndarray,
    outputs: List[Layer4TrackOutput],
) -> None:
    H, W = canvas.shape[:2]
    for o in outputs:
        if o.detection is None:
            continue
        d = o.detection
        x1, y1, x2, y2 = [int(round(v)) for v in d.box_xyxy]

        if o.alert:
            col = (45, 55, 255)      # vivid red
            tag_state = "ALERT"
            thick = 2
        elif o.route == "provisional":
            col = (0, 190, 255)      # amber
            tag_state = "PROV"
            thick = 2
        elif o.state in (TrackState.STATIC_SUSPECT, TrackState.REJECTED_STATIC):
            col = (145, 145, 145)    # muted grey
            tag_state = "STATIC FP"
            thick = 1
        else:
            col = (180, 210, 90)     # pending teal
            tag_state = "CAND"
            thick = 1

        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, thick, cv2.LINE_AA)

        # Draw FlameFoot crosshair (kx, ky)
        kx, ky = int(round(d.kx)), int(round(d.ky))
        cv2.drawMarker(canvas, (kx, ky), (255, 255, 0), cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
        cv2.circle(canvas, (kx, ky), 4, (255, 255, 0), -1, cv2.LINE_AA)

        # Draw 2-sigma DSNT 2D uncertainty ellipse if available
        if o.location_3d is not None and o.location_3d.cov_2d_px is not None:
            draw_cov_ellipse_2d(canvas, (d.kx, d.ky), o.location_3d.cov_2d_px, (255, 220, 80), n_std=2.0, thickness=1)

        # Draw Dual-Branch optical centroid p_fire + vertical flame vector
        if o.dual_branch is not None and o.alert:
            px, py = int(round(o.dual_branch.p_fire_2d[0])), int(round(o.dual_branch.p_fire_2d[1]))
            cv2.line(canvas, (kx, ky), (px, py), (0, 230, 255), 1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), 4, (0, 230, 255), -1, cv2.LINE_AA)

        # Build crisp 2-line HUD tag
        line1 = f"#{o.track_id} {tag_state} ({d.conf:.2f})"
        line2 = ""
        if o.location_3d is not None:
            loc = o.location_3d
            xyz = loc.xyz_cam
            sig_str = ""
            if loc.sigma_xyz_m is not None:
                s_tot = math.sqrt(sum(s * s for s in loc.sigma_xyz_m))
                sig_str = f" +/-{s_tot:.2f}m"
            elev_str = f"EL:{loc.z_elev_m:.2f}m" if loc.z_elev_m >= 0.25 else "FLOOR"
            line2 = f"Z={xyz[2]:.2f}m X={xyz[0]:+.2f}m | {elev_str}{sig_str}"
            if o.dual_branch is not None and o.dual_branch.flame_height_m is not None:
                line1 += f" | {o.dual_branch.fire_severity} ({o.dual_branch.flame_height_m:.1f}m)"

        # Render label card cleanly above bbox
        font = cv2.FONT_HERSHEY_SIMPLEX
        (w1, h1), _ = cv2.getTextSize(line1, font, 0.48, 1)
        (w2, h2), _ = cv2.getTextSize(line2, font, 0.44, 1) if line2 else ((0, 0), 0)
        box_w = max(w1, w2) + 12
        box_h = (h1 + h2 + 14) if line2 else (h1 + 10)
        by0 = max(4, y1 - box_h - 4)
        bx0 = min(max(4, x1), max(4, W - box_w - 4))
        cv2.rectangle(canvas, (bx0, by0), (bx0 + box_w, by0 + box_h), (20, 22, 28), -1)
        cv2.rectangle(canvas, (bx0, by0), (bx0 + box_w, by0 + box_h), col, 1, cv2.LINE_AA)
        cv2.putText(canvas, line1, (bx0 + 6, by0 + h1 + 4), font, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        if line2:
            cv2.putText(canvas, line2, (bx0 + 6, by0 + h1 + h2 + 9), font, 0.44, (130, 245, 255), 1, cv2.LINE_AA)


def render_sidebar(
    height: int,
    width: int,
    cam: CameraCalibrationProfile,
    outputs: List[Layer4TrackOutput],
    trail_hist: Dict[int, Deque[Tuple[float, float]]],
    profile_label: str,
    fps_ema: float,
    last_ms: float,
    last_tier: str,
    pipe: FireCCTV4LayerPipeline,
    frame_idx: int,
    max_range_m: float = 12.0,
) -> np.ndarray:
    """Render dark-mode telemetry sidebar with live Bird's-Eye 3D Floor Radar & system stats."""
    panel = np.full((height, width, 3), (22, 24, 30), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    any_alert = any(o.alert for o in outputs)
    # 1. Top Alert Status Banner
    if any_alert:
        banner_col = (38, 38, 210)
        banner_txt = "FIRE ALERT - 3D LOCKED"
    else:
        banner_col = (35, 130, 65)
        banner_txt = "SAFE - 4L MONITORING"
    cv2.rectangle(panel, (12, 12), (width - 12, 54), banner_col, -1)
    cv2.putText(panel, banner_txt, (24, 40), font, 0.62, (255, 255, 255), 2, cv2.LINE_AA)

    # 2. Bird's-Eye 3D Floor Radar (clipped cleanly inside its own sub-canvas!)
    rad_top = 64
    rad_h = min(230, int(height * 0.38))
    rad_l, rad_r = 16, width - 16
    rad_w = rad_r - rad_l
    rad_bot = rad_top + rad_h
    rad_img = np.full((rad_h, rad_w, 3), (14, 17, 22), dtype=np.uint8)
    rad_title = (
        "3D FLOOR RADAR (CP 95% X-Z, metres)"
        if getattr(pipe, "conformal_calibrator", None) is not None
        else "3D FLOOR RADAR (Top-Down X-Z, metres)"
    )
    cv2.putText(rad_img, rad_title, (8, 17),
                font, 0.40, (165, 200, 220), 1, cv2.LINE_AA)

    cx_rad = rad_w // 2
    cy_rad = rad_h - 18
    scale_z = (rad_h - 42) / max_range_m
    scale_x = (rad_w * 0.46) / 5.5

    def to_rad(x_m: float, z_m: float) -> Tuple[int, int]:
        px = int(np.clip(round(cx_rad + x_m * scale_x), 6, rad_w - 6))
        py = int(np.clip(round(cy_rad - z_m * scale_z), 24, rad_h - 6))
        return px, py

    # Camera FOV cone + range rings (strictly clipped to rad_img!)
    hfov_rad = 2.0 * math.atan((cam.K[0, 2]) / max(cam.K[0, 0], 1.0))
    for r_m in (2.0, 4.0, 6.0, 8.0, 10.0):
        if r_m > max_range_m:
            continue
        rad_px_x = int(round(r_m * scale_x))
        rad_px_z = int(round(r_m * scale_z))
        cv2.ellipse(rad_img, (cx_rad, cy_rad), (rad_px_x, rad_px_z), 0, 180, 360, (42, 56, 65), 1, cv2.LINE_AA)
        cv2.putText(rad_img, f"{r_m:.0f}m", (cx_rad + 3, max(28, cy_rad - rad_px_z + 11)),
                    font, 0.34, (95, 130, 140), 1, cv2.LINE_AA)

    for sign in (-1.0, 1.0):
        x_end = sign * max_range_m * math.tan(0.5 * hfov_rad)
        cv2.line(rad_img, (cx_rad, cy_rad), to_rad(x_end, max_range_m), (55, 85, 75), 1, cv2.LINE_AA)
    cv2.circle(rad_img, (cx_rad, cy_rad), 5, (80, 230, 130), -1, cv2.LINE_AA)
    cv2.putText(rad_img, "CAM", (cx_rad - 13, cy_rad + 13), font, 0.34, (80, 230, 130), 1, cv2.LINE_AA)

    # Plot active tracks & 3D covariance ellipses on radar
    for o in outputs:
        if o.location_3d is None:
            continue
        loc = o.location_3d
        xm, zm = float(loc.xyz_cam[0]), float(loc.xyz_cam[2])
        pt = to_rad(xm, zm)
        tr = trail_hist.get(o.track_id)
        if tr and len(tr) >= 2:
            pts_tr = np.array([to_rad(tx, tz) for tx, tz in tr], dtype=np.int32)
            cv2.polylines(rad_img, [pts_tr], False, (90, 140, 255), 1, cv2.LINE_AA)

        ell = getattr(loc, "conformal_ellipsoid", None)
        if ell is not None:
            cov_xz = np.array([
                [ell.cov_3d_m[0, 0] * scale_x * scale_x, -ell.cov_3d_m[0, 2] * scale_x * scale_z],
                [-ell.cov_3d_m[2, 0] * scale_x * scale_z, ell.cov_3d_m[2, 2] * scale_z * scale_z],
            ], dtype=np.float64)
            draw_cov_ellipse_2d(rad_img, pt, cov_xz, (255, 190, 60), n_std=float(ell.q_radius), thickness=1)
        elif loc.cov_3d_m is not None:
            cov_xz = np.array([
                [loc.cov_3d_m[0, 0] * scale_x * scale_x, -loc.cov_3d_m[0, 2] * scale_x * scale_z],
                [-loc.cov_3d_m[2, 0] * scale_x * scale_z, loc.cov_3d_m[2, 2] * scale_z * scale_z],
            ], dtype=np.float64)
            draw_cov_ellipse_2d(rad_img, pt, cov_xz, (0, 215, 255), n_std=2.0, thickness=1)

        m_col = (50, 65, 255) if o.alert else (0, 195, 255)
        cv2.circle(rad_img, pt, 5, m_col, -1, cv2.LINE_AA)
        cv2.circle(rad_img, pt, 7, (255, 255, 255), 1, cv2.LINE_AA)
        lbl_rad = f"#{o.track_id} ({xm:+.1f},{zm:.1f}m)"
        (lw, lh), _ = cv2.getTextSize(lbl_rad, font, 0.36, 1)
        tx = pt[0] - lw - 9 if pt[0] > rad_w - lw - 14 else pt[0] + 9
        ty = pt[1] + 14 if pt[1] < 38 else pt[1] - 5
        cv2.putText(rad_img, lbl_rad, (max(4, tx), min(rad_h - 8, ty)),
                    font, 0.36, (240, 248, 255), 1, cv2.LINE_AA)

    panel[rad_top:rad_bot, rad_l:rad_r] = rad_img
    cv2.rectangle(panel, (rad_l, rad_top), (rad_r, rad_bot), (60, 72, 88), 1)

    # 3. Telemetry Metrics Section
    y = rad_bot + 20
    def kv(key: str, val: str, vcol=(235, 240, 245)):
        nonlocal y
        cv2.putText(panel, key, (18, y), font, 0.41, (150, 165, 180), 1, cv2.LINE_AA)
        cv2.putText(panel, val, (142, y), font, 0.42, vcol, 1, cv2.LINE_AA)
        y += 19

    kv("Model L1:", profile_label[:24], (140, 230, 255))
    kv("Speed:", f"{fps_ema:5.1f} FPS ({last_ms:5.1f} ms)", (110, 245, 140))

    tier_cols = {
        "TIER-0 SKIP": (90, 235, 120),
        "TIER-1 384": (255, 215, 90),
        "TIER-2.5 DSNT": (80, 255, 180),
        "TIER-2 ROI": (120, 210, 255),
        "TIER-2 768": (80, 140, 255),
    }
    kv("Active Tier:", last_tier, tier_cols.get(last_tier, (220, 220, 220)))
    kv("Camera L2:", f"h={cam.height_m:.2f}m  pitch={cam.pitch_deg:.1f}deg")

    # Adaptive A2 tier distribution bar
    if pipe.adaptive_gate is not None:
        st = pipe.adaptive_gate.stats
        tot = max(1, st["total_frames"])
        p0 = st["tier0_skip"] / tot * 100.0
        p1 = st["tier1_fast_only"] / tot * 100.0
        pd = st.get("tier25_dsnt", 0) / tot * 100.0
        pr = st.get("tier2_track_roi", 0) / tot * 100.0
        p2 = st["tier2_highres"] / tot * 100.0
        kv("A2 Split:", f"T0:{p0:.0f}% T1:{p1:.0f}% D:{pd:.0f}% R:{pr:.0f}% T2:{p2:.0f}%")

    # I_bg Foreground Gate & DSNT status
    if pipe.foreground_gate is not None:
        fst = pipe.foreground_gate.stats
        ema_tag = f" EMA:{fst.get('ema_updates', 0)}" if pipe.foreground_gate.cfg.ema_enabled else ""
        kv("I_bg Gate:", f"ON ({fst['vetoed_static_bg']}/{fst['checked']}{ema_tag})", (130, 235, 175))
    else:
        kv("I_bg Gate:", "OFF", (130, 130, 130))

    if pipe.roi_verifier is not None:
        vst = pipe.roi_verifier.stats
        kv("Stage2 ROI:", f"ON (rej {vst['rejected']}/{vst['checked']})", (160, 240, 200))
    else:
        kv("Stage2 ROI:", "OFF", (130, 130, 130))

    kv("DSNT Cov:", "ON (Sigma_2D -> 3D)" if pipe.dsnt_estimator is not None else "OFF",
       (130, 235, 255) if pipe.dsnt_estimator is not None else (130, 130, 130))
    if pipe.elevation_prior is not None:
        hbg_val = f"ON ({pipe.elevation_prior.backend_name[:14]})"
        hbg_col = (255, 200, 120)
    else:
        hbg_val = "OFF (32-D Head)"
        hbg_col = (180, 190, 200)
    kv("Static H_bg:", hbg_val, hbg_col)

    n_al = sum(o.alert for o in outputs)
    n_st = sum(o.state in (TrackState.STATIC_SUSPECT, TrackState.REJECTED_STATIC) for o in outputs)
    kv("Tracks:", f"Alert={n_al}  StaticMuted={n_st}  F={frame_idx}", (90, 110, 255) if n_al else (220, 225, 230))

    # Optional Static Elevation Prior mini-heatmap inset at bottom of sidebar
    if pipe.elevation_prior is not None and (height - y) >= 95:
        inset_h = min(115, height - y - 24)
        inset_w = width - 32
        h_norm = np.clip(pipe.elevation_prior.elevation_map_m / 2.0 * 255.0, 0, 255).astype(np.uint8)
        h_cm = cv2.applyColorMap(cv2.resize(h_norm, (inset_w, inset_h)), cv2.COLORMAP_INFERNO)
        cv2.putText(panel, "1-Shot Static Elevation H_bg (0-2m)", (16, y + 6), font, 0.38, (240, 190, 120), 1, cv2.LINE_AA)
        panel[y + 12:y + 12 + inset_h, 16:16 + inset_w] = h_cm
        cv2.rectangle(panel, (16, y + 12), (16 + inset_w, y + 12 + inset_h), (80, 90, 105), 1)
    else:
        cv2.putText(panel, "Keys: [q] Quit  [b] Set I_bg  [r] Reset", (18, height - 14),
                    font, 0.38, (120, 135, 150), 1, cv2.LINE_AA)

    return panel


def run_interactive_2pt_calibration(frame_bgr: np.ndarray, height_m: float, hfov_deg: float) -> CameraCalibrationProfile:
    """Let user click 2 floor points on frame 1 and enter tape distances (m) for 30s 2-Point Field Calib."""
    H, W = frame_bgr.shape[:2]
    pts: List[Tuple[int, int]] = []
    vis = frame_bgr.copy()

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 2:
            pts.append((x, y))
            cv2.circle(vis, (x, y), 6, (0, 255, 0), -1)
            cv2.putText(vis, f"P{len(pts)}", (x + 8, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("2-Point Field Calibration (Click 2 Floor Points)", vis)

    cv2.namedWindow("2-Point Field Calibration (Click 2 Floor Points)", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("2-Point Field Calibration (Click 2 Floor Points)", on_click)
    cv2.putText(vis, "Click 2 floor points with known distance from camera base", (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.imshow("2-Point Field Calibration (Click 2 Floor Points)", vis)
    while len(pts) < 2:
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break
    cv2.destroyWindow("2-Point Field Calibration (Click 2 Floor Points)")
    if len(pts) < 2:
        print("[Calib] Cancelled -> falling back to FOV profile.")
        return CameraCalibrationProfile.from_fov(W, H, hfov_deg, height_m, 20.0)

    d1 = float(input(f"  Horizontal floor distance D1 for P1={pts[0]} (metres): "))
    d2 = float(input(f"  Horizontal floor distance D2 for P2={pts[1]} (metres): "))
    pair_in = input("  Optional distance between P1 and P2 in metres (Enter to skip): ").strip()
    pair_d = float(pair_in) if pair_in else None
    cam = CameraCalibrationProfile.from_two_floor_points(
        width=W, height=H, height_m=height_m,
        uv1=pts[0], uv2=pts[1], dist1_m=d1, dist2_m=d2,
        pair_dist_m=pair_d, hfov_deg=hfov_deg, solve_focal=(pair_d is not None),
    )
    print(f"[2-Point Calib] Solved: pitch={cam.pitch_deg:.2f} deg, roll={cam.roll_deg:.2f} deg, fx={cam.K[0,0]:.1f}")
    return cam


def main():
    ap = argparse.ArgumentParser(description="FireGrounder-4L Live Video / Webcam 3D Fire Localization Demo")
    ap.add_argument("--source", type=str, default="0", help="Video file path or webcam index (e.g. '0')")
    ap.add_argument("--profile", type=str, default="balanced", choices=list(PROFILES.keys()),
                    help="Edge model profile: balanced (V6-Soup a50), zero_fp (V6-12ep), high_recall (V6-3ep)")
    ap.add_argument("--conf", type=float, default=0.50, help="Layer 1 detection confidence threshold")
    ap.add_argument("--height", type=float, default=2.8, help="CCTV camera mounting height above floor (m)")
    ap.add_argument("--pitch", type=float, default=20.0, help="Camera downward pitch angle (deg)")
    ap.add_argument("--roll", type=float, default=0.0, help="Camera roll angle (deg)")
    ap.add_argument("--hfov", type=float, default=70.0, help="Camera horizontal FOV (deg)")
    ap.add_argument("--calib-json", type=str, default=None, help="Optional Layer 2 CameraCalibrationProfile JSON")
    ap.add_argument("--interactive-2pt", action="store_true", help="Click 2 floor points for live 2-Point Field Calib")
    ap.add_argument("--no-adaptive", action="store_true", help="Disable A2 v2 3-tier cascade (Always-On 768)")
    ap.add_argument("--no-track-roi", action="store_true", help="Disable Tier-2 Tracking-by-ROI 384px speedup")
    ap.add_argument("--no-dsnt-track", action="store_true", help="Disable Tier-2.5 DSNT inter-frame tracking")
    ap.add_argument("--no-bg-gate", action="store_true", help="Disable 1-shot I_bg Frame-1 Foreground Gate")
    ap.add_argument("--bg-ema", action="store_true", help="Enable 24/7 Slow-EMA adaptation for I_bg Foreground Gate")
    ap.add_argument("--roi-verifier", action="store_true", help="Enable Stage-2 MobileNetV3-Small 2.5x Context ROI Verifier")
    ap.add_argument("--no-dsnt", action="store_true", help="Disable Closed-Loop DSNT Sigma_2D uncertainty sidecar")
    ap.add_argument("--no-conformal", action="store_true", help="Disable Mondrian Conformal 3D ellipsoid calibration")
    ap.add_argument("--conformal-json", type=str, default=None, help="Optional MondrianConformal3DCalibrator JSON path")
    ap.add_argument("--static-prior", action="store_true", help="Build 1-shot StaticRoomElevationPrior on frame 0")
    ap.add_argument("--static-backend", type=str, default="dav2", choices=["dav2", "depthart"])
    ap.add_argument("--start-sec", type=float, default=0.0, help="Start timestamp in seconds (video files only)")
    ap.add_argument("--max-frames", type=int, default=0, help="Stop after N processed frames (0 = full video)")
    ap.add_argument("--stride", type=int, default=1, help="Process every K-th frame of a video file")
    ap.add_argument("--output", type=str, default=None, help="Optional output annotated MP4 path")
    ap.add_argument("--save-preview", type=str, default=None, help="Optional PNG path to save highest-alert frame")
    ap.add_argument("--display", action="store_true", help="Show live OpenCV window")
    args = ap.parse_args()

    # Open source
    is_webcam = args.source.isdigit()
    cap = cv2.VideoCapture(int(args.source) if is_webcam else args.source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {args.source}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if not is_webcam and args.start_sec > 0.0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.start_sec * src_fps))

    ok, first_frame = cap.read()
    if not ok or first_frame is None:
        raise RuntimeError("Failed to read initial frame from source.")

    # Normalize main display view height to ~600px (gives room for Radar + Metrics + H_bg inset!)
    orig_h, orig_w = first_frame.shape[:2]
    disp_w = 1040
    disp_h = int(round(orig_h * (disp_w / float(orig_w))))
    disp_h = max(580, min(680, disp_h))
    sidebar_w = 360

    def resize_main(fr: np.ndarray) -> np.ndarray:
        return cv2.resize(fr, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)

    # Layer 2 Camera Profile
    if args.calib_json:
        cam = CameraCalibrationProfile.from_json(args.calib_json)
    elif args.interactive_2pt:
        cam = run_interactive_2pt_calibration(first_frame, args.height, args.hfov)
    else:
        cam = CameraCalibrationProfile.from_fov(orig_w, orig_h, args.hfov, args.height, args.pitch, args.roll)

    # Layer 1-4 Unified Pipeline
    prof = PROFILES[args.profile]
    eff_fps = src_fps / max(1, args.stride)
    l4_cfg = Layer4Config(
        min_hits=2,
        provisional_conf=0.75,
        enable_static_filter=True,
        fps=eff_fps,
        enable_horizon_ceiling_filter=(args.calib_json is not None or args.interactive_2pt),
        calib_cov=cam.calib_cov,
    )
    a2_cfg = None if args.no_adaptive else AdaptiveLayer1Config(
        enabled=True,
        heartbeat_interval=max(5, int(round(eff_fps * 1.5))),
        fast_conf_thr=0.15,
        escalate_cooldown_frames=2,
        enable_track_roi=(not args.no_track_roi),
        roi_allow_miss_frames=1,
        roi_track_conf=0.30,
        enable_dsnt_track=(not args.no_dsnt_track),
    )
    if args.no_dsnt:
        dsnt_est = None
    elif DEFAULT_DSNT_PW_ONNX.exists():
        dsnt_est = DSNTUncertaintyEstimator(DEFAULT_DSNT_PW_ONNX, refine_blend=1.0)
    elif DEFAULT_DSNT_ONNX.exists():
        dsnt_est = DSNTUncertaintyEstimator(DEFAULT_DSNT_ONNX)
    else:
        dsnt_est = None
    lifting_w = (
        DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS
        if DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS.exists()
        else (
            DEFAULT_LIFTING_HETERO_2S_WEIGHTS
            if DEFAULT_LIFTING_HETERO_2S_WEIGHTS.exists()
            else DEFAULT_LIFTING_WEIGHTS
        )
    )
    cp_default = (
        DEFAULT_CONFORMAL_FULLSTACK_PATH
        if DEFAULT_CONFORMAL_FULLSTACK_PATH.exists()
        else DEFAULT_CONFORMAL_CALIBRATOR_PATH
    )
    roi_ver = Stage2ContextROIVerifier(DEFAULT_STAGE2_VERIFIER_ONNX) if (args.roi_verifier and DEFAULT_STAGE2_VERIFIER_ONNX.exists()) else None
    eff_conf = min(args.conf, 0.28) if roi_ver is not None else args.conf

    print(f"[FireGrounder-4L] Profile: {prof['label']} | Source: {args.source} ({orig_w}x{orig_h} @ {src_fps:.1f} FPS)")
    pipe = FireCCTV4LayerPipeline(
        onnx_path=prof["onnx_768"],
        camera=cam,
        lifting_weights=lifting_w,
        fast_onnx_path=None if args.no_adaptive else prof["onnx_384"],
        fast_imgsz=384,
        adaptive_cfg=a2_cfg,
        roi_verifier=roi_ver,
        dsnt_estimator=dsnt_est,
        layer4_cfg=l4_cfg,
        conf_thr=eff_conf,
        num_threads=4,
        conformal_calibrator_path=(
            None if args.no_conformal else (args.conformal_json or cp_default)
        ),
    )

    # 1-Shot Setup on Frame 0 (or clean early pre-fire frame for video)
    bg_init = first_frame
    if not is_webcam and args.start_sec > 0.0:
        # Grab true empty pre-fire frame from t=0.4s for I_bg!
        pos_now = cap.get(cv2.CAP_PROP_POS_FRAMES)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 10)
        ok_bg, fr_bg = cap.read()
        if ok_bg and fr_bg is not None and float(fr_bg.mean()) > 15.0:
            bg_init = fr_bg
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos_now)

    fg_cfg = ForegroundGateConfig(ema_enabled=args.bg_ema)
    if args.static_prior:
        print(f"[1-Shot Setup] Building StaticRoomElevationPrior ({args.static_backend}) + I_bg Gate...")
        pipe.build_static_elevation_prior(
            bg_init,
            backend=args.static_backend,
            attach_foreground_gate=(not args.no_bg_gate),
            foreground_gate_cfg=fg_cfg,
        )
    elif not args.no_bg_gate:
        pipe.set_static_background_reference(bg_init, cfg=fg_cfg)

    writer = None
    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_p), fourcc, min(30.0, max(5.0, eff_fps)), (disp_w + sidebar_w, disp_h))

    # Re-use first frame in loop
    pending_frame = first_frame
    trail_hist: Dict[int, Deque[Tuple[float, float]]] = {}
    fps_ema = 5.0
    proc_count = 0
    raw_idx = 0
    best_preview_frame = None
    best_preview_score = -1.0

    # Scale K for display floor grid overlay
    sx, sy = disp_w / float(orig_w), disp_h / float(orig_h)
    K_disp = cam.K.copy()
    K_disp[0, 0] *= sx
    K_disp[0, 2] *= sx
    K_disp[1, 1] *= sy
    K_disp[1, 2] *= sy
    cam_disp = CameraCalibrationProfile(
        K=K_disp, height_m=cam.height_m, pitch_deg=cam.pitch_deg, roll_deg=cam.roll_deg,
        n_cam=cam.floor_normal(), dist_coeffs=cam.dist_coeffs,
    )

    t_start_all = time.perf_counter()
    while True:
        if pending_frame is not None:
            frame = pending_frame
            pending_frame = None
        else:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
        raw_idx += 1
        if args.stride > 1 and ((raw_idx - 1) % args.stride != 0):
            continue

        prev_t0 = pipe.adaptive_gate.stats["tier0_skip"] if pipe.adaptive_gate else 0
        prev_t1 = pipe.adaptive_gate.stats["tier1_fast_only"] if pipe.adaptive_gate else 0
        prev_t25 = pipe.adaptive_gate.stats.get("tier25_dsnt", 0) if pipe.adaptive_gate else 0
        prev_t2r = pipe.adaptive_gate.stats.get("tier2_track_roi", 0) if pipe.adaptive_gate else 0
        t0 = time.perf_counter()
        outputs = pipe.process_frame(frame)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        proc_count += 1

        if pipe.adaptive_gate is not None:
            if pipe.adaptive_gate.stats["tier0_skip"] > prev_t0:
                last_tier = "TIER-0 SKIP"
            elif pipe.adaptive_gate.stats["tier1_fast_only"] > prev_t1:
                last_tier = "TIER-1 384"
            elif pipe.adaptive_gate.stats.get("tier25_dsnt", 0) > prev_t25:
                last_tier = "TIER-2.5 DSNT"
            elif pipe.adaptive_gate.stats.get("tier2_track_roi", 0) > prev_t2r:
                last_tier = "TIER-2 ROI"
            else:
                last_tier = "TIER-2 768"
        else:
            last_tier = "TIER-2 768"

        inst_fps = 1000.0 / max(dt_ms, 0.5)
        fps_ema = 0.25 * inst_fps + 0.75 * fps_ema if proc_count > 1 else inst_fps

        # Update 3D radar trails
        for o in outputs:
            if o.location_3d is not None:
                tr = trail_hist.setdefault(o.track_id, deque(maxlen=25))
                tr.append((float(o.location_3d.xyz_cam[0]), float(o.location_3d.xyz_cam[2])))

        # Render HUD canvas
        vis = frame.copy()
        draw_tracks_on_frame(vis, outputs)
        vis_disp = resize_main(vis)
        draw_floor_grid(vis_disp, cam_disp)
        sidebar = render_sidebar(
            disp_h, sidebar_w, cam, outputs, trail_hist, prof["label"],
            fps_ema, dt_ms, last_tier, pipe, proc_count,
        )
        composed = np.hstack([vis_disp, sidebar])

        if writer is not None:
            writer.write(composed)

        # Track best alerted frame for optional static PNG preview
        al_outs = [o for o in outputs if o.alert and o.location_3d is not None]
        if al_outs:
            sc = max(o.detection.conf for o in al_outs if o.detection is not None) + 0.05 * len(al_outs)
            if sc > best_preview_score:
                best_preview_score = sc
                best_preview_frame = composed.copy()
        elif best_preview_frame is None:
            best_preview_frame = composed.copy()

        if args.display:
            cv2.imshow("FireGrounder-4L Live 3D CCTV Demo", composed)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("b"):
                pipe.set_static_background_reference(frame, cfg=fg_cfg)
                print("[Demo] Updated 1-shot static background I_bg from current frame.")
            elif key == ord("r"):
                pipe.reset()
                trail_hist.clear()
                print("[Demo] Reset Layer 4 tracker & adaptive gates.")

        if args.max_frames > 0 and proc_count >= args.max_frames:
            break

    elapsed = time.perf_counter() - t_start_all
    cap.release()
    if writer is not None:
        writer.release()
    if args.display:
        cv2.destroyAllWindows()

    if args.save_preview and best_preview_frame is not None:
        pp = Path(args.save_preview)
        pp.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(pp), best_preview_frame)
        print(f"[Demo] Saved HUD preview PNG -> {pp}")

    avg_fps = proc_count / max(elapsed, 1e-6)
    print(f"[Done] Processed {proc_count} frames in {elapsed:.1f}s ({avg_fps:.2f} avg FPS)")
    if args.output:
        print(f"[Done] Saved annotated video -> {args.output}")


if __name__ == "__main__":
    main()

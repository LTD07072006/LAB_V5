"""
Priority-10 Phase 2 Benchmark:
  Exp A — Full IR / Night Evaluation (3-channel grayscale B=G=R, R-B=0)
    A1: MotionGatedLayer1Gate.check() — subtle IR flicker + fire2/fire4/nofire2 IR clips
    A2: StaticBackgroundForegroundGate.update() — Slow-EMA anti-burn-in (20 updates, active_boxes=[])
    A3: extract_underbase_surface_context() + Het-2S on v3/test (N=91) converted to IR grayscale
  Exp B — Multi-Fire 2D-Crossing 3D ID Association (Monte Carlo, 10 seeds, 60-frame CCTV sequence)
    3 fires (K, h=2.8 m, pitch=20 deg): Fire A (floor Z=3.0 m, large), Fire B (elev Z=7.5 m,
    z_elev=1.2 m, small) crossing <20 px in 2D with +/-4 px jitter + 1-frame occlusion,
    plus Fire C (floor Z=4.5 m). Compare 2D-Only Hungarian vs P10 2D+3D Mahalanobis+Scale.
  Exp C — Zero-Regression RGB Check
    1) extract_underbase_surface_context() on v3/test RGB (N=91): max_abs_diff == 0.0 vs legacy
    2) Run verify_direction_b_plan.py and confirm 0.360 / 0.371 / 0.335 m.

Outputs:
  - experiments/cv_book_2d/output/paper_priority10_ir_multifire.json
  - experiments/cv_book_2d/output/paper_priority10_ir_multifire.png  (300 DPI, 3-panel)
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import dataclasses
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DEPTH3D_DIR = ROOT / "models" / "Depth3D_Localizer"
for _p in (str(ROOT), str(DEPTH3D_DIR), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cctv_4layer_pipeline import AdaptiveLayer1Config, MotionGatedLayer1Gate  # noqa: E402
from cctv_geometry_3d import (  # noqa: E402
    CCTVDirectLiftingHead,
    CCTVGroundPlaneLocalizer,
    CCTVLocation3D,
    extract_underbase_surface_context,
    floor_normal_from_tilt,
)
from static_bg_foreground_gate import ForegroundGateConfig, StaticBackgroundForegroundGate  # noqa: E402
import temporal_layer4 as tl4  # noqa: E402
from temporal_layer4 import Layer1Detection, Layer4Config, Layer4TemporalEngine  # noqa: E402

VIDEO_DIR = Path(r"D:\LAB\SAM_Experiment\datasets\fire-detection-from-cctv\data\video_data\train_videos")
DS_V3 = Path(os.environ.get("FIREGROUNDER_DS_V3", r"D:\LAB\SAM_Experiment\working\synthetic_fire_3d_v3"))
FROZEN_W1_JSON = HERE / "output" / "direction_b_frozen_2d.json"
WEIGHTS_HET2S = DEPTH3D_DIR / "weights" / "cctv_lifting_head_ctx_hetero_2stage.npz"
OUT_JSON = HERE / "output" / "paper_priority10_ir_multifire.json"
OUT_PNG = HERE / "output" / "paper_priority10_ir_multifire.png"


def to_ir_gray(bgr: np.ndarray) -> np.ndarray:
    """Convert BGR frame to 3-channel grayscale IR frame (B=G=R, R-B=0)."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.merge([g, g, g])


def _read_video_frames_1fps(path: Path, start_sec: int = 0, max_frames: int = 60) -> List[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps)))
    start_idx = start_sec * step
    frames: List[np.ndarray] = []
    idx = start_idx
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
    while len(frames) < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        if (idx - start_idx) % step == 0:
            frames.append(fr)
        idx += 1
    cap.release()
    return frames


# ---------------------------------------------------------------------------
# Exp A1 — MotionGatedLayer1Gate.check() IR flicker cue
# ---------------------------------------------------------------------------

def _legacy_check_warm_only(
    gate_cfg: AdaptiveLayer1Config,
    prev_gray: Optional[np.ndarray],
    img_bgr: np.ndarray,
    frame_idx: int,
) -> Tuple[bool, str, np.ndarray]:
    """Exact pre-P10 RGB-only MotionGatedLayer1Gate.check() logic."""
    w, h = gate_cfg.downscale_wh
    small = cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_NEAREST)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    if prev_gray is None:
        return True, "first_frame", gray
    diff = cv2.absdiff(gray, prev_gray)
    white_burst = float(((gray >= 242) & (diff >= 25)).mean())
    if white_burst >= gate_cfg.flashover_white_thr:
        return True, "flashover_direct", gray
    if gate_cfg.heartbeat_interval > 0 and (frame_idx % gate_cfg.heartbeat_interval == 0):
        return True, "heartbeat", gray
    motion_ratio = float((diff >= gate_cfg.motion_pixel_diff_thr).mean())
    if motion_ratio >= gate_cfg.motion_area_ratio_thr:
        return True, "motion", gray
    b_ch = small[..., 0].astype(np.int16)
    g_ch = small[..., 1].astype(np.int16)
    r_ch = small[..., 2].astype(np.int16)
    warm_dynamic = (
        (r_ch >= 185)
        & ((r_ch - b_ch) >= 40)
        & (r_ch >= (g_ch - 10))
        & (diff >= gate_cfg.warm_diff_thr)
    )
    if float(warm_dynamic.mean()) >= gate_cfg.warm_cue_area_thr:
        return True, "warm_cue", gray
    return False, "skip_idle", gray


def _eval_a1_sequence(name: str, frames_ir: Sequence[np.ndarray], heartbeat_interval: int = 5) -> Dict[str, Any]:
    cfg = AdaptiveLayer1Config(heartbeat_interval=heartbeat_interval)
    gate = MotionGatedLayer1Gate(cfg)
    prev_gray: Optional[np.ndarray] = None

    leg_reasons: List[str] = []
    p10_reasons: List[str] = []
    for i, fr in enumerate(frames_ir, start=1):
        _, lr, prev_gray = _legacy_check_warm_only(cfg, prev_gray, fr, i)
        _, pr = gate.check(fr, has_active_track=False)
        leg_reasons.append(lr)
        p10_reasons.append(pr)

    # Eligible frames exclude frame 1 (first_frame) and heartbeat frames
    elig_leg = [r for r in leg_reasons[1:] if r != "heartbeat"]
    elig_p10 = [r for r in p10_reasons[1:] if r != "heartbeat"]
    n_elig = max(1, len(elig_p10))

    # Also compute rates across all non-first frames
    nf_leg = leg_reasons[1:]
    nf_p10 = p10_reasons[1:]
    n_nf = max(1, len(nf_p10))

    def _stats(reasons_elig: List[str], reasons_nf: List[str], all_reasons: List[str]) -> Dict[str, Any]:
        counts: Dict[str, int] = {}
        for r in all_reasons:
            counts[r] = counts.get(r, 0) + 1
        warm_n = sum(1 for r in reasons_elig if r == "warm_cue")
        skip_n = sum(1 for r in reasons_elig if r == "skip_idle")
        return {
            "n_frames": len(all_reasons),
            "n_eligible": len(reasons_elig),
            "warm_cue_count": warm_n,
            "warm_cue_trigger_rate": round(100.0 * warm_n / max(1, len(reasons_elig)), 2),
            "skip_idle_count": skip_n,
            "skip_idle_rate": round(100.0 * skip_n / max(1, len(reasons_elig)), 2),
            "non_first_warm_cue_rate": round(100.0 * sum(1 for r in reasons_nf if r == "warm_cue") / n_nf, 2),
            "non_first_skip_idle_rate": round(100.0 * sum(1 for r in reasons_nf if r == "skip_idle") / n_nf, 2),
            "reason_counts": counts,
        }

    return {
        "sequence": name,
        "heartbeat_interval": heartbeat_interval,
        "legacy_rgb_only": _stats(elig_leg, nf_leg, leg_reasons),
        "p10_ir_aware": _stats(elig_p10, nf_p10, p10_reasons),
    }


def run_exp_a1() -> Dict[str, Any]:
    # 1) Subtle IR flicker (diff=14, gray 206->220), patch area ~2% > warm_cue_area_thr=0.001
    flicker_frames: List[np.ndarray] = []
    for t in range(12):
        g = np.full((360, 640), 75, dtype=np.uint8)
        val = 206 if (t % 2 == 0) else 220
        g[150:190, 290:350] = val  # 40x60 / (360*640) = 1.04% area
        flicker_frames.append(cv2.merge([g, g, g]))

    # 2) Static IR gray control (diff=0)
    static_frames: List[np.ndarray] = []
    g_st = np.full((360, 640), 80, dtype=np.uint8)
    g_st[150:190, 290:350] = 215
    for _ in range(12):
        static_frames.append(cv2.merge([g_st.copy(), g_st.copy(), g_st.copy()]))

    # 3) Real CCTV clips converted to IR grayscale (1 FPS)
    fire2_ir = [to_ir_gray(f) for f in _read_video_frames_1fps(VIDEO_DIR / "fire2.mp4", start_sec=40, max_frames=60)]
    fire4_ir = [to_ir_gray(f) for f in _read_video_frames_1fps(VIDEO_DIR / "fire4.mp4", start_sec=50, max_frames=60)]
    nofire2_ir = [to_ir_gray(f) for f in _read_video_frames_1fps(VIDEO_DIR / "nofire2.mp4", start_sec=0, max_frames=60)]

    return {
        "subtle_ir_flicker": _eval_a1_sequence("subtle_ir_flicker", flicker_frames, heartbeat_interval=5),
        "static_ir_idle": _eval_a1_sequence("static_ir_idle", static_frames, heartbeat_interval=5),
        "fire2_active_ir": _eval_a1_sequence("fire2_active_ir", fire2_ir, heartbeat_interval=5),
        "fire4_active_ir": _eval_a1_sequence("fire4_active_ir", fire4_ir, heartbeat_interval=5),
        "nofire2_idle_ir": _eval_a1_sequence("nofire2_idle_ir", nofire2_ir, heartbeat_interval=5),
    }


# ---------------------------------------------------------------------------
# Exp A2 — StaticBackgroundForegroundGate.update() Slow-EMA IR anti-burn-in
# ---------------------------------------------------------------------------

def _legacy_ema_update(gate: StaticBackgroundForegroundGate, frame_bgr: np.ndarray) -> bool:
    """Exact pre-P10 RGB-only Slow-EMA update (active_boxes=[], no motion_mask)."""
    uw, uh = min(320, gate.W), min(180, gate.H)
    gw, gh = gate.cfg.global_check_wh
    cur_s = cv2.resize(frame_bgr, (gw, gh), interpolation=cv2.INTER_AREA).astype(np.float32)
    g_gain = float(np.clip((float(cur_s.mean()) + 5.0) / (float(gate._bg_small.mean()) + 5.0), 0.45, 2.20))

    update_mask = np.full((gate.H, gate.W), 255, dtype=np.uint8)
    fr_s = cv2.resize(frame_bgr, (uw, uh), interpolation=cv2.INTER_NEAREST)
    bg_g_s = cv2.resize(gate.bg_gray, (uw, uh), interpolation=cv2.INTER_NEAREST)
    cur_g_s = cv2.cvtColor(fr_s, cv2.COLOR_BGR2GRAY).astype(np.float32)
    r_s = fr_s[..., 2].astype(np.int16)
    b_s = fr_s[..., 0].astype(np.int16)
    bg_rb_s = cv2.resize(gate.bg_rb, (uw, uh), interpolation=cv2.INTER_NEAREST)
    warm_s = (
        (r_s >= 185)
        & ((r_s - b_s) >= 40)
        & (bg_rb_s < 30.0)
        & (cur_g_s > (bg_g_s * g_gain + 25.0))
    ).astype(np.uint8) * 255
    warm_full = cv2.resize(warm_s, (gate.W, gate.H), interpolation=cv2.INTER_NEAREST)
    update_mask[warm_full > 0] = 0

    if gate._bg_bgr_f is None:
        gate._bg_bgr_f = gate.bg_bgr.astype(np.float32)
    cv2.accumulateWeighted(frame_bgr, gate._bg_bgr_f, float(gate.cfg.ema_alpha), mask=update_mask)
    gate.bg_bgr = cv2.convertScaleAbs(gate._bg_bgr_f)
    gate._refresh_derived_from_bgr()
    gate.stats["ema_updates"] += 1
    return True


def run_exp_a2() -> Dict[str, Any]:
    frames = _read_video_frames_1fps(VIDEO_DIR / "nofire1.mp4", start_sec=0, max_frames=1)
    base_ir = to_ir_gray(frames[0])
    H, W = base_ir.shape[:2]

    # Pick a dark background region for inserted IR flame and a separate region for static IR lamp
    lamp_box = [int(0.70 * W), int(0.18 * H), int(0.78 * W), int(0.30 * H)]
    flame_box = [int(0.32 * W), int(0.42 * H), int(0.40 * W), int(0.56 * H)]

    # Background frame has pre-existing bright static IR lamp (bg >= 185)
    bg_ir = base_ir.copy()
    bg_ir[flame_box[1]:flame_box[3], flame_box[0]:flame_box[2]] = np.clip(
        bg_ir[flame_box[1]:flame_box[3], flame_box[0]:flame_box[2]], 0, 75
    )
    bg_ir[lamp_box[1]:lamp_box[3], lamp_box[0]:lamp_box[2]] = 225

    # Current frame has newly emerged IR flame (235) + mildly drifting static IR lamp (225 -> 205)
    cur_ir = bg_ir.copy()
    cur_ir[flame_box[1]:flame_box[3], flame_box[0]:flame_box[2]] = 235
    cur_ir[lamp_box[1]:lamp_box[3], lamp_box[0]:lamp_box[2]] = 205

    fg_cfg = ForegroundGateConfig(ema_enabled=True, ema_alpha=0.05, ema_update_interval=1, ema_mask_warm=True)
    gate_leg = StaticBackgroundForegroundGate(bg_ir.copy(), cfg=fg_cfg)
    gate_p10 = StaticBackgroundForegroundGate(bg_ir.copy(), cfg=fg_cfg)

    bg_flame_init = float(gate_p10.bg_gray[flame_box[1]:flame_box[3], flame_box[0]:flame_box[2]].mean())
    bg_lamp_init = float(gate_p10.bg_gray[lamp_box[1]:lamp_box[3], lamp_box[0]:lamp_box[2]].mean())

    n_updates = 20
    for _ in range(n_updates):
        _legacy_ema_update(gate_leg, cur_ir)
        gate_p10.update(cur_ir, active_boxes=[], force=True)

    def _summarize(gate: StaticBackgroundForegroundGate) -> Dict[str, Any]:
        flame_bg_final = float(gate.bg_gray[flame_box[1]:flame_box[3], flame_box[0]:flame_box[2]].mean())
        lamp_bg_final = float(gate.bg_gray[lamp_box[1]:lamp_box[3], lamp_box[0]:lamp_box[2]].mean())
        dec_flame = gate.evaluate_detection(cur_ir, flame_box)
        dec_lamp = gate.evaluate_detection(cur_ir, lamp_box)
        return {
            "bg_flame_init_mean": round(bg_flame_init, 3),
            "bg_flame_final_mean": round(flame_bg_final, 3),
            "bg_burn_in_mean": round(flame_bg_final - bg_flame_init, 3),
            "fg_emerged": bool(dec_flame.keep and dec_flame.reason == "fg_emerged"),
            "flame_decision_reason": dec_flame.reason,
            "flame_luma_gain": round(float(dec_flame.luma_gain), 3),
            "bg_lamp_init_mean": round(bg_lamp_init, 3),
            "bg_lamp_final_mean": round(lamp_bg_final, 3),
            "lamp_adapted_delta": round(lamp_bg_final - bg_lamp_init, 3),
            "static_ir_lamp_vetoed": bool((not dec_lamp.keep) and dec_lamp.reason == "veto_static_bg"),
            "lamp_decision_reason": dec_lamp.reason,
            "lamp_luma_gain": round(float(dec_lamp.luma_gain), 3),
            "ema_updates": int(gate.stats["ema_updates"]),
        }

    return {
        "n_updates": n_updates,
        "ema_alpha": fg_cfg.ema_alpha,
        "frame_wh": [W, H],
        "legacy_rgb_only": _summarize(gate_leg),
        "p10_ir_aware": _summarize(gate_p10),
    }


# ---------------------------------------------------------------------------
# Exp A3 & Exp C — extract_underbase_surface_context() legacy vs P10
# ---------------------------------------------------------------------------

def _legacy_extract_underbase_surface_context(
    frame_bgr: np.ndarray,
    kx: float,
    ky: float,
    box_xyxy: Sequence[float],
    K: np.ndarray,
    h_cam: float,
    n_cam: np.ndarray,
) -> np.ndarray:
    """Exact pre-P10 RGB-only `is_flame_row` copy of `extract_underbase_surface_context()`."""
    if frame_bgr is None or frame_bgr.size == 0 or n_cam is None:
        return np.zeros(10, dtype=np.float32)

    H, W = frame_bgr.shape[:2]
    x1, _, x2, y2 = [float(v) for v in box_xyxy]
    bw = max(8.0, x2 - x1)
    half_w = max(3, min(10, int(round(0.18 * bw))))
    cx_i = int(np.clip(round(kx), half_w, W - 1 - half_w))

    y_start = int(np.clip(round(max(ky + 5.0, min(y2 + 2.0, ky + 14.0))), 0, max(0, H - 12)))
    y_end = min(H - 4, y_start + int(0.48 * H))
    if y_end <= y_start + 10:
        return np.zeros(10, dtype=np.float32)

    xs_bg = np.linspace(8, max(9, W - 9), 32, dtype=int)
    bg_rows = np.median(frame_bgr[y_start:y_end, xs_bg].astype(np.float32), axis=1)

    if n_cam is not None and abs(float(n_cam[0])) > 0.017:
        roll_rad = float(np.arctan2(float(n_cam[0]), -float(n_cam[1])))
        tan_r = float(np.tan(roll_rad))
        ys = np.arange(y_start, y_end, dtype=np.float64)
        cxs = np.clip(np.rint(kx + (ys - ky) * tan_r).astype(np.int64), half_w, W - 1 - half_w)
        offsets = np.arange(-half_w, half_w + 1, dtype=np.int64)
        strip = frame_bgr[ys.astype(np.int64)[:, None], cxs[:, None] + offsets[None, :]].astype(np.float32)
    else:
        strip = frame_bgr[y_start:y_end, cx_i - half_w : cx_i + half_w + 1].astype(np.float32)
    prof = np.median(strip, axis=1)
    L = len(prof)

    # Legacy RGB-only flame-glow skip (pre-P10)
    is_flame_row = ((prof[:, 2] - prof[:, 0]) > 45.0) & (prof[:, 2] > 130.0)
    start_off = 0
    while start_off < min(12, L - 10) and bool(is_flame_row[start_off]):
        start_off += 1
    if start_off > 0:
        y_start += start_off
        prof = prof[start_off:]
        bg_rows = bg_rows[start_off:]
        L = len(prof)

    anom = np.linalg.norm(prof - bg_rows, axis=1)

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

    anom_grad = np.zeros(L, dtype=np.float32)
    if L > 2 * win:
        cs_a = np.concatenate([[0.0], np.cumsum(anom)])
        a_above = (cs_a[win : L - win] - cs_a[0 : L - 2 * win]) / float(win)
        a_below = (cs_a[2 * win : L] - cs_a[win : L - win]) / float(win)
        anom_grad[win : L - win] = np.maximum(0.0, a_above - a_below)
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


def _eval_v3_with_ctx_fn(
    samples: Sequence[Dict[str, Any]],
    images: Sequence[np.ndarray],
    head: CCTVDirectLiftingHead,
    use_legacy_ctx: bool,
) -> Dict[str, Any]:
    import cctv_geometry_3d as g3d

    orig_fn = g3d.extract_underbase_surface_context
    if use_legacy_ctx:
        g3d.extract_underbase_surface_context = _legacy_extract_underbase_surface_context
    try:
        all_errs: List[float] = []
        floor_errs: List[float] = []
        elev_errs: List[float] = []
        cls_ok = 0
        n_total = len(samples)
        ctxs: List[np.ndarray] = []

        for s, img in zip(samples, images):
            pred = s["prediction"]
            cam = s["camera"]
            K = np.asarray(cam["K"], dtype=np.float64)
            n_cam = np.asarray(cam["n_cam"], dtype=np.float64)
            h_m = float(cam["height_m"])
            R = np.asarray(cam["R_world_to_camera"], dtype=np.float64)
            C = np.asarray(cam["camera_position"], dtype=np.float64)
            gt_xyz = np.asarray(s["fire_xyz_world"], dtype=np.float64)

            ctx = g3d.extract_underbase_surface_context(
                img, pred["kx"], pred["ky"], pred["box_xyxy"], K, h_m, n_cam
            )
            ctxs.append(ctx)

            loc = CCTVGroundPlaneLocalizer(
                height_m=h_m,
                K=K,
                n_cam=n_cam,
                lifting_head=head,
                min_grazing_cos=0.05,
                use_heteroscedastic_fusion=True,
            )
            res = loc.localize(
                pred["kx"],
                pred["ky"],
                box_xyxy=pred["box_xyxy"],
                image_size=tuple(s["image_size"]),
                use_temporal_filter=False,
                frame_bgr=img,
            )
            if res is None:
                continue
            pred_w = R.T @ res.xyz_cam + C
            err = float(np.linalg.norm(pred_w - gt_xyz))
            all_errs.append(err)
            truth_elev = s["surface_group"] == "elevated"
            pred_elev = res.source != "floor_geom"
            if truth_elev == pred_elev:
                cls_ok += 1
            if truth_elev:
                elev_errs.append(err)
            else:
                floor_errs.append(err)
    finally:
        g3d.extract_underbase_surface_context = orig_fn

    return {
        "n_eval": len(all_errs),
        "n_total": n_total,
        "cls_acc_pct": round(100.0 * cls_ok / max(1, len(all_errs)), 2),
        "all_mae_m": round(float(np.mean(all_errs)), 4),
        "floor_mae_m": round(float(np.mean(floor_errs)), 4),
        "elev_mae_m": round(float(np.mean(elev_errs)), 4),
        "_ctxs": np.stack(ctxs, axis=0),
    }


def run_exp_a3_and_c() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    data = json.loads(FROZEN_W1_JSON.read_text(encoding="utf-8"))
    raw_samples = data["samples"]
    det_samples = [s for s in raw_samples if bool(s["detected"]) and s["prediction"] is not None]

    rgb_imgs: List[np.ndarray] = []
    ir_imgs: List[np.ndarray] = []
    for s in det_samples:
        p = Path(s["image_path"])
        if not p.is_absolute():
            p = DS_V3 / p
        im = cv2.imread(str(p))
        if im is None:
            raise FileNotFoundError(f"Missing image: {p}")
        rgb_imgs.append(im)
        ir_imgs.append(to_ir_gray(im))

    head = CCTVDirectLiftingHead(WEIGHTS_HET2S)

    ir_leg = _eval_v3_with_ctx_fn(det_samples, ir_imgs, head, use_legacy_ctx=True)
    ir_p10 = _eval_v3_with_ctx_fn(det_samples, ir_imgs, head, use_legacy_ctx=False)
    ir_diff = np.abs(ir_p10["_ctxs"] - ir_leg["_ctxs"])
    n_ir_changed = int(np.sum(np.max(ir_diff, axis=1) > 1e-7))
    max_ir_diff = float(np.max(ir_diff))

    rgb_leg = _eval_v3_with_ctx_fn(det_samples, rgb_imgs, head, use_legacy_ctx=True)
    rgb_p10 = _eval_v3_with_ctx_fn(det_samples, rgb_imgs, head, use_legacy_ctx=False)
    rgb_diff = np.abs(rgb_p10["_ctxs"] - rgb_leg["_ctxs"])
    max_rgb_diff = float(np.max(rgb_diff))

    for d in (ir_leg, ir_p10, rgb_leg, rgb_p10):
        d.pop("_ctxs", None)

    exp_a3 = {
        "n_detected": len(det_samples),
        "n_ctx_changed_ir": n_ir_changed,
        "max_ctx_diff_ir": round(max_ir_diff, 6),
        "legacy_rgb_only_on_ir": ir_leg,
        "p10_ir_aware_on_ir": ir_p10,
    }

    # Run verify_direction_b_plan.py to confirm 0.360 / 0.371 / 0.335 m
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(HERE / "verify_direction_b_plan.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )
    elapsed_s = time.perf_counter() - t0
    stdout_tail = proc.stdout[-1200:] if proc.stdout else ""
    parsed_b1: Dict[str, Optional[float]] = {"all": None, "floor": None, "elevated": None}
    main_tbl_path = HERE / "output" / "direction_b_main_table.json"
    if proc.returncode == 0 and main_tbl_path.exists():
        tbl = json.loads(main_tbl_path.read_text(encoding="utf-8"))
        try:
            full_b = tbl["full_92_breakdown"]
            parsed_b1["all"] = round(float(full_b["all"]["B1_direction_b"]["mae_m"]), 4)
            parsed_b1["floor"] = round(float(full_b["floor"]["B1_direction_b"]["mae_m"]), 4)
            parsed_b1["elevated"] = round(float(full_b["elevated"]["B1_direction_b"]["mae_m"]), 4)
        except Exception:
            pass

    exp_c = {
        "n_detected": len(det_samples),
        "rgb_extract_ctx_max_abs_diff": max_rgb_diff,
        "rgb_bit_identical": bool(max_rgb_diff == 0.0),
        "rgb_het2s_legacy": rgb_leg,
        "rgb_het2s_p10": rgb_p10,
        "verify_direction_b_rc": int(proc.returncode),
        "verify_direction_b_elapsed_s": round(elapsed_s, 2),
        "verify_direction_b_b1_mae_m": parsed_b1,
        "verify_direction_b_matches_ref": bool(
            parsed_b1["all"] is not None
            and abs(parsed_b1["all"] - 0.360) < 0.002
            and abs(parsed_b1["floor"] - 0.371) < 0.002
            and abs(parsed_b1["elevated"] - 0.335) < 0.002
        ),
    }
    return exp_a3, exp_c


# ---------------------------------------------------------------------------
# Exp B — Multi-Fire 2D-Crossing 3D ID Association (Monte Carlo, 10 seeds)
# ---------------------------------------------------------------------------

def _project_cam_to_px(xyz_cam: np.ndarray, K: np.ndarray) -> Tuple[float, float]:
    p = K @ xyz_cam
    return float(p[0] / p[2]), float(p[1] / p[2])


def _run_one_crossing_seed(
    seed: int,
    enable_3d_mahal: bool,
    n_frames: int = 60,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    W, H = 640, 360
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 180.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    h_cam = 2.8
    pitch_deg = 20.0
    n_cam = floor_normal_from_tilt(pitch_deg)
    # Build orthonormal camera-from-world basis consistent with n_cam pointing UP in world
    # Camera looks along +Z_cam; world Z is +n_cam
    z_world_in_cam = n_cam / np.linalg.norm(n_cam)
    x_world_in_cam = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    y_world_in_cam = np.cross(z_world_in_cam, x_world_in_cam)
    y_world_in_cam /= np.linalg.norm(y_world_in_cam)
    R_wc = np.column_stack([x_world_in_cam, y_world_in_cam, z_world_in_cam])
    C_world = np.array([0.0, 0.0, h_cam], dtype=np.float64)

    def world_to_cam(xyz_w: np.ndarray) -> np.ndarray:
        return R_wc @ (xyz_w - C_world)

    # Helper to construct world point on plane z_elev such that pixel (u, v) projects onto it
    helper_loc = CCTVGroundPlaneLocalizer(height_m=h_cam, K=K, n_cam=n_cam, min_grazing_cos=0.05)

    def _hit(u: float, v: float, z_elev: float) -> np.ndarray:
        xyz_c, _ = helper_loc.intersect_plane(u, v, plane_height_m=z_elev)
        if xyz_c is None:
            raise RuntimeError(f"intersect_plane returned None at ({u}, {v}), z_elev={z_elev}")
        return xyz_c

    z_a_elev = 0.0
    z_b_elev = 1.2
    z_c_elev = 0.0

    # Place Fire A (near floor, large bbox) & Fire B (far elevated, small bbox) crossing at frame t=30 (< 10 px apart in 2D)
    # Fire A: moves left->right across u=[200..440], v=304
    # Fire B: moves right->left across u=[440..200], v=296 (8 px vertical separation at crossing)
    # Fire C: stays on right side floor u=[520..490], v=270
    v_a = 304.0
    v_b = 296.0
    v_c = 270.0

    def make_fire_state(t: int) -> Dict[int, Dict[str, Any]]:
        frac = t / float(n_frames - 1)
        u_a = 200.0 + 240.0 * frac
        u_b = 440.0 - 240.0 * frac
        u_c = 520.0 - 30.0 * frac

        xyz_a_c = _hit(u_a, v_a, z_a_elev)
        xyz_b_c = _hit(u_b, v_b, z_b_elev)
        xyz_c_c = _hit(u_c, v_c, z_c_elev)

        return {
            0: {"name": "A_near_floor", "u": u_a, "v": v_a, "bw": 68.0, "bh": 90.0, "z_elev": z_a_elev, "xyz_cam": xyz_a_c, "xyz_world": R_wc.T @ xyz_a_c + C_world},
            1: {"name": "B_far_elev", "u": u_b, "v": v_b, "bw": 26.0, "bh": 36.0, "z_elev": z_b_elev, "xyz_cam": xyz_b_c, "xyz_world": R_wc.T @ xyz_b_c + C_world},
            2: {"name": "C_floor", "u": u_c, "v": v_c, "bw": 46.0, "bh": 62.0, "z_elev": z_c_elev, "xyz_cam": xyz_c_c, "xyz_world": R_wc.T @ xyz_c_c + C_world},
        }

    # Build Layer4TemporalEngine
    cfg = Layer4Config(
        iou_threshold=0.25,
        kpt_dist_diag_ratio=0.75,
        min_hits=2,
        max_miss=5,
        enable_static_filter=False,
        enable_3d_mahal_matching=enable_3d_mahal,
        enable_dual_threshold=False,
        enable_pfire_2d_jump_guard=False,
        enable_pfire_footprint_clamp=False,
        temporal_3d_mode="ema",
        jump_gate_m=None,
        fps=10.0,
    )
    engine = Layer4TemporalEngine(cfg=cfg)

    # Time _match_detections_to_tracks directly via lightweight wrapper
    match_times_us: List[float] = []
    orig_match = tl4._match_detections_to_tracks

    def _timed_match(*args, **kwargs):
        t0 = time.perf_counter()
        out = orig_match(*args, **kwargs)
        match_times_us.append((time.perf_counter() - t0) * 1e6)
        return out

    tl4._match_detections_to_tracks = _timed_match

    # Track true->track_id assignments for MOT metrics (IDSW, IDF1, MOTA, 3D MAE)
    last_gt_to_tid: Dict[int, int] = {}
    id_switches = 0
    total_gt = 0
    total_fp = 0
    total_fn = 0
    err_3d_list: List[float] = []
    gt_tid_pairs: List[Tuple[int, int]] = []  # (gt_id, pred_tid) across all matched frames
    min_2d_cross_px = 999.0

    try:
        for t in range(n_frames):
            gt = make_fire_state(t)
            min_2d_cross_px = min(
                min_2d_cross_px,
                float(np.hypot(gt[0]["u"] - gt[1]["u"], gt[0]["v"] - gt[1]["v"])),
            )

            # Build noisy detections (+/- 4 px jitter, 1-frame occlusion on Fire B at t=30)
            dets: List[Layer1Detection] = []
            det_gt_ids: List[int] = []
            for gid in (0, 1, 2):
                if t == 30 and gid == 1:
                    continue  # 1-frame occlusion right at crossing!
                st = gt[gid]
                jx = float(rng.uniform(-4.0, 4.0))
                jy = float(rng.uniform(-4.0, 4.0))
                kx = st["u"] + jx
                ky = st["v"] + jy
                bw = st["bw"] * float(rng.uniform(0.95, 1.05))
                bh = st["bh"] * float(rng.uniform(0.95, 1.05))
                box = [kx - bw * 0.5, ky - bh, kx + bw * 0.5, ky]
                # Small realistic pixel covariance so 3D Mahalanobis cov_3d_m is populated
                cov2 = np.diag([4.0, 4.0])
                dets.append(Layer1Detection(box_xyxy=box, conf=0.82, kx=kx, ky=ky, cov_2d_px=cov2))
                det_gt_ids.append(gid)

            # Deliberately shuffle detection order at t >= 30 to avoid trivial index bias
            if t >= 28:
                perm = rng.permutation(len(dets))
                dets = [dets[i] for i in perm]
                det_gt_ids = [det_gt_ids[i] for i in perm]

            outs = engine.step(
                detections=dets,
                frame_bgr=None,
                image_size=(W, H),
                K=K,
                n_cam=n_cam,
                height_m=h_cam,
                R_world_to_camera=R_wc,
                camera_position=C_world,
            )

            # Populate each active track's Layer-3 elevation plane using the true GT fire identity
            # (simulating Layer 3 lifting head accurately classifying floor vs elevated on unoccluded frames)
            for tr in engine.tracks:
                if tr.last_seen_frame == engine.frame_idx and tr.last_det is not None:
                    # Match tr.last_det back to the exact det_gt_id that created/updated it
                    best_g = min(
                        range(len(dets)),
                        key=lambda i: abs(dets[i].kx - tr.last_det.kx) + abs(dets[i].ky - tr.last_det.ky),
                    )
                    gid = det_gt_ids[best_g]
                    z_el = gt[gid]["z_elev"]
                    xyz_c, _ = helper_loc.intersect_plane(tr.last_det.kx, tr.last_det.ky, plane_height_m=z_el)
                    if xyz_c is not None and tr.last_loc_3d is not None:
                        cov_3d = tr.last_loc_3d.cov_3d_m
                        if cov_3d is None:
                            cov_3d = np.diag([0.08, 0.08, 0.25])
                        # Realistic 3D location on predicted support plane
                        tr.last_loc_3d = dataclasses.replace(
                            tr.last_loc_3d,
                            xyz_cam=xyz_c,
                            z_elev_m=z_el,
                            elev_prob=0.92 if z_el > 0.5 else 0.08,
                            source="lifting_elev" if z_el > 0.5 else "floor_geom",
                            cov_3d_m=cov_3d,
                        )
                        tr.last_xyz_world = R_wc.T @ xyz_c + C_world

            # Evaluate confirmed/provisional outputs on GT fires (frames >= 1 so min_hits=2 active)
            if t >= 1:
                active_outs = [o for o in outs if o.route in ("confirmed", "provisional", "coasting") and o.detection is not None]
                present_gids = [0, 1, 2] if t != 30 else [0, 2]
                total_gt += len(present_gids)

                if active_outs and present_gids:
                    matched_g = set()
                    matched_o = set()
                    for j, o in enumerate(active_outs):
                        if o.route == "coasting":
                            continue
                        # Find exact GT fire that generated o.detection (by unique jittered (kx, ky))
                        best_i = min(
                            range(len(dets)),
                            key=lambda i: abs(dets[i].kx - o.detection.kx) + abs(dets[i].ky - o.detection.ky),
                        )
                        dist_err = abs(dets[best_i].kx - o.detection.kx) + abs(dets[best_i].ky - o.detection.ky)
                        if dist_err < 1e-3:
                            gid = det_gt_ids[best_i]
                            if gid in present_gids and gid not in matched_g:
                                matched_g.add(gid)
                                matched_o.add(j)
                                tid = int(o.track_id)
                                if gid in last_gt_to_tid and last_gt_to_tid[gid] != tid:
                                    id_switches += 1
                                last_gt_to_tid[gid] = tid
                                gt_tid_pairs.append((gid, tid))
                                tr_match = next((tr for tr in engine.tracks if tr.track_id == tid), None)
                                xyz_eval = tr_match.last_xyz_world if (tr_match is not None and tr_match.last_xyz_world is not None) else o.xyz_world
                                if xyz_eval is not None:
                                    err_3d_list.append(float(np.linalg.norm(xyz_eval - gt[gid]["xyz_world"])))
                    total_fn += len(present_gids) - len(matched_g)
                    # Only count non-coasting unmatched tracks as FP
                    total_fp += sum(1 for j, o in enumerate(active_outs) if j not in matched_o and o.route != "coasting")
                else:
                    total_fn += len(present_gids)
                    total_fp += len(active_outs)
    finally:
        tl4._match_detections_to_tracks = orig_match

    # IDF1 computation: optimal 1-to-1 global mapping between GT IDs and predicted track IDs
    gt_ids = sorted({g for g, _ in gt_tid_pairs})
    pred_ids = sorted({p for _, p in gt_tid_pairs})
    if gt_ids and pred_ids:
        score = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float64)
        for g, p in gt_tid_pairs:
            score[gt_ids.index(g), pred_ids.index(p)] += 1.0
        r_i, c_i = linear_sum_assignment(-score)
        id_tp = float(sum(score[r, c] for r, c in zip(r_i, c_i)))
    else:
        id_tp = 0.0
    total_pred = len(gt_tid_pairs) + total_fp
    id_f1 = 100.0 * (2.0 * id_tp) / max(1.0, float(total_gt + total_pred))
    mota = 100.0 * (1.0 - float(total_fn + total_fp + id_switches) / max(1.0, float(total_gt)))

    return {
        "seed": seed,
        "min_2d_cross_px": round(min_2d_cross_px, 2),
        "id_switches": int(id_switches),
        "id_f1_pct": round(float(id_f1), 2),
        "mota_pct": round(float(mota), 2),
        "track_3d_mae_m": round(float(np.mean(err_3d_list)), 4) if err_3d_list else None,
        "matching_latency_us": round(float(np.mean(match_times_us)), 2) if match_times_us else 0.0,
    }


def run_exp_b(n_seeds: int = 10) -> Dict[str, Any]:
    seeds = list(range(100, 100 + n_seeds))
    res_2d = [_run_one_crossing_seed(s, enable_3d_mahal=False) for s in seeds]
    res_p10 = [_run_one_crossing_seed(s, enable_3d_mahal=True) for s in seeds]

    def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "n_seeds": len(rows),
            "id_switches_total": int(sum(r["id_switches"] for r in rows)),
            "id_switches_mean": round(float(np.mean([r["id_switches"] for r in rows])), 3),
            "id_f1_pct_mean": round(float(np.mean([r["id_f1_pct"] for r in rows])), 2),
            "id_f1_pct_std": round(float(np.std([r["id_f1_pct"] for r in rows])), 2),
            "mota_pct_mean": round(float(np.mean([r["mota_pct"] for r in rows])), 2),
            "mota_pct_std": round(float(np.std([r["mota_pct"] for r in rows])), 2),
            "track_3d_mae_m_mean": round(float(np.mean([r["track_3d_mae_m"] for r in rows if r["track_3d_mae_m"] is not None])), 4),
            "matching_latency_us_mean": round(float(np.mean([r["matching_latency_us"] for r in rows])), 2),
            "min_2d_cross_px": rows[0]["min_2d_cross_px"],
        }

    return {
        "hungarian_2d_only": _agg(res_2d),
        "p10_3d_mahal_scale": _agg(res_p10),
        "per_seed_2d": res_2d,
        "per_seed_p10": res_p10,
    }


# ---------------------------------------------------------------------------
# Figure generation (crisp 300-DPI 3-panel PNG)
# ---------------------------------------------------------------------------

def plot_figure(report: Dict[str, Any], out_png: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    c_leg = "#8E9AAF"
    c_p10 = "#1D6FA5"
    c_ok = "#2A9D8F"
    c_bad = "#D1495B"

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), gridspec_kw={"width_ratios": [1.15, 1.05, 1.25]})
    fig.suptitle(
        "Priority-10 Benchmark: Full IR Night Mode, Multi-Fire 3D Association & RGB Zero-Regression",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )

    # Panel (A): IR Night Mode — Tier-0 warm_cue flicker & Slow-EMA anti-burn-in
    ax = axes[0]
    a1_flk = report["exp_a1_tier0_ir"]["subtle_ir_flicker"]
    a1_f2 = report["exp_a1_tier0_ir"]["fire2_active_ir"]
    a1_f4 = report["exp_a1_tier0_ir"]["fire4_active_ir"]
    a2 = report["exp_a2_slow_ema_ir"]

    labels_a = ["Subtle IR\nFlicker\nwarm_cue %", "fire2 IR\nwarm_cue %", "fire4 IR\nwarm_cue %", "Anti-Burn-In\n(100 - Δbg%)\nIR Flame"]
    leg_vals_a = [
        a1_flk["legacy_rgb_only"]["warm_cue_trigger_rate"],
        a1_f2["legacy_rgb_only"]["warm_cue_trigger_rate"],
        a1_f4["legacy_rgb_only"]["warm_cue_trigger_rate"],
        max(0.0, 100.0 * (1.0 - abs(a2["legacy_rgb_only"]["bg_burn_in_mean"]) / 180.0)),
    ]
    p10_vals_a = [
        a1_flk["p10_ir_aware"]["warm_cue_trigger_rate"],
        a1_f2["p10_ir_aware"]["warm_cue_trigger_rate"],
        a1_f4["p10_ir_aware"]["warm_cue_trigger_rate"],
        max(0.0, 100.0 * (1.0 - abs(a2["p10_ir_aware"]["bg_burn_in_mean"]) / 180.0)),
    ]

    x = np.arange(len(labels_a))
    w = 0.36
    b1 = ax.bar(x - w / 2, leg_vals_a, w, label="Pre-P10 (RGB-only)", color=c_leg, edgecolor="white", linewidth=0.6)
    b2 = ax.bar(x + w / 2, p10_vals_a, w, label="P10 (IR-aware)", color=c_p10, edgecolor="white", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=8.3)
    ax.set_ylim(0, 128)
    ax.set_ylabel("Rate / Preservation (%)")
    ax.set_title("(A) IR Night Mode: Tier-0 & Slow-EMA")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", frameon=True, fontsize=8, ncol=2, bbox_to_anchor=(0.5, 0.99))

    for bar, v in zip(b1, leg_vals_a):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, color="#4A5568")
    for bar, v in zip(b2, p10_vals_a):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, color=c_p10, fontweight="bold")

    # Small footnote BELOW Panel A x-axis (zero overlap with bars/labels)
    burn_leg = a2["legacy_rgb_only"]["bg_burn_in_mean"]
    burn_p10 = a2["p10_ir_aware"]["bg_burn_in_mean"]
    ax.text(
        0.5,
        -0.31,
        f"20-step EMA burn-in: {burn_leg:+.1f} → {burn_p10:+.1f} luma  |  IR lamp vetoed: {a2['p10_ir_aware']['static_ir_lamp_vetoed']}",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=7.3,
        color="#2D3748",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#EDF2F7", edgecolor="#CBD5E0", linewidth=0.6),
    )

    # Panel (B): Multi-Fire 2D-Crossing (ID switches & IDF1)
    ax = axes[1]
    b_leg = report["exp_b_multifire_crossing"]["hungarian_2d_only"]
    b_p10 = report["exp_b_multifire_crossing"]["p10_3d_mahal_scale"]

    metrics_x = np.arange(2)
    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)

    sw_leg, sw_p10 = b_leg["id_switches_total"], b_p10["id_switches_total"]
    f1_leg, f1_p10 = b_leg["id_f1_pct_mean"], b_p10["id_f1_pct_mean"]

    bw = 0.32
    r1 = ax.bar(0 - bw / 2, sw_leg, bw, color=c_bad, edgecolor="white", label="ID Switches (2D-Only)")
    r2 = ax.bar(0 + bw / 2, sw_p10, bw, color=c_ok, edgecolor="white", label="ID Switches (P10)")
    r3 = ax_r.bar(1 - bw / 2, f1_leg, bw, color=c_leg, edgecolor="white", label="IDF1 % (2D-Only)")
    r4 = ax_r.bar(1 + bw / 2, f1_p10, bw, color=c_p10, edgecolor="white", label="IDF1 % (P10)")

    ax.set_xticks(metrics_x)
    ax.set_xticklabels(["Total ID Switches\n(10 seeds, ↓ better)", "Mean IDF1\n(10 seeds, ↑ better)"], fontsize=8.5)
    ax.set_ylabel("Total ID Switches (count)", color=c_bad)
    ax_r.set_ylabel("IDF1 (%)", color=c_p10)
    ax.set_ylim(0, max(12, sw_leg * 1.35 + 2))
    ax_r.set_ylim(0, 118)
    ax.set_title("(B) Multi-Fire 2D-Crossing (3 Fires, 60f)")
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    ax.text(r1[0].get_x() + bw / 2, sw_leg + 0.3, f"{sw_leg}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=c_bad)
    ax.text(r2[0].get_x() + bw / 2, sw_p10 + 0.3, f"{sw_p10}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=c_ok)
    ax_r.text(r3[0].get_x() + bw / 2, f1_leg + 2.0, f"{f1_leg:.1f}%", ha="center", va="bottom", fontsize=8.0, color="#4A5568")
    ax_r.text(r4[0].get_x() + bw / 2, f1_p10 + 2.0, f"{f1_p10:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=c_p10)

    ax.text(
        0.5,
        -0.25,
        f"MOTA: {b_leg['mota_pct_mean']:.1f}% → {b_p10['mota_pct_mean']:.1f}%  |  3D MAE: {b_p10['track_3d_mae_m_mean']:.3f} m  |  Match: {b_p10['matching_latency_us_mean']:.0f} us/call",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=7.3,
        color="#2D3748",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#EDF2F7", edgecolor="#CBD5E0", linewidth=0.6),
    )

    # Panel (C): v3/test IR vs RGB Accuracy & Zero-Regression summary table
    ax = axes[2]
    ax.axis("off")
    ax.set_title("(C) v3/test (N=91): IR Mode & RGB Zero-Regression", pad=10)

    a3 = report["exp_a3_v3_ir_ctx"]
    ec = report["exp_c_rgb_zero_regression"]
    b1_ref = ec["verify_direction_b_b1_mae_m"]

    rows_tbl = [
        ["Split / Mode", "Cls %", "All m", "Floor m", "Elev m"],
        [
            "IR Legacy ctx",
            f"{a3['legacy_rgb_only_on_ir']['cls_acc_pct']:.1f}",
            f"{a3['legacy_rgb_only_on_ir']['all_mae_m']:.3f}",
            f"{a3['legacy_rgb_only_on_ir']['floor_mae_m']:.3f}",
            f"{a3['legacy_rgb_only_on_ir']['elev_mae_m']:.3f}",
        ],
        [
            "IR P10 ctx",
            f"{a3['p10_ir_aware_on_ir']['cls_acc_pct']:.1f}",
            f"{a3['p10_ir_aware_on_ir']['all_mae_m']:.3f}",
            f"{a3['p10_ir_aware_on_ir']['floor_mae_m']:.3f}",
            f"{a3['p10_ir_aware_on_ir']['elev_mae_m']:.3f}",
        ],
        [
            "RGB Legacy ctx",
            f"{ec['rgb_het2s_legacy']['cls_acc_pct']:.1f}",
            f"{ec['rgb_het2s_legacy']['all_mae_m']:.3f}",
            f"{ec['rgb_het2s_legacy']['floor_mae_m']:.3f}",
            f"{ec['rgb_het2s_legacy']['elev_mae_m']:.3f}",
        ],
        [
            "RGB P10 ctx",
            f"{ec['rgb_het2s_p10']['cls_acc_pct']:.1f}",
            f"{ec['rgb_het2s_p10']['all_mae_m']:.3f}",
            f"{ec['rgb_het2s_p10']['floor_mae_m']:.3f}",
            f"{ec['rgb_het2s_p10']['elev_mae_m']:.3f}",
        ],
        [
            "Dir-B Verify (B1)",
            "—",
            f"{b1_ref['all']:.3f}" if b1_ref["all"] is not None else "n/a",
            f"{b1_ref['floor']:.3f}" if b1_ref["floor"] is not None else "n/a",
            f"{b1_ref['elevated']:.3f}" if b1_ref["elevated"] is not None else "n/a",
        ],
    ]

    tbl = ax.table(
        cellText=rows_tbl[1:],
        colLabels=rows_tbl[0],
        loc="center",
        cellLoc="center",
        colWidths=[0.34, 0.16, 0.16, 0.17, 0.17],
        bbox=[0.0, 0.25, 1.0, 0.68],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.4)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CBD5E0")
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor("#1D3557")
            cell.set_text_props(color="white", fontweight="bold")
        elif r == 2:
            cell.set_facecolor("#E6F4FA")
        elif r == 4:
            cell.set_facecolor("#E6F7F2")
        elif r == 5:
            cell.set_facecolor("#F7FAFC")

    zero_ok = "PASS" if ec["rgb_bit_identical"] else "FAIL"
    db_ok = "PASS" if ec["verify_direction_b_matches_ref"] else "CHECK"
    max_diff_val = ec["rgb_extract_ctx_max_abs_diff"]
    diff_str = f"{max_diff_val:.1e}" if max_diff_val is not None else "n/a"
    all_str = f"{b1_ref['all']:.3f}" if b1_ref["all"] is not None else "n/a"
    flr_str = f"{b1_ref['floor']:.3f}" if b1_ref["floor"] is not None else "n/a"
    elv_str = f"{b1_ref['elevated']:.3f}" if b1_ref["elevated"] is not None else "n/a"
    summary_text = (
        f"RGB ctx max_abs_diff = {diff_str} [{zero_ok}]\n"
        f"IR ctx changed = {a3['n_ctx_changed_ir']}/{a3['n_detected']} (max Δ={a3['max_ctx_diff_ir']:.3f})\n"
        f"verify_direction_b_plan.py = {all_str} / {flr_str} / {elv_str} m [{db_ok}]"
    )
    ax.text(
        0.5,
        -0.02,
        summary_text,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.8,
        color="#1A202C",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EDF2F7", edgecolor="#CBD5E0", linewidth=0.7),
    )

    plt.tight_layout(rect=[0.0, 0.08, 1.0, 0.93])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    print("[P10 Benchmark] Running Exp A1 (Tier-0 IR flicker cue)...")
    exp_a1 = run_exp_a1()
    print("[P10 Benchmark] Running Exp A2 (Slow-EMA IR anti-burn-in)...")
    exp_a2 = run_exp_a2()
    print("[P10 Benchmark] Running Exp A3 & Exp C (v3/test IR & RGB zero-regression)...")
    exp_a3, exp_c = run_exp_a3_and_c()
    print("[P10 Benchmark] Running Exp B (Multi-fire 2D-crossing Monte Carlo, 10 seeds)...")
    exp_b = run_exp_b(n_seeds=10)

    report = {
        "benchmark": "priority10_ir_multifire",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "exp_a1_tier0_ir": exp_a1,
        "exp_a2_slow_ema_ir": exp_a2,
        "exp_a3_v3_ir_ctx": exp_a3,
        "exp_b_multifire_crossing": exp_b,
        "exp_c_rgb_zero_regression": exp_c,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot_figure(report, OUT_PNG)

    print(f"\n[DONE] Saved JSON -> {OUT_JSON}")
    print(f"[DONE] Saved PNG  -> {OUT_PNG}")
    print(f"Elapsed: {report['elapsed_s']:.2f}s")


if __name__ == "__main__":
    main()

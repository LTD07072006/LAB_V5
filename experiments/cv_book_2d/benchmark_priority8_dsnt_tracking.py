"""
Priority-8 Benchmark: Tier-2 Track-ROI Bottleneck Fix + Tier-2.5 DSNT Inter-Frame Tracking
=========================================================================================
Evaluates:
  Exp A: M0_A2v2_Full768 vs M1_P4_TrackROI vs M2_P8_TrackROI_Fixed vs M3_P8_Tier25_DSNT
         on the exact 3 CCTV clips from `benchmark_priority4_runtime.py`:
           - fire2_active (45-95s, 100f, 2 FPS)
           - fire4_active (52-86s, 71f, 2 FPS)
           - nofire2_idle (0-30s, 60f, 2 FPS)
         plus unit latencies (768 M3, 384 M3, DSNT v7_pw 64x64 5-ch).
  Exp B: 2 mandatory safety stress tests on `fire2_active`:
           1. Fire-Extinguish Latency (inject clean background frame during active Tier-2.5)
           2. Sudden Secondary Fire Outside ROI (paste bright warm fire patch outside 2.4x ROI)

Outputs:
  - experiments/cv_book_2d/output/paper_priority8_dsnt_tracking.json
  - experiments/cv_book_2d/output/paper_priority8_dsnt_tracking.png (300-DPI 3-panel figure)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"d:\LAB\FireGrounder-V3")
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))
sys.path.insert(0, str(ROOT / "experiments" / "cv_book_2d"))

from benchmark_priority4_runtime import (
    SOUP_384,
    SOUP_768,
    _extract_clip_frames,
    _resolve_video,
)
from cctv_4layer_pipeline import (
    AdaptiveLayer1Config,
    CameraCalibrationProfile,
    FireCCTV4LayerPipeline,
)
from dsnt_uncertainty import DEFAULT_DSNT_PW_ONNX, DSNTUncertaintyEstimator
from static_bg_foreground_gate import ForegroundGateConfig
from temporal_layer4 import Layer4Config, TrackState, bbox_iou

OUT_JSON = ROOT / "experiments" / "cv_book_2d" / "output" / "paper_priority8_dsnt_tracking.json"
OUT_PNG = ROOT / "experiments" / "cv_book_2d" / "output" / "paper_priority8_dsnt_tracking.png"

CONFIG_SPECS: List[Tuple[str, str, Dict]] = [
    (
        "M0_A2v2_Full768",
        "M0: Full768",
        dict(
            enable_track_roi=False,
            enable_dsnt_track=False,
        ),
    ),
    (
        "M1_P4_TrackROI",
        "M1: P4 ROI",
        dict(
            enable_track_roi=True,
            roi_allow_miss_frames=0,
            roi_track_conf=None,
            roi_outside_min_cc_px=1,
            roi_outside_warm_diff_thr=10.0,
            enable_dsnt_track=False,
        ),
    ),
    (
        "M2_P8_TrackROI_Fixed",
        "M2: P8 ROI",
        dict(
            enable_track_roi=True,
            roi_allow_miss_frames=1,
            roi_track_conf=0.30,
            roi_outside_min_cc_px=18,
            enable_dsnt_track=False,
        ),
    ),
    (
        "M3_P8_Tier25_DSNT",
        "M3: P8 DSNT",
        dict(
            enable_track_roi=True,
            roi_allow_miss_frames=1,
            roi_track_conf=0.30,
            roi_outside_min_cc_px=18,
            enable_dsnt_track=True,
            dsnt_track_max_streak=5,
        ),
    ),
]


def _build_pipeline(
    W: int,
    H: int,
    bg_frame: np.ndarray,
    a2_kwargs: Dict,
    sample_fps: float = 2.0,
) -> FireCCTV4LayerPipeline:
    cam = CameraCalibrationProfile.from_fov(W, H, 70.0, 2.8, 20.0)
    l4_cfg = Layer4Config(
        min_hits=2,
        provisional_conf=0.75,
        enable_static_filter=True,
        fps=sample_fps,
        enable_horizon_ceiling_filter=False,
    )
    a2_cfg = AdaptiveLayer1Config(
        enabled=True,
        heartbeat_interval=5,
        fast_conf_thr=0.15,
        escalate_cooldown_frames=2,
        roi_fullframe_interval=8,
        **a2_kwargs,
    )
    pipe = FireCCTV4LayerPipeline(
        onnx_path=SOUP_768,
        camera=cam,
        lifting_weights=None,
        fast_onnx_path=SOUP_384,
        fast_imgsz=384,
        adaptive_cfg=a2_cfg,
        layer4_cfg=l4_cfg,
        imgsz=768,
        conf_thr=0.50,
        num_threads=4,
    )
    pipe.set_static_background_reference(bg_frame, cfg=ForegroundGateConfig(ema_enabled=False))
    return pipe


def _measure_unit_latencies() -> Dict:
    cam = CameraCalibrationProfile.from_fov(1280, 720, 70.0, 2.8, 20.0)
    dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
    out: Dict[str, float] = {}
    for key, path, sz in [("unit_ms_768", SOUP_768, 768), ("unit_ms_384", SOUP_384, 384)]:
        pipe = FireCCTV4LayerPipeline(path, cam, lifting_weights=None, imgsz=sz, conf_thr=0.50, num_threads=4)
        for _ in range(2):
            pipe.detect_layer1(dummy, conf_thr=0.50)
        ts = []
        for _ in range(7):
            t0 = time.perf_counter()
            pipe.detect_layer1(dummy, conf_thr=0.50)
            ts.append((time.perf_counter() - t0) * 1000.0)
        out[key] = round(float(np.median(ts)), 2)

    dsnt_est = DSNTUncertaintyEstimator(DEFAULT_DSNT_PW_ONNX)
    box = [520.0, 340.0, 620.0, 460.0]
    kx, ky = 570.0, 445.0
    for _ in range(5):
        dsnt_est.estimate(dummy, box, kx, ky)
    ts_d = []
    for _ in range(20):
        t0 = time.perf_counter()
        dsnt_est.estimate(dummy, box, kx, ky)
        ts_d.append((time.perf_counter() - t0) * 1000.0)
    out["unit_ms_dsnt_pw_64x64"] = round(float(np.median(ts_d)), 2)

    print(
        f"  [Unit Latency] 768={out['unit_ms_768']} ms | 384={out['unit_ms_384']} ms "
        f"| DSNT_v7_pw(64x64 5ch)={out['unit_ms_dsnt_pw_64x64']} ms",
        flush=True,
    )
    return out


def _run_clip_timed(
    frames: List[np.ndarray],
    bg_frame: np.ndarray,
    W: int,
    H: int,
    a2_kwargs: Dict,
    sample_fps: float = 2.0,
) -> Dict:
    pipe = _build_pipeline(W, H, bg_frame, a2_kwargs, sample_fps=sample_fps)

    # Warmup ONNX Runtime graphs once before timing
    pipe.detect_layer1(frames[0], conf_thr=0.50)
    if pipe.fast_sess is not None:
        pipe._run_session(pipe.fast_sess, pipe.fast_input_name, pipe.fast_imgsz, frames[0], 0.15)
    if pipe.dsnt_estimator is not None:
        pipe.dsnt_estimator.estimate(frames[0], [0.35 * W, 0.35 * H, 0.65 * W, 0.65 * H], 0.5 * W, 0.6 * H)
    pipe.reset()

    per_frame_alerts = []
    t0 = time.perf_counter()
    for i, fr in enumerate(frames):
        outs = pipe.process_frame(fr)
        als = [o for o in outs if o.alert and o.detection is not None]
        if als:
            top = als[0].detection
            per_frame_alerts.append({
                "idx": i,
                "box": [float(v) for v in top.box_xyxy],
                "kx": float(top.kx),
                "ky": float(top.ky),
                "conf": float(top.conf),
            })
        else:
            per_frame_alerts.append(None)
    elapsed_s = time.perf_counter() - t0
    st = pipe.adaptive_gate.stats
    n = max(1, len(frames))
    t0_cnt = int(st.get("tier0_skip", 0))
    t1_cnt = int(st.get("tier1_fast_only", 0))
    d25_cnt = int(st.get("tier25_dsnt", 0))
    roi_cnt = int(st.get("tier2_track_roi", 0))
    t2_cnt = int(st.get("tier2_highres", 0))
    return {
        "n_frames": len(frames),
        "elapsed_s": round(elapsed_s, 3),
        "ms_per_frame": round(elapsed_s * 1000.0 / n, 2),
        "fps": round(n / max(elapsed_s, 1e-6), 2),
        "alert_frames": sum(1 for x in per_frame_alerts if x is not None),
        "tier0_skip": t0_cnt,
        "tier1_fast_only": t1_cnt,
        "tier25_dsnt": d25_cnt,
        "tier2_track_roi": roi_cnt,
        "tier2_highres": t2_cnt,
        "tier_pct": {
            "T0": round(t0_cnt / n * 100.0, 1),
            "T1": round(t1_cnt / n * 100.0, 1),
            "D25": round(d25_cnt / n * 100.0, 1),
            "ROI": round(roi_cnt / n * 100.0, 1),
            "T2": round(t2_cnt / n * 100.0, 1),
        },
        "_alerts": per_frame_alerts,
    }


def _compute_fidelity(base_alerts: List[Optional[Dict]], cand_alerts: List[Optional[Dict]]) -> Dict:
    ious, kpt_dists = [], []
    for a, b in zip(base_alerts, cand_alerts):
        if a is not None and b is not None:
            ious.append(bbox_iou(a["box"], b["box"]))
            kpt_dists.append(float(np.hypot(a["kx"] - b["kx"], a["ky"] - b["ky"])))
    return {
        "paired_alert_frames": len(ious),
        "mean_iou_on_both_alert": round(float(np.mean(ious)), 4) if ious else None,
        "mean_kpt_dist_px": round(float(np.mean(kpt_dists)), 2) if kpt_dists else None,
        "median_kpt_dist_px": round(float(np.median(kpt_dists)), 2) if kpt_dists else None,
    }


def run_exp_a_head_to_head() -> Tuple[Dict, List[np.ndarray], np.ndarray, int, int]:
    print("=== Exp A: M0-M3 Head-to-Head on Real CCTV Clips (V6-Soup a50 M3 384->768 + DSNT v7_pw) ===", flush=True)
    unit_lat = _measure_unit_latencies()
    clips = [
        ("fire2_active", "fire2.mp4", 45.0, 95.0, 2.0),
        ("fire4_active", "fire4.mp4", 52.0, 86.0, 2.0),
        ("nofire2_idle", "nofire2.mp4", 0.0, 30.0, 2.0),
    ]
    out: Dict = {"unit_latencies": unit_lat}
    fire2_cache = None

    for label, fname, s_sec, e_sec, sfps in clips:
        vp = _resolve_video(fname)
        frames, bg, W, H, _ = _extract_clip_frames(vp, s_sec, e_sec, sample_fps=sfps)
        if label == "fire2_active":
            fire2_cache = (frames, bg, W, H)
        print(f"\n  Clip: {label} ({fname}, {W}x{H}, {len(frames)}f @ {sfps} FPS)", flush=True)

        configs_out: Dict[str, Dict] = {}
        base_alerts: Optional[List[Optional[Dict]]] = None
        base_ms: float = 1.0

        for cfg_key, _, a2_kwargs in CONFIG_SPECS:
            res = _run_clip_timed(frames, bg, W, H, a2_kwargs, sample_fps=sfps)
            alerts = res.pop("_alerts")
            if base_alerts is None:
                base_alerts = alerts
                base_ms = max(res["ms_per_frame"], 1e-6)
                res["speedup_x"] = 1.0
                res.update(_compute_fidelity(base_alerts, alerts))
            else:
                res["speedup_x"] = round(base_ms / max(res["ms_per_frame"], 1e-6), 3)
                res.update(_compute_fidelity(base_alerts, alerts))
            configs_out[cfg_key] = res
            tp = res["tier_pct"]
            print(
                f"    [{cfg_key:20s}] {res['ms_per_frame']:6.1f} ms ({res['fps']:5.2f} FPS, {res['speedup_x']:4.2f}x) "
                f"al={res['alert_frames']:3d}/{res['n_frames']} "
                f"| T0={tp['T0']:4.1f}% T1={tp['T1']:4.1f}% D25={tp['D25']:4.1f}% ROI={tp['ROI']:4.1f}% T2={tp['T2']:4.1f}% "
                f"| IoU={res['mean_iou_on_both_alert']} kpt_med={res['median_kpt_dist_px']}px",
                flush=True,
            )

        out[label] = {
            "video": fname,
            "resolution": [W, H],
            "window_sec": [s_sec, e_sec],
            "sample_fps": sfps,
            "n_frames": len(frames),
            "configs": configs_out,
        }

    assert fire2_cache is not None
    return out, fire2_cache[0], fire2_cache[1], fire2_cache[2], fire2_cache[3]


def _compute_24x_roi_crop(
    box: List[float],
    W: int,
    H: int,
    expand_scale: float = 2.4,
    min_side_px: int = 320,
    max_side_ratio: float = 0.78,
) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    bmax = max(bw, bh)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    max_dim = float(max(W, H))
    side = min(max_side_ratio * max_dim, max(float(min_side_px), expand_scale * bmax))
    rx1 = int(max(0, round(cx - 0.5 * side)))
    ry1 = int(max(0, round(cy - 0.5 * side)))
    rx2 = int(min(W, round(cx + 0.5 * side)))
    ry2 = int(min(H, round(cy + 0.5 * side)))
    return (rx1, ry1, rx2, ry2)


def _warmup_to_tier25(
    frames: List[np.ndarray],
    bg_frame: np.ndarray,
    W: int,
    H: int,
) -> Tuple[FireCCTV4LayerPipeline, int, List[float]]:
    m3_kwargs = dict(CONFIG_SPECS[3][2])
    pipe = _build_pipeline(W, H, bg_frame, m3_kwargs, sample_fps=2.0)
    prev_d25 = 0
    for i, fr in enumerate(frames):
        pipe.process_frame(fr)
        cur_d25 = int(pipe.adaptive_gate.stats.get("tier25_dsnt", 0))
        if cur_d25 > prev_d25 and pipe._dsnt_streak < int(pipe.adaptive_cfg.dsnt_track_max_streak):
            active = [
                t for t in pipe.layer4.tracks
                if t.state == TrackState.CONFIRMED and t.misses == 0 and t.last_det is not None
            ]
            if active:
                return pipe, i, [float(v) for v in active[0].last_det.box_xyxy]
        prev_d25 = cur_d25
    raise RuntimeError("Could not warm up M3_P8_Tier25_DSNT into active TIER-2.5 DSNT state on fire2_active.")


def _find_outside_patch_center(
    roi_crop: Tuple[int, int, int, int],
    W: int,
    H: int,
    rx: int = 38,
    ry: int = 44,
) -> Tuple[int, int]:
    rx1, ry1, rx2, ry2 = roi_crop
    margin = 16
    candidates = [
        (rx1 - rx - margin, H // 2),
        (rx2 + rx + margin, H // 2),
        (W // 2, ry1 - ry - margin),
        (W // 2, ry2 + ry + margin),
        (rx + margin, ry + margin),
        (W - rx - margin, ry + margin),
        (rx + margin, H - ry - margin),
        (W - rx - margin, H - ry - margin),
    ]
    for cx, cy in candidates:
        cx_c = int(np.clip(cx, rx + 4, W - rx - 4))
        cy_c = int(np.clip(cy, ry + 4, H - ry - 4))
        if (cx_c + rx < rx1) or (cx_c - rx > rx2) or (cy_c + ry < ry1) or (cy_c - ry > ry2):
            return cx_c, cy_c
    # Fallback corner furthest from ROI center
    rcx, rcy = 0.5 * (rx1 + rx2), 0.5 * (ry1 + ry2)
    corners = [(rx + 4, ry + 4), (W - rx - 4, ry + 4), (rx + 4, H - ry - 4), (W - rx - 4, H - ry - 4)]
    return max(corners, key=lambda p: (p[0] - rcx) ** 2 + (p[1] - rcy) ** 2)


def run_exp_b_safety_tests(
    fire2_frames: List[np.ndarray],
    fire2_bg: np.ndarray,
    W: int,
    H: int,
) -> Dict:
    print("\n=== Exp B: Mandatory Safety Stress Tests (M3_P8_Tier25_DSNT on fire2_active) ===", flush=True)

    # 1) Fire-Extinguish Latency
    pipe_ext, idx_ext, box_ext = _warmup_to_tier25(fire2_frames, fire2_bg, W, H)
    st_before = dict(pipe_ext.adaptive_gate.stats)
    streak_before_ext = int(pipe_ext._dsnt_streak)
    outs_ext = pipe_ext.process_frame(fire2_bg)
    st_after = dict(pipe_ext.adaptive_gate.stats)
    d25_delta_ext = int(st_after["tier25_dsnt"] - st_before["tier25_dsnt"])
    t2_delta_ext = int(st_after["tier2_highres"] - st_before["tier2_highres"])
    roi_delta_ext = int(st_after["tier2_track_roi"] - st_before["tier2_track_roi"])
    alerts_ext = sum(1 for o in outs_ext if o.alert and o.detection is not None)
    ext_pass = (d25_delta_ext == 0) and (pipe_ext._dsnt_streak == 0)
    ext_res = {
        "warmup_frame_idx": idx_ext,
        "streak_before_inject": streak_before_ext,
        "active_box_before": [round(v, 1) for v in box_ext],
        "ghost_tier25_frames": d25_delta_ext,
        "tier2_track_roi_delta": roi_delta_ext,
        "tier2_highres_delta": t2_delta_ext,
        "alerts_on_clean_bg": alerts_ext,
        "streak_after_inject": int(pipe_ext._dsnt_streak),
        "extinguish_latency_frames": 0 if d25_delta_ext == 0 else -1,
        "passed": bool(ext_pass),
    }
    print(
        f"  [Extinguish Guard] warmup_f={idx_ext} streak={streak_before_ext}->{ext_res['streak_after_inject']} | "
        f"ghost_T2.5={d25_delta_ext} T2_ROI_d={roi_delta_ext} T2_Full_d={t2_delta_ext} "
        f"alerts={alerts_ext} -> {'PASS' if ext_pass else 'FAIL'}",
        flush=True,
    )

    # 2) Sudden Secondary Fire Outside 2.4x ROI
    pipe_sec, idx_sec, box_sec = _warmup_to_tier25(fire2_frames, fire2_bg, W, H)
    next_idx = min(idx_sec + 1, len(fire2_frames) - 1)
    sec_frame = fire2_frames[next_idx].copy()
    roi_crop = _compute_24x_roi_crop(box_sec, W, H)
    pcx, pcy = _find_outside_patch_center(roi_crop, W, H, rx=38, ry=44)
    # Paint a bright warm orange-yellow secondary fire ellipse outside the 2.4x ROI
    cv2.ellipse(sec_frame, (pcx, pcy), (38, 44), 0, 0, 360, (15, 165, 255), -1)
    cv2.ellipse(sec_frame, (pcx, pcy), (20, 26), 0, 0, 360, (120, 235, 255), -1)

    st_before2 = dict(pipe_sec.adaptive_gate.stats)
    streak_before_sec = int(pipe_sec._dsnt_streak)
    outs_sec = pipe_sec.process_frame(sec_frame)
    st_after2 = dict(pipe_sec.adaptive_gate.stats)
    d25_delta_sec = int(st_after2["tier25_dsnt"] - st_before2["tier25_dsnt"])
    roi_delta_sec = int(st_after2["tier2_track_roi"] - st_before2["tier2_track_roi"])
    t2_delta_sec = int(st_after2["tier2_highres"] - st_before2["tier2_highres"])
    fallback_ok = (d25_delta_sec == 0) and (roi_delta_sec == 0) and (t2_delta_sec >= 1)
    sec_res = {
        "warmup_frame_idx": idx_sec,
        "injected_frame_idx": next_idx,
        "streak_before_inject": streak_before_sec,
        "active_box_before": [round(v, 1) for v in box_sec],
        "roi_24x_crop": list(roi_crop),
        "injected_patch_center": [pcx, pcy],
        "tier25_delta": d25_delta_sec,
        "tier2_track_roi_delta": roi_delta_sec,
        "tier2_highres_delta": t2_delta_sec,
        "streak_after_inject": int(pipe_sec._dsnt_streak),
        "fallback_latency_frames": 0 if fallback_ok else -1,
        "alerts_on_injected_frame": sum(1 for o in outs_sec if o.alert and o.detection is not None),
        "passed": bool(fallback_ok),
    }
    print(
        f"  [Secondary Fire  ] warmup_f={idx_sec} patch=({pcx},{pcy}) outside ROI={list(roi_crop)} | "
        f"D25_d={d25_delta_sec} ROI_d={roi_delta_sec} T2_Full_d={t2_delta_sec} "
        f"latency={sec_res['fallback_latency_frames']}f -> {'PASS' if fallback_ok else 'FAIL'}",
        flush=True,
    )

    return {
        "fire_extinguish_latency": ext_res,
        "secondary_fire_outside_roi": sec_res,
    }


def generate_figure(payload: Dict, out_png: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
    })

    exp_a = payload["exp_a_tracking_roi"]
    exp_b = payload["exp_b_safety_tests"]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.0, 1.25]})
    fig.patch.set_facecolor("white")

    # Panel (A): CPU FPS & Speedup across fire2, fire4, nofire2
    ax = axes[0]
    clip_keys = [("fire2_active", "fire2\n(100f)"), ("fire4_active", "fire4\n(71f)"), ("nofire2_idle", "nofire2\n(60f)")]
    cfg_colors = ["#64748B", "#F59E0B", "#3B82F6", "#10B981"]
    x = np.arange(len(clip_keys))
    w = 0.19
    max_fps = 0.0
    for j, (cfg_key, short_lbl, _) in enumerate(CONFIG_SPECS):
        fps_vals = [exp_a[ck]["configs"][cfg_key]["fps"] for ck, _ in clip_keys]
        spd_vals = [exp_a[ck]["configs"][cfg_key]["speedup_x"] for ck, _ in clip_keys]
        max_fps = max(max_fps, max(fps_vals))
        bars = ax.bar(x + (j - 1.5) * w, fps_vals, width=w, color=cfg_colors[j], edgecolor="white", linewidth=0.6, label=short_lbl)
        for bar, fv, sv in zip(bars, fps_vals, spd_vals):
            txt = f"{fv:.1f}" if j == 0 else f"{fv:.1f}\n({sv:.2f}x)"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                fv + max_fps * 0.018,
                txt,
                ha="center",
                va="bottom",
                fontsize=5.8,
                fontweight="bold" if j == 3 else "normal",
                color="#0F172A",
            )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in clip_keys])
    ax.set_ylabel("Throughput (CPU FPS)")
    ax.set_ylim(0, max_fps * 1.36)
    ax.set_title("(A) CPU Throughput & Speedup vs M0")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=7.2, frameon=False, ncol=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (B): Tier Breakdown % on fire2 & fire4
    ax = axes[1]
    tier_defs = [
        ("T0", "T0 Skip", "#CBD5E1"),
        ("T1", "T1 384px", "#93C5FD"),
        ("D25", "T2.5 DSNT", "#10B981"),
        ("ROI", "T2 ROI", "#F59E0B"),
        ("T2", "T2 Full768", "#EF4444"),
    ]
    bar_labels = []
    bar_data = []
    for ck, cname in [("fire2_active", "fire2"), ("fire4_active", "fire4")]:
        for cfg_key, short_lbl, _ in CONFIG_SPECS:
            tag = short_lbl.split(":")[0]
            bar_labels.append(f"{cname} {tag}")
            bar_data.append(exp_a[ck]["configs"][cfg_key]["tier_pct"])
    y = np.arange(len(bar_labels))
    left = np.zeros(len(bar_labels))
    for tkey, tlbl, tcol in tier_defs:
        vals = np.array([d.get(tkey, 0.0) for d in bar_data], dtype=np.float64)
        ax.barh(y, vals, left=left, height=0.68, color=tcol, edgecolor="white", linewidth=0.5, label=tlbl)
        for yi, v, l0 in zip(y, vals, left):
            if v >= 9.0:
                ax.text(l0 + v / 2.0, yi, f"{v:.0f}%", ha="center", va="center", fontsize=6.5, color="#0F172A", fontweight="bold")
        left += vals
    ax.axhline(3.5, color="#334155", linestyle="-", linewidth=0.9, alpha=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(bar_labels, fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 100.5)
    ax.set_xlabel("Share of Frames (%)")
    ax.set_title("(B) Compute Tier Breakdown (fire2 & fire4)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=7.0, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (C): Fidelity & Safety Summary Table
    ax = axes[2]
    ax.axis("off")
    ax.set_title("(C) Fidelity, Unit Latency & Safety Summary", pad=10)

    def _fmt(v, suffix="", dec=2):
        if v is None:
            return "—"
        return f"{v:.{dec}f}{suffix}"

    rows = []
    for ck, cname in [("fire2_active", "fire2"), ("fire4_active", "fire4")]:
        n_f = exp_a[ck]["n_frames"]
        for cfg_key, short_lbl, _ in CONFIG_SPECS[1:]:  # M1, M2, M3
            c = exp_a[ck]["configs"][cfg_key]
            al_pct = 100.0 * c["alert_frames"] / max(1, n_f)
            rows.append([
                f"{cname} {short_lbl.split(':')[0]}",
                f"{al_pct:.0f}% ({c['alert_frames']})",
                _fmt(c["mean_iou_on_both_alert"], "", 3),
                _fmt(c["median_kpt_dist_px"], " px", 1),
                f"{c['speedup_x']:.2f}x",
            ])

    tbl = ax.table(
        cellText=rows,
        colLabels=["Clip / Cfg", "Alerts", "IoU vs M0", "Kpt Med", "Spd"],
        cellLoc="center",
        loc="upper center",
        bbox=[0.0, 0.36, 1.0, 0.62],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.2)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        if r == 0:
            cell.set_facecolor("#1E293B")
            cell.set_text_props(color="white", fontweight="bold")
        elif r in (3, 6):
            cell.set_facecolor("#ECFDF5")
            cell.set_text_props(color="#065F46", fontweight="bold")
        else:
            cell.set_facecolor("#F8FAFC" if r % 2 == 1 else "white")

    ul = exp_a["unit_latencies"]
    ext = exp_b["fire_extinguish_latency"]
    sec = exp_b["secondary_fire_outside_roi"]
    nf_m0 = exp_a["nofire2_idle"]["configs"]["M0_A2v2_Full768"]["alert_frames"]
    nf_m3 = exp_a["nofire2_idle"]["configs"]["M3_P8_Tier25_DSNT"]["alert_frames"]

    summary_lines = [
        f"Unit Latency (CPU median):  768 M3 = {ul['unit_ms_768']:.1f} ms  |  384 M3 = {ul['unit_ms_384']:.1f} ms  |  DSNT = {ul['unit_ms_dsnt_pw_64x64']:.2f} ms",
        f"Safety 1 — Extinguish Guard:  ghost T2.5 = {ext['ghost_tier25_frames']}f  (latency = {ext['extinguish_latency_frames']}f)  [{'PASS' if ext['passed'] else 'FAIL'}]",
        f"Safety 2 — 2nd Fire Outside ROI:  T2-Full delta = {sec['tier2_highres_delta']}  (latency = {sec['fallback_latency_frames']}f)  [{'PASS' if sec['passed'] else 'FAIL'}]",
        f"Idle False Alarms (nofire2, 60f):  M0 = {nf_m0}  |  M3 = {nf_m3}",
    ]
    box_color = "#F0FDF4" if (ext["passed"] and sec["passed"]) else "#FEF2F2"
    edge_color = "#16A34A" if (ext["passed"] and sec["passed"]) else "#DC2626"
    ax.text(
        0.5,
        0.14,
        "\n".join(summary_lines),
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=6.9,
        color="#0F172A",
        linespacing=1.55,
        bbox=dict(boxstyle="round,pad=0.55", facecolor=box_color, edgecolor=edge_color, linewidth=1.0),
    )

    fig.suptitle(
        "P8 Runtime Benchmark: Tier-2 Track-ROI Fixes & Tier-2.5 DSNT Inter-Frame Tracking (CPU, 4 Threads)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0.0, 0.05, 1.0, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t_start = time.perf_counter()
    exp_a, fire2_frames, fire2_bg, W, H = run_exp_a_head_to_head()
    exp_b = run_exp_b_safety_tests(fire2_frames, fire2_bg, W, H)
    payload = {
        "exp_a_tracking_roi": exp_a,
        "exp_b_safety_tests": exp_b,
        "total_benchmark_s": round(time.perf_counter() - t_start, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    generate_figure(payload, OUT_PNG)
    print(f"\nSaved JSON: {OUT_JSON}", flush=True)
    print(f"Saved PNG : {OUT_PNG}", flush=True)
    print(f"Total runtime: {payload['total_benchmark_s']} s", flush=True)


if __name__ == "__main__":
    main()

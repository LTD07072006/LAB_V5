"""
Priority-9 Benchmark: Full 12-Video Real CCTV Recall vs Smoke-FP Evaluation (B0–B3)
===================================================================================
Evaluates P9 Phase 1 (ByteTrack-style Dual-Threshold M-of-N Confirmation + IR-Safe
Flame-Core Smoke Veto + Stage-2 Context ROI Verifier) across all 12 real CCTV videos
(5 fire + 7 non-fire/smoke, 1.0 FPS, max 120 s/clip):

  Strategy (exact, deterministic, apples-to-apples):
    1. Run Layer 1 (`v6_soup_a50_M3_StemAndHeadFP32.onnx`, A2v2 384->768) +
       `StaticBackgroundForegroundGate` (matching `paper_static_bg_fg_gate.json`)
       ONCE per video at `conf_thr = 0.20`, caching per-frame `l1_ms`, `t_sec`,
       post-FG `Layer1Detection` list, and `frame_bgr` ONLY for frames with `len(dets) > 0`.
    2. Deterministically replay 4 paired configs with real `Stage2ContextROIVerifier`
       and real `Layer4TemporalEngine`:
         - B0_Baseline   : conf >= 0.50, dual=False, Stage2=None,         smoke_veto=False
         - B1_DualThresh : conf >= 0.22, dual=True,  Stage2=None,         smoke_veto=False
         - B2_SmokeVeto  : conf >= 0.50, dual=False, Stage2(soft_rescue), smoke_veto=True
         - B3_P9_Full    : conf >= 0.22, dual=True,  Stage2(soft_rescue), smoke_veto=True
    3. Run an end-to-end LIVE check via `FireCCTV4LayerPipeline.process_frame()` on
       `fire1.mp4` and `newsmoke1.mp4` confirming live parity with `B3_P9_Full`.

Outputs:
  - experiments/cv_book_2d/output/paper_priority9_recall_smoke.json
  - experiments/cv_book_2d/output/paper_priority9_recall_smoke.png (300-DPI 3-panel)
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
sys.path.insert(0, str(ROOT / "experiments" / "cv_book_2d"))
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))

from benchmark_static_bg_fg_gate import (
    FIRE_VIDEOS,
    NONFIRE_VIDEOS,
    SOUP_A50,
    VIDEO_ROOT,
    extract_real_video_bg,
)
from cctv_4layer_pipeline import (
    AdaptiveLayer1Config,
    CameraCalibrationProfile,
    FireCCTV4LayerPipeline,
)
from stage2_roi_verifier import (
    DEFAULT_STAGE2_VERIFIER_ONNX,
    Stage2ContextROIVerifier,
    Stage2VerifierConfig,
)
from static_bg_foreground_gate import StaticBackgroundForegroundGate
from temporal_layer4 import Layer1Detection, Layer4Config, Layer4TemporalEngine

SOUP_384 = ROOT / "experiments/cv_book_2d/output/mixed_int8_models/v6_soup_a50_384_M3_StemAndHeadFP32.onnx"
OUT_JSON = ROOT / "experiments/cv_book_2d/output/paper_priority9_recall_smoke.json"
OUT_PNG = ROOT / "experiments/cv_book_2d/output/paper_priority9_recall_smoke.png"

SAMPLE_FPS = 1.0
MAX_SEC = 120.0
CACHE_CONF_THR = 0.20

CONFIG_ORDER = ["B0_Baseline", "B1_DualThresh", "B2_SmokeVeto", "B3_P9_Full"]
CONFIG_LABELS = {
    "B0_Baseline": "B0\nBaseline",
    "B1_DualThresh": "B1\nDualThresh",
    "B2_SmokeVeto": "B2\nSmokeVeto",
    "B3_P9_Full": "B3\nP9 Full",
}


def make_stage2_cfg() -> Stage2VerifierConfig:
    return Stage2VerifierConfig(
        mode="soft_rescue",
        high_conf_thr=0.50,
        high_conf_ver_floor=0.25,
        ver_thr=0.425,
    )


def make_l4_cfg(enable_dual: bool, enable_smoke_veto: bool) -> Layer4Config:
    return Layer4Config(
        min_hits=2,
        provisional_conf=0.75,
        enable_static_filter=True,
        fps=SAMPLE_FPS,
        enable_horizon_ceiling_filter=False,
        enable_dual_threshold=enable_dual,
        dual_high_conf=0.50,
        dual_low_conf=0.22,
        confirm_window=4,
        candidate_max_miss=2,
        enable_smoke_core_veto=enable_smoke_veto,
    )


CONFIG_SPECS: Dict[str, Dict] = {
    "B0_Baseline": dict(
        min_conf=0.50,
        enable_dual=False,
        use_verifier=False,
        enable_smoke_veto=False,
    ),
    "B1_DualThresh": dict(
        min_conf=0.22,
        enable_dual=True,
        use_verifier=False,
        enable_smoke_veto=False,
    ),
    "B2_SmokeVeto": dict(
        min_conf=0.50,
        enable_dual=False,
        use_verifier=True,
        enable_smoke_veto=True,
    ),
    "B3_P9_Full": dict(
        min_conf=0.22,
        enable_dual=True,
        use_verifier=True,
        enable_smoke_veto=True,
    ),
}


def _clone_det(d: Layer1Detection) -> Layer1Detection:
    return Layer1Detection(
        box_xyxy=list(d.box_xyxy),
        conf=float(d.conf),
        kx=float(d.kx),
        ky=float(d.ky),
        kpt_vis=float(d.kpt_vis),
        cov_2d_px=None if d.cov_2d_px is None else d.cov_2d_px.copy(),
    )


def _warmup_models(pipe: FireCCTV4LayerPipeline, verifier: Stage2ContextROIVerifier) -> None:
    dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
    _ = pipe.detect_layer1(dummy, conf_thr=CACHE_CONF_THR)
    if pipe.fast_sess is not None:
        _ = pipe._run_session(pipe.fast_sess, pipe.fast_input_name, pipe.fast_imgsz, dummy, 0.15)
    _ = verifier.score_roi(dummy, [500, 300, 620, 420])
    verifier.reset_stats()
    if pipe.adaptive_gate is not None:
        pipe.adaptive_gate.reset()


def cache_video_layer1(
    pipe: FireCCTV4LayerPipeline,
    vname: str,
    is_fire: bool,
) -> Dict:
    vpath = VIDEO_ROOT / vname
    if not vpath.exists():
        raise FileNotFoundError(f"Video not found: {vpath}")

    bg_bgr = extract_real_video_bg(vpath, is_fire=is_fire)
    fg_gate = StaticBackgroundForegroundGate(bg_bgr)
    if pipe.adaptive_gate is not None:
        pipe.adaptive_gate.reset()

    cap = cv2.VideoCapture(str(vpath))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    n_tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, int(round(fps / SAMPLE_FPS)))
    max_f = min(n_tot, int(MAX_SEC * fps))

    records: List[Dict] = []
    frames_with_dets: Dict[int, np.ndarray] = {}
    fidx = 0
    seq_idx = 0
    raw_pre_fg_frames = 0
    raw_post_fg_frames = 0
    total_l1_ms = 0.0

    while fidx < max_f:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        t_sec = round(fidx / fps, 3)

        t0 = time.perf_counter()
        dets = pipe.detect_layer1_adaptive(fr, has_active_track=False, conf_thr=CACHE_CONF_THR)
        pre_n = len(dets)
        if pre_n > 0:
            raw_pre_fg_frames += 1
            dets, _ = fg_gate.filter_detections(fr, dets)
        l1_ms = (time.perf_counter() - t0) * 1000.0
        total_l1_ms += l1_ms

        if dets:
            raw_post_fg_frames += 1
            frames_with_dets[seq_idx] = fr.copy()

        records.append(
            {
                "seq_idx": seq_idx,
                "frame_idx": fidx,
                "t_sec": t_sec,
                "l1_ms": l1_ms,
                "pre_fg_count": pre_n,
                "dets": dets,
            }
        )
        seq_idx += 1
        fidx += step

    cap.release()
    tier_stats = dict(pipe.adaptive_gate.stats) if pipe.adaptive_gate is not None else {}
    return {
        "video": vname,
        "is_fire": is_fire,
        "resolution": f"{width}x{height}",
        "fps_src": round(fps, 3),
        "total_frames_src": n_tot,
        "frames_eval": seq_idx,
        "raw_pre_fg_frames": raw_pre_fg_frames,
        "raw_post_fg_frames": raw_post_fg_frames,
        "total_l1_ms": total_l1_ms,
        "fg_stats": dict(fg_gate.stats),
        "tier_stats": tier_stats,
        "records": records,
        "frames_with_dets": frames_with_dets,
    }


def replay_config(
    cfg_name: str,
    spec: Dict,
    cached_videos: List[Dict],
    verifier: Stage2ContextROIVerifier,
) -> Dict:
    l4_cfg = make_l4_cfg(spec["enable_dual"], spec["enable_smoke_veto"])
    min_conf = float(spec["min_conf"])
    use_ver = bool(spec["use_verifier"])

    clip_rows: List[Dict] = []
    tot_ms = 0.0
    tot_frames = 0
    tot_ver_calls = 0
    tot_ver_rejected = 0
    tot_smoke_vetoed = 0

    for cvid in cached_videos:
        eng = Layer4TemporalEngine(cfg=l4_cfg)
        verifier.reset_stats()
        frames_map: Dict[int, np.ndarray] = cvid["frames_with_dets"]

        raw_pos_frames = 0
        post_ver_pos_frames = 0
        l4_alerts = 0
        episodes = 0
        in_ep = False
        first_alert_sec: Optional[float] = None
        clip_ms = 0.0

        for rec in cvid["records"]:
            sidx = rec["seq_idx"]
            t_sec = rec["t_sec"]
            fr_bgr = frames_map.get(sidx)

            dlist = [_clone_det(d) for d in rec["dets"] if d.conf >= min_conf]
            if dlist:
                raw_pos_frames += 1

            t0 = time.perf_counter()
            if use_ver and dlist and fr_bgr is not None:
                dlist, _ = verifier.filter_detections(fr_bgr, dlist)
            if dlist:
                post_ver_pos_frames += 1
            outs = eng.step(dlist, frame_bgr=fr_bgr)
            post_ms = (time.perf_counter() - t0) * 1000.0
            clip_ms += rec["l1_ms"] + post_ms

            alert = any(o.alert for o in outs)
            if alert:
                l4_alerts += 1
                if first_alert_sec is None:
                    first_alert_sec = t_sec
                if not in_ep:
                    episodes += 1
                    in_ep = True
            else:
                in_ep = False

        n_eval = cvid["frames_eval"]
        v_calls = verifier.stats["checked"] if use_ver else 0
        v_rej = verifier.stats["rejected"] if use_ver else 0
        s_veto = eng.smoke_core_vetoed_total

        tot_ms += clip_ms
        tot_frames += n_eval
        tot_ver_calls += v_calls
        tot_ver_rejected += v_rej
        tot_smoke_vetoed += s_veto

        clip_rows.append(
            {
                "video": cvid["video"],
                "is_fire": cvid["is_fire"],
                "frames": n_eval,
                "raw_l1_pos_frames": raw_pos_frames,
                "post_ver_pos_frames": post_ver_pos_frames,
                "l4_confirmed_alerts": l4_alerts,
                "l4_episodes": episodes,
                "detected": l4_alerts > 0,
                "first_alert_sec": first_alert_sec,
                "verifier_calls": v_calls,
                "verifier_rejected": v_rej,
                "smoke_core_vetoed": s_veto,
                "avg_ms_per_frame": round(clip_ms / max(1, n_eval), 2),
            }
        )

    fire_rows = [r for r in clip_rows if r["is_fire"]]
    nf_rows = [r for r in clip_rows if not r["is_fire"]]
    hits = sum(1 for r in fire_rows if r["detected"])
    nf_frames = sum(r["frames"] for r in nf_rows)
    nf_fp_frames = sum(r["l4_confirmed_alerts"] for r in nf_rows)
    nf_episodes = sum(r["l4_episodes"] for r in nf_rows)
    avg_ms = tot_ms / max(1, tot_frames)
    eff_fps = 1000.0 / max(1e-6, avg_ms)

    return {
        "config": cfg_name,
        "params": dict(spec),
        "event_recall_pct": round(hits / max(1, len(fire_rows)) * 100.0, 1),
        "event_hits": f"{hits}/{len(fire_rows)}",
        "l4_confirmed_fpr_pct": round(nf_fp_frames / max(1, nf_frames) * 100.0, 2),
        "l4_confirmed_fp_frames": f"{nf_fp_frames}/{nf_frames}",
        "l4_confirmed_fp_count": nf_fp_frames,
        "nonfire_total_frames": nf_frames,
        "l4_false_alarm_episodes": nf_episodes,
        "avg_ms_per_frame": round(avg_ms, 2),
        "effective_cpu_fps": round(eff_fps, 2),
        "verifier_calls": tot_ver_calls,
        "verifier_rejected": tot_ver_rejected,
        "smoke_core_vetoed": tot_smoke_vetoed,
        "first_alert_sec_by_fire": {r["video"]: r["first_alert_sec"] for r in fire_rows},
        "nonfire_fp_by_clip": {
            r["video"]: {
                "fp_frames": r["l4_confirmed_alerts"],
                "episodes": r["l4_episodes"],
                "verifier_calls": r["verifier_calls"],
                "verifier_rejected": r["verifier_rejected"],
                "smoke_core_vetoed": r["smoke_core_vetoed"],
            }
            for r in nf_rows
        },
        "clips": clip_rows,
    }


def run_live_parity_check(videos: List[Tuple[str, bool]]) -> Dict:
    """End-to-end live check via FireCCTV4LayerPipeline.process_frame() matching B3_P9_Full."""
    cam = CameraCalibrationProfile.from_fov(1280, 720, 70.0, 2.8, 20.0)
    results = {}
    for vname, is_fire in videos:
        vpath = VIDEO_ROOT / vname
        bg_bgr = extract_real_video_bg(vpath, is_fire=is_fire)
        fg_gate = StaticBackgroundForegroundGate(bg_bgr)
        verifier = Stage2ContextROIVerifier(DEFAULT_STAGE2_VERIFIER_ONNX, cfg=make_stage2_cfg())
        pipe = FireCCTV4LayerPipeline(
            onnx_path=SOUP_A50,
            camera=cam,
            lifting_weights=None,
            conf_thr=0.50,  # Intentionally 0.50: process_frame() must lower to dual_low_conf=0.22!
            num_threads=4,
            fast_onnx_path=SOUP_384,
            fast_imgsz=384,
            adaptive_cfg=AdaptiveLayer1Config(enabled=True),
            foreground_gate=fg_gate,
            roi_verifier=verifier,
            layer4_cfg=make_l4_cfg(enable_dual=True, enable_smoke_veto=True),
        )
        # Warmup
        _warmup_models(pipe, verifier)
        pipe.layer4.reset()

        cap = cv2.VideoCapture(str(vpath))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        n_tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, int(round(fps / SAMPLE_FPS)))
        max_f = min(n_tot, int(MAX_SEC * fps))

        fidx = 0
        n_eval = 0
        l4_alerts = 0
        episodes = 0
        in_ep = False
        first_alert_sec: Optional[float] = None
        tot_ms = 0.0

        while fidx < max_f:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            t_sec = round(fidx / fps, 3)
            t0 = time.perf_counter()
            outs = pipe.process_frame(fr)
            tot_ms += (time.perf_counter() - t0) * 1000.0
            n_eval += 1
            alert = any(o.alert for o in outs)
            if alert:
                l4_alerts += 1
                if first_alert_sec is None:
                    first_alert_sec = t_sec
                if not in_ep:
                    episodes += 1
                    in_ep = True
            else:
                in_ep = False
            fidx += step
        cap.release()

        results[vname] = {
            "is_fire": is_fire,
            "frames": n_eval,
            "detected": l4_alerts > 0,
            "first_alert_sec": first_alert_sec,
            "l4_confirmed_alerts": l4_alerts,
            "l4_episodes": episodes,
            "verifier_calls": verifier.stats["checked"],
            "verifier_rejected": verifier.stats["rejected"],
            "smoke_core_vetoed": pipe.layer4.smoke_core_vetoed_total,
            "avg_ms_per_frame": round(tot_ms / max(1, n_eval), 2),
            "tier_stats": dict(pipe.adaptive_gate.stats) if pipe.adaptive_gate is not None else {},
            "fg_stats": dict(fg_gate.stats),
        }
    return results


def plot_summary(configs_out: Dict[str, Dict], out_png: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "figure.facecolor": "white",
            "axes.facecolor": "#fafafa",
            "axes.grid": True,
            "grid.alpha": 0.35,
            "grid.linestyle": "--",
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    fig.subplots_adjust(left=0.055, right=0.96, top=0.80, bottom=0.19, wspace=0.30)

    # ---- Panel (A): Event Recall (%) vs False Alarm Episodes (B0 -> B3) ----
    ax1 = axes[0]
    x = np.arange(len(CONFIG_ORDER))
    recalls = [configs_out[k]["event_recall_pct"] for k in CONFIG_ORDER]
    eps = [configs_out[k]["l4_false_alarm_episodes"] for k in CONFIG_ORDER]
    w = 0.36

    b_rec = ax1.bar(x - w / 2, recalls, width=w, color="#2563eb", edgecolor="#1e3a8a", linewidth=0.8, label="Event Recall (%)")
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Event Recall (%)", color="#1e3a8a")
    ax1.tick_params(axis="y", labelcolor="#1e3a8a")
    ax1.set_xticks(x)
    ax1.set_xticklabels([CONFIG_LABELS[k] for k in CONFIG_ORDER], fontsize=8.5)
    ax1.set_title("(A) Event Recall vs False Alarm Episodes\n(12 Real CCTV Videos)")
    ax1.grid(axis="x", visible=False)

    ax1r = ax1.twinx()
    ax1r.grid(False)
    max_ep = max(max(eps), 3)
    b_ep = ax1r.bar(x + w / 2, eps, width=w, color="#dc2626", alpha=0.88, edgecolor="#7f1d1d", linewidth=0.8, label="FP Episodes (count)")
    ax1r.set_ylim(0, max_ep + 1.8)
    ax1r.set_ylabel("False Alarm Episodes", color="#7f1d1d")
    ax1r.tick_params(axis="y", labelcolor="#7f1d1d")

    for rect, val in zip(b_rec, recalls):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 2.2, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1e3a8a")
    for rect, val in zip(b_ep, eps):
        ax1r.text(rect.get_x() + rect.get_width() / 2, val + 0.12, f"{int(val)}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#7f1d1d")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92)

    # ---- Panel (B): Per-clip First Alert Delay (s) on 5 Fire Clips (B0 vs B3) ----
    ax2 = axes[1]
    fire_names = list(FIRE_VIDEOS)
    short_fire = [v.replace(".mp4", "").replace(" and ", "\n& ") for v in fire_names]
    b0_fa = configs_out["B0_Baseline"]["first_alert_sec_by_fire"]
    b3_fa = configs_out["B3_P9_Full"]["first_alert_sec_by_fire"]
    valid_secs = [v for v in list(b0_fa.values()) + list(b3_fa.values()) if v is not None]
    y_max = max(valid_secs) * 1.25 if valid_secs else 30.0
    miss_h = y_max * 0.90

    xf = np.arange(len(fire_names))
    wf = 0.36
    b0_vals = [b0_fa[v] if b0_fa[v] is not None else miss_h for v in fire_names]
    b3_vals = [b3_fa[v] if b3_fa[v] is not None else miss_h for v in fire_names]
    b0_colors = ["#64748b" if b0_fa[v] is not None else "#cbd5e1" for v in fire_names]
    b3_colors = ["#16a34a" if b3_fa[v] is not None else "#fca5a5" for v in fire_names]

    bars0 = ax2.bar(xf - wf / 2, b0_vals, width=wf, color=b0_colors, edgecolor="#334155", linewidth=0.8, label="B0 Baseline")
    bars3 = ax2.bar(xf + wf / 2, b3_vals, width=wf, color=b3_colors, edgecolor="#14532d", linewidth=0.8, label="B3 P9 Full")
    for rect, v in zip(bars0, fire_names):
        val = b0_fa[v]
        lbl = f"{val:.0f}s" if val is not None else "MISS"
        clr = "#334155" if val is not None else "#b91c1c"
        x_txt = rect.get_x() + rect.get_width() / 2 - (0.04 if val is None else 0.0)
        ax2.text(x_txt, rect.get_height() + y_max * 0.02, lbl, ha="center", va="bottom", fontsize=7.0 if val is None else 7.5, fontweight="bold", color=clr)
    for rect, v in zip(bars3, fire_names):
        val = b3_fa[v]
        lbl = f"{val:.0f}s" if val is not None else "MISS"
        clr = "#14532d" if val is not None else "#b91c1c"
        x_txt = rect.get_x() + rect.get_width() / 2 + (0.04 if val is None else 0.0)
        ax2.text(x_txt, rect.get_height() + y_max * 0.02, lbl, ha="center", va="bottom", fontsize=7.0 if val is None else 7.5, fontweight="bold", color=clr)

    ax2.set_ylim(0, y_max * 1.12)
    ax2.set_xticks(xf)
    ax2.set_xticklabels(short_fire, fontsize=8.2)
    ax2.set_ylabel("First Confirmed Alert Time (s) — lower is faster")
    ax2.set_title("(B) Fire Clips: First Alert Delay\n(B0 Baseline vs B3 P9 Full)")
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92)

    # ---- Panel (C): Confirmed FP Frames per Non-Fire Clip (B0 vs B3) ----
    ax3 = axes[2]
    nf_names = list(NONFIRE_VIDEOS)
    short_nf = [v.replace(".mp4", "").replace("newsmoke", "new\nsmoke") for v in nf_names]
    b0_nf = configs_out["B0_Baseline"]["nonfire_fp_by_clip"]
    b3_nf = configs_out["B3_P9_Full"]["nonfire_fp_by_clip"]
    fp0 = [b0_nf[v]["fp_frames"] for v in nf_names]
    fp3 = [b3_nf[v]["fp_frames"] for v in nf_names]
    max_fp = max(max(fp0), max(fp3), 2)

    xn = np.arange(len(nf_names))
    wn = 0.36
    bars_fp0 = ax3.bar(xn - wn / 2, fp0, width=wn, color="#ef4444", edgecolor="#7f1d1d", linewidth=0.8, label="B0 Baseline")
    bars_fp3 = ax3.bar(xn + wn / 2, fp3, width=wn, color="#0ea5e9", edgecolor="#0c4a6e", linewidth=0.8, label="B3 P9 Full")
    for rect, val in zip(bars_fp0, fp0):
        ax3.text(rect.get_x() + rect.get_width() / 2, val + max_fp * 0.03, f"{val}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#7f1d1d")
    for rect, val in zip(bars_fp3, fp3):
        ax3.text(rect.get_x() + rect.get_width() / 2, val + max_fp * 0.03, f"{val}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0c4a6e")

    # Subtle highlight box around newsmoke1 & newsmoke2 (indices 2, 3)
    ax3.axvspan(1.52, 3.48, color="#fef3c7", alpha=0.55, zorder=0)
    ax3.text(2.5, max_fp * 1.18, "newsmoke\nfocus", ha="center", va="top", fontsize=7.0, color="#92400e", style="italic")

    ax3.set_ylim(0, max_fp * 1.28)
    ax3.set_xticks(xn)
    ax3.set_xticklabels(short_nf, fontsize=7.8)
    ax3.set_ylabel("Confirmed False-Alarm Frames")
    ax3.set_title("(C) Non-Fire & Smoke Clips: Confirmed FP Frames\n(B0 Baseline vs B3 P9 Full)")
    ax3.grid(axis="x", visible=False)
    ax3.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(
        "P9 Real CCTV Benchmark (12 Videos, 1 FPS, max 120 s/clip): "
        "Dual-Threshold M-of-N + Stage-2 Verifier + IR-Safe Flame-Core Smoke Veto",
        fontsize=12.0,
        fontweight="bold",
        y=0.94,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 84)
    print("  PRIORITY-9 BENCHMARK: 12 Real CCTV Videos (B0-B3 Replay + Live Parity Check)")
    print("=" * 84)

    cam = CameraCalibrationProfile.from_fov(1280, 720, 70.0, 2.8, 20.0)
    pipe = FireCCTV4LayerPipeline(
        onnx_path=SOUP_A50,
        camera=cam,
        lifting_weights=None,
        conf_thr=CACHE_CONF_THR,
        num_threads=4,
        fast_onnx_path=SOUP_384,
        fast_imgsz=384,
        adaptive_cfg=AdaptiveLayer1Config(enabled=True),
    )
    verifier = Stage2ContextROIVerifier(DEFAULT_STAGE2_VERIFIER_ONNX, cfg=make_stage2_cfg())
    _warmup_models(pipe, verifier)

    clips = [(v, True) for v in FIRE_VIDEOS] + [(v, False) for v in NONFIRE_VIDEOS]
    print(f"\n[Phase 1] Caching Layer 1 (A2v2 384->768 + I_bg FG gate) ONCE @ conf>={CACHE_CONF_THR:.2f}...", flush=True)
    cached_videos: List[Dict] = []
    cache_meta: List[Dict] = []
    for vname, is_fire in clips:
        t0 = time.perf_counter()
        cvid = cache_video_layer1(pipe, vname, is_fire)
        dt = time.perf_counter() - t0
        cached_videos.append(cvid)
        cache_meta.append(
            {
                "video": vname,
                "is_fire": is_fire,
                "resolution": cvid["resolution"],
                "fps_src": cvid["fps_src"],
                "frames_eval": cvid["frames_eval"],
                "raw_pre_fg_frames": cvid["raw_pre_fg_frames"],
                "raw_post_fg_frames": cvid["raw_post_fg_frames"],
                "cached_bgr_frames": len(cvid["frames_with_dets"]),
                "avg_l1_ms": round(cvid["total_l1_ms"] / max(1, cvid["frames_eval"]), 2),
                "fg_stats": cvid["fg_stats"],
                "tier_stats": cvid["tier_stats"],
            }
        )
        tag = "FIRE" if is_fire else "NF  "
        print(
            f"  [{tag}] {vname:20s} | {cvid['frames_eval']:3d}f | preFG={cvid['raw_pre_fg_frames']:3d} postFG={cvid['raw_post_fg_frames']:3d} "
            f"| cached_bgr={len(cvid['frames_with_dets']):3d} | L1={cvid['total_l1_ms']/max(1, cvid['frames_eval']):6.1f} ms/f | wall={dt:4.1f}s",
            flush=True,
        )

    print("\n[Phase 2] Replaying 4 paired configs (B0-B3) deterministically...", flush=True)
    configs_out: Dict[str, Dict] = {}
    for cfg_name in CONFIG_ORDER:
        res = replay_config(cfg_name, CONFIG_SPECS[cfg_name], cached_videos, verifier)
        configs_out[cfg_name] = res
        print(
            f"  [{cfg_name:14s}] EvRec={res['event_recall_pct']:5.1f}% ({res['event_hits']}) | "
            f"L4_FPR={res['l4_confirmed_fpr_pct']:4.2f}% ({res['l4_confirmed_fp_frames']}, {res['l4_false_alarm_episodes']} ep) | "
            f"{res['avg_ms_per_frame']:6.2f} ms/f ({res['effective_cpu_fps']:5.2f} FPS) | "
            f"ver={res['verifier_calls']} (rej={res['verifier_rejected']}) | smoke_veto={res['smoke_core_vetoed']}",
            flush=True,
        )

    print("\n  Per-clip Fire First Alert (s) [B0 / B1 / B2 / B3]:", flush=True)
    for v in FIRE_VIDEOS:
        vals = [configs_out[k]["first_alert_sec_by_fire"][v] for k in CONFIG_ORDER]
        fmt = " / ".join(f"{x:.1f}s" if x is not None else "MISS" for x in vals)
        print(f"    {v:20s}: {fmt}", flush=True)

    print("\n  Per-clip Non-Fire Confirmed FP Frames (ep) [B0 / B1 / B2 / B3]:", flush=True)
    for v in NONFIRE_VIDEOS:
        parts = []
        for k in CONFIG_ORDER:
            d = configs_out[k]["nonfire_fp_by_clip"][v]
            parts.append(f"{d['fp_frames']}({d['episodes']})")
        print(f"    {v:20s}: " + " / ".join(parts), flush=True)

    print("\n[Phase 3] End-to-end LIVE check via FireCCTV4LayerPipeline.process_frame()...", flush=True)
    live_targets = [("fire1.mp4", True), ("newsmoke1.mp4", False)]
    live_out = run_live_parity_check(live_targets)
    parity_checks = {}
    for vname, is_fire in live_targets:
        lv = live_out[vname]
        b3_clip = next(r for r in configs_out["B3_P9_Full"]["clips"] if r["video"] == vname)
        det_match = lv["detected"] == b3_clip["detected"]
        fa_match = lv["first_alert_sec"] == b3_clip["first_alert_sec"]
        ep_match = lv["l4_episodes"] == b3_clip["l4_episodes"]
        parity_checks[vname] = {
            "detected_match": det_match,
            "first_alert_match": fa_match,
            "episodes_match": ep_match,
            "live_alerts": lv["l4_confirmed_alerts"],
            "replay_alerts": b3_clip["l4_confirmed_alerts"],
            "live_episodes": lv["l4_episodes"],
            "replay_episodes": b3_clip["l4_episodes"],
            "live_first_alert_sec": lv["first_alert_sec"],
            "replay_first_alert_sec": b3_clip["first_alert_sec"],
            "live_verifier_calls": lv["verifier_calls"],
            "replay_verifier_calls": b3_clip["verifier_calls"],
            "live_smoke_core_vetoed": lv["smoke_core_vetoed"],
            "replay_smoke_core_vetoed": b3_clip["smoke_core_vetoed"],
            "exact_alert_parity": (lv["l4_confirmed_alerts"] == b3_clip["l4_confirmed_alerts"] and ep_match and fa_match),
        }
        print(
            f"  [LIVE {vname:15s}] det={lv['detected']} (rep={b3_clip['detected']}) | "
            f"first={lv['first_alert_sec']} (rep={b3_clip['first_alert_sec']}) | "
            f"alerts={lv['l4_confirmed_alerts']} (rep={b3_clip['l4_confirmed_alerts']}) | "
            f"ep={lv['l4_episodes']} (rep={b3_clip['l4_episodes']}) | "
            f"ver={lv['verifier_calls']} smoke_veto={lv['smoke_core_vetoed']} | "
            f"{lv['avg_ms_per_frame']:.2f} ms/f",
            flush=True,
        )

    total_wall_s = round(time.perf_counter() - t_start, 2)
    payload = {
        "benchmark": "priority9_recall_smoke_12videos",
        "protocol": {
            "sample_fps": SAMPLE_FPS,
            "max_sec_per_clip": MAX_SEC,
            "cache_conf_thr": CACHE_CONF_THR,
            "model_768": str(SOUP_A50),
            "model_384": str(SOUP_384),
            "stage2_onnx": str(DEFAULT_STAGE2_VERIFIER_ONNX),
            "stage2_cfg": {
                "mode": "soft_rescue",
                "high_conf_thr": 0.50,
                "high_conf_ver_floor": 0.25,
                "ver_thr": 0.425,
            },
            "layer4_base": {
                "min_hits": 2,
                "provisional_conf": 0.75,
                "enable_static_filter": True,
                "fps": SAMPLE_FPS,
                "enable_horizon_ceiling_filter": False,
                "dual_high_conf": 0.50,
                "dual_low_conf": 0.22,
                "confirm_window": 4,
                "candidate_max_miss": 2,
            },
            "fire_videos": FIRE_VIDEOS,
            "nonfire_videos": NONFIRE_VIDEOS,
        },
        "cache_summary": cache_meta,
        "configs": configs_out,
        "live_parity_check": {
            "videos": live_out,
            "comparison_vs_b3_replay": parity_checks,
        },
        "wall_time_sec": total_wall_s,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    plot_summary(configs_out, OUT_PNG)
    print(f"\nSaved JSON : {OUT_JSON}")
    print(f"Saved PNG  : {OUT_PNG}")
    print(f"Total wall : {total_wall_s:.2f}s")


if __name__ == "__main__":
    main()

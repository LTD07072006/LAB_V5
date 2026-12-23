"""
Priority-4 Runtime Benchmark: Slow-EMA I_bg Adaptation + Tracking-by-ROI at Tier 2
=================================================================================
Evaluates:
  Exp A: Tracking-by-ROI (`enable_track_roi=True`) vs standard A2v2 (`enable_track_roi=False`)
         using V6-Soup a50 M3 (384->768) on active-fire (`fire2`, `fire4`) and idle (`nofire2`) CCTV clips.
  Exp B: 24/7 Slow-EMA Foreground Gate stress test (gradual 3.0x lighting drift exceeding 2.2x gain cap,
         anti-fire-burn-in protection, camera bump / day-night reacquisition, and CPU latency).

Saves -> experiments/cv_book_2d/output/paper_priority4_runtime.json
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
import numpy as np

ROOT = Path(r"d:\LAB\FireGrounder-V3")
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))

from cctv_4layer_pipeline import (
    AdaptiveLayer1Config,
    CameraCalibrationProfile,
    FireCCTV4LayerPipeline,
)
from static_bg_foreground_gate import ForegroundGateConfig, StaticBackgroundForegroundGate
from temporal_layer4 import Layer4Config, bbox_iou

M3_DIR = ROOT / "experiments" / "cv_book_2d" / "output" / "mixed_int8_models"
SOUP_768 = M3_DIR / "v6_soup_a50_M3_StemAndHeadFP32.onnx"
SOUP_384 = M3_DIR / "v6_soup_a50_384_M3_StemAndHeadFP32.onnx"
OUT_JSON = ROOT / "experiments" / "cv_book_2d" / "output" / "paper_priority4_runtime.json"

VIDEO_CANDIDATE_DIRS = [
    Path(r"D:\LAB\SAM_Experiment\datasets\fire-detection-from-cctv\data\video_data\train_videos"),
    Path(r"D:\LAB\SAM_Experiment\fire-detection-from-cctv\data\video_data\train_videos"),
]


def _resolve_video(name: str) -> Path:
    for d in VIDEO_CANDIDATE_DIRS:
        p = d / name
        if p.exists():
            return p
    raise FileNotFoundError(f"Video {name} not found in {VIDEO_CANDIDATE_DIRS}")


def _extract_clip_frames(
    vpath: Path,
    start_sec: float,
    end_sec: float,
    sample_fps: float = 2.0,
) -> Tuple[List[np.ndarray], np.ndarray, int, int, float]:
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {vpath}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Grab early pre-fire background frame if starting mid-video
    bg_frame = None
    if start_sec > 1.0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(10, max(0, total - 1)))
        ok_bg, fr_bg = cap.read()
        if ok_bg and fr_bg is not None:
            bg_frame = fr_bg

    step = max(1, int(round(src_fps / sample_fps)))
    start_idx = max(0, int(round(start_sec * src_fps)))
    end_idx = min(total, int(round(end_sec * src_fps)))
    frames: List[np.ndarray] = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
    idx = start_idx
    while idx < end_idx:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        if (idx - start_idx) % step == 0:
            frames.append(fr)
        idx += 1
    cap.release()
    if bg_frame is None and frames:
        bg_frame = frames[0]
    return frames, bg_frame, W, H, src_fps


def _run_clip_timed(
    frames: List[np.ndarray],
    bg_frame: np.ndarray,
    W: int,
    H: int,
    enable_track_roi: bool,
    sample_fps: float = 2.0,
) -> Dict:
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
        enable_track_roi=enable_track_roi,
        roi_fullframe_interval=8,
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
    # Warmup ONNX Runtime graphs once before timing
    pipe.detect_layer1(frames[0], conf_thr=0.50)
    if pipe.fast_sess is not None:
        pipe._run_session(pipe.fast_sess, pipe.fast_input_name, pipe.fast_imgsz, frames[0], 0.15)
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
    return {
        "n_frames": len(frames),
        "elapsed_s": round(elapsed_s, 3),
        "ms_per_frame": round(elapsed_s * 1000.0 / n, 2),
        "fps": round(n / max(elapsed_s, 1e-6), 2),
        "alert_frames": sum(1 for x in per_frame_alerts if x is not None),
        "tier0_skip": st["tier0_skip"],
        "tier1_fast_only": st["tier1_fast_only"],
        "tier2_track_roi": st.get("tier2_track_roi", 0),
        "tier2_highres": st["tier2_highres"],
        "tier_pct": {
            "T0": round(st["tier0_skip"] / n * 100.0, 1),
            "T1": round(st["tier1_fast_only"] / n * 100.0, 1),
            "ROI": round(st.get("tier2_track_roi", 0) / n * 100.0, 1),
            "T2": round(st["tier2_highres"] / n * 100.0, 1),
        },
        "_alerts": per_frame_alerts,
    }


def _measure_unit_latencies() -> Dict:
    cam = CameraCalibrationProfile.from_fov(1280, 720, 70.0, 2.8, 20.0)
    dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
    out = {}
    for key, path, sz in [("unit_ms_768", SOUP_768, 768), ("unit_ms_384", SOUP_384, 384)]:
        pipe = FireCCTV4LayerPipeline(path, cam, lifting_weights=None, imgsz=sz, conf_thr=0.50, num_threads=4)
        for _ in range(2):
            pipe.detect_layer1(dummy, conf_thr=0.50)
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            pipe.detect_layer1(dummy, conf_thr=0.50)
            ts.append((time.perf_counter() - t0) * 1000.0)
        out[key] = round(float(np.median(ts)), 2)
    print(f"  [Unit Latency] 768={out['unit_ms_768']} ms | 384={out['unit_ms_384']} ms", flush=True)
    return out


def run_exp_a_tracking_roi() -> Dict:
    print("=== Exp A: Tracking-by-ROI on Real CCTV Clips (V6-Soup a50 M3 384->768) ===", flush=True)
    unit_lat = _measure_unit_latencies()
    clips = [
        ("fire2_active", "fire2.mp4", 45.0, 95.0, 2.0),
        ("fire4_active", "fire4.mp4", 52.0, 86.0, 2.0),
        ("nofire2_idle", "nofire2.mp4", 0.0, 30.0, 2.0),
    ]
    out: Dict = {"unit_latencies": unit_lat}
    for label, fname, s_sec, e_sec, sfps in clips:
        vp = _resolve_video(fname)
        frames, bg, W, H, src_fps = _extract_clip_frames(vp, s_sec, e_sec, sample_fps=sfps)
        base = _run_clip_timed(frames, bg, W, H, enable_track_roi=False, sample_fps=sfps)
        troi = _run_clip_timed(frames, bg, W, H, enable_track_roi=True, sample_fps=sfps)

        ious, kpt_dists = [], []
        for a, b in zip(base["_alerts"], troi["_alerts"]):
            if a is not None and b is not None:
                ious.append(bbox_iou(a["box"], b["box"]))
                kpt_dists.append(float(np.hypot(a["kx"] - b["kx"], a["ky"] - b["ky"])))

        speedup = round(base["ms_per_frame"] / max(troi["ms_per_frame"], 1e-6), 3)
        base.pop("_alerts")
        troi.pop("_alerts")
        rec = {
            "video": fname,
            "resolution": [W, H],
            "window_sec": [s_sec, e_sec],
            "sample_fps": sfps,
            "n_frames": len(frames),
            "baseline_a2v2": base,
            "track_roi_a2": troi,
            "speedup_x": speedup,
            "paired_alert_frames": len(ious),
            "mean_iou_on_both_alert": round(float(np.mean(ious)), 4) if ious else None,
            "mean_kpt_dist_px": round(float(np.mean(kpt_dists)), 2) if kpt_dists else None,
            "median_kpt_dist_px": round(float(np.median(kpt_dists)), 2) if kpt_dists else None,
        }
        out[label] = rec
        print(
            f"  [{label:12s}] A2v2={base['ms_per_frame']:6.1f} ms ({base['fps']:5.2f} FPS, al={base['alert_frames']}) "
            f"-> Track-ROI={troi['ms_per_frame']:6.1f} ms ({troi['fps']:5.2f} FPS, al={troi['alert_frames']}, {speedup:.2f}x) "
            f"| ROI%={troi['tier_pct']['ROI']:.1f}% IoU={rec['mean_iou_on_both_alert']} kpt={rec['mean_kpt_dist_px']}px",
            flush=True,
        )
    return out


def run_exp_b_slow_ema() -> Dict:
    print("\n=== Exp B: 24/7 Slow-EMA Foreground Gate Stress Test ===", flush=True)
    frames_nf, bg_nf, W, H, _ = _extract_clip_frames(_resolve_video("nofire1.mp4"), 0.0, 10.0, sample_fps=2.0)
    base_bg = bg_nf.copy()

    # Build a static lamp distractor already present in I_bg (warm orange-yellow static patch, unclipped at 1.0x)
    lamp_box = [int(0.25 * W), int(0.30 * H), int(0.25 * W + 48), int(0.30 * H + 48)]
    cv2.circle(base_bg, (lamp_box[0] + 24, lamp_box[1] + 24), 18, (20, 70, 95), -1)

    # Gradual 3.0x lighting drift over 40 steps (exceeds static 2.2x gain cap)
    fg_static = StaticBackgroundForegroundGate(base_bg, cfg=ForegroundGateConfig(ema_enabled=False))
    fg_ema = StaticBackgroundForegroundGate(
        base_bg, cfg=ForegroundGateConfig(ema_enabled=True, ema_alpha=0.12, ema_update_interval=1)
    )
    fire_box = [int(0.65 * W), int(0.55 * H), int(0.65 * W + 70), int(0.55 * H + 90)]

    static_veto_end = False
    ema_veto_end = False
    latencies_ms = []
    for step_idx in range(1, 41):
        scale = 1.0 + 2.0 * (step_idx / 40.0)  # 1.0x -> 3.0x
        cur = np.clip(base_bg.astype(np.float32) * scale, 0, 255).astype(np.uint8)
        t0 = time.perf_counter()
        fg_ema.update(cur, active_boxes=[])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if step_idx == 40:
            dec_s = fg_static.evaluate_detection(cur, lamp_box, conf=0.65)
            dec_e = fg_ema.evaluate_detection(cur, lamp_box, conf=0.65)
            static_veto_end = not dec_s.keep
            ema_veto_end = not dec_e.keep

    # Fire emergence check under 3.0x illumination with active fire masking for 20 steps
    cur_fire = np.clip(base_bg.astype(np.float32) * 3.0, 0, 255).astype(np.uint8)
    cx_f, cy_f = (fire_box[0] + fire_box[2]) // 2, (fire_box[1] + fire_box[3]) // 2
    cv2.ellipse(cur_fire, (cx_f, cy_f), (26, 36), 0, 0, 360, (25, 165, 255), -1)
    for _ in range(20):
        fg_ema.update(cur_fire, active_boxes=[fire_box])
    fire_dec_after = fg_ema.evaluate_detection(cur_fire, fire_box, conf=0.80)

    # Night IR / sudden shift -> skip EMA -> calm reacquire check
    fg_reacq = StaticBackgroundForegroundGate(
        base_bg,
        cfg=ForegroundGateConfig(ema_enabled=True, ema_alpha=0.10, ema_update_interval=1, ema_reacquire_frames=5),
    )
    night_ir = cv2.cvtColor(np.roll(base_bg, shift=140, axis=1), cv2.COLOR_BGR2GRAY)
    night_ir = 255 - night_ir
    night_bgr = cv2.cvtColor(night_ir, cv2.COLOR_GRAY2BGR)
    gncc_before = fg_reacq.check_global_alignment(night_bgr)
    reacq_steps = []
    for _ in range(6):
        reacq_steps.append(fg_reacq.update(night_bgr, active_boxes=[]))
    gncc_after = fg_reacq.check_global_alignment(night_bgr)
    night_lamp_veto = not fg_reacq.evaluate_detection(night_bgr, lamp_box, conf=0.65).keep

    res = {
        "video": "nofire1.mp4",
        "resolution": [W, H],
        "drift_3x_static_vetoed_lamp": static_veto_end,
        "drift_3x_ema_vetoed_lamp": ema_veto_end,
        "fire_preserved_after_20_masked_updates": bool(fire_dec_after.keep and fire_dec_after.reason == "fg_emerged"),
        "fire_reason": fire_dec_after.reason,
        "fire_roi_ncc": fire_dec_after.roi_ncc,
        "night_gncc_before": round(gncc_before, 4),
        "night_gncc_after": round(gncc_after, 4),
        "night_reacquire_updates_seq": reacq_steps,
        "night_ema_skipped_ncc": fg_reacq.stats["ema_skipped_ncc"],
        "night_ema_reacquired": fg_reacq.stats["ema_reacquired"],
        "night_lamp_vetoed_after_reacquire": night_lamp_veto,
        "update_mean_ms": round(float(np.mean(latencies_ms)), 3),
        "update_p95_ms": round(float(np.percentile(latencies_ms, 95)), 3),
        "update_amortized_ms_at_10": round(float(np.mean(latencies_ms)) / 10.0, 3),
    }
    print(
        f"  [3.0x Drift] Static vetoed={static_veto_end} vs Slow-EMA vetoed={ema_veto_end} | "
        f"Fire preserved={res['fire_preserved_after_20_masked_updates']} (ncc={res['fire_roi_ncc']}) | "
        f"Night reacquire: gncc {res['night_gncc_before']}->{res['night_gncc_after']} (lamp veto={night_lamp_veto}) | "
        f"EMA update={res['update_mean_ms']} ms",
        flush=True,
    )
    return res


def main():
    exp_a = run_exp_a_tracking_roi()
    exp_b = run_exp_b_slow_ema()
    payload = {"exp_a_tracking_roi": exp_a, "exp_b_slow_ema": exp_b}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

"""
Layer 1 Upgrade A2 Benchmark — 3-Tier Motion-Gated & Resolution-Adaptive Cascade
================================================================================
Compares Always-On 768px M3 INT8 vs 3-Tier Adaptive Cascade:
  Tier 0 (~0.5 ms):  160x90 frame-diff motion + warm-luminous flame anomaly gate + heartbeat
  Tier 1 (~110 ms):  512x512 M3_StemAndHeadFP32 fast full-frame scanner (5.49 MB)
  Tier 2 (~280 ms):  768x768 M3_StemAndHeadFP32 high-precision verification & FlameFoot (6.47 MB)

Measures:
  1. Single-frame idle latency comparison: FP32 768 vs M3-INT8 768 vs M3-INT8 512 vs Tier-0 Gate
  2. Full 12 Unseen Real CCTV Videos (`fire-detection-from-cctv`, 1.0 FPS, 982 frames):
     - Always-On 768px vs 3-Tier A2 Adaptive Cascade for BOTH V6-12ep M3 (Low-FPR) and V6-3ep M3 (High-Recall)
     - Event Recall, Confirm Delay, L4 Confirmed FPR, Total Wall Time, Avg ms/frame, Effective FPS, Tier-0/1/2 ratios
  3. Realistic 5.0 FPS CCTV Monitoring Stream (quiet `nofire1`, active `nofire2`, ignition `fire2`):
     - Demonstrates real-world 10-25+ FPS CPU throughput on stationary CCTV!

Saves -> experiments/cv_book_2d/output/paper_layer1_adaptive_a2.json
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import cv2
import numpy as np

ROOT = Path(r"d:\LAB\FireGrounder-V3")
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))

from cctv_4layer_pipeline import AdaptiveLayer1Config, CameraCalibrationProfile, FireCCTV4LayerPipeline
from temporal_layer4 import Layer4Config

VIDEO_ROOT = Path(r"D:\LAB\SAM_Experiment\datasets\fire-detection-from-cctv\data\video_data\train_videos")
M3_DIR = ROOT / "experiments/cv_book_2d/output/mixed_int8_models"

M3_12_768 = M3_DIR / "v6_12ep_M3_StemAndHeadFP32.onnx"
M3_12_512 = M3_DIR / "v6_12ep_512_M3_StemAndHeadFP32.onnx"
M3_12_384 = M3_DIR / "v6_12ep_384_M3_StemAndHeadFP32.onnx"
M3_03_768 = M3_DIR / "v6_3ep_M3_StemAndHeadFP32.onnx"
M3_03_512 = M3_DIR / "v6_3ep_512_M3_StemAndHeadFP32.onnx"
M3_03_384 = M3_DIR / "v6_3ep_384_M3_StemAndHeadFP32.onnx"
FP32_12_768 = ROOT / "experiments/cv_book_2d/kaggle_v6_12ep_out/v6_v5init_output/v6_kd_best.onnx"

OUT_JSON = ROOT / "experiments/cv_book_2d/output/paper_layer1_adaptive_a2.json"

FIRE_VIDEOS = ["fire1.mp4", "fire2.mp4", "fire3.mp4", "fire4.mp4", "fire and smoke.mp4"]
NONFIRE_VIDEOS = ["nofire1.mp4", "nofire2.mp4", "newsmoke1.mp4", "newsmoke2.mp4", "smoke1.mp4", "smoke2.mp4", "smoke5.mp4"]


def measure_unit_latencies() -> Dict:
    cam = CameraCalibrationProfile.from_fov(1280, 720, 70.0, 2.8, 20.0)
    dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
    out = {}
    for name, path, imgsz in [
        ("v6_12ep_768_fp32", FP32_12_768, 768),
        ("v6_12ep_768_m3", M3_12_768, 768),
        ("v6_12ep_512_m3", M3_12_512, 512),
        ("v6_12ep_384_m3", M3_12_384, 384),
        ("v6_3ep_768_m3", M3_03_768, 768),
        ("v6_3ep_512_m3", M3_03_512, 512),
        ("v6_3ep_384_m3", M3_03_384, 384),
    ]:
        pipe = FireCCTV4LayerPipeline(path, cam, lifting_weights=None, imgsz=imgsz, conf_thr=0.50, num_threads=4)
        for _ in range(2):
            pipe.detect_layer1(dummy, conf_thr=0.25)
        t0 = time.perf_counter()
        for _ in range(6):
            pipe.detect_layer1(dummy, conf_thr=0.25)
        ms = round((time.perf_counter() - t0) / 6.0 * 1000.0, 1)
        out[name] = {"ms": ms, "fps": round(1000.0 / ms, 2), "size_mb": round(path.stat().st_size / 1e6, 2)}
        print(f"  [Unit Latency] {name:18s}: {ms:5.1f} ms ({out[name]['fps']:5.2f} FPS) | {out[name]['size_mb']:.2f} MB", flush=True)
    return out


def run_video_suite_timed(
    onnx_768: Path,
    fast_onnx: Optional[Path],
    fast_imgsz: int,
    adaptive_cfg: Optional[AdaptiveLayer1Config],
    tag: str,
    videos_fire: List[str],
    videos_nonfire: List[str],
    sample_fps: float = 1.0,
    max_sec_per_video: float = 120.0,
) -> Dict:
    cam = CameraCalibrationProfile.from_fov(1280, 720, 70.0, 2.8, 20.0)
    l4_cfg = Layer4Config(
        min_hits=2,
        provisional_conf=0.75,
        enable_static_filter=True,
        fps=sample_fps,
        enable_horizon_ceiling_filter=False,
    )
    pipe = FireCCTV4LayerPipeline(
        onnx_path=onnx_768,
        camera=cam,
        layer4_cfg=l4_cfg,
        fast_onnx_path=fast_onnx,
        fast_imgsz=fast_imgsz,
        adaptive_cfg=adaptive_cfg,
        imgsz=768,
        conf_thr=0.50,
        num_threads=4,
    )

    fire_res, nonfire_res = [], []
    total_frames = 0
    total_proc_sec = 0.0
    agg_stats = {"tier0_skip": 0, "tier1_fast_only": 0, "tier2_highres": 0, "tier2_roi_zoom": 0}

    def eval_clip(vname: str, is_fire: bool) -> Dict:
        nonlocal total_frames, total_proc_sec
        vpath = VIDEO_ROOT / vname
        cap = cv2.VideoCapture(str(vpath))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n_tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, int(round(fps / sample_fps)))
        max_f = min(n_tot, int(max_sec_per_video * fps))

        pipe.reset()
        n_eval = 0
        alert_frames = 0
        first_alert_s = None
        episodes = 0
        in_ep = False
        clip_proc_s = 0.0

        fidx = 0
        while fidx < max_f:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            t0 = time.perf_counter()
            outs = pipe.process_frame(fr)
            clip_proc_s += time.perf_counter() - t0
            n_eval += 1
            sec = fidx / fps
            has_alert = any(o.alert for o in outs)
            if has_alert:
                alert_frames += 1
                if first_alert_s is None:
                    first_alert_s = round(sec, 2)
                if not in_ep:
                    episodes += 1
                    in_ep = True
            else:
                in_ep = False
            fidx += step
        cap.release()

        total_frames += n_eval
        total_proc_sec += clip_proc_s
        clip_tier = {}
        if pipe.adaptive_gate is not None:
            st = pipe.adaptive_gate.stats
            for k in agg_stats:
                agg_stats[k] += st[k]
            clip_tier = {
                "skip_pct": round(st["tier0_skip"] / max(1, n_eval) * 100.0, 1),
                "fast_pct": round(st["tier1_fast_only"] / max(1, n_eval) * 100.0, 1),
                "high_pct": round(st["tier2_highres"] / max(1, n_eval) * 100.0, 1),
            }
        avg_ms = clip_proc_s / max(1, n_eval) * 1000.0
        return {
            "video": vname,
            "is_fire": is_fire,
            "frames": n_eval,
            "l4_alert_frames": alert_frames,
            "first_alert_sec": first_alert_s,
            "event_detected": alert_frames > 0,
            "episodes": episodes,
            "avg_ms": round(avg_ms, 1),
            "eff_fps": round(1000.0 / max(avg_ms, 0.1), 2),
            "tier_pct": clip_tier,
        }

    for vf in videos_fire:
        fire_res.append(eval_clip(vf, True))
    for vn in videos_nonfire:
        nonfire_res.append(eval_clip(vn, False))

    ev_hits = sum(r["event_detected"] for r in fire_res)
    ev_rec = round(ev_hits / max(1, len(fire_res)) * 100.0, 1) if fire_res else None
    nf_frames = sum(r["frames"] for r in nonfire_res)
    nf_fp = sum(r["l4_alert_frames"] for r in nonfire_res)
    nf_ep = sum(r["episodes"] for r in nonfire_res)
    l4_fpr = round(nf_fp / max(1, nf_frames) * 100.0, 2) if nf_frames else None
    avg_ms_all = total_proc_sec / max(1, total_frames) * 1000.0
    eff_fps_all = 1000.0 / max(avg_ms_all, 0.1)

    tier_summary = {
        "tier0_skip_pct": round(agg_stats["tier0_skip"] / max(1, total_frames) * 100.0, 1),
        "tier1_fast_only_pct": round(agg_stats["tier1_fast_only"] / max(1, total_frames) * 100.0, 1),
        "tier2_highres_pct": round(agg_stats["tier2_highres"] / max(1, total_frames) * 100.0, 1),
        "tier2_roi_zoom_calls": agg_stats["tier2_roi_zoom"],
    }
    print(
        f"  [{tag:36s}] {avg_ms_all:5.1f}ms/f ({eff_fps_all:5.2f} FPS) | "
        f"EvRec={ev_rec}% ({ev_hits}/{len(fire_res)}) | L4_FPR={l4_fpr}% ({nf_fp}/{nf_frames}, {nf_ep} ep) | "
        f"T0={tier_summary['tier0_skip_pct']}% T1={tier_summary['tier1_fast_only_pct']}% T2={tier_summary['tier2_highres_pct']}%",
        flush=True,
    )
    return {
        "tag": tag,
        "sample_fps": sample_fps,
        "total_frames": total_frames,
        "avg_ms_per_frame": round(avg_ms_all, 1),
        "effective_cpu_fps": round(eff_fps_all, 2),
        "event_recall_pct": ev_rec,
        "event_hits": f"{ev_hits}/{len(fire_res)}",
        "l4_confirmed_fpr_pct": l4_fpr,
        "l4_fp_frames": f"{nf_fp}/{nf_frames}",
        "l4_false_alarm_episodes": nf_ep,
        "tier_breakdown": tier_summary,
        "fire_clips": fire_res,
        "nonfire_clips": nonfire_res,
    }


def main():
    print("=" * 80)
    print("  LAYER 1 UPGRADE A2 v2: Dynamic-Warm + Flashover + 384/512->768 Cascade")
    print("=" * 80)

    # Preserve Always-On 768 baselines from previous run if available (saves ~7 min)
    prev = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}

    print("\n--- 1. Single-Frame Unit Latencies (1280x720, CPU 4 threads) ---")
    unit_lat = measure_unit_latencies()

    cfg_v2_1fps = AdaptiveLayer1Config(
        enabled=True,
        downscale_wh=(160, 90),
        motion_pixel_diff_thr=18.0,
        motion_area_ratio_thr=0.004,
        warm_cue_area_thr=0.0010,
        warm_diff_thr=10.0,
        flashover_white_thr=0.004,
        heartbeat_interval=5,
        fast_conf_thr=0.15,
        escalate_cooldown_frames=2,
        enable_small_roi_zoom=False,
    )

    print("\n--- 2. Full 12 Unseen Real CCTV Videos (1.0 FPS, 982 frames total) ---")
    if "suite_12_videos_1fps" in prev and "v6_12ep_always_on_768" in prev["suite_12_videos_1fps"]:
        v12_always = prev["suite_12_videos_1fps"]["v6_12ep_always_on_768"]
        print(f"  [Cached Always-On 768               ] {v12_always['avg_ms_per_frame']:5.1f}ms/f ({v12_always['effective_cpu_fps']:5.2f} FPS) | EvRec={v12_always['event_recall_pct']}% | L4_FPR={v12_always['l4_confirmed_fpr_pct']}%", flush=True)
    else:
        v12_always = run_video_suite_timed(M3_12_768, None, 512, None, "V6-12ep M3 Always-On 768", FIRE_VIDEOS, NONFIRE_VIDEOS, sample_fps=1.0)

    v12_a2_384 = run_video_suite_timed(M3_12_768, M3_12_384, 384, cfg_v2_1fps, "V6-12ep M3 + A2v2 (384->768)", FIRE_VIDEOS, NONFIRE_VIDEOS, sample_fps=1.0)
    v03_a2_512 = run_video_suite_timed(M3_03_768, M3_03_512, 512, cfg_v2_1fps, "V6-3ep M3 + A2v2 (512->768)", FIRE_VIDEOS, NONFIRE_VIDEOS, sample_fps=1.0)
    v03_a2_384 = run_video_suite_timed(M3_03_768, M3_03_384, 384, cfg_v2_1fps, "V6-3ep M3 + A2v2 (384->768)", FIRE_VIDEOS, NONFIRE_VIDEOS, sample_fps=1.0)

    print("\n--- 3. Realistic 5.0 FPS CCTV Streaming (Quiet Courtyard + Kitchen + Warehouse Fire, 30s each) ---")
    cfg_v2_5fps = AdaptiveLayer1Config(
        enabled=True,
        downscale_wh=(160, 90),
        motion_pixel_diff_thr=18.0,
        motion_area_ratio_thr=0.005,
        warm_cue_area_thr=0.0012,
        warm_diff_thr=10.0,
        flashover_white_thr=0.004,
        heartbeat_interval=10,  # every 2.0s at 5 FPS
        fast_conf_thr=0.15,
        escalate_cooldown_frames=2,
        enable_small_roi_zoom=False,
    )
    if "suite_realistic_5fps_stream" in prev and "always_on_768" in prev["suite_realistic_5fps_stream"]:
        stream_5fps_always = prev["suite_realistic_5fps_stream"]["always_on_768"]
        print(f"  [Cached 5FPS Always-On 768          ] {stream_5fps_always['avg_ms_per_frame']:5.1f}ms/f ({stream_5fps_always['effective_cpu_fps']:5.2f} FPS)", flush=True)
    else:
        stream_5fps_always = run_video_suite_timed(
            M3_12_768, None, 512, None, "5FPS Stream: Always-On 768 M3",
            ["fire2.mp4"], ["nofire1.mp4", "nofire2.mp4"], sample_fps=5.0, max_sec_per_video=30.0,
        )

    stream_5fps_512 = run_video_suite_timed(
        M3_12_768, M3_12_512, 512, cfg_v2_5fps, "5FPS Stream: A2v2 (512->768)",
        ["fire2.mp4"], ["nofire1.mp4", "nofire2.mp4"], sample_fps=5.0, max_sec_per_video=30.0,
    )
    stream_5fps_384 = run_video_suite_timed(
        M3_12_768, M3_12_384, 384, cfg_v2_5fps, "5FPS Stream: A2v2 (384->768)",
        ["fire2.mp4"], ["nofire1.mp4", "nofire2.mp4"], sample_fps=5.0, max_sec_per_video=30.0,
    )

    sp_1fps_384 = round(v12_always["avg_ms_per_frame"] / max(v12_a2_384["avg_ms_per_frame"], 0.1), 2)
    sp_5fps_512 = round(stream_5fps_always["avg_ms_per_frame"] / max(stream_5fps_512["avg_ms_per_frame"], 0.1), 2)
    sp_5fps_384 = round(stream_5fps_always["avg_ms_per_frame"] / max(stream_5fps_384["avg_ms_per_frame"], 0.1), 2)
    print(f"\n>>> Speed-up 12-video 1 FPS (384->768): {sp_1fps_384}x ({v12_always['avg_ms_per_frame']}ms -> {v12_a2_384['avg_ms_per_frame']}ms | {v12_a2_384['effective_cpu_fps']} FPS!)")
    print(f">>> Speed-up 5 FPS stream   (512->768): {sp_5fps_512}x ({stream_5fps_always['avg_ms_per_frame']}ms -> {stream_5fps_512['avg_ms_per_frame']}ms | {stream_5fps_512['effective_cpu_fps']} FPS!)")
    print(f">>> Speed-up 5 FPS stream   (384->768): {sp_5fps_384}x ({stream_5fps_always['avg_ms_per_frame']}ms -> {stream_5fps_384['avg_ms_per_frame']}ms | {stream_5fps_384['effective_cpu_fps']} FPS!)")

    out = {
        "unit_latencies_1280x720": unit_lat,
        "suite_12_videos_1fps": {
            "v6_12ep_always_on_768": v12_always,
            "v6_12ep_a2v1_512": prev.get("suite_12_videos_1fps", {}).get("v6_12ep_a2_cascade"),
            "v6_12ep_a2v2_384": v12_a2_384,
            "v6_3ep_a2v2_512": v03_a2_512,
            "v6_3ep_a2v2_384": v03_a2_384,
            "speedup_12ep_384_vs_always_on": sp_1fps_384,
        },
        "suite_realistic_5fps_stream": {
            "always_on_768": stream_5fps_always,
            "a2v1_512": prev.get("suite_realistic_5fps_stream", {}).get("a2_cascade"),
            "a2v2_512": stream_5fps_512,
            "a2v2_384": stream_5fps_384,
            "speedup_512_vs_always_on": sp_5fps_512,
            "speedup_384_vs_always_on": sp_5fps_384,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved A2 v2 report -> {OUT_JSON}")


if __name__ == "__main__":
    main()

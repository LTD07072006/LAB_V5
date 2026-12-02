"""
Independent Real CCTV Video Evaluation (Layer 1 Raw vs Layer 1 + Layer 4):
Evaluates on 12 unseen real CCTV videos from `fire-detection-from-cctv` (0% overlap with Home-Fire train/test):
  - 5 Real Fire CCTV videos: fire1, fire2, fire3, fire4, 'fire and smoke'
  - 7 Real Non-Fire / Smoke-Only distractor CCTV videos (~19.5 minutes total):
    nofire1, nofire2, newsmoke1, newsmoke2, smoke1, smoke2, smoke5
Measures:
  - Event Recall (confirmed fire events / 5 fire videos)
  - Time-to-Alert (seconds from first frame / first visible fire detection to Layer 4 confirmation)
  - Raw Layer 1 Frame False Positive Rate vs Layer 4 Confirmed Frame False Positive Rate
  - False Alarm Episodes per Hour (FPR/hour) before vs after Layer 4!
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np

ROOT = Path(r"d:\LAB\FireGrounder-V3")
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))

from cctv_4layer_pipeline import CameraCalibrationProfile, FireCCTV4LayerPipeline
from temporal_layer4 import Layer4Config, TrackState

VIDEO_ROOT = Path(r"D:\LAB\SAM_Experiment\datasets\fire-detection-from-cctv\data\video_data\train_videos")
V6_INT8 = ROOT / "experiments/cv_book_2d/kaggle_v6_v5init_out/v6_v5init_output/v6_kd_best_int8.onnx"
V6_FP32 = ROOT / "experiments/cv_book_2d/kaggle_v6_12ep_out/v6_v5init_output/v6_kd_best.onnx"
OUT_JSON = ROOT / "experiments/cv_book_2d/output/paper_independent_video_benchmark.json"

FIRE_VIDEOS = ["fire1.mp4", "fire2.mp4", "fire3.mp4", "fire4.mp4", "fire and smoke.mp4"]
NONFIRE_VIDEOS = ["nofire1.mp4", "nofire2.mp4", "newsmoke1.mp4", "newsmoke2.mp4", "smoke1.mp4", "smoke2.mp4", "smoke5.mp4"]


def evaluate_video_suite(onnx_path: Path, model_tag: str, sample_fps: float = 1.0, max_sec_per_video: float = 120.0) -> Dict:
    cam = CameraCalibrationProfile.from_fov(1280, 720, 70.0, 2.8, 20.0)
    cfg = Layer4Config(
        min_hits=2,
        provisional_conf=0.75,
        enable_static_filter=True,
        fps=sample_fps,
        # Do not enable horizon filter since these external CCTV videos have unknown camera pitch!
        enable_horizon_ceiling_filter=False,
    )
    pipe = FireCCTV4LayerPipeline(onnx_path, cam, layer4_cfg=cfg, conf_thr=0.50)

    fire_results = []
    nonfire_results = []

    def run_clip(vpath: Path, is_fire: bool) -> Dict:
        cap = cv2.VideoCapture(str(vpath))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, int(round(fps / sample_fps)))
        max_frame = min(total_frames, int(max_sec_per_video * fps))

        pipe.reset()
        sampled = 0
        raw_pos_frames = 0
        l4_alert_frames = 0
        l4_static_rejected_frames = 0
        first_raw_sec = None
        first_l4_alert_sec = None
        alert_episodes = 0
        in_episode = False

        fidx = 0
        while fidx < max_frame:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            t_sec = fidx / fps
            sampled += 1
            dets = pipe.detect_layer1(frame, conf_thr=0.50)
            if dets:
                raw_pos_frames += 1
                if first_raw_sec is None:
                    first_raw_sec = round(t_sec, 2)
            outs = pipe.layer4.step(
                detections=dets,
                frame_bgr=frame,
                image_size=(int(frame.shape[1]), int(frame.shape[0])),
            )
            has_alert = any(o.alert for o in outs)
            if has_alert:
                l4_alert_frames += 1
                if first_l4_alert_sec is None:
                    first_l4_alert_sec = round(t_sec, 2)
                if not in_episode:
                    alert_episodes += 1
                    in_episode = True
            else:
                in_episode = False
            if any(o.state == TrackState.REJECTED_STATIC for o in outs):
                l4_static_rejected_frames += 1

            fidx += step

        cap.release()
        dur_eval_s = sampled / sample_fps
        delay_s = round(first_l4_alert_sec - first_raw_sec, 2) if (first_l4_alert_sec is not None and first_raw_sec is not None) else None
        return {
            "video": vpath.name,
            "is_fire": is_fire,
            "duration_eval_s": round(dur_eval_s, 1),
            "sampled_frames": sampled,
            "raw_pos_frames": raw_pos_frames,
            "l4_alert_frames": l4_alert_frames,
            "l4_static_rejected_frames": l4_static_rejected_frames,
            "alert_episodes": alert_episodes,
            "first_raw_sec": first_raw_sec,
            "first_l4_alert_sec": first_l4_alert_sec,
            "confirm_delay_s": delay_s,
            "event_detected": l4_alert_frames > 0,
        }

    print(f"\n=== Independent Real CCTV Video Evaluation ({model_tag}, {sample_fps} FPS) ===", flush=True)
    for name in FIRE_VIDEOS:
        r = run_clip(VIDEO_ROOT / name, is_fire=True)
        fire_results.append(r)
        print(
            f"  [FIRE   ] {name:20s} | {r['duration_eval_s']:5.1f}s ({r['sampled_frames']:3d}f) | "
            f"Raw={r['raw_pos_frames']:3d}f | L4_Alert={r['l4_alert_frames']:3d}f | "
            f"TTA={r['first_l4_alert_sec']}s (delay +{r['confirm_delay_s']}s)",
            flush=True,
        )

    for name in NONFIRE_VIDEOS:
        r = run_clip(VIDEO_ROOT / name, is_fire=False)
        nonfire_results.append(r)
        print(
            f"  [NONFIRE] {name:20s} | {r['duration_eval_s']:5.1f}s ({r['sampled_frames']:3d}f) | "
            f"Raw_FP={r['raw_pos_frames']:3d}f | L4_FP={r['l4_alert_frames']:3d}f | "
            f"StaticMuted={r['l4_static_rejected_frames']:3d}f | Episodes={r['alert_episodes']}",
            flush=True,
        )

    event_recall = sum(r["event_detected"] for r in fire_results) / len(fire_results) * 100.0
    delays = [r["confirm_delay_s"] for r in fire_results if r["confirm_delay_s"] is not None]
    tot_nf_frames = sum(r["sampled_frames"] for r in nonfire_results)
    tot_nf_sec = sum(r["duration_eval_s"] for r in nonfire_results)
    tot_raw_fp = sum(r["raw_pos_frames"] for r in nonfire_results)
    tot_l4_fp = sum(r["l4_alert_frames"] for r in nonfire_results)
    tot_episodes = sum(r["alert_episodes"] for r in nonfire_results)

    summary = {
        "model": model_tag,
        "sample_fps": sample_fps,
        "fire_videos": len(fire_results),
        "event_recall_pct": round(event_recall, 1),
        "mean_confirm_delay_s": round(float(np.mean(delays)), 2) if delays else None,
        "nonfire_videos": len(nonfire_results),
        "nonfire_total_sec": round(tot_nf_sec, 1),
        "nonfire_sampled_frames": tot_nf_frames,
        "raw_l1_fp_frames": tot_raw_fp,
        "raw_l1_fpr_pct": round(tot_raw_fp / max(1, tot_nf_frames) * 100.0, 2),
        "l4_confirmed_fp_frames": tot_l4_fp,
        "l4_confirmed_fpr_pct": round(tot_l4_fp / max(1, tot_nf_frames) * 100.0, 2),
        "l4_false_alarm_episodes": tot_episodes,
        "l4_false_alarms_per_hour": round(tot_episodes / (tot_nf_sec / 3600.0), 2) if tot_nf_sec > 0 else 0.0,
        "fire_clips": fire_results,
        "nonfire_clips": nonfire_results,
    }
    print(
        f"  => SUMMARY [{model_tag}]: Event Recall={summary['event_recall_pct']}% | "
        f"Confirm Delay={summary['mean_confirm_delay_s']}s | "
        f"Raw L1 FPR={summary['raw_l1_fpr_pct']}% ({tot_raw_fp}/{tot_nf_frames}) -> "
        f"L4 FPR={summary['l4_confirmed_fpr_pct']}% ({tot_l4_fp}/{tot_nf_frames}) | "
        f"Episodes={tot_episodes} ({summary['l4_false_alarms_per_hour']} FP/hr)",
        flush=True,
    )
    return summary


def main():
    res_int8 = evaluate_video_suite(V6_INT8, "V6-KD 3ep INT8 + Layer 4", sample_fps=1.0, max_sec_per_video=120.0)
    res_fp32 = evaluate_video_suite(V6_FP32, "V6-KD 12ep FP32 + Layer 4", sample_fps=1.0, max_sec_per_video=120.0)
    OUT_JSON.write_text(json.dumps({"v6_int8": res_int8, "v6_fp32": res_fp32}, indent=2), encoding="utf-8")
    print(f"\nSaved independent video benchmark -> {OUT_JSON}")


if __name__ == "__main__":
    main()

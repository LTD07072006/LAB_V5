"""
Full Apples-to-Apples Benchmark — Stage-2 Context ROI Verifier (MobileNetV3-Small 4-Ch, 2.5x Context)
======================================================================================================
Zero-leakage evaluation (Stage-2 was trained & threshold-calibrated STRICTLY on `dataset_fire_pose_run4/train` & `val`):

  Exp 1 — 541 Real Indoor Images (`93 Gold + 448 Indoor Negatives`):
    Compares V6-Soup (alpha=0.50) M3:
      - Baseline @0.50 (No Verifier)
      - Raw @0.28 (No Verifier)
      - Cascade @0.28 + Stage-2 Verifier (Gate @ val_thr)
      - Cascade @0.28 + Stage-2 Verifier (Soft-Rescue)
      - Cascade @0.28 + Stage-2 Verifier (GeomMean >= 0.45)
      - Plus V6-3ep M3 @0.50 vs @0.50 + Stage-2 Verifier

  Exp 2 — 12 Unseen Real CCTV Videos (`fire-detection-from-cctv`, 1.0 FPS, 0% overlap!):
    Single-pass apples-to-apples evaluation for BOTH `V6-Soup α=0.50 M3` and `V6-3ep M3`:
      - Baseline @0.50 (No Verifier)
      - Raw @0.28 (No Verifier)
      - Cascade @0.28 + Stage-2 Verifier (Gate @ val_thr)
      - Cascade @0.28 + Stage-2 Verifier (Soft-Rescue)
      - Cascade @0.50 + Stage-2 Verifier (Gate @ val_thr)

Saves -> experiments/cv_book_2d/output/paper_stage2_roi_verifier.json
"""

from __future__ import annotations

import gc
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
sys.path.insert(0, str(ROOT / "experiments" / "cv_book_2d"))

from benchmark_v6_gold93 import load_benchmark_data
from cctv_4layer_pipeline import CameraCalibrationProfile, FireCCTV4LayerPipeline
from stage2_roi_verifier import (
    DEFAULT_STAGE2_VERIFIER_ONNX,
    Stage2ContextROIVerifier,
    Stage2VerifierConfig,
)
from temporal_layer4 import Layer1Detection, Layer4Config, Layer4TemporalEngine, TrackState

M3_DIR = ROOT / "experiments/cv_book_2d/output/mixed_int8_models"
SOUP_768 = M3_DIR / "v6_soup_a50_M3_StemAndHeadFP32.onnx"
V6_3EP_768 = M3_DIR / "v6_3ep_M3_StemAndHeadFP32.onnx"
TRAIN_SUMMARY = ROOT / "experiments/cv_book_2d/output/stage2_verifier_train_summary.json"
OUT_JSON = ROOT / "experiments/cv_book_2d/output/paper_stage2_roi_verifier.json"

VIDEO_ROOT = Path(r"D:\LAB\SAM_Experiment\datasets\fire-detection-from-cctv\data\video_data\train_videos")
FIRE_VIDEOS = ["fire1.mp4", "fire2.mp4", "fire3.mp4", "fire4.mp4", "fire and smoke.mp4"]
NONFIRE_VIDEOS = ["nofire1.mp4", "nofire2.mp4", "newsmoke1.mp4", "newsmoke2.mp4", "smoke1.mp4", "smoke2.mp4", "smoke5.mp4"]


def _f1_stats(tp: int, n_pos: int, fp: int, n_neg: int) -> Dict:
    rec = tp / max(1, n_pos) * 100.0
    fpr = fp / max(1, n_neg) * 100.0
    prec = tp / max(1, tp + fp) * 100.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "recall_pct": round(rec, 2),
        "fpr_pct": round(fpr, 2),
        "precision_pct": round(prec, 2),
        "f1_pct": round(f1, 2),
    }


def apply_policy(
    dets: List[Layer1Detection],
    p_fires: List[float],
    policy: str,
    val_thr: float,
) -> List[Layer1Detection]:
    """Deterministic zero-recompute replay of a decision policy on (dets, p_fires)."""
    kept = []
    for d, p in zip(dets, p_fires):
        c = float(d.conf)
        if policy == "baseline_050":
            ok = c >= 0.50
        elif policy == "raw_028":
            ok = c >= 0.28
        elif policy == "cascade_028_gate":
            ok = (c >= 0.28) and (p >= val_thr)
        elif policy == "cascade_028_soft_rescue":
            ok = (c >= 0.50 and p >= 0.25) or (0.28 <= c < 0.50 and p >= val_thr)
        elif policy == "cascade_028_geom45":
            ok = (c >= 0.28) and (float(np.sqrt(c * p)) >= 0.45)
        elif policy == "cascade_050_gate":
            ok = (c >= 0.50) and (p >= val_thr)
        elif policy == "cascade_050_veto25":
            ok = (c >= 0.50) and (p >= 0.25)
        else:
            raise ValueError(f"Unknown policy: {policy}")
        if ok:
            kept.append(d)
    return kept


def eval_2d_541_with_verifier(
    onnx_path: Path,
    model_label: str,
    verifier: Stage2ContextROIVerifier,
    val_thr: float,
    gold_recs: List[Dict],
    neg_paths: List[Path],
    gold_paths: Dict[str, Path],
) -> Dict:
    """Single-pass 541-image evaluation measuring all cascade policies & exact verifier CPU overhead."""
    cam_dummy = CameraCalibrationProfile.from_fov(640, 640, 65.0, 2.8, 20.0)
    pipe = FireCCTV4LayerPipeline(onnx_path, cam_dummy, lifting_weights=None, conf_thr=0.25, num_threads=4)

    policies = [
        "baseline_050",
        "raw_028",
        "cascade_028_gate",
        "cascade_028_soft_rescue",
        "cascade_028_geom45",
        "cascade_050_gate",
        "cascade_050_veto25",
    ]

    gold_cache = []
    ver_ms_total = 0.0
    ver_calls_total = 0

    for rec in gold_recs:
        im = cv2.imread(str(gold_paths[rec["filename"]]))
        dets = pipe.detect_layer1(im, conf_thr=0.25)
        t0 = time.perf_counter()
        ps = [verifier.score_roi(im, d.box_xyxy) for d in dets]
        if dets:
            ver_ms_total += (time.perf_counter() - t0) * 1000.0
            ver_calls_total += len(dets)
        gold_cache.append((rec, dets, ps))

    neg_cache = []
    ver_ms_neg = 0.0
    ver_calls_neg = 0
    for p in neg_paths:
        im = cv2.imread(str(p))
        dets = pipe.detect_layer1(im, conf_thr=0.25)
        t0 = time.perf_counter()
        ps = [verifier.score_roi(im, d.box_xyxy) for d in dets]
        if dets:
            ver_ms_neg += (time.perf_counter() - t0) * 1000.0
            ver_calls_neg += len(dets)
        neg_cache.append((p.name, dets, ps))

    del pipe
    gc.collect()

    n_frames = len(gold_recs) + len(neg_paths)
    tot_ver_ms = ver_ms_total + ver_ms_neg
    tot_ver_calls = ver_calls_total + ver_calls_neg

    out_policies = {}
    print(f"\n--- Exp 1: 541 Real Indoor Images ({model_label} | val_thr={val_thr:.3f}) ---", flush=True)
    for pol in policies:
        tp, fp = 0, 0
        errs = []
        for rec, dets, ps in gold_cache:
            kept = apply_policy(dets, ps, pol, val_thr)
            if not kept:
                continue
            tp += 1
            best = max(kept, key=lambda d: d.conf)
            gt_x, gt_y = float(rec["fire_base_px"][0]), float(rec["fire_base_px"][1])
            errs.append(float(np.hypot(best.kx - gt_x, best.ky - gt_y)))
        for _, dets, ps in neg_cache:
            kept = apply_policy(dets, ps, pol, val_thr)
            if kept:
                fp += 1
        st = _f1_stats(tp, len(gold_recs), fp, len(neg_paths))
        st["base_mae_px"] = round(float(np.mean(errs)), 2) if errs else None
        st["base_med_px"] = round(float(np.median(errs)), 2) if errs else None
        out_policies[pol] = st
        print(
            f"  [{pol:24s}] F1={st['f1_pct']:5.2f}% | Rec={st['recall_pct']:5.2f}% ({tp:2d}/93) | "
            f"FPR={st['fpr_pct']:4.2f}% ({fp:2d}/448) | BASE={st['base_mae_px']:5.2f} / Med {st['base_med_px']:4.2f}px",
            flush=True,
        )

    return {
        "model": model_label,
        "val_thr": val_thr,
        "verifier_calls_541_imgs": tot_ver_calls,
        "verifier_ms_per_roi": round(tot_ver_ms / max(1, tot_ver_calls), 2),
        "verifier_amortized_ms_per_frame": round(tot_ver_ms / max(1, n_frames), 2),
        "verifier_amortized_ms_neg_only": round(ver_ms_neg / max(1, len(neg_paths)), 2),
        "policies": out_policies,
    }


def eval_12_videos_single_pass(
    onnx_path: Path,
    model_label: str,
    verifier: Stage2ContextROIVerifier,
    val_thr: float,
    sample_fps: float = 1.0,
    max_sec_per_video: float = 120.0,
) -> Dict:
    """
    Single-pass 12-video apples-to-apples benchmark:
    Runs Layer 1 ONCE at conf>=0.25 per frame and scores candidates ONCE with Stage-2,
    then feeds identical frame sequences into parallel Layer4TemporalEngine instances for each policy!
    """
    cam = CameraCalibrationProfile.from_fov(1280, 720, 70.0, 2.8, 20.0)
    pipe = FireCCTV4LayerPipeline(onnx_path, cam, lifting_weights=None, conf_thr=0.25, num_threads=4)

    policies = [
        "baseline_050",
        "raw_028",
        "cascade_028_gate",
        "cascade_028_soft_rescue",
        "cascade_028_geom45",
        "cascade_050_gate",
        "cascade_050_veto25",
    ]
    l4_cfg = Layer4Config(
        min_hits=2,
        provisional_conf=0.75,
        enable_static_filter=True,
        fps=sample_fps,
        enable_horizon_ceiling_filter=False,
    )

    per_policy_fire: Dict[str, List[Dict]] = {p: [] for p in policies}
    per_policy_nf: Dict[str, List[Dict]] = {p: [] for p in policies}
    ver_calls_total = 0
    ver_ms_total = 0.0
    frames_total = 0

    all_clips = [(n, True) for n in FIRE_VIDEOS] + [(n, False) for n in NONFIRE_VIDEOS]
    print(f"\n--- Exp 2: 12 Unseen Real CCTV Videos ({model_label} | 1.0 FPS, single-pass) ---", flush=True)

    for vname, is_fire in all_clips:
        vpath = VIDEO_ROOT / vname
        cap = cv2.VideoCapture(str(vpath))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, int(round(fps / sample_fps)))
        max_frame = min(total_frames, int(max_sec_per_video * fps))

        # Independent Layer 4 engine + counters per policy
        engines = {
            p: Layer4TemporalEngine(
                cfg=l4_cfg,
                lifting_head=None,
                default_K=cam.K,
                default_height_m=cam.height_m,
                default_n_cam=cam.floor_normal(),
            )
            for p in policies
        }
        st = {
            p: {
                "raw_pos": 0,
                "l4_alert": 0,
                "first_raw": None,
                "first_l4": None,
                "episodes": 0,
                "in_ep": False,
            }
            for p in policies
        }

        sampled = 0
        fidx = 0
        while fidx < max_frame:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            t_sec = fidx / fps
            sampled += 1
            frames_total += 1
            H, W = frame.shape[:2]

            dets_25 = pipe.detect_layer1(frame, conf_thr=0.25)
            t0 = time.perf_counter()
            ps = [verifier.score_roi(frame, d.box_xyxy) for d in dets_25]
            if dets_25:
                ver_ms_total += (time.perf_counter() - t0) * 1000.0
                ver_calls_total += len(dets_25)

            for p in policies:
                kept = apply_policy(dets_25, ps, p, val_thr)
                s = st[p]
                if kept:
                    s["raw_pos"] += 1
                    if s["first_raw"] is None:
                        s["first_raw"] = round(t_sec, 2)
                outs = engines[p].step(detections=kept, frame_bgr=frame, image_size=(W, H))
                has_al = any(o.alert for o in outs)
                if has_al:
                    s["l4_alert"] += 1
                    if s["first_l4"] is None:
                        s["first_l4"] = round(t_sec, 2)
                    if not s["in_ep"]:
                        s["episodes"] += 1
                        s["in_ep"] = True
                else:
                    s["in_ep"] = False
            fidx += step

        cap.release()
        dur_s = round(sampled / sample_fps, 1)
        for p in policies:
            s = st[p]
            rec = {
                "video": vname,
                "is_fire": is_fire,
                "duration_eval_s": dur_s,
                "sampled_frames": sampled,
                "raw_pos_frames": s["raw_pos"],
                "l4_alert_frames": s["l4_alert"],
                "alert_episodes": s["episodes"],
                "first_l4_alert_sec": s["first_l4"],
                "event_detected": s["l4_alert"] > 0,
            }
            if is_fire:
                per_policy_fire[p].append(rec)
            else:
                per_policy_nf[p].append(rec)

        tag = "FIRE   " if is_fire else "NONFIRE"
        b0 = st["baseline_050"]
        cg = st["cascade_028_gate"]
        sr = st["cascade_028_soft_rescue"]
        g5 = st["cascade_050_gate"]
        print(
            f"  [{tag}] {vname:18s} ({sampled:3d}f) | "
            f"Base@50: L4={b0['l4_alert']:3d} | "
            f"@28+Gate: L4={cg['l4_alert']:3d} | "
            f"@28+SoftR: L4={sr['l4_alert']:3d} | "
            f"@50+Gate: L4={g5['l4_alert']:3d}",
            flush=True,
        )

    del pipe
    gc.collect()

    policy_summaries = {}
    print(f"\n  >>> 12-Video Summary ({model_label}):", flush=True)
    for p in policies:
        fr = per_policy_fire[p]
        nf = per_policy_nf[p]
        hits = sum(r["event_detected"] for r in fr)
        ev_rec = round(hits / len(fr) * 100.0, 1)
        tot_nf_f = sum(r["sampled_frames"] for r in nf)
        tot_nf_s = sum(r["duration_eval_s"] for r in nf)
        tot_raw_fp = sum(r["raw_pos_frames"] for r in nf)
        tot_l4_fp = sum(r["l4_alert_frames"] for r in nf)
        tot_ep = sum(r["alert_episodes"] for r in nf)
        raw_fpr = round(tot_raw_fp / max(1, tot_nf_f) * 100.0, 2)
        l4_fpr = round(tot_l4_fp / max(1, tot_nf_f) * 100.0, 2)
        ep_hr = round(tot_ep / max(1e-6, tot_nf_s / 3600.0), 1)
        f1_hit = next(r["event_detected"] for r in fr if r["video"] == "fire1.mp4")
        f4_hit = next(r["event_detected"] for r in fr if r["video"] == "fire4.mp4")
        nf2_fp = next(r["l4_alert_frames"] for r in nf if r["video"] == "nofire2.mp4")
        ns2_fp = next(r["l4_alert_frames"] for r in nf if r["video"] == "newsmoke2.mp4")
        policy_summaries[p] = {
            "event_recall_pct": ev_rec,
            "fire_hits": f"{hits}/{len(fr)}",
            "fire1_detected": f1_hit,
            "fire4_detected": f4_hit,
            "nonfire_frames": tot_nf_f,
            "raw_l1_fp_frames": tot_raw_fp,
            "raw_l1_fpr_pct": raw_fpr,
            "l4_fp_frames": tot_l4_fp,
            "l4_confirmed_fpr_pct": l4_fpr,
            "l4_false_alarm_episodes": tot_ep,
            "l4_false_alarms_per_hour": ep_hr,
            "nofire2_stove_l4_fp": nf2_fp,
            "newsmoke2_redfog_l4_fp": ns2_fp,
            "fire_clips": fr,
            "nonfire_clips": nf,
        }
        print(
            f"    [{p:24s}] EvRec={ev_rec:5.1f}% ({hits}/5, f1={int(f1_hit)}, f4={int(f4_hit)}) | "
            f"Raw_FPR={raw_fpr:5.2f}% -> L4_FPR={l4_fpr:5.2f}% ({tot_l4_fp:2d}/{tot_nf_f}, {tot_ep:2d} ep | "
            f"stove={nf2_fp}, redfog={ns2_fp})",
            flush=True,
        )

    return {
        "model": model_label,
        "val_thr": val_thr,
        "total_frames_evaluated": frames_total,
        "verifier_calls": ver_calls_total,
        "verifier_ms_per_roi": round(ver_ms_total / max(1, ver_calls_total), 2),
        "verifier_amortized_ms_per_frame": round(ver_ms_total / max(1, frames_total), 2),
        "policies": policy_summaries,
    }


def main():
    print("=" * 84)
    print("  BENCHMARK STAGE-2 CONTEXT ROI VERIFIER (MobileNetV3-Small 4-Ch, 2.5x Context)")
    print("=" * 84)

    train_info = json.loads(TRAIN_SUMMARY.read_text(encoding="utf-8"))
    val_thr = float(train_info["best_val_metrics"]["best_thr"])
    print(
        f"Loaded Stage-2 Verifier: {DEFAULT_STAGE2_VERIFIER_ONNX.name} ({train_info['size_mb']} MB | "
        f"{train_info['cpu_ms_per_roi']} ms/ROI | Val AUC={train_info['best_val_metrics']['auc']} | val_thr={val_thr})",
        flush=True,
    )

    verifier = Stage2ContextROIVerifier(
        DEFAULT_STAGE2_VERIFIER_ONNX,
        cfg=Stage2VerifierConfig(ver_thr=val_thr),
        num_threads=2,
    )

    # Load 541 real indoor benchmark images
    gold_recs, neg_paths = load_benchmark_data()
    ds_test_img = ROOT / "datasets/dataset_fire_pose_run4/test/images"
    gold_paths: Dict[str, Path] = {}
    for rec in gold_recs:
        p = Path(rec["image_path"])
        if not p.exists():
            p = ds_test_img / rec["filename"]
        gold_paths[rec["filename"]] = p

    # Exp 1: 541 Real Indoor Images (V6-Soup a50 M3 + V6-3ep M3)
    exp1_soup = eval_2d_541_with_verifier(
        SOUP_768, "V6-Soup (a=0.50) M3", verifier, val_thr, gold_recs, neg_paths, gold_paths
    )
    exp1_3ep = eval_2d_541_with_verifier(
        V6_3EP_768, "V6-3ep M3", verifier, val_thr, gold_recs, neg_paths, gold_paths
    )

    # Exp 2: 12 Unseen Real CCTV Videos (V6-Soup a50 M3 + V6-3ep M3)
    exp2_soup = eval_12_videos_single_pass(SOUP_768, "V6-Soup (a=0.50) M3", verifier, val_thr)
    exp2_3ep = eval_12_videos_single_pass(V6_3EP_768, "V6-3ep M3", verifier, val_thr)

    payload = {
        "stage2_model_info": train_info,
        "exp1_541_indoor_images": {
            "v6_soup_a50_m3": exp1_soup,
            "v6_3ep_m3": exp1_3ep,
        },
        "exp2_12_unseen_cctv_videos": {
            "v6_soup_a50_m3": exp2_soup,
            "v6_3ep_m3": exp2_3ep,
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved complete Stage-2 benchmark -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

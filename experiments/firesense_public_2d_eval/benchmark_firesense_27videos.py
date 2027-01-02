"""100% Zero-Shot Fair Video Benchmark on Official Public FIRESENSE Dataset (27 Flame Videos).

Source: FIRESENSE (EU FP7, Grammalidis et al., Zenodo Record 836749 / Kaggle mirror `chrisfilo/firesense`).
Contains 27 official flame-detection videos: 11 Positive (fire) + 16 Negative (non-fire / distractors).
Neither FireGrounder-4L v2 nor YOLOv9s / YOLO12s / RT-DETR-L were trained on FIRESENSE -> 100% zero-shot fair!

Protocol A — Standardized Zero-Shot Comparison (all 27 videos, 1 FPS uniform sampling, cap 40 frames/video):
  1. YOLO26n V6-KD FP32 (768px)
  2. YOLO26n V6-KD FP32 + Stage-2 Micro v2
  3. YOLO26n M3-INT8 (768px) + Stage-2 Micro v2
  4. YOLO26n INT8 (768px) + Stage-2 Micro v2
  5. YOLOv9s (D-Fire, 640px, fire class only)
  6. YOLO12s (D-Fire, 640px, fire class only)
  7. RT-DETR-L (D-Fire, 640px, fire class only)

Protocol B — Full Real-Time FireCCTV4LayerPipeline (fast_edge_cpu() + Stage-2 Micro v2 + DSNT v8b + Layer 4 M-of-N):
  Runs sequentially across ALL 27 videos (cap 1,200 frames/video), NO StaticBgGate (fair zero-shot since
  many FIRESENSE positive clips already burn at frame 0!).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort

ROOT = Path(r"d:\LAB\FireGrounder-V3")
EVAL_DIR = ROOT / "experiments" / "firesense_public_2d_eval"
FIRE_DIR = EVAL_DIR / "data" / "extracted" / "fire"

sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))
from cctv_4layer_pipeline import (
    AdaptiveLayer1Config,
    CameraCalibrationProfile,
    FireCCTV4LayerPipeline,
)
from dsnt_uncertainty import DSNTUncertaintyEstimator
from stage2_roi_verifier import Stage2ContextROIVerifier
from temporal_layer4 import Layer4Config

YOLO_FP32 = ROOT / "experiments" / "cv_book_2d" / "kaggle_v6_12ep_out" / "v6_v5init_output" / "v6_kd_best.onnx"
YOLO_INT8 = ROOT / "experiments" / "cv_book_2d" / "kaggle_v6_12ep_out" / "v6_v5init_output" / "v6_kd_best_int8.onnx"
YOLO_M3_768 = ROOT / "experiments" / "cv_book_2d" / "output" / "mixed_int8_models" / "v6_soup_a50_M3_StemAndHeadFP32.onnx"
YOLO_M3_384 = ROOT / "experiments" / "cv_book_2d" / "output" / "mixed_int8_models" / "v6_soup_a50_384_M3_StemAndHeadFP32.onnx"

YOLOV9S_PT = ROOT / "experiments" / "cv_book_2d" / "kaggle_dfire_out" / "dfire_3detectors" / "yolov9s_best.pt"
YOLO12S_PT = ROOT / "experiments" / "cv_book_2d" / "kaggle_dfire_out" / "dfire_3detectors" / "yolo12s_best.pt"
RTDETR_L_PT = ROOT / "experiments" / "cv_book_2d" / "kaggle_dfire_out" / "dfire_3detectors" / "rtdetr_l_best.pt"

STAGE2_MICRO = ROOT / "models" / "Depth3D_Localizer" / "weights" / "stage2_roi_verifier_micro_v2.onnx"
DSNT_V8B = ROOT / "models" / "Depth3D_Localizer" / "weights" / "v8_dsnt_pw_compact.onnx"
LIFTING_COMPACT = ROOT / "models" / "Depth3D_Localizer" / "weights" / "cctv_lifting_head_ctx_hetero_compact.npz"
CONFORMAL_V2 = ROOT / "models" / "Depth3D_Localizer" / "weights" / "mondrian_conformal_3d_v2.json"

VIDEO_EXTS = (".avi", ".mp4", ".mov", ".mkv", ".wmv", ".mpg", ".mpeg")
MAX_SAMPLED_FRAMES_PER_VID = 40
MAX_FULL_FRAMES_PER_VID = 1200


def discover_videos() -> List[Dict[str, Any]]:
    vids = sorted([p for p in FIRE_DIR.rglob("*") if p.suffix.lower() in VIDEO_EXTS])
    out = []
    for p in vids:
        rel = str(p.relative_to(FIRE_DIR)).replace("\\", "/")
        is_pos = "pos" in rel.lower() and "neg" not in rel.lower()
        cap = cv2.VideoCapture(str(p))
        ok = cap.isOpened()
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if not np.isfinite(fps) or fps < 1.0 or fps > 120.0:
            fps = 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        out.append({
            "path": p,
            "name": p.name,
            "rel": rel,
            "is_pos": is_pos,
            "ok": ok,
            "nf": nf,
            "fps": fps,
            "w": w,
            "h": h,
        })
    return out


def sample_video_frames(videos: List[Dict[str, Any]]) -> Dict[str, List[Tuple[float, np.ndarray]]]:
    sampled: Dict[str, List[Tuple[float, np.ndarray]]] = {}
    for v in videos:
        if not v["ok"]:
            continue
        cap = cv2.VideoCapture(str(v["path"]))
        step = max(1, int(round(v["fps"])))  # ~1 FPS uniform sampling
        frames: List[Tuple[float, np.ndarray]] = []
        fidx = 0
        while len(frames) < MAX_SAMPLED_FRAMES_PER_VID:
            ok, fr = cap.read()
            if not ok:
                break
            if fidx % step == 0:
                frames.append((fidx / v["fps"], fr))
            fidx += 1
        cap.release()
        if frames:
            sampled[v["rel"]] = frames
    return sampled


def yolo_onnx_detect(sess: ort.InferenceSession, img_bgr: np.ndarray, imgsz: int = 768, conf_thr: float = 0.25) -> List[Dict]:
    h0, w0 = img_bgr.shape[:2]
    sc = float(imgsz) / max(h0, w0)
    nw, nh = int(round(w0 * sc)), int(round(h0 * sc))
    rz = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    px, py = (imgsz - nw) // 2, (imgsz - nh) // 2
    canvas[py:py + nh, px:px + nw] = rz
    inp = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32)[None] / 255.0
    out = sess.run(None, {sess.get_inputs()[0].name: inp})[0][0]
    if out.shape[0] < out.shape[1]:
        out = out.T
    dets = []
    for row in out:
        conf = float(row[4])
        if conf < conf_thr:
            continue
        x1, y1, x2, y2 = (float(val) for val in row[:4])
        if x2 <= x1 or y2 <= y1:
            cx, cy, bw, bh = x1, y1, x2, y2
            x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
        x1 = (x1 - px) / sc; x2 = (x2 - px) / sc
        y1 = (y1 - py) / sc; y2 = (y2 - py) / sc
        dets.append({
            "box": [float(np.clip(x1, 0, w0)), float(np.clip(y1, 0, h0)),
                    float(np.clip(x2, 0, w0)), float(np.clip(y2, 0, h0))],
            "conf": conf,
        })
    dets.sort(key=lambda d: -d["conf"])
    return dets


def _score_prob(s2_out: Any) -> float:
    if isinstance(s2_out, dict):
        return float(s2_out.get("prob", 0.0))
    if isinstance(s2_out, (tuple, list)):
        return float(s2_out[0])
    return float(s2_out)


def compute_metrics_from_scores(
    label: str,
    videos: List[Dict[str, Any]],
    scores_by_vid: Dict[str, List[Tuple[float, float]]],
    avg_cpu_ms: float,
    file_mb: float,
    conf_thr: float = 0.25,
) -> Dict[str, Any]:
    tp1 = fp1 = fn1 = tn1 = 0
    tp2 = fp2 = fn2 = tn2 = 0
    pos_fr_hit = pos_fr_tot = 0
    neg_fr_hit = neg_fr_tot = 0
    ttfd_list = []

    for v in videos:
        sc_list = scores_by_vid.get(v["rel"], [])
        if not sc_list:
            continue
        hits = [1 if cf >= conf_thr else 0 for _, cf in sc_list]
        n_hit = sum(hits)
        if v["is_pos"]:
            pos_fr_hit += n_hit
            pos_fr_tot += len(hits)
            if n_hit >= 1:
                tp1 += 1
                ttfd_list.append(next(ts for ts, cf in sc_list if cf >= conf_thr))
            else:
                fn1 += 1
            if n_hit >= 2:
                tp2 += 1
            else:
                fn2 += 1
        else:
            neg_fr_hit += n_hit
            neg_fr_tot += len(hits)
            if n_hit >= 1:
                fp1 += 1
            else:
                tn1 += 1
            if n_hit >= 2:
                fp2 += 1
            else:
                tn2 += 1

    def _pack(tp, fp, fn, tn):
        tot = tp + fp + fn + tn
        acc = 100.0 * (tp + tn) / max(1, tot)
        rec = 100.0 * tp / max(1, tp + fn)
        fpr = 100.0 * fp / max(1, fp + tn)
        prec = 100.0 * tp / max(1, tp + fp)
        f1 = 2.0 * prec * rec / max(1e-6, prec + rec)
        return {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "acc_pct": round(acc, 1),
            "recall_pct": round(rec, 1),
            "fpr_pct": round(fpr, 1),
            "f1_pct": round(f1, 1),
        }

    return {
        "model": label,
        "conf_thr": conf_thr,
        "file_mb": round(file_mb, 2),
        "avg_cpu_ms": round(avg_cpu_ms, 1),
        "video_ge1_hit": _pack(tp1, fp1, fn1, tn1),
        "video_ge2_hits": _pack(tp2, fp2, fn2, tn2),
        "pos_frame_recall_pct": round(100.0 * pos_fr_hit / max(1, pos_fr_tot), 1),
        "neg_frame_fpr_pct": round(100.0 * neg_fr_hit / max(1, neg_fr_tot), 1),
        "median_ttfd_s": round(float(np.median(ttfd_list)), 2) if ttfd_list else None,
        "pos_frames_total": pos_fr_tot,
        "neg_frames_total": neg_fr_tot,
    }


def eval_onnx_protocol_a(
    label: str,
    onnx_path: Path,
    videos: List[Dict[str, Any]],
    sampled: Dict[str, List[Tuple[float, np.ndarray]]],
    stage2: Optional[Stage2ContextROIVerifier] = None,
) -> Tuple[Dict[str, Any], Dict[str, List[Tuple[float, float]]]]:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    first_vid = next(iter(sampled.values()))
    _ = yolo_onnx_detect(sess, first_vid[0][1], imgsz=768, conf_thr=0.25)

    t_tot = 0.0
    n_tot = 0
    scores_by_vid: Dict[str, List[Tuple[float, float]]] = {}
    for v in videos:
        frs = sampled.get(v["rel"], [])
        sc_list = []
        for ts, fr in frs:
            t0 = time.perf_counter()
            dets = yolo_onnx_detect(sess, fr, imgsz=768, conf_thr=0.25)
            cf = 0.0
            if dets:
                if stage2 is not None:
                    p_s2 = _score_prob(stage2.score_roi(fr, dets[0]["box"]))
                    cf = dets[0]["conf"] if p_s2 >= 0.50 else 0.0
                else:
                    cf = dets[0]["conf"]
            t_tot += time.perf_counter() - t0
            n_tot += 1
            sc_list.append((ts, cf))
        scores_by_vid[v["rel"]] = sc_list

    avg_ms = 1000.0 * t_tot / max(1, n_tot)
    fmb = onnx_path.stat().st_size / (1024 * 1024)
    if stage2 is not None:
        fmb += STAGE2_MICRO.stat().st_size / (1024 * 1024)
    res_025 = compute_metrics_from_scores(label, videos, scores_by_vid, avg_ms, fmb, conf_thr=0.25)
    res_050 = compute_metrics_from_scores(label, videos, scores_by_vid, avg_ms, fmb, conf_thr=0.50)
    res_025["at_conf_050"] = {
        "video_ge1_hit": res_050["video_ge1_hit"],
        "video_ge2_hits": res_050["video_ge2_hits"],
        "pos_frame_recall_pct": res_050["pos_frame_recall_pct"],
        "neg_frame_fpr_pct": res_050["neg_frame_fpr_pct"],
    }
    return res_025, scores_by_vid


def eval_ultralytics_protocol_a(
    label: str,
    pt_path: Path,
    videos: List[Dict[str, Any]],
    sampled: Dict[str, List[Tuple[float, np.ndarray]]],
    is_rtdetr: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, List[Tuple[float, float]]]]:
    from ultralytics import RTDETR, YOLO

    model = (RTDETR if is_rtdetr else YOLO)(str(pt_path))
    names = getattr(model, "names", {})
    if isinstance(names, dict):
        fire_ids = {int(k) for k, v in names.items() if "fire" in str(v).lower() or "flame" in str(v).lower()}
    else:
        fire_ids = {i for i, v in enumerate(names) if "fire" in str(v).lower() or "flame" in str(v).lower()}

    first_vid = next(iter(sampled.values()))
    _ = model.predict(first_vid[0][1], imgsz=640, conf=0.25, device="cpu", verbose=False)

    t_tot = 0.0
    n_tot = 0
    scores_by_vid: Dict[str, List[Tuple[float, float]]] = {}
    for v in videos:
        frs = sampled.get(v["rel"], [])
        sc_list = []
        for ts, fr in frs:
            t0 = time.perf_counter()
            rs = model.predict(fr, imgsz=640, conf=0.25, device="cpu", verbose=False)
            t_tot += time.perf_counter() - t0
            n_tot += 1
            cf_max = 0.0
            boxes = rs[0].boxes
            if boxes is not None and len(boxes) > 0:
                for b in boxes:
                    if int(b.cls.item()) in fire_ids:
                        c = float(b.conf.item())
                        if c > cf_max:
                            cf_max = c
            sc_list.append((ts, cf_max))
        scores_by_vid[v["rel"]] = sc_list

    avg_ms = 1000.0 * t_tot / max(1, n_tot)
    fmb = pt_path.stat().st_size / (1024 * 1024)
    res_025 = compute_metrics_from_scores(label, videos, scores_by_vid, avg_ms, fmb, conf_thr=0.25)
    res_050 = compute_metrics_from_scores(label, videos, scores_by_vid, avg_ms, fmb, conf_thr=0.50)
    res_025["at_conf_050"] = {
        "video_ge1_hit": res_050["video_ge1_hit"],
        "video_ge2_hits": res_050["video_ge2_hits"],
        "pos_frame_recall_pct": res_050["pos_frame_recall_pct"],
        "neg_frame_fpr_pct": res_050["neg_frame_fpr_pct"],
    }
    res_025["fire_class_ids"] = sorted(list(fire_ids))
    return res_025, scores_by_vid


def run_protocol_b_full_pipeline(videos: List[Dict[str, Any]]) -> Dict[str, Any]:
    print("\n=== PROTOCOL B: FULL FireCCTV4LayerPipeline (fast_edge_cpu() + Stage-2 + Layer 4 M-of-N) ===")
    tp = fp = fn = tn = 0
    pos_fr_tot = pos_fr_hit = neg_fr_tot = neg_fr_hit = 0
    t_pos = t_neg = 0.0
    f_pos = f_neg = 0
    tiers_tot = {"tier0_skip": 0, "tier1_fast_only": 0, "tier25_dsnt": 0, "tier2_track_roi": 0, "tier2_highres": 0}
    per_video = []
    ttfd_list = []

    dsnt_est = DSNTUncertaintyEstimator(str(DSNT_V8B), refine_blend=1.0, adaptive_scale_gate=True)
    adapt_cfg = AdaptiveLayer1Config.fast_edge_cpu()

    for v in videos:
        if not v["ok"]:
            continue
        cam = CameraCalibrationProfile.from_fov(max(64, v["w"]), max(64, v["h"]), hfov_deg=65.0, height_m=2.5, pitch_deg=18.0)
        pipe = FireCCTV4LayerPipeline(
            onnx_path=YOLO_M3_768,
            fast_onnx_path=YOLO_M3_384,
            fast_imgsz=384,
            imgsz=768,
            camera=cam,
            lifting_weights=LIFTING_COMPACT,
            elevation_prior=None,
            foreground_gate=None,  # Fair zero-shot: many FIRESENSE pos videos burn from frame 0
            roi_verifier_path=STAGE2_MICRO,
            dsnt_estimator=dsnt_est,
            layer4_cfg=Layer4Config(),
            adaptive_cfg=adapt_cfg,
            conformal_calibrator_path=CONFORMAL_V2,
        )
        cap = cv2.VideoCapture(str(v["path"]))
        n_proc = 0
        n_alert = 0
        first_s = None
        t_vid = 0.0
        while n_proc < MAX_FULL_FRAMES_PER_VID:
            ok, fr = cap.read()
            if not ok:
                break
            ts = n_proc / v["fps"]
            t0 = time.perf_counter()
            outs = pipe.process_frame(fr)
            t_vid += time.perf_counter() - t0
            n_proc += 1
            if any(o.alert for o in outs):
                n_alert += 1
                if first_s is None:
                    first_s = round(ts, 2)
        cap.release()
        if n_proc == 0:
            continue

        st = pipe.adaptive_gate.stats if pipe.adaptive_gate is not None else {}
        for tk in tiers_tot:
            tiers_tot[tk] += int(st.get(tk, 0))

        alerted = n_alert >= 1
        if v["is_pos"]:
            pos_fr_tot += n_proc; pos_fr_hit += n_alert
            t_pos += t_vid; f_pos += n_proc
            if alerted:
                tp += 1; ttfd_list.append(first_s)
            else:
                fn += 1
        else:
            neg_fr_tot += n_proc; neg_fr_hit += n_alert
            t_neg += t_vid; f_neg += n_proc
            if alerted: fp += 1
            else: tn += 1

        fps_v = n_proc / max(t_vid, 1e-6)
        per_video.append({
            "rel": v["rel"],
            "is_pos": v["is_pos"],
            "frames": n_proc,
            "alert_frames": n_alert,
            "first_alert_s": first_s,
            "fps": round(fps_v, 2),
        })
        tag = "TP" if (v["is_pos"] and alerted) else ("FN" if v["is_pos"] else ("FP" if alerted else "TN"))
        print(f"  [{tag}] {v['rel']:32s} | {n_proc:4d}f | alerts={n_alert:4d} | first={str(first_s):5s}s | {fps_v:5.1f} FPS")

    tot = tp + fp + fn + tn
    acc = 100.0 * (tp + tn) / max(1, tot)
    rec = 100.0 * tp / max(1, tp + fn)
    fpr = 100.0 * fp / max(1, fp + tn)
    prec = 100.0 * tp / max(1, tp + fp)
    f1 = 2.0 * prec * rec / max(1e-6, prec + rec)
    return {
        "video_level": {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "acc_pct": round(acc, 1), "recall_pct": round(rec, 1), "fpr_pct": round(fpr, 1), "f1_pct": round(f1, 1)},
        "pos_frame_recall_pct": round(100.0 * pos_fr_hit / max(1, pos_fr_tot), 1),
        "neg_frame_fpr_pct": round(100.0 * neg_fr_hit / max(1, neg_fr_tot), 2),
        "median_ttfd_s": round(float(np.median(ttfd_list)), 2) if ttfd_list else None,
        "fps_positive": round(f_pos / max(t_pos, 1e-6), 2),
        "fps_negative": round(f_neg / max(t_neg, 1e-6), 2),
        "fps_overall": round((f_pos + f_neg) / max(t_pos + t_neg, 1e-6), 2),
        "total_frames_processed": f_pos + f_neg,
        "tier_breakdown": tiers_tot,
        "per_video": per_video,
    }


def make_chart(proto_a: List[Dict[str, Any]], proto_b: Dict[str, Any], out_png: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.8), dpi=150, gridspec_kw={"width_ratios": [1.35, 1.0]})

    labels = [r["model"] for r in proto_a] + ["4L v2 Full Cascade\n(fast_edge_cpu + L4)"]
    accs = [r["video_ge2_hits"]["acc_pct"] for r in proto_a] + [proto_b["video_level"]["acc_pct"]]
    recs = [r["video_ge2_hits"]["recall_pct"] for r in proto_a] + [proto_b["video_level"]["recall_pct"]]
    fprs = [r["video_ge2_hits"]["fpr_pct"] for r in proto_a] + [proto_b["video_level"]["fpr_pct"]]

    x = np.arange(len(labels))
    w = 0.25
    b1 = ax1.bar(x - w, accs, w, label="Video Accuracy (%)", color="#16a34a")
    b2 = ax1.bar(x, recs, w, label="Event Recall (%)", color="#2563eb")
    b3 = ax1.bar(x + w, fprs, w, label="Video False Alarm FPR (%)", color="#ef4444")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.2, rotation=90)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=22, ha="right", fontsize=7.6)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Tỉ lệ (%)")
    ax1.set_title("1. FIRESENSE (27 video công khai, 100% Zero-Shot): Video-Level (≥2 hits / L4)", fontsize=9.8, fontweight="bold")
    ax1.legend(fontsize=7.6, loc="upper right")
    ax1.grid(axis="y", alpha=0.28)

    # Panel 2: Negative Frame FPR vs CPU ms/frame (log scale for speed!)
    fps_b_ms = 1000.0 / max(proto_b["fps_overall"], 0.1)
    pts = [(r["model"], r["avg_cpu_ms"], r["neg_frame_fpr_pct"], "#2563eb") for r in proto_a]
    pts.append(("4L v2 Full Cascade", fps_b_ms, proto_b["neg_frame_fpr_pct"], "#16a34a"))
    for name, ms, nfpr, col in pts:
        ax2.scatter([ms], [nfpr], s=110 if col == "#16a34a" else 75, color=col, edgecolors="black", linewidth=0.7, zorder=4)
        dx, dy = 6, 4
        if "M3-INT8" in name: dy = -12
        elif "FP32 + S2" in name: dy = 8
        elif "YOLOv9s" in name: dy = -12
        ax2.annotate(f"{name}\n({ms:.0f} ms, FPR={nfpr:.1f}%)", (ms, nfpr), xytext=(dx, dy), textcoords="offset points", fontsize=6.4)
    ax2.set_xscale("log")
    ax2.set_xlabel("Độ trễ trung bình mỗi frame trên CPU (ms, thang log)")
    ax2.set_ylabel("Tỉ lệ báo giả khung hình video âm (%)")
    ax2.set_title("2. Đánh đổi Tốc độ CPU vs Báo giả khung âm (FIRESENSE Zero-Shot)", fontsize=9.8, fontweight="bold")
    ax2.grid(True, which="both", alpha=0.28)

    plt.tight_layout()
    fig.savefig(str(out_png), bbox_inches="tight")
    plt.close(fig)


def main():
    t0_all = time.perf_counter()
    videos = discover_videos()
    pos_v = [v for v in videos if v["is_pos"] and v["ok"]]
    neg_v = [v for v in videos if not v["is_pos"] and v["ok"]]
    print(f"=== FIRESENSE 100% ZERO-SHOT PUBLIC BENCHMARK: {len(pos_v)} POS + {len(neg_v)} NEG = {len(pos_v)+len(neg_v)} VIDEOS ===")

    sampled = sample_video_frames(videos)
    n_pos_f = sum(len(sampled.get(v["rel"], [])) for v in pos_v)
    n_neg_f = sum(len(sampled.get(v["rel"], [])) for v in neg_v)
    print(f"Protocol A sampled (1 FPS, cap {MAX_SAMPLED_FRAMES_PER_VID}/vid): {n_pos_f} pos frames + {n_neg_f} neg frames = {n_pos_f+n_neg_f} total")

    s2_micro = Stage2ContextROIVerifier(str(STAGE2_MICRO))
    proto_a: List[Dict[str, Any]] = []

    print("\n=== PROTOCOL A: STANDARDIZED ZERO-SHOT COMPARISON (conf >= 0.25) ===")
    for lbl, pth, s2 in [
        ("YOLO26n V6-KD FP32", YOLO_FP32, None),
        ("YOLO26n FP32 + S2", YOLO_FP32, s2_micro),
        ("YOLO26n M3-INT8 + S2", YOLO_M3_768, s2_micro),
        ("YOLO26n INT8 + S2", YOLO_INT8, s2_micro),
    ]:
        r, _ = eval_onnx_protocol_a(lbl, pth, videos, sampled, stage2=s2)
        proto_a.append(r)
        g2 = r["video_ge2_hits"]
        print(f"  {lbl:22s} | {r['avg_cpu_ms']:6.1f}ms | >=2h Acc={g2['acc_pct']:5.1f}% Rec={g2['recall_pct']:5.1f}% FPR={g2['fpr_pct']:5.1f}% F1={g2['f1_pct']:5.1f}% | NegFrFPR={r['neg_frame_fpr_pct']:4.1f}% | TTFD={r['median_ttfd_s']}s")

    for lbl, pth, is_rt in [
        ("YOLOv9s (D-Fire)", YOLOV9S_PT, False),
        ("YOLO12s (D-Fire)", YOLO12S_PT, False),
        ("RT-DETR-L (D-Fire)", RTDETR_L_PT, True),
    ]:
        r, _ = eval_ultralytics_protocol_a(lbl, pth, videos, sampled, is_rtdetr=is_rt)
        proto_a.append(r)
        g2 = r["video_ge2_hits"]
        print(f"  {lbl:22s} | {r['avg_cpu_ms']:6.1f}ms | >=2h Acc={g2['acc_pct']:5.1f}% Rec={g2['recall_pct']:5.1f}% FPR={g2['fpr_pct']:5.1f}% F1={g2['f1_pct']:5.1f}% | NegFrFPR={r['neg_frame_fpr_pct']:4.1f}% | TTFD={r['median_ttfd_s']}s")

    proto_b = run_protocol_b_full_pipeline(videos)
    vl = proto_b["video_level"]
    print(f"\n  [PROTOCOL B SUMMARY] Acc={vl['acc_pct']}% | Rec={vl['recall_pct']}% ({vl['tp']}/{vl['tp']+vl['fn']}) | FPR={vl['fpr_pct']}% ({vl['fp']}/{vl['fp']+vl['tn']}) | F1={vl['f1_pct']}% | NegFrFPR={proto_b['neg_frame_fpr_pct']}% | FPS={proto_b['fps_overall']} (pos={proto_b['fps_positive']}, neg={proto_b['fps_negative']})")

    out_png = EVAL_DIR / "firesense_27videos_comparison.png"
    make_chart(proto_a, proto_b, out_png)

    out_json = {
        "dataset": "FIRESENSE (Zenodo 836749 / Kaggle chrisfilo/firesense)",
        "protocol_a_note": f"100% zero-shot, 1 FPS uniform sampling capped at {MAX_SAMPLED_FRAMES_PER_VID} frames/video, D-Fire models filtered to fire class only.",
        "protocol_b_note": f"Full sequential FireCCTV4LayerPipeline (fast_edge_cpu() + Stage-2 Micro v2 + DSNT v8b + Layer 4 M-of-N), cap {MAX_FULL_FRAMES_PER_VID} frames/video, NO StaticBgGate.",
        "n_pos_videos": len(pos_v),
        "n_neg_videos": len(neg_v),
        "elapsed_s": round(time.perf_counter() - t0_all, 2),
        "protocol_a": proto_a,
        "protocol_b_full_pipeline": proto_b,
    }
    json_path = EVAL_DIR / "firesense_27videos_benchmark.json"
    json_path.write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE in {time.perf_counter() - t0_all:.1f}s\nSAVED: {json_path}\nSAVED: {out_png}")


if __name__ == "__main__":
    main()

"""
Verify V6-KD (from V5) in the full 4-Layer Pipeline:
1. 3D End-to-End CCTV Benchmark (144 frames of synthetic_fire_3d_v3) for V6-KD FP32 & V6-KD INT8
   (comparing conf=0.50 and conf=0.35 with TemporalFireConfirmGate policies).
2. 2D White-Light Filter + Lower Conf (conf=0.35) test on Gold-93 + 448 Indoor Negatives for V6-KD FP32.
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
sys.path.insert(0, str(ROOT / "experiments" / "cv_book_2d"))
from v5_realtime_optimized import (
    V5OnnxPoseDetector,
    benchmark_3d_temporal,
)
from benchmark_v6_gold93 import load_benchmark_data, build_summary

V6_DIR = ROOT / "experiments/cv_book_2d/kaggle_v6_v5init_out/v6_v5init_output"
V6_FP32_ONNX = V6_DIR / "v6_kd_best.onnx"
V6_INT8_ONNX = V6_DIR / "v6_kd_best_int8.onnx"
OUT_JSON = ROOT / "experiments/cv_book_2d/output/v6_4layer_verification.json"


def is_static_white_light_fp(img_bgr: np.ndarray, box_xyxy: List[float]) -> bool:
    """Reject non-IR tiny/white-LED false positives that have near-zero warm fire pixels."""
    h, w = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    if float(hsv[..., 1].mean()) < 15.0:
        return False  # Preserve grayscale/IR night scenes
    x1, y1, x2, y2 = [max(0, int(round(v))) for v in box_xyxy]
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return False
    crop = hsv[y1:y2, x1:x2]
    hue, sat, val = crop[..., 0], crop[..., 1], crop[..., 2]
    warm_ratio = float((((hue <= 25) | (hue >= 160)) & (sat >= 40) & (val >= 80)).mean())
    bright_white = float(((sat < 35) & (val > 210)).mean())
    return warm_ratio < 0.02 and bright_white > 0.10


def eval_2d_pipeline_tuning(onnx_path: Path) -> Dict:
    gold_recs, neg_paths = load_benchmark_data()
    det = V5OnnxPoseDetector(onnx_path, imgsz=768, num_threads=4)
    neg_img_dir = ROOT / "datasets/dataset_fire_pose_run4/test/images"

    # Evaluate conf=0.35 & conf=0.50 with & without white-light filter in one pass
    configs = {
        "conf=0.50 (raw)": {"thr": 0.50, "wl": False, "tp": 0, "fp": 0, "errs": []},
        "conf=0.50 + white_filter": {"thr": 0.50, "wl": True, "tp": 0, "fp": 0, "errs": []},
        "conf=0.35 (raw)": {"thr": 0.35, "wl": False, "tp": 0, "fp": 0, "errs": []},
        "conf=0.35 + white_filter": {"thr": 0.35, "wl": True, "tp": 0, "fp": 0, "errs": []},
    }

    for rec in gold_recs:
        p = Path(rec["image_path"])
        if not p.exists():
            p = neg_img_dir / rec["filename"]
        img = cv2.imread(str(p))
        preds = det.predict(img, conf_thr=0.35)
        gt = rec["fire_base_px"]
        for c in configs.values():
            valid = [d for d in preds if d.conf >= c["thr"] and (not c["wl"] or not is_static_white_light_fp(img, d.box_xyxy))]
            if valid:
                c["tp"] += 1
                best = valid[0]
                c["errs"].append(float(np.hypot(best.kx - gt[0], best.ky - gt[1])))

    for p in neg_paths:
        img = cv2.imread(str(p))
        preds = det.predict(img, conf_thr=0.35)
        for c in configs.values():
            valid = [d for d in preds if d.conf >= c["thr"] and (not c["wl"] or not is_static_white_light_fp(img, d.box_xyxy))]
            if valid:
                c["fp"] += 1

    summary = {}
    for name, c in configs.items():
        tp, fp = c["tp"], c["fp"]
        rec50 = tp / len(gold_recs) * 100.0
        fpr = fp / len(neg_paths) * 100.0
        prec = tp / (tp + fp) * 100.0 if (tp + fp) else 100.0
        f1 = 2 * prec * rec50 / (prec + rec50) if (prec + rec50) else 0.0
        summary[name] = {
            "recall_pct": round(rec50, 2),
            "tp": tp,
            "fp": fp,
            "fpr_pct": round(fpr, 2),
            "precision_pct": round(prec, 2),
            "f1_pct": round(f1, 2),
            "mae_px": round(float(np.mean(c["errs"])), 2) if c["errs"] else None,
            "med_px": round(float(np.median(c["errs"])), 2) if c["errs"] else None,
        }
        print(
            f"  [2D {name:24s}] Rec={summary[name]['recall_pct']:5.2f}% ({tp}/93) | "
            f"FP={fp:2d}/448 ({summary[name]['fpr_pct']:4.2f}%) | "
            f"Prec={summary[name]['precision_pct']:5.2f}% | F1={summary[name]['f1_pct']:5.2f}% | "
            f"MAE={summary[name]['mae_px']}px (Med {summary[name]['med_px']}px)",
            flush=True,
        )
    return summary


def main():
    print("=== Step 1: 3D End-to-End CCTV Benchmark (144 frames) ===", flush=True)
    res_3d_fp32 = benchmark_3d_temporal(V6_FP32_ONNX, "V6-KD FP32 -> 3D")
    res_3d_int8 = benchmark_3d_temporal(V6_INT8_ONNX, "V6-KD INT8 -> 3D")

    print("\n=== Step 2: 2D Threshold + White-Light Filter on Gold-93 & 448 Negatives (V6-KD FP32) ===", flush=True)
    res_2d = eval_2d_pipeline_tuning(V6_FP32_ONNX)

    report = {
        "3d_end_to_end": {
            "v6_kd_fp32": res_3d_fp32,
            "v6_kd_int8": res_3d_int8,
        },
        "2d_pipeline_tuning_fp32": res_2d,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

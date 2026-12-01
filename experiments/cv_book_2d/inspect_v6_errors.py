"""
Inspect exact remaining errors of V6-KD (from V5) vs V5 FP32:
1. Missed Gold-93 images (@0.50 and @0.25)
2. Gold-93 images with BASE keypoint error > 30 px
3. False positives on 448 indoor negatives (@0.50)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np

ROOT = Path(r"d:\LAB\FireGrounder-V3")
sys.path.insert(0, str(ROOT / "experiments" / "cv_book_2d"))
from v5_realtime_optimized import V5OnnxPoseDetector
from benchmark_v6_gold93 import load_benchmark_data

V6_ONNX = ROOT / "experiments/cv_book_2d/kaggle_v6_v5init_out/v6_v5init_output/v6_kd_best.onnx"
V5_ONNX = ROOT / "experiments/cv_book_2d/kaggle_v5_out/v5_output/v5_best.onnx"
OUT_JSON = ROOT / "experiments/cv_book_2d/output/v6_error_audit.json"


def image_stats(img_bgr: np.ndarray, box=None) -> Dict:
    h, w = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mean_sat = float(hsv[..., 1].mean())
    mean_val = float(hsv[..., 2].mean())
    is_ir = mean_sat < 15.0
    info = {
        "img_wh": [w, h],
        "mean_sat": round(mean_sat, 1),
        "mean_val": round(mean_val, 1),
        "is_ir_or_gray": is_ir,
    }
    if box is not None:
        x1, y1, x2, y2 = [max(0, int(round(v))) for v in box]
        x2, y2 = min(w, x2), min(h, y2)
        if x2 > x1 and y2 > y1:
            crop_hsv = hsv[y1:y2, x1:x2]
            hue = crop_hsv[..., 0]
            sat = crop_hsv[..., 1]
            val = crop_hsv[..., 2]
            # Red/orange/yellow fire hues in OpenCV HSV: H<=25 or H>=160
            warm_ratio = float((((hue <= 25) | (hue >= 160)) & (sat >= 40) & (val >= 80)).mean())
            bright_white = float(((sat < 35) & (val > 210)).mean())
            info["roi_wh"] = [x2 - x1, y2 - y1]
            info["roi_area_pct"] = round((x2 - x1) * (y2 - y1) / (w * h) * 100.0, 2)
            info["roi_warm_pct"] = round(warm_ratio * 100.0, 1)
            info["roi_bright_white_pct"] = round(bright_white * 100.0, 1)
    return info


def main():
    gold_recs, neg_paths = load_benchmark_data()
    det_v6 = V5OnnxPoseDetector(V6_ONNX, imgsz=768, num_threads=4)
    det_v5 = V5OnnxPoseDetector(V5_ONNX, imgsz=768, num_threads=4)
    neg_img_dir = ROOT / "datasets/dataset_fire_pose_run4/test/images"

    missed_gold = []
    high_err_gold = []

    for rec in gold_recs:
        p = Path(rec["image_path"])
        if not p.exists():
            p = neg_img_dir / rec["filename"]
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        preds6 = det_v6.predict(img, conf_thr=0.10)
        best6 = preds6[0] if preds6 else None
        conf6 = round(best6.conf, 3) if best6 else 0.0
        gt = rec["fire_base_px"]
        gt_box = rec.get("bbox_xyxy")

        if conf6 < 0.50:
            preds5 = det_v5.predict(img, conf_thr=0.10)
            conf5 = round(preds5[0].conf, 3) if preds5 else 0.0
            stats = image_stats(img, gt_box)
            missed_gold.append({
                "filename": rec["filename"],
                "v6_conf": conf6,
                "v5_conf": conf5,
                "gt_base_px": [round(gt[0], 1), round(gt[1], 1)],
                **stats,
            })
        else:
            err6 = float(np.hypot(best6.kx - gt[0], best6.ky - gt[1]))
            if err6 > 30.0:
                preds5 = det_v5.predict(img, conf_thr=0.50)
                err5 = round(float(np.hypot(preds5[0].kx - gt[0], preds5[0].ky - gt[1])), 1) if preds5 else None
                stats = image_stats(img, best6.box_xyxy)
                high_err_gold.append({
                    "filename": rec["filename"],
                    "v6_conf": conf6,
                    "v6_err_px": round(err6, 1),
                    "v5_err_px": err5,
                    "v6_base": [round(best6.kx, 1), round(best6.ky, 1)],
                    "gt_base": [round(gt[0], 1), round(gt[1], 1)],
                    "pred_box": [round(v, 1) for v in best6.box_xyxy],
                    **stats,
                })

    fp_negs = []
    for p in neg_paths:
        img = cv2.imread(str(p))
        preds6 = det_v6.predict(img, conf_thr=0.50)
        if preds6:
            best6 = preds6[0]
            preds5 = det_v5.predict(img, conf_thr=0.25)
            conf5 = round(preds5[0].conf, 3) if preds5 else 0.0
            stats = image_stats(img, best6.box_xyxy)
            fp_negs.append({
                "filename": p.name,
                "v6_conf": round(best6.conf, 3),
                "v5_conf": conf5,
                "pred_box": [round(v, 1) for v in best6.box_xyxy],
                **stats,
            })

    report = {
        "missed_gold_at_050": missed_gold,
        "high_err_over_30px": sorted(high_err_gold, key=lambda x: -x["v6_err_px"]),
        "false_positives_at_050": sorted(fp_negs, key=lambda x: -x["v6_conf"]),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== MISSED GOLD @0.50 ({len(missed_gold)}/93) ===")
    for m in missed_gold:
        print(m)
    print(f"\n=== HIGH BASE ERROR >30px ({len(high_err_gold)}/87) ===")
    for e in report["high_err_over_30px"]:
        print(e)
    print(f"\n=== FALSE POSITIVES @0.50 ({len(fp_negs)}/448) ===")
    for f in report["false_positives_at_050"]:
        print(f)
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

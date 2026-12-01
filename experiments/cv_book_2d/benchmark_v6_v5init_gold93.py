"""
Benchmark V6-KD (fine-tuned from V5, CWD=0.25, 3 epochs) on 93 Gold + 448 Indoor Negatives,
and merge into v6_gold93_benchmark.json for direct comparison against V5 and V6 (from V3).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import List

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np

ROOT = Path(r"d:\LAB\FireGrounder-V3")
sys.path.insert(0, str(ROOT / "experiments" / "cv_book_2d"))
from v5_realtime_optimized import V5OnnxPoseDetector
from benchmark_v6_gold93 import load_benchmark_data, build_summary

V6_V5INIT_ONNX = ROOT / "experiments/cv_book_2d/kaggle_v6_v5init_out/v6_v5init_output/v6_kd_best.onnx"
OUT_JSON = ROOT / "experiments/cv_book_2d/output/v6_gold93_benchmark.json"


def main():
    gold_recs, neg_paths = load_benchmark_data()
    print(f"Loaded {len(gold_recs)} Gold images + {len(neg_paths)} Indoor Negatives", flush=True)

    det = V5OnnxPoseDetector(V6_V5INIT_ONNX, imgsz=768, num_threads=4)

    # Latency benchmark (10 runs after 2 warmup on 720p dummy)
    dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
    for _ in range(2):
        det.predict(dummy, conf_thr=0.50)
    t0 = time.perf_counter()
    for _ in range(10):
        det.predict(dummy, conf_thr=0.50)
    lat_ms = (time.perf_counter() - t0) / 10.0 * 1000.0
    print(f"V6-KD (from V5) CPU latency (1280x720): {lat_ms:.1f} ms ({1000.0/lat_ms:.2f} FPS)", flush=True)

    # 93 Gold
    tp_025 = tp_050 = 0
    errs_050: List[float] = []
    neg_img_dir = ROOT / "datasets/dataset_fire_pose_run4/test/images"

    for i, rec in enumerate(gold_recs, 1):
        p = Path(rec["image_path"])
        if not p.exists():
            p = neg_img_dir / rec["filename"]
        img = cv2.imread(str(p))
        preds = det.predict(img, conf_thr=0.25)
        if preds:
            tp_025 += 1
            best = preds[0]
            if best.conf >= 0.50:
                tp_050 += 1
                gt = rec["fire_base_px"]
                errs_050.append(float(np.hypot(best.kx - gt[0], best.ky - gt[1])))
        if i % 30 == 0 or i == len(gold_recs):
            print(f"  Gold progress: {i}/{len(gold_recs)} (TP@0.50={tp_050})", flush=True)

    # 448 Indoor Negatives
    fp_025 = fp_050 = 0
    for i, p in enumerate(neg_paths, 1):
        img = cv2.imread(str(p))
        preds = det.predict(img, conf_thr=0.25)
        if preds:
            fp_025 += 1
            if preds[0].conf >= 0.50:
                fp_050 += 1
        if i % 100 == 0 or i == len(neg_paths):
            print(f"  Neg progress: {i}/{len(neg_paths)} (FP@0.50={fp_050})", flush=True)

    res_new = build_summary(
        "V6-KD (from V5)",
        V6_V5INIT_ONNX.stat().st_size / 1e6,
        lat_ms,
        tp_025,
        tp_050,
        len(gold_recs),
        fp_025,
        fp_050,
        len(neg_paths),
        errs_050,
    )

    existing = []
    if OUT_JSON.exists():
        existing = [r for r in json.loads(OUT_JSON.read_text(encoding="utf-8")) if r.get("name") != "V6-KD (from V5)"]
    existing.append(res_new)
    OUT_JSON.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    print("\n=== SUMMARY ===")
    for r in existing:
        print(
            f"[{r['name']:20s}] Size={r['size_mb']:5.2f}MB | CPU={r['cpu_ms']:5.1f}ms | "
            f"Rec@0.50={r['gold93_recall_050_pct']:5.2f}% ({r['gold93_tp_050']}/93) | "
            f"FP@0.50={r['neg448_fp_050']:2d}/448 ({r['neg448_fpr_050_pct']:.2f}%) | "
            f"Prec={r['precision_050_pct']:5.2f}% | F1={r['f1_050_pct']:5.2f}% | "
            f"MAE={r['base_mae_050_px']}px | Med={r['base_med_050_px']}px"
        )
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

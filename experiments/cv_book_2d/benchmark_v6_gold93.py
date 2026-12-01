"""
Benchmark V6 (Student KD Raw & Student KD + Sub-Pixel DSNT Refiner) in a single pass
on the 93 Gold real-fire images + 448 indoor negative images (541 total),
and compare directly against saved V5 (FP32 / INT8) metrics.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(r"d:\LAB\FireGrounder-V3")
sys.path.insert(0, str(ROOT / "experiments" / "cv_book_2d"))
from v5_realtime_optimized import V5OnnxPoseDetector, PoseDetection

V6_DIR = ROOT / "experiments/cv_book_2d/kaggle_v6_out/v6_output"
V5_BENCH_JSON = ROOT / "experiments/cv_book_2d/output/v5_optimized_int8_temporal.json"
DS_RUN4 = ROOT / "datasets/dataset_fire_pose_run4"
GOLD_JSON = ROOT / "output/gold_100_clean.json"
OUT_JSON = ROOT / "experiments/cv_book_2d/output/v6_gold93_benchmark.json"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)


class DSNTOnnxRefiner:
    """Pure ONNX Runtime wrapper for V6 Sub-Pixel DSNT Keypoint Refiner."""

    def __init__(self, onnx_path: Path | str, crop_size: int = 128, max_shift_px: float = 45.0, min_peak: float = 0.03):
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 4
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.crop_size = crop_size
        self.max_shift_px = max_shift_px
        self.min_peak = min_peak

    @staticmethod
    def roi_bounds(width: int, height: int, cx: float, cy: float, bw: float, bh: float, pad: float = 0.30):
        side = max(max(bw, bh) * (1.0 + 2.0 * pad), 48.0)
        x1 = max(0, round(cx - side / 2))
        y1 = max(0, round(cy - side / 2))
        x2 = min(width, round(cx + side / 2))
        y2 = min(height, round(cy + side / 2))
        return (x1, y1, x2, y2) if x2 > x1 + 4 and y2 > y1 + 4 else None

    def refine(self, img_bgr: np.ndarray, det: PoseDetection) -> Tuple[float, float, bool]:
        h, w = img_bgr.shape[:2]
        x1, y1, x2, y2 = det.box_xyxy
        bounds = self.roi_bounds(w, h, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, 0.30)
        if bounds is None:
            return det.kx, det.ky, False
        left, top, right, bottom = bounds
        bgr = cv2.resize(img_bgr[top:bottom, left:right], (self.crop_size, self.crop_size), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        chw = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        coords, _, peak = self.sess.run(None, {self.input_name: chw})
        rx = left + float(coords[0, 0]) * (right - left)
        ry = top + float(coords[0, 1]) * (bottom - top)
        if float(peak[0]) >= self.min_peak and math.dist((rx, ry), (det.kx, det.ky)) <= self.max_shift_px:
            return (det.kx + rx) / 2.0, (det.ky + ry) / 2.0, True
        return det.kx, det.ky, False


def load_benchmark_data():
    gold_raw = json.loads(GOLD_JSON.read_text(encoding="utf-8"))
    gold_recs = gold_raw["records"] if isinstance(gold_raw, dict) else gold_raw

    neg_img_dir = DS_RUN4 / "test/images"
    neg_lbl_dir = DS_RUN4 / "test/labels"
    neg_paths = []
    for lp in sorted(neg_lbl_dir.glob("*.txt")):
        if lp.stat().st_size == 0:
            ip = neg_img_dir / f"{lp.stem}.jpg"
            if ip.exists():
                neg_paths.append(ip)
    return gold_recs, neg_paths


def build_summary(name, size_mb, cpu_ms, tp_025, tp_050, n_gold, fp_025, fp_050, n_neg, errs_050, dsnt_applied=None):
    rec50 = tp_050 / n_gold * 100.0
    fpr50 = fp_050 / n_neg * 100.0
    prec50 = tp_050 / (tp_050 + fp_050) * 100.0 if (tp_050 + fp_050) else 100.0
    f1_50 = 2 * prec50 * rec50 / (prec50 + rec50) if (prec50 + rec50) else 0.0
    return {
        "name": name,
        "size_mb": round(size_mb, 2),
        "cpu_ms": round(cpu_ms, 1),
        "cpu_fps": round(1000.0 / cpu_ms, 2),
        "gold93_recall_025_pct": round(tp_025 / n_gold * 100.0, 2),
        "gold93_tp_025": tp_025,
        "gold93_recall_050_pct": round(rec50, 2),
        "gold93_tp_050": tp_050,
        "neg448_fp_025": fp_025,
        "neg448_fp_050": fp_050,
        "neg448_fpr_050_pct": round(fpr50, 2),
        "precision_050_pct": round(prec50, 2),
        "f1_050_pct": round(f1_50, 2),
        "base_mae_050_px": round(float(np.mean(errs_050)), 2) if errs_050 else None,
        "base_med_050_px": round(float(np.median(errs_050)), 2) if errs_050 else None,
        "base_p95_050_px": round(float(np.percentile(errs_050, 95)), 2) if errs_050 else None,
        "pck25_pct": round(sum(e <= 25 for e in errs_050) / len(errs_050) * 100.0, 1) if errs_050 else None,
        "pck50_pct": round(sum(e <= 50 for e in errs_050) / len(errs_050) * 100.0, 1) if errs_050 else None,
        "dsnt_applied": dsnt_applied,
    }


def main():
    gold_recs, neg_paths = load_benchmark_data()
    print(f"Loaded {len(gold_recs)} Gold images + {len(neg_paths)} Indoor Negatives", flush=True)

    v6_onnx = V6_DIR / "v6_kd_best.onnx"
    v6_dsnt = V6_DIR / "v6_dsnt_refiner.onnx"
    det = V5OnnxPoseDetector(v6_onnx, imgsz=768, num_threads=4)
    refiner = DSNTOnnxRefiner(v6_dsnt)

    # Latency benchmark (10 runs after 2 warmup)
    dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
    for _ in range(2):
        det.predict(dummy, conf_thr=0.50)
    t0 = time.perf_counter()
    for _ in range(10):
        det.predict(dummy, conf_thr=0.50)
    lat_ms = (time.perf_counter() - t0) / 10.0 * 1000.0
    print(f"V6 Student KD CPU latency (1280x720): {lat_ms:.1f} ms ({1000.0/lat_ms:.2f} FPS)", flush=True)

    # Single pass on 93 Gold
    tp_025 = tp_050 = dsnt_applied = 0
    raw_errs: List[float] = []
    dsnt_errs: List[float] = []
    refine_ms: List[float] = []
    neg_img_dir = DS_RUN4 / "test/images"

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
                raw_errs.append(float(np.hypot(best.kx - gt[0], best.ky - gt[1])))
                tr0 = time.perf_counter()
                rx, ry, applied = refiner.refine(img, best)
                refine_ms.append((time.perf_counter() - tr0) * 1000.0)
                if applied:
                    dsnt_applied += 1
                dsnt_errs.append(float(np.hypot(rx - gt[0], ry - gt[1])))
        if i % 30 == 0 or i == len(gold_recs):
            print(f"  Gold progress: {i}/{len(gold_recs)} (TP@0.50={tp_050})", flush=True)

    # Single pass on 448 Indoor Negatives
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

    avg_ref_ms = float(np.mean(refine_ms)) if refine_ms else 0.0
    v6_raw_mb = v6_onnx.stat().st_size / 1e6
    v6_dsnt_mb = v6_dsnt.stat().st_size / 1e6

    res_raw = build_summary(
        "V6 Student KD (Raw)", v6_raw_mb, lat_ms,
        tp_025, tp_050, len(gold_recs), fp_025, fp_050, len(neg_paths), raw_errs
    )
    res_dsnt = build_summary(
        "V6 KD + DSNT", v6_raw_mb + v6_dsnt_mb, lat_ms + avg_ref_ms,
        tp_025, tp_050, len(gold_recs), fp_025, fp_050, len(neg_paths), dsnt_errs, dsnt_applied=dsnt_applied
    )

    results = []
    if V5_BENCH_JSON.exists():
        v5_data = json.loads(V5_BENCH_JSON.read_text(encoding="utf-8")).get("2d_benchmark", {})
        if "fp32" in v5_data:
            results.append(v5_data["fp32"])
        if "int8" in v5_data:
            results.append(v5_data["int8"])
    results.extend([res_raw, res_dsnt])

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    for r in results:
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

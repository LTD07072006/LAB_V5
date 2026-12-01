"""
Static INT8 QDQ Quantization for V6-KD (from V5) ONNX model (`v6_kd_best.onnx`),
calibrated strictly on 40 train images (25 pos + 15 neg), protecting output head nodes in FP32,
followed by full benchmark on 93 Gold + 448 Indoor Negatives.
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
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)

ROOT = Path(r"d:\LAB\FireGrounder-V3")
sys.path.insert(0, str(ROOT / "experiments" / "cv_book_2d"))
from v5_realtime_optimized import V5OnnxPoseDetector, letterbox
from benchmark_v6_gold93 import load_benchmark_data, build_summary

V6_DIR = ROOT / "experiments/cv_book_2d/kaggle_v6_v5init_out/v6_v5init_output"
V6_FP32_ONNX = V6_DIR / "v6_kd_best.onnx"
V6_INT8_ONNX = V6_DIR / "v6_kd_best_int8.onnx"
DS_RUN4 = ROOT / "datasets/dataset_fire_pose_run4"
OUT_JSON = ROOT / "experiments/cv_book_2d/output/v6_gold93_benchmark.json"


class FireCalibReader(CalibrationDataReader):
    def __init__(self, image_paths: List[Path], input_name: str, imgsz: int = 768):
        self.image_paths = image_paths
        self.input_name = input_name
        self.imgsz = imgsz
        self._idx = 0

    def get_next(self):
        if self._idx >= len(self.image_paths):
            return None
        img = cv2.imread(str(self.image_paths[self._idx]))
        self._idx += 1
        inp, _, _ = letterbox(img, self.imgsz)
        return {self.input_name: inp}


def quantize_v6():
    tr_img_dir = DS_RUN4 / "train/images"
    tr_lbl_dir = DS_RUN4 / "train/labels"
    pos_imgs, neg_imgs = [], []
    for l in sorted(tr_lbl_dir.glob("*.txt")):
        ip = tr_img_dir / f"{l.stem}.jpg"
        if ip.exists():
            (neg_imgs if l.stat().st_size == 0 else pos_imgs).append(ip)

    rng = np.random.default_rng(42)
    rng.shuffle(pos_imgs)
    rng.shuffle(neg_imgs)
    calib_imgs = pos_imgs[:25] + neg_imgs[:15]
    print(f"Calibration set: {len(calib_imgs)} train images (25 pos + 15 neg)", flush=True)

    model_proto = onnx.load(str(V6_FP32_ONNX))
    all_nodes = [n.name for n in model_proto.graph.node]
    nodes_to_exclude = [
        n for n in all_nodes[-30:]
        if any(k in n for k in ["Conv", "Add", "Mul", "Sub", "Div", "Concat", "Sigmoid"])
    ]
    print(f"Total nodes={len(all_nodes)}, excluding {len(nodes_to_exclude)} head nodes from INT8.", flush=True)

    sess_tmp = ort.InferenceSession(str(V6_FP32_ONNX), providers=["CPUExecutionProvider"])
    inp_name = sess_tmp.get_inputs()[0].name
    del sess_tmp

    reader = FireCalibReader(calib_imgs, inp_name, imgsz=768)
    t0 = time.perf_counter()
    quantize_static(
        model_input=str(V6_FP32_ONNX),
        model_output=str(V6_INT8_ONNX),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        nodes_to_exclude=nodes_to_exclude,
    )
    q_sec = time.perf_counter() - t0
    fp32_mb = V6_FP32_ONNX.stat().st_size / 1e6
    int8_mb = V6_INT8_ONNX.stat().st_size / 1e6
    print(f"Quantized in {q_sec:.1f}s: FP32={fp32_mb:.2f} MB -> INT8={int8_mb:.2f} MB ({fp32_mb/int8_mb:.2f}x smaller)", flush=True)


def benchmark_int8():
    gold_recs, neg_paths = load_benchmark_data()
    det = V5OnnxPoseDetector(V6_INT8_ONNX, imgsz=768, num_threads=4)

    dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
    for _ in range(2):
        det.predict(dummy, conf_thr=0.50)
    t0 = time.perf_counter()
    for _ in range(10):
        det.predict(dummy, conf_thr=0.50)
    lat_ms = (time.perf_counter() - t0) / 10.0 * 1000.0
    print(f"V6-KD INT8 CPU latency (1280x720): {lat_ms:.1f} ms ({1000.0/lat_ms:.2f} FPS)", flush=True)

    tp_025 = tp_050 = 0
    errs_050: List[float] = []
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
                errs_050.append(float(np.hypot(best.kx - gt[0], best.ky - gt[1])))
        if i % 30 == 0 or i == len(gold_recs):
            print(f"  Gold progress: {i}/{len(gold_recs)} (TP@0.50={tp_050})", flush=True)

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

    res_int8 = build_summary(
        "V6-KD INT8 (from V5)",
        V6_INT8_ONNX.stat().st_size / 1e6,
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
        existing = [r for r in json.loads(OUT_JSON.read_text(encoding="utf-8")) if r.get("name") != "V6-KD INT8 (from V5)"]
    existing.append(res_int8)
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
    quantize_v6()
    benchmark_int8()

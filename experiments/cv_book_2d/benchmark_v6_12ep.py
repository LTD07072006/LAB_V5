"""
Benchmark V6-KD 12-epoch Targeted-HN (FP32 & INT8) on:
1. 93 Gold + 448 Indoor Negatives (541 images)
2. 144 frames 3D End-to-End CCTV (synthetic_fire_3d_v3)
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
from v5_realtime_optimized import V5OnnxPoseDetector, letterbox, benchmark_3d_temporal
from benchmark_v6_gold93 import load_benchmark_data, build_summary

V6_12EP_DIR = ROOT / "experiments/cv_book_2d/kaggle_v6_12ep_out/v6_v5init_output"
V6_FP32 = V6_12EP_DIR / "v6_kd_best.onnx"
V6_INT8 = V6_12EP_DIR / "v6_kd_best_int8.onnx"
DS_RUN4 = ROOT / "datasets/dataset_fire_pose_run4"
OUT_JSON = ROOT / "experiments/cv_book_2d/output/v6_12ep_benchmark.json"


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


def quantize_to_int8():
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

    model_proto = onnx.load(str(V6_FP32))
    all_nodes = [n.name for n in model_proto.graph.node]
    nodes_to_exclude = [
        n for n in all_nodes[-30:]
        if any(k in n for k in ["Conv", "Add", "Mul", "Sub", "Div", "Concat", "Sigmoid"])
    ]
    sess_tmp = ort.InferenceSession(str(V6_FP32), providers=["CPUExecutionProvider"])
    inp_name = sess_tmp.get_inputs()[0].name
    del sess_tmp

    t0 = time.perf_counter()
    quantize_static(
        model_input=str(V6_FP32),
        model_output=str(V6_INT8),
        calibration_data_reader=FireCalibReader(calib_imgs, inp_name, imgsz=768),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        nodes_to_exclude=nodes_to_exclude,
    )
    print(f"Quantized in {time.perf_counter()-t0:.1f}s -> {V6_INT8.stat().st_size/1e6:.2f} MB", flush=True)


def eval_2d(name: str, onnx_path: Path, gold_recs, neg_paths):
    det = V5OnnxPoseDetector(onnx_path, imgsz=768, num_threads=4)
    dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
    for _ in range(2):
        det.predict(dummy, conf_thr=0.50)
    t0 = time.perf_counter()
    for _ in range(10):
        det.predict(dummy, conf_thr=0.50)
    lat_ms = (time.perf_counter() - t0) / 10.0 * 1000.0

    tp_025 = tp_050 = 0
    errs_050: List[float] = []
    neg_img_dir = DS_RUN4 / "test/images"
    for rec in gold_recs:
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

    fp_025 = fp_050 = 0
    for p in neg_paths:
        img = cv2.imread(str(p))
        preds = det.predict(img, conf_thr=0.25)
        if preds:
            fp_025 += 1
            if preds[0].conf >= 0.50:
                fp_050 += 1

    res = build_summary(
        name, onnx_path.stat().st_size / 1e6, lat_ms,
        tp_025, tp_050, len(gold_recs), fp_025, fp_050, len(neg_paths), errs_050
    )
    print(
        f"[{name:24s}] Size={res['size_mb']:5.2f}MB | CPU={res['cpu_ms']:5.1f}ms | "
        f"Rec@0.50={res['gold93_recall_050_pct']:5.2f}% ({tp_050}/93) | "
        f"FP@0.50={fp_050:2d}/448 ({res['neg448_fpr_050_pct']:.2f}%) | "
        f"Prec={res['precision_050_pct']:5.2f}% | F1={res['f1_050_pct']:5.2f}% | "
        f"MAE={res['base_mae_050_px']}px | Med={res['base_med_050_px']}px",
        flush=True,
    )
    return res


def main():
    gold_recs, neg_paths = load_benchmark_data()
    print(f"Loaded {len(gold_recs)} Gold + {len(neg_paths)} Negatives", flush=True)

    quantize_to_int8()
    res_2d_fp32 = eval_2d("V6-KD 12ep FP32", V6_FP32, gold_recs, neg_paths)
    res_2d_int8 = eval_2d("V6-KD 12ep INT8", V6_INT8, gold_recs, neg_paths)

    print("\n=== 3D End-to-End CCTV Benchmark (144 frames) ===", flush=True)
    res_3d_fp32 = benchmark_3d_temporal(V6_FP32, "V6-KD 12ep FP32 -> 3D")
    res_3d_int8 = benchmark_3d_temporal(V6_INT8, "V6-KD 12ep INT8 -> 3D")

    report = {
        "2d": {"fp32": res_2d_fp32, "int8": res_2d_int8},
        "3d": {"fp32": res_3d_fp32, "int8": res_3d_int8},
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

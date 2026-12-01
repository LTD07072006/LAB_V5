"""
V5 Real-Time Optimized Layer 1 (Pure ONNX Runtime, Zero PyTorch needed at runtime)
1. Static INT8 QDQ Quantization of `v5_best.onnx` calibrated strictly on `train` images (zero test leakage).
2. Pure-NumPy/OpenCV Letterbox + Pose26 Decode + NMS wrapper (`V5OnnxPoseDetector`).
3. Temporal Confirmation Filter with provisional localization on strong first observations.
4. Full verification:
   - Size & CPU Latency (FP32 vs INT8)
   - Accuracy on 93 Gold real-fire + 448 real indoor negative images
   - End-to-end sequential 2D -> 3D CCTV benchmark on 144 frames of `synthetic_fire_3d_v3`
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))
from cctv_geometry_3d import CCTVDirectLiftingHead, CCTVGroundPlaneLocalizer, DEFAULT_LIFTING_WEIGHTS

V5_DIR = ROOT / "experiments/cv_book_2d/kaggle_v5_out/v5_output"
V5_FP32_ONNX = V5_DIR / "v5_best.onnx"
V5_INT8_ONNX = V5_DIR / "v5_best_int8.onnx"
OUT_DIR = ROOT / "experiments/cv_book_2d/output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DS_RUN4 = ROOT / "datasets/dataset_fire_pose_run4"
GOLD_JSON = ROOT / "output/gold_100_clean.json"
DATASET_3D_ROOT = Path(r"D:\LAB\SAM_Experiment\working\synthetic_fire_3d_v3")
TEST_3D_JSONL = DATASET_3D_ROOT / "test.jsonl"


def letterbox(img_bgr: np.ndarray, new_shape: int = 768) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    H, W = img_bgr.shape[:2]
    r = min(new_shape / H, new_shape / W)
    nw, nh = int(round(W * r)), int(round(H * r))
    dw, dh = (new_shape - nw) / 2.0, (new_shape - nh) / 2.0
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
    return chw, r, (dw, dh)


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 1e-9 else 0.0


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45) -> List[int]:
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / (area_i + area_r - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return keep


@dataclass
class PoseDetection:
    box_xyxy: List[float]
    conf: float
    kx: float
    ky: float
    kpt_vis: float


class V5OnnxPoseDetector:
    """Pure ONNX Runtime inference for V5 YOLO26n-pose (no PyTorch dependency)."""

    def __init__(self, onnx_path: Path | str, imgsz: int = 768, num_threads: int = 4):
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = num_threads
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.imgsz = int(imgsz)

    def predict(self, img_bgr: np.ndarray, conf_thr: float = 0.25, iou_thr: float = 0.45) -> List[PoseDetection]:
        inp, r, (dw, dh) = letterbox(img_bgr, self.imgsz)
        raw = self.sess.run(None, {self.input_name: inp})[0]  # (1, 8, N)
        preds = raw[0].T  # (N, 8): [xc, yc, w, h, conf, kx, ky, kvis]
        scores = preds[:, 4]
        mask = scores >= conf_thr
        if not np.any(mask):
            return []
        preds = preds[mask]
        scores = scores[mask]

        xc, yc, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        x1 = (xc - 0.5 * bw - dw) / r
        y1 = (yc - 0.5 * bh - dh) / r
        x2 = (xc + 0.5 * bw - dw) / r
        y2 = (yc + 0.5 * bh - dh) / r
        boxes = np.stack([x1, y1, x2, y2], axis=1)
        keep = nms_boxes(boxes, scores, iou_thr=iou_thr)

        H, W = img_bgr.shape[:2]
        dets = []
        for idx in keep:
            b = boxes[idx]
            kx = float(np.clip((preds[idx, 5] - dw) / r, 0, W - 1))
            ky = float(np.clip((preds[idx, 6] - dh) / r, 0, H - 1))
            dets.append(
                PoseDetection(
                    box_xyxy=[float(np.clip(b[0], 0, W)), float(np.clip(b[1], 0, H)),
                              float(np.clip(b[2], 0, W)), float(np.clip(b[3], 0, H))],
                    conf=float(scores[idx]),
                    kx=kx,
                    ky=ky,
                    kpt_vis=float(preds[idx, 7]),
                )
            )
        return dets


class TemporalFireConfirmGate:
    """
    Temporal Confirmation Gate for CCTV video streams.
    Requires consecutive matching detections to confirm a new source.
    An optional provisional observation may be localized before the alert is confirmed.
    """

    def __init__(
        self,
        min_hits: int = 2,
        iou_thresh: float = 0.30,
        max_miss: int = 1,
        provisional_conf: Optional[float] = None,
    ):
        if min_hits < 1 or max_miss < 0 or not 0 < iou_thresh <= 1:
            raise ValueError("Invalid temporal confirmation parameters")
        if provisional_conf is not None and not 0 <= provisional_conf <= 1:
            raise ValueError("provisional_conf must be between 0 and 1")
        self.min_hits = int(min_hits)
        self.iou_thresh = float(iou_thresh)
        self.max_miss = int(max_miss)
        self.provisional_conf = provisional_conf
        self.reset()

    def reset(self):
        self._last_box: Optional[List[float]] = None
        self._hits: int = 0
        self._misses: int = 0
        self._confirmed: bool = False

    def update(self, det: Optional[PoseDetection]) -> Tuple[bool, Optional[PoseDetection], str]:
        if det is None:
            self._misses += 1
            if not self._confirmed or self._misses > self.max_miss:
                self.reset()
            return False, None, "no_det"

        if self._last_box is not None and bbox_iou(self._last_box, det.box_xyxy) >= self.iou_thresh:
            self._hits += 1
            self._misses = 0
        else:
            self._hits = 1
            self._misses = 0
            self._confirmed = False

        self._last_box = det.box_xyxy
        if self._hits >= self.min_hits:
            self._confirmed = True
            return True, det, f"confirmed(hits={self._hits})"
        if self.provisional_conf is not None and det.conf >= self.provisional_conf:
            return False, det, "provisional"
        return False, det, f"pending(hits={self._hits}/{self.min_hits})"


class FireCalibReader(CalibrationDataReader):
    def __init__(self, img_paths: List[Path], input_name: str, imgsz: int = 768):
        self.img_paths = img_paths
        self.input_name = input_name
        self.imgsz = imgsz
        self._iter = None

    def get_next(self):
        if self._iter is None:
            self._iter = iter(self.img_paths)
        while True:
            p = next(self._iter, None)
            if p is None:
                return None
            img = cv2.imread(str(p))
            if img is None:
                continue
            inp, _, _ = letterbox(img, self.imgsz)
            return {self.input_name: inp}


def quantize_v5_to_int8(force: bool = False) -> Dict:
    if V5_INT8_ONNX.exists() and not force:
        print(f"[INT8] Reusing existing {V5_INT8_ONNX} ({V5_INT8_ONNX.stat().st_size/1e6:.2f} MB)", flush=True)
        return {"reused": True}

    print("\n=== Step 1: Static INT8 QDQ Quantization of v5_best.onnx ===", flush=True)
    # Sample 40 diverse calibration images strictly from `train` (25 pos + 15 neg, zero test leakage)
    tr_img_dir = DS_RUN4 / "train/images"
    tr_lbl_dir = DS_RUN4 / "train/labels"
    pos_imgs, neg_imgs = [], []
    for l in sorted(tr_lbl_dir.glob("*.txt")):
        ip = tr_img_dir / f"{l.stem}.jpg"
        if not ip.exists():
            continue
        (neg_imgs if l.stat().st_size == 0 else pos_imgs).append(ip)
    rng = np.random.default_rng(42)
    rng.shuffle(pos_imgs)
    rng.shuffle(neg_imgs)
    calib_imgs = pos_imgs[:25] + neg_imgs[:15]
    print(f"  Calibration set: {len(calib_imgs)} train images (25 pos + 15 neg)", flush=True)

    # Identify final Pose/Detect output head Conv nodes to keep in FP32 so box/keypoint coords stay exact
    model_proto = onnx.load(str(V5_FP32_ONNX))
    all_nodes = [n.name for n in model_proto.graph.node]
    # Keep the last ~25 nodes (output head + decode) in FP32 to protect keypoint sub-pixel precision
    nodes_to_exclude = [n for n in all_nodes[-30:] if any(k in n for k in ["Conv", "Add", "Mul", "Sub", "Div", "Concat", "Sigmoid"])]
    print(f"  Total nodes={len(all_nodes)}, excluding {len(nodes_to_exclude)} head nodes from INT8 to preserve keypoint precision.", flush=True)

    sess_tmp = ort.InferenceSession(str(V5_FP32_ONNX), providers=["CPUExecutionProvider"])
    inp_name = sess_tmp.get_inputs()[0].name
    del sess_tmp

    reader = FireCalibReader(calib_imgs, inp_name, imgsz=768)
    t0 = time.perf_counter()
    quantize_static(
        model_input=str(V5_FP32_ONNX),
        model_output=str(V5_INT8_ONNX),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        nodes_to_exclude=nodes_to_exclude,
    )
    q_sec = time.perf_counter() - t0
    fp32_mb = V5_FP32_ONNX.stat().st_size / 1e6
    int8_mb = V5_INT8_ONNX.stat().st_size / 1e6
    print(f"  Quantized in {q_sec:.1f}s: FP32={fp32_mb:.2f} MB -> INT8={int8_mb:.2f} MB ({fp32_mb/int8_mb:.2f}x smaller)", flush=True)
    return {"fp32_mb": round(fp32_mb, 2), "int8_mb": round(int8_mb, 2), "quant_sec": round(q_sec, 1)}


def benchmark_onnx_detector(name: str, onnx_path: Path, gold_recs: list, neg_paths: List[Path]) -> Dict:
    det = V5OnnxPoseDetector(onnx_path, imgsz=768, num_threads=4)

    # Latency benchmark (15 timed runs after 3 warmup)
    dummy_img = np.zeros((720, 1280, 3), dtype=np.uint8)
    for _ in range(3):
        det.predict(dummy_img, conf_thr=0.50)
    t0 = time.perf_counter()
    for _ in range(15):
        det.predict(dummy_img, conf_thr=0.50)
    lat_ms = (time.perf_counter() - t0) / 15 * 1000.0

    # Gold 93 accuracy
    tp_025, tp_050 = 0, 0
    errs_050 = []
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

    # 448 indoor negatives
    fp_025, fp_050 = 0, 0
    for p in neg_paths:
        img = cv2.imread(str(p))
        preds = det.predict(img, conf_thr=0.25)
        if preds:
            fp_025 += 1
            if preds[0].conf >= 0.50:
                fp_050 += 1

    rec50 = tp_050 / len(gold_recs) * 100.0
    fpr50 = fp_050 / len(neg_paths) * 100.0
    prec50 = tp_050 / (tp_050 + fp_050) * 100.0 if (tp_050 + fp_050) else 100.0
    f1_50 = 2 * prec50 * rec50 / (prec50 + rec50) if (prec50 + rec50) else 0.0

    res = {
        "name": name,
        "size_mb": round(onnx_path.stat().st_size / 1e6, 2),
        "cpu_ms": round(lat_ms, 1),
        "cpu_fps": round(1000.0 / lat_ms, 2),
        "gold93_recall_025_pct": round(tp_025 / len(gold_recs) * 100.0, 2),
        "gold93_recall_050_pct": round(rec50, 2),
        "gold93_tp_050": tp_050,
        "neg448_fp_025": fp_025,
        "neg448_fp_050": fp_050,
        "neg448_fpr_050_pct": round(fpr50, 2),
        "precision_050_pct": round(prec50, 2),
        "f1_050_pct": round(f1_50, 2),
        "base_mae_050_px": round(float(np.mean(errs_050)), 2) if errs_050 else None,
        "base_med_050_px": round(float(np.median(errs_050)), 2) if errs_050 else None,
    }
    print(
        f"  [{name:14s}] Size={res['size_mb']:5.2f}MB | CPU={res['cpu_ms']:5.1f}ms ({res['cpu_fps']:.2f} FPS) | "
        f"Gold Rec@0.50={res['gold93_recall_050_pct']:5.1f}% ({tp_050}/93) | "
        f"FP@0.50={fp_050:2d}/448 ({res['neg448_fpr_050_pct']:.2f}%) | "
        f"F1={res['f1_050_pct']:5.1f}% | MAE={res['base_mae_050_px']}px (Med {res['base_med_050_px']}px)",
        flush=True,
    )
    return res


def transient_stress_test(provisional_conf: Optional[float]) -> Dict:
    """Recurring, spatially identical one-frame detections separated by a blank frame."""
    results = {}
    for conf in (0.65, 0.95):
        gate = TemporalFireConfirmGate(provisional_conf=provisional_conf)
        false_detection = PoseDetection([100, 100, 200, 200], conf, 150, 200, 0.9)
        alerts = 0
        provisional = 0
        for _ in range(50):
            confirmed, _, route = gate.update(false_detection)
            blank_confirmed, _, _ = gate.update(None)
            alerts += int(confirmed or blank_confirmed)
            provisional += int(route == "provisional")
        results[str(conf)] = {"injected": 50, "confirmed": alerts, "provisional": provisional}
    return results


def project_frame(loc, row, detection: PoseDetection, *, use_temporal_filter: bool):
    camera = row["camera"]
    loc.K = np.asarray(camera["K"], dtype=np.float64)
    loc.height_m = float(camera["camera_position"][2])
    loc.n_cam = np.asarray(camera["R_world_to_camera"], dtype=np.float64)[:, 2]
    return loc.localize(
        detection.kx, detection.ky, box_xyxy=detection.box_xyxy,
        image_size=tuple(row["image_size"]), use_temporal_filter=use_temporal_filter,
    )


def benchmark_3d_temporal(onnx_path: Path, label: str) -> Dict:
    det = V5OnnxPoseDetector(onnx_path, imgsz=768, num_threads=4)
    lifting = CCTVDirectLiftingHead(DEFAULT_LIFTING_WEIGHTS)

    # Group 144 frames by scene_id in temporal frame_index order
    scenes: Dict[str, List[dict]] = {}
    with open(TEST_3D_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            scenes.setdefault(row["scene_id"], []).append(row)
    for sid in scenes:
        scenes[sid].sort(key=lambda r: r["frame_index"])

    # Infer once per frame so each temporal policy sees exactly the same detections.
    by_frame = {}
    for frames in scenes.values():
        for row in frames:
            path = DATASET_3D_ROOT / row["image_path"]
            img = cv2.imread(str(path))
            if img is None:
                raise ValueError(f"Cannot decode benchmark frame: {path}")
            preds = det.predict(img, conf_thr=0.50)
            by_frame[row["sample_id"]] = preds[0] if preds else None

    out = {}
    policies = (
        (1, None, False),
        (2, None, False),
        (2, 0.75, False),
        (2, 0.75, True),
    )
    for min_hits, provisional_conf, warm_start in policies:
        errs_all, errs_fl, errs_el, errs_2d = [], [], [], []
        total_vis, total_neg, fp_neg = 0, 0, 0
        confirmed_vis, provisional_xyz, provisional_neg = 0, 0, 0
        for sid, frames in scenes.items():
            gate = TemporalFireConfirmGate(min_hits=min_hits, provisional_conf=provisional_conf)
            cam0 = frames[0]["camera"]
            n_cam = np.asarray(cam0["R_world_to_camera"], dtype=np.float64) @ np.array([0.0, 0.0, 1.0])
            loc = CCTVGroundPlaneLocalizer(
                height_m=float(cam0["camera_position"][2]),
                K=np.asarray(cam0["K"], dtype=np.float64),
                n_cam=n_cam,
                lifting_head=lifting,
            )
            previous_provisional = None
            for row in frames:
                confirmed, d_use, route = gate.update(by_frame[row["sample_id"]])
                provisional = route == "provisional"
                if warm_start and confirmed and previous_provisional is not None:
                    # update() confirmed the first observation by matching this frame to it.
                    previous_row, previous_detection = previous_provisional
                    loc.reset_track()
                    project_frame(loc, previous_row, previous_detection, use_temporal_filter=True)
                previous_provisional = (row, d_use) if provisional else None
                res3d = project_frame(loc, row, d_use, use_temporal_filter=confirmed) if (
                    d_use is not None and (confirmed or provisional)
                ) else None

                if row["fire_visible"]:
                    total_vis += 1
                    confirmed_vis += int(confirmed)
                    if res3d is not None:
                        cam = row["camera"]
                        provisional_xyz += int(provisional)
                        rotation = np.asarray(cam["R_world_to_camera"], dtype=np.float64)
                        xyz_w = rotation.T @ res3d.xyz_cam + np.asarray(cam["camera_position"], dtype=np.float64)
                        err = float(np.linalg.norm(xyz_w - np.asarray(row["fire_xyz_world"], dtype=np.float64)))
                        errs_all.append(err)
                        (errs_fl if row["fire_surface"] == "floor" else errs_el).append(err)
                        errs_2d.append(float(np.hypot(d_use.kx - row["p_fire_pixel"][0], d_use.ky - row["p_fire_pixel"][1])))
                else:
                    total_neg += 1
                    fp_neg += int(confirmed)
                    provisional_neg += int(provisional)

        tag = f"min_hits={min_hits}" if provisional_conf is None else f"min_hits={min_hits}, provisional={provisional_conf}"
        if warm_start:
            tag += ", warm_start"
        out[tag] = {
            "recall_vis_pct": round(len(errs_all) / total_vis * 100.0, 1),
            "detected_vis": len(errs_all),
            "total_vis": total_vis,
            "confirmed_visible_frames": confirmed_vis,
            "provisional_xyz_visible_frames": provisional_xyz,
            "provisional_negative_frames": provisional_neg,
            "fp_neg": fp_neg,
            "total_neg": total_neg,
            "2d_mae_px": round(float(np.mean(errs_2d)), 2) if errs_2d else None,
            "3d_all_mae_m": round(float(np.mean(errs_all)), 3) if errs_all else None,
            "3d_all_med_m": round(float(np.median(errs_all)), 3) if errs_all else None,
            "3d_all_p95_m": round(float(np.percentile(errs_all, 95)), 3) if errs_all else None,
            "3d_over_1m": sum(e > 1.0 for e in errs_all),
            "3d_floor_mae_m": round(float(np.mean(errs_fl)), 3) if errs_fl else None,
            "3d_elev_mae_m": round(float(np.mean(errs_el)), 3) if errs_el else None,
        }
        print(
            f"  [{label} | {tag}] Vis Recall={out[tag]['recall_vis_pct']}% ({len(errs_all)}/{total_vis}) | "
            f"FP_neg={fp_neg}/{total_neg} | 2D_MAE={out[tag]['2d_mae_px']}px | "
            f"3D_All={out[tag]['3d_all_mae_m']}m (Med {out[tag]['3d_all_med_m']}m) | "
            f"Floor={out[tag]['3d_floor_mae_m']}m | Elev={out[tag]['3d_elev_mae_m']}m",
            flush=True,
        )

    out["transient_stress"] = {
        "confirmed_only": transient_stress_test(None),
        "with_provisional": transient_stress_test(0.75),
    }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temporal-only", action="store_true", help="Replay the 144 CCTV frames using existing ONNX files")
    args = parser.parse_args()
    if args.temporal_only:
        result = {
            "manifest": str(TEST_3D_JSONL),
            "detector_conf": 0.50,
            "camera_mode": "synthetic calibrated camera",
            "temporal": {
                "fp32": benchmark_3d_temporal(V5_FP32_ONNX, "V5 FP32"),
                "int8": benchmark_3d_temporal(V5_INT8_ONNX, "V5 INT8"),
            },
        }
        path = OUT_DIR / "v5_temporal_confirmation_replay.json"
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"Saved temporal replay to {path}", flush=True)
        return

    q_info = quantize_v5_to_int8(force=True)

    with open(GOLD_JSON, "r", encoding="utf-8") as f:
        gold_recs = json.load(f)["records"]
    neg_img_dir = DS_RUN4 / "test/images"
    neg_lbl_dir = DS_RUN4 / "test/labels"
    neg_paths = [neg_img_dir / f"{l.stem}.jpg" for l in sorted(neg_lbl_dir.glob("*.txt")) if l.stat().st_size == 0 and (neg_img_dir / f"{l.stem}.jpg").exists()]

    print("\n=== Step 2: Benchmark V5 FP32 vs V5 INT8 (93 Gold + 448 Negatives) ===", flush=True)
    res_fp32 = benchmark_onnx_detector("V5 ONNX FP32", V5_FP32_ONNX, gold_recs, neg_paths)
    res_int8 = benchmark_onnx_detector("V5 ONNX INT8", V5_INT8_ONNX, gold_recs, neg_paths)

    print("\n=== Step 3: End-to-End 2D -> 3D CCTV + Temporal Gate (144 frames) ===", flush=True)
    res_3d_fp32 = benchmark_3d_temporal(V5_FP32_ONNX, "V5 FP32 -> 3D")
    res_3d_int8 = benchmark_3d_temporal(V5_INT8_ONNX, "V5 INT8 -> 3D")

    summary = {
        "quantization": q_info,
        "2d_benchmark": {"fp32": res_fp32, "int8": res_int8},
        "3d_end_to_end_temporal": {"fp32": res_3d_fp32, "int8": res_3d_int8},
    }
    out_json = OUT_DIR / "v5_optimized_int8_temporal.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nSaved full results to {out_json}", flush=True)


if __name__ == "__main__":
    main()

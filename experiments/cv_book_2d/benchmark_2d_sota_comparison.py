"""
Fair 2D SOTA Comparison Benchmark for Publication (541 images = 93 Gold Real-Fire + 448 Indoor Negatives):
Unifies exact metrics (Params, Weight Size, CPU Latency, Recall, FPR, Precision, F1, BASE Keypoint MAE/Med)
at BOTH conf=0.25 and conf=0.50 across:
  1. Cross-Domain D-Fire Box Detectors (Bottom-Center BASE proxy):
     - YOLOv9s (7.29M)
     - YOLO12s (9.25M)
     - RT-DETR-L (32.81M)
  2. Same-Domain Pose Models (Direct FlameFoot BASE Keypoint):
     - Teacher YOLO26s-Pose (10.19M, PyTorch FP32)
     - V4 Baseline YOLO26n-Pose (2.86M, FP32)
     - V5 Hard-Neg YOLO26n-Pose (2.86M, ONNX FP32 & INT8)
     - Ours V6-KD 12ep YOLO26n-Pose (2.86M, ONNX FP32 & INT8)
     - Ours V6-KD 3ep YOLO26n-Pose (2.86M, ONNX INT8 — Best F1)

Saves unified JSON -> experiments/cv_book_2d/output/paper_2d_sota_comparison.json
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np
from ultralytics import RTDETR, YOLO

ROOT = Path(r"d:\LAB\FireGrounder-V3")
sys.path.insert(0, str(ROOT / "experiments" / "cv_book_2d"))
from benchmark_v6_gold93 import load_benchmark_data

OUT_JSON = ROOT / "experiments/cv_book_2d/output/paper_2d_sota_comparison.json"
DFIRE_DIR = ROOT / "experiments/cv_book_2d/kaggle_dfire_out/dfire_3detectors"
TEACHER_PT = ROOT / "experiments/cv_book_2d/kaggle_v6_12ep_out/v6_v5init_output/teacher_yolo26s_best.pt"
DS_RUN4_TEST = ROOT / "datasets/dataset_fire_pose_run4/test/images"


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


def eval_ultralytics_model(
    label: str,
    weight_path: Path,
    cls_ctor,
    gold_recs: List[Dict],
    neg_paths: List[Path],
    is_pose: bool,
    imgsz: int,
    domain_note: str,
    batch_size: int = 8,
) -> Dict:
    print(f"\n=== Evaluating {label} ({weight_path.name}, imgsz={imgsz}) ===", flush=True)
    model = cls_ctor(str(weight_path))
    params_m = round(sum(p.numel() for p in model.model.parameters()) / 1e6, 2)
    size_mb = round(weight_path.stat().st_size / 1e6, 2)

    # Latency benchmark on 1280x720 single frame (warmup 2 + avg 5)
    dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
    for _ in range(2):
        model.predict(dummy, imgsz=imgsz, conf=0.25, device="cpu", verbose=False)
    t0 = time.perf_counter()
    for _ in range(5):
        model.predict(dummy, imgsz=imgsz, conf=0.25, device="cpu", verbose=False)
    cpu_ms = round((time.perf_counter() - t0) / 5.0 * 1000.0, 1)

    def extract_best_fire(res, conf_thr: float):
        """Returns (best_conf, kx, ky) or None."""
        if res.boxes is None or len(res.boxes) == 0:
            return None
        names = res.names
        best = None
        for i in range(len(res.boxes)):
            c = float(res.boxes.conf[i].item())
            if c < conf_thr:
                continue
            cls_id = int(res.boxes.cls[i].item())
            cname = str(names[cls_id]).lower()
            if not is_pose and cname != "fire":
                continue
            xyxy = res.boxes.xyxy[i].tolist()
            if is_pose and res.keypoints is not None and len(res.keypoints.xy) > i:
                kxy = res.keypoints.xy[i][0].tolist()
                kx, ky = float(kxy[0]), float(kxy[1])
            else:
                # Box-only detector: standard bottom-center proxy for flame base
                kx = 0.5 * (float(xyxy[0]) + float(xyxy[2]))
                ky = float(xyxy[3])
            if best is None or c > best[0]:
                best = (c, kx, ky)
        return best

    # 1) Gold 93 Real-Fire
    gold_paths = []
    for rec in gold_recs:
        p = Path(rec["image_path"])
        if not p.exists():
            p = DS_RUN4_TEST / rec["filename"]
        gold_paths.append(str(p))

    tp_025 = tp_050 = 0
    errs_025: List[float] = []
    errs_050: List[float] = []

    for start in range(0, len(gold_paths), batch_size):
        chunk_p = gold_paths[start : start + batch_size]
        chunk_r = gold_recs[start : start + batch_size]
        results = model.predict(chunk_p, imgsz=imgsz, conf=0.10, device="cpu", verbose=False)
        for rec, res in zip(chunk_r, results):
            gt = rec["fire_base_px"]
            b25 = extract_best_fire(res, 0.25)
            if b25 is not None:
                tp_025 += 1
                errs_025.append(float(np.hypot(b25[1] - gt[0], b25[2] - gt[1])))
            b50 = extract_best_fire(res, 0.50)
            if b50 is not None:
                tp_050 += 1
                errs_050.append(float(np.hypot(b50[1] - gt[0], b50[2] - gt[1])))

    # 2) 448 Indoor Negatives
    fp_025 = fp_050 = 0
    neg_strs = [str(p) for p in neg_paths]
    for start in range(0, len(neg_strs), batch_size):
        chunk_p = neg_strs[start : start + batch_size]
        results = model.predict(chunk_p, imgsz=imgsz, conf=0.10, device="cpu", verbose=False)
        for res in results:
            if extract_best_fire(res, 0.25) is not None:
                fp_025 += 1
            if extract_best_fire(res, 0.50) is not None:
                fp_050 += 1

    s25 = _f1_stats(tp_025, len(gold_recs), fp_025, len(neg_paths))
    s50 = _f1_stats(tp_050, len(gold_recs), fp_050, len(neg_paths))
    s25["base_mae_px"] = round(float(np.mean(errs_025)), 2) if errs_025 else None
    s25["base_med_px"] = round(float(np.median(errs_025)), 2) if errs_025 else None
    s50["base_mae_px"] = round(float(np.mean(errs_050)), 2) if errs_050 else None
    s50["base_med_px"] = round(float(np.median(errs_050)), 2) if errs_050 else None

    row = {
        "model": label,
        "domain_protocol": domain_note,
        "params_m": params_m,
        "size_mb": size_mb,
        "imgsz": imgsz,
        "cpu_ms": cpu_ms,
        "conf_025": s25,
        "conf_050": s50,
    }
    print(
        f"  [{label}] Params={params_m}M | Size={size_mb}MB | CPU={cpu_ms}ms | "
        f"@0.25: Rec={s25['recall_pct']}% FPR={s25['fpr_pct']}% F1={s25['f1_pct']}% MAE={s25['base_mae_px']}px | "
        f"@0.50: Rec={s50['recall_pct']}% FPR={s50['fpr_pct']}% F1={s50['f1_pct']}% MAE={s50['base_mae_px']}px",
        flush=True,
    )
    del model
    gc.collect()
    return row


def load_existing_pose_models() -> List[Dict]:
    rows = []
    # V4 Baseline (from layer1_hybrid_guard_eval.json)
    l1 = json.loads((ROOT / "experiments/cv_book_2d/output/layer1_hybrid_guard_eval.json").read_text(encoding="utf-8"))
    v4_25 = l1["configs"][0]
    v4_50 = l1["configs"][1]
    rows.append({
        "model": "V4 Baseline (YOLO26n-Pose FP32)",
        "domain_protocol": "Same-Domain Pose (FlameFoot Kpt)",
        "params_m": 2.86,
        "size_mb": 12.88,
        "imgsz": 768,
        "cpu_ms": 366.0,
        "conf_025": {
            "tp": v4_25["tp"], "fp": v4_25["fp"],
            "recall_pct": v4_25["recall_pct"], "fpr_pct": v4_25["fpr_pct"],
            "precision_pct": v4_25["precision_pct"], "f1_pct": v4_25["f1_pct"],
            "base_mae_px": v4_25["base_mae_px"], "base_med_px": v4_25["base_med_px"],
        },
        "conf_050": {
            "tp": v4_50["tp"], "fp": v4_50["fp"],
            "recall_pct": v4_50["recall_pct"], "fpr_pct": v4_50["fpr_pct"],
            "precision_pct": v4_50["precision_pct"], "f1_pct": v4_50["f1_pct"],
            "base_mae_px": v4_50["base_mae_px"], "base_med_px": v4_50["base_med_px"],
        },
    })

    # V5 FP32, V5 INT8, V6-KD 3ep INT8 (from v6_gold93_benchmark.json)
    g93 = json.loads((ROOT / "experiments/cv_book_2d/output/v6_gold93_benchmark.json").read_text(encoding="utf-8"))
    pick_map = {
        "V5 ONNX FP32": "V5 Hard-Neg (YOLO26n-Pose FP32)",
        "V5 ONNX INT8": "V5 Hard-Neg (YOLO26n-Pose INT8)",
        "V6-KD INT8 (from V5)": "Ours V6-KD 3ep (YOLO26n-Pose INT8)",
    }
    for item in g93:
        if item["name"] not in pick_map:
            continue
        tp25 = item.get("gold93_tp_025", round(item["gold93_recall_025_pct"] * 93 / 100.0))
        s25 = _f1_stats(tp25, 93, item["neg448_fp_025"], 448)
        s50 = _f1_stats(item["gold93_tp_050"], 93, item["neg448_fp_050"], 448)
        s50["base_mae_px"] = item["base_mae_050_px"]
        s50["base_med_px"] = item["base_med_050_px"]
        rows.append({
            "model": pick_map[item["name"]],
            "domain_protocol": "Same-Domain Pose (FlameFoot Kpt)",
            "params_m": 2.86,
            "size_mb": item["size_mb"],
            "imgsz": 768,
            "cpu_ms": item["cpu_ms"],
            "conf_025": s25,
            "conf_050": s50,
        })

    # V6-KD 12ep FP32 & INT8 (from v6_12ep_benchmark.json)
    b12 = json.loads((ROOT / "experiments/cv_book_2d/output/v6_12ep_benchmark.json").read_text(encoding="utf-8"))["2d"]
    for key, nice in [("fp32", "Ours V6-KD 12ep (YOLO26n-Pose FP32)"), ("int8", "Ours V6-KD 12ep (YOLO26n-Pose INT8)")]:
        item = b12[key]
        s25 = _f1_stats(item["gold93_tp_025"], 93, item["neg448_fp_025"], 448)
        s50 = _f1_stats(item["gold93_tp_050"], 93, item["neg448_fp_050"], 448)
        s50["base_mae_px"] = item["base_mae_050_px"]
        s50["base_med_px"] = item["base_med_050_px"]
        rows.append({
            "model": nice,
            "domain_protocol": "Same-Domain Pose (FlameFoot Kpt)",
            "params_m": 2.86,
            "size_mb": item["size_mb"],
            "imgsz": 768,
            "cpu_ms": item["cpu_ms"],
            "conf_025": s25,
            "conf_050": s50,
        })
    return rows


def main():
    gold_recs, neg_paths = load_benchmark_data()
    print(f"Loaded {len(gold_recs)} Gold Real-Fire + {len(neg_paths)} Indoor Negatives = {len(gold_recs) + len(neg_paths)} images", flush=True)

    rows: List[Dict] = []

    def save():
        OUT_JSON.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    # 1) Cross-domain D-Fire SOTA Box Detectors
    rows.append(eval_ultralytics_model(
        "YOLOv9s (D-Fire)", DFIRE_DIR / "yolov9s_best.pt", YOLO,
        gold_recs, neg_paths, is_pose=False, imgsz=640,
        domain_note="Cross-Domain Box (D-Fire, Bottom-Center Proxy)", batch_size=8,
    ))
    save()

    rows.append(eval_ultralytics_model(
        "YOLO12s (D-Fire)", DFIRE_DIR / "yolo12s_best.pt", YOLO,
        gold_recs, neg_paths, is_pose=False, imgsz=640,
        domain_note="Cross-Domain Box (D-Fire, Bottom-Center Proxy)", batch_size=8,
    ))
    save()

    rows.append(eval_ultralytics_model(
        "RT-DETR-L (D-Fire)", DFIRE_DIR / "rtdetr_l_best.pt", RTDETR,
        gold_recs, neg_paths, is_pose=False, imgsz=640,
        domain_note="Cross-Domain Box (D-Fire, Bottom-Center Proxy)", batch_size=4,
    ))
    save()

    # 2) Same-Domain Teacher YOLO26s-Pose
    rows.append(eval_ultralytics_model(
        "Teacher YOLO26s-Pose (FP32)", TEACHER_PT, YOLO,
        gold_recs, neg_paths, is_pose=True, imgsz=768,
        domain_note="Same-Domain Pose Teacher (FlameFoot Kpt)", batch_size=8,
    ))
    save()

    # 3) Append verified V4 / V5 / V6-KD ONNX models
    rows.extend(load_existing_pose_models())
    save()

    print("\n================ FAIR 2D SOTA COMPARISON (conf=0.50 | conf=0.25) ================")
    for r in rows:
        c50 = r["conf_050"]
        c25 = r["conf_025"]
        print(
            f"  {r['model']:38s} | {r['params_m']:5.2f}M | {r['size_mb']:5.2f}MB | {r['cpu_ms']:6.1f}ms | "
            f"@0.50 F1={c50['f1_pct']:5.2f}% (Rec {c50['recall_pct']:5.1f}%, FPR {c50['fpr_pct']:4.2f}%, MAE {str(c50.get('base_mae_px')):>5s}px) | "
            f"@0.25 F1={c25['f1_pct']:5.2f}% (Rec {c25['recall_pct']:5.1f}%, FPR {c25['fpr_pct']:4.2f}%)"
        )
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

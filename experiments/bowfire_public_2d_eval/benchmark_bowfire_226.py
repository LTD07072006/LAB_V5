"""
BoWFire (226-Image Hard-Negative) Zero-Shot 2D Benchmark
========================================================
Evaluates FireGrounder-4L Layer-1 stacks and external D-Fire SOTA detectors
zero-shot on all 226 BoWFire test images (119 fire + 107 notorious hard negatives:
sunsets, red cars, warm lamps, orange signs) with pixel-level GT mask verification.

Outputs:
  - experiments/bowfire_public_2d_eval/bowfire_226_benchmark.json
  - experiments/bowfire_public_2d_eval/bowfire_226_comparison.png
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
from ultralytics import RTDETR, YOLO

ROOT = Path(r"d:\LAB\FireGrounder-V3")
EVAL_DIR = ROOT / "experiments" / "bowfire_public_2d_eval"
DATASET_IMG_DIR = EVAL_DIR / "data" / "repo" / "BoWFireDataset" / "dataset" / "img"
DATASET_GT_DIR = EVAL_DIR / "data" / "repo" / "BoWFireDataset" / "dataset" / "gt"

SOUP_M3_ONNX = ROOT / "experiments" / "cv_book_2d" / "output" / "mixed_int8_models" / "v6_soup_a50_M3_StemAndHeadFP32.onnx"
STAGE2_MICRO_ONNX = ROOT / "models" / "Depth3D_Localizer" / "weights" / "stage2_roi_verifier_micro_v2.onnx"
STAGE2_MNV3S_ONNX = ROOT / "models" / "Depth3D_Localizer" / "weights" / "stage2_roi_verifier_mnv3s.onnx"
DFIRE_DIR = ROOT / "experiments" / "cv_book_2d" / "kaggle_dfire_out" / "dfire_3detectors"

OUT_JSON = EVAL_DIR / "bowfire_226_benchmark.json"
OUT_PNG = EVAL_DIR / "bowfire_226_comparison.png"

sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))
from cctv_4layer_pipeline import CameraCalibrationProfile, FireCCTV4LayerPipeline  # noqa: E402
from stage2_roi_verifier import Stage2ContextROIVerifier, Stage2VerifierConfig  # noqa: E402


@dataclass
class SimpleDet:
    box_xyxy: Tuple[float, float, float, float]
    conf: float
    kx: float
    ky: float


def load_bowfire_dataset() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load and verify all 226 BoWFire images and pixel-level GT masks."""
    img_paths = sorted(DATASET_IMG_DIR.glob("*.png"))
    records: List[Dict[str, Any]] = []
    n_fire = 0
    n_not_fire = 0
    fire_gt_nonzero = 0
    notfire_gt_nonzero = 0

    for p in img_paths:
        if p.name.startswith("fire"):
            is_fire = True
            n_fire += 1
        elif p.name.startswith("not_fire"):
            is_fire = False
            n_not_fire += 1
        else:
            raise ValueError(f"Unexpected filename in BoWFire dataset: {p.name}")

        gt_path = DATASET_GT_DIR / f"{p.stem}_gt.png"
        if not gt_path.exists():
            raise FileNotFoundError(f"Missing GT mask for {p.name}: {gt_path}")

        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
        if im is None or gt is None:
            raise RuntimeError(f"Failed to read image or GT mask: {p.name}")
        if im.shape[:2] != gt.shape[:2]:
            raise ValueError(f"Shape mismatch for {p.name}: img={im.shape[:2]} vs gt={gt.shape[:2]}")

        mask = gt > 0
        nz = int(mask.sum())
        if is_fire and nz > 0:
            fire_gt_nonzero += 1
        if (not is_fire) and nz > 0:
            notfire_gt_nonzero += 1

        records.append({
            "name": p.name,
            "path": str(p),
            "gt_path": str(gt_path),
            "is_fire": is_fire,
            "height": int(im.shape[0]),
            "width": int(im.shape[1]),
            "img_bgr": im,
            "gt_mask": mask,
            "gt_fire_pixels": nz,
        })

    summary = {
        "total_images": len(records),
        "fire_images": n_fire,
        "not_fire_images": n_not_fire,
        "fire_gt_nonzero": fire_gt_nonzero,
        "not_fire_gt_nonzero": notfire_gt_nonzero,
    }
    assert len(records) == 226 and n_fire == 119 and n_not_fire == 107, f"Unexpected counts: {summary}"
    assert fire_gt_nonzero == 119 and notfire_gt_nonzero == 0, f"Unexpected GT mask counts: {summary}"
    return records, summary


def count_onnx_params(path: Path) -> int:
    m = onnx.load(str(path))
    return int(sum(int(np.prod(t.dims)) for t in m.graph.initializer))


def box_overlaps_mask(box_xyxy: Sequence[float], mask: np.ndarray) -> Tuple[bool, float]:
    """Check if box overlaps GT fire mask; return (hit, fraction_of_gt_pixels_covered)."""
    H, W = mask.shape[:2]
    x1 = max(0, min(W - 1, int(np.floor(box_xyxy[0]))))
    y1 = max(0, min(H - 1, int(np.floor(box_xyxy[1]))))
    x2 = max(x1 + 1, min(W, int(np.ceil(box_xyxy[2]))))
    y2 = max(y1 + 1, min(H, int(np.ceil(box_xyxy[3]))))
    overlap = int(mask[y1:y2, x1:x2].sum())
    gt_total = max(1, int(mask.sum()))
    return overlap > 0, overlap / gt_total


def compute_metrics(
    label: str,
    records: List[Dict[str, Any]],
    preds_per_img: List[List[SimpleDet]],
    cpu_ms_per_img: float,
    params_m: float,
    size_mb: float,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    tp = fp = tn = fn = 0
    mask_hit_top1 = 0
    mask_hit_any = 0
    mask_pixel_recalls: List[float] = []
    fp_names: List[str] = []
    fn_names: List[str] = []

    for rec, dets in zip(records, preds_per_img):
        pred_pos = len(dets) > 0
        is_fire = rec["is_fire"]
        if is_fire:
            if pred_pos:
                tp += 1
                mask = rec["gt_mask"]
                best = max(dets, key=lambda d: d.conf)
                hit_top1, _ = box_overlaps_mask(best.box_xyxy, mask)
                if hit_top1:
                    mask_hit_top1 += 1

                # Union of all predicted boxes for any-box hit & GT mask coverage
                H, W = mask.shape[:2]
                union_box = np.zeros((H, W), dtype=bool)
                any_hit = False
                for d in dets:
                    x1 = max(0, min(W - 1, int(np.floor(d.box_xyxy[0]))))
                    y1 = max(0, min(H - 1, int(np.floor(d.box_xyxy[1]))))
                    x2 = max(x1 + 1, min(W, int(np.ceil(d.box_xyxy[2]))))
                    y2 = max(y1 + 1, min(H, int(np.ceil(d.box_xyxy[3]))))
                    union_box[y1:y2, x1:x2] = True
                    if mask[y1:y2, x1:x2].any():
                        any_hit = True
                if any_hit:
                    mask_hit_any += 1
                covered = int((union_box & mask).sum())
                mask_pixel_recalls.append(covered / max(1, rec["gt_fire_pixels"]) * 100.0)
            else:
                fn += 1
                fn_names.append(rec["name"])
        else:
            if pred_pos:
                fp += 1
                fp_names.append(rec["name"])
            else:
                tn += 1

    n_pos = tp + fn
    n_neg = tn + fp
    precision = tp / max(1, tp + fp) * 100.0
    recall = tp / max(1, n_pos) * 100.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / max(1, n_neg) * 100.0
    accuracy = (tp + tn) / max(1, n_pos + n_neg) * 100.0
    mask_hit_top1_pct = (mask_hit_top1 / tp * 100.0) if tp > 0 else 0.0
    mask_hit_any_pct = (mask_hit_any / tp * 100.0) if tp > 0 else 0.0
    mean_mask_cov_pct = float(np.mean(mask_pixel_recalls)) if mask_pixel_recalls else 0.0

    row: Dict[str, Any] = {
        "model": label,
        "params_m": round(params_m, 3),
        "size_mb": round(size_mb, 2),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision_pct": round(precision, 2),
        "recall_pct": round(recall, 2),
        "f1_pct": round(f1, 2),
        "fpr_pct": round(fpr, 2),
        "accuracy_pct": round(accuracy, 2),
        "cpu_ms_per_img": round(cpu_ms_per_img, 2),
        "mask_hit_top1_pct": round(mask_hit_top1_pct, 2),
        "mask_hit_any_pct": round(mask_hit_any_pct, 2),
        "mean_gt_mask_cov_pct": round(mean_mask_cov_pct, 2),
        "mask_hit_top1_count": f"{mask_hit_top1}/{tp}",
        "fp_images": fp_names,
        "fn_count": len(fn_names),
    }
    if extra:
        row.update(extra)
    print(
        f"  {label:52s} | F1={row['f1_pct']:5.2f}% | P={row['precision_pct']:5.2f}% | "
        f"R={row['recall_pct']:5.2f}% | FPR={row['fpr_pct']:5.2f}% | Acc={row['accuracy_pct']:5.2f}% | "
        f"TP={tp:3d} FP={fp:3d} TN={tn:3d} FN={fn:3d} | {row['cpu_ms_per_img']:6.1f} ms | "
        f"MaskHit={row['mask_hit_top1_pct']:5.1f}% ({mask_hit_top1}/{tp})",
        flush=True,
    )
    return row


def eval_firegrounder_stacks(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    print("\n=== Evaluating FireGrounder-4L Layer-1 + Stage-2 Stacks (768px ONNX CPU) ===", flush=True)
    cam_dummy = CameraCalibrationProfile.from_fov(640, 640, 65.0, 2.8, 20.0)
    pipe = FireCCTV4LayerPipeline(SOUP_M3_ONNX, cam_dummy, lifting_weights=None, conf_thr=0.25, num_threads=4)

    ver_micro = Stage2ContextROIVerifier(STAGE2_MICRO_ONNX, Stage2VerifierConfig(), num_threads=2)
    ver_mnv3 = Stage2ContextROIVerifier(STAGE2_MNV3S_ONNX, Stage2VerifierConfig(), num_threads=2)

    l1_params_m = 2.86
    l1_size_mb = SOUP_M3_ONNX.stat().st_size / 1e6
    micro_params_m = count_onnx_params(STAGE2_MICRO_ONNX) / 1e6
    micro_size_mb = STAGE2_MICRO_ONNX.stat().st_size / 1e6
    mnv3_params_m = count_onnx_params(STAGE2_MNV3S_ONNX) / 1e6
    mnv3_size_mb = STAGE2_MNV3S_ONNX.stat().st_size / 1e6

    # Warmup Layer-1 & Stage-2 (3 frames)
    for rec in records[:3]:
        im = rec["img_bgr"]
        dets = pipe.detect_layer1(im, conf_thr=0.28)
        if dets:
            ver_micro.score_roi(im, dets[0].box_xyxy)
            ver_mnv3.score_roi(im, dets[0].box_xyxy)

    l1_ms_total = 0.0
    micro_ms_total = 0.0
    mnv3_ms_total = 0.0
    micro_calls = 0
    mnv3_calls = 0

    raw_dets_per_img: List[List[SimpleDet]] = []
    micro_scores_per_img: List[List[float]] = []
    mnv3_scores_per_img: List[List[float]] = []

    max_cand = Stage2VerifierConfig().max_candidates_per_frame

    for rec in records:
        im = rec["img_bgr"]
        t0 = time.perf_counter()
        dets = pipe.detect_layer1(im, conf_thr=0.28)
        l1_ms_total += (time.perf_counter() - t0) * 1000.0

        # Sort by descending confidence, cap at max_candidates_per_frame for Stage-2
        dets_sorted = sorted(dets, key=lambda d: float(d.conf), reverse=True)
        sdets = [
            SimpleDet(
                box_xyxy=(float(d.box_xyxy[0]), float(d.box_xyxy[1]), float(d.box_xyxy[2]), float(d.box_xyxy[3])),
                conf=float(d.conf),
                kx=float(d.kx),
                ky=float(d.ky),
            )
            for d in dets_sorted
        ]
        raw_dets_per_img.append(sdets)

        cands = sdets[:max_cand]
        t1 = time.perf_counter()
        pm = [ver_micro.score_roi(im, d.box_xyxy) for d in cands]
        if cands:
            micro_ms_total += (time.perf_counter() - t1) * 1000.0
            micro_calls += len(cands)
        micro_scores_per_img.append(pm + [0.0] * max(0, len(sdets) - len(cands)))

        t2 = time.perf_counter()
        pn = [ver_mnv3.score_roi(im, d.box_xyxy) for d in cands]
        if cands:
            mnv3_ms_total += (time.perf_counter() - t2) * 1000.0
            mnv3_calls += len(cands)
        mnv3_scores_per_img.append(pn + [0.0] * max(0, len(sdets) - len(cands)))

    del pipe, ver_micro, ver_mnv3
    gc.collect()

    n = len(records)
    l1_ms = l1_ms_total / n
    micro_ms = micro_ms_total / n
    mnv3_ms = mnv3_ms_total / n

    def filter_l1(conf_thr: float) -> List[List[SimpleDet]]:
        return [[d for d in sdets if d.conf >= conf_thr] for sdets in raw_dets_per_img]

    def filter_stage2(scores_per_img: List[List[float]], mode: str, val_thr: float = 0.425) -> List[List[SimpleDet]]:
        out = []
        for sdets, ps in zip(raw_dets_per_img, scores_per_img):
            kept = []
            for d, p in zip(sdets, ps):
                c = d.conf
                if mode == "geom_mean":
                    ok = (c >= 0.28) and (float(np.sqrt(c * p)) >= 0.45)
                elif mode == "soft_rescue":
                    ok = (c >= 0.50 and p >= 0.25) or (0.28 <= c < 0.50 and p >= val_thr)
                else:
                    raise ValueError(mode)
                if ok:
                    kept.append(d)
            out.append(kept)
        return out

    rows: List[Dict[str, Any]] = []
    rows.append(compute_metrics(
        "YOLO26n V6-Soup M3 (768px, conf=0.50)",
        records, filter_l1(0.50), l1_ms, l1_params_m, l1_size_mb,
        extra={"group": "ours", "primary": True, "policy": "l1_conf_0.50"},
    ))
    rows.append(compute_metrics(
        "YOLO26n V6-Soup M3 (768px, conf=0.28)",
        records, filter_l1(0.28), l1_ms, l1_params_m, l1_size_mb,
        extra={"group": "ours", "primary": True, "policy": "l1_conf_0.28"},
    ))
    rows.append(compute_metrics(
        "YOLO26n V6-Soup + Stage-2 Micro-v2 (GeomMean>=0.45)",
        records, filter_stage2(micro_scores_per_img, "geom_mean"),
        l1_ms + micro_ms, l1_params_m + micro_params_m, l1_size_mb + micro_size_mb,
        extra={
            "group": "ours", "primary": True, "policy": "geom_mean_0.45",
            "stage2_ms_per_img": round(micro_ms, 2), "stage2_roi_calls": micro_calls,
        },
    ))
    rows.append(compute_metrics(
        "YOLO26n V6-Soup + Stage-2 Micro-v2 (Soft-Rescue)",
        records, filter_stage2(micro_scores_per_img, "soft_rescue"),
        l1_ms + micro_ms, l1_params_m + micro_params_m, l1_size_mb + micro_size_mb,
        extra={
            "group": "ours", "primary": False, "policy": "soft_rescue",
            "stage2_ms_per_img": round(micro_ms, 2), "stage2_roi_calls": micro_calls,
        },
    ))
    rows.append(compute_metrics(
        "YOLO26n V6-Soup + Stage-2 MNV3-S (GeomMean>=0.45)",
        records, filter_stage2(mnv3_scores_per_img, "geom_mean"),
        l1_ms + mnv3_ms, l1_params_m + mnv3_params_m, l1_size_mb + mnv3_size_mb,
        extra={
            "group": "ours", "primary": True, "policy": "geom_mean_0.45",
            "stage2_ms_per_img": round(mnv3_ms, 2), "stage2_roi_calls": mnv3_calls,
        },
    ))
    rows.append(compute_metrics(
        "YOLO26n V6-Soup + Stage-2 MNV3-S (Soft-Rescue)",
        records, filter_stage2(mnv3_scores_per_img, "soft_rescue"),
        l1_ms + mnv3_ms, l1_params_m + mnv3_params_m, l1_size_mb + mnv3_size_mb,
        extra={
            "group": "ours", "primary": False, "policy": "soft_rescue",
            "stage2_ms_per_img": round(mnv3_ms, 2), "stage2_roi_calls": mnv3_calls,
        },
    ))
    return rows


def eval_dfire_detector(
    name: str,
    weight_path: Path,
    cls_ctor,
    records: List[Dict[str, Any]],
    imgsz: int = 640,
) -> List[Dict[str, Any]]:
    print(f"\n=== Evaluating {name} ({weight_path.name}, imgsz={imgsz}, CPU batch=1) ===", flush=True)
    model = cls_ctor(str(weight_path))
    params_m = sum(p.numel() for p in model.model.parameters()) / 1e6
    size_mb = weight_path.stat().st_size / 1e6

    # Warmup 3 images
    for rec in records[:3]:
        model.predict(rec["img_bgr"], imgsz=imgsz, conf=0.10, device="cpu", verbose=False)

    ms_total = 0.0
    all_fire_dets: List[List[SimpleDet]] = []

    for rec in records:
        im = rec["img_bgr"]
        t0 = time.perf_counter()
        res = model.predict(im, imgsz=imgsz, conf=0.10, device="cpu", verbose=False)[0]
        ms_total += (time.perf_counter() - t0) * 1000.0

        dets: List[SimpleDet] = []
        if res.boxes is not None and len(res.boxes) > 0:
            names = res.names
            for i in range(len(res.boxes)):
                cls_id = int(res.boxes.cls[i].item())
                cname = str(names[cls_id]).lower()
                if cname != "fire":
                    continue
                c = float(res.boxes.conf[i].item())
                xyxy = res.boxes.xyxy[i].tolist()
                dets.append(SimpleDet(
                    box_xyxy=(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
                    conf=c,
                    kx=0.5 * (float(xyxy[0]) + float(xyxy[2])),
                    ky=float(xyxy[3]),
                ))
        all_fire_dets.append(dets)

    del model
    gc.collect()

    cpu_ms = ms_total / len(records)

    def at_conf(thr: float) -> List[List[SimpleDet]]:
        return [[d for d in dets if d.conf >= thr] for dets in all_fire_dets]

    rows = [
        compute_metrics(
            f"{name} (D-Fire, conf=0.50)",
            records, at_conf(0.50), cpu_ms, params_m, size_mb,
            extra={"group": "sota_dfire", "primary": True, "conf_thr": 0.50, "imgsz": imgsz},
        ),
        compute_metrics(
            f"{name} (D-Fire, conf=0.25)",
            records, at_conf(0.25), cpu_ms, params_m, size_mb,
            extra={"group": "sota_dfire", "primary": False, "conf_thr": 0.25, "imgsz": imgsz},
        ),
    ]
    return rows


def plot_comparison(rows: List[Dict[str, Any]], out_png: Path) -> None:
    """Generate a clean 2-panel publication chart: F1/Recall/FPR bars + CPU Latency vs F1 Pareto."""
    primary = [r for r in rows if r.get("primary", False)]

    short_names = {
        "YOLO26n V6-Soup M3 (768px, conf=0.50)": "V6-Soup M3 (@0.50)",
        "YOLO26n V6-Soup M3 (768px, conf=0.28)": "V6-Soup M3 (@0.28)",
        "YOLO26n V6-Soup + Stage-2 Micro-v2 (GeomMean>=0.45)": "V6-Soup + Micro-v2\n(Ours, 31.6K)",
        "YOLO26n V6-Soup + Stage-2 MNV3-S (GeomMean>=0.45)": "V6-Soup + MNV3-S\n(Ours, 1.0M)",
        "YOLOv9s (D-Fire, conf=0.50)": "YOLOv9s (D-Fire)",
        "YOLO12s (D-Fire, conf=0.50)": "YOLO12s (D-Fire)",
        "RT-DETR-L (D-Fire, conf=0.50)": "RT-DETR-L (D-Fire)",
    }

    labels = [short_names.get(r["model"], r["model"]) for r in primary]
    f1s = [r["f1_pct"] for r in primary]
    recs = [r["recall_pct"] for r in primary]
    fprs = [r["fpr_pct"] for r in primary]
    ms = [r["cpu_ms_per_img"] for r in primary]
    groups = [r["group"] for r in primary]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.8), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # --- Panel A: Horizontal grouped bars (F1, Recall, FPR) ---
    y = np.arange(len(primary))
    h = 0.26
    bars_f1 = ax1.barh(y - h, f1s, height=h, color="#1f77b4", label="F1 Score (%)")
    bars_rec = ax1.barh(y, recs, height=h, color="#2ca02c", alpha=0.88, label="Recall (%)")
    bars_fpr = ax1.barh(y + h, fprs, height=h, color="#d62728", alpha=0.88, label="FPR on 107 Hard Negs (%) ↓")

    for b in bars_f1:
        w = b.get_width()
        ax1.text(w + 1.0, b.get_y() + b.get_height() / 2, f"{w:.1f}%", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#144c73")
    for b in bars_rec:
        w = b.get_width()
        ax1.text(w + 1.0, b.get_y() + b.get_height() / 2, f"{w:.1f}%", va="center", ha="left", fontsize=7.8, color="#1b6b1b")
    for b in bars_fpr:
        w = b.get_width()
        ax1.text(w + 1.0, b.get_y() + b.get_height() / 2, f"{w:.1f}%", va="center", ha="left", fontsize=7.8, color="#8f1819")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 114)
    ax1.set_xlabel("Percentage (%)")
    ax1.set_title("(a) BoWFire Zero-Shot Classification (119 Fire / 107 Hard Negs)", fontweight="bold", pad=26)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=3, frameon=False, fontsize=8.1)

    # --- Panel B: CPU Latency vs F1 Pareto Scatter ---
    # Hand-tuned callout positions (data-space xytext) for zero overlap
    callout_cfg = {
        "V6-Soup M3 (@0.50)": (235, 92.6, "left"),
        "V6-Soup + MNV3-S (Ours, 1.0M)": (740, 87.3, "left"),
        "V6-Soup + Micro-v2 (Ours, 31.6K)": (740, 84.5, "left"),
        "V6-Soup M3 (@0.28)": (235, 83.2, "left"),
        "YOLOv9s (D-Fire)": (540, 94.6, "left"),
        "YOLO12s (D-Fire)": (740, 91.0, "left"),
        "RT-DETR-L (D-Fire)": (2150, 95.3, "right"),
    }

    for r, lbl, x_val, y_val, fpr_val, grp in zip(primary, labels, ms, f1s, fprs, groups):
        is_ours = grp == "ours"
        color = "#1f77b4" if is_ours else "#e67e22"
        marker = "o" if is_ours else "s"
        size = 130 if "Micro-v2" in lbl else 95
        edge = "#0b2e4d" if "Micro-v2" in lbl else "#333333"
        lw = 2.0 if "Micro-v2" in lbl else 1.0
        ax2.scatter(x_val, y_val, s=size, c=color, marker=marker, edgecolors=edge, linewidths=lw, zorder=5)

        clean_lbl = lbl.replace("\n", " ")
        tx, ty, ha = callout_cfg.get(clean_lbl, (x_val * 1.15, y_val + 1.0, "left"))
        ax2.annotate(
            f"{clean_lbl}\n({x_val:.0f} ms, FPR {fpr_val:.1f}%)",
            xy=(x_val, y_val),
            xytext=(tx, ty),
            textcoords="data",
            fontsize=7.7,
            ha=ha,
            va="center",
            fontweight="bold" if "Micro-v2" in clean_lbl or "@0.50" in clean_lbl else "normal",
            color="#0b2e4d" if is_ours else "#7a3b00",
            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.85, shrinkA=2, shrinkB=5),
            zorder=4,
        )

    # Legend proxies
    ax2.scatter([], [], s=95, c="#1f77b4", marker="o", edgecolors="#333333", label="FireGrounder-4L Layer 1 (Ours, ONNX M3, 768px)")
    ax2.scatter([], [], s=95, c="#e67e22", marker="s", edgecolors="#333333", label="External SOTA Detectors (D-Fire, PyTorch FP32, 640px)")

    ax2.set_xscale("log")
    ax2.set_xlabel("Single-Frame CPU Latency (ms/img, log scale) ↓")
    ax2.set_ylabel("Zero-Shot F1 Score (%) ↑")
    ax2.set_title("(b) Accuracy vs. CPU Latency Trade-off (Top-Left = Best)", fontweight="bold", pad=26)
    ax2.set_ylim(79.5, 100.5)
    ax2.set_xlim(215, 3400)
    ax2.grid(True, which="both", linestyle="--", alpha=0.32)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.9)

    fig.suptitle("BoWFire (226 Images) Zero-Shot Fire Detection Benchmark", fontsize=12.8, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved comparison figure -> {out_png}", flush=True)


def main() -> None:
    t_start = time.perf_counter()
    records, ds_summary = load_bowfire_dataset()
    print(f"Verified BoWFire dataset: {ds_summary}", flush=True)

    rows: List[Dict[str, Any]] = []
    rows.extend(eval_firegrounder_stacks(records))
    rows.extend(eval_dfire_detector("YOLOv9s", DFIRE_DIR / "yolov9s_best.pt", YOLO, records, imgsz=640))
    rows.extend(eval_dfire_detector("YOLO12s", DFIRE_DIR / "yolo12s_best.pt", YOLO, records, imgsz=640))
    rows.extend(eval_dfire_detector("RT-DETR-L", DFIRE_DIR / "rtdetr_l_best.pt", RTDETR, records, imgsz=640))

    payload = {
        "benchmark": "BoWFire-226 Zero-Shot 2D Fire Detection & Mask-Hit Localization",
        "dataset": ds_summary,
        "notes": {
            "protocol": "Zero-shot evaluation on all 226 BoWFire test images (119 fire, 107 hard negatives). Single-image CPU inference (batch=1) after 3 warmup images.",
            "dfire_class_filter": "External D-Fire detectors filtered strictly to class 'fire' (smoke detections excluded).",
            "mask_hit_definition": "Mask-Hit % = percentage of TP fire images where the top-1 confidence predicted bounding box overlaps pixel-level GT fire mask (gt > 0).",
        },
        "total_runtime_sec": round(time.perf_counter() - t_start, 2),
        "results": rows,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark JSON -> {OUT_JSON}", flush=True)

    plot_comparison(rows, OUT_PNG)

    print("\n================ SUMMARY TABLE (ALL EVALUATED CONFIGS) ================")
    header = f"{'Model':52s} | {'F1':>6s} | {'Prec':>6s} | {'Rec':>6s} | {'FPR':>6s} | {'Acc':>6s} | {'ms/img':>7s} | {'MaskHit':>7s}"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['model']:52s} | {r['f1_pct']:5.2f}% | {r['precision_pct']:5.2f}% | {r['recall_pct']:5.2f}% | "
            f"{r['fpr_pct']:5.2f}% | {r['accuracy_pct']:5.2f}% | {r['cpu_ms_per_img']:7.1f} | {r['mask_hit_top1_pct']:6.1f}%"
        )


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "models" / "ROI_Refiner"))
from narrow_localizer import ROIRefinerInference, _crop_square, _prepare_image  # noqa: E402


def summarize(errors):
    a = np.asarray(errors, dtype=np.float64)
    if not len(a):
        return {"n": 0, "mae_px": None, "median_px": None, "p90_px": None,
                "pck10": None, "pck25": None}
    return {
        "n": int(len(a)),
        "mae_px": float(a.mean()),
        "median_px": float(np.median(a)),
        "p90_px": float(np.percentile(a, 90)),
        "pck10": float(np.mean(a <= 10.0)),
        "pck25": float(np.mean(a <= 25.0)),
    }


def main():
    pred_path = ROOT / "output" / "firebase_yolo26_raw_predictions.json"
    pred = json.loads(pred_path.read_text(encoding="utf-8"))
    image_root = ROOT / "datasets" / "home-fire-dataset" / "test" / "images"
    ckpt = Path(r"D:\LAB\SAM_Experiment\week6_roi_result\best_roi.pth")
    threshold = 0.15
    refiner = ROIRefinerInference(ckpt, device="cpu")

    # Preserve the exact highest-confidence YOLO candidate used by the raw sweep.
    rows = []
    for item in pred:
        dets = sorted(item.get("dets", []), key=lambda d: float(d["conf"]), reverse=True)
        best = dets[0] if dets else None
        rows.append({
            "name": item["name"], "fire": int(item["fire"]),
            "gt": item["gt"], "best": best,
            "accepted": bool(best and float(best["conf"]) >= threshold),
        })

    tp = [r for r in rows if r["fire"] and r["accepted"]]
    fn = [r for r in rows if r["fire"] and not r["accepted"]]
    fp = [r for r in rows if not r["fire"] and r["accepted"]]
    tn = [r for r in rows if not r["fire"] and not r["accepted"]]

    raw_errors = []
    for r in tp:
        raw_errors.append(float(np.linalg.norm(np.asarray(r["best"]["pt"]) - np.asarray(r["gt"]))))

    # Batched ROI inference. The model is unchanged; only image preprocessing
    # and forward passes are batched to make the CPU experiment reproducible.
    refined_errors = []
    refined_rows = []
    batch_images, batch_meta, batch_rows = [], [], []
    batch_size = 32

    def flush():
        nonlocal batch_images, batch_meta, batch_rows
        if not batch_images:
            return
        x = torch.stack(batch_images, 0).to(refiner.device)
        with torch.inference_mode():
            out = refiner.model(x)
        rel = out["coord"].detach().cpu().numpy()
        prob = torch.sigmoid(out["heatmap_logits"])[..., 0:, :, :].detach().cpu().numpy()
        for i, r in enumerate(batch_rows):
            left, top, side, width, height, gx, gy, cx, cy = batch_meta[i]
            point = np.array([left, top]) + rel[i] * side
            gt = np.asarray([gx, gy])
            e = float(np.linalg.norm(point - gt))
            refined_errors.append(e)
            refined_rows.append({
                "name": r["name"], "conf": float(r["best"]["conf"]),
                "coarse_pt": r["best"]["pt"], "refined_pt": point.tolist(),
                "gt": r["gt"], "raw_error_px": float(np.linalg.norm(np.asarray(r["best"]["pt"]) - gt)),
                "refined_error_px": e,
                "roi_confidence": float(prob[i, 0].max()),
            })
        batch_images, batch_meta, batch_rows = [], [], []

    for r in tp:
        path = image_root / r["name"]
        image = Image.open(path).convert("RGB")
        coarse = np.asarray(r["best"]["pt"], dtype=np.float64)
        crop, box = _crop_square(image, coarse, refiner.roi_fraction)
        batch_images.append(_prepare_image(crop))
        gt = np.asarray(r["gt"], dtype=np.float64)
        batch_meta.append([box.left, box.top, box.side, image.width, image.height,
                           gt[0], gt[1], coarse[0], coarse[1]])
        batch_rows.append(r)
        if len(batch_images) >= batch_size:
            flush()
    flush()

    n_pos = sum(r["fire"] for r in rows)
    n_neg = len(rows) - n_pos
    result = {
        "protocol": {
            "predictions": str(pred_path), "checkpoint": str(ckpt),
            "threshold": threshold, "roi_fraction": refiner.roi_fraction,
            "device": str(refiner.device), "images": len(rows),
            "positive_images": n_pos, "negative_images": n_neg,
            "selection": "highest-confidence YOLO keypoint per image; ROI applied only to accepted positive detections",
        },
        "detection": {
            "tp": len(tp), "fn": len(fn), "fp": len(fp), "tn": len(tn),
            "recall": len(tp) / n_pos if n_pos else None,
            "precision": len(tp) / (len(tp) + len(fp)) if tp or fp else None,
            "f1": 2 * len(tp) / (2 * len(tp) + len(fp) + len(fn)) if (2 * len(tp) + len(fp) + len(fn)) else None,
        },
        "raw_localization_on_detected_fire": summarize(raw_errors),
        "roi_refined_localization_on_detected_fire": summarize(refined_errors),
        "missed_fire_count": len(fn),
        "notes": [
            "Conditional localization metrics are computed only on true-positive fire detections.",
            "Missed detections are reported separately because a point refiner cannot recover a missing fire.",
            "The ROI checkpoint was trained on a separate CCTV ROI protocol; this is an explicit domain-transfer test.",
        ],
        "per_image": refined_rows,
    }
    out = ROOT / "output" / "firebase_yolo26_roi_end2end.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in result if k != "per_image"}, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PYTORCH_DEVICE = "cpu"
WEIGHTS = ROOT / "models" / "FireBase_YOLO26" / "best.pt"
DATASET = ROOT / "datasets" / "home-fire-dataset"
VAL_CACHE = ROOT / "output" / "firebase_yolo26_val_predictions.json"
TEST_CACHE = ROOT / "output" / "firebase_yolo26_raw_predictions.json"


def load_gt(split: str, name: str):
    label = DATASET / split / "labels" / (Path(name).stem + ".txt")
    lines = [x.strip() for x in label.read_text().splitlines() if x.strip()] if label.exists() else []
    if not lines:
        return 0, [0.0, 0.0]
    vals = lines[0].split()
    # YOLO pose: cls xc yc w h kx ky vis
    image = Image.open(DATASET / split / "images" / name)
    return 1, [float(vals[5]) * image.width, float(vals[6]) * image.height]


def infer_split(split: str, out_path: Path):
    from ultralytics import YOLO
    model = YOLO(str(WEIGHTS))
    source = DATASET / split / "images"
    rows = []
    start = time.perf_counter()
    results = model.predict(source=str(source), conf=0.001, imgsz=384,
                            device=PYTORCH_DEVICE, verbose=False, stream=True)
    for result in results:
        name = Path(result.path).name
        fire, gt = load_gt(split, name)
        dets = []
        boxes = result.boxes
        kps = result.keypoints
        if boxes is not None and len(boxes):
            confs = boxes.conf.cpu().numpy()
            xy = kps.xy.cpu().numpy() if kps is not None and len(kps) else None
            xyxy = boxes.xyxy.cpu().numpy()
            for i, conf in enumerate(confs):
                pt = xy[i][0].tolist() if xy is not None and i < len(xy) else [0.0, 0.0]
                dets.append({"conf": float(conf), "area": float(max(0, xyxy[i][2]-xyxy[i][0]) * max(0, xyxy[i][3]-xyxy[i][1])), "pt": [float(pt[0]), float(pt[1])]})
        rows.append({"name": name, "fire": fire, "gt": gt, "dets": sorted(dets, key=lambda d: d["conf"], reverse=True)})
    out_path.write_text(json.dumps(rows), encoding="utf-8")
    print(f"inferred={split} images={len(rows)} seconds={time.perf_counter()-start:.1f}")
    return rows


def error(row, det):
    return float(np.linalg.norm(np.asarray(det["pt"], float) - np.asarray(row["gt"], float)))


def evaluate(rows, threshold):
    tp = fp = fn = tn = 0
    loc = []
    good25 = []
    for r in rows:
        d = r["dets"][0] if r["dets"] else None
        accept = d is not None and d["conf"] >= threshold
        if r["fire"]:
            if accept:
                tp += 1
                e = error(r, d); loc.append(e); good25.append(e <= 25)
            else: fn += 1
        elif accept: fp += 1
        else: tn += 1
    n = len(loc)
    return {
        "threshold": threshold, "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "n_loc": n,
        "mae_px": float(np.mean(loc)) if loc else None,
        "median_px": float(np.median(loc)) if loc else None,
        "p90_px": float(np.percentile(loc, 90)) if loc else None,
        "pck25": float(np.mean(good25)) if good25 else None,
        "full_fire_localization_mae_proxy": float(np.sum(loc) / (tp + fn)) if loc else None,
    }


def calibration_bins(rows, bins=10):
    # CCNet-style post-hoc quality calibration: estimate P(error <= 25px)
    # from validation detections only. This is intentionally a diagnostic
    # calibration score; it does not retrain or alter YOLO coordinates.
    items = []
    for r in rows:
        d = r["dets"][0] if r["dets"] else None
        if d is None: continue
        target = float(r["fire"] and error(r, d) <= 25.0)
        items.append((float(d["conf"]), target))
    items.sort()
    table = []
    for chunk in np.array_split(np.asarray(items, float), min(bins, len(items))):
        if len(chunk):
            table.append({"conf_min": float(chunk[:,0].min()), "conf_max": float(chunk[:,0].max()),
                          "mean_conf": float(chunk[:,0].mean()), "empirical_pck25": float(chunk[:,1].mean()), "n": int(len(chunk))})
    return table


def main():
    val = json.loads(VAL_CACHE.read_text()) if VAL_CACHE.exists() else infer_split("val", VAL_CACHE)
    test = json.loads(TEST_CACHE.read_text())
    thresholds = [0.01, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    val_sweep = [evaluate(val, t) for t in thresholds]
    # Selection is validation-only. Primary operating point is max F1;
    # ties prefer higher recall.
    selected = max(val_sweep, key=lambda x: (x["f1"], x["recall"]))
    test_result = evaluate(test, selected["threshold"])
    result = {
        "protocol": {"weights": str(WEIGHTS), "imgsz": 384, "device": PYTORCH_DEVICE,
                     "selection_split": "val", "evaluation_split": "test",
                     "selection_rule": "max validation F1, tie-break by recall",
                     "test_images": len(test), "val_images": len(val)},
        "selected_threshold": selected["threshold"],
        "selected_val": selected,
        "test_at_val_selected_threshold": test_result,
        "val_sweep": val_sweep,
        "validation_confidence_calibration": calibration_bins(val),
        "interpretation": [
            "The calibration table estimates PCK@25 from validation confidence bins, following the confidence-quality goal of CCNet.",
            "It is post-hoc and does not change keypoint coordinates; it changes acceptance/rejection policy.",
            "Integral/DARK require a heatmap head and are not applied to this direct YOLO keypoint checkpoint.",
        ],
    }
    out = ROOT / "output" / "firebase_yolo26_2d_calibration_benchmark.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in result if k not in ("val_sweep", "validation_confidence_calibration")}, indent=2))


if __name__ == "__main__":
    main()

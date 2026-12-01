"""Prototype SAM2 masks as auxiliary input for the frozen V4 flame-foot point.

Only train and validation are read. The V4 detector checkpoint is never modified.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import Sam2Model, Sam2Processor


PROJECT = Path(r"D:\LAB\FireGrounder-V3")
DD = PROJECT / "DDAF_Reproduction"
DATA = DD / "work/data"
OUT = PROJECT / "output/v4_sam2_mask_foot"
V4_VAL = DD / "results/v4_validation_640_cpu/per_image.csv"
TRAIN_BOXES = PROJECT / "kaggle_selector_assets/train_v4_boxes.json"
MODEL_ID = "facebook/sam2.1-hiera-tiny"
SIDE = 128
V4_WEIGHTS = PROJECT / "kaggle_outputs/flamefoot-train/runs/v4_targeted/weights/best.pt"


def records_for(split: str):
    if split == "train":
        data = json.loads(TRAIN_BOXES.read_text(encoding="utf-8"))
        result = []
        for name, row in data["records"].items():
            result.append({"image": name, "box": row["box"], "gt": row["gt_px"],
                           "v4": None, "split": split})
        return result
    if split != "val":
        raise ValueError("Only train/val are permitted; test is intentionally locked.")
    result = []
    with V4_VAL.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["v4_box"] and row["gt_px"] and row["v4_px"]:
                result.append({"image": row["image"], "box": json.loads(row["v4_box"]),
                               "gt": json.loads(row["gt_px"]), "v4": json.loads(row["v4_px"]),
                               "v4_error": float(row["v4_error_px"]), "split": split})
    return result


def crop_geometry(box):
    x1, y1, x2, y2 = map(float, box)
    side = max(x2 - x1, y2 - y1, 48.0) * 1.65
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return cx - side / 2, cy - side / 2, side


def crop_pair(image, mask, box, gt):
    h, w = image.shape[:2]
    x0, y0, side = crop_geometry(box)
    ix0, iy0 = math.floor(x0), math.floor(y0)
    ix1, iy1 = math.ceil(x0 + side), math.ceil(y0 + side)
    canvas = np.zeros((iy1 - iy0, ix1 - ix0, 4), dtype=np.uint8)
    ax0, ay0, ax1, ay1 = max(ix0, 0), max(iy0, 0), min(ix1, w), min(iy1, h)
    if ax1 > ax0 and ay1 > ay0:
        canvas[ay0 - iy0:ay1 - iy0, ax0 - ix0:ax1 - ix0, :3] = image[ay0:ay1, ax0:ax1]
        canvas[ay0 - iy0:ay1 - iy0, ax0 - ix0:ax1 - ix0, 3] = mask[ay0:ay1, ax0:ax1].astype(np.uint8) * 255
    patch = cv2.resize(canvas, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    target = np.asarray([(float(gt[0]) - x0) / side, (float(gt[1]) - y0) / side], dtype=np.float32)
    return patch, target, (x0, y0, side)


def mask_bottom_point(mask, box, frac):
    ys, xs = np.where(mask)
    if len(xs) < 8:
        return None
    ymax = int(ys.max())
    band = max(1, int((ymax - ys.min() + 1) * frac))
    keep = ys >= ymax - band
    return [float(np.median(xs[keep])), float(np.median(ys[keep]))]


def cache_split(split, limit=None):
    records = records_for(split)
    if limit:
        records = records[:limit]
    cache = OUT / "cache" / split
    cache.mkdir(parents=True, exist_ok=True)
    processor = Sam2Processor.from_pretrained(MODEL_ID)
    model = Sam2Model.from_pretrained(MODEL_ID).eval()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    started = time.perf_counter()
    for i, record in enumerate(records, 1):
        target = cache / f"{Path(record['image']).stem}.npz"
        if target.exists():
            continue
        image_path = DATA / split / "images" / record["image"]
        bgr = cv2.imread(str(image_path))
        if bgr is None:
            raise FileNotFoundError(image_path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        inputs = processor(images=pil, input_boxes=[[record["box"]]], return_tensors="pt")
        with torch.inference_mode():
            outputs = model(**inputs)
        quality = outputs.iou_scores[0, 0]
        idx = int(torch.argmax(quality))
        masks = processor.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"])[0]
        mask = masks[0, idx].numpy().astype(bool)
        patch, target_xy, geom = crop_pair(rgb, mask, record["box"], record["gt"])
        pred = record.get("v4")
        mask_pt = {str(frac): mask_bottom_point(mask, record["box"], frac)
                   for frac in (.01, .03, .05, .10, .20)}
        meta = {**record, "crop_geometry": list(geom), "sam_iou_score": float(quality[idx]),
                "sam_mask_area": int(mask.sum()), "mask_bottom_candidates": mask_pt,
                "mask_index": idx}
        np.savez_compressed(target, patch=patch, target=target_xy,
                            metadata=np.asarray(json.dumps(meta)))
        if i % 25 == 0 or i == len(records):
            elapsed = time.perf_counter() - started
            print(f"{split}: cached {i}/{len(records)} ({elapsed:.1f}s)", flush=True)
    del model


class MaskFootNet(nn.Module):
    def __init__(self, in_channels=4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 5, 2, 2), nn.BatchNorm2d(32), nn.SiLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.SiLU(),
            nn.Conv2d(64, 96, 3, 2, 1), nn.BatchNorm2d(96), nn.SiLU(),
            nn.Conv2d(96, 128, 3, 2, 1), nn.BatchNorm2d(128), nn.SiLU(),
            nn.Conv2d(128, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.SiLU(),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128 * 8 * 8, 128), nn.SiLU(),
                                  nn.Dropout(.25), nn.Linear(128, 2))

    def forward(self, x):
        return self.head(self.features(x))


def load_cache(split):
    x, y, metas, patches = [], [], [], []
    for path in sorted((OUT / "cache" / split).glob("*.npz")):
        d = np.load(path, allow_pickle=False)
        patch = d["patch"]
        meta = json.loads(str(d["metadata"]))
        patches.append(patch)
        x.append(np.transpose(patch.astype(np.float32) / 255.0, (2, 0, 1)))
        y.append(d["target"].astype(np.float32))
        metas.append(meta)
    return np.asarray(x, np.float32), np.asarray(y, np.float32), metas, patches


def attach_train_points():
    """Attach frozen V4 point predictions to the cached train examples."""
    from ultralytics import YOLO
    import sys
    sys.path.insert(0, str(DD))
    sys.path.insert(0, str(DD / "vendor/yolov5"))
    from compare import decode_input
    from utils.general import scale_coords

    model = YOLO(str(V4_WEIGHTS))
    model.model.cpu().eval()
    files = sorted((OUT / "cache/train").glob("*.npz"))
    for i, path in enumerate(files, 1):
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["metadata"]))
        if meta.get("v4") is not None:
            continue
        bgr = cv2.imread(str(DATA / "train/images" / meta["image"]))
        tensor, ratio, pad = decode_input(bgr, 640, torch.device("cpu"))
        with torch.inference_mode():
            result = model.predict(tensor, imgsz=640, device="cpu", conf=.001, iou=.65,
                                   max_det=100, verbose=False)[0]
        boxes = result.boxes.xyxy.clone()
        scores = result.boxes.conf
        points = result.keypoints.xy[:, 0].clone() if result.keypoints is not None else None
        scale_coords(tensor.shape[2:], boxes, bgr.shape[:2], ratio_pad=(ratio, pad))
        if points is not None and len(points):
            points[:, 0] = (points[:, 0] - pad[0]) / ratio[0]
            points[:, 1] = (points[:, 1] - pad[1]) / ratio[1]
            eligible = [j for j in range(len(scores)) if float(scores[j]) >= .25]
            selected = max(eligible, key=lambda j: (
                float((boxes[j, 2]-boxes[j, 0]) * (boxes[j, 3]-boxes[j, 1])), float(scores[j])
            ), default=None)
            if selected is not None:
                meta["v4"] = points[selected].tolist()
                meta["v4_score"] = float(scores[selected])
        np.savez_compressed(path, patch=d["patch"], target=d["target"],
                            metadata=np.asarray(json.dumps(meta)))
        if i % 50 == 0 or i == len(files):
            print(f"attached V4 points {i}/{len(files)}", flush=True)


def input_with_v4(patches, targets_abs, metas):
    xs, targets, keep = [], [], []
    gx = np.arange(SIDE, dtype=np.float32)[None, :] / SIDE
    gy = np.arange(SIDE, dtype=np.float32)[:, None] / SIDE
    for i, (patch, target_abs, meta) in enumerate(zip(patches, targets_abs, metas)):
        point = meta.get("v4")
        if point is None:
            continue
        x0, y0, side = meta["crop_geometry"]
        px, py = (float(point[0]) - x0) / side, (float(point[1]) - y0) / side
        sigma = .035
        point_map = np.exp(-((gx-px)**2 + (gy-py)**2) / (2*sigma*sigma)).astype(np.float32)
        arr = np.transpose(patch.astype(np.float32) / 255., (2, 0, 1))
        arr = np.concatenate([arr, point_map[None]], axis=0)
        target = np.asarray([target_abs[0] - px, target_abs[1] - py], dtype=np.float32)
        xs.append(arr)
        targets.append(target)
        keep.append(i)
    return np.asarray(xs, np.float32), np.asarray(targets, np.float32), keep


def train_eval(epochs=160):
    torch.manual_seed(117)
    np.random.seed(117)
    random.seed(117)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    xtr, ytr, mtr, ptr = load_cache("train")
    xva, yva, mva, pva = load_cache("val")
    if len(xtr) < 80 or len(xva) < 50:
        raise RuntimeError(f"Need cached train+val data; found {len(xtr)} train, {len(xva)} val")
    rng = np.random.default_rng(117)
    order = rng.permutation(len(xtr))
    nstop = max(32, int(.2 * len(order)))
    stop_idx, fit_idx = order[:nstop], order[nstop:]
    model = MaskFootNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-3)
    best_loss, best_state, best_epoch, patience = float("inf"), None, 0, 22
    fit_ds = TensorDataset(torch.from_numpy(xtr[fit_idx]), torch.from_numpy(ytr[fit_idx]))
    loader = DataLoader(fit_ds, batch_size=24, shuffle=True)
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            # Horizontal flip augmentation; preserve the mirrored target.
            flip = torch.rand(len(xb)) < .5
            if flip.any():
                xb[flip] = xb[flip].flip(-1)
                yb[flip, 0] = 1 - yb[flip, 0]
            xb = xb.clone()
            # Mild per-crop brightness/contrast noise; keep mask channel unchanged.
            gain = torch.empty((len(xb), 1, 1, 1)).uniform_(.85, 1.15)
            bias = torch.empty((len(xb), 1, 1, 1)).uniform_(-.05, .05)
            xb[:, :3] = (xb[:, :3] * gain + bias).clamp(0, 1)
            pred = model(xb)
            loss = nn.functional.smooth_l1_loss(pred, yb, beta=.03)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            val_loss = nn.functional.smooth_l1_loss(
                model(torch.from_numpy(xtr[stop_idx])), torch.from_numpy(ytr[stop_idx]), beta=.03).item()
        if val_loss < best_loss - 1e-5:
            best_loss, best_epoch = val_loss, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale = stale + 1 if "stale" in locals() else 1
        if epoch % 10 == 0:
            print(f"epoch={epoch} stop_loss={val_loss:.5f} best={best_loss:.5f}@{best_epoch}", flush=True)
        if stale >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        pred_local = model(torch.from_numpy(xva)).numpy()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "input_size": SIDE, "sam_model": MODEL_ID,
                "seed": 117, "train_records": len(xtr), "stop_records": len(stop_idx),
                "fit_records": len(fit_idx), "best_epoch": best_epoch}, OUT / "mask_foot_head.pt")
    rows = []
    all_v4, all_mask, all_head = [], [], []
    for i, meta in enumerate(mva):
        x0, y0, side = meta["crop_geometry"]
        pred_px = [float(x0 + pred_local[i, 0] * side), float(y0 + pred_local[i, 1] * side)]
        gt = meta["gt"]
        head_err = math.dist(pred_px, gt)
        v4_err = float(meta["v4_error"])
        candidates = meta["mask_bottom_candidates"]
        candidate_errs = {}
        for frac, point in candidates.items():
            candidate_errs[frac] = math.dist(point, gt) if point is not None else None
        all_v4.append(v4_err)
        all_head.append(head_err)
        for frac in candidates:
            all_mask.append((frac, candidate_errs[frac]))
        rows.append({"image": meta["image"], "gt_px": gt, "v4_px": meta["v4"],
                     "v4_error_px": v4_err, "sam2_iou_score": meta["sam_iou_score"],
                     "sam2_mask_area": meta["sam_mask_area"], "mask_bottom_candidates": candidates,
                     "mask_bottom_errors_px": candidate_errs, "mask_head_px": pred_px,
                     "mask_head_error_px": head_err, "delta_head_minus_v4_px": head_err-v4_err})

    def metrics(vals):
        arr = np.asarray(vals, dtype=float)
        return {"n": int(len(arr)), "mae_px": float(arr.mean()), "median_px": float(np.median(arr)),
                "p90_px": float(np.quantile(arr, .9)),
                **{f"pck{t}_count": int((arr <= t).sum()) for t in (5, 25, 50)}}

    mask_metrics = {}
    for frac in ("0.01", "0.03", "0.05", "0.1", "0.2"):
        vals = [r["mask_bottom_errors_px"][frac] for r in rows if r["mask_bottom_errors_px"][frac] is not None]
        mask_metrics[frac] = metrics(vals) if vals else None
    report = {"protocol": "Frozen V4 boxes; SAM2.1 Hiera Tiny box prompts; train-only head; validation evaluation.",
              "test_split_used": False, "sam_model": MODEL_ID, "sam_license": "Apache-2.0",
              "train_cache_records": len(xtr), "train_fit_records": len(fit_idx),
              "train_stop_records": len(stop_idx), "best_epoch": best_epoch,
              "val_images_with_v4_box_and_point": len(rows),
              "mask_area_nonempty": sum(r["sam2_mask_area"] > 0 for r in rows),
              "v4_point": metrics(all_v4), "mask_guided_head": metrics(all_head),
              "mask_bottom_heuristic_by_tail_fraction": mask_metrics,
              "note": "The head is a small 4-channel CNN trained on the available 256 V4-boxed train examples, with an internal train/stop split. Validation is exploratory for model assessment; do not treat it as an untouched final test.",
              "v4_validation_reference": json.loads((DD / "results/v4_validation_640_cpu/benchmark.json").read_text(encoding="utf-8"))}
    (OUT / "benchmark.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with (OUT / "per_image.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                          for k, v in row.items()} for row in rows)
    save_review_grid(rows, pva)
    print(json.dumps({k: report[k] for k in ("train_cache_records", "best_epoch", "val_images_with_v4_box_and_point",
                    "v4_point", "mask_guided_head", "mask_bottom_heuristic_by_tail_fraction")}, indent=2), flush=True)


def train_residual_eval(epochs=180):
    torch.manual_seed(219)
    np.random.seed(219)
    random.seed(219)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    _, ytr_abs, train_meta, train_patches = load_cache("train")
    _, yva_abs, val_meta, val_patches = load_cache("val")
    xtr, ytr, keep_tr = input_with_v4(train_patches, ytr_abs, train_meta)
    xva, yva, keep_va = input_with_v4(val_patches, yva_abs, val_meta)
    mtr = [train_meta[i] for i in keep_tr]
    mva = [val_meta[i] for i in keep_va]
    if len(xtr) < 80 or len(xva) < 50:
        raise RuntimeError(f"Need train/val with V4 points; found {len(xtr)}, {len(xva)}")
    rng = np.random.default_rng(219)
    order = rng.permutation(len(xtr))
    nstop = max(32, int(.2 * len(order)))
    stop_idx, fit_idx = order[:nstop], order[nstop:]
    model = MaskFootNet(in_channels=5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=2e-3)
    loader = DataLoader(TensorDataset(torch.from_numpy(xtr[fit_idx]), torch.from_numpy(ytr[fit_idx])),
                        batch_size=24, shuffle=True)
    best_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0
    for epoch in range(1, epochs+1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.clone(), yb.clone()
            flip = torch.rand(len(xb)) < .5
            if flip.any():
                xb[flip] = xb[flip].flip(-1)
                yb[flip, 0] = -yb[flip, 0]
            gain = torch.empty((len(xb), 1, 1, 1)).uniform_(.9, 1.1)
            bias = torch.empty((len(xb), 1, 1, 1)).uniform_(-.03, .03)
            xb[:, :3] = (xb[:, :3] * gain + bias).clamp(0, 1)
            loss = nn.functional.smooth_l1_loss(model(xb), yb, beta=.025)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            stop_loss = nn.functional.smooth_l1_loss(model(torch.from_numpy(xtr[stop_idx])),
                                                    torch.from_numpy(ytr[stop_idx]), beta=.025).item()
        if stop_loss < best_loss - 1e-5:
            best_loss, best_epoch = stop_loss, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if epoch % 10 == 0:
            print(f"residual epoch={epoch} stop_loss={stop_loss:.5f} best={best_loss:.5f}@{best_epoch}", flush=True)
        if stale >= 24:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        residuals = model(torch.from_numpy(xva)).numpy()
        stop_residuals = model(torch.from_numpy(xtr[stop_idx])).numpy()
    alphas = np.arange(0, 1.0001, .025)
    stop_scores = []
    for alpha in alphas:
        errs = []
        for j, k in enumerate(stop_idx):
            meta = mtr[k]
            side = meta["crop_geometry"][2]
            px = [meta["v4"][0] + float(alpha * stop_residuals[j, 0] * side),
                  meta["v4"][1] + float(alpha * stop_residuals[j, 1] * side)]
            errs.append(math.dist(px, meta["gt"]))
        stop_scores.append((float(np.mean(errs)), int(np.sum(np.asarray(errs) <= 25)), float(alpha)))
    chosen_alpha = min(stop_scores, key=lambda item: (item[0], -item[1]))[2]
    v4_errors, residual_errors, changes, rows = [], [], [], []
    for i, meta in enumerate(mva):
        side = meta["crop_geometry"][2]
        pred = [meta["v4"][0] + float(residuals[i, 0] * side),
                meta["v4"][1] + float(residuals[i, 1] * side)]
        fused = [meta["v4"][0] + float(chosen_alpha * residuals[i, 0] * side),
                 meta["v4"][1] + float(chosen_alpha * residuals[i, 1] * side)]
        v4_error = float(meta["v4_error"])
        error = math.dist(pred, meta["gt"])
        fused_error = math.dist(fused, meta["gt"])
        v4_errors.append(v4_error)
        residual_errors.append(error)
        changes.append(error-v4_error)
        rows.append({"image": meta["image"], "gt_px": meta["gt"], "v4_px": meta["v4"],
                     "v4_error_px": v4_error, "sam2_iou_score": meta["sam_iou_score"],
                     "mask_bottom_3pct_px": meta["mask_bottom_candidates"]["0.03"],
                     "residual_head_px": pred, "residual_head_error_px": error,
                     "stop_tuned_fused_px": fused, "stop_tuned_fused_error_px": fused_error,
                     "delta_error_px": error-v4_error})

    def metrics(values):
        a = np.asarray(values, dtype=float)
        return {"n": len(a), "mae_px": float(a.mean()), "median_px": float(np.median(a)),
                "p90_px": float(np.quantile(a, .9)),
                **{f"pck{t}_count": int((a <= t).sum()) for t in (5, 25, 50)}}

    report = {"protocol": "Frozen V4 point+box; SAM2 mask and V4-point prompt; train-only residual head; validation evaluation.",
              "train_examples_with_v4_point": len(xtr), "fit_examples": len(fit_idx),
              "stop_examples": len(stop_idx), "best_epoch": best_epoch,
              "fusion_alpha_selected_on_train_stop": chosen_alpha,
              "train_stop_alpha_selection_metrics": {"mae_px": min(stop_scores)[0],
                                                      "pck25_count": max((s[1] for s in stop_scores if s[0] == min(x[0] for x in stop_scores)), default=0)},
              "val_examples_with_v4_point": len(mva), "v4_point": metrics(v4_errors),
              "mask_guided_residual_head": metrics(residual_errors),
              "v4_plus_stop_tuned_mask_residual": metrics([r["stop_tuned_fused_error_px"] for r in rows]),
              "paired_fused_changes": {
                  "improved_images": sum(r["stop_tuned_fused_error_px"] < r["v4_error_px"] for r in rows),
                  "worsened_images": sum(r["stop_tuned_fused_error_px"] > r["v4_error_px"] for r in rows),
                  "unchanged_images": sum(r["stop_tuned_fused_error_px"] == r["v4_error_px"] for r in rows),
                  "mean_error_delta_px_fused_minus_v4": float(np.mean([
                      r["stop_tuned_fused_error_px"]-r["v4_error_px"] for r in rows]))},
              "paired_changes": {"improved_images": int((np.asarray(changes) < -1e-6).sum()),
                                 "worsened_images": int((np.asarray(changes) > 1e-6).sum()),
                                 "unchanged_images": int((np.abs(changes) <= 1e-6).sum()),
                                 "mean_error_delta_px_head_minus_v4": float(np.mean(changes))},
              "note": "V4 frozen. Head trained on a train-only 80/20 fit/stop split; validation exploratory; test split untouched.",
              "v4_validation_reference": json.loads((DD / "results/v4_validation_640_cpu/benchmark.json").read_text(encoding="utf-8"))}
    torch.save({"state_dict": model.state_dict(), "input_size": SIDE, "in_channels": 5,
                "seed": 219, "train_records": len(xtr), "best_epoch": best_epoch}, OUT / "mask_residual_head.pt")
    (OUT / "residual_benchmark.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with (OUT / "residual_per_image.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k,v in r.items()}
                         for r in rows)
    print(json.dumps(report, indent=2), flush=True)


def save_review_grid(rows, patches):
    ranked = sorted(range(len(rows)), key=lambda i: rows[i]["mask_head_error_px"], reverse=True)[:24]
    tiles = []
    for i in ranked:
        p = patches[i]
        img = p[:, :, :3].copy()
        m = p[:, :, 3] > 0
        img[m] = (0.55 * img[m] + 0.45 * np.array([0, 255, 0])).astype(np.uint8)
        # Crop overlay is sufficient for qualitative review; points are drawn in crop coordinates below.
        meta_file = OUT / "cache/val" / f"{Path(rows[i]['image']).stem}.npz"
        z = np.load(meta_file, allow_pickle=False)
        meta = json.loads(str(z["metadata"]))
        x0, y0, side = meta["crop_geometry"]
        for point, color in ((rows[i]["gt_px"], (255, 40, 40)),
                             (rows[i]["v4_px"], (30, 80, 255)),
                             (rows[i]["mask_head_px"], (255, 220, 0))):
            qx = int(np.clip((point[0] - x0) / side * SIDE, 0, SIDE - 1))
            qy = int(np.clip((point[1] - y0) / side * SIDE, 0, SIDE - 1))
            cv2.drawMarker(img, (qx, qy), color, cv2.MARKER_CROSS, 9, 2)
        cv2.putText(img, f"{rows[i]['image']} V4={rows[i]['v4_error_px']:.0f} H={rows[i]['mask_head_error_px']:.0f}",
                    (2, 11), cv2.FONT_HERSHEY_SIMPLEX, .25, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(img)
    grid = np.zeros((6 * SIDE, 4 * SIDE, 3), dtype=np.uint8)
    for idx, tile in enumerate(tiles):
        grid[(idx // 4) * SIDE:(idx // 4 + 1) * SIDE, (idx % 4) * SIDE:(idx % 4 + 1) * SIDE] = tile
    cv2.imwrite(str(OUT / "review_worst24.png"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", choices=("train", "val", "both"), default=None)
    parser.add_argument("--train-eval", action="store_true")
    parser.add_argument("--attach-train-v4", action="store_true")
    parser.add_argument("--residual-eval", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=160)
    args = parser.parse_args()
    if args.cache in ("train", "both"):
        cache_split("train", args.limit)
    if args.cache in ("val", "both"):
        cache_split("val", args.limit)
    if args.attach_train_v4:
        attach_train_points()
    if args.train_eval:
        train_eval(args.epochs)
    if args.residual_eval:
        residual_epochs = args.epochs if args.epochs != 160 else 180
        train_residual_eval(residual_epochs)


if __name__ == "__main__":
    main()

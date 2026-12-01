"""
Ultra-Light Layer 1 (2D Fire Detection + Cascade Fire-Guard)
Implements BOTH ultra-light options:
  - Option A (roi_onnx): V4 Targeted v7 @ 768px + MambaOut-Femto ROI Crop Classifier (ONNX, ~35ms CPU)
  - Option B (yolo12s / yolov9s): V4 Targeted v7 @ 768px + YOLO12s / YOLOv9s D-Fire Verifier (15-19 MB)

Strict zero-leakage protocol:
  - Option A ROI classifier is trained ONLY on crops from `dataset_fire_pose_run4/train`
    and tuned on `dataset_fire_pose_run4/val`.
  - Evaluated LIVE on the held-out 541 test images: 93 Gold real-fire + 448 real indoor negatives.
  - Strictly read-only on datasets/.
"""

from __future__ import annotations

import gc
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("HF_HOME", "D:/LAB/.hf_cache")
os.environ.setdefault("TORCH_HOME", "D:/LAB/.torch_cache")

import cv2
import numpy as np
import onnxruntime as ort
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from timm.data import create_transform, resolve_model_data_config
from ultralytics import YOLO

ROOT = Path(r"d:\LAB\FireGrounder-V3")
DS_RUN4 = ROOT / "datasets/dataset_fire_pose_run4"
V4_WEIGHT = ROOT / "output/kaggle_run4_v7_results/runs/v4_targeted/weights/best.pt"
DFIRE_DIR = ROOT / "experiments/cv_book_2d/kaggle_dfire_out/dfire_3detectors"
YOLO12S_WEIGHT = DFIRE_DIR / "yolo12s_best.pt"
YOLOV9S_WEIGHT = DFIRE_DIR / "yolov9s_best.pt"
GOLD_JSON = ROOT / "output/gold_100_clean.json"
OUT_DIR = ROOT / "experiments/cv_book_2d/output"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ROI_ONNX_PATH = OUT_DIR / "mambaout_femto_roi_guard.onnx"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 1e-9 else 0.0


def crop_roi_padded(img_bgr: np.ndarray, box_xyxy: Sequence[float], pad_frac: float = 0.25) -> Image.Image:
    H, W = img_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bw, bh = max(x2 - x1, 16.0), max(y2 - y1, 16.0)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    side = max(bw, bh) * (1.0 + 2.0 * pad_frac)
    side = max(side, 48.0)
    nx1 = int(max(0, round(cx - 0.5 * side)))
    ny1 = int(max(0, round(cy - 0.5 * side)))
    nx2 = int(min(W, round(cx + 0.5 * side)))
    ny2 = int(min(H, round(cy + 0.5 * side)))
    if nx2 <= nx1 + 4 or ny2 <= ny1 + 4:
        crop = img_bgr
    else:
        crop = img_bgr[ny1:ny2, nx1:nx2]
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def preprocess_roi_numpy(pil_img: Image.Image, size: int = 224) -> np.ndarray:
    resized = pil_img.resize((size, size), Image.BICUBIC)
    arr = np.asarray(resized, dtype=np.float32) / 255.0  # HWC
    arr = arr.transpose(2, 0, 1)  # CHW
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return arr[None, ...]  # (1, 3, 224, 224)


class MambaOutFemtoROIGuard(nn.Module):
    """Differentiable backbone + folded StandardScaler + LogisticRegression head for ONNX export."""

    def __init__(self, backbone: nn.Module, scaler: StandardScaler, clf: LogisticRegression):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("feat_mean", torch.tensor(scaler.mean_, dtype=torch.float32))
        self.register_buffer("feat_scale", torch.tensor(scaler.scale_, dtype=torch.float32))
        # Binary logistic regression: coef_ shape (1, D), intercept_ shape (1,)
        w = torch.tensor(clf.coef_, dtype=torch.float32)
        b = torch.tensor(clf.intercept_, dtype=torch.float32)
        self.head = nn.Linear(w.shape[1], 1)
        with torch.no_grad():
            self.head.weight.copy_(w)
            self.head.bias.copy_(b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.backbone.forward_features(x)
        pooled = self.backbone.forward_head(f, pre_logits=True)
        if pooled.ndim > 2:
            pooled = pooled.flatten(1)
        normed = (pooled - self.feat_mean) / self.feat_scale
        logit = self.head(normed)  # (B, 1)
        return torch.sigmoid(logit)


def sample_crops_from_split(split_name: str, max_pos: int, max_neg: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    img_dir = DS_RUN4 / split_name / "images"
    lbl_dir = DS_RUN4 / split_name / "labels"

    pos_files, neg_files = [], []
    for lbl in sorted(lbl_dir.glob("*.txt")):
        img_p = img_dir / f"{lbl.stem}.jpg"
        if not img_p.exists():
            continue
        if lbl.stat().st_size == 0:
            neg_files.append((img_p, lbl))
        else:
            pos_files.append((img_p, lbl))

    rng.shuffle(pos_files)
    rng.shuffle(neg_files)

    crops, labels = [], []

    # Positive crops from GT boxes
    for img_p, lbl_p in pos_files[:max_pos]:
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        H, W = img.shape[:2]
        line = lbl_p.read_text(encoding="utf-8").strip().splitlines()[0].split()
        xc, yc, bw, bh = [float(v) for v in line[1:5]]
        box = [(xc - 0.5 * bw) * W, (yc - 0.5 * bh) * H, (xc + 0.5 * bw) * W, (yc + 0.5 * bh) * H]
        crops.append(crop_roi_padded(img, box, pad_frac=0.25))
        labels.append(1)

    # Negative crops from empty-label indoor images (prioritize random indoor patches + bright/reddish regions)
    for img_p, _ in neg_files[:max_neg]:
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        H, W = img.shape[:2]
        # Pick either a bright/reddish saliency patch or random indoor patch
        frac = float(rng.uniform(0.15, 0.40))
        bw, bh = W * frac, H * frac
        x1 = float(rng.uniform(0, max(1.0, W - bw)))
        y1 = float(rng.uniform(0, max(1.0, H - bh)))
        crops.append(crop_roi_padded(img, [x1, y1, x1 + bw, y1 + bh], pad_frac=0.0))
        labels.append(0)

    return crops, np.array(labels, dtype=np.int64)


@torch.no_grad()
def extract_mambaout_features(backbone: nn.Module, crops: List[Image.Image], batch_size: int = 32) -> np.ndarray:
    backbone.eval()
    feats = []
    for i in range(0, len(crops), batch_size):
        batch = np.concatenate([preprocess_roi_numpy(c) for c in crops[i : i + batch_size]], axis=0)
        x = torch.from_numpy(batch)
        f = backbone.forward_features(x)
        p = backbone.forward_head(f, pre_logits=True)
        if p.ndim > 2:
            p = p.flatten(1)
        feats.append(p.cpu().numpy())
    return np.concatenate(feats, axis=0)


def train_and_export_roi_onnx(force: bool = False) -> Dict:
    if ROI_ONNX_PATH.exists() and not force:
        print(f"[Option A] Reusing existing {ROI_ONNX_PATH}", flush=True)
        return {"reused": True, "onnx_path": str(ROI_ONNX_PATH)}

    print("\n=== [Option A] Training MambaOut-Femto ROI Guard (train/val only, zero leakage) ===", flush=True)
    t0 = time.perf_counter()
    tr_crops, y_tr = sample_crops_from_split("train", max_pos=350, max_neg=350, seed=42)
    va_crops, y_va = sample_crops_from_split("val", max_pos=100, max_neg=100, seed=43)
    print(f"  Sampled crops: train={len(tr_crops)} ({y_tr.sum()} pos), val={len(va_crops)} ({y_va.sum()} pos)", flush=True)

    backbone = timm.create_model("mambaout_femto.in1k", pretrained=True, num_classes=0).eval()
    X_tr = extract_mambaout_features(backbone, tr_crops)
    X_va = extract_mambaout_features(backbone, va_crops)
    print(f"  Extracted MambaOut-Femto features ({X_tr.shape[1]}-dim) in {time.perf_counter()-t0:.1f}s", flush=True)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)

    best_c, best_f1, best_clf = None, -1.0, None
    for c_val in [0.01, 0.05, 0.1, 0.5, 1.0]:
        clf = LogisticRegression(C=c_val, max_iter=1000, random_state=42)
        clf.fit(X_tr_s, y_tr)
        f1 = f1_score(y_va, clf.predict(X_va_s))
        if f1 > best_f1:
            best_f1, best_c, best_clf = f1, c_val, clf

    va_acc = accuracy_score(y_va, best_clf.predict(X_va_s))
    print(f"  Best C={best_c} -> Val Acc={va_acc*100:.2f}% | Val F1={best_f1*100:.2f}%", flush=True)

    guard_mod = MambaOutFemtoROIGuard(backbone, scaler, best_clf).eval()
    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        guard_mod,
        dummy,
        str(ROI_ONNX_PATH),
        input_names=["input"],
        output_names=["fire_prob"],
        dynamic_axes={"input": {0: "batch"}, "fire_prob": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    with torch.no_grad():
        pt_out = guard_mod(dummy).numpy()
    sess = ort.InferenceSession(str(ROI_ONNX_PATH), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["fire_prob"], {"input": dummy.numpy()})[0]
    diff = float(np.max(np.abs(pt_out - ort_out)))
    size_mb = ROI_ONNX_PATH.stat().st_size / 1e6
    print(f"  Exported {ROI_ONNX_PATH.name} ({size_mb:.2f} MB) | ONNX diff={diff:.2e}", flush=True)
    assert diff < 1e-4

    del backbone, guard_mod
    gc.collect()
    return {"val_acc_pct": round(va_acc * 100, 2), "val_f1_pct": round(best_f1 * 100, 2), "onnx_mb": round(size_mb, 2), "onnx_diff": diff}


@dataclass
class UltraLightResult:
    detected: bool
    kx: float = 0.0
    ky: float = 0.0
    box_xyxy: Optional[List[float]] = None
    primary_conf: float = 0.0
    verifier_score: float = 0.0
    route: str = "none"


class UltraLightLayer1Detector:
    """Unified Layer 1 detector supporting Option A (`roi_onnx`) and Option B (`yolo12s`, `yolov9s`)."""

    def __init__(
        self,
        mode: str = "roi_onnx",  # "roi_onnx" | "yolo12s" | "yolov9s"
        lo_conf_floor: float = 0.25,
        hi_conf_bypass: float = 0.75,
        verifier_thr: float = 0.50,
        device: str = "cpu",
    ):
        self.mode = mode
        self.lo_conf_floor = lo_conf_floor
        self.hi_conf_bypass = hi_conf_bypass
        self.verifier_thr = verifier_thr
        self.device = device
        self.primary = YOLO(str(V4_WEIGHT))
        self._ort_sess = None
        self._det_ver = None

    def _run_verifier(self, img_bgr: np.ndarray, primary_box: Sequence[float]) -> Tuple[bool, float]:
        if self.mode == "roi_onnx":
            if self._ort_sess is None:
                self._ort_sess = ort.InferenceSession(str(ROI_ONNX_PATH), providers=["CPUExecutionProvider"])
            crop = crop_roi_padded(img_bgr, primary_box, pad_frac=0.25)
            inp = preprocess_roi_numpy(crop)
            prob = float(self._ort_sess.run(["fire_prob"], {"input": inp})[0][0, 0])
            return prob >= self.verifier_thr, prob
        else:
            if self._det_ver is None:
                w = YOLO12S_WEIGHT if self.mode == "yolo12s" else YOLOV9S_WEIGHT
                self._det_ver = YOLO(str(w))
            res = self._det_ver.predict(img_bgr, imgsz=640, conf=0.05, device=self.device, verbose=False)[0]
            names = res.names
            best_c = 0.0
            confirmed = False
            if res.boxes is not None and len(res.boxes) > 0:
                for b in res.boxes:
                    if names[int(b.cls[0].item())] != "fire":
                        continue
                    c = float(b.conf[0].item())
                    box = [float(v) for v in b.xyxy[0].tolist()]
                    best_c = max(best_c, c)
                    if c >= self.verifier_thr and bbox_iou(primary_box, box) >= 0.05:
                        confirmed = True
            return confirmed, best_c

    def predict(self, img_bgr: np.ndarray) -> UltraLightResult:
        res = self.primary.predict(img_bgr, imgsz=768, conf=self.lo_conf_floor, device=self.device, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return UltraLightResult(detected=False, route="none")
        bi = int(res.boxes.conf.argmax().item())
        p_conf = float(res.boxes.conf[bi].item())
        box = [float(v) for v in res.boxes.xyxy[bi].tolist()]
        kx, ky = [float(v) for v in res.keypoints.xy[bi][0].tolist()]
        if p_conf >= self.hi_conf_bypass:
            return UltraLightResult(True, kx, ky, box, p_conf, 1.0, "fast_bypass")
        ok, vscore = self._run_verifier(img_bgr, box)
        return UltraLightResult(ok, kx, ky, box, p_conf, vscore, "verifier_confirmed" if ok else "verifier_vetoed")


def run_full_comparison():
    train_info = train_and_export_roi_onnx(force=False)

    # Load 93 Gold + 448 indoor negatives
    with open(GOLD_JSON, "r", encoding="utf-8") as f:
        gold_recs = json.load(f)["records"]
    neg_img_dir = DS_RUN4 / "test/images"
    neg_lbl_dir = DS_RUN4 / "test/labels"
    neg_paths = [neg_img_dir / f"{l.stem}.jpg" for l in sorted(neg_lbl_dir.glob("*.txt")) if l.stat().st_size == 0 and (neg_img_dir / f"{l.stem}.jpg").exists()]

    # Stage 1: Run V4 once on all 541 images
    print(f"\n=== Stage 1: V4 @ 768px on {len(gold_recs)} Gold + {len(neg_paths)} Negatives ===", flush=True)
    v4 = YOLO(str(V4_WEIGHT))
    pos_preds, neg_preds = [], []
    for rec in gold_recs:
        img_p = Path(rec["image_path"]) if Path(rec["image_path"]).exists() else neg_img_dir / rec["filename"]
        res = v4.predict(str(img_p), imgsz=768, conf=0.25, device="cpu", verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            bi = int(res.boxes.conf.argmax().item())
            conf = float(res.boxes.conf[bi].item())
            box = [float(v) for v in res.boxes.xyxy[bi].tolist()]
            kx, ky = [float(v) for v in res.keypoints.xy[bi][0].tolist()]
            err = float(np.hypot(kx - rec["fire_base_px"][0], ky - rec["fire_base_px"][1]))
            pos_preds.append({"path": str(img_p), "conf": conf, "box": box, "err_px": err})
        else:
            pos_preds.append({"path": str(img_p), "conf": 0.0, "box": None, "err_px": None})

    for img_p in neg_paths:
        res = v4.predict(str(img_p), imgsz=768, conf=0.25, device="cpu", verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            bi = int(res.boxes.conf.argmax().item())
            conf = float(res.boxes.conf[bi].item())
            box = [float(v) for v in res.boxes.xyxy[bi].tolist()]
            neg_preds.append({"path": str(img_p), "conf": conf, "box": box})
        else:
            neg_preds.append({"path": str(img_p), "conf": 0.0, "box": None})
    del v4
    gc.collect()

    unc_cands = [p for p in pos_preds + neg_preds if 0.25 <= p["conf"] < 0.80]
    print(f"  Uncertain candidates (0.25 <= conf < 0.80): {len(unc_cands)}", flush=True)

    # Option A: MambaOut-Femto ROI ONNX inference on uncertain candidates
    sess = ort.InferenceSession(str(ROI_ONNX_PATH), providers=["CPUExecutionProvider"])
    optA_probs = {}
    optA_times = []
    for p in unc_cands:
        img = cv2.imread(p["path"])
        t0 = time.perf_counter()
        crop = crop_roi_padded(img, p["box"], pad_frac=0.25)
        inp = preprocess_roi_numpy(crop)
        prob = float(sess.run(["fire_prob"], {"input": inp})[0][0, 0])
        optA_times.append((time.perf_counter() - t0) * 1000.0)
        optA_probs[p["path"]] = prob
    optA_ms = float(np.mean(optA_times))
    del sess
    gc.collect()

    # Option B1 (YOLO12s) and B2 (YOLOv9s) on uncertain candidates
    optB_boxes = {}
    optB_ms = {}
    for b_name, b_weight in [("yolo12s", YOLO12S_WEIGHT), ("yolov9s", YOLOV9S_WEIGHT)]:
        det = YOLO(str(b_weight))
        cache = {}
        times = []
        for p in unc_cands:
            t0 = time.perf_counter()
            res = det.predict(p["path"], imgsz=640, conf=0.05, device="cpu", verbose=False)[0]
            times.append((time.perf_counter() - t0) * 1000.0)
            names = res.names
            fb = []
            if res.boxes is not None and len(res.boxes) > 0:
                for b in res.boxes:
                    if names[int(b.cls[0].item())] == "fire":
                        fb.append((float(b.conf[0].item()), [float(v) for v in b.xyxy[0].tolist()]))
            cache[p["path"]] = fb
        optB_boxes[b_name] = cache
        optB_ms[b_name] = float(np.mean(times))
        del det
        gc.collect()

    def score_option(label: str, hi: float, check_fn, ver_ms: float):
        tp, fp, vcalls = 0, 0, 0
        errs = []
        for p in pos_preds:
            if p["conf"] < 0.25:
                continue
            ok = True
            if p["conf"] < hi:
                vcalls += 1
                ok = check_fn(p)
            if ok:
                tp += 1
                errs.append(p["err_px"])
        for p in neg_preds:
            if p["conf"] < 0.25:
                continue
            ok = True
            if p["conf"] < hi:
                vcalls += 1
                ok = check_fn(p)
            if ok:
                fp += 1
        rec = tp / len(pos_preds) * 100.0
        fpr = fp / len(neg_preds) * 100.0
        prec = tp / (tp + fp) * 100.0 if (tp + fp) else 100.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        row = {
            "name": label,
            "recall_pct": round(rec, 2),
            "tp": tp,
            "fp": fp,
            "fpr_pct": round(fpr, 2),
            "precision_pct": round(prec, 2),
            "f1_pct": round(f1, 2),
            "base_mae_px": round(float(np.mean(errs)), 2) if errs else None,
            "verifier_calls": vcalls,
            "verifier_ms_cpu": round(ver_ms, 1),
        }
        print(
            f"  {label:38s} | Rec={row['recall_pct']:5.1f}% ({tp}/93) | "
            f"FP={fp:2d}/448 ({row['fpr_pct']:4.2f}%) | Prec={row['precision_pct']:5.1f}% | "
            f"F1={row['f1_pct']:5.1f}% | MAE={row['base_mae_px']}px | Ver={row['verifier_ms_cpu']:5.1f}ms",
            flush=True,
        )
        return row

    print("\n=== Ultra-Light Layer 1 Comparison (93 Gold + 448 Negatives) ===", flush=True)
    results = []
    results.append(score_option("V4 Baseline (conf>=0.25)", 0.0, lambda p: True, 0.0))
    for thr in [0.40, 0.50, 0.60, 0.70]:
        results.append(score_option(f"Option A: MambaOut-Femto ONNX (p>={thr:.2f})", 0.75, lambda p, t=thr: optA_probs.get(p["path"], 0.0) >= t, optA_ms))
    for thr in [0.10, 0.15, 0.20]:
        results.append(score_option(f"Option B1: YOLO12s D-Fire (c>={thr:.2f})", 0.75, lambda p, t=thr: any(c >= t and bbox_iou(p["box"], b) >= 0.05 for c, b in optB_boxes["yolo12s"].get(p["path"], [])), optB_ms["yolo12s"]))
    for thr in [0.10, 0.15, 0.20]:
        results.append(score_option(f"Option B2: YOLOv9s D-Fire (c>={thr:.2f})", 0.75, lambda p, t=thr: any(c >= t and bbox_iou(p["box"], b) >= 0.05 for c, b in optB_boxes["yolov9s"].get(p["path"], [])), optB_ms["yolov9s"]))

    out_json = OUT_DIR / "layer1_ultralight_comparison.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"optionA_train_info": train_info, "results": results}, f, indent=2, ensure_ascii=False)
    print(f"\nSaved comparison to {out_json}", flush=True)


if __name__ == "__main__":
    run_full_comparison()

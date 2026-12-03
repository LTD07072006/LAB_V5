"""
Train Stage-2 Context ROI Verifier (4-Channel MobileNetV3-Small on 2.5x Context Crop @ 160x160)
================================================================================================
Input tensor: (1, 4, 160, 160) float32
  - Channels 0..2: RGB normalized by ImageNet mean/std of 2.5x expanded context square around bbox
  - Channel 3:     Binary target mask `M_box` (1.0 inside Layer-1 bbox, 0.0 in surrounding context)

Zero-Leakage Data Protocol (STRICTLY from `dataset_fire_pose_run4/train` & `val`):
  - ZERO images from `test` (Gold-93 or 448 indoor negatives) or any of the 12 external CCTV videos!
  - Hard Negatives mined directly using `v6_soup_a50_384_M3_StemAndHeadFP32.onnx` (@conf>=0.08) on
    train/val negative indoor rooms + warm-luminous indoor hotspots + off-target background crops!

Exports -> models/Depth3D_Localizer/weights/stage2_roi_verifier_mnv3s.onnx (~3.9 MB FP32, ~4-7 ms CPU)
        -> experiments/cv_book_2d/output/stage2_verifier_train_summary.json
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("TORCH_HOME", r"D:\LAB\.torch_cache")

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.models as tv_models

ROOT = Path(r"d:\LAB\FireGrounder-V3")
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))

from cctv_4layer_pipeline import CameraCalibrationProfile, FireCCTV4LayerPipeline

DS_RUN4 = ROOT / "datasets/dataset_fire_pose_run4"
SOUP_384 = ROOT / "experiments/cv_book_2d/output/mixed_int8_models/v6_soup_a50_384_M3_StemAndHeadFP32.onnx"
OUT_ONNX = ROOT / "models/Depth3D_Localizer/weights/stage2_roi_verifier_mnv3s.onnx"
OUT_SUMMARY = ROOT / "experiments/cv_book_2d/output/stage2_verifier_train_summary.json"
CACHE_CROPS = ROOT / "experiments/cv_book_2d/output/.cache_stage2_crops_160.npz"
CACHE_PT = ROOT / "experiments/cv_book_2d/output/.cache_stage2_mnv3s_best.pt"

CROP_SIZE = 160
CTX_SCALE = 2.5
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def extract_context_crop_4ch(
    img_bgr: np.ndarray,
    box_xyxy: Sequence[float],
    crop_size: int = CROP_SIZE,
    ctx_scale: float = CTX_SCALE,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Extract 2.5x context square RGB uint8 (crop_size, crop_size, 3) and binary M_box uint8 (crop_size, crop_size).
    Pads cleanly with border reflection if context square extends past image borders.
    """
    if img_bgr is None or img_bgr.size == 0:
        return None
    H, W = img_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bw, bh = max(4.0, x2 - x1), max(4.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    side = max(max(bw, bh) * ctx_scale, 64.0)

    sx1 = int(round(cx - 0.5 * side))
    sy1 = int(round(cy - 0.5 * side))
    sx2 = int(round(cx + 0.5 * side))
    sy2 = int(round(cy + 0.5 * side))

    pad_l = max(0, -sx1)
    pad_t = max(0, -sy1)
    pad_r = max(0, sx2 - W)
    pad_b = max(0, sy2 - H)

    cx1, cy1 = max(0, sx1), max(0, sy1)
    cx2, cy2 = min(W, sx2), min(H, sy2)
    if cx2 <= cx1 + 2 or cy2 <= cy1 + 2:
        return None

    patch = img_bgr[cy1:cy2, cx1:cx2]
    if pad_l or pad_t or pad_r or pad_b:
        patch = cv2.copyMakeBorder(patch, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(114, 114, 114))

    ph, pw = patch.shape[:2]
    rgb = cv2.cvtColor(cv2.resize(patch, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)

    # Map exact Layer-1 bbox into (crop_size, crop_size) binary mask M_box
    mx1 = int(np.clip(round((x1 - sx1) / max(1, pw) * crop_size), 0, crop_size - 1))
    my1 = int(np.clip(round((y1 - sy1) / max(1, ph) * crop_size), 0, crop_size - 1))
    mx2 = int(np.clip(round((x2 - sx1) / max(1, pw) * crop_size), mx1 + 1, crop_size))
    my2 = int(np.clip(round((y2 - sy1) / max(1, ph) * crop_size), my1 + 1, crop_size))
    mask = np.zeros((crop_size, crop_size), dtype=np.uint8)
    mask[my1:my2, mx1:mx2] = 255
    return rgb, mask


def find_warm_hotspot_box(img_bgr: np.ndarray, rng: np.random.Generator) -> List[float]:
    """Mine a bright/warm indoor hotspot (lamp, window, orange wall, TV) from a negative room image."""
    H, W = img_bgr.shape[:2]
    small = cv2.resize(img_bgr, (160, 120), interpolation=cv2.INTER_AREA)
    b, g, r = small[..., 0].astype(np.float32), small[..., 1].astype(np.float32), small[..., 2].astype(np.float32)
    score = (r - 0.65 * b) + 0.5 * np.maximum(r, g)
    thr = float(np.percentile(score, 96.5))
    ys, xs = np.where(score >= thr)
    if len(xs) >= 8:
        idx = int(rng.integers(0, len(xs)))
        cx = (float(xs[idx]) / 160.0) * W
        cy = (float(ys[idx]) / 120.0) * H
    else:
        cx = float(rng.uniform(0.15, 0.85) * W)
        cy = float(rng.uniform(0.15, 0.85) * H)
    bw = float(rng.uniform(0.06, 0.22) * W)
    bh = float(rng.uniform(0.06, 0.24) * H)
    return [max(0.0, cx - 0.5 * bw), max(0.0, cy - 0.5 * bh), min(float(W), cx + 0.5 * bw), min(float(H), cy + 0.5 * bh)]


def parse_yolo_boxes(lbl_path: Path, W: int, H: int) -> List[List[float]]:
    boxes = []
    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) >= 5:
            xc, yc, bw, bh = [float(v) for v in parts[1:5]]
            boxes.append([(xc - 0.5 * bw) * W, (yc - 0.5 * bh) * H, (xc + 0.5 * bw) * W, (yc + 0.5 * bh) * H])
    return boxes


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = max(1.0, (a[2] - a[0]) * (a[3] - a[1])) + max(1.0, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / max(ua, 1e-6)


def jitter_box(box: Sequence[float], W: int, H: int, rng: np.random.Generator) -> List[float]:
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = max(6.0, x2 - x1), max(6.0, y2 - y1)
    cx = 0.5 * (x1 + x2) + float(rng.uniform(-0.10, 0.10) * bw)
    cy = 0.5 * (y1 + y2) + float(rng.uniform(-0.10, 0.10) * bh)
    bw *= float(rng.uniform(0.88, 1.15))
    bh *= float(rng.uniform(0.88, 1.15))
    return [max(0.0, cx - 0.5 * bw), max(0.0, cy - 0.5 * bh), min(float(W), cx + 0.5 * bw), min(float(H), cy + 0.5 * bh)]


def build_split_crops(
    split: str,
    max_pos: int,
    max_neg_yolo_scan: int,
    max_neg_total: int,
    pipe_384: FireCCTV4LayerPipeline,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (rgbs [N,160,160,3] uint8, masks [N,160,160] uint8, labels [N] float32)."""
    rng = np.random.default_rng(seed)
    img_dir = DS_RUN4 / split / "images"
    lbl_dir = DS_RUN4 / split / "labels"

    pos_files, neg_files = [], []
    for lp in sorted(lbl_dir.glob("*.txt")):
        ip = img_dir / f"{lp.stem}.jpg"
        if not ip.exists():
            continue
        if lp.stat().st_size > 0:
            pos_files.append((ip, lp))
        else:
            neg_files.append(ip)

    rgbs, masks, ys = [], [], []

    # 1) Positives (fire in 2.5x context + random bbox jitter matching YOLO outputs)
    idx_p = np.linspace(0, len(pos_files) - 1, min(max_pos, len(pos_files)), dtype=int)
    n_off_target = 0
    for i in idx_p:
        ip, lp = pos_files[int(i)]
        im = cv2.imread(str(ip))
        if im is None:
            continue
        H, W = im.shape[:2]
        gt_boxes = parse_yolo_boxes(lp, W, H)
        if not gt_boxes:
            continue
        # Primary (largest) fire box
        b = max(gt_boxes, key=lambda bb: (bb[2] - bb[0]) * (bb[3] - bb[1]))
        bj = jitter_box(b, W, H, rng)
        res = extract_context_crop_4ch(im, bj)
        if res is not None:
            rgbs.append(res[0])
            masks.append(res[1])
            ys.append(1.0)

        # Every 6th positive room: also mine 1 off-target non-overlapping box (teaches M_box localization!)
        if n_off_target < max_neg_total // 6 and (int(i) % 6 == 0):
            for _ in range(5):
                cand = find_warm_hotspot_box(im, rng)
                if all(box_iou(cand, g) < 0.05 for g in gt_boxes):
                    r_off = extract_context_crop_4ch(im, cand)
                    if r_off is not None:
                        rgbs.append(r_off[0])
                        masks.append(r_off[1])
                        ys.append(0.0)
                        n_off_target += 1
                    break

    # 2) Hard Negatives mined directly by Layer 1 (V6-Soup 384px @ conf>=0.08!)
    n_yolo_hn = 0
    idx_n_scan = np.linspace(0, len(neg_files) - 1, min(max_neg_yolo_scan, len(neg_files)), dtype=int)
    for i in idx_n_scan:
        ip = neg_files[int(i)]
        im = cv2.imread(str(ip))
        if im is None:
            continue
        dets = pipe_384.detect_layer1(im, conf_thr=0.08)
        for d in dets[:2]:
            res = extract_context_crop_4ch(im, d.box_xyxy)
            if res is not None:
                rgbs.append(res[0])
                masks.append(res[1])
                ys.append(0.0)
                n_yolo_hn += 1

    # 3) Fill remaining negatives with warm-luminous indoor hotspots from negative rooms
    n_neg_cur = int(sum(1 for y in ys if y == 0.0))
    need = max(0, max_neg_total - n_neg_cur)
    if need > 0 and neg_files:
        order = rng.permutation(len(neg_files))
        ptr = 0
        while need > 0 and ptr < len(order) * 2:
            ip = neg_files[int(order[ptr % len(order)])]
            ptr += 1
            im = cv2.imread(str(ip))
            if im is None:
                continue
            cand = find_warm_hotspot_box(im, rng)
            res = extract_context_crop_4ch(im, cand)
            if res is not None:
                rgbs.append(res[0])
                masks.append(res[1])
                ys.append(0.0)
                need -= 1

    n_pos_f = int(sum(1 for y in ys if y == 1.0))
    n_neg_f = int(sum(1 for y in ys if y == 0.0))
    print(f"  [{split:5s}] Crops built: pos={n_pos_f}, neg={n_neg_f} (YOLO-mined HN={n_yolo_hn}, off-target={n_off_target})", flush=True)
    return np.stack(rgbs, axis=0), np.stack(masks, axis=0), np.asarray(ys, dtype=np.float32)


class ContextCropDataset(Dataset):
    def __init__(self, rgbs: np.ndarray, masks: np.ndarray, labels: np.ndarray, augment: bool = False):
        self.rgbs = rgbs
        self.masks = masks
        self.labels = labels
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        rgb = self.rgbs[idx].copy()
        msk = self.masks[idx].copy()
        y = float(self.labels[idx])

        if self.augment:
            # Horizontal flip
            if np.random.rand() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1])
                msk = np.ascontiguousarray(msk[:, ::-1])
            # Photometric brightness / contrast / slight white-clipping (critical for flashover fires!)
            if np.random.rand() < 0.7:
                alpha = float(np.random.uniform(0.75, 1.30))
                beta = float(np.random.uniform(-18.0, 22.0))
                rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            # Random Gaussian blur / CCTV motion softness
            if np.random.rand() < 0.25:
                rgb = cv2.GaussianBlur(rgb, (3, 3), float(np.random.uniform(0.5, 1.2)))
            # Random JPEG compression artifact
            if np.random.rand() < 0.30:
                q = int(np.random.randint(50, 90))
                ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
                if ok:
                    rgb = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

        x_rgb = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)
        x_rgb = (x_rgb - IMAGENET_MEAN) / IMAGENET_STD
        x_msk = (msk.astype(np.float32) / 255.0)[None, :, :]
        x4 = np.concatenate([x_rgb, x_msk], axis=0)
        return torch.from_numpy(x4), torch.tensor(y, dtype=torch.float32)


class ContextROIVerifierNet(nn.Module):
    """4-channel MobileNetV3-Small (RGB + M_box) for 2.5x Context Fire Verification (~1.0M params)."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = tv_models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        base = tv_models.mobilenet_v3_small(weights=weights)

        # Expand first conv 3 -> 4 channels (zero-init 4th channel M_box so pretrained RGB is preserved!)
        old_conv: nn.Conv2d = base.features[0][0]
        new_conv = nn.Conv2d(
            4, old_conv.out_channels,
            kernel_size=old_conv.kernel_size, stride=old_conv.stride,
            padding=old_conv.padding, bias=(old_conv.bias is not None),
        )
        with torch.no_grad():
            new_conv.weight[:, :3] = old_conv.weight
            new_conv.weight[:, 3:] = 0.0
            if old_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)
        base.features[0][0] = new_conv

        self.features = base.features
        self.avgpool = base.avgpool
        self.head = nn.Sequential(
            nn.Linear(576, 128),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=0.25),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features(x)
        f = self.avgpool(f).flatten(1)
        return self.head(f).squeeze(1)


def compute_val_metrics(probs: np.ndarray, ys: np.ndarray) -> Dict:
    best_f1, best_thr = -1.0, 0.5
    for thr in np.linspace(0.20, 0.80, 25):
        pred = probs >= thr
        tp = int(((pred == 1) & (ys == 1)).sum())
        fp = int(((pred == 1) & (ys == 0)).sum())
        fn = int(((pred == 0) & (ys == 1)).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        if f1 > best_f1:
            best_f1, best_thr = f1, float(thr)

    pred = probs >= best_thr
    tp = int(((pred == 1) & (ys == 1)).sum())
    fp = int(((pred == 1) & (ys == 0)).sum())
    tn = int(((pred == 0) & (ys == 0)).sum())
    fn = int(((pred == 0) & (ys == 1)).sum())
    # Exact ROC-AUC via rank formula
    pos_scores = probs[ys == 1]
    neg_scores = probs[ys == 0]
    auc = float(np.mean(pos_scores[:, None] > neg_scores[None, :]) + 0.5 * np.mean(pos_scores[:, None] == neg_scores[None, :]))
    return {
        "auc": round(auc, 4),
        "best_thr": round(best_thr, 3),
        "val_f1_pct": round(best_f1 * 100.0, 2),
        "val_recall_pct": round(tp / max(1, tp + fn) * 100.0, 2),
        "val_fpr_pct": round(fp / max(1, fp + tn) * 100.0, 2),
    }


def main():
    print("=" * 80)
    print("  TRAIN STAGE-2 CONTEXT ROI VERIFIER (MobileNetV3-Small 4-Ch, 2.5x Context)")
    print("=" * 80)

    if CACHE_CROPS.exists():
        print(f"Loading cached zero-leakage crops from {CACHE_CROPS.name}...", flush=True)
        d = np.load(str(CACHE_CROPS))
        tr_rgb, tr_msk, tr_y = d["tr_rgb"], d["tr_msk"], d["tr_y"]
        vl_rgb, vl_msk, vl_y = d["vl_rgb"], d["vl_msk"], d["vl_y"]
    else:
        print("Step 1: Mining zero-leakage 2.5x context crops from dataset_fire_pose_run4 (train & val)...", flush=True)
        cam_d = CameraCalibrationProfile.from_fov(640, 640, 65.0, 2.8, 20.0)
        pipe_384 = FireCCTV4LayerPipeline(SOUP_384, cam_d, lifting_weights=None, imgsz=384, conf_thr=0.08, num_threads=4)
        tr_rgb, tr_msk, tr_y = build_split_crops("train", max_pos=1100, max_neg_yolo_scan=450, max_neg_total=1100, pipe_384=pipe_384, seed=42)
        vl_rgb, vl_msk, vl_y = build_split_crops("val",   max_pos=350,  max_neg_yolo_scan=200, max_neg_total=350,  pipe_384=pipe_384, seed=99)
        del pipe_384
        gc.collect()
        np.savez_compressed(str(CACHE_CROPS), tr_rgb=tr_rgb, tr_msk=tr_msk, tr_y=tr_y, vl_rgb=vl_rgb, vl_msk=vl_msk, vl_y=vl_y)
        print(f"Cached crops -> {CACHE_CROPS}", flush=True)

    train_loader = DataLoader(ContextCropDataset(tr_rgb, tr_msk, tr_y, augment=True), batch_size=48, shuffle=True, num_workers=0)
    val_loader = DataLoader(ContextCropDataset(vl_rgb, vl_msk, vl_y, augment=False), batch_size=64, shuffle=False, num_workers=0)

    print("\nStep 2: Fine-tuning MobileNetV3-Small (4-ch RGB + M_box) on CPU...", flush=True)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    model = ContextROIVerifierNet(pretrained=True)

    # Freeze early stem layers [1..3] (keep conv[0] trainable for channel-4 M_box + fine-tune [4..12] + head!)
    for idx in (1, 2, 3):
        for p in model.features[idx].parameters():
            p.requires_grad = False

    n_tot = sum(p.numel() for p in model.parameters())
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Params: total={n_tot/1e6:.2f}M, trainable={n_tr/1e6:.2f}M", flush=True)

    epochs = 9
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=8.5e-4, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-5)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.15]))

    best_auc = -1.0
    best_state = None
    best_metrics = {}
    t_train0 = time.perf_counter()

    if CACHE_PT.exists():
        print(f"  [Cache] Loading best checkpoint from {CACHE_PT.name}...", flush=True)
        ck = torch.load(str(CACHE_PT), map_location="cpu", weights_only=False)
        best_state = ck["state_dict"]
        best_metrics = ck["metrics"]
        train_sec = ck.get("train_sec", 0.0)
    else:
        for ep in range(1, epochs + 1):
            model.train()
            tr_loss = 0.0
            n_b = 0
            for xb, yb in train_loader:
                optimizer.zero_grad(set_to_none=True)
                logits = model(xb)
                # Mild label smoothing (0.04) prevents overconfident logits on borderline frames
                yb_sm = yb * 0.96 + 0.02
                loss = criterion(logits, yb_sm)
                loss.backward()
                optimizer.step()
                tr_loss += float(loss.item())
                n_b += 1
            scheduler.step()

            model.eval()
            v_probs, v_ys = [], []
            with torch.no_grad():
                for xb, yb in val_loader:
                    p = torch.sigmoid(model(xb)).cpu().numpy()
                    v_probs.append(p)
                    v_ys.append(yb.numpy())
            v_probs_a = np.concatenate(v_probs)
            v_ys_a = np.concatenate(v_ys)
            vm = compute_val_metrics(v_probs_a, v_ys_a)
            print(
                f"  [Epoch {ep:02d}/{epochs}] loss={tr_loss/max(1,n_b):.4f} | "
                f"Val AUC={vm['auc']:.4f} | Val F1={vm['val_f1_pct']:.2f}% (Rec {vm['val_recall_pct']:.1f}%, FPR {vm['val_fpr_pct']:.1f}% @thr={vm['best_thr']})",
                flush=True,
            )
            if vm["auc"] > best_auc:
                best_auc = vm["auc"]
                best_metrics = vm
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                torch.save({"state_dict": best_state, "metrics": best_metrics, "train_sec": round(time.perf_counter() - t_train0, 1)}, str(CACHE_PT))

        train_sec = round(time.perf_counter() - t_train0, 1)

    model.load_state_dict(best_state)
    model.eval()

    # Export clean FP32 ONNX (opset 17, static [1, 4, 160, 160], legacy TorchScript exporter -> no onnxscript needed!)
    OUT_ONNX.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 4, CROP_SIZE, CROP_SIZE, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(OUT_ONNX),
        input_names=["roi_4ch"],
        output_names=["fire_logit"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    size_mb = round(OUT_ONNX.stat().st_size / 1e6, 2)

    # Verify ONNX latency on CPU
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(OUT_ONNX), sess_options=opts, providers=["CPUExecutionProvider"])
    x_np = dummy.numpy()
    for _ in range(3):
        sess.run(None, {"roi_4ch": x_np})
    t0 = time.perf_counter()
    for _ in range(30):
        sess.run(None, {"roi_4ch": x_np})
    cpu_ms = round((time.perf_counter() - t0) / 30.0 * 1000.0, 2)

    summary = {
        "model": "MobileNetV3-Small 4-Channel (RGB + M_box) Stage-2 Context ROI Verifier",
        "crop_size": CROP_SIZE,
        "ctx_scale": CTX_SCALE,
        "params_m": round(n_tot / 1e6, 2),
        "onnx_path": str(OUT_ONNX),
        "size_mb": size_mb,
        "cpu_ms_per_roi": cpu_ms,
        "train_crops": int(len(tr_y)),
        "val_crops": int(len(vl_y)),
        "train_time_sec": train_sec,
        "best_val_metrics": best_metrics,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nExported ONNX -> {OUT_ONNX} ({size_mb} MB | {cpu_ms} ms/ROI CPU | Val AUC={best_metrics['auc']})", flush=True)


if __name__ == "__main__":
    main()

"""
Train & Export Stage-2 MicroContextVerifierV2 (Pure-ONNX Drop-In, ~32K Params)
==============================================================================
Compresses Stage-2 Context ROI Verifier from MobileNetV3-Small (995,081 params, 3.92 MB)
to MicroContextVerifierV2 (~32K params, ~135 KB — ~31x parameter reduction) via:
  1. 5-stage Depthwise-Separable + SE/4 + Hardswish backbone:
       - `micro32`: channels (16, 24, 48, 64, 80) -> ~32K BN-folded ONNX params
       - `micro46`: channels (16, 32, 56, 80, 96) -> ~46K BN-folded ONNX params (fallback)
  2. Dual-Region Masked Context Pooling head using downsampled Ch 3 (M_box):
       f_in   = sum(F * m) / (sum(m) + eps)
       f_ctx  = sum(F * (1 - m)) / (sum(1 - m) + eps)
       f_diff = f_in - f_ctx
       head   = Dropout(0.15) -> Linear(3 * c4, 1)
  3. Teacher-Student Logit Knowledge Distillation from fine-tuned MobileNetV3-Small
     (Val AUC 0.9958):
       L = 0.5 * BCE(z_s, y) + 0.5 * T^2 * KL_bernoulli(sigmoid(z_t / T) || sigmoid(z_s / T)), T = 2.0
     Teacher logits are computed on clean + h-flipped views (Consistent Teaching: student
     on photometric/blur/JPEG/jittered views learns to match clean teacher logits).

Exact drop-in ONNX contract:
  - Input : `roi_4ch`    [1, 4, 160, 160] float32
  - Output: `fire_logit` [1]              float32

Exports -> models/Depth3D_Localizer/weights/stage2_roi_verifier_micro_v2.onnx
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
DEPTH3D_DIR = ROOT / "models" / "Depth3D_Localizer"
if str(DEPTH3D_DIR) not in sys.path:
    sys.path.insert(0, str(DEPTH3D_DIR))

from stage2_roi_verifier import Stage2ContextROIVerifier, Stage2VerifierConfig

CACHE_CROPS = ROOT / "experiments" / "cv_book_2d" / "output" / ".cache_stage2_crops_160.npz"
CACHE_TEACHER_LOGITS = ROOT / "experiments" / "cv_book_2d" / "output" / ".cache_stage2_teacher_logits.npz"
TEACHER_ONNX = DEPTH3D_DIR / "weights" / "stage2_roi_verifier_mnv3s.onnx"
OUT_ONNX = DEPTH3D_DIR / "weights" / "stage2_roi_verifier_micro_v2.onnx"
OUT_REPORT = ROOT / "experiments" / "cv_book_2d" / "output" / "stage2_micro_v2_report.json"

CROP_SIZE = 160
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]

ARCH_CONFIGS: Dict[str, Tuple[int, int, int, int, int]] = {
    "micro32": (16, 24, 48, 64, 80),
    "micro46": (16, 32, 56, 80, 96),
}


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class SEBlock(nn.Module):
    """Lightweight Squeeze-and-Excitation (reduction=4) with ReLU + Hardsigmoid."""

    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc1 = nn.Conv2d(ch, mid, kernel_size=1, bias=True)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(mid, ch, kernel_size=1, bias=True)
        self.gate = nn.Hardsigmoid(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=(2, 3), keepdim=True)
        w = self.gate(self.fc2(self.act(self.fc1(w))))
        return x * w


class DWSepSEBlock(nn.Module):
    """Depthwise-Separable Conv + SE/4 + Hardswish with optional residual connection."""

    def __init__(
        self,
        ci: int,
        co: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
        use_residual: bool = False,
    ):
        super().__init__()
        pad = (kernel_size // 2) * dilation
        self.dw = nn.Conv2d(
            ci,
            ci,
            kernel_size=kernel_size,
            stride=stride,
            padding=pad,
            dilation=dilation,
            groups=ci,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(ci)
        self.act1 = nn.Hardswish(inplace=True)
        self.pw = nn.Conv2d(ci, co, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(co)
        self.se = SEBlock(co, reduction=4)
        self.act2 = nn.Hardswish(inplace=True)
        self.use_res = bool(use_residual and stride == 1 and ci == co)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act1(self.bn1(self.dw(x)))
        y = self.se(self.bn2(self.pw(y)))
        y = self.act2(y)
        if self.use_res:
            return x + y
        return y


class MicroContextVerifierV2(nn.Module):
    """
    5-Stage Depthwise-Separable + SE/4 + Hardswish Stage-2 Context ROI Verifier
    with Dual-Region Masked Context Pooling (inside M_box vs surrounding 2.5x context).

    Spatial resolution progression (160x160 input):
      Stage 1 (Stem, s=2): 160 -> 80  (c0)
      Stage 2 (s=2 + res):  80 -> 40  (c1)
      Stage 3 (s=2 + res):  40 -> 20  (c2)
      Stage 4 (s=2 + res):  20 -> 10  (c3)
      Stage 5 (s=1, d=2) :  10 -> 10  (c4)  <- preserves crisp 10x10 M_box mask grid + wide RF
      Head               : Dual-Region Masked Context Pooling [f_in, f_ctx, f_diff] -> (3*c4 -> 1)
    """

    def __init__(
        self,
        channels: Sequence[int] = (16, 24, 48, 64, 80),
        dropout: float = 0.15,
    ):
        super().__init__()
        c0, c1, c2, c3, c4 = [int(c) for c in channels]
        self.channels = (c0, c1, c2, c3, c4)

        self.stage1 = nn.Sequential(
            nn.Conv2d(4, c0, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c0),
            nn.Hardswish(inplace=True),
        )
        self.stage2 = nn.Sequential(
            DWSepSEBlock(c0, c1, kernel_size=3, stride=2),
            DWSepSEBlock(c1, c1, kernel_size=3, stride=1, use_residual=True),
        )
        self.stage3 = nn.Sequential(
            DWSepSEBlock(c1, c2, kernel_size=3, stride=2),
            DWSepSEBlock(c2, c2, kernel_size=3, stride=1, use_residual=True),
        )
        self.stage4 = nn.Sequential(
            DWSepSEBlock(c2, c3, kernel_size=3, stride=2),
            DWSepSEBlock(c3, c3, kernel_size=3, stride=1, use_residual=True),
        )
        self.stage5 = DWSepSEBlock(c3, c4, kernel_size=3, stride=1, dilation=2, use_residual=False)

        self.drop = nn.Dropout(p=float(dropout))
        self.fc = nn.Linear(3 * c4, 1)

    def forward(self, roi_4ch: torch.Tensor) -> torch.Tensor:
        f = self.stage1(roi_4ch)
        f = self.stage2(f)
        f = self.stage3(f)
        f = self.stage4(f)
        f = self.stage5(f)  # [B, c4, 10, 10]

        # Downsample Ch 3 M_box (160x160 -> 10x10) using exact 16x16 average pooling
        m = F.avg_pool2d(roi_4ch[:, 3:4, :, :], kernel_size=16, stride=16)
        m_inv = 1.0 - m
        eps = 1e-5
        f_in = (f * m).sum(dim=(2, 3)) / (m.sum(dim=(2, 3)) + eps)
        f_ctx = (f * m_inv).sum(dim=(2, 3)) / (m_inv.sum(dim=(2, 3)) + eps)
        f_diff = f_in - f_ctx

        h = torch.cat([f_in, f_ctx, f_diff], dim=1)
        logit = self.fc(self.drop(h)).squeeze(1)
        return logit


def preprocess_crop_np(rgb: np.ndarray, msk: np.ndarray) -> np.ndarray:
    x_rgb = (rgb.astype(np.float32) * (1.0 / 255.0)).transpose(2, 0, 1)
    x_rgb = (x_rgb - IMAGENET_MEAN) / IMAGENET_STD
    x_msk = (msk.astype(np.float32) * (1.0 / 255.0))[None, :, :]
    return np.ascontiguousarray(np.concatenate([x_rgb, x_msk], axis=0), dtype=np.float32)


def precompute_teacher_logits_ort(
    rgbs: np.ndarray,
    masks: np.ndarray,
    onnx_path: Path,
    num_threads: int = 4,
    include_hflip: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Run teacher ONNX on clean (and optionally h-flipped) crops."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = int(num_threads)
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    n = len(rgbs)
    logits_clean = np.empty((n,), dtype=np.float32)
    logits_flip = np.empty((n,), dtype=np.float32) if include_hflip else None

    for i in range(n):
        x4 = preprocess_crop_np(rgbs[i], masks[i])[None, ...]
        logits_clean[i] = float(sess.run([out_name], {in_name: x4})[0].reshape(-1)[0])
        if include_hflip and logits_flip is not None:
            x4f = preprocess_crop_np(rgbs[i, :, ::-1], masks[i, :, ::-1])[None, ...]
            logits_flip[i] = float(sess.run([out_name], {in_name: x4f})[0].reshape(-1)[0])
    return logits_clean, logits_flip


class DistillContextDataset(Dataset):
    def __init__(
        self,
        rgbs: np.ndarray,
        masks: np.ndarray,
        labels: np.ndarray,
        t_logits_clean: Optional[np.ndarray] = None,
        t_logits_flip: Optional[np.ndarray] = None,
        augment: bool = False,
    ):
        self.rgbs = rgbs
        self.masks = masks
        self.labels = labels
        self.t_logits_clean = t_logits_clean
        self.t_logits_flip = t_logits_flip
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        rgb = self.rgbs[idx].copy()
        msk = self.masks[idx].copy()
        y = float(self.labels[idx])
        flipped = False

        if self.augment:
            # Horizontal flip (matched identically with precomputed teacher clean/flip logit!)
            if np.random.rand() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1])
                msk = np.ascontiguousarray(msk[:, ::-1])
                flipped = True

            # Spatial shift + scale + mild rotation jitter (critical for from-scratch generalization!)
            if np.random.rand() < 0.65:
                scale = float(np.random.uniform(0.88, 1.14))
                angle = float(np.random.uniform(-7.0, 7.0))
                tx = float(np.random.uniform(-0.08, 0.08)) * CROP_SIZE
                ty = float(np.random.uniform(-0.08, 0.08)) * CROP_SIZE
                cx = 0.5 * CROP_SIZE
                M = cv2.getRotationMatrix2D((cx, cx), angle, scale).astype(np.float32)
                M[0, 2] += tx
                M[1, 2] += ty
                rgb = cv2.warpAffine(
                    rgb, M, (CROP_SIZE, CROP_SIZE),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(114, 114, 114),
                )
                msk_w = cv2.warpAffine(
                    msk, M, (CROP_SIZE, CROP_SIZE),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
                if msk_w.sum() > 0:
                    msk = msk_w

            # Photometric brightness / contrast / gamma
            if np.random.rand() < 0.75:
                alpha = float(np.random.uniform(0.75, 1.30))
                beta = float(np.random.uniform(-18.0, 22.0))
                rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)
            if np.random.rand() < 0.30:
                gamma = float(np.random.uniform(0.80, 1.25))
                lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
                rgb = lut[rgb]

            # Random Gaussian blur / CCTV softness
            if np.random.rand() < 0.25:
                rgb = cv2.GaussianBlur(rgb, (3, 3), float(np.random.uniform(0.5, 1.2)))

            # Random JPEG compression artifact
            if np.random.rand() < 0.30:
                q = int(np.random.randint(45, 92))
                ok, buf = cv2.imencode(
                    ".jpg",
                    cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                    [int(cv2.IMWRITE_JPEG_QUALITY), q],
                )
                if ok:
                    rgb = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

        x4 = preprocess_crop_np(rgb, msk)
        if self.t_logits_clean is not None:
            tz = float(self.t_logits_flip[idx] if (flipped and self.t_logits_flip is not None) else self.t_logits_clean[idx])
        else:
            tz = 0.0
        return torch.from_numpy(x4), torch.tensor(y, dtype=torch.float32), torch.tensor(tz, dtype=torch.float32)


def compute_val_metrics(probs: np.ndarray, ys: np.ndarray) -> Dict[str, float]:
    best_f1, best_thr = -1.0, 0.5
    for thr in np.linspace(0.15, 0.85, 71):
        pred = probs >= thr
        tp = int(((pred == 1) & (ys == 1)).sum())
        fp = int(((pred == 1) & (ys == 0)).sum())
        fn = int(((pred == 0) & (ys == 1)).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2.0 * prec * rec / max(1e-9, prec + rec)
        if f1 > best_f1:
            best_f1, best_thr = f1, float(thr)

    pred = probs >= best_thr
    tp = int(((pred == 1) & (ys == 1)).sum())
    fp = int(((pred == 1) & (ys == 0)).sum())
    tn = int(((pred == 0) & (ys == 0)).sum())
    fn = int(((pred == 0) & (ys == 1)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)

    pos_scores = probs[ys == 1]
    neg_scores = probs[ys == 0]
    auc = float(
        np.mean(pos_scores[:, None] > neg_scores[None, :])
        + 0.5 * np.mean(pos_scores[:, None] == neg_scores[None, :])
    )
    return {
        "auc": round(auc, 5),
        "best_thr": round(best_thr, 3),
        "val_f1_pct": round(best_f1 * 100.0, 2),
        "val_prec_pct": round(prec * 100.0, 2),
        "val_recall_pct": round(rec * 100.0, 2),
        "val_fpr_pct": round(fp / max(1, fp + tn) * 100.0, 2),
    }


def bernoulli_kd_loss(z_s: torch.Tensor, z_t: torch.Tensor, T: float = 2.0) -> torch.Tensor:
    """Exact T^2 * KL(Ber(sigmoid(z_t/T)) || Ber(sigmoid(z_s/T)))."""
    p_t = torch.sigmoid(z_t / T).clamp(1e-6, 1.0 - 1e-6)
    bce_soft = F.binary_cross_entropy_with_logits(z_s / T, p_t, reduction="none")
    ent_t = -(p_t * torch.log(p_t) + (1.0 - p_t) * torch.log(1.0 - p_t))
    kl = (bce_soft - ent_t).clamp_min(0.0)
    return (T * T) * kl.mean()


def count_onnx_params(onnx_path: Path) -> int:
    m = onnx.load(str(onnx_path))
    return int(sum(int(np.prod(t.dims)) for t in m.graph.initializer))


def benchmark_onnx_model(
    onnx_path: Path,
    vl_rgb: np.ndarray,
    vl_msk: np.ndarray,
    vl_y: np.ndarray,
    num_threads: int = 2,
) -> Dict[str, object]:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = int(num_threads)
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    inps = [(i.name, list(i.shape), i.type) for i in sess.get_inputs()]
    outs = [(o.name, list(o.shape), o.type) for o in sess.get_outputs()]
    in_name = inps[0][0]
    out_name = outs[0][0]

    # Exact validation evaluation on all 700 crops
    n = len(vl_y)
    logits = np.empty((n,), dtype=np.float32)
    x0 = None
    for i in range(n):
        x4 = preprocess_crop_np(vl_rgb[i], vl_msk[i])[None, ...]
        if i == 0:
            x0 = x4
        logits[i] = float(sess.run([out_name], {in_name: x4})[0].reshape(-1)[0])
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
    metrics = compute_val_metrics(probs, vl_y)

    # Warmed CPU latency benchmark
    assert x0 is not None
    for _ in range(30):
        sess.run([out_name], {in_name: x0})
    times_ms: List[float] = []
    for _ in range(150):
        t0 = time.perf_counter()
        sess.run([out_name], {in_name: x0})
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "onnx_path": str(onnx_path),
        "onnx_params": count_onnx_params(onnx_path),
        "size_bytes": int(onnx_path.stat().st_size),
        "size_kb": round(onnx_path.stat().st_size / 1024.0, 2),
        "inputs": inps,
        "outputs": outs,
        "val_metrics": metrics,
        "ort_threads": int(num_threads),
        "latency_mean_ms": round(float(np.mean(times_ms)), 3),
        "latency_median_ms": round(float(np.median(times_ms)), 3),
        "latency_p95_ms": round(float(np.percentile(times_ms, 95)), 3),
    }


@torch.no_grad()
def evaluate_torch(model: nn.Module, loader: DataLoader) -> Dict[str, float]:
    model.eval()
    probs, ys = [], []
    for xb, yb, _ in loader:
        xb = xb.to(memory_format=torch.channels_last)
        p = torch.sigmoid(model(xb)).cpu().numpy()
        probs.append(p)
        ys.append(yb.numpy())
    return compute_val_metrics(np.concatenate(probs), np.concatenate(ys))


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_e, p in zip(ema_model.parameters(), model.parameters()):
            p_e.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for b_e, b in zip(ema_model.buffers(), model.buffers()):
            b_e.copy_(b)


def export_onnx_and_verify(
    model: MicroContextVerifierV2,
    state_dict: Dict[str, torch.Tensor],
    onnx_path: Path,
    vl_rgb: np.ndarray,
    vl_msk: np.ndarray,
) -> float:
    clean = MicroContextVerifierV2(channels=model.channels, dropout=0.0)
    clean.load_state_dict({k: v.detach().cpu().contiguous() for k, v in state_dict.items()})
    clean.eval()

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 4, CROP_SIZE, CROP_SIZE, dtype=torch.float32)
    torch.onnx.export(
        clean,
        dummy,
        str(onnx_path),
        input_names=["roi_4ch"],
        output_names=["fire_logit"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    # Verify ONNX I/O contract and PyTorch vs ORT equivalence
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in0 = sess.get_inputs()[0]
    out0 = sess.get_outputs()[0]
    assert in0.name == "roi_4ch" and list(in0.shape) == [1, 4, CROP_SIZE, CROP_SIZE], f"Bad input: {in0}"
    assert out0.name == "fire_logit" and list(out0.shape) == [1], f"Bad output: {out0}"

    max_diff = 0.0
    with torch.no_grad():
        for i in range(min(15, len(vl_rgb))):
            x4 = preprocess_crop_np(vl_rgb[i], vl_msk[i])[None, ...]
            pt_out = clean(torch.from_numpy(x4)).numpy()
            ort_out = sess.run(["fire_logit"], {"roi_4ch": x4})[0]
            max_diff = max(max_diff, float(np.max(np.abs(pt_out - ort_out))))
    assert max_diff < 1e-4, f"PyTorch vs ORT max_diff too large: {max_diff}"

    # Verify Stage2ContextROIVerifier loads and runs it cleanly
    ver = Stage2ContextROIVerifier(onnx_path=onnx_path, cfg=Stage2VerifierConfig(), num_threads=2)
    bgr0 = cv2.cvtColor(vl_rgb[0], cv2.COLOR_RGB2BGR)
    p0 = ver.score_roi(bgr0, [48.0, 48.0, 112.0, 112.0])
    assert 0.0 <= p0 <= 1.0 and math.isfinite(p0), f"Invalid Stage2ContextROIVerifier prob: {p0}"
    return max_diff


def train_arch(
    arch_name: str,
    tr_rgb: np.ndarray,
    tr_msk: np.ndarray,
    tr_y: np.ndarray,
    vl_rgb: np.ndarray,
    vl_msk: np.ndarray,
    vl_y: np.ndarray,
    t_tr_clean: np.ndarray,
    t_tr_flip: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    temperature: float,
    kd_alpha: float,
    seed: int,
    num_threads: int,
) -> Tuple[MicroContextVerifierV2, Dict[str, torch.Tensor], Dict[str, object]]:
    set_all_seeds(seed)
    torch.set_num_threads(num_threads)

    channels = ARCH_CONFIGS[arch_name]
    model = MicroContextVerifierV2(channels=channels, dropout=0.15).to(memory_format=torch.channels_last)
    ema_model = copy.deepcopy(model)
    n_pt_params = int(sum(p.numel() for p in model.parameters()))
    print(f"\n[{arch_name}] channels={channels} | PyTorch params={n_pt_params:,}", flush=True)

    train_ds = DistillContextDataset(tr_rgb, tr_msk, tr_y, t_tr_clean, t_tr_flip, augment=True)
    val_ds = DistillContextDataset(vl_rgb, vl_msk, vl_y, None, None, augment=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    warmup_epochs = min(3, max(1, epochs // 12))

    def lr_lambda(ep_idx: int) -> float:
        if ep_idx < warmup_epochs:
            return float(ep_idx + 1) / float(warmup_epochs)
        prog = float(ep_idx - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    best_score = -1.0
    best_metrics: Dict[str, float] = {}
    best_epoch = -1
    best_tag = "raw"
    best_state: Optional[Dict[str, torch.Tensor]] = None
    history: List[Dict[str, object]] = []

    t0_all = time.perf_counter()
    step = 0
    for ep in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        loss_sum = 0.0
        bce_sum = 0.0
        kd_sum = 0.0
        n_b = 0

        for xb, yb, tzb in train_loader:
            xb = xb.to(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            z_s = model(xb)
            # Mild label smoothing (0.04, matching teacher) prevents late-epoch logit saturation
            yb_sm = yb * 0.96 + 0.02
            l_bce = F.binary_cross_entropy_with_logits(z_s, yb_sm)
            l_kd = bernoulli_kd_loss(z_s, tzb, T=temperature)
            loss = (1.0 - kd_alpha) * l_bce + kd_alpha * l_kd
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            step += 1
            ema_decay = min(0.992, (1.0 + step) / (10.0 + step))
            update_ema(ema_model, model, ema_decay)

            loss_sum += float(loss.item())
            bce_sum += float(l_bce.item())
            kd_sum += float(l_kd.item())
            n_b += 1

        scheduler.step()
        vm_raw = evaluate_torch(model, val_loader)
        vm_ema = evaluate_torch(ema_model, val_loader)

        # Gate-aware joint AUC + F1 selection (prioritize clearing AUC>=0.990 & F1>=96.5%)
        def _sel_key(vm: Dict[str, float]) -> float:
            gate_bonus = 0.05 if (vm["auc"] >= 0.990 and vm["val_f1_pct"] >= 96.5) else 0.0
            return gate_bonus + vm["auc"] + 0.30 * (vm["val_f1_pct"] / 100.0)

        raw_key = _sel_key(vm_raw)
        ema_key = _sel_key(vm_ema)
        if ema_key >= raw_key:
            cur_vm, cur_key, cur_tag, cur_m = vm_ema, ema_key, "ema", ema_model
        else:
            cur_vm, cur_key, cur_tag, cur_m = vm_raw, raw_key, "raw", model

        improved = cur_key > best_score
        if improved:
            best_score = cur_key
            best_metrics = dict(cur_vm)
            best_epoch = ep
            best_tag = cur_tag
            best_state = {k: v.detach().cpu().clone() for k, v in cur_m.state_dict().items()}

        ep_dt = time.perf_counter() - ep_t0
        history.append({
            "epoch": ep,
            "lr": round(float(optimizer.param_groups[0]["lr"]), 6),
            "loss": round(loss_sum / max(1, n_b), 4),
            "bce": round(bce_sum / max(1, n_b), 4),
            "kd": round(kd_sum / max(1, n_b), 4),
            "val_raw": vm_raw,
            "val_ema": vm_ema,
            "sec": round(ep_dt, 2),
        })
        if ep == 1 or ep % 5 == 0 or improved or ep == epochs:
            print(
                f"  [{arch_name}] ep {ep:02d}/{epochs} ({ep_dt:4.1f}s) "
                f"loss={loss_sum/max(1,n_b):.4f} (bce={bce_sum/max(1,n_b):.4f}, kd={kd_sum/max(1,n_b):.4f}) | "
                f"{cur_tag} AUC={cur_vm['auc']:.5f} F1={cur_vm['val_f1_pct']:.2f}% "
                f"(Rec={cur_vm['val_recall_pct']:.1f}%, FPR={cur_vm['val_fpr_pct']:.1f}% @thr={cur_vm['best_thr']})"
                + (" *BEST*" if improved else ""),
                flush=True,
            )

    total_sec = time.perf_counter() - t0_all
    assert best_state is not None
    info = {
        "arch": arch_name,
        "channels": list(channels),
        "pytorch_params": n_pt_params,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "temperature": temperature,
        "kd_alpha": kd_alpha,
        "seed": seed,
        "train_time_sec": round(total_sec, 1),
        "best_epoch": best_epoch,
        "best_source": best_tag,
        "best_val_metrics": best_metrics,
        "history": history,
    }
    return model, best_state, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["micro32", "micro46", "auto"], default="auto")
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=3.0e-3)
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--kd-alpha", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--auto-fallback-auc", type=float, default=0.992)
    ap.add_argument("--out-onnx", type=Path, default=OUT_ONNX)
    ap.add_argument("--out-report", type=Path, default=OUT_REPORT)
    args = ap.parse_args()

    print("=" * 84)
    print("  TRAIN STAGE-2 MicroContextVerifierV2 (Teacher-Student Logit KD -> Pure ONNX)")
    print("=" * 84)

    assert CACHE_CROPS.exists(), f"Missing crop cache: {CACHE_CROPS}"
    assert TEACHER_ONNX.exists(), f"Missing teacher ONNX: {TEACHER_ONNX}"

    d = np.load(str(CACHE_CROPS))
    tr_rgb, tr_msk, tr_y = d["tr_rgb"], d["tr_msk"], d["tr_y"]
    vl_rgb, vl_msk, vl_y = d["vl_rgb"], d["vl_msk"], d["vl_y"]
    print(f"Loaded crops: train={len(tr_y)} (pos={int(tr_y.sum())}), val={len(vl_y)} (pos={int(vl_y.sum())})", flush=True)

    # 1. Benchmark teacher ONNX + precompute (or load cached) teacher soft logits
    print("\nStep 1: Benchmarking Teacher ONNX & loading/precomputing teacher soft logits...", flush=True)
    t0 = time.perf_counter()
    teacher_bench = benchmark_onnx_model(TEACHER_ONNX, vl_rgb, vl_msk, vl_y, num_threads=2)
    if CACHE_TEACHER_LOGITS.exists():
        td = np.load(str(CACHE_TEACHER_LOGITS))
        t_tr_clean, t_tr_flip = td["clean"], td["flip"]
        t_src = f"loaded cache in {time.perf_counter()-t0:.1f}s"
    else:
        t_tr_clean, t_tr_flip = precompute_teacher_logits_ort(
            tr_rgb, tr_msk, TEACHER_ONNX, num_threads=args.threads, include_hflip=True
        )
        np.savez(str(CACHE_TEACHER_LOGITS), clean=t_tr_clean, flip=t_tr_flip)
        t_src = f"precomputed & cached in {time.perf_counter()-t0:.1f}s"
    print(
        f"  Teacher ({TEACHER_ONNX.name}): params={teacher_bench['onnx_params']:,}, "
        f"size={teacher_bench['size_kb']} KB, Val AUC={teacher_bench['val_metrics']['auc']:.5f}, "
        f"Val F1={teacher_bench['val_metrics']['val_f1_pct']:.2f}%, "
        f"CPU lat={teacher_bench['latency_median_ms']:.3f} ms/ROI ({t_src})",
        flush=True,
    )

    # 2. Train micro32 first (or requested arch)
    arch_order = ["micro32"] if args.arch in ("micro32", "auto") else ["micro46"]
    runs: Dict[str, Dict[str, object]] = {}
    chosen_arch = arch_order[0]
    chosen_model = None
    chosen_state = None

    for arch_name in arch_order:
        m, sd, info = train_arch(
            arch_name,
            tr_rgb, tr_msk, tr_y,
            vl_rgb, vl_msk, vl_y,
            t_tr_clean, t_tr_flip,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            temperature=args.temperature,
            kd_alpha=args.kd_alpha,
            seed=args.seed,
            num_threads=args.threads,
        )
        runs[arch_name] = info
        chosen_arch, chosen_model, chosen_state = arch_name, m, sd

    if args.arch == "auto" and float(runs["micro32"]["best_val_metrics"]["auc"]) < args.auto_fallback_auc:
        print(
            f"\n[auto] micro32 Val AUC={runs['micro32']['best_val_metrics']['auc']:.5f} < {args.auto_fallback_auc}; "
            f"also training micro46 for comparison...",
            flush=True,
        )
        m46, sd46, info46 = train_arch(
            "micro46",
            tr_rgb, tr_msk, tr_y,
            vl_rgb, vl_msk, vl_y,
            t_tr_clean, t_tr_flip,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            temperature=args.temperature,
            kd_alpha=args.kd_alpha,
            seed=args.seed,
            num_threads=args.threads,
        )
        runs["micro46"] = info46
        if float(info46["best_val_metrics"]["auc"]) > float(runs["micro32"]["best_val_metrics"]["auc"]):
            chosen_arch, chosen_model, chosen_state = "micro46", m46, sd46

    assert chosen_model is not None and chosen_state is not None
    print(f"\nStep 3: Exporting chosen model ({chosen_arch}) -> {args.out_onnx}", flush=True)
    max_diff = export_onnx_and_verify(chosen_model, chosen_state, args.out_onnx, vl_rgb, vl_msk)
    student_bench = benchmark_onnx_model(args.out_onnx, vl_rgb, vl_msk, vl_y, num_threads=2)

    param_ratio = teacher_bench["onnx_params"] / max(1, student_bench["onnx_params"])
    param_reduction_pct = (1.0 - student_bench["onnx_params"] / max(1, teacher_bench["onnx_params"])) * 100.0
    speedup = teacher_bench["latency_median_ms"] / max(1e-6, student_bench["latency_median_ms"])

    report = {
        "chosen_arch": chosen_arch,
        "pt_vs_ort_max_diff": max_diff,
        "teacher": teacher_bench,
        "student": student_bench,
        "compression": {
            "param_ratio_x": round(param_ratio, 2),
            "param_reduction_pct": round(param_reduction_pct, 2),
            "size_ratio_x": round(teacher_bench["size_kb"] / max(1e-6, student_bench["size_kb"]), 2),
            "latency_speedup_x": round(speedup, 2),
            "auc_delta": round(student_bench["val_metrics"]["auc"] - teacher_bench["val_metrics"]["auc"], 5),
            "f1_delta_pct": round(
                student_bench["val_metrics"]["val_f1_pct"] - teacher_bench["val_metrics"]["val_f1_pct"], 2
            ),
        },
        "runs": {k: {rk: rv for rk, rv in v.items() if rk != "history"} for k, v in runs.items()},
    }
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 84)
    print(f"  STAGE-2 COMPRESSION SUMMARY ({chosen_arch})")
    print("=" * 84)
    print(
        f"  Params : {teacher_bench['onnx_params']:,} -> {student_bench['onnx_params']:,} "
        f"({param_ratio:.1f}x smaller, -{param_reduction_pct:.2f}%)"
    )
    print(f"  Size   : {teacher_bench['size_kb']:.2f} KB -> {student_bench['size_kb']:.2f} KB")
    print(
        f"  Val AUC: {teacher_bench['val_metrics']['auc']:.5f} -> {student_bench['val_metrics']['auc']:.5f} "
        f"(delta {report['compression']['auc_delta']:+.5f})"
    )
    print(
        f"  Val F1 : {teacher_bench['val_metrics']['val_f1_pct']:.2f}% -> {student_bench['val_metrics']['val_f1_pct']:.2f}% "
        f"(@thr={student_bench['val_metrics']['best_thr']}, Rec={student_bench['val_metrics']['val_recall_pct']:.2f}%, "
        f"FPR={student_bench['val_metrics']['val_fpr_pct']:.2f}%)"
    )
    print(
        f"  CPU Lat: {teacher_bench['latency_median_ms']:.3f} ms -> {student_bench['latency_median_ms']:.3f} ms/ROI "
        f"({speedup:.2f}x faster, 2 threads) | PT-vs-ORT diff={max_diff:.2e}"
    )
    print(f"  Report : {args.out_report}")


if __name__ == "__main__":
    main()

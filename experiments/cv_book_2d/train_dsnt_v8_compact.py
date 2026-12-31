"""
Train, Export & Benchmark DSNT v8 Compact (`AdditiveFPN_CoordDSNT`, ~13.3K Params)
==================================================================================
Compresses the 5-channel DSNT sub-pixel refiner from `v7_dsnt_pw_refiner.onnx`
(`CompactDSNT5Ch`, 32,385 ONNX params, ~8.3 MMACs) to `AdditiveFPN_CoordDSNT`
(~13.3K learnable BN-folded ONNX params, ~3.6 MMACs — ~2.44x fewer params & ~2.3x fewer MACs):

  - Exact drop-in ONNX contract:
      Input : `crop`      [1, 5, 64, 64] float32
      Outputs: `coords`   [1, 2]         float32
               `heatmap`  [1, 32, 32]    float32  (preserves full 2x2 anisotropic cov_uv!)
               `peak_prob`[1]            float32
  - Architecture (`AdditiveFPN_CoordDSNT`):
      * Internal CoordConv 1D buffers (`cx_1d`, `cy_1d` in [-1, 1], only 128 floats stored!)
        broadcast & concatenated inside `forward()` (`5 -> 7` channels into `enc1`).
      * Compact encoder: `enc1(7->16, s=2)` -> `enc2(16->32->32, s=2)` -> `enc3(32->56->56, s=2)`
      * Additive FPN 1x1 lateral projections (`56/32/16 -> dec=24`) + top-down bilinear add
        + 2 lightweight `DWSep(24->24)` refine blocks + `1x1 Conv(24->1)` heatmap head.
  - Training objective (strictly leak-free splits matching `train_perspective_dsnt.py`,
      with v8b debiasing recipe):
      * Filter extreme `hfd_train` bottom-edge labels (`0.70 <= rel_y <= 1.02`) & rebalance
        domain pool (`3x synth + 1x clean real`)
      * Independent box-edge jitter (`build_train_batch_debiased`) to cure GT->YOLO box shift
      * Perspective-Weighted SmoothL1 on `(cx, cy)` with floor-safe `wy >= 0.75`
      * Explicit synthetic batch signed mean-`dy` penalty (`lambda_bias = 1.5`)
      * GT Gaussian KL (`0.05 * KL(P_s || P_gt)`)
      * Annealed Self-Distillation from `v7_dsnt_pw_refiner.onnx`:
          - synthetic samples: linear `0.05 -> 0.0` over ep 1..8
          - real samples (`is_synth == 0`): optional `--kd-real` (default `0.0`)
      * Bias-aware validation selection (`val_score + 0.25 * |synth_bias_dy_px|`)
      * AdamW + Warmup + CosineAnnealingLR + EMA (`decay <= 0.985`)

Post-export evaluation (ZERO leakage — only runs after frozen ONNX export):
  - 2D accuracy (`L2`, `|dy|`, `pw_|dy|`) vs `v7_dsnt_pw_refiner.onnx` on:
      * `v3/test` (N=91)
      * `XR-6`    (N=231)
      * `Gold-93` (N=87, using `datasets/home-fire-dataset/test/images` fallback)
  - Exact ONNX parameter count, KB size, PT-vs-ORT diff, and warmed ORT CPU latency (`ms/det`).

Exports -> models/Depth3D_Localizer/weights/v8_dsnt_pw_compact.onnx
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DEPTH3D_DIR = REPO_ROOT / "models" / "Depth3D_Localizer"
for _p in (str(REPO_ROOT), str(DEPTH3D_DIR), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dsnt_uncertainty import DSNTUncertaintyEstimator, build_dsnt_input_tensor  # noqa: E402
from train_perspective_dsnt import (  # noqa: E402
    CROP_SIZE,
    HFD_ROOT,
    HM_SIZE,
    ML_ROOT,
    ML_VAL_LAYOUTS,
    PATCH_SIZE,
    SEED,
    V3_ROOT,
    VAL_JITTER_SEED,
    VAL_PAD,
    build_extra_channels_single,
    build_val_tensors,
    evaluate_predictions,
    prepare_cache,
    sample_coarse_jitter,
    set_all_seeds,
)

OUT_DIR = HERE / "output"
WEIGHTS_DIR = DEPTH3D_DIR / "weights"
DEFAULT_CACHE = OUT_DIR / "_v8_dsnt_cache.npz"
TEACHER_V7_ONNX = WEIGHTS_DIR / "v7_dsnt_pw_refiner.onnx"
DEFAULT_V8_ONNX = WEIGHTS_DIR / "v8_dsnt_pw_compact.onnx"
DEFAULT_REPORT = OUT_DIR / "v8_dsnt_compact_report.json"

FROZEN_W1_JSON = OUT_DIR / "direction_b_frozen_2d.json"
CACHE_V6_ML = OUT_DIR / ".cache_v6_fp32_ml_test.json"
CACHE_V6_GOLD = OUT_DIR / ".cache_v6_fp32_gold93.json"
GOLD_JSON = REPO_ROOT / "output" / "gold_100_clean.json"
GOLD_IMG_DIR_RUN4 = REPO_ROOT / "datasets" / "dataset_fire_pose_run4" / "test" / "images"
GOLD_IMG_DIR_HFD = REPO_ROOT / "datasets" / "home-fire-dataset" / "test" / "images"
SOUP_A50_ONNX = OUT_DIR / "mixed_int8_models" / "v6_soup_a50_M3_StemAndHeadFP32.onnx"


class DWSep(nn.Module):
    def __init__(self, ci: int, co: int, stride: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(ci, ci, 3, stride=stride, padding=1, groups=ci, bias=False)
        self.bn1 = nn.BatchNorm2d(ci)
        self.pw = nn.Conv2d(ci, co, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(co)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.dw(x)))
        x = self.act(self.bn2(self.pw(x)))
        return x


class AdditiveFPN_CoordDSNT(nn.Module):
    """
    Compact 5-ch CoordConv + Additive FPN DSNT Refiner (~13.3K BN-folded params, ~3.6 MMACs).
    Input:  crop [B, 5, 64, 64]
    Output: coords [B, 2], heatmap [B, 32, 32], peak_prob [B]
    """

    def __init__(self, c1: int = 16, c2: int = 32, c3: int = 56, dec: int = 24):
        super().__init__()
        self.c1, self.c2, self.c3, self.dec = int(c1), int(c2), int(c3), int(dec)

        # Compact 1D CoordConv buffers in [-1, 1] (only 128 floats total, NOT 8192!)
        c_lin = torch.linspace(-1.0, 1.0, CROP_SIZE, dtype=torch.float32)
        self.register_buffer("cx_1d", c_lin.view(1, 1, 1, CROP_SIZE))
        self.register_buffer("cy_1d", c_lin.view(1, 1, CROP_SIZE, 1))

        # Encoder (5 + 2 CoordConv = 7 input channels)
        self.enc1 = nn.Sequential(
            nn.Conv2d(7, c1, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
        )
        self.enc2 = nn.Sequential(DWSep(c1, c2, 2), DWSep(c2, c2, 1))
        self.enc3 = nn.Sequential(DWSep(c2, c3, 2), DWSep(c3, c3, 1))

        # Additive FPN 1x1 lateral projections
        self.lat3 = nn.Sequential(nn.Conv2d(c3, dec, 1, bias=False), nn.BatchNorm2d(dec))
        self.lat2 = nn.Sequential(nn.Conv2d(c2, dec, 1, bias=False), nn.BatchNorm2d(dec))
        self.lat1 = nn.Sequential(nn.Conv2d(c1, dec, 1, bias=False), nn.BatchNorm2d(dec))

        # Two lightweight DWSep(dec -> dec) top-down refine blocks
        self.refine2 = DWSep(dec, dec, 1)
        self.refine1 = DWSep(dec, dec, 1)
        self.head = nn.Conv2d(dec, 1, 1)

        # DSNT expectation grid matching [0, 1] cell centers
        g = (torch.arange(HM_SIZE, dtype=torch.float32) + 0.5) / float(HM_SIZE)
        self.register_buffer("gx", g.view(1, 1, HM_SIZE))
        self.register_buffer("gy", g.view(1, HM_SIZE, 1))

    def forward_logits(self, crop: torch.Tensor) -> torch.Tensor:
        # Broadcast 1D coord vectors using zero-shaped spatial reference (keeps ONNX tiny!)
        zero_hw = crop[:, :1, :, :] * 0.0
        coord_x = zero_hw + self.cx_1d
        coord_y = zero_hw + self.cy_1d
        x = torch.cat([crop, coord_x, coord_y], dim=1)  # [B, 7, 64, 64]

        f1 = self.enc1(x)   # [B, c1, 32, 32]
        f2 = self.enc2(f1)  # [B, c2, 16, 16]
        f3 = self.enc3(f2)  # [B, c3, 8, 8]

        p3 = self.lat3(f3)
        p2 = F.interpolate(p3, size=(16, 16), mode="bilinear", align_corners=False) + self.lat2(f2)
        p2 = self.refine2(p2)
        p1 = F.interpolate(p2, size=(32, 32), mode="bilinear", align_corners=False) + self.lat1(f1)
        p1 = self.refine1(p1)
        return self.head(p1).squeeze(1)

    def forward(self, crop: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.forward_logits(crop)
        b = logits.shape[0]
        heatmap = torch.softmax(logits.reshape(b, HM_SIZE * HM_SIZE), dim=1).reshape(b, HM_SIZE, HM_SIZE)
        peak_prob = heatmap.amax(dim=(1, 2))
        cx = (heatmap * self.gx).sum(dim=(1, 2))
        cy = (heatmap * self.gy).sum(dim=(1, 2))
        coords = torch.stack([cx, cy], dim=1)
        return coords, heatmap, peak_prob


def count_onnx_params(onnx_path: Path) -> Dict[str, int]:
    m = onnx.load(str(onnx_path))
    total_init = 0
    learnable_init = 0
    buf_names = {"cx_1d", "cy_1d", "gx", "gy"}
    for t in m.graph.initializer:
        n = int(np.prod(t.dims))
        total_init += n
        if t.name not in buf_names and t.data_type == onnx.TensorProto.FLOAT:
            learnable_init += n
    return {"total_initializers": total_init, "learnable_fp32_params": learnable_init}


def estimate_macs_v8(c1: int = 16, c2: int = 32, c3: int = 56, dec: int = 24) -> int:
    macs = 0
    macs += 32 * 32 * (7 * c1 * 9)  # enc1
    macs += 16 * 16 * (c1 * 9 + c1 * c2) + 16 * 16 * (c2 * 9 + c2 * c2)  # enc2
    macs += 8 * 8 * (c2 * 9 + c2 * c3) + 8 * 8 * (c3 * 9 + c3 * c3)      # enc3
    macs += 8 * 8 * (c3 * dec) + 16 * 16 * (c2 * dec) + 32 * 32 * (c1 * dec)  # laterals
    macs += 16 * 16 * (dec * 9 + dec * dec)  # refine2
    macs += 32 * 32 * (dec * 9 + dec * dec)  # refine1
    macs += 32 * 32 * dec  # head
    return int(macs)


class V7TeacherORT:
    """Fast CPU ONNX runner for v7_dsnt_pw_refiner.onnx self-distillation heatmaps."""

    def __init__(self, onnx_path: Path, num_threads: int = 4):
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = int(num_threads)
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        self.hm_name = self.sess.get_outputs()[1].name

    def predict_heatmaps_batch(self, xb_np: np.ndarray) -> np.ndarray:
        bs = xb_np.shape[0]
        hms = np.empty((bs, HM_SIZE, HM_SIZE), dtype=np.float32)
        for i in range(bs):
            xi = np.ascontiguousarray(xb_np[i : i + 1], dtype=np.float32)
            hms[i] = self.sess.run([self.hm_name], {self.in_name: xi})[0][0]
        return hms


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_e, p in zip(ema_model.parameters(), model.parameters()):
            p_e.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for b_e, b in zip(ema_model.buffers(), model.buffers()):
            b_e.copy_(b)


@torch.no_grad()
def predict_val(model: AdditiveFPN_CoordDSNT, X_val_t: torch.Tensor, vbounds: np.ndarray, bs: int = 128) -> Tuple[np.ndarray, float]:
    model.eval()
    n = X_val_t.shape[0]
    preds = np.empty((n, 2), dtype=np.float32)
    peaks: List[float] = []
    for i in range(0, n, bs):
        xb = X_val_t[i : i + bs].to(memory_format=torch.channels_last)
        coords, _, pk = model(xb)
        c_np = coords.numpy()
        b_slice = vbounds[i : i + bs]
        rw = (b_slice[:, 2] - b_slice[:, 0]).astype(np.float32)
        rh = (b_slice[:, 3] - b_slice[:, 1]).astype(np.float32)
        preds[i : i + bs, 0] = b_slice[:, 0] + c_np[:, 0] * rw
        preds[i : i + bs, 1] = b_slice[:, 1] + c_np[:, 1] * rh
        peaks.extend(pk.numpy().tolist())
    return preds, float(np.mean(peaks))


def export_and_verify_onnx(
    state_dict: Dict[str, torch.Tensor],
    onnx_path: Path,
    X_val: np.ndarray,
    ort_threads: int = 2,
) -> Dict[str, Any]:
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    m = AdditiveFPN_CoordDSNT()
    clean_sd = {k: v.detach().cpu().contiguous() for k, v in state_dict.items()}
    m.load_state_dict(clean_sd)
    m.eval()

    dummy = torch.randn(1, 5, CROP_SIZE, CROP_SIZE, dtype=torch.float32)
    torch.onnx.export(
        m,
        dummy,
        str(onnx_path),
        dynamo=False,
        opset_version=17,
        do_constant_folding=True,
        input_names=["crop"],
        output_names=["coords", "heatmap", "peak_prob"],
    )

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = ort_threads
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    inps = [(i.name, list(i.shape), i.type) for i in sess.get_inputs()]
    outs = [(o.name, list(o.shape), o.type) for o in sess.get_outputs()]
    assert inps[0][0] == "crop" and inps[0][1] == [1, 5, 64, 64], f"Bad input spec: {inps}"
    assert [o[0] for o in outs] == ["coords", "heatmap", "peak_prob"], f"Bad output names: {outs}"
    assert [o[1] for o in outs] == [[1, 2], [1, 32, 32], [1]], f"Bad output shapes: {outs}"

    max_diff = 0.0
    with torch.no_grad():
        for i in range(min(10, len(X_val))):
            xi = np.ascontiguousarray(X_val[i : i + 1], dtype=np.float32)
            pc, ph, pp = m(torch.from_numpy(xi))
            oc, oh, op = sess.run(None, {"crop": xi})
            max_diff = max(
                max_diff,
                float(np.max(np.abs(pc.numpy() - oc))),
                float(np.max(np.abs(ph.numpy() - oh))),
                float(np.max(np.abs(pp.numpy() - op))),
            )
    assert max_diff < 1e-4, f"PyTorch vs ORT max diff too high: {max_diff}"

    # Verify DSNTUncertaintyEstimator loads cleanly and outputs full 2x2 PSD covariance
    est = DSNTUncertaintyEstimator(onnx_path, refine_blend=1.0, num_threads=ort_threads)
    assert est.in_channels == 5 and est.crop_size == 64
    dummy_img = np.full((240, 320, 3), 120, dtype=np.uint8)
    res = est.estimate(dummy_img, [100.0, 80.0, 180.0, 160.0], 140.0, 150.0)
    assert res is not None and res.cov_2d_px.shape == (2, 2)
    assert np.all(np.isfinite(res.cov_2d_px)) and res.cov_2d_px[0, 0] > 0 and res.cov_2d_px[1, 1] > 0

    param_counts = count_onnx_params(onnx_path)
    return {
        "path": str(onnx_path),
        "size_bytes": int(onnx_path.stat().st_size),
        "size_kb": round(onnx_path.stat().st_size / 1024.0, 2),
        "onnx_params": param_counts,
        "macs": estimate_macs_v8(),
        "inputs": inps,
        "outputs": outs,
        "pt_vs_ort_max_diff": float(max_diff),
    }


def benchmark_ort_latency(onnx_path: Path, num_threads: int = 2) -> Dict[str, float]:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = int(num_threads)
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    xi = np.random.default_rng(0).random((1, 5, CROP_SIZE, CROP_SIZE), dtype=np.float32)
    for _ in range(60):
        sess.run(None, {in_name: xi})
    times_ms = []
    for _ in range(250):
        t0 = time.perf_counter()
        sess.run(None, {in_name: xi})
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "ort_threads": int(num_threads),
        "latency_mean_ms": round(float(np.mean(times_ms)), 3),
        "latency_median_ms": round(float(np.median(times_ms)), 3),
        "latency_p95_ms": round(float(np.percentile(times_ms, 95)), 3),
    }


def build_train_batch_debiased(
    idxs: np.ndarray,
    patches: np.ndarray,
    pbounds: np.ndarray,
    img_wh: np.ndarray,
    boxes: np.ndarray,
    kpts: np.ndarray,
    is_synth: np.ndarray,
    w_persp: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Leak-free debiased training batch builder modeled on `train_perspective_dsnt.build_train_batch`.
    Adds independent box-edge jitter on the input box passed to `M_box` / ROI crop:
      x1 += U(-0.07, 0.07)*bw, x2 += U(-0.07, 0.07)*bw,
      y1 += U(-0.08, 0.08)*bh, y2 += U(-0.06, 0.06)*bh
    with valid clamp `x2 > x1 + 4, y2 > y1 + 4`, while keeping GT keypoint `(gx, gy)` exact.
    Also returns `is_synth_batch` for the explicit synthetic signed-bias regularizer.
    """
    bs = len(idxs)
    X = np.empty((bs, 5, CROP_SIZE, CROP_SIZE), dtype=np.float32)
    gt_norm = np.empty((bs, 2), dtype=np.float32)
    weights = np.empty((bs,), dtype=np.float32)
    valid = np.ones((bs,), dtype=np.float32)
    is_synth_batch = np.empty((bs,), dtype=np.float32)

    for bi, idx in enumerate(idxs):
        pl, pt, pr, pb = pbounds[idx]
        W, H = int(img_wh[idx, 0]), int(img_wh[idx, 1])
        x1, y1, x2, y2 = [float(v) for v in boxes[idx]]
        gx_gt, gy_gt = float(kpts[idx, 0]), float(kpts[idx, 1])
        synth = bool(is_synth[idx])
        is_synth_batch[bi] = 1.0 if synth else 0.0
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)

        # Jitter bbox center +/- 10%
        jdx = float(rng.uniform(-0.10, 0.10)) * bw
        jdy = float(rng.uniform(-0.10, 0.10)) * bh
        jx1, jy1, jx2, jy2 = x1 + jdx, y1 + jdy, x2 + jdx, y2 + jdy

        # Independent edge jitter (cures GT_box -> YOLO_box shift)
        jx1 += float(rng.uniform(-0.07, 0.07)) * bw
        jx2 += float(rng.uniform(-0.07, 0.07)) * bw
        jy1 += float(rng.uniform(-0.08, 0.08)) * bh
        jy2 += float(rng.uniform(-0.06, 0.06)) * bh
        if jx2 <= jx1 + 4.0:
            mid_x = 0.5 * (jx1 + jx2)
            jx1, jx2 = mid_x - 2.5, mid_x + 2.5
        if jy2 <= jy1 + 4.0:
            mid_y = 0.5 * (jy1 + jy2)
            jy1, jy2 = mid_y - 2.5, mid_y + 2.5

        # Pad jitter U(0.22, 0.40)
        pad = float(rng.uniform(0.22, 0.40))
        rb = DSNTUncertaintyEstimator.roi_bounds(W, H, (jx1, jy1, jx2, jy2), pad=pad)
        if rb is None:
            left, top, right, bottom = int(pl), int(pt), int(pr), int(pb)
        else:
            left = max(int(pl), rb[0])
            top = max(int(pt), rb[1])
            right = min(int(pr), rb[2])
            bottom = min(int(pb), rb[3])
            if right <= left + 4 or bottom <= top + 4:
                left, top, right, bottom = int(pl), int(pt), int(pr), int(pb)

        # Map ROI into 128x128 pre-crop patch coords & snap to integer slice,
        # then compute exact effective bounds in original image coords (zero sub-pixel drift).
        pw_img = max(1.0, float(pr - pl))
        ph_img = max(1.0, float(pb - pt))
        ix1 = int(np.clip(math.floor((left - pl) * PATCH_SIZE / pw_img), 0, PATCH_SIZE - 4))
        iy1 = int(np.clip(math.floor((top - pt) * PATCH_SIZE / ph_img), 0, PATCH_SIZE - 4))
        ix2 = int(np.clip(math.ceil((right - pl) * PATCH_SIZE / pw_img), ix1 + 4, PATCH_SIZE))
        iy2 = int(np.clip(math.ceil((bottom - pt) * PATCH_SIZE / ph_img), iy1 + 4, PATCH_SIZE))

        eff_l = pl + ix1 * (pw_img / PATCH_SIZE)
        eff_t = pt + iy1 * (ph_img / PATCH_SIZE)
        eff_r = pl + ix2 * (pw_img / PATCH_SIZE)
        eff_b = pt + iy2 * (ph_img / PATCH_SIZE)
        rw = max(1.0, eff_r - eff_l)
        rh = max(1.0, eff_b - eff_t)
        sx = float(CROP_SIZE) / rw
        sy = float(CROP_SIZE) / rh

        sub = patches[idx, iy1:iy2, ix1:ix2]
        rgb_u8 = cv2.resize(sub, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_LINEAR)

        # Sample realistic coarse (kx, ky) around GT kpt
        cdx, cdy = sample_coarse_jitter(synth, bw, bh, rng)
        kx_coarse = gx_gt + cdx
        ky_coarse = gy_gt + cdy

        # Crop-space coords (using jittered box for M_box, matching inference YOLO box)
        x1_c = (jx1 - eff_l) * sx
        y1_c = (jy1 - eff_t) * sy
        x2_c = (jx2 - eff_l) * sx
        y2_c = (jy2 - eff_t) * sy
        kx_c = float(np.clip((kx_coarse - eff_l) * sx, 1.0, CROP_SIZE - 1.0))
        ky_c = float(np.clip((ky_coarse - eff_t) * sy, 1.0, CROP_SIZE - 1.0))

        gt_xn = (gx_gt - eff_l) / rw
        gt_yn = (gy_gt - eff_t) / rh

        # Horizontal flip p=0.5
        if rng.random() < 0.5:
            rgb_u8 = rgb_u8[:, ::-1]
            x1_c, x2_c = CROP_SIZE - x2_c, CROP_SIZE - x1_c
            kx_c = CROP_SIZE - kx_c
            gt_xn = 1.0 - gt_xn

        rgb = rgb_u8.astype(np.float32) * (1.0 / 255.0)

        # Photometric: brightness/contrast jitter +/- 15%
        alpha = float(rng.uniform(0.85, 1.15))
        beta = float(rng.uniform(-0.15, 0.15))
        rgb = np.clip(rgb * alpha + beta, 0.0, 1.0)

        # Light Gaussian blur p=0.15
        if rng.random() < 0.15:
            rgb = cv2.GaussianBlur(rgb, (3, 3), sigmaX=float(rng.uniform(0.4, 1.0)))

        m_box, g_kpt = build_extra_channels_single(x1_c, y1_c, x2_c, y2_c, kx_c, ky_c)

        X[bi, 0:3] = rgb.transpose(2, 0, 1)
        X[bi, 3] = m_box
        X[bi, 4] = g_kpt

        if gt_xn < -0.05 or gt_xn > 1.05 or gt_yn < -0.05 or gt_yn > 1.05:
            valid[bi] = 0.0
        gt_norm[bi, 0] = float(np.clip(gt_xn, 0.0, 1.0))
        gt_norm[bi, 1] = float(np.clip(gt_yn, 0.0, 1.0))
        weights[bi] = float(w_persp[idx])

    return X, gt_norm, weights, valid, is_synth_batch


def _kd_weight_for_epoch(ep: int, kd_init: float, anneal_epochs: int) -> float:
    """Linearly anneal KD weight from kd_init (ep=1) to 0.0 (ep>=anneal_epochs)."""
    if kd_init <= 0.0 or anneal_epochs <= 0 or ep >= anneal_epochs:
        return 0.0
    if anneal_epochs == 1:
        return 0.0
    return float(kd_init * (anneal_epochs - ep) / float(anneal_epochs - 1))


def train_v8_compact(
    cache_path: Path,
    teacher_onnx: Path,
    out_onnx: Path,
    epochs: int = 28,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    weight_decay: float = 2e-4,
    kl_gt_weight: float = 0.05,
    kd_v7_weight: float = 0.05,
    kd_v7_real: float = 0.0,
    kd_anneal_epochs: int = 8,
    lambda_bias: float = 1.5,
    wy_floor: float = 0.75,
    sel_bias_weight: float = 0.25,
    ema_max_decay: float = 0.985,
    real_rel_y_min: float = 0.70,
    real_rel_y_max: float = 1.02,
    synth_repeat: int = 3,
    num_threads: int = 4,
) -> Dict[str, Any]:
    torch.set_num_threads(num_threads)
    set_all_seeds(SEED)

    npz = np.load(cache_path)
    tr_patches = npz["train_patches"]
    tr_pbounds = npz["train_bounds"]
    tr_wh = npz["train_wh"]
    tr_boxes = npz["train_boxes"]
    tr_kpts = npz["train_kpts"]
    tr_is_synth = npz["train_is_synth"]
    tr_w_persp = npz["train_w_persp"]

    va_patches = npz["val_patches"]
    va_bounds = npz["val_bounds"]
    va_boxes = npz["val_boxes"]
    va_kpts = npz["val_kpts"]
    va_is_synth = npz["val_is_synth"]
    va_domain_id = npz["val_domain_id"]
    va_sens_v = npz["val_sens_v"]
    va_w_persp = npz["val_w_persp"]

    X_val, coarse_val_xy = build_val_tensors(va_patches, va_bounds, va_boxes, va_kpts, va_is_synth)
    X_val_t = torch.from_numpy(X_val)
    raw_val_metrics = evaluate_predictions(coarse_val_xy, va_kpts, va_domain_id, va_sens_v, va_w_persp)

    # Also measure v7 teacher on the exact same validation tensors
    teacher = V7TeacherORT(teacher_onnx, num_threads=num_threads) if (kd_v7_weight > 0.0 or kd_v7_real > 0.0) else None
    v7_val_metrics: Optional[Dict[str, Any]] = None
    if teacher is not None:
        t_va_hm = teacher.predict_heatmaps_batch(X_val)
        g_np = (np.arange(HM_SIZE, dtype=np.float32) + 0.5) / float(HM_SIZE)
        t_cx = (t_va_hm * g_np[None, None, :]).sum(axis=(1, 2))
        t_cy = (t_va_hm * g_np[None, :, None]).sum(axis=(1, 2))
        rw_v = (va_bounds[:, 2] - va_bounds[:, 0]).astype(np.float32)
        rh_v = (va_bounds[:, 3] - va_bounds[:, 1]).astype(np.float32)
        t_va_xy = np.stack([va_bounds[:, 0] + t_cx * rw_v, va_bounds[:, 1] + t_cy * rh_v], axis=1)
        v7_val_metrics = evaluate_predictions(t_va_xy, va_kpts, va_domain_id, va_sens_v, va_w_persp)

    # Filter extreme hfd_train bottom-edge labels & rebalance domain pool (3x synth + 1x clean real)
    synth_idx = np.where(tr_is_synth == 1)[0]
    real_idx = np.where(tr_is_synth == 0)[0]
    real_rel_y = (tr_kpts[real_idx, 1] - tr_boxes[real_idx, 1]) / np.maximum(
        tr_boxes[real_idx, 3] - tr_boxes[real_idx, 1], 1.0
    )
    keep_real_mask = (real_rel_y >= real_rel_y_min) & (real_rel_y <= real_rel_y_max)
    clean_real_idx = real_idx[keep_real_mask]
    epoch_pool = np.concatenate([synth_idx] * int(synth_repeat) + [clean_real_idx], axis=0)
    synth_frac = float(len(synth_idx) * int(synth_repeat)) / max(1, len(epoch_pool))

    model = AdditiveFPN_CoordDSNT().to(memory_format=torch.channels_last)
    ema_model = copy.deepcopy(model)
    n_pt_params = int(sum(p.numel() for p in model.parameters()))
    v7_score_str = f"{v7_val_metrics['val_score']:.3f}" if v7_val_metrics is not None else "n/a"
    v7_bias_str = f"{v7_val_metrics['synth_val']['bias_dy_px']:+.3f}" if v7_val_metrics is not None else "n/a"
    print(
        f"[v8b_debias] start: pt_params={n_pt_params:,}, macs={estimate_macs_v8()/1e6:.2f}M | "
        f"epochs={epochs}, bs={batch_size}, lr={lr}, kd_syn={kd_v7_weight}->0(ep{kd_anneal_epochs}), "
        f"kd_real={kd_v7_real}, kl_gt={kl_gt_weight}, lambda_bias={lambda_bias}, wy_floor={wy_floor}, ema_max={ema_max_decay} | "
        f"real_filter=[{real_rel_y_min:.2f},{real_rel_y_max:.2f}] kept={len(clean_real_idx)}/{len(real_idx)} "
        f"(rel_y mean {float(np.mean(real_rel_y)):.4f}->{float(np.mean(real_rel_y[keep_real_mask])):.4f}) | "
        f"pool={len(epoch_pool)} ({synth_frac*100:.1f}% synth / {(1-synth_frac)*100:.1f}% real) | "
        f"raw_val={raw_val_metrics['val_score']:.3f} (bias={raw_val_metrics['synth_val']['bias_dy_px']:+.3f}), "
        f"v7_val={v7_score_str} (bias={v7_bias_str})",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    warmup_ep = 2

    def lr_lambda(ep_idx: int) -> float:
        if ep_idx < warmup_ep:
            return float(ep_idx + 1) / float(warmup_ep)
        prog = float(ep_idx - warmup_ep) / float(max(1, epochs - warmup_ep))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    g32 = torch.arange(HM_SIZE, dtype=torch.float32) + 0.5
    yy32, xx32 = torch.meshgrid(g32, g32, indexing="ij")
    xx32 = xx32.view(1, HM_SIZE, HM_SIZE)
    yy32 = yy32.view(1, HM_SIZE, HM_SIZE)
    gx_buf = (g32 / float(HM_SIZE)).view(1, 1, HM_SIZE)
    gy_buf = (g32 / float(HM_SIZE)).view(1, HM_SIZE, 1)
    sigma_tgt = 1.25

    best_sel_score = float("inf")
    best_val_score = float("inf")
    best_epoch = -1
    best_source = "raw"
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_val_metrics: Optional[Dict[str, Any]] = None
    history: List[Dict[str, Any]] = []

    t_start = time.perf_counter()
    step = 0
    for ep in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        rng = np.random.default_rng(SEED + ep * 1009)
        perm = rng.permutation(epoch_pool)
        cur_kd = _kd_weight_for_epoch(ep, kd_v7_weight, kd_anneal_epochs)

        model.train()
        loss_sum = 0.0
        kd_sum = 0.0
        bias_loss_sum = 0.0
        mean_dy_abs_sum = 0.0
        n_batches = 0

        for s in range(0, len(perm), batch_size):
            b_idx = perm[s : s + batch_size]
            xb_np, gt_np, wp_np, val_np, syn_np = build_train_batch_debiased(
                b_idx, tr_patches, tr_pbounds, tr_wh, tr_boxes, tr_kpts, tr_is_synth, tr_w_persp, rng
            )

            xb = torch.from_numpy(xb_np).to(memory_format=torch.channels_last)
            gt = torch.from_numpy(gt_np)
            wp = torch.from_numpy(wp_np)
            vm = torch.from_numpy(val_np)
            is_synth_t = torch.from_numpy(syn_np)
            v_denom = vm.sum().clamp_min(1.0)

            logits = model.forward_logits(xb)
            b = logits.shape[0]
            log_p = F.log_softmax(logits.reshape(b, HM_SIZE * HM_SIZE), dim=1)
            p = log_p.exp().reshape(b, HM_SIZE, HM_SIZE)
            cx = (p * gx_buf).sum(dim=(1, 2))
            cy = (p * gy_buf).sum(dim=(1, 2))

            sl1_x = F.smooth_l1_loss(cx, gt[:, 0], beta=0.015, reduction="none")
            sl1_y = F.smooth_l1_loss(cy, gt[:, 1], beta=0.015, reduction="none")

            # Floor-safe vertical perspective weighting
            wp_mean = (wp * vm).sum() / v_denom
            wy = (wp / wp_mean.clamp_min(1e-6)).clamp_min(wy_floor)

            # GT Gaussian KL: KL(P_s || P_gt)
            tx = (gt[:, 0] * float(HM_SIZE)).view(b, 1, 1)
            ty = (gt[:, 1] * float(HM_SIZE)).view(b, 1, 1)
            ptgt = torch.exp(-0.5 * ((xx32 - tx) ** 2 + (yy32 - ty) ** 2) / (sigma_tgt * sigma_tgt))
            ptgt = ptgt / ptgt.sum(dim=(1, 2), keepdim=True).clamp_min(1e-12)
            kl_gt = (p.reshape(b, -1) * (log_p - torch.log(ptgt.reshape(b, -1).clamp_min(1e-12)))).sum(dim=1)

            loss_vec = sl1_x + wy * sl1_y + kl_gt_weight * kl_gt

            # Self-distillation from v7_dsnt_pw_refiner:
            # - synthetic samples: annealed cur_kd -> 0 over ep 1..kd_anneal_epochs
            # - real samples (is_synth == 0): constant kd_v7_real across all epochs
            if teacher is not None and (cur_kd > 0.0 or kd_v7_real > 0.0):
                if cur_kd > 0.0:
                    pt_hm_np = teacher.predict_heatmaps_batch(xb_np)
                    pt_hm = torch.from_numpy(pt_hm_np)
                    pt_flat = pt_hm.reshape(b, -1).clamp_min(1e-7)
                    pt_flat = pt_flat / pt_flat.sum(dim=1, keepdim=True)
                    kl_kd = (p.reshape(b, -1) * (log_p - torch.log(pt_flat))).sum(dim=1).clamp_min(0.0)
                    kd_w_vec = cur_kd * is_synth_t + kd_v7_real * (1.0 - is_synth_t)
                    loss_vec = loss_vec + kd_w_vec * kl_kd
                    kd_sum += float(kl_kd.mean().item())
                else:
                    real_pos = np.where(syn_np < 0.5)[0]
                    if len(real_pos) > 0:
                        pt_hm_np = teacher.predict_heatmaps_batch(xb_np[real_pos])
                        pt_hm = torch.from_numpy(pt_hm_np)
                        pt_flat = pt_hm.reshape(len(real_pos), -1).clamp_min(1e-7)
                        pt_flat = pt_flat / pt_flat.sum(dim=1, keepdim=True)
                        rp_t = torch.from_numpy(real_pos)
                        p_r = p.index_select(0, rp_t).reshape(len(real_pos), -1)
                        log_p_r = log_p.index_select(0, rp_t)
                        kl_kd_r = (p_r * (log_p_r - torch.log(pt_flat))).sum(dim=1).clamp_min(0.0)
                        kd_term = torch.zeros_like(loss_vec)
                        kd_term.index_add_(0, rp_t, kd_v7_real * kl_kd_r)
                        loss_vec = loss_vec + kd_term
                        kd_sum += float(kl_kd_r.mean().item())

            # Explicit synthetic batch signed mean-dy penalty
            sm = is_synth_t * vm
            mean_dy = ((cy - gt[:, 1]) * sm).sum() / sm.sum().clamp_min(1.0)
            loss_bias = lambda_bias * (mean_dy ** 2)

            loss = (loss_vec * vm).sum() / v_denom + loss_bias

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            step += 1
            ema_decay = min(ema_max_decay, (1.0 + step) / (10.0 + step))
            update_ema(ema_model, model, ema_decay)

            loss_sum += float(loss.item())
            bias_loss_sum += float(loss_bias.item())
            mean_dy_abs_sum += float(abs(mean_dy.item()))
            n_batches += 1

        scheduler.step()
        pred_raw, pk_raw = predict_val(model, X_val_t, va_bounds)
        pred_ema, pk_ema = predict_val(ema_model, X_val_t, va_bounds)
        vm_raw = evaluate_predictions(pred_raw, va_kpts, va_domain_id, va_sens_v, va_w_persp)
        vm_ema = evaluate_predictions(pred_ema, va_kpts, va_domain_id, va_sens_v, va_w_persp)

        sel_raw = float(vm_raw["val_score"] + sel_bias_weight * abs(vm_raw["synth_val"]["bias_dy_px"]))
        sel_ema = float(vm_ema["val_score"] + sel_bias_weight * abs(vm_ema["synth_val"]["bias_dy_px"]))

        if sel_ema <= sel_raw:
            cur_vm, cur_pk, cur_src, cur_m, cur_sel = vm_ema, pk_ema, "ema", ema_model, sel_ema
        else:
            cur_vm, cur_pk, cur_src, cur_m, cur_sel = vm_raw, pk_raw, "raw", model, sel_raw

        cur_score = float(cur_vm["val_score"])
        cur_syn_bias = float(cur_vm["synth_val"]["bias_dy_px"])
        improved = cur_sel < best_sel_score
        if improved:
            best_sel_score = cur_sel
            best_val_score = cur_score
            best_epoch = ep
            best_source = cur_src
            best_state = {k: v.detach().cpu().clone() for k, v in cur_m.state_dict().items()}
            best_val_metrics = cur_vm

        ep_dt = time.perf_counter() - ep_t0
        history.append({
            "epoch": ep,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "cur_kd_weight": float(cur_kd),
            "train_loss": float(loss_sum / max(1, n_batches)),
            "bias_loss": float(bias_loss_sum / max(1, n_batches)),
            "kd_kl": float(kd_sum / max(1, n_batches)),
            "val_score": cur_score,
            "sel_score": cur_sel,
            "synth_bias_dy_px": cur_syn_bias,
            "source": cur_src,
            "synth_pw_dy_px": cur_vm["synth_val"]["pw_mae_dy_px"],
            "synth_l2_px": cur_vm["synth_val"]["l2_mean_px"],
            "hfd_med_l2_px": cur_vm["hfd_val"]["l2_median_px"],
            "mean_peak_prob": cur_pk,
            "sec": float(ep_dt),
        })
        print(
            f"[v8b_debias] ep {ep:02d}/{epochs} ({ep_dt:4.1f}s) kd_w={cur_kd:.4f} "
            f"loss={loss_sum/max(1,n_batches):.4f} kd={kd_sum/max(1,n_batches):.3f} | "
            f"{cur_src} sel={cur_sel:.3f} val={cur_score:.3f} syn_bias={cur_syn_bias:+.3f} "
            f"(syn_pw_dy={cur_vm['synth_val']['pw_mae_dy_px']:.2f}, syn_l2={cur_vm['synth_val']['l2_mean_px']:.2f}, "
            f"hfd_med={cur_vm['hfd_val']['l2_median_px']:.2f}, v3_l2={cur_vm['v3_val']['l2_mean_px']:.2f}, "
            f"ml_l2={cur_vm['ml_val']['l2_mean_px']:.2f}) pk={cur_pk:.3f}"
            + (" *BEST*" if improved else ""),
            flush=True,
        )

    total_sec = time.perf_counter() - t_start
    assert best_state is not None and best_val_metrics is not None
    onnx_info = export_and_verify_onnx(best_state, out_onnx, X_val, ort_threads=2)
    return {
        "architecture": "AdditiveFPN_CoordDSNT",
        "recipe": "v8b_debias_5part_leak_free" if kd_v7_real == 0.0 else "v8b_debias_5part_kdreal_leak_free",
        "pytorch_params": n_pt_params,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "kd_v7_weight_init": kd_v7_weight,
        "kd_v7_real": kd_v7_real,
        "kd_anneal_epochs": kd_anneal_epochs,
        "kl_gt_weight": kl_gt_weight,
        "lambda_bias": lambda_bias,
        "wy_floor": wy_floor,
        "sel_bias_weight": sel_bias_weight,
        "ema_max_decay": ema_max_decay,
        "real_filter": {
            "rel_y_min": real_rel_y_min,
            "rel_y_max": real_rel_y_max,
            "kept": int(len(clean_real_idx)),
            "total": int(len(real_idx)),
            "rel_y_mean_before": round(float(np.mean(real_rel_y)), 4),
            "rel_y_mean_after": round(float(np.mean(real_rel_y[keep_real_mask])), 4),
        },
        "pool": {
            "synth_repeat": int(synth_repeat),
            "synth_count": int(len(synth_idx) * int(synth_repeat)),
            "real_count": int(len(clean_real_idx)),
            "total": int(len(epoch_pool)),
            "synth_pct": round(100.0 * synth_frac, 1),
        },
        "train_time_sec": round(total_sec, 1),
        "best_epoch": best_epoch,
        "best_source": best_source,
        "best_sel_score": float(best_sel_score),
        "best_val_score": float(best_val_score),
        "best_synth_bias_dy_px": float(best_val_metrics["synth_val"]["bias_dy_px"]),
        "raw_val_score": float(raw_val_metrics["val_score"]),
        "v7_teacher_val_score": float(v7_val_metrics["val_score"]) if v7_val_metrics is not None else None,
        "best_val_metrics": best_val_metrics,
        "v7_teacher_val_metrics": v7_val_metrics,
        "onnx": onnx_info,
        "history": history,
    }


# ---------------------------------------------------------------------------
# Post-export held-out test evaluation (v3/test N=91, XR-6 N=231, Gold-93 N=87)
# ---------------------------------------------------------------------------

def _compute_sens_v(K: np.ndarray, n_cam: np.ndarray, height_m: float, z_elev_m: float, u: float, v: float) -> float:
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    n = np.asarray(n_cam, dtype=np.float64)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    h_eff = max(0.25, float(height_m) - float(z_elev_m))
    r = np.array([(float(u) - cx) / fx, (float(v) - cy) / fy, 1.0], dtype=np.float64)
    denom = min(-0.02, float(n @ r))
    return float(abs((h_eff / (denom * denom)) * (n[1] / fy)))


def _load_v3_test() -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray]]:
    frozen = json.loads(FROZEN_W1_JSON.read_text(encoding="utf-8"))
    det_items: List[Dict[str, Any]] = []
    imgs: Dict[str, np.ndarray] = {}
    for s in frozen["samples"]:
        if not (bool(s.get("detected")) and s.get("prediction") is not None):
            continue
        sid = str(s["sample_id"])
        im_path = V3_ROOT / str(s["image_path"]).replace("\\", "/")
        im = cv2.imread(str(im_path), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(f"Cannot read v3/test image: {im_path}")
        imgs[sid] = im
        cam = s["camera"]
        K = np.asarray(cam["K"], dtype=np.float64)
        n_cam = np.asarray(cam["n_cam"], dtype=np.float64)
        height_m = float(cam["height_m"])
        z_gt = float(s["z_elev_gt_m"])
        gt_px = [float(s["gt_2d_px"][0]), float(s["gt_2d_px"][1])]
        pred = s["prediction"]
        sens_v = _compute_sens_v(K, n_cam, height_m, z_gt, gt_px[0], gt_px[1])
        det_items.append({
            "sample_id": sid,
            "gt_px": gt_px,
            "kx": float(pred["kx"]),
            "ky": float(pred["ky"]),
            "box_xyxy": [float(v) for v in pred["box_xyxy"]],
            "sens_v": sens_v,
            "w_persp": float(np.clip(sens_v / 0.08, 0.5, 4.0)),
        })
    return det_items, imgs


def _load_xr6_test() -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray]]:
    rows = [
        json.loads(ln)
        for ln in (ML_ROOT / "test_cross_room.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    det_cache = json.loads(CACHE_V6_ML.read_text(encoding="utf-8"))
    det_items: List[Dict[str, Any]] = []
    imgs: Dict[str, np.ndarray] = {}
    for r in rows:
        if not r.get("fire_visible", True):
            continue
        sid = str(r["sample_id"])
        ds = det_cache.get(sid, [])
        if not ds:
            continue
        im_path = ML_ROOT / str(r["image_path"]).replace("\\", "/")
        im = cv2.imread(str(im_path), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(f"Cannot read XR-6 image: {im_path}")
        imgs[sid] = im
        cam = r["camera"]
        K = np.asarray(cam["K"], dtype=np.float64)
        R = np.asarray(cam["R_world_to_camera"], dtype=np.float64)
        C = np.asarray(cam["camera_position"], dtype=np.float64)
        n_cam = R[:, 2] / max(float(np.linalg.norm(R[:, 2])), 1e-12)
        height_m = float(C[2])
        gt_w = np.asarray(r["fire_xyz_world"], dtype=np.float64)
        is_elev = str(r.get("fire_surface", "floor")) != "floor"
        z_gt = float(gt_w[2]) if is_elev else 0.0
        gt_px = [float(r["p_fire_pixel"][0]), float(r["p_fire_pixel"][1])]
        sens_v = _compute_sens_v(K, n_cam, height_m, z_gt, gt_px[0], gt_px[1])
        d0 = ds[0]
        det_items.append({
            "sample_id": sid,
            "gt_px": gt_px,
            "kx": float(d0["kx"]),
            "ky": float(d0["ky"]),
            "box_xyxy": [float(v) for v in d0["box_xyxy"]],
            "sens_v": sens_v,
            "w_persp": float(np.clip(sens_v / 0.08, 0.5, 4.0)),
        })
    return det_items, imgs


def _load_gold93_test() -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray]]:
    from cctv_4layer_pipeline import CameraCalibrationProfile, FireCCTV4LayerPipeline

    frozen = json.loads(FROZEN_W1_JSON.read_text(encoding="utf-8"))
    g_samples = frozen["summary_2d_gold93"]["samples"]
    gold_raw = json.loads(GOLD_JSON.read_text(encoding="utf-8"))
    gold_recs = gold_raw["records"] if isinstance(gold_raw, dict) else gold_raw
    path_by_fn = {str(r["filename"]): str(r.get("image_path", "")) for r in gold_recs}
    fp32_cache = json.loads(CACHE_V6_GOLD.read_text(encoding="utf-8")) if CACHE_V6_GOLD.exists() else {}

    pipe = None
    if SOUP_A50_ONNX.exists():
        cam_d = CameraCalibrationProfile.from_fov(640, 640, 65.0, 2.8, 20.0)
        pipe = FireCCTV4LayerPipeline(SOUP_A50_ONNX, cam_d, lifting_weights=None, imgsz=768, conf_thr=0.25, num_threads=2)

    det_items: List[Dict[str, Any]] = []
    imgs: Dict[str, np.ndarray] = {}
    for s in g_samples:
        if not s.get("detected"):
            continue
        fn = str(s["filename"])
        p = Path(path_by_fn.get(fn, ""))
        if not p.is_file():
            p = GOLD_IMG_DIR_RUN4 / fn
        if not p.is_file():
            p = GOLD_IMG_DIR_HFD / fn
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(f"Cannot read Gold-93 image: {fn} (tried {p})")
        imgs[fn] = im
        fx_k, fy_k = float(s["kx"]), float(s["ky"])
        gt_px = [float(s["gt_2d_px"][0]), float(s["gt_2d_px"][1])]

        box = None
        if pipe is not None:
            dets = pipe.detect_layer1(im, conf_thr=0.25)
            if dets:
                best = min(dets, key=lambda d: math.hypot(d.kx - fx_k, d.ky - fy_k))
                if math.hypot(best.kx - fx_k, best.ky - fy_k) <= 25.0:
                    box = [float(v) for v in best.box_xyxy]
        if box is None:
            fc = fp32_cache.get(fn)
            if fc and fc.get("box_xyxy") is not None:
                box = [float(v) for v in fc["box_xyxy"]]
            else:
                raise RuntimeError(f"Could not recover bbox for Gold-93 {fn}")

        det_items.append({
            "sample_id": fn,
            "gt_px": gt_px,
            "kx": fx_k,
            "ky": fy_k,
            "box_xyxy": box,
            "sens_v": None,
            "w_persp": None,
        })
    return det_items, imgs


def _eval_domain_2d(
    items: Sequence[Dict[str, Any]],
    imgs: Dict[str, np.ndarray],
    est: Optional[DSNTUncertaintyEstimator],
    blend: float = 1.0,
) -> Dict[str, Any]:
    if est is not None:
        est.refine_blend = float(blend)
    dxs, dys, l2s, sens_vs, w_ps = [], [], [], [], []
    applied = 0
    for it in items:
        kx0, ky0 = it["kx"], it["ky"]
        gx, gy = it["gt_px"]
        if est is None:
            px, py = kx0, ky0
        else:
            res = est.estimate(imgs[it["sample_id"]], it["box_xyxy"], kx0, ky0)
            if res is not None:
                px, py = res.refined_xy
                if res.refinement_applied:
                    applied += 1
            else:
                px, py = kx0, ky0
        dx, dy = px - gx, py - gy
        dxs.append(dx)
        dys.append(dy)
        l2s.append(math.hypot(dx, dy))
        if it["sens_v"] is not None:
            sens_vs.append(float(it["sens_v"]))
            w_ps.append(float(it["w_persp"]))

    dxs_a = np.asarray(dxs, dtype=np.float64)
    dys_a = np.asarray(dys, dtype=np.float64)
    l2s_a = np.asarray(l2s, dtype=np.float64)
    out: Dict[str, Any] = {
        "n": len(items),
        "dx_mae_px": round(float(np.mean(np.abs(dxs_a))), 3),
        "dy_mae_px": round(float(np.mean(np.abs(dys_a))), 3),
        "dy_bias_px": round(float(np.mean(dys_a)), 3),
        "l2_mean_px": round(float(np.mean(l2s_a)), 3),
        "l2_median_px": round(float(np.median(l2s_a)), 3),
        "l2_p95_px": round(float(np.percentile(l2s_a, 95)), 3),
        "applied_pct": round(100.0 * applied / max(1, len(items)), 1),
    }
    if sens_vs:
        sv = np.asarray(sens_vs, dtype=np.float64)
        wp = np.asarray(w_ps, dtype=np.float64)
        out["pw_dy_m"] = round(float(np.mean(sv * np.abs(dys_a))), 4)
        out["pw_dy_px"] = round(float(np.sum(wp * np.abs(dys_a)) / max(float(np.sum(wp)), 1e-8)), 3)
    return out


def run_heldout_benchmark(v7_onnx: Path, v8_onnx: Path, ort_threads: int = 2) -> Dict[str, Any]:
    print("\n[eval] Loading held-out test sets (v3/test N=91, XR-6 N=231, Gold-93 N=87)...", flush=True)
    v3_items, v3_imgs = _load_v3_test()
    xr6_items, xr6_imgs = _load_xr6_test()
    g93_items, g93_imgs = _load_gold93_test()
    print(f"[eval] Loaded: v3/test={len(v3_items)}, XR-6={len(xr6_items)}, Gold-93={len(g93_items)}", flush=True)

    est_v7 = DSNTUncertaintyEstimator(
        v7_onnx, pad_ratio=0.30, refine_blend=1.0,
        min_peak_for_refine=0.03, max_shift_for_refine_px=35.0, clamp_to_box=False, num_threads=ort_threads
    )
    est_v8 = DSNTUncertaintyEstimator(
        v8_onnx, pad_ratio=0.30, refine_blend=1.0,
        min_peak_for_refine=0.03, max_shift_for_refine_px=35.0, clamp_to_box=False, num_threads=ort_threads
    )

    domains = {"v3_test": (v3_items, v3_imgs), "xr6": (xr6_items, xr6_imgs), "gold93": (g93_items, g93_imgs)}
    eval_2d: Dict[str, Any] = {}
    for dname, (items, imgs) in domains.items():
        eval_2d[dname] = {
            "raw": _eval_domain_2d(items, imgs, None),
            "v7_pw_b075": _eval_domain_2d(items, imgs, est_v7, blend=0.75),
            "v7_pw_b100": _eval_domain_2d(items, imgs, est_v7, blend=1.00),
            "v8_compact_b075": _eval_domain_2d(items, imgs, est_v8, blend=0.75),
            "v8_compact_b100": _eval_domain_2d(items, imgs, est_v8, blend=1.00),
        }

    lat_v7 = benchmark_ort_latency(v7_onnx, num_threads=ort_threads)
    lat_v8 = benchmark_ort_latency(v8_onnx, num_threads=ort_threads)
    p_v7 = count_onnx_params(v7_onnx)
    p_v8 = count_onnx_params(v8_onnx)

    return {
        "eval_2d": eval_2d,
        "models": {
            "v7_dsnt_pw": {
                "path": str(v7_onnx),
                "size_bytes": int(v7_onnx.stat().st_size),
                "size_kb": round(v7_onnx.stat().st_size / 1024.0, 2),
                "onnx_params": p_v7,
                "latency": lat_v7,
            },
            "v8_dsnt_compact": {
                "path": str(v8_onnx),
                "size_bytes": int(v8_onnx.stat().st_size),
                "size_kb": round(v8_onnx.stat().st_size / 1024.0, 2),
                "onnx_params": p_v8,
                "macs": estimate_macs_v8(),
                "latency": lat_v8,
            },
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["prepare-cache", "train", "eval", "all"], default="all")
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--teacher-onnx", type=Path, default=TEACHER_V7_ONNX)
    ap.add_argument("--out-onnx", type=Path, default=DEFAULT_V8_ONNX)
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--kd-weight", type=float, default=0.05)
    ap.add_argument("--kd-real", type=float, default=0.0)
    ap.add_argument("--kd-anneal-epochs", type=int, default=8)
    ap.add_argument("--kl-weight", type=float, default=0.05)
    ap.add_argument("--lambda-bias", type=float, default=1.5)
    ap.add_argument("--wy-floor", type=float, default=0.75)
    ap.add_argument("--sel-bias-weight", type=float, default=0.25)
    ap.add_argument("--ema-max-decay", type=float, default=0.985)
    ap.add_argument("--real-rel-y-min", type=float, default=0.70)
    ap.add_argument("--real-rel-y-max", type=float, default=1.02)
    ap.add_argument("--synth-repeat", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--keep-cache", action="store_true")
    args = ap.parse_args()

    print("=" * 84)
    print("  DSNT v8b DEBIASED COMPACT (`AdditiveFPN_CoordDSNT`, ~13.3K params, ~3.6 MMACs)")
    print("=" * 84)

    report: Dict[str, Any] = {}
    if args.mode in ("prepare-cache", "all"):
        if not args.cache.exists():
            prepare_cache(args.cache)
        else:
            print(f"[cache] Reusing existing cache {args.cache}", flush=True)

    if args.mode in ("train", "all"):
        train_res = train_v8_compact(
            cache_path=args.cache,
            teacher_onnx=args.teacher_onnx,
            out_onnx=args.out_onnx,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            kl_gt_weight=args.kl_weight,
            kd_v7_weight=args.kd_weight,
            kd_v7_real=args.kd_real,
            kd_anneal_epochs=args.kd_anneal_epochs,
            lambda_bias=args.lambda_bias,
            wy_floor=args.wy_floor,
            sel_bias_weight=args.sel_bias_weight,
            ema_max_decay=args.ema_max_decay,
            real_rel_y_min=args.real_rel_y_min,
            real_rel_y_max=args.real_rel_y_max,
            synth_repeat=args.synth_repeat,
            num_threads=args.threads,
        )
        report["training"] = {k: v for k, v in train_res.items() if k != "history"}

    if args.mode in ("eval", "all"):
        bench = run_heldout_benchmark(args.teacher_onnx, args.out_onnx, ort_threads=2)
        report["benchmark"] = bench

        m7 = bench["models"]["v7_dsnt_pw"]
        m8 = bench["models"]["v8_dsnt_compact"]
        p7 = m7["onnx_params"]["total_initializers"]
        p8_tot = m8["onnx_params"]["total_initializers"]
        p8_lrn = m8["onnx_params"]["learnable_fp32_params"]
        print("\n" + "=" * 84)
        print("  DSNT v8 COMPACT vs v7 BENCHMARK SUMMARY")
        print("=" * 84)
        print(
            f"  Params (ONNX): {p7:,} -> {p8_lrn:,} learnable ({p8_tot:,} total init) "
            f"[{p7/max(1,p8_lrn):.2f}x reduction]"
        )
        print(f"  Size         : {m7['size_kb']:.2f} KB -> {m8['size_kb']:.2f} KB")
        print(
            f"  CPU Latency  : {m7['latency']['latency_median_ms']:.3f} ms -> "
            f"{m8['latency']['latency_median_ms']:.3f} ms/det "
            f"({m7['latency']['latency_median_ms']/max(1e-6,m8['latency']['latency_median_ms']):.2f}x faster, 2 threads)"
        )
        for dname in ("v3_test", "xr6", "gold93"):
            r0 = bench["eval_2d"][dname]["raw"]
            r7 = bench["eval_2d"][dname]["v7_pw_b100"]
            r8 = bench["eval_2d"][dname]["v8_compact_b100"]
            pw_str = (
                f" | pw_dy_px: {r7['pw_dy_px']:.3f}->{r8['pw_dy_px']:.3f} (pw_m: {r7['pw_dy_m']:.4f}->{r8['pw_dy_m']:.4f})"
                if "pw_dy_px" in r7 else ""
            )
            print(
                f"  [{dname:7s} N={r7['n']:3d}] L2: raw={r0['l2_mean_px']:.3f} | "
                f"v7={r7['l2_mean_px']:.3f} -> v8={r8['l2_mean_px']:.3f} "
                f"(d={r8['l2_mean_px']-r7['l2_mean_px']:+.3f}) | "
                f"dy_bias: v7={r7['dy_bias_px']:+.3f} -> v8={r8['dy_bias_px']:+.3f} | "
                f"|dy|: v7={r7['dy_mae_px']:.3f} -> v8={r8['dy_mae_px']:.3f}{pw_str}"
            )

    if report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n[report] Saved {args.report}", flush=True)

    if args.mode == "all" and not args.keep_cache and args.cache.exists():
        args.cache.unlink()
        print(f"[cleanup] Removed temporary cache {args.cache}", flush=True)


if __name__ == "__main__":
    main()

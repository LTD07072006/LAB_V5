"""
Train & Export Compact 5-Channel Depthwise-Separable DSNT Sub-Pixel Refiners
============================================================================
Trains two matched models (identical architecture, seed=42, data splits, augmentations):
  1. `iso` (Isotropic loss ablation):
       experiments/cv_book_2d/output/v7_dsnt_iso_refiner.onnx
  2. `pw` (Perspective-Weighted loss, weighting vertical SmoothL1 by |dZ/dv|):
       models/Depth3D_Localizer/weights/v7_dsnt_pw_refiner.onnx

Strict leak-free splits:
  - Train: synthetic_fire_3d_v3/train (344 vis),
           synthetic_fire_3d_multilayout/train excl. layout_id in {2,8,14,20} (790 vis),
           datasets/home-fire-dataset/train primary boxes (2763 pos).
  - Val:   synthetic_fire_3d_v3/val (88 vis),
           synthetic_fire_3d_multilayout/train layout_id in {2,8,14,20} (152 vis),
           datasets/home-fire-dataset/val primary boxes (894 pos).
  - NEVER reads v3/test.jsonl, test_cross_room.jsonl, home-fire-dataset/test, or Gold-93.

Exact 5-ch input convention [1, 5, 64, 64] float32 matches
`models/Depth3D_Localizer/dsnt_uncertainty.py:build_dsnt_input_tensor`.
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
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
DEPTH3D_DIR = REPO_ROOT / "models" / "Depth3D_Localizer"
if str(DEPTH3D_DIR) not in sys.path:
    sys.path.insert(0, str(DEPTH3D_DIR))

from dsnt_uncertainty import DSNTUncertaintyEstimator, build_dsnt_input_tensor

V3_ROOT = Path(r"D:\LAB\SAM_Experiment\working\synthetic_fire_3d_v3")
ML_ROOT = Path(r"D:\LAB\SAM_Experiment\working\synthetic_fire_3d_multilayout")
HFD_ROOT = REPO_ROOT / "datasets" / "home-fire-dataset"

ML_VAL_LAYOUTS = {2, 8, 14, 20}
CROP_SIZE = 64
PATCH_SIZE = 128
HM_SIZE = 32
VAL_PAD = 0.30
SEED = 42
VAL_JITTER_SEED = 12345

OUT_DIR = REPO_ROOT / "experiments" / "cv_book_2d" / "output"
WEIGHTS_DIR = REPO_ROOT / "models" / "Depth3D_Localizer" / "weights"
DEFAULT_CACHE = OUT_DIR / "_v7_dsnt_cache.npz"
DEFAULT_ISO_ONNX = OUT_DIR / "v7_dsnt_iso_refiner.onnx"
DEFAULT_PW_ONNX = WEIGHTS_DIR / "v7_dsnt_pw_refiner.onnx"
DEFAULT_REPORT = OUT_DIR / "v7_dsnt_training_report.json"

DOMAIN_NAMES = {0: "v3", 1: "ml", 2: "hfd"}


def _assert_no_leak_path(p: Path) -> None:
    low = str(p).lower().replace("\\", "/")
    forbidden = ("test.jsonl", "test_cross_room", "/test/", "gold_93", "gold-93", "gold_100")
    for tok in forbidden:
        if tok in low:
            raise RuntimeError(f"Leak guard triggered: refusing to read forbidden path {p}")


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_sens_v_and_weight(rec: Dict[str, Any]) -> Tuple[float, float]:
    cam = rec["camera"]
    K = np.asarray(cam["K"], dtype=np.float64)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    R = np.asarray(cam["R_world_to_camera"], dtype=np.float64)
    n_cam = R[:, 2]
    n_norm = float(np.linalg.norm(n_cam))
    if n_norm > 1e-12:
        n_cam = n_cam / n_norm
    C_w = np.asarray(cam["camera_position"], dtype=np.float64)
    z_elev = float(rec["fire_xyz_world"][2])
    h_eff = max(0.25, float(C_w[2]) - z_elev)
    u, v = float(rec["p_fire_pixel"][0]), float(rec["p_fire_pixel"][1])
    r = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=np.float64)
    denom = min(-0.02, float(n_cam @ r))
    sens_v = abs((h_eff / (denom ** 2)) * (float(n_cam[1]) / fy))
    w_persp = float(np.clip(sens_v / 0.08, 0.5, 4.0))
    return float(sens_v), float(w_persp)


def load_synth_records(jsonl_path: Path, root_dir: Path, domain_id: int) -> List[Dict[str, Any]]:
    _assert_no_leak_path(jsonl_path)
    out: List[Dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if not bool(rec.get("fire_visible", False)):
                continue
            if rec.get("bbox_xyxy") is None or rec.get("p_fire_pixel") is None:
                continue
            img_path = root_dir / rec["image_path"]
            _assert_no_leak_path(img_path)
            sens_v, w_persp = compute_sens_v_and_weight(rec)
            out.append({
                "img_path": str(img_path),
                "box_xyxy": [float(v) for v in rec["bbox_xyxy"]],
                "kpt_xy": [float(v) for v in rec["p_fire_pixel"]],
                "is_synth": 1,
                "domain_id": domain_id,
                "layout_id": int(rec.get("layout_id", -1)),
                "sens_v": sens_v,
                "w_persp": w_persp,
                "sample_id": str(rec.get("sample_id", "")),
            })
    return out


def load_hfd_records(split: str) -> List[Dict[str, Any]]:
    if split not in ("train", "val"):
        raise ValueError(f"Forbidden HFD split: {split}")
    img_dir = HFD_ROOT / split / "images"
    lbl_dir = HFD_ROOT / "labels_primary_box" / split
    _assert_no_leak_path(img_dir)
    _assert_no_leak_path(lbl_dir)
    out: List[Dict[str, Any]] = []
    for lbl_path in sorted(lbl_dir.glob("*.txt")):
        txt = lbl_path.read_text(encoding="utf-8").strip()
        if not txt:
            continue
        best_line = None
        best_area = -1.0
        for raw_line in txt.splitlines():
            parts = raw_line.strip().split()
            if len(parts) < 7:
                continue
            cls_id = int(float(parts[0]))
            if cls_id != 0:
                continue
            cx, cy, w, h, kx, ky = [float(x) for x in parts[1:7]]
            area = w * h
            if area > best_area:
                best_area = area
                best_line = (cx, cy, w, h, kx, ky)
        if best_line is None:
            continue
        img_path = img_dir / f"{lbl_path.stem}.jpg"
        if not img_path.exists():
            alt = img_dir / f"{lbl_path.stem}.png"
            if alt.exists():
                img_path = alt
            else:
                raise FileNotFoundError(f"Missing HFD image for {lbl_path}")
        _assert_no_leak_path(img_path)
        out.append({
            "img_path": str(img_path),
            "norm_box_kpt": best_line,
            "is_synth": 0,
            "domain_id": 2,
            "layout_id": -1,
            "sens_v": 0.0,
            "w_persp": 1.0,
            "sample_id": lbl_path.stem,
        })
    return out


def _pack_split(records: List[Dict[str, Any]], is_train: bool, label: str) -> Dict[str, np.ndarray]:
    t0 = time.perf_counter()
    n = len(records)
    size = PATCH_SIZE if is_train else CROP_SIZE
    patches = np.empty((n, size, size, 3), dtype=np.uint8)
    bounds_arr = np.empty((n, 4), dtype=np.int32)
    img_wh = np.empty((n, 2), dtype=np.int32)
    boxes = np.empty((n, 4), dtype=np.float32)
    kpts = np.empty((n, 2), dtype=np.float32)
    is_synth = np.empty((n,), dtype=np.uint8)
    domain_id = np.empty((n,), dtype=np.uint8)
    sens_v = np.empty((n,), dtype=np.float32)
    w_persp = np.empty((n,), dtype=np.float32)

    kept = 0
    ooc_count = 0
    for rec in records:
        img_bgr = cv2.imread(rec["img_path"], cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(f"Failed to read {rec['img_path']}")
        H, W = img_bgr.shape[:2]
        if "norm_box_kpt" in rec:
            cx, cy, w, h, kx_n, ky_n = rec["norm_box_kpt"]
            box = [
                (cx - 0.5 * w) * W,
                (cy - 0.5 * h) * H,
                (cx + 0.5 * w) * W,
                (cy + 0.5 * h) * H,
            ]
            kpt = [kx_n * W, ky_n * H]
        else:
            box = rec["box_xyxy"]
            kpt = rec["kpt_xy"]

        x1, y1, x2, y2 = box
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        bcx, bcy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

        if is_train:
            pside = max(2.5 * max(bw, bh), 112.0)
            left = max(0, int(round(bcx - 0.5 * pside)))
            top = max(0, int(round(bcy - 0.5 * pside)))
            right = min(W, int(round(bcx + 0.5 * pside)))
            bottom = min(H, int(round(bcy + 0.5 * pside)))
            if right <= left + 4 or bottom <= top + 4:
                continue
        else:
            b = DSNTUncertaintyEstimator.roi_bounds(W, H, (x1, y1, x2, y2), pad=VAL_PAD)
            if b is None:
                continue
            left, top, right, bottom = b

        crop_bgr = cv2.resize(img_bgr[top:bottom, left:right], (size, size), interpolation=cv2.INTER_LINEAR)
        patches[kept] = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        bounds_arr[kept] = (left, top, right, bottom)
        img_wh[kept] = (W, H)
        boxes[kept] = (x1, y1, x2, y2)
        kpts[kept] = (kpt[0], kpt[1])
        is_synth[kept] = rec["is_synth"]
        domain_id[kept] = rec["domain_id"]
        sens_v[kept] = rec["sens_v"]
        w_persp[kept] = rec["w_persp"]

        # Check out-of-crop relative to pad=0.30 ROI
        rb = DSNTUncertaintyEstimator.roi_bounds(W, H, (x1, y1, x2, y2), pad=VAL_PAD)
        if rb is not None:
            rl, rt, rr, rbt = rb
            if not (rl <= kpt[0] <= rr and rt <= kpt[1] <= rbt):
                ooc_count += 1
        kept += 1

    dt = time.perf_counter() - t0
    print(f"[cache] {label}: kept {kept}/{n} ({size}x{size}), ooc_at_pad030={ooc_count}, {dt:.1f}s", flush=True)
    return {
        f"{label}_patches": patches[:kept],
        f"{label}_bounds": bounds_arr[:kept],
        f"{label}_wh": img_wh[:kept],
        f"{label}_boxes": boxes[:kept],
        f"{label}_kpts": kpts[:kept],
        f"{label}_is_synth": is_synth[:kept],
        f"{label}_domain_id": domain_id[:kept],
        f"{label}_sens_v": sens_v[:kept],
        f"{label}_w_persp": w_persp[:kept],
    }


def prepare_cache(cache_path: Path) -> None:
    print("[cache] Loading leak-free dataset splits...", flush=True)
    v3_tr = load_synth_records(V3_ROOT / "train.jsonl", V3_ROOT, domain_id=0)
    v3_va = load_synth_records(V3_ROOT / "val.jsonl", V3_ROOT, domain_id=0)
    ml_all = load_synth_records(ML_ROOT / "train.jsonl", ML_ROOT, domain_id=1)
    ml_tr = [r for r in ml_all if r["layout_id"] not in ML_VAL_LAYOUTS]
    ml_va = [r for r in ml_all if r["layout_id"] in ML_VAL_LAYOUTS]
    hfd_tr = load_hfd_records("train")
    hfd_va = load_hfd_records("val")

    assert len(v3_tr) == 344, f"Expected 344 v3 train, got {len(v3_tr)}"
    assert len(v3_va) == 88, f"Expected 88 v3 val, got {len(v3_va)}"
    assert len(ml_tr) == 790, f"Expected 790 ml train, got {len(ml_tr)}"
    assert len(ml_va) == 152, f"Expected 152 ml val, got {len(ml_va)}"
    assert len(hfd_tr) == 2763, f"Expected 2763 hfd train, got {len(hfd_tr)}"
    assert len(hfd_va) == 894, f"Expected 894 hfd val, got {len(hfd_va)}"

    # Spot-check our 5-ch builder matches build_dsnt_input_tensor identically
    _verify_tensor_builder_equivalence(v3_va[0])

    train_recs = v3_tr + ml_tr + hfd_tr
    val_recs = v3_va + ml_va + hfd_va

    data: Dict[str, np.ndarray] = {}
    data.update(_pack_split(train_recs, is_train=True, label="train"))
    data.update(_pack_split(val_recs, is_train=False, label="val"))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **data)
    mb = cache_path.stat().st_size / (1024 * 1024)
    print(f"[cache] Saved {cache_path} ({mb:.1f} MB)", flush=True)


# Precomputed 64x64 cell centers
_G64 = np.arange(CROP_SIZE, dtype=np.float32) + 0.5
_XX64, _YY64 = np.meshgrid(_G64, _G64)
_SIGMA_KPT = max(1.5, 0.08 * float(CROP_SIZE))
_INV_2SIG2 = -0.5 / (_SIGMA_KPT * _SIGMA_KPT)


def build_extra_channels_single(
    x1_c: float, y1_c: float, x2_c: float, y2_c: float, kx_c: float, ky_c: float
) -> Tuple[np.ndarray, np.ndarray]:
    if x2_c < x1_c:
        x1_c, x2_c = x2_c, x1_c
    if y2_c < y1_c:
        y1_c, y2_c = y2_c, y1_c
    x1_c = float(np.clip(x1_c, 0.0, float(CROP_SIZE)))
    x2_c = float(np.clip(x2_c, 0.0, float(CROP_SIZE)))
    y1_c = float(np.clip(y1_c, 0.0, float(CROP_SIZE)))
    y2_c = float(np.clip(y2_c, 0.0, float(CROP_SIZE)))

    m_box = ((_XX64 >= x1_c) & (_XX64 <= x2_c) & (_YY64 >= y1_c) & (_YY64 <= y2_c)).astype(np.float32)
    if float(m_box.sum()) < 1.0:
        ix = int(np.clip(math.floor(0.5 * (x1_c + x2_c)), 0, CROP_SIZE - 1))
        iy = int(np.clip(math.floor(0.5 * (y1_c + y2_c)), 0, CROP_SIZE - 1))
        m_box[iy, ix] = 1.0

    kx_c = float(np.clip(kx_c, 0.0, float(CROP_SIZE)))
    ky_c = float(np.clip(ky_c, 0.0, float(CROP_SIZE)))
    g_kpt = np.exp(_INV_2SIG2 * ((_XX64 - kx_c) ** 2 + (_YY64 - ky_c) ** 2)).astype(np.float32)
    return m_box, g_kpt


def _verify_tensor_builder_equivalence(rec: Dict[str, Any]) -> None:
    img_bgr = cv2.imread(rec["img_path"], cv2.IMREAD_COLOR)
    H, W = img_bgr.shape[:2]
    box = rec["box_xyxy"]
    kx, ky = rec["kpt_xy"][0] + 2.3, rec["kpt_xy"][1] + 4.1
    b = DSNTUncertaintyEstimator.roi_bounds(W, H, box, pad=VAL_PAD)
    assert b is not None
    ref = build_dsnt_input_tensor(img_bgr, b, box, kx, ky, crop_size=CROP_SIZE, in_channels=5)
    left, top, right, bottom = b
    rw, rh = max(1.0, float(right - left)), max(1.0, float(bottom - top))
    sx, sy = float(CROP_SIZE) / rw, float(CROP_SIZE) / rh
    crop_bgr = cv2.resize(img_bgr[top:bottom, left:right], (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    m_box, g_kpt = build_extra_channels_single(
        (box[0] - left) * sx, (box[1] - top) * sy,
        (box[2] - left) * sx, (box[3] - top) * sy,
        (kx - left) * sx, (ky - top) * sy,
    )
    ours = np.concatenate([rgb.transpose(2, 0, 1), m_box[None], g_kpt[None]], axis=0)[None]
    diff = float(np.max(np.abs(ref - ours)))
    assert diff < 1e-6, f"Tensor builder mismatch vs build_dsnt_input_tensor: max_diff={diff}"
    print(f"[verify] build_dsnt_input_tensor equivalence PASS (max_diff={diff:.2e})", flush=True)


def sample_coarse_jitter(
    is_synth: bool, bw: float, bh: float, rng: np.random.Generator
) -> Tuple[float, float]:
    if is_synth:
        if rng.random() < 0.80:
            dx = float(rng.normal(0.0, 0.04 * bw))
            dy = float(rng.normal(0.055 * bh, 0.045 * bh))
        else:
            dx = float(rng.normal(0.0, 0.05 * bw))
            dy = float(rng.normal(0.0, 0.05 * bh))
    else:
        if rng.random() < 0.80:
            dx = float(rng.normal(0.0, 0.08 * bw))
            dy = float(rng.normal(0.0, 0.05 * bh))
        else:
            dx = float(rng.normal(0.0, 0.12 * bw))
            dy = float(rng.normal(0.0, 0.05 * bh))
    return dx, dy


def build_train_batch(
    idxs: np.ndarray,
    patches: np.ndarray,
    pbounds: np.ndarray,
    img_wh: np.ndarray,
    boxes: np.ndarray,
    kpts: np.ndarray,
    is_synth: np.ndarray,
    w_persp: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bs = len(idxs)
    X = np.empty((bs, 5, CROP_SIZE, CROP_SIZE), dtype=np.float32)
    gt_norm = np.empty((bs, 2), dtype=np.float32)
    weights = np.empty((bs,), dtype=np.float32)
    valid = np.ones((bs,), dtype=np.float32)

    for bi, idx in enumerate(idxs):
        pl, pt, pr, pb = pbounds[idx]
        W, H = int(img_wh[idx, 0]), int(img_wh[idx, 1])
        x1, y1, x2, y2 = [float(v) for v in boxes[idx]]
        gx_gt, gy_gt = float(kpts[idx, 0]), float(kpts[idx, 1])
        synth = bool(is_synth[idx])
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)

        # Jitter bbox center +/- 10%
        jdx = float(rng.uniform(-0.10, 0.10)) * bw
        jdy = float(rng.uniform(-0.10, 0.10)) * bh
        jx1, jy1, jx2, jy2 = x1 + jdx, y1 + jdy, x2 + jdx, y2 + jdy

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

    return X, gt_norm, weights, valid


def build_val_tensors(
    patches: np.ndarray,
    vbounds: np.ndarray,
    boxes: np.ndarray,
    kpts: np.ndarray,
    is_synth: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build deterministic 5-ch validation tensors and coarse jittered (kx, ky) in pixel coords."""
    rng = np.random.default_rng(VAL_JITTER_SEED)
    n = len(patches)
    X = np.empty((n, 5, CROP_SIZE, CROP_SIZE), dtype=np.float32)
    coarse_xy = np.empty((n, 2), dtype=np.float32)
    for i in range(n):
        left, top, right, bottom = [int(v) for v in vbounds[i]]
        rw = max(1.0, float(right - left))
        rh = max(1.0, float(bottom - top))
        sx, sy = float(CROP_SIZE) / rw, float(CROP_SIZE) / rh
        x1, y1, x2, y2 = [float(v) for v in boxes[i]]
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        gx_gt, gy_gt = float(kpts[i, 0]), float(kpts[i, 1])

        dx, dy = sample_coarse_jitter(bool(is_synth[i]), bw, bh, rng)
        kx = gx_gt + dx
        ky = gy_gt + dy
        coarse_xy[i] = (kx, ky)

        m_box, g_kpt = build_extra_channels_single(
            (x1 - left) * sx, (y1 - top) * sy,
            (x2 - left) * sx, (y2 - top) * sy,
            (kx - left) * sx, (ky - top) * sy,
        )
        X[i, 0:3] = patches[i].astype(np.float32).transpose(2, 0, 1) * (1.0 / 255.0)
        X[i, 3] = m_box
        X[i, 4] = g_kpt
    return X, coarse_xy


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


class CompactDSNT5Ch(nn.Module):
    """
    Exact 5-channel depthwise-separable DSNT refiner (~33K params).
    Input:  crop [B, 5, 64, 64]
    Output: coords [B, 2], heatmap [B, 32, 32], peak_prob [B]
    """

    def __init__(self):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(5, 24, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
        )
        self.enc2 = nn.Sequential(DWSep(24, 48, 2), DWSep(48, 48, 1))
        self.enc3 = nn.Sequential(DWSep(48, 96, 2), DWSep(96, 96, 1))
        self.up2 = DWSep(144, 48, 1)
        self.up1 = DWSep(72, 32, 1)
        self.head = nn.Conv2d(32, 1, 1)
        g = (torch.arange(HM_SIZE, dtype=torch.float32) + 0.5) / float(HM_SIZE)
        self.register_buffer("gx", g.view(1, 1, HM_SIZE))
        self.register_buffer("gy", g.view(1, HM_SIZE, 1))

    def forward_logits(self, crop: torch.Tensor) -> torch.Tensor:
        f1 = self.enc1(crop)
        f2 = self.enc2(f1)
        f3 = self.enc3(f2)
        u2 = F.interpolate(f3, size=(16, 16), mode="bilinear", align_corners=False)
        u2 = self.up2(torch.cat([u2, f2], dim=1))
        u1 = F.interpolate(u2, size=(32, 32), mode="bilinear", align_corners=False)
        u1 = self.up1(torch.cat([u1, f1], dim=1))
        return self.head(u1).squeeze(1)

    def forward(self, crop: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.forward_logits(crop)
        b = logits.shape[0]
        heatmap = torch.softmax(logits.reshape(b, HM_SIZE * HM_SIZE), dim=1).reshape(b, HM_SIZE, HM_SIZE)
        peak_prob = heatmap.amax(dim=(1, 2))
        cx = (heatmap * self.gx).sum(dim=(1, 2))
        cy = (heatmap * self.gy).sum(dim=(1, 2))
        coords = torch.stack([cx, cy], dim=1)
        return coords, heatmap, peak_prob


def summarize_errors(pred_xy: np.ndarray, gt_xy: np.ndarray, mask: np.ndarray, w: Optional[np.ndarray] = None) -> Dict[str, float]:
    ex = pred_xy[mask, 0] - gt_xy[mask, 0]
    ey = pred_xy[mask, 1] - gt_xy[mask, 1]
    l2 = np.hypot(ex, ey)
    res = {
        "n": int(mask.sum()),
        "mae_dx_px": float(np.mean(np.abs(ex))),
        "mae_dy_px": float(np.mean(np.abs(ey))),
        "bias_dy_px": float(np.mean(ey)),
        "l2_mean_px": float(np.mean(l2)),
        "l2_median_px": float(np.median(l2)),
        "l2_p95_px": float(np.percentile(l2, 95)),
    }
    if w is not None:
        wm = w[mask]
        res["pw_mae_dy_px"] = float(np.sum(wm * np.abs(ey)) / max(float(np.sum(wm)), 1e-8))
    return res


def evaluate_predictions(
    pred_xy: np.ndarray,
    gt_xy: np.ndarray,
    domain_id: np.ndarray,
    sens_v: np.ndarray,
    w_persp: np.ndarray,
) -> Dict[str, Any]:
    m_v3 = domain_id == 0
    m_ml = domain_id == 1
    m_hfd = domain_id == 2
    m_syn = m_v3 | m_ml
    q75 = float(np.percentile(sens_v[m_syn], 75))
    m_hi = m_syn & (sens_v >= q75)

    r_v3 = summarize_errors(pred_xy, gt_xy, m_v3, w_persp)
    r_ml = summarize_errors(pred_xy, gt_xy, m_ml, w_persp)
    r_syn = summarize_errors(pred_xy, gt_xy, m_syn, w_persp)
    r_hi = summarize_errors(pred_xy, gt_xy, m_hi, w_persp)
    r_hfd = summarize_errors(pred_xy, gt_xy, m_hfd, None)

    val_score = 0.5 * r_syn["pw_mae_dy_px"] + 0.3 * r_syn["l2_mean_px"] + 0.2 * r_hfd["l2_median_px"]
    return {
        "val_score": float(val_score),
        "v3_val": r_v3,
        "ml_val": r_ml,
        "synth_val": r_syn,
        "synth_high_sens_q75": r_hi,
        "synth_sens_q75_thr_m_per_px": q75,
        "hfd_val": r_hfd,
    }


@torch.no_grad()
def predict_val(model: CompactDSNT5Ch, X_val_t: torch.Tensor, vbounds: np.ndarray, bs: int = 128) -> Tuple[np.ndarray, float]:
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
    # Fresh contiguous NCHW model for clean ONNX graph
    m = CompactDSNT5Ch()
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

    # PyTorch vs ORT diff on 10 real validation crops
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

    # Warmed latency benchmark
    xi = np.ascontiguousarray(X_val[0:1], dtype=np.float32)
    for _ in range(50):
        sess.run(None, {"crop": xi})
    times_ms = []
    for _ in range(200):
        t0 = time.perf_counter()
        sess.run(None, {"crop": xi})
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    # Wrapper smoke check
    est = DSNTUncertaintyEstimator(onnx_path, refine_blend=0.8, num_threads=ort_threads)
    assert est.in_channels == 5 and est.crop_size == 64

    return {
        "path": str(onnx_path),
        "size_bytes": int(onnx_path.stat().st_size),
        "inputs": inps,
        "outputs": outs,
        "pt_vs_ort_max_diff": float(max_diff),
        "ort_threads": ort_threads,
        "latency_mean_ms": float(np.mean(times_ms)),
        "latency_median_ms": float(np.median(times_ms)),
        "latency_p95_ms": float(np.percentile(times_ms, 95)),
    }


def train_one(
    mode: str,
    cache_path: Path,
    onnx_path: Path,
    metrics_out: Path,
    epochs: int = 18,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    weight_decay: float = 2e-4,
    kl_weight: float = 0.05,
    num_threads: int = 2,
    normalize_pw_batch: bool = True,
) -> Dict[str, Any]:
    assert mode in ("iso", "pw")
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

    synth_idx = np.where(tr_is_synth == 1)[0]
    real_idx = np.where(tr_is_synth == 0)[0]
    epoch_pool = np.concatenate([synth_idx, synth_idx, real_idx], axis=0)
    print(
        f"[{mode}] start: epochs={epochs}, bs={batch_size}, lr={lr}, threads={num_threads}, "
        f"pool={len(epoch_pool)} (synth_2x={len(synth_idx)*2}, real={len(real_idx)}), "
        f"raw_val_score={raw_val_metrics['val_score']:.3f}",
        flush=True,
    )

    model = CompactDSNT5Ch().to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)

    g32 = torch.arange(HM_SIZE, dtype=torch.float32) + 0.5
    yy32, xx32 = torch.meshgrid(g32, g32, indexing="ij")
    xx32 = xx32.view(1, HM_SIZE, HM_SIZE)
    yy32 = yy32.view(1, HM_SIZE, HM_SIZE)
    gx_buf = (g32 / float(HM_SIZE)).view(1, 1, HM_SIZE)
    gy_buf = (g32 / float(HM_SIZE)).view(1, HM_SIZE, 1)
    sigma_tgt = 1.25

    best_score = float("inf")
    best_epoch = -1
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_val_metrics: Optional[Dict[str, Any]] = None
    history: List[Dict[str, Any]] = []

    t_start = time.perf_counter()
    for ep in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        rng = np.random.default_rng(SEED + ep * 1009)
        perm = rng.permutation(epoch_pool)

        model.train()
        loss_sum = 0.0
        n_batches = 0
        for s in range(0, len(perm), batch_size):
            b_idx = perm[s : s + batch_size]
            xb_np, gt_np, wp_np, val_np = build_train_batch(
                b_idx, tr_patches, tr_pbounds, tr_wh, tr_boxes, tr_kpts, tr_is_synth, tr_w_persp, rng
            )
            xb = torch.from_numpy(xb_np).to(memory_format=torch.channels_last)
            gt = torch.from_numpy(gt_np)
            wp = torch.from_numpy(wp_np)
            vm = torch.from_numpy(val_np)
            v_denom = vm.sum().clamp_min(1.0)

            logits = model.forward_logits(xb)
            b = logits.shape[0]
            log_p = F.log_softmax(logits.reshape(b, HM_SIZE * HM_SIZE), dim=1)
            p = log_p.exp().reshape(b, HM_SIZE, HM_SIZE)
            cx = (p * gx_buf).sum(dim=(1, 2))
            cy = (p * gy_buf).sum(dim=(1, 2))

            sl1_x = F.smooth_l1_loss(cx, gt[:, 0], beta=0.015, reduction="none")
            sl1_y = F.smooth_l1_loss(cy, gt[:, 1], beta=0.015, reduction="none")

            if mode == "pw":
                if normalize_pw_batch:
                    wp_mean = (wp * vm).sum() / v_denom
                    wy = wp / wp_mean.clamp_min(1e-6)
                else:
                    wy = wp
            else:
                wy = torch.ones_like(wp)

            tx = (gt[:, 0] * float(HM_SIZE)).view(b, 1, 1)
            ty = (gt[:, 1] * float(HM_SIZE)).view(b, 1, 1)
            ptgt = torch.exp(-0.5 * ((xx32 - tx) ** 2 + (yy32 - ty) ** 2) / (sigma_tgt * sigma_tgt))
            ptgt = ptgt / ptgt.sum(dim=(1, 2), keepdim=True).clamp_min(1e-12)
            kl = (p.reshape(b, -1) * (log_p - torch.log(ptgt.reshape(b, -1).clamp_min(1e-12)))).sum(dim=1)

            loss_vec = sl1_x + wy * sl1_y + kl_weight * kl
            loss = (loss_vec * vm).sum() / v_denom

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            loss_sum += float(loss.item())
            n_batches += 1

        scheduler.step()
        pred_val_xy, mean_pk = predict_val(model, X_val_t, va_bounds)
        vm_dict = evaluate_predictions(pred_val_xy, va_kpts, va_domain_id, va_sens_v, va_w_persp)
        ep_dt = time.perf_counter() - ep_t0
        avg_loss = loss_sum / max(1, n_batches)
        cur_score = vm_dict["val_score"]

        improved = cur_score < best_score
        if improved:
            best_score = cur_score
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_metrics = vm_dict

        history.append({
            "epoch": ep,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": float(avg_loss),
            "val_score": float(cur_score),
            "synth_pw_dy_px": vm_dict["synth_val"]["pw_mae_dy_px"],
            "synth_l2_px": vm_dict["synth_val"]["l2_mean_px"],
            "hfd_med_l2_px": vm_dict["hfd_val"]["l2_median_px"],
            "mean_peak_prob": mean_pk,
            "sec": float(ep_dt),
        })
        print(
            f"[{mode}] ep {ep:02d}/{epochs} ({ep_dt:4.1f}s) loss={avg_loss:.4f} "
            f"score={cur_score:.3f} (syn_pw_dy={vm_dict['synth_val']['pw_mae_dy_px']:.2f}, "
            f"syn_l2={vm_dict['synth_val']['l2_mean_px']:.2f}, "
            f"hfd_med={vm_dict['hfd_val']['l2_median_px']:.2f}, "
            f"v3_l2={vm_dict['v3_val']['l2_mean_px']:.2f}, "
            f"ml_l2={vm_dict['ml_val']['l2_mean_px']:.2f}) pk={mean_pk:.3f}"
            + (" *BEST*" if improved else ""),
            flush=True,
        )

    total_sec = time.perf_counter() - t_start
    assert best_state is not None and best_val_metrics is not None
    onnx_info = export_and_verify_onnx(best_state, onnx_path, X_val, ort_threads=2)
    print(
        f"[{mode}] DONE in {total_sec:.1f}s | best_ep={best_epoch} score={best_score:.3f} | "
        f"onnx={onnx_info['size_bytes']}B diff={onnx_info['pt_vs_ort_max_diff']:.2e} "
        f"lat={onnx_info['latency_median_ms']:.2f}ms",
        flush=True,
    )

    result = {
        "mode": mode,
        "seed": SEED,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "kl_weight": kl_weight,
        "normalize_pw_batch": normalize_pw_batch if mode == "pw" else False,
        "n_params": int(n_params),
        "train_time_sec": float(total_sec),
        "best_epoch": int(best_epoch),
        "best_val_score": float(best_score),
        "raw_jittered_val_baseline": raw_val_metrics,
        "best_val_metrics": best_val_metrics,
        "onnx": onnx_info,
        "history": history,
    }
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def finalize_report(iso_json: Path, pw_json: Path, report_path: Path) -> None:
    iso = json.loads(iso_json.read_text(encoding="utf-8"))
    pw = json.loads(pw_json.read_text(encoding="utf-8"))
    report = {
        "architecture": "CompactDSNT5Ch",
        "in_channels": 5,
        "crop_size": CROP_SIZE,
        "heatmap_size": HM_SIZE,
        "val_pad_ratio": VAL_PAD,
        "seed": SEED,
        "val_jitter_seed": VAL_JITTER_SEED,
        "n_params": iso["n_params"],
        "splits": {
            "train": {"v3": 344, "ml_20rooms": 790, "hfd_primary": 2763, "synth_oversample": 2, "epoch_total": 5031},
            "val": {"v3": 88, "ml_4rooms": 152, "ml_val_layouts": sorted(ML_VAL_LAYOUTS), "hfd_primary": 894},
            "leak_free_excluded": ["v3/test.jsonl", "test_cross_room.jsonl", "home-fire-dataset/test", "Gold-93"],
        },
        "selection_formula": "0.5 * synth_pw_dy_px + 0.3 * synth_l2_px + 0.2 * hfd_med_l2_px",
        "raw_jittered_val_baseline": iso["raw_jittered_val_baseline"],
        "models": {
            "iso": {k: v for k, v in iso.items() if k != "raw_jittered_val_baseline"},
            "pw": {k: v for k, v in pw.items() if k != "raw_jittered_val_baseline"},
        },
        "comparison_summary": {
            "val_score_raw": iso["raw_jittered_val_baseline"]["val_score"],
            "val_score_iso": iso["best_val_score"],
            "val_score_pw": pw["best_val_score"],
            "synth_pw_dy_raw": iso["raw_jittered_val_baseline"]["synth_val"]["pw_mae_dy_px"],
            "synth_pw_dy_iso": iso["best_val_metrics"]["synth_val"]["pw_mae_dy_px"],
            "synth_pw_dy_pw": pw["best_val_metrics"]["synth_val"]["pw_mae_dy_px"],
            "synth_hi_sens_dy_raw": iso["raw_jittered_val_baseline"]["synth_high_sens_q75"]["mae_dy_px"],
            "synth_hi_sens_dy_iso": iso["best_val_metrics"]["synth_high_sens_q75"]["mae_dy_px"],
            "synth_hi_sens_dy_pw": pw["best_val_metrics"]["synth_high_sens_q75"]["mae_dy_px"],
            "hfd_med_l2_raw": iso["raw_jittered_val_baseline"]["hfd_val"]["l2_median_px"],
            "hfd_med_l2_iso": iso["best_val_metrics"]["hfd_val"]["l2_median_px"],
            "hfd_med_l2_pw": pw["best_val_metrics"]["hfd_val"]["l2_median_px"],
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[report] Saved {report_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["prepare-cache", "iso", "pw", "finalize", "all"], default="all")
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--iso-onnx", type=Path, default=DEFAULT_ISO_ONNX)
    ap.add_argument("--pw-onnx", type=Path, default=DEFAULT_PW_ONNX)
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument("--keep-cache", action="store_true")
    args = ap.parse_args()

    iso_tmp = OUT_DIR / "_v7_dsnt_iso_metrics.json"
    pw_tmp = OUT_DIR / "_v7_dsnt_pw_metrics.json"

    if args.mode in ("prepare-cache", "all"):
        prepare_cache(args.cache)
    if args.mode in ("iso", "all"):
        train_one("iso", args.cache, args.iso_onnx, iso_tmp, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, num_threads=args.threads)
    if args.mode in ("pw", "all"):
        train_one("pw", args.cache, args.pw_onnx, pw_tmp, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, num_threads=args.threads)
    if args.mode in ("finalize", "all"):
        finalize_report(iso_tmp, pw_tmp, args.report)
        if not args.keep_cache and args.cache.exists():
            args.cache.unlink()
            print(f"[cleanup] Removed temporary cache {args.cache}", flush=True)


if __name__ == "__main__":
    main()

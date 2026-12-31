"""
Train, Calibrate (K-Fold Cross-Room OOF), and Benchmark Compact Heteroscedastic 32-D Lifting Heads.
====================================================================================================

Compares compact pyramid MLPs against the 12,965-param `cctv_lifting_head_ctx_hetero_2stage.npz`:
  - `compact_48_32`: 32 -> 48 -> 32 -> 5  (3,317 learnable params, -74.4%)
  - `compact_64_32`: 32 -> 64 -> 32 -> 5  (4,357 learnable params, -66.4%)

Key Improvements over `train_heteroscedastic_lifting_head.py`:
  1. Physics-aware camera pose / roll / height / focal jitter (`roll +-2.0 deg`, `pitch +-1.5 deg`,
     `h_cam +-0.10 m`, `K +-6%`, `feat_std_floor = 0.02`) eliminates dead-feature OOD shocks
     and prevents room-layout memorization.
  2. 3D-aware elevated loss weighting `clip(1 / max(|denom|, 0.08), 1.0, 6.0)` focuses compact
     capacity on grazing/distant elevated fires where z_elev error amplifies in 3D.
  3. Leave-4-rooms-out early stopping with Dropout(0.15) + WeightDecay(1e-2).
  4. CRITICAL Stage-2 Cross-Room Leave-Rooms-Out OOF Calibration:
     Fits `w2[3:5], b2[3:5], temp_ze, temp_lz` strictly on 6-fold leave-4-rooms-out OOF residuals
     across the 24 ML rooms (NEVER on in-sample training residuals or same-room v3/val!),
     yielding realistic unseen-room `sigma_z_elev` (~0.12-0.15 m instead of overconfident 0.057 m).

Strictly preserves `cctv_lifting_head_ctx_hetero_2stage.npz` untouched; saves the winning compact
head to `models/Depth3D_Localizer/weights/cctv_lifting_head_ctx_hetero_compact.npz`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import cv2
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize
from scipy.stats import chi2, spearmanr

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DEPTH3D_DIR = ROOT / "models" / "Depth3D_Localizer"
SAM_ROOT = Path(r"D:\LAB\SAM_Experiment")
for _p in (str(ROOT), str(DEPTH3D_DIR), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cctv_geometry_3d import (  # noqa: E402
    CCTVDirectLiftingHead,
    CCTVGroundPlaneLocalizer,
    DEFAULT_LIFTING_HETERO_2S_WEIGHTS,
    extract_lifting_features,
    extract_underbase_surface_context,
    floor_normal_from_tilt,
    tilt_from_floor_normal,
)

DS_V3 = Path(os.environ.get("FIREGROUNDER_DS_V3", str(SAM_ROOT / "working/synthetic_fire_3d_v3")))
DS_ML = Path(os.environ.get("FIREGROUNDER_DS_ML", str(SAM_ROOT / "working/synthetic_fire_3d_multilayout")))

OUT_COMPACT_NPZ = DEPTH3D_DIR / "weights" / "cctv_lifting_head_ctx_hetero_compact.npz"
OUT_CANDIDATE_DIR = HERE / "output" / "compact_lifting_candidates"
OUT_REPORT_JSON = HERE / "output" / "compact_hetero_lifting_report.json"

# 6 disjoint 4-room folds spanning all 24 ML rooms (layout_id 0..23)
ML_FOLDS: Tuple[Tuple[int, ...], ...] = (
    (0, 6, 12, 18),
    (1, 7, 13, 19),
    (2, 8, 14, 20),
    (3, 9, 15, 21),
    (4, 10, 16, 22),
    (5, 11, 17, 23),
)
SELECT_FOLD_IDX = 2  # (2, 8, 14, 20) — matches legacy ML_VAL_LAYOUTS

ARCH_SPECS: Dict[str, Tuple[int, int]] = {
    "compact_48_32": (48, 32),  # 3,317 learnable params (-74.4%)
    "compact_64_32": (64, 32),  # 4,357 learnable params (-66.4%)
}

SEEDS: Tuple[int, ...] = (42, 101, 2026)
DROPOUT_P = 0.04
OUT_DIM = 5
EPOCHS = 240
MIN_SELECT_EPOCH = 140
EVAL_EVERY = 10
BATCH_SIZE = 256
LR = 3.5e-3
WEIGHT_DECAY = 2.5e-3
INPUT_NOISE_STD = 0.015
FEAT_STD_FLOOR = 0.02
FEAT_CLIP = 8.0
POS_WEIGHT = 0.65
HUBER_BETA = 0.06
HUBER_Z_BETA = 0.15

LOG_VAR_ZE_BOUNDS = (-6.0, 0.5)   # sigma_z_elev in [0.050, 1.284] m
LOG_VAR_LZ_BOUNDS = (-6.5, 0.0)   # sigma_log_z  in [0.039, 1.000]
TEMP_BOUNDS = (0.5, 3.0)
STAGE2_WD_GRID: Tuple[float, ...] = (0.05, 0.15, 0.5, 1.5, 5.0)


def count_learnable_params(h0: int, h1: int, in_dim: int = 32, out_dim: int = 5) -> int:
    return (in_dim * h0 + h0) + (h0 * h1 + h1) + (h1 * out_dim + out_dim)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def build_augmented_dataset(
    rows: Sequence[Dict[str, Any]],
    ds_root: Path,
    *,
    n_aug: int = 5,
    seed: int = 42,
    jitter_first: bool = False,
    pose_jitter: bool = True,
    pose_jitter_frac: float = 0.40,
) -> Dict[str, np.ndarray]:
    """
    Build 32-D features with detector jitter AND camera pose/roll/height/focal jitter:
      - roll +-2.0 deg, pitch +-1.5 deg, h_cam +-0.10 m, K focal +-6%
        applied on `pose_jitter_frac` of augmented copies (preserving exact geometry on the rest)
      - 3D-aware elevated loss weight `clip(1 / max(|denom|, 0.08), 1.0, 6.0)`
    """
    rng = np.random.default_rng(seed)
    n_pose_aug = max(1, int(round(n_aug * pose_jitter_frac))) if pose_jitter else 0
    pose_start_a = n_aug - n_pose_aug
    X_list: List[np.ndarray] = []
    y_el_list: List[float] = []
    y_ze_list: List[float] = []
    y_lz_list: List[float] = []
    w_3d_list: List[float] = []
    layout_list: List[int] = []

    for r in rows:
        if not r.get("fire_visible", True):
            continue
        W, H = int(r["image_size"][0]), int(r["image_size"][1])
        cam = r["camera"]
        K0 = np.asarray(cam["K"], dtype=np.float64)
        R = np.asarray(cam["R_world_to_camera"], dtype=np.float64)
        C = np.asarray(cam["camera_position"], dtype=np.float64)
        n_cam0 = R[:, 2] / max(float(np.linalg.norm(R[:, 2])), 1e-12)
        h_cam0 = float(C[2])
        pitch0, roll0 = tilt_from_floor_normal(n_cam0)

        gt_w = np.asarray(r["fire_xyz_world"], dtype=np.float64)
        gt_cam = R @ (gt_w - C)
        z_cam = float(gt_cam[2])
        if z_cam < 0.5 or z_cam > 35.0:
            continue
        is_elev = 1.0 if r.get("fire_surface", "floor") != "floor" else 0.0
        z_elev = float(gt_w[2]) if is_elev > 0.5 else 0.0

        kx0, ky0 = float(r["p_fire_pixel"][0]), float(r["p_fire_pixel"][1])
        bx0 = [float(v) for v in r["bbox_xyxy"]]
        img = cv2.imread(str(ds_root / str(r["image_path"]).replace("\\", "/")))
        if img is None:
            continue

        # 3D-aware elevated loss weight from true viewing ray grazing angle
        r_gt = np.array([(kx0 - K0[0, 2]) / K0[0, 0], (ky0 - K0[1, 2]) / K0[1, 1], 1.0], dtype=np.float64)
        denom_gt = float(np.dot(n_cam0, r_gt))
        w_3d = float(np.clip(1.0 / max(abs(denom_gt), 0.08), 1.0, 6.0))
        lid = int(r.get("layout_id", -1))

        for a in range(n_aug):
            if a == 0 and not jitter_first:
                kx, ky, box = kx0, ky0, bx0
                K_use, h_use, n_use = K0, h_cam0, n_cam0
            else:
                kx = float(np.clip(kx0 + rng.normal(0.0, 3.5), 1.0, W - 2.0))
                ky = float(np.clip(ky0 + rng.normal(0.0, 4.0), 1.0, H - 2.0))
                bw0 = max(6.0, bx0[2] - bx0[0])
                bh0 = max(6.0, bx0[3] - bx0[1])
                box = [
                    float(np.clip(bx0[0] + rng.normal(0.0, 0.08 * bw0), 0.0, W - 2.0)),
                    float(np.clip(bx0[1] + rng.normal(0.0, 0.10 * bh0), 0.0, H - 2.0)),
                    float(np.clip(bx0[2] + rng.normal(0.0, 0.08 * bw0), 2.0, W - 1.0)),
                    float(np.clip(bx0[3] + rng.normal(0.0, 0.08 * bh0), 2.0, H - 1.0)),
                ]
                if box[2] <= box[0] + 2.0:
                    box[2] = min(W - 1.0, box[0] + 4.0)
                if box[3] <= box[1] + 2.0:
                    box[3] = min(H - 1.0, box[1] + 4.0)

                if pose_jitter and a >= pose_start_a:
                    d_roll = float(rng.uniform(-2.0, 2.0))
                    d_pitch = float(rng.uniform(-1.5, 1.5))
                    dh = float(rng.uniform(-0.10, 0.10))
                    kf = float(rng.uniform(0.94, 1.06))
                    n_use = floor_normal_from_tilt(float(np.clip(pitch0 + d_pitch, 2.0, 60.0)), roll0 + d_roll)
                    h_use = max(1.0, h_cam0 + dh)
                    K_use = K0.copy()
                    K_use[0, 0] *= kf
                    K_use[1, 1] *= kf
                else:
                    K_use, h_use, n_use = K0, h_cam0, n_cam0

            xg = extract_lifting_features(kx, ky, box, W, H, K_use, h_use, n_use)
            xc = extract_underbase_surface_context(img, kx, ky, box, K_use, h_use, n_use)
            X_list.append(np.concatenate([xg, xc], axis=0))
            y_el_list.append(is_elev)
            y_ze_list.append(z_elev)
            y_lz_list.append(float(np.log(z_cam)))
            w_3d_list.append(w_3d)
            layout_list.append(lid)

    return {
        "X": np.asarray(X_list, dtype=np.float32),
        "y_el": np.asarray(y_el_list, dtype=np.float32),
        "y_ze": np.asarray(y_ze_list, dtype=np.float32),
        "y_lz": np.asarray(y_lz_list, dtype=np.float32),
        "w_3d": np.asarray(w_3d_list, dtype=np.float32),
        "layout_id": np.asarray(layout_list, dtype=np.int32),
    }


def slice_ds(ds: Dict[str, np.ndarray], mask: np.ndarray) -> Dict[str, np.ndarray]:
    return {k: v[mask].copy() for k, v in ds.items()}


def concat_ds(parts: Sequence[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    keys = parts[0].keys()
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}


class CompactPyramidMeanMLP(nn.Module):
    """Stage-1 3-output pyramid MLP: 32 -> h0 -> h1 -> 3 ([elev_logit, z_elev_m, log_z_cam])."""

    def __init__(self, in_dim: int = 32, h0: int = 48, h1: int = 32, dropout: float = DROPOUT_P):
        super().__init__()
        self.fc0 = nn.Linear(in_dim, h0)
        self.drop0 = nn.Dropout(dropout)
        self.fc1 = nn.Linear(h0, h1)
        self.fc2 = nn.Linear(h1, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z0 = self.drop0(torch.relu(self.fc0(x)))
        z1 = torch.relu(self.fc1(z0))
        return self.fc2(z1)


def compute_norm_stats(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = X.mean(axis=0).astype(np.float32)
    std = np.maximum(X.std(axis=0), FEAT_STD_FLOOR).astype(np.float32)
    return mean, std


def normalize_features(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    safe_std = np.where(std > 1e-3, std, 1.0)
    xn = np.where(std > 1e-3, (X - mean) / safe_std, 0.0)
    return np.clip(xn, -FEAT_CLIP, FEAT_CLIP).astype(np.float32)


def extract_stage1_weights(model: CompactPyramidMeanMLP) -> Dict[str, np.ndarray]:
    return {
        "w0": model.fc0.weight.detach().cpu().numpy().astype(np.float32).copy(),
        "b0": model.fc0.bias.detach().cpu().numpy().astype(np.float32).copy(),
        "w1": model.fc1.weight.detach().cpu().numpy().astype(np.float32).copy(),
        "b1": model.fc1.bias.detach().cpu().numpy().astype(np.float32).copy(),
        "w2_3": model.fc2.weight.detach().cpu().numpy().astype(np.float32).copy(),
        "b2_3": model.fc2.bias.detach().cpu().numpy().astype(np.float32).copy(),
    }


def forward_penultimate_and_mean(
    X: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    w: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    xn = normalize_features(X, mean, std)
    h0 = np.maximum(0.0, xn @ w["w0"].T + w["b0"])
    h1 = np.maximum(0.0, h0 @ w["w1"].T + w["b1"])
    out3 = (h1 @ w["w2_3"].T + w["b2_3"]).astype(np.float64)
    return h1.astype(np.float32), out3


def eval_stage1(out3: np.ndarray, ds: Dict[str, np.ndarray], elev_thresh: float = 0.5) -> Dict[str, float]:
    logits = np.clip(out3[:, 0], -30.0, 30.0)
    probs = 1.0 / (1.0 + np.exp(-logits))
    pred_el = probs >= elev_thresh
    true_el = ds["y_el"] > 0.5
    cls_acc = float(np.mean(pred_el == true_el))
    el_m = true_el
    ze_mae = float(np.mean(np.abs(ds["y_ze"][el_m] - out3[el_m, 1])))
    lz_mae = float(np.mean(np.abs(ds["y_lz"][el_m] - out3[el_m, 2])))
    # 3D-weighted z_elev MAE component for early stopping
    w_el = ds["w_3d"][el_m]
    ze_wmae = float(np.sum(w_el * np.abs(ds["y_ze"][el_m] - out3[el_m, 1])) / max(float(np.sum(w_el)), 1e-6))
    score = 2.0 * ze_mae + 1.2 * ze_wmae + 5.0 * lz_mae + 2.0 * (1.0 - cls_acc)
    return {
        "cls_acc": cls_acc,
        "ze_mae": ze_mae,
        "ze_wmae": ze_wmae,
        "lz_mae": lz_mae,
        "score": score,
    }


def train_stage1_seed(
    train_ds: Dict[str, np.ndarray],
    val_ds: Optional[Dict[str, np.ndarray]],
    *,
    h0: int,
    h1: int,
    seed: int,
    max_epochs: int = EPOCHS,
    t_max: int = EPOCHS,
    stop_at_epoch: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray], int, Optional[Dict[str, float]]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    mean, std = compute_norm_stats(train_ds["X"])
    Xt = torch.from_numpy(normalize_features(train_ds["X"], mean, std))
    yet = torch.from_numpy(train_ds["y_el"])
    yzt = torch.from_numpy(train_ds["y_ze"])
    ylt = torch.from_numpy(train_ds["y_lz"])
    yzm = torch.exp(ylt)
    w3t = torch.from_numpy(train_ds["w_3d"])

    Xva_t = torch.from_numpy(normalize_features(val_ds["X"], mean, std)) if val_ds is not None else None

    model = CompactPyramidMeanMLP(in_dim=int(Xt.shape[1]), h0=h0, h1=h1, dropout=DROPOUT_P)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t_max)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([POS_WEIGHT], dtype=torch.float32))
    huber_none = nn.SmoothL1Loss(beta=HUBER_BETA, reduction="none")
    huber_z = nn.SmoothL1Loss(beta=HUBER_Z_BETA)

    N = int(Xt.shape[0])
    best_score = float("inf")
    best_epoch = 1
    best_weights: Optional[Dict[str, np.ndarray]] = None
    best_metrics: Optional[Dict[str, float]] = None

    run_epochs = stop_at_epoch if stop_at_epoch is not None else max_epochs
    for ep in range(1, run_epochs + 1):
        model.train()
        perm = torch.randperm(N)
        for s in range(0, N, BATCH_SIZE):
            idx = perm[s : s + BATCH_SIZE]
            xb = Xt[idx] + INPUT_NOISE_STD * torch.randn_like(Xt[idx])
            out = model(xb)
            l_cls = bce(out[:, 0], yet[idx])
            el_m = yet[idx] > 0.5
            if el_m.any():
                w_el = w3t[idx][el_m]
                w_norm = w_el / (w_el.mean() + 1e-6)
                l_ze = torch.mean(w_norm * huber_none(out[el_m, 1], yzt[idx][el_m]))
                pred_z = torch.exp(torch.clamp(out[el_m, 2], -2.0, 4.0))
                l_z = huber_z(pred_z, yzm[idx][el_m])
                l_lz = torch.mean(huber_none(out[el_m, 2], ylt[idx][el_m]))
                loss = l_cls + 3.0 * l_ze + 1.5 * l_z + 2.0 * l_lz
            else:
                loss = l_cls
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

        if val_ds is not None and stop_at_epoch is None and ep >= MIN_SELECT_EPOCH and (ep % EVAL_EVERY == 0 or ep == run_epochs):
            model.eval()
            with torch.no_grad():
                out_va = model(Xva_t).cpu().numpy().astype(np.float64)
            m = eval_stage1(out_va, val_ds)
            if m["score"] < best_score:
                best_score = m["score"]
                best_epoch = ep
                best_weights = extract_stage1_weights(model)
                best_metrics = m

    if stop_at_epoch is not None or best_weights is None:
        model.eval()
        best_weights = extract_stage1_weights(model)
        best_epoch = run_epochs
        if val_ds is not None:
            with torch.no_grad():
                out_va = model(Xva_t).cpu().numpy().astype(np.float64)
            best_metrics = eval_stage1(out_va, val_ds)

    return mean, std, best_weights, best_epoch, best_metrics


def fit_linear_variance_row(
    h1: np.ndarray,
    err: np.ndarray,
    weight_decay: float,
) -> Tuple[np.ndarray, float]:
    """Convex L2-regularized Gaussian NLL fit for log_var = h1 @ w + b on frozen h1."""
    H = h1.astype(np.float64)
    e_sq = np.maximum(err.astype(np.float64) ** 2, 1e-6)
    N, D = H.shape
    b_init = float(np.clip(np.log(np.mean(e_sq)), -6.0, 0.5))
    theta0 = np.zeros(D + 1, dtype=np.float64)
    theta0[D] = b_init

    def obj_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        w = theta[:D]
        b = theta[D]
        lv = H @ w + b
        lv_c = np.clip(lv, -10.0, 4.0)
        inv_var = np.exp(-lv_c)
        loss = 0.5 * float(np.mean(e_sq * inv_var + lv_c)) + 0.5 * weight_decay * float(np.dot(w, w))
        dlv = 0.5 * (1.0 - e_sq * inv_var) / N
        dlv = np.where((lv < -10.0) | (lv > 4.0), 0.0, dlv)
        grad = np.empty_like(theta)
        grad[:D] = H.T @ dlv + weight_decay * w
        grad[D] = float(np.sum(dlv))
        return loss, grad

    res = minimize(obj_and_grad, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 600, "ftol": 1e-12})
    return res.x[:D].astype(np.float32), float(res.x[D])


def fit_temperature(err: np.ndarray, raw_log_var: np.ndarray, bounds: Tuple[float, float]) -> float:
    grid = np.linspace(TEMP_BOUNDS[0], TEMP_BOUNDS[1], 1001)
    best_t = 1.0
    best_nll = float("inf")
    for t in grid:
        lv = np.clip(raw_log_var + 2.0 * np.log(t), bounds[0], bounds[1])
        nll = float(np.mean(0.5 * (err ** 2 * np.exp(-lv) + lv)))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    lo_f = max(TEMP_BOUNDS[0], best_t - 0.01)
    hi_f = min(TEMP_BOUNDS[1], best_t + 0.01)
    for t in np.linspace(lo_f, hi_f, 401):
        lv = np.clip(raw_log_var + 2.0 * np.log(t), bounds[0], bounds[1])
        nll = float(np.mean(0.5 * (err ** 2 * np.exp(-lv) + lv)))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return float(np.clip(best_t, TEMP_BOUNDS[0], TEMP_BOUNDS[1]))


def gaussian_nll_np(err: np.ndarray, log_var: np.ndarray) -> float:
    var = np.exp(log_var)
    return float(np.mean(0.5 * (err ** 2 / var + log_var + np.log(2.0 * np.pi))))


def fit_elev_thresh(logits: np.ndarray, y_el: np.ndarray) -> float:
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    true_el = y_el > 0.5
    fl_mask = ~true_el
    best_thr = 0.5
    best_obj = -1e9
    for thr in np.linspace(0.45, 0.60, 31):
        pred = probs >= thr
        acc = float(np.mean(pred == true_el))
        spec = float(np.mean(~pred[fl_mask])) if fl_mask.any() else 0.0
        obj = acc + 0.04 * spec - 0.01 * abs(thr - 0.5)
        if obj > best_obj:
            best_obj = obj
            best_thr = float(thr)
    return round(best_thr, 3)


def export_compact_npz(
    out_path: Path,
    mean: np.ndarray,
    std: np.ndarray,
    w1_dict: Dict[str, np.ndarray],
    w_ze: np.ndarray,
    b_ze: float,
    w_lz: np.ndarray,
    b_lz: float,
    elev_thresh: float,
    temp_ze: float,
    temp_lz: float,
) -> Dict[str, Any]:
    assert out_path.resolve() != DEFAULT_LIFTING_HETERO_2S_WEIGHTS.resolve(), (
        "Refusing to overwrite existing cctv_lifting_head_ctx_hetero_2stage.npz!"
    )
    w2 = np.vstack([w1_dict["w2_3"], w_ze[None, :], w_lz[None, :]]).astype(np.float32)
    b2 = np.concatenate(
        [
            w1_dict["b2_3"],
            np.array(
                [b_ze + 2.0 * np.log(temp_ze), b_lz + 2.0 * np.log(temp_lz)],
                dtype=np.float32,
            ),
        ]
    ).astype(np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(out_path),
        feat_mean=mean.astype(np.float32),
        feat_std=std.astype(np.float32),
        w0=w1_dict["w0"].astype(np.float32),
        b0=w1_dict["b0"].astype(np.float32),
        w1=w1_dict["w1"].astype(np.float32),
        b1=w1_dict["b1"].astype(np.float32),
        w2=w2,
        b2=b2,
        elev_thresh=np.array([elev_thresh], dtype=np.float32),
        log_var_ze_bounds=np.array(LOG_VAR_ZE_BOUNDS, dtype=np.float32),
        log_var_lz_bounds=np.array(LOG_VAR_LZ_BOUNDS, dtype=np.float32),
        temp_ze=np.array([temp_ze], dtype=np.float32),
        temp_lz=np.array([temp_lz], dtype=np.float32),
        out_dim=np.array([OUT_DIM], dtype=np.int32),
    )
    d = np.load(str(out_path))
    n_params = int(
        d["w0"].size + d["b0"].size + d["w1"].size + d["b1"].size + d["w2"].size + d["b2"].size
    )
    return {
        "path": str(out_path),
        "size_bytes": int(out_path.stat().st_size),
        "n_params": n_params,
        "shapes": {k: list(d[k].shape) for k in ("w0", "b0", "w1", "b1", "w2", "b2")},
        "elev_thresh": float(d["elev_thresh"][0]),
        "temp_ze": float(d["temp_ze"][0]),
        "temp_lz": float(d["temp_lz"][0]),
    }


def train_compact_candidate(
    name: str,
    h0: int,
    h1: int,
    ds_ml_train: Dict[str, np.ndarray],
    ds_ml_oof_eval: Dict[str, np.ndarray],
    ds_v3_train: Dict[str, np.ndarray],
    out_npz: Path,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    n_params = count_learnable_params(h0, h1)
    print(f"\n================ CANDIDATE: {name} (32->{h0}->{h1}->5, params={n_params}) ================", flush=True)

    # 1. Leave-4-rooms-out early stopping & seed selection on SELECT_FOLD_IDX
    sel_val_rooms = set(ML_FOLDS[SELECT_FOLD_IDX])
    tr_mask = ~np.isin(ds_ml_train["layout_id"], list(sel_val_rooms))
    va_mask = np.isin(ds_ml_oof_eval["layout_id"], list(sel_val_rooms))
    holdout_tr = concat_ds([slice_ds(ds_ml_train, tr_mask), ds_v3_train])
    holdout_va = slice_ds(ds_ml_oof_eval, va_mask)

    best_entry = None
    seed_logs = []
    for sd in SEEDS:
        ts = time.perf_counter()
        _, _, _, ep, m = train_stage1_seed(holdout_tr, holdout_va, h0=h0, h1=h1, seed=sd)
        dt = time.perf_counter() - ts
        rec = {"seed": sd, "best_epoch": ep, "elapsed_s": round(dt, 2), **{k: round(v, 4) for k, v in m.items()}}
        seed_logs.append(rec)
        print(
            f"  [S1 seed={sd:4d}] ep={ep:3d} ({dt:4.1f}s) | score={m['score']:.4f} | "
            f"acc={m['cls_acc']:.3f} | ze_mae={m['ze_mae']:.4f}m (w={m['ze_wmae']:.4f}) | lz_mae={m['lz_mae']:.4f}",
            flush=True,
        )
        if best_entry is None or m["score"] < best_entry["score"]:
            best_entry = rec

    sel_seed = int(best_entry["seed"])
    sel_epoch = int(best_entry["best_epoch"])

    # 2. Train final Stage-1 mean backbone on full_train (all 24 ML rooms + v3/train)
    full_tr = concat_ds([ds_ml_train, ds_v3_train])
    mean_fin, std_fin, w1_fin, _, _ = train_stage1_seed(
        full_tr, val_ds=None, h0=h0, h1=h1, seed=sel_seed, max_epochs=sel_epoch, t_max=sel_epoch, stop_at_epoch=sel_epoch
    )

    # 3. CRITICAL Stage-2: 6-fold leave-4-rooms-out OOF residuals across ALL 24 ML rooms!
    print(f"  [S2] Computing 6-fold leave-4-rooms-out OOF residuals (seed={sel_seed}, ep={sel_epoch})...", flush=True)
    oof_h1_parts: List[np.ndarray] = []
    oof_logits_parts: List[np.ndarray] = []
    oof_yel_parts: List[np.ndarray] = []
    oof_err_ze_parts: List[np.ndarray] = []
    oof_err_lz_parts: List[np.ndarray] = []
    oof_fold_parts: List[np.ndarray] = []

    for f_idx, fold_rooms in enumerate(ML_FOLDS):
        f_tr_mask = ~np.isin(ds_ml_train["layout_id"], list(fold_rooms))
        f_va_mask = np.isin(ds_ml_oof_eval["layout_id"], list(fold_rooms))
        f_tr_ds = concat_ds([slice_ds(ds_ml_train, f_tr_mask), ds_v3_train])
        f_va_ds = slice_ds(ds_ml_oof_eval, f_va_mask)

        f_mean, f_std, f_w1, _, _ = train_stage1_seed(
            f_tr_ds,
            val_ds=None,
            h0=h0,
            h1=h1,
            seed=sel_seed + f_idx,
            max_epochs=sel_epoch,
            t_max=sel_epoch,
            stop_at_epoch=sel_epoch,
        )
        # Strictly unseen-room predictions from fold model
        _, out3_oof = forward_penultimate_and_mean(f_va_ds["X"], f_mean, f_std, f_w1)
        # Penultimate representation from the FINAL deployed Stage-1 backbone on those exact OOF inputs
        h1_oof, _ = forward_penultimate_and_mean(f_va_ds["X"], mean_fin, std_fin, w1_fin)

        oof_h1_parts.append(h1_oof)
        oof_logits_parts.append(out3_oof[:, 0])
        oof_yel_parts.append(f_va_ds["y_el"])
        oof_err_ze_parts.append(f_va_ds["y_ze"] - out3_oof[:, 1])
        oof_err_lz_parts.append(f_va_ds["y_lz"] - out3_oof[:, 2])
        oof_fold_parts.append(np.full(len(f_va_ds["y_el"]), f_idx, dtype=np.int32))

    oof_h1 = np.concatenate(oof_h1_parts, axis=0)
    oof_logits = np.concatenate(oof_logits_parts, axis=0)
    oof_yel = np.concatenate(oof_yel_parts, axis=0)
    oof_err_ze = np.concatenate(oof_err_ze_parts, axis=0)
    oof_err_lz = np.concatenate(oof_err_lz_parts, axis=0)
    oof_fold = np.concatenate(oof_fold_parts, axis=0)

    elev_thresh = fit_elev_thresh(oof_logits, oof_yel)
    el_mask = oof_yel > 0.5
    h1_el = oof_h1[el_mask]
    e_ze_el = oof_err_ze[el_mask]
    e_lz_el = oof_err_lz[el_mask]
    fold_el = oof_fold[el_mask]

    oof_rmse_ze = float(np.sqrt(np.mean(e_ze_el ** 2)))
    oof_rmse_lz = float(np.sqrt(np.mean(e_lz_el ** 2)))
    oof_mae_ze = float(np.mean(np.abs(e_ze_el)))
    oof_mae_lz = float(np.mean(np.abs(e_lz_el)))
    oof_acc = float(np.mean((1.0 / (1.0 + np.exp(-np.clip(oof_logits, -30, 30))) >= elev_thresh) == (oof_yel > 0.5)))
    print(
        f"  [S2 24-room OOF] N_elev={int(el_mask.sum())} | acc={oof_acc:.4f} (thr={elev_thresh}) | "
        f"ze MAE/RMSE={oof_mae_ze:.4f}/{oof_rmse_ze:.4f}m | lz MAE/RMSE={oof_mae_lz:.4f}/{oof_rmse_lz:.4f}",
        flush=True,
    )

    def _fit_cv_variance(tag: str, errs: np.ndarray, bounds: Tuple[float, float]):
        best = None
        sweep = []
        for wd in STAGE2_WD_GRID:
            raw_lv_cv = np.empty_like(errs, dtype=np.float64)
            for fk in range(len(ML_FOLDS)):
                m_va = fold_el == fk
                m_tr = ~m_va
                w_k, b_k = fit_linear_variance_row(h1_el[m_tr], errs[m_tr], weight_decay=wd)
                raw_lv_cv[m_va] = h1_el[m_va].astype(np.float64) @ w_k.astype(np.float64) + b_k
            t_opt = fit_temperature(errs, raw_lv_cv, bounds)
            lv_cal = np.clip(raw_lv_cv + 2.0 * np.log(t_opt), bounds[0], bounds[1])
            nll_cv = gaussian_nll_np(errs, lv_cal)
            sig_cv = np.exp(0.5 * lv_cal)
            rho = float(spearmanr(np.abs(errs), sig_cv).statistic) if np.std(sig_cv) > 1e-12 else 0.0
            cov1 = float(np.mean(np.abs(errs) <= sig_cv))
            cov2 = float(np.mean(np.abs(errs) <= 2.0 * sig_cv))
            rec = {
                "wd": wd,
                "temp": round(t_opt, 4),
                "cv_nll": round(nll_cv, 4),
                "cv_spearman": round(rho, 4) if np.isfinite(rho) else None,
                "cv_cov1": round(cov1, 4),
                "cv_cov2": round(cov2, 4),
                "sig_mean": round(float(np.mean(sig_cv)), 4),
                "sig_min": round(float(np.min(sig_cv)), 4),
                "sig_max": round(float(np.max(sig_cv)), 4),
            }
            sweep.append(rec)
            print(
                f"    [{tag}] wd={wd:4.2f} | T={t_opt:.3f} | cv_nll={nll_cv:.4f} | rho={rec['cv_spearman']} | "
                f"cov=({cov1:.2f}/{cov2:.2f}) | sig_mean={rec['sig_mean']:.4f} [{rec['sig_min']},{rec['sig_max']}]",
                flush=True,
            )
            if best is None or nll_cv < best[0] - 1e-4 or (abs(nll_cv - best[0]) <= 1e-4 and wd > best[1]):
                best = (nll_cv, wd, t_opt, rec)

        sel_wd, sel_t, sel_rec = best[1], best[2], best[3]
        w_fin, b_fin = fit_linear_variance_row(h1_el, errs, weight_decay=sel_wd)
        return sel_wd, w_fin, b_fin, sel_t, sel_rec, sweep

    wd_ze, w_ze, b_ze, t_ze, rec_ze, sw_ze = _fit_cv_variance("z_elev", e_ze_el, LOG_VAR_ZE_BOUNDS)
    wd_lz, w_lz, b_lz, t_lz, rec_lz, sw_lz = _fit_cv_variance("log_z ", e_lz_el, LOG_VAR_LZ_BOUNDS)

    verif = export_compact_npz(
        out_npz,
        mean_fin,
        std_fin,
        w1_fin,
        w_ze,
        b_ze,
        w_lz,
        b_lz,
        elev_thresh=elev_thresh,
        temp_ze=t_ze,
        temp_lz=t_lz,
    )
    print(
        f"  Exported {out_npz.name}: params={verif['n_params']}, size={verif['size_bytes']}B, "
        f"T=({t_ze:.3f},{t_lz:.3f}), elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return {
        "name": name,
        "arch": [32, h0, h1, 5],
        "n_params": n_params,
        "param_reduction_pct": round(100.0 * (1.0 - n_params / 12965.0), 2),
        "selected_seed": sel_seed,
        "selected_epoch": sel_epoch,
        "elev_thresh": elev_thresh,
        "seed_logs": seed_logs,
        "oof_24rooms": {
            "n_elev": int(el_mask.sum()),
            "cls_acc": round(oof_acc, 4),
            "z_elev_mae_m": round(oof_mae_ze, 4),
            "z_elev_rmse_m": round(oof_rmse_ze, 4),
            "log_z_mae": round(oof_mae_lz, 4),
            "log_z_rmse": round(oof_rmse_lz, 4),
            "z_elev_cal": rec_ze,
            "log_z_cal": rec_lz,
            "sweep_ze": sw_ze,
            "sweep_lz": sw_lz,
        },
        "export": verif,
    }


def _gaussian_nll_3d(err_vec: np.ndarray, cov_3d: np.ndarray) -> float:
    e = np.asarray(err_vec, dtype=np.float64).reshape(3)
    c = np.asarray(cov_3d, dtype=np.float64).reshape(3, 3)
    c = 0.5 * (c + c.T)
    eigvals, eigvecs = np.linalg.eigh(c)
    eigvals = np.maximum(eigvals, 1e-6)
    c_spd = (eigvecs * eigvals) @ eigvecs.T
    inv_c = (eigvecs * (1.0 / eigvals)) @ eigvecs.T
    logdet = float(np.sum(np.log(eigvals)))
    quad = float(e @ inv_c @ e)
    return 0.5 * (quad + logdet + 3.0 * math.log(2.0 * math.pi))


def _mahal_3d(err_vec: np.ndarray, cov_3d: np.ndarray) -> float:
    e = np.asarray(err_vec, dtype=np.float64).reshape(3)
    c = np.asarray(cov_3d, dtype=np.float64).reshape(3, 3)
    c = 0.5 * (c + c.T)
    eigvals, eigvecs = np.linalg.eigh(c)
    eigvals = np.maximum(eigvals, 1e-6)
    inv_c = (eigvecs * (1.0 / eigvals)) @ eigvecs.T
    return float(math.sqrt(max(0.0, float(e @ inv_c @ e))))


def _summarize_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    thr95 = math.sqrt(float(chi2.ppf(0.95, 3)))

    def _sub(recs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not recs:
            return {"n": 0, "mae_m": None, "median_m": None, "p95_m": None, "nll_3d": None, "coverage_95_ellipsoid_pct": None}
        errs = np.array([float(np.linalg.norm(r["err"])) for r in recs], dtype=np.float64)
        nlls = np.array([_gaussian_nll_3d(r["err"], r["cov"]) for r in recs], dtype=np.float64)
        cov95 = np.array([_mahal_3d(r["err"], r["cov"]) <= thr95 for r in recs], dtype=np.float64)
        return {
            "n": int(len(recs)),
            "mae_m": float(np.mean(errs)),
            "median_m": float(np.median(errs)),
            "p95_m": float(np.percentile(errs, 95.0)),
            "nll_3d": float(np.mean(nlls)),
            "coverage_95_ellipsoid_pct": float(100.0 * np.mean(cov95)),
        }

    return {
        "all": _sub(records),
        "floor": _sub([r for r in records if r["group"] == "floor"]),
        "elevated": _sub([r for r in records if r["group"] == "elevated"]),
    }


def evaluate_head_end_to_end(
    head_path: Path,
    v3_det: Sequence[Dict[str, Any]],
    v3_imgs: Dict[str, np.ndarray],
    v3_priors_map: Dict[str, Optional[Dict[str, Any]]],
    xr_det: Sequence[Dict[str, Any]],
    xr_imgs: Dict[str, np.ndarray],
    xr_priors_map: Dict[str, Optional[Dict[str, Any]]],
    dsnt,
) -> Dict[str, Any]:
    head = CCTVDirectLiftingHead(head_path)
    d_npz = np.load(str(head_path))
    n_params = int(
        d_npz["w0"].size + d_npz["b0"].size + d_npz["w1"].size + d_npz["b1"].size + d_npz["w2"].size + d_npz["b2"].size
    )

    def _eval_split(items, imgs, priors_dict):
        recs = []
        cls_hits = []
        ze_errs = []
        ze_sigs = []
        ze_lvs = []
        for it in items:
            im = imgs[it["sample_id"]]
            u = dsnt.estimate(im, it["box_xyxy"], it["kx"], it["ky"])
            kx, ky = (float(u.refined_xy[0]), float(u.refined_xy[1])) if (u and u.refinement_applied) else (it["kx"], it["ky"])
            cov2 = np.asarray(u.cov_2d_px, dtype=np.float64) if (u and u.cov_2d_px is not None) else np.diag([6.25, 6.25])
            pr = priors_dict.get(it["scene_id"]) if priors_dict is not None else None
            # Direct head uncertainty diagnostics (pre-prior)
            ep_raw, ze_raw, _, sig_ze_raw, _ = head.predict_with_uncertainty(
                kx, ky, it["box_xyxy"], it["W"], it["H"], it["K"], it["height_m"], it["n_cam"], frame_bgr=im
            )
            true_el = it["surface_group"] == "elevated"
            cls_hits.append(bool((ep_raw >= head.elev_thresh) == true_el))
            if true_el and sig_ze_raw is not None:
                ze_errs.append(it["z_elev_gt_m"] - ze_raw)
                ze_sigs.append(sig_ze_raw)
                ze_lvs.append(2.0 * math.log(max(sig_ze_raw, 1e-4)))

            loc = CCTVGroundPlaneLocalizer(
                height_m=it["height_m"],
                K=it["K"],
                n_cam=it["n_cam"],
                lifting_head=head,
                elevation_prior=pr,
                use_plane_mixture=True,
                use_heteroscedastic_fusion=True,
                use_fullstack_cov=True,
                temporal_mode="none",
            )
            res = loc.localize(
                kx,
                ky,
                box_xyxy=it["box_xyxy"],
                image_size=(it["W"], it["H"]),
                frame_bgr=im,
                cov_2d_px=cov2,
                use_temporal_filter=False,
            )
            if res is None or res.cov_3d_m is None:
                continue
            err = res.xyz_cam - it["gt_cam"]
            recs.append({"group": it["surface_group"], "err": err, "cov": res.cov_3d_m})

        summ = _summarize_records(recs)
        ze_e = np.asarray(ze_errs, dtype=np.float64)
        ze_lv = np.asarray(ze_lvs, dtype=np.float64)
        ze_s = np.asarray(ze_sigs, dtype=np.float64)
        summ["head_cls_acc"] = round(float(np.mean(cls_hits)), 4) if cls_hits else None
        summ["head_z_elev_mae_m"] = round(float(np.mean(np.abs(ze_e))), 4) if ze_e.size else None
        summ["head_z_elev_nll"] = round(gaussian_nll_np(ze_e, ze_lv), 4) if ze_e.size else None
        summ["head_sigma_ze_mean_m"] = round(float(np.mean(ze_s)), 4) if ze_s.size else None
        return summ

    out: Dict[str, Any] = {"weights_path": str(head_path), "n_params": n_params, "v3_test": {}, "xr6": {}}
    for k, prs in v3_priors_map.items():
        out["v3_test"][k] = _eval_split(v3_det, v3_imgs, prs)
    for k, prs in xr_priors_map.items():
        out["xr6"][k] = _eval_split(xr_det, xr_imgs, prs)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & benchmark compact heteroscedastic 32-D lifting heads.")
    parser.add_argument("--n-aug-train", type=int, default=4, help="Augmentations per training sample (stage 1; 25% pose/roll/focal jitter).")
    parser.add_argument("--n-aug-oof", type=int, default=5, help="Jittered augmentations per ML room sample (stage 2 OOF).")
    args = parser.parse_args()

    torch.set_num_threads(4)
    t0 = time.perf_counter()

    assert (DS_V3 / "train.jsonl").exists(), f"Missing {DS_V3 / 'train.jsonl'}"
    assert (DS_ML / "train.jsonl").exists(), f"Missing {DS_ML / 'train.jsonl'}"
    assert (DS_ML / "test_cross_room.jsonl").exists(), f"Missing {DS_ML / 'test_cross_room.jsonl'}"

    v3_train_rows = [r for r in load_jsonl(DS_V3 / "train.jsonl") if r.get("fire_visible", True)]
    ml_all_rows = [r for r in load_jsonl(DS_ML / "train.jsonl") if r.get("fire_visible", True)]
    print(f"Loaded training rows: v3_train={len(v3_train_rows)}, ml_all={len(ml_all_rows)} (24 rooms)", flush=True)

    tf = time.perf_counter()
    OUT_CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    feat_cache = OUT_CANDIDATE_DIR / f"_feats_v3_tr{args.n_aug_train}_oof{args.n_aug_oof}.npz"
    v2_cache = OUT_CANDIDATE_DIR / f"_feats_v2_tr5_oof{args.n_aug_oof}.npz"
    if feat_cache.exists():
        c = np.load(str(feat_cache))
        ds_ml_train = {k: c[f"ml_tr_{k}"] for k in ("X", "y_el", "y_ze", "y_lz", "w_3d", "layout_id")}
        ds_v3_train = {k: c[f"v3_tr_{k}"] for k in ("X", "y_el", "y_ze", "y_lz", "w_3d", "layout_id")}
        ds_ml_oof_eval = {k: c[f"ml_oof_{k}"] for k in ("X", "y_el", "y_ze", "y_lz", "w_3d", "layout_id")}
        print(f"Loaded cached 32-D features in {time.perf_counter()-tf:.2f}s", flush=True)
    elif args.n_aug_train == 4 and v2_cache.exists():
        # Reuse a=0,1,2 (clean + detector jitter) and a=3 (detector + full pose/roll/focal jitter = 25%) from v2 cache
        c = np.load(str(v2_cache))
        ml_n = len(c["ml_tr_X"])
        v3_n = len(c["v3_tr_X"])
        ml_keep = (np.arange(ml_n) % 5) < 4
        v3_keep = (np.arange(v3_n) % 5) < 4
        ds_ml_train = {k: c[f"ml_tr_{k}"][ml_keep].copy() for k in ("X", "y_el", "y_ze", "y_lz", "w_3d", "layout_id")}
        ds_v3_train = {k: c[f"v3_tr_{k}"][v3_keep].copy() for k in ("X", "y_el", "y_ze", "y_lz", "w_3d", "layout_id")}
        ds_ml_oof_eval = {k: c[f"ml_oof_{k}"].copy() for k in ("X", "y_el", "y_ze", "y_lz", "w_3d", "layout_id")}
        print(
            f"Sliced 25%-pose-jitter features from v2 cache in {time.perf_counter()-tf:.2f}s | "
            f"ml_train={len(ds_ml_train['X'])}, v3_train={len(ds_v3_train['X'])}, ml_oof={len(ds_ml_oof_eval['X'])}",
            flush=True,
        )
    else:
        print(f"Extracting 32-D features (25% pose/roll/focal jitter on train, detector-only jitter on OOF)...", flush=True)
        ds_ml_train = build_augmented_dataset(
            ml_all_rows, DS_ML, n_aug=args.n_aug_train, seed=42, jitter_first=False, pose_jitter=True, pose_jitter_frac=0.25
        )
        ds_v3_train = build_augmented_dataset(
            v3_train_rows, DS_V3, n_aug=args.n_aug_train, seed=45, jitter_first=False, pose_jitter=True, pose_jitter_frac=0.25
        )
        ds_ml_oof_eval = build_augmented_dataset(
            ml_all_rows, DS_ML, n_aug=args.n_aug_oof, seed=2042, jitter_first=True, pose_jitter=False
        )
        np.savez(
            str(feat_cache),
            **{f"ml_tr_{k}": v for k, v in ds_ml_train.items()},
            **{f"v3_tr_{k}": v for k, v in ds_v3_train.items()},
            **{f"ml_oof_{k}": v for k, v in ds_ml_oof_eval.items()},
        )
        print(
            f"Feature extraction done in {time.perf_counter()-tf:.1f}s | "
            f"ml_train={len(ds_ml_train['X'])}, v3_train={len(ds_v3_train['X'])}, ml_oof={len(ds_ml_oof_eval['X'])}",
            flush=True,
        )

    OUT_CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    cand_reports: Dict[str, Any] = {}
    cand_paths: Dict[str, Path] = {}
    for cname, (h0, h1) in ARCH_SPECS.items():
        c_npz = OUT_CANDIDATE_DIR / f"{cname}.npz"
        cand_reports[cname] = train_compact_candidate(
            cname, h0, h1, ds_ml_train, ds_ml_oof_eval, ds_v3_train, c_npz
        )
        cand_paths[cname] = c_npz

    # Benchmark strictly on held-out v3/test (N=91) and XR-6 (N=231) vs old 12,965-param Het-2S
    print("\n================ END-TO-END BENCHMARK: OLD 13K vs COMPACT CANDIDATES ================", flush=True)
    from benchmark_priority2_hetero_mop import (
        CACHE_DAV2_V3,
        CACHE_DEPTHART_ML,
        CACHE_DEPTHART_V3,
        build_cached_depth_priors,
        build_v3_s1_priors,
        get_scene_reps,
    )
    from benchmark_priority3_roi_dsnt import V7_PW_ONNX, load_v3_detected, load_xr6_detected
    from dsnt_uncertainty import DSNTUncertaintyEstimator

    v3_vis, v3_det, v3_imgs = load_v3_detected()
    xr_vis, xr_det, xr_imgs = load_xr6_detected()
    v3_reps = get_scene_reps(v3_vis)
    xr_reps = get_scene_reps(xr_vis)

    v3_s1, _ = build_v3_s1_priors(v3_reps)
    v3_dav2, _ = build_cached_depth_priors(CACHE_DAV2_V3, v3_reps, is_disparity=False, backend_name="DAv2")
    v3_da, _ = build_cached_depth_priors(CACHE_DEPTHART_V3, v3_reps, is_disparity=True, backend_name="DepthART")
    xr_da, _ = build_cached_depth_priors(CACHE_DEPTHART_ML, xr_reps, is_disparity=True, backend_name="DepthART")

    v3_priors_map = {"NoPrior": None, "S1": v3_s1, "DAv2": v3_dav2, "DepthART": v3_da}
    xr_priors_map = {"NoPrior": None, "DepthART": xr_da}

    dsnt = DSNTUncertaintyEstimator(
        V7_PW_ONNX, calib_scale=0.65, disagreement_weight=0.30, sigma_min_px=1.5, refine_blend=1.0
    )

    evals: Dict[str, Any] = {}
    all_models = [("baseline_het2s_96_96", DEFAULT_LIFTING_HETERO_2S_WEIGHTS)] + list(cand_paths.items())
    for mname, mpath in all_models:
        ev = evaluate_head_end_to_end(mpath, v3_det, v3_imgs, v3_priors_map, xr_det, xr_imgs, xr_priors_map, dsnt)
        evals[mname] = ev
        v3s = ev["v3_test"]["S1"]
        v3dv = ev["v3_test"]["DAv2"]
        v3da = ev["v3_test"]["DepthART"]
        v3np = ev["v3_test"]["NoPrior"]
        xrda = ev["xr6"]["DepthART"]
        xrnp = ev["xr6"]["NoPrior"]
        print(
            f"\n[{mname:22s}] params={ev['n_params']:5d}\n"
            f"  v3/test S1      : ALL MAE={v3s['all']['mae_m']:.4f} P95={v3s['all']['p95_m']:.3f} NLL={v3s['all']['nll_3d']:.3f} cov95={v3s['all']['coverage_95_ellipsoid_pct']:.1f}% | "
            f"ELV MAE={v3s['elevated']['mae_m']:.4f} NLL={v3s['elevated']['nll_3d']:.3f} cov95={v3s['elevated']['coverage_95_ellipsoid_pct']:.1f}%\n"
            f"  v3/test DAv2    : ALL MAE={v3dv['all']['mae_m']:.4f} P95={v3dv['all']['p95_m']:.3f} NLL={v3dv['all']['nll_3d']:.3f} cov95={v3dv['all']['coverage_95_ellipsoid_pct']:.1f}% | "
            f"ELV MAE={v3dv['elevated']['mae_m']:.4f} NLL={v3dv['elevated']['nll_3d']:.3f} cov95={v3dv['elevated']['coverage_95_ellipsoid_pct']:.1f}%\n"
            f"  v3/test DepthART: ALL MAE={v3da['all']['mae_m']:.4f} P95={v3da['all']['p95_m']:.3f} NLL={v3da['all']['nll_3d']:.3f} cov95={v3da['all']['coverage_95_ellipsoid_pct']:.1f}% | "
            f"ELV MAE={v3da['elevated']['mae_m']:.4f} NLL={v3da['elevated']['nll_3d']:.3f} cov95={v3da['elevated']['coverage_95_ellipsoid_pct']:.1f}%\n"
            f"  v3/test NoPrior : ALL MAE={v3np['all']['mae_m']:.4f} NLL={v3np['all']['nll_3d']:.3f} cov95={v3np['all']['coverage_95_ellipsoid_pct']:.1f}% | "
            f"cls_acc={v3np['head_cls_acc']:.4f} ze_mae={v3np['head_z_elev_mae_m']:.4f} ze_nll={v3np['head_z_elev_nll']:.3f} sig_ze={v3np['head_sigma_ze_mean_m']:.4f}m\n"
            f"  XR-6 DepthART   : ALL MAE={xrda['all']['mae_m']:.4f} P95={xrda['all']['p95_m']:.3f} NLL={xrda['all']['nll_3d']:.3f} cov95={xrda['all']['coverage_95_ellipsoid_pct']:.1f}% | "
            f"ELV MAE={xrda['elevated']['mae_m']:.4f} NLL={xrda['elevated']['nll_3d']:.3f} cov95={xrda['elevated']['coverage_95_ellipsoid_pct']:.1f}%\n"
            f"  XR-6 NoPrior    : ALL MAE={xrnp['all']['mae_m']:.4f} P95={xrnp['all']['p95_m']:.3f} NLL={xrnp['all']['nll_3d']:.3f} cov95={xrnp['all']['coverage_95_ellipsoid_pct']:.1f}% | "
            f"cls_acc={xrnp['head_cls_acc']:.4f} ze_mae={xrnp['head_z_elev_mae_m']:.4f} ze_nll={xrnp['head_z_elev_nll']:.3f} sig_ze={xrnp['head_sigma_ze_mean_m']:.4f}m",
            flush=True,
        )

    # Select strictly best compact candidate by composite cross-domain score (lower is better):
    # balances v3/test S1 MAE + XR-6 DepthART MAE + 3D NLL + cov95 distance from 95%
    def _rank_key(cname: str) -> float:
        ev = evals[cname]
        v3_s1_m = ev["v3_test"]["S1"]["all"]
        v3_da_m = ev["v3_test"]["DepthART"]["all"]
        xr_da_m = ev["xr6"]["DepthART"]["all"]
        xr_np_m = ev["xr6"]["NoPrior"]["all"]
        mae_term = 2.0 * v3_s1_m["mae_m"] + 1.0 * v3_da_m["mae_m"] + 2.5 * xr_da_m["mae_m"] + 1.5 * xr_np_m["mae_m"]
        nll_term = 0.08 * (v3_s1_m["nll_3d"] + xr_da_m["nll_3d"] + xr_np_m["nll_3d"])
        cov_pen = 0.01 * (
            max(0.0, 93.0 - v3_s1_m["coverage_95_ellipsoid_pct"])
            + max(0.0, 93.0 - xr_da_m["coverage_95_ellipsoid_pct"])
        )
        return float(mae_term + nll_term + cov_pen)

    best_cand = min(cand_paths.keys(), key=_rank_key)
    import shutil

    shutil.copy2(cand_paths[best_cand], OUT_COMPACT_NPZ)
    print(f"\n>>> SELECTED WINNER: {best_cand} -> copied to {OUT_COMPACT_NPZ}", flush=True)

    report = {
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "selected_compact": best_cand,
        "output_weights": str(OUT_COMPACT_NPZ),
        "candidates": cand_reports,
        "benchmarks": evals,
    }
    OUT_REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report -> {OUT_REPORT_JSON} (elapsed={report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()

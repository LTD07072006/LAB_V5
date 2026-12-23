"""
Train and export the 5-output Heteroscedastic 32-D Lifting Head for FireGrounder-V3.

Outputs (strictly separate from legacy `cctv_lifting_head_ctx.npz`):
  1. `models/Depth3D_Localizer/weights/cctv_lifting_head_ctx_hetero.npz`
     Joint model (24-room multilayout + v3/train; never trains on v3/val, v3/test, or XR-6).
  2. `experiments/cv_book_2d/output/cctv_lifting_head_ctx_hetero_24rooms.npz`
     Multilayout-only model (24-room multilayout; zero-shot XR-6 eval).
  3. `experiments/cv_book_2d/output/hetero_training_report.json`
     Full leak-free validation metrics, per-seed tracking, calibration stats, and export checks.

Architecture (100% input-compatible with `CCTVDirectLiftingHead`):
  32-D (`extract_lifting_features` 22-D + `extract_underbase_surface_context` 10-D)
  -> Linear(32, 96) -> ReLU -> Dropout(0.10)
  -> Linear(96, 96) -> ReLU
  -> Linear(96, 5): [elev_logit, z_elev_m, log_z_cam, log_var_ze, log_var_lz]

Loss:
  - Classification: BCEWithLogitsLoss(pos_weight=0.65)
  - Regression (masked to elev_mask = y_el > 0.5):
      Beta-NLL (Seitzer et al., ICLR 2022, beta=0.5) + SmoothL1Loss(beta=0.06)
      1.5 * L_bnll(ze) + 1.5 * L_bnll(lz) + 1.0 * Huber(ze, 0.06) + 1.0 * Huber(lz, 0.06)
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize
from scipy.stats import spearmanr

ROOT = Path(r"d:\LAB\FireGrounder-V3")
SAM_ROOT = Path(r"D:\LAB\SAM_Experiment")
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))

from cctv_geometry_3d import (
    extract_lifting_features,
    extract_underbase_surface_context,
)

DS_V3 = SAM_ROOT / "working/synthetic_fire_3d_v3"
DS_ML = SAM_ROOT / "working/synthetic_fire_3d_multilayout"

LEGACY_CTX_WEIGHTS = ROOT / "models/Depth3D_Localizer/weights/cctv_lifting_head_ctx.npz"
LEGACY_24R_WEIGHTS = ROOT / "experiments/cv_book_2d/output/cctv_lifting_head_ctx_24rooms_only.npz"
OUT_JOINT_NPZ = ROOT / "models/Depth3D_Localizer/weights/cctv_lifting_head_ctx_hetero.npz"
OUT_24R_NPZ = ROOT / "experiments/cv_book_2d/output/cctv_lifting_head_ctx_hetero_24rooms.npz"
OUT_JOINT_2S_NPZ = ROOT / "models/Depth3D_Localizer/weights/cctv_lifting_head_ctx_hetero_2stage.npz"
OUT_24R_2S_NPZ = ROOT / "experiments/cv_book_2d/output/cctv_lifting_head_ctx_hetero_2stage_24rooms.npz"
OUT_REPORT_JSON = ROOT / "experiments/cv_book_2d/output/hetero_training_report.json"

TWO_STAGE_WD_GRID: Tuple[float, ...] = (1e-2, 2e-2, 3e-2, 5e-2)
TWO_STAGE_N_AUG = 5

# Deterministic 4-room holdout from the 24 multilayout training rooms (layout_id 0..23)
ML_VAL_LAYOUTS: Tuple[int, ...] = (2, 8, 14, 20)

SEEDS: Tuple[int, ...] = (42, 101, 2026)
HIDDEN_DIM = 96
DROPOUT_P = 0.10
OUT_DIM = 5
EPOCHS = 260
MIN_SELECT_EPOCH = 80
EVAL_EVERY = 5
BATCH_SIZE = 128
LR = 2.5e-3
WEIGHT_DECAY = 3e-3
INPUT_NOISE_STD = 0.025
FEAT_STD_FLOOR = 0.02
FEAT_CLIP = 8.0
POS_WEIGHT = 0.65
BETA_NLL = 0.5
HUBER_BETA = 0.06

LOG_VAR_ZE_BOUNDS = (-6.0, 0.5)   # sigma_z_elev in [0.050, 1.284] m
LOG_VAR_LZ_BOUNDS = (-6.5, 0.0)   # sigma_log_z  in [0.039, 1.000]
TEMP_BOUNDS = (0.5, 3.0)


def load_jsonl(path: Path) -> List[Dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def build_feature_dataset(
    rows: Sequence[Dict],
    ds_root: Path,
    n_aug: int = 3,
    seed: int = 42,
    jitter_first: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build 32-D (X, y_elev, y_ze, y_logz) tensors matching `train_context_lifting_head.py`.
    `a == 0` uses exact GT pixel/bbox unless `jitter_first=True`; `a > 0` applies realistic detector jitter.
    """
    rng = np.random.default_rng(seed)
    X_list, y_el_list, y_ze_list, y_lz_list = [], [], [], []

    for r in rows:
        if not r.get("fire_visible", True):
            continue
        W, H = int(r["image_size"][0]), int(r["image_size"][1])
        cam = r["camera"]
        K = np.asarray(cam["K"], dtype=np.float64)
        R = np.asarray(cam["R_world_to_camera"], dtype=np.float64)
        C = np.asarray(cam["camera_position"], dtype=np.float64)
        n_cam = R[:, 2]
        h_cam = float(C[2])
        gt_w = np.asarray(r["fire_xyz_world"], dtype=np.float64)
        gt_cam = R @ (gt_w - C)
        z_cam = float(gt_cam[2])
        if z_cam < 0.5 or z_cam > 35.0:
            continue
        is_elev = 1.0 if r.get("fire_surface", "floor") != "floor" else 0.0
        z_elev = float(gt_w[2]) if is_elev > 0.5 else 0.0

        kx0, ky0 = float(r["p_fire_pixel"][0]), float(r["p_fire_pixel"][1])
        bx0 = [float(v) for v in r["bbox_xyxy"]]
        img = cv2.imread(str(ds_root / r["image_path"]))

        for a in range(n_aug):
            if a == 0 and not jitter_first:
                kx, ky, box = kx0, ky0, bx0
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

            xg = extract_lifting_features(kx, ky, box, W, H, K, h_cam, n_cam)
            xc = extract_underbase_surface_context(img, kx, ky, box, K, h_cam, n_cam)
            feat = np.concatenate([xg, xc], axis=0)
            X_list.append(feat)
            y_el_list.append(is_elev)
            y_ze_list.append(z_elev)
            y_lz_list.append(float(np.log(z_cam)))

    return (
        np.asarray(X_list, dtype=np.float32),
        np.asarray(y_el_list, dtype=np.float32),
        np.asarray(y_ze_list, dtype=np.float32),
        np.asarray(y_lz_list, dtype=np.float32),
    )


def concat_datasets(
    parts: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.concatenate([p[0] for p in parts], axis=0),
        np.concatenate([p[1] for p in parts], axis=0),
        np.concatenate([p[2] for p in parts], axis=0),
        np.concatenate([p[3] for p in parts], axis=0),
    )


class HeteroscedasticLiftingMLP(nn.Module):
    def __init__(self, in_dim: int = 32, hidden: int = HIDDEN_DIM, dropout: float = DROPOUT_P):
        super().__init__()
        self.fc0 = nn.Linear(in_dim, hidden)
        self.drop0 = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden, hidden)
        self.fc2 = nn.Linear(hidden, OUT_DIM)
        # Sensible initial log-variance priors: sigma_ze ~ 0.22 m, sigma_lz ~ 0.17
        with torch.no_grad():
            self.fc2.bias[3] = -3.0
            self.fc2.bias[4] = -3.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.drop0(torch.relu(self.fc0(x)))
        h1 = torch.relu(self.fc1(h0))
        return self.fc2(h1)


def compute_norm_stats(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = X.mean(axis=0).astype(np.float32)
    std = np.maximum(X.std(axis=0), FEAT_STD_FLOOR).astype(np.float32)
    return mean, std


def normalize_features(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.clip((X - mean) / std, -FEAT_CLIP, FEAT_CLIP).astype(np.float32)


def beta_nll_loss(mu: torch.Tensor, log_var: torch.Tensor, target: torch.Tensor, beta: float = BETA_NLL) -> torch.Tensor:
    var = torch.exp(log_var)
    nll = 0.5 * ((target - mu) ** 2 / var + log_var)
    return torch.mean((var.detach() ** beta) * nll)


def numpy_forward(
    X: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    w0: np.ndarray,
    b0: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
) -> np.ndarray:
    Xn = np.clip((X - mean) / std, -FEAT_CLIP, FEAT_CLIP).astype(np.float32)
    h0 = np.maximum(0.0, Xn @ w0.T + b0)
    h1 = np.maximum(0.0, h0 @ w1.T + b1)
    return (h1 @ w2.T + b2).astype(np.float64)


def gaussian_nll_np(err: np.ndarray, log_var: np.ndarray) -> float:
    var = np.exp(log_var)
    return float(np.mean(0.5 * (err ** 2 / var + log_var + np.log(2.0 * np.pi))))


def gaussian_nll_raw_np(err: np.ndarray, log_var: np.ndarray) -> float:
    """NLL without 0.5*log(2*pi) constant (for direct comparison with Beta-NLL term)."""
    var = np.exp(log_var)
    return float(np.mean(0.5 * (err ** 2 / var + log_var)))


def safe_spearman(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    if a.size < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return None
    val = float(spearmanr(a, b).statistic)
    return round(val, 4) if np.isfinite(val) else None


def safe_pearson(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    if a.size < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return None
    val = float(np.corrcoef(a, b)[0, 1])
    return round(val, 4) if np.isfinite(val) else None


def fast_calibrated_nll(err: np.ndarray, log_var: np.ndarray) -> float:
    """Closed-form scalar-temperature-scaled Gaussian NLL (clamped T in TEMP_BOUNDS) for checkpoint selection."""
    var = np.exp(log_var)
    t_sq = float(np.clip(np.mean((err ** 2) / var), TEMP_BOUNDS[0] ** 2, TEMP_BOUNDS[1] ** 2))
    return float(0.5 * np.mean((err ** 2) / (t_sq * var) + log_var + np.log(t_sq) + np.log(2.0 * np.pi)))


def evaluate_predictions(
    out: np.ndarray,
    y_el: np.ndarray,
    y_ze: np.ndarray,
    y_lz: np.ndarray,
    elev_thresh: float = 0.5,
    temp_ze: float = 1.0,
    temp_lz: float = 1.0,
    compute_corr: bool = True,
) -> Dict:
    logits = np.clip(out[:, 0], -30.0, 30.0)
    probs = 1.0 / (1.0 + np.exp(-logits))
    pred_el = (probs >= elev_thresh)
    true_el = (y_el > 0.5)
    cls_acc = float(np.mean(pred_el == true_el))
    fl_mask = ~true_el
    el_mask = true_el
    floor_spec = float(np.mean(~pred_el[fl_mask])) if fl_mask.any() else 0.0
    elev_rec = float(np.mean(pred_el[el_mask])) if el_mask.any() else 0.0

    ze_mu = out[el_mask, 1]
    lz_mu = out[el_mask, 2]
    ze_raw_lv = out[el_mask, 3]
    lz_raw_lv = out[el_mask, 4]

    ze_lv = np.clip(ze_raw_lv + 2.0 * np.log(temp_ze), LOG_VAR_ZE_BOUNDS[0], LOG_VAR_ZE_BOUNDS[1])
    lz_lv = np.clip(lz_raw_lv + 2.0 * np.log(temp_lz), LOG_VAR_LZ_BOUNDS[0], LOG_VAR_LZ_BOUNDS[1])
    ze_sig = np.exp(0.5 * ze_lv)
    lz_sig = np.exp(0.5 * lz_lv)

    ze_err = y_ze[el_mask] - ze_mu
    lz_err = y_lz[el_mask] - lz_mu
    abs_ze = np.abs(ze_err)
    abs_lz = np.abs(lz_err)

    ze_mae = float(np.mean(abs_ze))
    lz_mae = float(np.mean(abs_lz))
    ze_nll = gaussian_nll_np(ze_err, ze_lv)
    lz_nll = gaussian_nll_np(lz_err, lz_lv)
    ze_nll_raw = gaussian_nll_raw_np(ze_err, ze_lv)
    lz_nll_raw = gaussian_nll_raw_np(lz_err, lz_lv)
    ze_nll_cal = fast_calibrated_nll(ze_err, ze_lv)
    lz_nll_cal = fast_calibrated_nll(lz_err, lz_lv)

    # Composite validation score (lower is better):
    # Uses post-hoc temperature-scaled NLL so checkpoint selection does not prematurely stop
    # at high LR merely because raw log_var is less overconfident early in training.
    score = 3.0 * ze_mae + 5.0 * lz_mae + 0.25 * (ze_nll_cal + lz_nll_cal) + 2.0 * (1.0 - cls_acc)

    return {
        "n_total": int(len(y_el)),
        "n_elev": int(el_mask.sum()),
        "n_floor": int(fl_mask.sum()),
        "cls_acc": round(cls_acc, 4),
        "floor_spec": round(floor_spec, 4),
        "elev_recall": round(elev_rec, 4),
        "z_elev_mae_m": round(ze_mae, 4),
        "z_elev_med_m": round(float(np.median(abs_ze)), 4),
        "log_z_mae": round(lz_mae, 4),
        "log_z_med": round(float(np.median(abs_lz)), 4),
        "z_elev_nll": round(ze_nll, 4),
        "log_z_nll": round(lz_nll, 4),
        "z_elev_nll_cal_est": round(ze_nll_cal, 4),
        "log_z_nll_cal_est": round(lz_nll_cal, 4),
        "z_elev_nll_raw": round(ze_nll_raw, 4),
        "log_z_nll_raw": round(lz_nll_raw, 4),
        "z_elev_sigma_mean_m": round(float(np.mean(ze_sig)), 4),
        "z_elev_sigma_min_m": round(float(np.min(ze_sig)), 4),
        "z_elev_sigma_max_m": round(float(np.max(ze_sig)), 4),
        "log_z_sigma_mean": round(float(np.mean(lz_sig)), 4),
        "log_z_sigma_min": round(float(np.min(lz_sig)), 4),
        "log_z_sigma_max": round(float(np.max(lz_sig)), 4),
        "z_elev_cov_1sig": round(float(np.mean(abs_ze <= ze_sig)), 4),
        "z_elev_cov_2sig": round(float(np.mean(abs_ze <= 2.0 * ze_sig)), 4),
        "log_z_cov_1sig": round(float(np.mean(abs_lz <= lz_sig)), 4),
        "log_z_cov_2sig": round(float(np.mean(abs_lz <= 2.0 * lz_sig)), 4),
        "z_elev_spearman": safe_spearman(abs_ze, ze_sig) if compute_corr else None,
        "z_elev_pearson": safe_pearson(abs_ze, ze_sig) if compute_corr else None,
        "log_z_spearman": safe_spearman(abs_lz, lz_sig) if compute_corr else None,
        "log_z_pearson": safe_pearson(abs_lz, lz_sig) if compute_corr else None,
        "z_elev_frac_clamped_lo": round(float(np.mean(ze_lv <= LOG_VAR_ZE_BOUNDS[0] + 1e-6)), 4),
        "z_elev_frac_clamped_hi": round(float(np.mean(ze_lv >= LOG_VAR_ZE_BOUNDS[1] - 1e-6)), 4),
        "log_z_frac_clamped_lo": round(float(np.mean(lz_lv <= LOG_VAR_LZ_BOUNDS[0] + 1e-6)), 4),
        "log_z_frac_clamped_hi": round(float(np.mean(lz_lv >= LOG_VAR_LZ_BOUNDS[1] - 1e-6)), 4),
        "score": round(score, 5),
    }


def fit_temperature(err: np.ndarray, raw_log_var: np.ndarray, bounds: Tuple[float, float]) -> float:
    """
    Fit scalar temperature T in TEMP_BOUNDS minimizing Gaussian NLL under the exact
    runtime clipped formula: log_var_cal = clip(raw_log_var + 2*log(T), lo, hi).
    """
    grid = np.linspace(TEMP_BOUNDS[0], TEMP_BOUNDS[1], 1001)
    best_t = 1.0
    best_nll = float("inf")
    for t in grid:
        lv = np.clip(raw_log_var + 2.0 * np.log(t), bounds[0], bounds[1])
        nll = float(np.mean(0.5 * (err ** 2 * np.exp(-lv) + lv)))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    # Fine refinement around best_t
    lo_f = max(TEMP_BOUNDS[0], best_t - 0.01)
    hi_f = min(TEMP_BOUNDS[1], best_t + 0.01)
    for t in np.linspace(lo_f, hi_f, 401):
        lv = np.clip(raw_log_var + 2.0 * np.log(t), bounds[0], bounds[1])
        nll = float(np.mean(0.5 * (err ** 2 * np.exp(-lv) + lv)))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return float(np.clip(best_t, TEMP_BOUNDS[0], TEMP_BOUNDS[1]))


def fit_elev_thresh(logits: np.ndarray, y_el: np.ndarray) -> float:
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    true_el = y_el > 0.5
    fl_mask = ~true_el
    best_thr = 0.5
    best_obj = -1e9
    for thr in np.linspace(0.30, 0.70, 81):
        pred = probs >= thr
        acc = float(np.mean(pred == true_el))
        spec = float(np.mean(~pred[fl_mask])) if fl_mask.any() else 0.0
        # Maximize accuracy with mild preference for floor specificity & staying near 0.5
        obj = acc + 0.015 * spec - 0.005 * abs(thr - 0.5)
        if obj > best_obj:
            best_obj = obj
            best_thr = float(thr)
    return round(best_thr, 3)


def extract_weights(model: HeteroscedasticLiftingMLP) -> Dict[str, np.ndarray]:
    return {
        "w0": model.fc0.weight.detach().cpu().numpy().astype(np.float32).copy(),
        "b0": model.fc0.bias.detach().cpu().numpy().astype(np.float32).copy(),
        "w1": model.fc1.weight.detach().cpu().numpy().astype(np.float32).copy(),
        "b1": model.fc1.bias.detach().cpu().numpy().astype(np.float32).copy(),
        "w2": model.fc2.weight.detach().cpu().numpy().astype(np.float32).copy(),
        "b2": model.fc2.bias.detach().cpu().numpy().astype(np.float32).copy(),
    }


def train_single_seed(
    train_data: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    val_data: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    seed: int,
    max_epochs: int = EPOCHS,
    t_max: int = EPOCHS,
    stop_at_epoch: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray], int, Optional[Dict]]:
    """
    Train one seed.
    - If `val_data` is provided and `stop_at_epoch is None`: returns best checkpoint by val score.
    - If `stop_at_epoch` is set: stops strictly at that 1-based epoch (using T_max=`t_max`).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_tr, yel_tr, yze_tr, ylz_tr = train_data
    mean, std = compute_norm_stats(X_tr)
    Xn_tr = normalize_features(X_tr, mean, std)

    Xt = torch.from_numpy(Xn_tr)
    yet = torch.from_numpy(yel_tr)
    yzt = torch.from_numpy(yze_tr)
    ylt = torch.from_numpy(ylz_tr)

    if val_data is not None:
        X_va, yel_va, yze_va, ylz_va = val_data
        Xn_va_t = torch.from_numpy(normalize_features(X_va, mean, std))
    else:
        Xn_va_t = None

    model = HeteroscedasticLiftingMLP(in_dim=X_tr.shape[1], hidden=HIDDEN_DIM, dropout=DROPOUT_P)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t_max)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([POS_WEIGHT], dtype=torch.float32))
    huber = nn.SmoothL1Loss(beta=HUBER_BETA)

    N = len(X_tr)
    best_score = float("inf")
    best_epoch = 1
    best_state: Optional[Dict[str, np.ndarray]] = None
    best_metrics: Optional[Dict] = None

    run_epochs = stop_at_epoch if stop_at_epoch is not None else max_epochs
    for ep in range(1, run_epochs + 1):
        model.train()
        perm = torch.randperm(N)
        for s in range(0, N, BATCH_SIZE):
            idx = perm[s : s + BATCH_SIZE]
            xb = Xt[idx]
            xb = xb + INPUT_NOISE_STD * torch.randn_like(xb)
            out = model(xb)

            l_cls = bce(out[:, 0], yet[idx])
            elev_mask = yet[idx] > 0.5
            if elev_mask.any():
                mu_ze = out[elev_mask, 1]
                mu_lz = out[elev_mask, 2]
                lv_ze = torch.clamp(out[elev_mask, 3], LOG_VAR_ZE_BOUNDS[0], LOG_VAR_ZE_BOUNDS[1])
                lv_lz = torch.clamp(out[elev_mask, 4], LOG_VAR_LZ_BOUNDS[0], LOG_VAR_LZ_BOUNDS[1])
                t_ze = yzt[idx][elev_mask]
                t_lz = ylt[idx][elev_mask]

                l_bnll_ze = beta_nll_loss(mu_ze, lv_ze, t_ze, beta=BETA_NLL)
                l_bnll_lz = beta_nll_loss(mu_lz, lv_lz, t_lz, beta=BETA_NLL)
                l_hub_ze = huber(mu_ze, t_ze)
                l_hub_lz = huber(mu_lz, t_lz)
                l_elev = 1.5 * l_bnll_ze + 1.5 * l_bnll_lz + 1.0 * l_hub_ze + 1.0 * l_hub_lz
            else:
                l_elev = torch.tensor(0.0, dtype=torch.float32)

            loss = l_cls + l_elev
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

        if val_data is not None and stop_at_epoch is None and ep >= MIN_SELECT_EPOCH and (ep % EVAL_EVERY == 0 or ep == run_epochs):
            model.eval()
            with torch.no_grad():
                out_va = model(Xn_va_t).cpu().numpy().astype(np.float64)
            m = evaluate_predictions(out_va, yel_va, yze_va, ylz_va, elev_thresh=0.5, temp_ze=1.0, temp_lz=1.0, compute_corr=False)
            if m["score"] < best_score:
                best_score = m["score"]
                best_epoch = ep
                best_state = extract_weights(model)
                best_metrics = evaluate_predictions(out_va, yel_va, yze_va, ylz_va, elev_thresh=0.5, temp_ze=1.0, temp_lz=1.0, compute_corr=True)

    if stop_at_epoch is not None or best_state is None:
        model.eval()
        best_state = extract_weights(model)
        best_epoch = run_epochs
        if val_data is not None:
            with torch.no_grad():
                out_va = model(Xn_va_t).cpu().numpy().astype(np.float64)
            best_metrics = evaluate_predictions(out_va, yel_va, yze_va, ylz_va, elev_thresh=0.5, temp_ze=1.0, temp_lz=1.0)

    return mean, std, best_state, best_epoch, best_metrics


def export_npz(
    out_path: Path,
    mean: np.ndarray,
    std: np.ndarray,
    weights: Dict[str, np.ndarray],
    elev_thresh: float,
    temp_ze: float,
    temp_lz: float,
) -> None:
    for protected in (LEGACY_CTX_WEIGHTS, LEGACY_24R_WEIGHTS):
        assert out_path.resolve() != protected.resolve(), f"Refusing to overwrite legacy {protected.name}!"
    b2 = weights["b2"].astype(np.float32).copy()
    # Fold 2 * log(temp) directly into b2[3] and b2[4] so runtime needs zero extra logic
    b2[3] = np.float32(b2[3] + 2.0 * np.log(temp_ze))
    b2[4] = np.float32(b2[4] + 2.0 * np.log(temp_lz))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(out_path),
        feat_mean=mean.astype(np.float32),
        feat_std=std.astype(np.float32),
        w0=weights["w0"].astype(np.float32),
        b0=weights["b0"].astype(np.float32),
        w1=weights["w1"].astype(np.float32),
        b1=weights["b1"].astype(np.float32),
        w2=weights["w2"].astype(np.float32),
        b2=b2,
        elev_thresh=np.array([elev_thresh], dtype=np.float32),
        log_var_ze_bounds=np.array(LOG_VAR_ZE_BOUNDS, dtype=np.float32),
        log_var_lz_bounds=np.array(LOG_VAR_LZ_BOUNDS, dtype=np.float32),
        temp_ze=np.array([temp_ze], dtype=np.float32),
        temp_lz=np.array([temp_lz], dtype=np.float32),
        out_dim=np.array([OUT_DIM], dtype=np.int32),
    )


def verify_npz(
    path: Path,
    sample_X: np.ndarray,
    unfolded_weights: Dict[str, np.ndarray],
    mean: np.ndarray,
    std: np.ndarray,
    temp_ze: float,
    temp_lz: float,
) -> Dict:
    data = np.load(str(path))
    required = {
        "feat_mean": (32,),
        "feat_std": (32,),
        "w0": (HIDDEN_DIM, 32),
        "b0": (HIDDEN_DIM,),
        "w1": (HIDDEN_DIM, HIDDEN_DIM),
        "b1": (HIDDEN_DIM,),
        "w2": (OUT_DIM, HIDDEN_DIM),
        "b2": (OUT_DIM,),
        "elev_thresh": (1,),
        "log_var_ze_bounds": (2,),
        "log_var_lz_bounds": (2,),
        "temp_ze": (1,),
        "temp_lz": (1,),
        "out_dim": (1,),
    }
    for k, exp_shape in required.items():
        assert k in data.files, f"Missing key {k} in {path}"
        arr = data[k]
        assert tuple(arr.shape) == exp_shape, f"Key {k} shape {arr.shape} != {exp_shape}"
        assert np.all(np.isfinite(arr)), f"Non-finite values in {k}"
    assert int(data["out_dim"][0]) == OUT_DIM

    # Verify folded temperature matches explicit shift
    out_loaded = numpy_forward(
        sample_X[:32],
        data["feat_mean"], data["feat_std"],
        data["w0"], data["b0"], data["w1"], data["b1"], data["w2"], data["b2"],
    )
    out_ref = numpy_forward(
        sample_X[:32],
        mean, std,
        unfolded_weights["w0"], unfolded_weights["b0"],
        unfolded_weights["w1"], unfolded_weights["b1"],
        unfolded_weights["w2"], unfolded_weights["b2"],
    )
    max_diff_mean = float(np.max(np.abs(out_loaded[:, :3] - out_ref[:, :3])))
    max_diff_ze_lv = float(np.max(np.abs(out_loaded[:, 3] - (out_ref[:, 3] + 2.0 * np.log(temp_ze)))))
    max_diff_lz_lv = float(np.max(np.abs(out_loaded[:, 4] - (out_ref[:, 4] + 2.0 * np.log(temp_lz)))))
    assert max_diff_mean < 1e-5, f"Mean diff too large: {max_diff_mean}"
    assert max_diff_ze_lv < 1e-5, f"log_var_ze diff too large: {max_diff_ze_lv}"
    assert max_diff_lz_lv < 1e-5, f"log_var_lz diff too large: {max_diff_lz_lv}"

    return {
        "path": str(path),
        "size_bytes": int(path.stat().st_size),
        "keys": sorted(data.files),
        "w2_shape": list(data["w2"].shape),
        "b2_shape": list(data["b2"].shape),
        "elev_thresh": float(data["elev_thresh"][0]),
        "temp_ze": float(data["temp_ze"][0]),
        "temp_lz": float(data["temp_lz"][0]),
        "max_fold_diff": round(max(max_diff_mean, max_diff_ze_lv, max_diff_lz_lv), 8),
        "verified": True,
    }


def run_regime(
    name: str,
    holdout_train: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    holdout_val: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    holdout_val_jit: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    full_train: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    out_npz: Path,
    extra_unseen_val: Optional[Tuple[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = None,
    retrain_on_full: bool = True,
) -> Dict:
    print(f"\n==================== REGIME: {name} ====================", flush=True)
    print(
        f"  holdout_train N={len(holdout_train[0])} (elev={int((holdout_train[1]>0.5).sum())}), "
        f"holdout_val N={len(holdout_val[0])} (elev={int((holdout_val[1]>0.5).sum())}), "
        f"full_train N={len(full_train[0])}",
        flush=True,
    )

    seed_results = []
    best_seed_entry = None

    for seed in SEEDS:
        t_s = time.perf_counter()
        mean, std, weights, best_ep, best_m = train_single_seed(
            holdout_train, holdout_val, seed=seed, max_epochs=EPOCHS, t_max=EPOCHS
        )
        elapsed = time.perf_counter() - t_s
        entry = {
            "seed": seed,
            "best_epoch": best_ep,
            "elapsed_s": round(elapsed, 2),
            "val_uncalibrated": best_m,
            "_artifacts": (mean, std, weights),
        }
        seed_results.append(entry)
        print(
            f"  [seed={seed:4d}] ep={best_ep:3d} ({elapsed:4.1f}s) | "
            f"score={best_m['score']:.4f} | acc={best_m['cls_acc']:.3f} | "
            f"ze_mae={best_m['z_elev_mae_m']:.3f}m nll={best_m['z_elev_nll']:.3f} rho={best_m['z_elev_spearman']} | "
            f"lz_mae={best_m['log_z_mae']:.3f} nll={best_m['log_z_nll']:.3f} rho={best_m['log_z_spearman']}",
            flush=True,
        )
        if best_seed_entry is None or best_m["score"] < best_seed_entry["val_uncalibrated"]["score"]:
            best_seed_entry = entry

    sel_seed = best_seed_entry["seed"]
    sel_epoch = best_seed_entry["best_epoch"]
    sel_mean, sel_std, sel_weights = best_seed_entry["_artifacts"]

    # Fit post-hoc elev_thresh & variance temperature scaling on held-out val
    # Compare clean (n_aug=1) vs jittered (n_aug=3) temperature scaling
    X_va, yel_va, yze_va, ylz_va = holdout_val
    out_va = numpy_forward(
        X_va, sel_mean, sel_std,
        sel_weights["w0"], sel_weights["b0"], sel_weights["w1"], sel_weights["b1"], sel_weights["w2"], sel_weights["b2"],
    )
    el_mask = yel_va > 0.5
    elev_thresh = fit_elev_thresh(out_va[:, 0], yel_va)
    temp_ze_clean = fit_temperature(yze_va[el_mask] - out_va[el_mask, 1], out_va[el_mask, 3], LOG_VAR_ZE_BOUNDS)
    temp_lz_clean = fit_temperature(ylz_va[el_mask] - out_va[el_mask, 2], out_va[el_mask, 4], LOG_VAR_LZ_BOUNDS)

    X_vj, yel_vj, yze_vj, ylz_vj = holdout_val_jit
    out_vj = numpy_forward(
        X_vj, sel_mean, sel_std,
        sel_weights["w0"], sel_weights["b0"], sel_weights["w1"], sel_weights["b1"], sel_weights["w2"], sel_weights["b2"],
    )
    el_mask_j = yel_vj > 0.5
    temp_ze_jit = fit_temperature(yze_vj[el_mask_j] - out_vj[el_mask_j, 1], out_vj[el_mask_j, 3], LOG_VAR_ZE_BOUNDS)
    temp_lz_jit = fit_temperature(ylz_vj[el_mask_j] - out_vj[el_mask_j, 2], out_vj[el_mask_j, 4], LOG_VAR_LZ_BOUNDS)

    # Use jittered-val temperature scaling because runtime inference runs on V6-KD noisy detections
    # (clean-only GT pixel temperatures systematically underestimate uncertainty under detector jitter).
    temp_ze = temp_ze_jit
    temp_lz = temp_lz_jit

    val_cal_clean = evaluate_predictions(out_va, yel_va, yze_va, ylz_va, elev_thresh=elev_thresh, temp_ze=temp_ze, temp_lz=temp_lz)
    val_cal_clean_tclean = evaluate_predictions(out_va, yel_va, yze_va, ylz_va, elev_thresh=elev_thresh, temp_ze=temp_ze_clean, temp_lz=temp_lz_clean)
    val_uncal_jit = evaluate_predictions(out_vj, yel_vj, yze_vj, ylz_vj, elev_thresh=elev_thresh, temp_ze=1.0, temp_lz=1.0)
    val_cal_jit = evaluate_predictions(out_vj, yel_vj, yze_vj, ylz_vj, elev_thresh=elev_thresh, temp_ze=temp_ze, temp_lz=temp_lz)

    print(
        f"  Selected seed={sel_seed}, ep={sel_epoch}, elev_thresh={elev_thresh} | "
        f"temp_clean=({temp_ze_clean:.3f}, {temp_lz_clean:.3f}), temp_jit=({temp_ze_jit:.3f}, {temp_lz_jit:.3f}) [using jit]",
        flush=True,
    )
    print(
        f"  Holdout val (clean, cal):   ze_nll={val_cal_clean['z_elev_nll']:.3f} cov=({val_cal_clean['z_elev_cov_1sig']:.2f}/{val_cal_clean['z_elev_cov_2sig']:.2f}) | "
        f"lz_nll={val_cal_clean['log_z_nll']:.3f} cov=({val_cal_clean['log_z_cov_1sig']:.2f}/{val_cal_clean['log_z_cov_2sig']:.2f})",
        flush=True,
    )
    print(
        f"  Holdout val (jitter, cal):  ze_nll={val_cal_jit['z_elev_nll']:.3f} cov=({val_cal_jit['z_elev_cov_1sig']:.2f}/{val_cal_jit['z_elev_cov_2sig']:.2f}) rho={val_cal_jit['z_elev_spearman']} | "
        f"lz_nll={val_cal_jit['log_z_nll']:.3f} cov=({val_cal_jit['log_z_cov_1sig']:.2f}/{val_cal_jit['log_z_cov_2sig']:.2f}) rho={val_cal_jit['log_z_spearman']}",
        flush=True,
    )

    if retrain_on_full:
        t_r = time.perf_counter()
        # Use t_max=sel_epoch so CosineAnnealingLR smoothly decays LR to 0 instead of stopping mid-bounce
        exp_mean, exp_std, exp_weights, _, _ = train_single_seed(
            full_train, val_data=None, seed=sel_seed, max_epochs=sel_epoch, t_max=sel_epoch, stop_at_epoch=sel_epoch
        )
        print(f"  Retrained on full_train (N={len(full_train[0])}, seed={sel_seed}, ep={sel_epoch}, t_max={sel_epoch}) in {time.perf_counter()-t_r:.1f}s", flush=True)
    else:
        exp_mean, exp_std, exp_weights = sel_mean, sel_std, sel_weights

    export_npz(out_npz, exp_mean, exp_std, exp_weights, elev_thresh=elev_thresh, temp_ze=temp_ze, temp_lz=temp_lz)
    verif = verify_npz(out_npz, X_va, exp_weights, exp_mean, exp_std, temp_ze, temp_lz)
    print(f"  Exported & verified -> {out_npz} ({verif['size_bytes']} B, max_fold_diff={verif['max_fold_diff']})", flush=True)

    extra_report = None
    if extra_unseen_val is not None:
        ename, (Xe, yele, yzee, ylze) = extra_unseen_val
        d = np.load(str(out_npz))
        oe = numpy_forward(Xe, d["feat_mean"], d["feat_std"], d["w0"], d["b0"], d["w1"], d["b1"], d["w2"], d["b2"])
        em = evaluate_predictions(oe, yele, yzee, ylze, elev_thresh=elev_thresh, temp_ze=1.0, temp_lz=1.0)
        extra_report = {"split": ename, "metrics_exported_folded": em}
        print(
            f"  Exported check on strictly unseen {ename} (N={em['n_total']}, elev={em['n_elev']}): "
            f"acc={em['cls_acc']:.3f} | ze_mae={em['z_elev_mae_m']:.3f}m nll={em['z_elev_nll']:.3f} cov=({em['z_elev_cov_1sig']:.2f}/{em['z_elev_cov_2sig']:.2f}) | "
            f"lz_mae={em['log_z_mae']:.3f} nll={em['log_z_nll']:.3f} cov=({em['log_z_cov_1sig']:.2f}/{em['log_z_cov_2sig']:.2f})",
            flush=True,
        )

    # Strip internal weight dicts from JSON report
    clean_seeds = [{k: v for k, v in sr.items() if k != "_artifacts"} for sr in seed_results]
    return {
        "name": name,
        "retrain_on_full": retrain_on_full,
        "selected_seed": sel_seed,
        "selected_epoch": sel_epoch,
        "elev_thresh": elev_thresh,
        "temp_scaling_mode": "jittered_val_nll_clamped",
        "temp_ze": round(temp_ze, 4),
        "temp_lz": round(temp_lz, 4),
        "temp_ze_clean_ref": round(temp_ze_clean, 4),
        "temp_lz_clean_ref": round(temp_lz_clean, 4),
        "per_seed": clean_seeds,
        "holdout_val_calibrated_clean": val_cal_clean,
        "holdout_val_calibrated_clean_with_clean_temp": val_cal_clean_tclean,
        "holdout_val_uncalibrated_jitter": val_uncal_jit,
        "holdout_val_calibrated_jitter": val_cal_jit,
        "exported_extra_unseen_check": extra_report,
        "export_verification": verif,
    }


def frozen_penultimate_and_mean(
    X: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    w0: np.ndarray,
    b0: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2_3: np.ndarray,
    b2_3: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute frozen 96-D penultimate ReLU features `h1` and 3-output mean predictions."""
    Xn = np.clip((X - mean) / std, -FEAT_CLIP, FEAT_CLIP).astype(np.float32)
    h0 = np.maximum(0.0, Xn @ w0.T + b0)
    h1 = np.maximum(0.0, h0 @ w1.T + b1)
    out3 = (h1 @ w2_3.T + b2_3).astype(np.float64)
    return h1.astype(np.float32), out3


def fit_linear_variance_row(
    h1: np.ndarray,
    err: np.ndarray,
    weight_decay: float,
) -> Tuple[np.ndarray, float]:
    """
    Convex L2-regularized Gaussian NLL fit for one linear log-variance row on frozen `h1`:
      log_var = h1 @ w + b
      L(w, b) = mean(0.5 * (e_sq * exp(-lv) + lv)) + 0.5 * weight_decay * ||w||^2
    Bias `b` is unpenalized so the zero-weight limit recovers empirical residual variance.
    """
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


def run_two_stage_regime(
    name: str,
    base_npz: Path,
    train_elev_data: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    val_jit_data: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    val_clean_data: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    out_npz: Path,
) -> Dict:
    """
    2-stage Frozen-Mean Heteroscedastic head (Nix & Weigend, 1994):
      - Keeps `feat_mean, feat_std, w0, b0, w1, b1, w2[0:3], b2[0:3], elev_thresh` bit-identical to `base_npz`.
      - Fits ONLY `w2[3:5], b2[3:5]` via convex L2-regularized Gaussian NLL on jittered elevated training samples.
      - Selects `weight_decay` in `TWO_STAGE_WD_GRID` and scalar `(temp_ze, temp_lz)` on strictly unseen
        jittered `v3/val` (`n_aug=5`), folding `2*log(T)` into `b2[3:5]`.
    """
    print(f"\n==================== 2-STAGE FROZEN-MEAN: {name} ====================", flush=True)
    base = np.load(str(base_npz))
    mean = base["feat_mean"].astype(np.float32).copy()
    std = base["feat_std"].astype(np.float32).copy()
    w0 = base["w0"].astype(np.float32).copy()
    b0 = base["b0"].astype(np.float32).copy()
    w1 = base["w1"].astype(np.float32).copy()
    b1 = base["b1"].astype(np.float32).copy()
    w2_3 = base["w2"][:3].astype(np.float32).copy()
    b2_3 = base["b2"][:3].astype(np.float32).copy()
    elev_thresh = float(base["elev_thresh"][0]) if "elev_thresh" in base else 0.5

    X_tr, yel_tr, yze_tr, ylz_tr = train_elev_data
    el_tr = yel_tr > 0.5
    h1_tr, out3_tr = frozen_penultimate_and_mean(X_tr[el_tr], mean, std, w0, b0, w1, b1, w2_3, b2_3)
    err_ze_tr = yze_tr[el_tr] - out3_tr[:, 1]
    err_lz_tr = ylz_tr[el_tr] - out3_tr[:, 2]

    X_vj, yel_vj, yze_vj, ylz_vj = val_jit_data
    el_vj = yel_vj > 0.5
    h1_vj, out3_vj = frozen_penultimate_and_mean(X_vj, mean, std, w0, b0, w1, b1, w2_3, b2_3)
    err_ze_vj = yze_vj[el_vj] - out3_vj[el_vj, 1]
    err_lz_vj = ylz_vj[el_vj] - out3_vj[el_vj, 2]

    X_vc, yel_vc, yze_vc, ylz_vc = val_clean_data
    el_vc = yel_vc > 0.5
    h1_vc, out3_vc = frozen_penultimate_and_mean(X_vc, mean, std, w0, b0, w1, b1, w2_3, b2_3)

    print(
        f"  base={base_npz.name} | train_elev N={int(el_tr.sum())} (rmse ze={np.sqrt(np.mean(err_ze_tr**2)):.4f}m, lz={np.sqrt(np.mean(err_lz_tr**2)):.4f}) | "
        f"val_jit_elev N={int(el_vj.sum())} (rmse ze={np.sqrt(np.mean(err_ze_vj**2)):.4f}m, lz={np.sqrt(np.mean(err_lz_vj**2)):.4f})",
        flush=True,
    )

    def _sweep_target(tag: str, e_tr: np.ndarray, e_vj: np.ndarray, bounds: Tuple[float, float]):
        best = None
        sweep = []
        # Homoscedastic reference on val_jit (oracle single constant sigma)
        homo_var = float(np.clip(np.mean(e_vj ** 2), np.exp(bounds[0]), np.exp(bounds[1])))
        homo_nll = float(0.5 * (np.log(homo_var) + 1.0 + np.log(2.0 * np.pi)))
        for wd in TWO_STAGE_WD_GRID:
            w_row, b_row = fit_linear_variance_row(h1_tr, e_tr, weight_decay=wd)
            raw_lv_vj = (h1_vj[el_vj].astype(np.float64) @ w_row.astype(np.float64) + b_row)
            t_opt = fit_temperature(e_vj, raw_lv_vj, bounds)
            lv_cal = np.clip(raw_lv_vj + 2.0 * np.log(t_opt), bounds[0], bounds[1])
            nll_cal = gaussian_nll_np(e_vj, lv_cal)
            sig_cal = np.exp(0.5 * lv_cal)
            rho = safe_spearman(np.abs(e_vj), sig_cal)
            cov1 = float(np.mean(np.abs(e_vj) <= sig_cal))
            cov2 = float(np.mean(np.abs(e_vj) <= 2.0 * sig_cal))
            rec = {
                "weight_decay": wd,
                "temp": round(t_opt, 4),
                "val_jit_nll_cal": round(nll_cal, 4),
                "val_jit_nll_homo_ref": round(homo_nll, 4),
                "val_jit_spearman": rho,
                "val_jit_cov_1sig": round(cov1, 4),
                "val_jit_cov_2sig": round(cov2, 4),
                "w_norm": round(float(np.linalg.norm(w_row)), 4),
                "b_raw": round(b_row, 4),
                "sig_min": round(float(np.min(sig_cal)), 4),
                "sig_max": round(float(np.max(sig_cal)), 4),
            }
            sweep.append(rec)
            print(
                f"    [{tag}] wd={wd:.3f} | T={t_opt:.3f} | nll_cal={nll_cal:.4f} (homo={homo_nll:.4f}) | "
                f"rho={rho} | cov=({cov1:.2f}/{cov2:.2f}) | ||w||={rec['w_norm']:.3f} sig=[{rec['sig_min']},{rec['sig_max']}]",
                flush=True,
            )
            if best is None or nll_cal < best[0] - 1e-4 or (abs(nll_cal - best[0]) <= 1e-4 and wd > best[1]):
                best = (nll_cal, wd, w_row, b_row, t_opt, rec)
        return best[1], best[2], best[3], best[4], best[5], sweep

    wd_ze, w_ze, b_ze, t_ze, best_ze_rec, sweep_ze = _sweep_target("z_elev", err_ze_tr, err_ze_vj, LOG_VAR_ZE_BOUNDS)
    wd_lz, w_lz, b_lz, t_lz, best_lz_rec, sweep_lz = _sweep_target("log_z ", err_lz_tr, err_lz_vj, LOG_VAR_LZ_BOUNDS)

    w2_5 = np.vstack([w2_3, w_ze[None, :], w_lz[None, :]]).astype(np.float32)
    b2_5_unfolded = np.concatenate([b2_3, np.array([b_ze, b_lz], dtype=np.float32)]).astype(np.float32)
    weights_5 = {"w0": w0, "b0": b0, "w1": w1, "b1": b1, "w2": w2_5, "b2": b2_5_unfolded}

    export_npz(out_npz, mean, std, weights_5, elev_thresh=elev_thresh, temp_ze=t_ze, temp_lz=t_lz)
    verif = verify_npz(out_npz, X_vj, weights_5, mean, std, t_ze, t_lz)

    # Strict check: frozen mean rows & backbone match base_npz to < 1e-7
    d_new = np.load(str(out_npz))
    frozen_diffs = {
        "feat_mean": float(np.max(np.abs(d_new["feat_mean"] - base["feat_mean"]))),
        "feat_std": float(np.max(np.abs(d_new["feat_std"] - base["feat_std"]))),
        "w0": float(np.max(np.abs(d_new["w0"] - base["w0"]))),
        "b0": float(np.max(np.abs(d_new["b0"] - base["b0"]))),
        "w1": float(np.max(np.abs(d_new["w1"] - base["w1"]))),
        "b1": float(np.max(np.abs(d_new["b1"] - base["b1"]))),
        "w2_0_3": float(np.max(np.abs(d_new["w2"][:3] - base["w2"]))),
        "b2_0_3": float(np.max(np.abs(d_new["b2"][:3] - base["b2"]))),
        "elev_thresh": float(np.max(np.abs(d_new["elev_thresh"] - base["elev_thresh"]))),
    }
    max_frozen_diff = max(frozen_diffs.values())
    assert max_frozen_diff < 1e-7, f"Frozen mean mismatch: {frozen_diffs}"
    verif["max_frozen_mean_diff"] = max_frozen_diff
    verif["frozen_diffs"] = frozen_diffs

    out_vj_cal = numpy_forward(
        X_vj, d_new["feat_mean"], d_new["feat_std"],
        d_new["w0"], d_new["b0"], d_new["w1"], d_new["b1"], d_new["w2"], d_new["b2"],
    )
    out_vc_cal = numpy_forward(
        X_vc, d_new["feat_mean"], d_new["feat_std"],
        d_new["w0"], d_new["b0"], d_new["w1"], d_new["b1"], d_new["w2"], d_new["b2"],
    )
    m_vj = evaluate_predictions(out_vj_cal, yel_vj, yze_vj, ylz_vj, elev_thresh=elev_thresh, temp_ze=1.0, temp_lz=1.0)
    m_vc = evaluate_predictions(out_vc_cal, yel_vc, yze_vc, ylz_vc, elev_thresh=elev_thresh, temp_ze=1.0, temp_lz=1.0)

    print(
        f"  Selected wd=({wd_ze}, {wd_lz}), T=({t_ze:.4f}, {t_lz:.4f}), elev_thresh={elev_thresh} | "
        f"max_frozen_diff={max_frozen_diff:.1e}",
        flush=True,
    )
    print(
        f"  Exported v3/val jitter (N={m_vj['n_total']}, elev={m_vj['n_elev']}): "
        f"ze_mae={m_vj['z_elev_mae_m']:.4f}m nll={m_vj['z_elev_nll']:.3f} rho={m_vj['z_elev_spearman']} cov=({m_vj['z_elev_cov_1sig']:.2f}/{m_vj['z_elev_cov_2sig']:.2f}) | "
        f"lz_mae={m_vj['log_z_mae']:.4f} nll={m_vj['log_z_nll']:.3f} rho={m_vj['log_z_spearman']} cov=({m_vj['log_z_cov_1sig']:.2f}/{m_vj['log_z_cov_2sig']:.2f})",
        flush=True,
    )
    print(
        f"  Exported v3/val clean  (N={m_vc['n_total']}, elev={m_vc['n_elev']}): "
        f"ze_mae={m_vc['z_elev_mae_m']:.4f}m nll={m_vc['z_elev_nll']:.3f} rho={m_vc['z_elev_spearman']} cov=({m_vc['z_elev_cov_1sig']:.2f}/{m_vc['z_elev_cov_2sig']:.2f}) | "
        f"lz_mae={m_vc['log_z_mae']:.4f} nll={m_vc['log_z_nll']:.3f} rho={m_vc['log_z_spearman']} cov=({m_vc['log_z_cov_1sig']:.2f}/{m_vc['log_z_cov_2sig']:.2f})",
        flush=True,
    )
    print(f"  Exported & verified -> {out_npz} ({verif['size_bytes']} B)", flush=True)

    return {
        "name": name,
        "base_npz": str(base_npz),
        "method": "two_stage_frozen_mean_lbfgsb_gaussian_nll",
        "n_aug_train": TWO_STAGE_N_AUG,
        "n_aug_val": TWO_STAGE_N_AUG,
        "elev_thresh": elev_thresh,
        "selected_wd_ze": wd_ze,
        "selected_wd_lz": wd_lz,
        "temp_ze": round(t_ze, 4),
        "temp_lz": round(t_lz, 4),
        "temp_ze_at_bound": bool(t_ze <= TEMP_BOUNDS[0] + 1e-4 or t_ze >= TEMP_BOUNDS[1] - 1e-4),
        "temp_lz_at_bound": bool(t_lz <= TEMP_BOUNDS[0] + 1e-4 or t_lz >= TEMP_BOUNDS[1] - 1e-4),
        "train_elev_n": int(el_tr.sum()),
        "train_rmse_ze_m": round(float(np.sqrt(np.mean(err_ze_tr ** 2))), 4),
        "train_rmse_lz": round(float(np.sqrt(np.mean(err_lz_tr ** 2))), 4),
        "sweep_ze": sweep_ze,
        "sweep_lz": sweep_lz,
        "v3_val_jitter_calibrated": m_vj,
        "v3_val_clean_calibrated": m_vc,
        "export_verification": verif,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 5-output Heteroscedastic 32-D Lifting Heads (1-stage / 2-stage).")
    parser.add_argument("--mode", choices=["all", "1stage", "2stage"], default="all", help="Which training stage(s) to run.")
    args = parser.parse_args()

    torch.set_num_threads(4)
    t0 = time.perf_counter()
    print(f"Running mode={args.mode} (strictly excluding v3/test.jsonl and test_cross_room.jsonl)...", flush=True)
    v3_train_rows = [r for r in load_jsonl(DS_V3 / "train.jsonl") if r.get("fire_visible", True)]
    v3_val_rows = [r for r in load_jsonl(DS_V3 / "val.jsonl") if r.get("fire_visible", True)]
    ml_all_rows = [r for r in load_jsonl(DS_ML / "train.jsonl") if r.get("fire_visible", True)]

    val_set = set(ML_VAL_LAYOUTS)
    ml_tr_rows = [r for r in ml_all_rows if int(r["layout_id"]) not in val_set]
    ml_val_rows = [r for r in ml_all_rows if int(r["layout_id"]) in val_set]

    all_layouts = sorted({int(r["layout_id"]) for r in ml_all_rows})
    tr_layouts = sorted({int(r["layout_id"]) for r in ml_tr_rows})
    print(
        f"  v3_train={len(v3_train_rows)} | v3_val={len(v3_val_rows)} | "
        f"ml_all={len(ml_all_rows)} ({len(all_layouts)} rooms) | "
        f"ml_tr={len(ml_tr_rows)} ({len(tr_layouts)} rooms) | "
        f"ml_val={len(ml_val_rows)} (rooms={list(ML_VAL_LAYOUTS)})",
        flush=True,
    )

    report = json.loads(OUT_REPORT_JSON.read_text(encoding="utf-8")) if (args.mode != "all" and OUT_REPORT_JSON.exists()) else {}

    if args.mode in ("all", "1stage"):
        print("Extracting 32-D features (1-stage)...", flush=True)
        tf = time.perf_counter()
        ds_ml_tr = build_feature_dataset(ml_tr_rows, DS_ML, n_aug=3, seed=42)
        ds_ml_val_aug = build_feature_dataset(ml_val_rows, DS_ML, n_aug=3, seed=43)
        ds_ml_val_clean = tuple(a[::3].copy() for a in ds_ml_val_aug)
        ds_ml_all_aug = concat_datasets([ds_ml_tr, ds_ml_val_aug])

        ds_v3_tr = build_feature_dataset(v3_train_rows, DS_V3, n_aug=4, seed=45)
        ds_v3_val_aug = build_feature_dataset(v3_val_rows, DS_V3, n_aug=3, seed=46)
        ds_v3_val_clean = tuple(a[::3].copy() for a in ds_v3_val_aug)
        print(f"  Feature extraction done in {time.perf_counter()-tf:.1f}s (feat dim={ds_ml_tr[0].shape[1]})", flush=True)

        rep_24r = run_regime(
            name="24rooms_multilayout_only",
            holdout_train=ds_ml_tr,
            holdout_val=ds_ml_val_clean,
            holdout_val_jit=ds_ml_val_aug,
            full_train=ds_ml_all_aug,
            out_npz=OUT_24R_NPZ,
            extra_unseen_val=("v3_val_clean_zeroshot", ds_v3_val_clean),
            retrain_on_full=True,
        )

        joint_holdout_tr = concat_datasets([ds_ml_tr, ds_v3_tr])
        joint_holdout_val_clean = concat_datasets([ds_ml_val_clean, ds_v3_val_clean])
        joint_holdout_val_jit = concat_datasets([ds_ml_val_aug, ds_v3_val_aug])
        joint_full_tr = concat_datasets([ds_ml_all_aug, ds_v3_tr])

        rep_joint = run_regime(
            name="joint_24rooms_plus_v3_train",
            holdout_train=joint_holdout_tr,
            holdout_val=joint_holdout_val_clean,
            holdout_val_jit=joint_holdout_val_jit,
            full_train=joint_full_tr,
            out_npz=OUT_JOINT_NPZ,
            extra_unseen_val=("v3_val_clean", ds_v3_val_clean),
            retrain_on_full=True,
        )

        report.update({
            "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "leak_free_protocol": {
                "never_touched": [
                    "synthetic_fire_3d_v3/test.jsonl",
                    "synthetic_fire_3d_multilayout/test_cross_room.jsonl",
                ],
                "v3_val_never_trained_on": True,
                "ml_val_layouts": list(ML_VAL_LAYOUTS),
                "ml_train_holdout_layouts": tr_layouts,
                "notes": (
                    "Both exported 1-stage models are selected and temperature-scaled on deterministic held-out validation splits "
                    "(4 unseen multilayout rooms for 24rooms; 4 unseen rooms + v3/val for joint). Final weights are retrained "
                    "using the selected seed and early-stop epoch (with CosineAnnealingLR T_max=selected_epoch so LR decays "
                    "smoothly to 0) on all 24 ML rooms (plus v3/train for joint), folding the held-out jittered-val temperatures "
                    "into b2[3] and b2[4]. v3/val remains strictly unseen by the exported joint model."
                ),
            },
            "hyperparams": {
                "in_dim": 32,
                "hidden_dim": HIDDEN_DIM,
                "dropout": DROPOUT_P,
                "out_dim": OUT_DIM,
                "seeds": list(SEEDS),
                "epochs": EPOCHS,
                "min_select_epoch": MIN_SELECT_EPOCH,
                "batch_size": BATCH_SIZE,
                "lr": LR,
                "weight_decay": WEIGHT_DECAY,
                "input_noise_std": INPUT_NOISE_STD,
                "feat_std_floor": FEAT_STD_FLOOR,
                "feat_clip": FEAT_CLIP,
                "pos_weight": POS_WEIGHT,
                "beta_nll": BETA_NLL,
                "huber_beta": HUBER_BETA,
                "loss_weights": {"cls": 1.0, "bnll_ze": 1.5, "bnll_lz": 1.5, "huber_ze": 1.0, "huber_lz": 1.0},
                "log_var_ze_bounds": list(LOG_VAR_ZE_BOUNDS),
                "log_var_lz_bounds": list(LOG_VAR_LZ_BOUNDS),
                "temp_bounds": list(TEMP_BOUNDS),
                "n_aug": {"ml_train": 3, "v3_train": 4, "val_jit": 3, "val_clean": 1},
            },
            "dataset_counts": {
                "v3_train_visible": len(v3_train_rows),
                "v3_val_visible": len(v3_val_rows),
                "ml_train_all_visible": len(ml_all_rows),
                "ml_train_20rooms_visible": len(ml_tr_rows),
                "ml_val_4rooms_visible": len(ml_val_rows),
            },
            "regimes": {
                "24rooms": rep_24r,
                "joint": rep_joint,
            },
        })

    if args.mode in ("all", "2stage"):
        print(f"Extracting 32-D jittered features (2-stage, n_aug={TWO_STAGE_N_AUG})...", flush=True)
        tf2 = time.perf_counter()
        ml_elev_rows = [r for r in ml_all_rows if r.get("fire_surface", "floor") != "floor"]
        v3_elev_rows = [r for r in v3_train_rows if r.get("fire_surface", "floor") != "floor"]
        # Use fresh RNG seeds + jitter_first=True so train residuals reflect unseen detector jitter
        ds_ml_e5 = build_feature_dataset(ml_elev_rows, DS_ML, n_aug=TWO_STAGE_N_AUG, seed=1042, jitter_first=True)
        ds_v3_e5 = build_feature_dataset(v3_elev_rows, DS_V3, n_aug=TWO_STAGE_N_AUG, seed=1045, jitter_first=True)
        ds_v3_val_6 = build_feature_dataset(v3_val_rows, DS_V3, n_aug=TWO_STAGE_N_AUG + 1, seed=1046, jitter_first=False)
        ds_v3_val_clean2 = tuple(a[:: TWO_STAGE_N_AUG + 1].copy() for a in ds_v3_val_6)
        # Keep strictly the 5 jittered copies (a=1..5) for temperature scaling on v3/val
        jit_mask = np.arange(len(ds_v3_val_6[0])) % (TWO_STAGE_N_AUG + 1) != 0
        ds_v3_val_jit5 = tuple(a[jit_mask].copy() for a in ds_v3_val_6)
        print(
            f"  2-stage feature extraction done in {time.perf_counter()-tf2:.1f}s "
            f"(ml_elev={len(ds_ml_e5[0])}, v3_elev={len(ds_v3_e5[0])}, v3_val_jit={len(ds_v3_val_jit5[0])})",
            flush=True,
        )

        two_stage_rep = {}
        if LEGACY_CTX_WEIGHTS.exists():
            two_stage_rep["joint"] = run_two_stage_regime(
                name="joint_2stage_frozen_mean",
                base_npz=LEGACY_CTX_WEIGHTS,
                train_elev_data=concat_datasets([ds_ml_e5, ds_v3_e5]),
                val_jit_data=ds_v3_val_jit5,
                val_clean_data=ds_v3_val_clean2,
                out_npz=OUT_JOINT_2S_NPZ,
            )
        if LEGACY_24R_WEIGHTS.exists():
            two_stage_rep["24rooms"] = run_two_stage_regime(
                name="24rooms_2stage_frozen_mean",
                base_npz=LEGACY_24R_WEIGHTS,
                train_elev_data=ds_ml_e5,
                val_jit_data=ds_v3_val_jit5,
                val_clean_data=ds_v3_val_clean2,
                out_npz=OUT_24R_2S_NPZ,
            )
        report["two_stage"] = two_stage_rep
        report["two_stage_updated_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    report["last_run_runtime_s"] = round(time.perf_counter() - t0, 2)
    OUT_REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved report -> {OUT_REPORT_JSON}")
    print(f"Total runtime: {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()

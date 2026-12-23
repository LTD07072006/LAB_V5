"""
Train and export the K=5 Room-Bagged 2-Stage Heteroscedastic Epistemic Ensemble
+ Shrinkage Mahalanobis OOD Calibrator for FireGrounder-V3 (P7 Phase 1).

Outputs (strictly separate from legacy and 1-model hetero weights):
  1. `models/Depth3D_Localizer/weights/cctv_lifting_head_ctx_epistemic_ens.npz`
     Joint mode (ML layouts 0..23 + v3/train; NEVER touches v3/val, v3/test, or XR-6).
  2. `experiments/cv_book_2d/output/cctv_lifting_head_ctx_epistemic_ens_24rooms.npz`
     24-room zero-shot mode (ML layouts 0..23 only; NEVER touches v3 or XR-6).
  3. `experiments/cv_book_2d/output/epistemic_ensemble_training_report.json`
     Training time, file sizes, fold layout splits, OOD stats, and OOF cross-room ML metrics.

Runtime variance formula (b2[:, 3:5] stores RAW unfolded aleatoric log-variance bias):
  var_alea  = mean_k(exp(clip(raw_log_var_k, lo, hi)))
  var_epi   = var_k(mu_k)
  d2        = (x_n - ood_mean)^T @ ood_prec @ (x_n - ood_mean)
  var_total = temp^2 * var_alea + var_epi + ood_scale * max(0, d2 - ood_d2_ref)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize

ROOT = Path(r"d:\LAB\FireGrounder-V3")
CV_DIR = ROOT / "experiments" / "cv_book_2d"
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))
sys.path.insert(0, str(CV_DIR))

from train_heteroscedastic_lifting_head import (
    BATCH_SIZE,
    DROPOUT_P,
    DS_ML,
    DS_V3,
    FEAT_CLIP,
    HIDDEN_DIM,
    HUBER_BETA,
    INPUT_NOISE_STD,
    LOG_VAR_LZ_BOUNDS,
    LOG_VAR_ZE_BOUNDS,
    LR,
    OUT_DIM,
    POS_WEIGHT,
    WEIGHT_DECAY,
    HeteroscedasticLiftingMLP,
    build_feature_dataset,
    compute_norm_stats,
    fit_elev_thresh,
    fit_linear_variance_row,
    frozen_penultimate_and_mean,
    gaussian_nll_np,
    load_jsonl,
    normalize_features,
    safe_pearson,
    safe_spearman,
)

OUT_JOINT_NPZ = ROOT / "models/Depth3D_Localizer/weights/cctv_lifting_head_ctx_epistemic_ens.npz"
OUT_24R_NPZ = ROOT / "experiments/cv_book_2d/output/cctv_lifting_head_ctx_epistemic_ens_24rooms.npz"
OUT_REPORT_JSON = ROOT / "experiments/cv_book_2d/output/epistemic_ensemble_training_report.json"

PROTECTED_PATHS = (
    ROOT / "models/Depth3D_Localizer/weights/cctv_lifting_head_ctx.npz",
    ROOT / "models/Depth3D_Localizer/weights/cctv_lifting_head_ctx_hetero.npz",
    ROOT / "models/Depth3D_Localizer/weights/cctv_lifting_head_ctx_hetero_2stage.npz",
    ROOT / "experiments/cv_book_2d/output/cctv_lifting_head_ctx_24rooms_only.npz",
    ROOT / "experiments/cv_book_2d/output/cctv_lifting_head_ctx_hetero_24rooms.npz",
    ROOT / "experiments/cv_book_2d/output/cctv_lifting_head_ctx_hetero_2stage_24rooms.npz",
)

K_FOLDS = 5
EPOCHS = 150
N_AUG_STAGE1 = 3
N_AUG_STAGE2_JIT = 3
VAR_WEIGHT_DECAY = 3e-2
OOD_SHRINKAGE = 0.05
OOD_PERCENTILE = 85.0
TEMP_MIN = 0.3
TEMP_MAX = 3.0
OOD_SCALE_MAX = 5.0
ELEV_THRESH_BOUNDS = (0.35, 0.65)


def make_room_folds(layout_ids: List[int], k: int = K_FOLDS) -> List[List[int]]:
    """Deterministic disjoint partition of sorted ML layout IDs into K folds (4-5 rooms each)."""
    unique_sorted = sorted(set(layout_ids))
    assert len(unique_sorted) == 24, f"Expected 24 ML layouts (0..23), got {len(unique_sorted)}: {unique_sorted}"
    return [arr.tolist() for arr in np.array_split(np.asarray(unique_sorted, dtype=int), k)]


def build_feature_dataset_with_layouts(
    rows: List[Dict],
    ds_root: Path,
    n_aug: int,
    seed: int,
    jitter_first: bool,
    has_layout: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Wrapper around `build_feature_dataset` that tracks each row's `layout_id`
    (or -1 when `has_layout=False`, e.g., v3/train).
    Uses the exact same row-filtering condition as `build_feature_dataset`.
    """
    kept_layouts: List[int] = []
    for r in rows:
        if not r.get("fire_visible", True):
            continue
        cam = r["camera"]
        R = np.asarray(cam["R_world_to_camera"], dtype=np.float64)
        C = np.asarray(cam["camera_position"], dtype=np.float64)
        gt_w = np.asarray(r["fire_xyz_world"], dtype=np.float64)
        z_cam = float((R @ (gt_w - C))[2])
        if z_cam < 0.5 or z_cam > 35.0:
            continue
        lid = int(r["layout_id"]) if has_layout else -1
        kept_layouts.extend([lid] * n_aug)

    X, yel, yze, ylz = build_feature_dataset(
        rows, ds_root, n_aug=n_aug, seed=seed, jitter_first=jitter_first
    )
    lay = np.asarray(kept_layouts, dtype=np.int32)
    assert len(lay) == len(X), f"Layout tracking mismatch: {len(lay)} != {len(X)}"
    return X, yel, yze, ylz, lay


def fit_mahalanobis_ood(X_tr_n: np.ndarray, shrinkage: float = OOD_SHRINKAGE, pct: float = OOD_PERCENTILE) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute shrinkage Mahalanobis OOD parameters strictly on standardized training features."""
    X64 = X_tr_n.astype(np.float64)
    ood_mean = X64.mean(axis=0)
    cov = np.cov(X64, rowvar=False) + shrinkage * np.eye(X64.shape[1], dtype=np.float64)
    ood_prec = np.linalg.inv(cov)
    diff = X64 - ood_mean
    d2_train = np.sum((diff @ ood_prec) * diff, axis=1)
    ood_d2_ref = float(np.percentile(d2_train, pct))
    return ood_mean.astype(np.float32), ood_prec.astype(np.float32), ood_d2_ref


def compute_mahalanobis_d2(X_n: np.ndarray, ood_mean: np.ndarray, ood_prec: np.ndarray) -> np.ndarray:
    diff = X_n.astype(np.float64) - ood_mean.astype(np.float64)
    return np.sum((diff @ ood_prec.astype(np.float64)) * diff, axis=1)


def train_stage1_mean_mlp(
    Xn_tr: np.ndarray,
    yel_tr: np.ndarray,
    yze_tr: np.ndarray,
    ylz_tr: np.ndarray,
    seed: int,
    epochs: int = EPOCHS,
) -> Dict[str, np.ndarray]:
    """
    Stage 1: Train 32->96->96->5 MLP mean heads (BCE(elev_logit) + SmoothL1(z_elev) + SmoothL1(log_z)).
    Variance rows w2[3:5], b2[3:5] are left frozen/untouched until Stage 2.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    Xt = torch.from_numpy(Xn_tr.astype(np.float32))
    yet = torch.from_numpy(yel_tr.astype(np.float32))
    yzt = torch.from_numpy(yze_tr.astype(np.float32))
    ylt = torch.from_numpy(ylz_tr.astype(np.float32))

    model = HeteroscedasticLiftingMLP(in_dim=Xn_tr.shape[1], hidden=HIDDEN_DIM, dropout=DROPOUT_P)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([POS_WEIGHT], dtype=torch.float32))
    huber = nn.SmoothL1Loss(beta=HUBER_BETA)

    N = len(Xn_tr)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(N)
        for s in range(0, N, BATCH_SIZE):
            idx = perm[s : s + BATCH_SIZE]
            xb = Xt[idx] + INPUT_NOISE_STD * torch.randn_like(Xt[idx])
            out = model(xb)

            l_cls = bce(out[:, 0], yet[idx])
            elev_mask = yet[idx] > 0.5
            if elev_mask.any():
                l_ze = huber(out[elev_mask, 1], yzt[idx][elev_mask])
                l_lz = huber(out[elev_mask, 2], ylt[idx][elev_mask])
                l_elev = l_ze + l_lz
            else:
                l_elev = torch.tensor(0.0, dtype=torch.float32)

            loss = l_cls + l_elev
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

    model.eval()
    return {
        "w0": model.fc0.weight.detach().cpu().numpy().astype(np.float32).copy(),
        "b0": model.fc0.bias.detach().cpu().numpy().astype(np.float32).copy(),
        "w1": model.fc1.weight.detach().cpu().numpy().astype(np.float32).copy(),
        "b1": model.fc1.bias.detach().cpu().numpy().astype(np.float32).copy(),
        "w2": model.fc2.weight.detach().cpu().numpy().astype(np.float32).copy(),
        "b2": model.fc2.bias.detach().cpu().numpy().astype(np.float32).copy(),
    }


def fit_stage2_aleatoric(
    weights: Dict[str, np.ndarray],
    X_jit_elev: np.ndarray,
    yze_jit_elev: np.ndarray,
    ylz_jit_elev: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    weight_decay: float = VAR_WEIGHT_DECAY,
) -> Dict[str, np.ndarray]:
    """
    Stage 2 (Nix & Weigend 1994): Freeze w0, b0, w1, b1, w2[0:3], b2[0:3] and fit
    convex L-BFGS-B for rows w2[3:5], b2[3:5] on member's in-fold elevated jittered data.
    """
    w0, b0 = weights["w0"], weights["b0"]
    w1, b1 = weights["w1"], weights["b1"]
    w2_3 = weights["w2"][:3].copy()
    b2_3 = weights["b2"][:3].copy()

    h1_tr, out3_tr = frozen_penultimate_and_mean(X_jit_elev, mean, std, w0, b0, w1, b1, w2_3, b2_3)
    err_ze = yze_jit_elev - out3_tr[:, 1]
    err_lz = ylz_jit_elev - out3_tr[:, 2]

    w_ze, b_ze = fit_linear_variance_row(h1_tr, err_ze, weight_decay=weight_decay)
    w_lz, b_lz = fit_linear_variance_row(h1_tr, err_lz, weight_decay=weight_decay)

    w2_5 = np.vstack([w2_3, w_ze[None, :], w_lz[None, :]]).astype(np.float32)
    b2_5 = np.concatenate([b2_3, np.array([b_ze, b_lz], dtype=np.float32)]).astype(np.float32)
    return {
        "w0": w0.astype(np.float32),
        "b0": b0.astype(np.float32),
        "w1": w1.astype(np.float32),
        "b1": b1.astype(np.float32),
        "w2": w2_5,
        "b2": b2_5,
    }


def member_forward(X_n: np.ndarray, weights: Dict[str, np.ndarray]) -> np.ndarray:
    h0 = np.maximum(0.0, X_n @ weights["w0"].T + weights["b0"])
    h1 = np.maximum(0.0, h0 @ weights["w1"].T + weights["b1"])
    return (h1 @ weights["w2"].T + weights["b2"]).astype(np.float64)


def fit_temp_and_ood_scale(
    err: np.ndarray,
    var_alea: np.ndarray,
    var_epi: np.ndarray,
    d2_excess: np.ndarray,
) -> Tuple[float, float, float]:
    """
    Bounded L-BFGS-B minimizing cross-room Gaussian NLL for:
      var_total = temp^2 * var_alea + var_epi + ood_scale * max(0, d2 - ood_d2_ref)
    Constraints: temp >= 0.3, ood_scale >= 0.0.
    """
    e_sq = err.astype(np.float64) ** 2
    va = np.maximum(var_alea.astype(np.float64), 1e-8)
    ve = np.maximum(var_epi.astype(np.float64), 0.0)
    ex = np.maximum(d2_excess.astype(np.float64), 0.0)

    def nll_fn(params: np.ndarray) -> float:
        t, s = float(params[0]), float(params[1])
        v = np.maximum((t * t) * va + ve + s * ex, 1e-8)
        return float(np.mean(0.5 * (e_sq / v + np.log(v) + np.log(2.0 * np.pi))))

    best_res = None
    for init in ([1.0, 0.0], [1.2, 1e-3], [0.8, 1e-2]):
        res = minimize(
            nll_fn,
            x0=np.array(init, dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(TEMP_MIN, TEMP_MAX), (0.0, OOD_SCALE_MAX)],
            options={"ftol": 1e-12, "maxiter": 500},
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    return float(best_res.x[0]), float(best_res.x[1]), float(best_res.fun)


def compute_oof_target_metrics(
    err: np.ndarray,
    var_alea: np.ndarray,
    var_epi: np.ndarray,
    d2_excess: np.ndarray,
    temp: float,
    ood_scale: float,
) -> Dict:
    var_tot = np.maximum((temp * temp) * var_alea + var_epi + ood_scale * np.maximum(d2_excess, 0.0), 1e-8)
    sig = np.sqrt(var_tot)
    lv = np.log(var_tot)
    abs_err = np.abs(err)
    return {
        "mae": round(float(np.mean(abs_err)), 4),
        "rmse": round(float(np.sqrt(np.mean(err ** 2))), 4),
        "med_abs_err": round(float(np.median(abs_err)), 4),
        "nll_cal": round(gaussian_nll_np(err, lv), 4),
        "nll_raw_alea": round(gaussian_nll_np(err, np.log(np.maximum(var_alea, 1e-8))), 4),
        "sigma_mean": round(float(np.mean(sig)), 4),
        "sigma_min": round(float(np.min(sig)), 4),
        "sigma_max": round(float(np.max(sig)), 4),
        "cov_1sigma": round(float(np.mean(abs_err <= sig)), 4),
        "cov_2sigma": round(float(np.mean(abs_err <= 2.0 * sig)), 4),
        "spearman_abs_err_vs_sigma": safe_spearman(abs_err, sig),
        "pearson_abs_err_vs_sigma": safe_pearson(abs_err, sig),
    }


def export_ensemble_npz(
    out_path: Path,
    members: List[Dict[str, np.ndarray]],
    feat_mean: np.ndarray,
    feat_std: np.ndarray,
    elev_thresh: float,
    ood_mean: np.ndarray,
    ood_prec: np.ndarray,
    ood_d2_ref: float,
    ood_scale_ze: float,
    ood_scale_lz: float,
    temp_ze: float,
    temp_lz: float,
) -> Dict:
    for protected in PROTECTED_PATHS:
        assert out_path.resolve() != protected.resolve(), f"Refusing to overwrite protected file {protected}!"

    w0 = np.stack([m["w0"] for m in members], axis=0).astype(np.float32)
    b0 = np.stack([m["b0"] for m in members], axis=0).astype(np.float32)
    w1 = np.stack([m["w1"] for m in members], axis=0).astype(np.float32)
    b1 = np.stack([m["b1"] for m in members], axis=0).astype(np.float32)
    w2 = np.stack([m["w2"] for m in members], axis=0).astype(np.float32)
    b2 = np.stack([m["b2"] for m in members], axis=0).astype(np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(out_path),
        w0=w0,
        b0=b0,
        w1=w1,
        b1=b1,
        w2=w2,
        b2=b2,
        feat_mean=feat_mean.astype(np.float32),
        feat_std=feat_std.astype(np.float32),
        elev_thresh=np.array([elev_thresh], dtype=np.float32),
        log_var_ze_bounds=np.array(LOG_VAR_ZE_BOUNDS, dtype=np.float32),
        log_var_lz_bounds=np.array(LOG_VAR_LZ_BOUNDS, dtype=np.float32),
        ood_mean=ood_mean.astype(np.float32),
        ood_prec=ood_prec.astype(np.float32),
        ood_d2_ref=np.array([ood_d2_ref], dtype=np.float32),
        ood_scale_ze=np.array([ood_scale_ze], dtype=np.float32),
        ood_scale_lz=np.array([ood_scale_lz], dtype=np.float32),
        temp_ze=np.array([temp_ze], dtype=np.float32),
        temp_lz=np.array([temp_lz], dtype=np.float32),
    )

    # Strict schema verification
    d = np.load(str(out_path))
    expected_shapes = {
        "w0": (K_FOLDS, HIDDEN_DIM, 32),
        "b0": (K_FOLDS, HIDDEN_DIM),
        "w1": (K_FOLDS, HIDDEN_DIM, HIDDEN_DIM),
        "b1": (K_FOLDS, HIDDEN_DIM),
        "w2": (K_FOLDS, OUT_DIM, HIDDEN_DIM),
        "b2": (K_FOLDS, OUT_DIM),
        "feat_mean": (32,),
        "feat_std": (32,),
        "elev_thresh": (1,),
        "log_var_ze_bounds": (2,),
        "log_var_lz_bounds": (2,),
        "ood_mean": (32,),
        "ood_prec": (32, 32),
        "ood_d2_ref": (1,),
        "ood_scale_ze": (1,),
        "ood_scale_lz": (1,),
        "temp_ze": (1,),
        "temp_lz": (1,),
    }
    for key, shape in expected_shapes.items():
        assert key in d.files, f"Missing key {key} in {out_path}"
        assert tuple(d[key].shape) == shape, f"{key}: got {d[key].shape}, expected {shape}"
        assert np.all(np.isfinite(d[key])), f"Non-finite values in {key}!"

    return {
        "path": str(out_path),
        "size_bytes": int(out_path.stat().st_size),
        "keys": sorted(d.files),
        "verified": True,
    }


def run_ensemble_mode(
    mode_name: str,
    ds_ml_s1: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ds_ml_jit: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ds_ml_clean: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ds_v3_s1: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    ds_v3_jit: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    folds: List[List[int]],
    out_npz: Path,
) -> Dict:
    print(f"\n==================== ENSEMBLE MODE: {mode_name} ====================", flush=True)
    t_mode = time.perf_counter()

    X_ml, yel_ml, yze_ml, ylz_ml, lay_ml = ds_ml_s1
    X_mj, yel_mj, yze_mj, ylz_mj, lay_mj = ds_ml_jit
    X_mc, yel_mc, yze_mc, ylz_mc, lay_mc = ds_ml_clean

    if ds_v3_s1 is not None and ds_v3_jit is not None:
        X_full = np.concatenate([X_ml, ds_v3_s1[0]], axis=0)
        X_v3, yel_v3, yze_v3, ylz_v3, _ = ds_v3_s1
        X_vj, yel_vj, yze_vj, ylz_vj, _ = ds_v3_jit
    else:
        X_full = X_ml
        X_v3 = yel_v3 = yze_v3 = ylz_v3 = None
        X_vj = yel_vj = yze_vj = ylz_vj = None

    feat_mean, feat_std = compute_norm_stats(X_full)
    Xn_full = normalize_features(X_full, feat_mean, feat_std)
    Xn_ml = normalize_features(X_ml, feat_mean, feat_std)
    Xn_mj = normalize_features(X_mj, feat_mean, feat_std)
    Xn_mc = normalize_features(X_mc, feat_mean, feat_std)
    Xn_v3 = normalize_features(X_v3, feat_mean, feat_std) if X_v3 is not None else None

    # Exported shrinkage Mahalanobis OOD parameters (strictly on full training split)
    ood_mean, ood_prec, ood_d2_ref = fit_mahalanobis_ood(Xn_full, shrinkage=OOD_SHRINKAGE, pct=OOD_PERCENTILE)
    print(f"  Full train N={len(X_full)} | feat_dim={X_full.shape[1]} | ood_d2_ref(p{OOD_PERCENTILE:.0f})={ood_d2_ref:.3f}", flush=True)

    # Pre-allocate OOF containers across all 24 ML rooms (strictly unseen by assigned fold member k)
    oof_jit_out = np.zeros((len(X_mj), OUT_DIM), dtype=np.float64)
    oof_jit_d2_ex = np.zeros(len(X_mj), dtype=np.float64)
    oof_clean_out = np.zeros((len(X_mc), OUT_DIM), dtype=np.float64)
    oof_clean_d2_ex = np.zeros(len(X_mc), dtype=np.float64)

    members: List[Dict[str, np.ndarray]] = []
    fold_stats: List[Dict] = []

    for k, val_layouts in enumerate(folds):
        t_k = time.perf_counter()
        val_mask_s1 = np.isin(lay_ml, val_layouts)
        tr_mask_s1 = ~val_mask_s1
        val_mask_jit = np.isin(lay_mj, val_layouts)
        tr_mask_jit = ~val_mask_jit
        val_mask_clean = np.isin(lay_mc, val_layouts)

        if Xn_v3 is not None:
            Xn_tr_k = np.concatenate([Xn_ml[tr_mask_s1], Xn_v3], axis=0)
            yel_tr_k = np.concatenate([yel_ml[tr_mask_s1], yel_v3], axis=0)
            yze_tr_k = np.concatenate([yze_ml[tr_mask_s1], yze_v3], axis=0)
            ylz_tr_k = np.concatenate([ylz_ml[tr_mask_s1], ylz_v3], axis=0)

            el_mj_tr = tr_mask_jit & (yel_mj > 0.5)
            el_vj_tr = yel_vj > 0.5
            X_jit_elev_k = np.concatenate([X_mj[el_mj_tr], X_vj[el_vj_tr]], axis=0)
            yze_jit_elev_k = np.concatenate([yze_mj[el_mj_tr], yze_vj[el_vj_tr]], axis=0)
            ylz_jit_elev_k = np.concatenate([ylz_mj[el_mj_tr], ylz_vj[el_vj_tr]], axis=0)
        else:
            Xn_tr_k = Xn_ml[tr_mask_s1]
            yel_tr_k = yel_ml[tr_mask_s1]
            yze_tr_k = yze_ml[tr_mask_s1]
            ylz_tr_k = ylz_ml[tr_mask_s1]

            el_mj_tr = tr_mask_jit & (yel_mj > 0.5)
            X_jit_elev_k = X_mj[el_mj_tr]
            yze_jit_elev_k = yze_mj[el_mj_tr]
            ylz_jit_elev_k = ylz_mj[el_mj_tr]

        seed_k = 42 + 101 * k
        w_s1 = train_stage1_mean_mlp(Xn_tr_k, yel_tr_k, yze_tr_k, ylz_tr_k, seed=seed_k, epochs=EPOCHS)
        w_s2 = fit_stage2_aleatoric(
            w_s1, X_jit_elev_k, yze_jit_elev_k, ylz_jit_elev_k,
            mean=feat_mean, std=feat_std, weight_decay=VAR_WEIGHT_DECAY,
        )
        members.append(w_s2)

        # Fold-local OOD stats so OOF d2 calibration is strictly out-of-sample for the rooms in fold k
        om_k, op_k, oref_k = fit_mahalanobis_ood(Xn_tr_k, shrinkage=OOD_SHRINKAGE, pct=OOD_PERCENTILE)

        out_vj_k = member_forward(Xn_mj[val_mask_jit], w_s2)
        d2_vj_k = compute_mahalanobis_d2(Xn_mj[val_mask_jit], om_k, op_k)
        oof_jit_out[val_mask_jit] = out_vj_k
        oof_jit_d2_ex[val_mask_jit] = np.maximum(0.0, d2_vj_k - oref_k)

        out_vc_k = member_forward(Xn_mc[val_mask_clean], w_s2)
        d2_vc_k = compute_mahalanobis_d2(Xn_mc[val_mask_clean], om_k, op_k)
        oof_clean_out[val_mask_clean] = out_vc_k
        oof_clean_d2_ex[val_mask_clean] = np.maximum(0.0, d2_vc_k - oref_k)

        el_vk = yel_mj[val_mask_jit] > 0.5
        ze_mae_k = float(np.mean(np.abs(yze_mj[val_mask_jit][el_vk] - out_vj_k[el_vk, 1])))
        lz_mae_k = float(np.mean(np.abs(ylz_mj[val_mask_jit][el_vk] - out_vj_k[el_vk, 2])))
        dt_k = time.perf_counter() - t_k
        fold_stats.append({
            "fold": k,
            "seed": seed_k,
            "held_out_layouts": val_layouts,
            "train_n": int(len(Xn_tr_k)),
            "stage2_elev_n": int(len(X_jit_elev_k)),
            "oof_jit_n": int(val_mask_jit.sum()),
            "oof_jit_elev_n": int(el_vk.sum()),
            "oof_jit_z_elev_mae_m": round(ze_mae_k, 4),
            "oof_jit_log_z_mae": round(lz_mae_k, 4),
            "oof_d2_ref_fold": round(oref_k, 3),
            "elapsed_s": round(dt_k, 2),
        })
        print(
            f"  [fold {k} seed={seed_k:3d}] holdout={val_layouts} | tr={len(Xn_tr_k)} s2_elev={len(X_jit_elev_k)} | "
            f"oof_jit ze_mae={ze_mae_k:.4f}m lz_mae={lz_mae_k:.4f} ({dt_k:.1f}s)",
            flush=True,
        )

    # Stage 3: Strict OOF cross-room calibration on all 24 ML layouts (jittered matches runtime detector noise)
    el_mj = yel_mj > 0.5
    el_mc = yel_mc > 0.5

    raw_elev_thr = fit_elev_thresh(oof_jit_out[:, 0], yel_mj)
    elev_thresh = float(np.clip(raw_elev_thr, ELEV_THRESH_BOUNDS[0], ELEV_THRESH_BOUNDS[1]))

    # Strictly unseen single-member errors & aleatoric variance for OOF calibration.
    # var_epi_oof=0.0 is conservative by ambiguity decomposition (E[(y-mu_ens)^2] <= E[(y-mu_k)^2]).
    err_ze_mj = yze_mj[el_mj] - oof_jit_out[el_mj, 1]
    err_lz_mj = ylz_mj[el_mj] - oof_jit_out[el_mj, 2]
    lv_ze_mj = np.clip(oof_jit_out[el_mj, 3], LOG_VAR_ZE_BOUNDS[0], LOG_VAR_ZE_BOUNDS[1])
    lv_lz_mj = np.clip(oof_jit_out[el_mj, 4], LOG_VAR_LZ_BOUNDS[0], LOG_VAR_LZ_BOUNDS[1])
    va_ze_mj = np.exp(lv_ze_mj)
    va_lz_mj = np.exp(lv_lz_mj)
    ve_zero_mj = np.zeros_like(va_ze_mj)
    ex_mj = oof_jit_d2_ex[el_mj]

    temp_ze, ood_scale_ze, _ = fit_temp_and_ood_scale(err_ze_mj, va_ze_mj, ve_zero_mj, ex_mj)
    temp_lz, ood_scale_lz, _ = fit_temp_and_ood_scale(err_lz_mj, va_lz_mj, ve_zero_mj, ex_mj)

    # Classification metrics on OOF unseen ML rooms
    probs_mj = 1.0 / (1.0 + np.exp(-np.clip(oof_jit_out[:, 0], -30.0, 30.0)))
    pred_mj = probs_mj >= elev_thresh
    cls_jit = {
        "n_total": int(len(yel_mj)),
        "n_elev": int(el_mj.sum()),
        "cls_acc": round(float(np.mean(pred_mj == el_mj)), 4),
        "floor_spec": round(float(np.mean(~pred_mj[~el_mj])), 4),
        "elev_recall": round(float(np.mean(pred_mj[el_mj])), 4),
    }

    probs_mc = 1.0 / (1.0 + np.exp(-np.clip(oof_clean_out[:, 0], -30.0, 30.0)))
    pred_mc = probs_mc >= elev_thresh
    cls_clean = {
        "n_total": int(len(yel_mc)),
        "n_elev": int(el_mc.sum()),
        "cls_acc": round(float(np.mean(pred_mc == el_mc)), 4),
        "floor_spec": round(float(np.mean(~pred_mc[~el_mc])), 4),
        "elev_recall": round(float(np.mean(pred_mc[el_mc])), 4),
    }

    oof_ze_jit = compute_oof_target_metrics(err_ze_mj, va_ze_mj, ve_zero_mj, ex_mj, temp_ze, ood_scale_ze)
    oof_lz_jit = compute_oof_target_metrics(err_lz_mj, va_lz_mj, ve_zero_mj, ex_mj, temp_lz, ood_scale_lz)

    err_ze_mc = yze_mc[el_mc] - oof_clean_out[el_mc, 1]
    err_lz_mc = ylz_mc[el_mc] - oof_clean_out[el_mc, 2]
    va_ze_mc = np.exp(np.clip(oof_clean_out[el_mc, 3], LOG_VAR_ZE_BOUNDS[0], LOG_VAR_ZE_BOUNDS[1]))
    va_lz_mc = np.exp(np.clip(oof_clean_out[el_mc, 4], LOG_VAR_LZ_BOUNDS[0], LOG_VAR_LZ_BOUNDS[1]))
    ve_zero_mc = np.zeros_like(va_ze_mc)
    ex_mc = oof_clean_d2_ex[el_mc]
    oof_ze_clean = compute_oof_target_metrics(err_ze_mc, va_ze_mc, ve_zero_mc, ex_mc, temp_ze, ood_scale_ze)
    oof_lz_clean = compute_oof_target_metrics(err_lz_mc, va_lz_mc, ve_zero_mc, ex_mc, temp_lz, ood_scale_lz)

    verif = export_ensemble_npz(
        out_path=out_npz,
        members=members,
        feat_mean=feat_mean,
        feat_std=feat_std,
        elev_thresh=elev_thresh,
        ood_mean=ood_mean,
        ood_prec=ood_prec,
        ood_d2_ref=ood_d2_ref,
        ood_scale_ze=ood_scale_ze,
        ood_scale_lz=ood_scale_lz,
        temp_ze=temp_ze,
        temp_lz=temp_lz,
    )

    elapsed = time.perf_counter() - t_mode
    print(
        f"  Calibration: elev_thresh={elev_thresh:.3f} (raw={raw_elev_thr:.3f}) | "
        f"temp=({temp_ze:.4f}, {temp_lz:.4f}) | ood_scale=({ood_scale_ze:.6f}, {ood_scale_lz:.6f})",
        flush=True,
    )
    print(
        f"  OOF ML jitter (N={len(yel_mj)}, elev={int(el_mj.sum())}): acc={cls_jit['cls_acc']:.4f} | "
        f"ze mae={oof_ze_jit['mae']:.4f}m nll={oof_ze_jit['nll_cal']:.4f} cov1={oof_ze_jit['cov_1sigma']:.4f} cov2={oof_ze_jit['cov_2sigma']:.4f} rho={oof_ze_jit['spearman_abs_err_vs_sigma']} | "
        f"lz mae={oof_lz_jit['mae']:.4f} nll={oof_lz_jit['nll_cal']:.4f} cov1={oof_lz_jit['cov_1sigma']:.4f} cov2={oof_lz_jit['cov_2sigma']:.4f} rho={oof_lz_jit['spearman_abs_err_vs_sigma']}",
        flush=True,
    )
    print(
        f"  OOF ML clean  (N={len(yel_mc)}, elev={int(el_mc.sum())}): acc={cls_clean['cls_acc']:.4f} | "
        f"ze mae={oof_ze_clean['mae']:.4f}m nll={oof_ze_clean['nll_cal']:.4f} cov1={oof_ze_clean['cov_1sigma']:.4f} cov2={oof_ze_clean['cov_2sigma']:.4f} rho={oof_ze_clean['spearman_abs_err_vs_sigma']} | "
        f"lz mae={oof_lz_clean['mae']:.4f} nll={oof_lz_clean['nll_cal']:.4f} cov1={oof_lz_clean['cov_1sigma']:.4f} cov2={oof_lz_clean['cov_2sigma']:.4f} rho={oof_lz_clean['spearman_abs_err_vs_sigma']}",
        flush=True,
    )
    print(f"  Exported & verified -> {out_npz} ({verif['size_bytes']} B) in {elapsed:.1f}s", flush=True)

    return {
        "mode": mode_name,
        "elapsed_s": round(elapsed, 2),
        "n_train_total": int(len(X_full)),
        "elev_thresh": round(elev_thresh, 4),
        "elev_thresh_raw": round(raw_elev_thr, 4),
        "temp_ze": round(temp_ze, 5),
        "temp_lz": round(temp_lz, 5),
        "ood_d2_ref": round(ood_d2_ref, 4),
        "ood_scale_ze": round(ood_scale_ze, 6),
        "ood_scale_lz": round(ood_scale_lz, 6),
        "folds": fold_stats,
        "oof_ml_jitter": {
            "cls": cls_jit,
            "z_elev": oof_ze_jit,
            "log_z": oof_lz_jit,
        },
        "oof_ml_clean": {
            "cls": cls_clean,
            "z_elev": oof_ze_clean,
            "log_z": oof_lz_clean,
        },
        "export": verif,
    }


def main() -> None:
    torch.set_num_threads(4)
    t0 = time.perf_counter()

    # STRICT ZERO-LEAKAGE: only load ML layouts 0..23 and v3/train.jsonl
    ml_all_rows = [r for r in load_jsonl(DS_ML / "train.jsonl") if r.get("fire_visible", True)]
    v3_train_rows = [r for r in load_jsonl(DS_V3 / "train.jsonl") if r.get("fire_visible", True)]

    all_layouts = sorted({int(r["layout_id"]) for r in ml_all_rows})
    folds = make_room_folds(all_layouts, k=K_FOLDS)
    print(f"Loaded ML train={len(ml_all_rows)} ({len(all_layouts)} layouts), v3/train={len(v3_train_rows)}", flush=True)
    print(f"Room folds (K={K_FOLDS}): {folds}", flush=True)
    print("STRICT ZERO-LEAKAGE: v3/val.jsonl, v3/test.jsonl, and test_cross_room.jsonl are NOT loaded.", flush=True)

    tf = time.perf_counter()
    print("Extracting 32-D features...", flush=True)
    ds_ml_s1 = build_feature_dataset_with_layouts(
        ml_all_rows, DS_ML, n_aug=N_AUG_STAGE1, seed=42, jitter_first=False, has_layout=True
    )
    ds_ml_jit = build_feature_dataset_with_layouts(
        ml_all_rows, DS_ML, n_aug=N_AUG_STAGE2_JIT, seed=1042, jitter_first=True, has_layout=True
    )
    ds_ml_clean = tuple(a[::N_AUG_STAGE1].copy() for a in ds_ml_s1)

    ds_v3_s1 = build_feature_dataset_with_layouts(
        v3_train_rows, DS_V3, n_aug=N_AUG_STAGE1, seed=45, jitter_first=False, has_layout=False
    )
    ds_v3_jit = build_feature_dataset_with_layouts(
        v3_train_rows, DS_V3, n_aug=N_AUG_STAGE2_JIT, seed=1045, jitter_first=True, has_layout=False
    )
    feat_s = time.perf_counter() - tf
    print(
        f"Feature extraction done in {feat_s:.1f}s | ml_s1={len(ds_ml_s1[0])}, ml_jit={len(ds_ml_jit[0])}, "
        f"ml_clean={len(ds_ml_clean[0])}, v3_s1={len(ds_v3_s1[0])}, v3_jit={len(ds_v3_jit[0])}",
        flush=True,
    )

    rep_24r = run_ensemble_mode(
        mode_name="24rooms_zeroshot",
        ds_ml_s1=ds_ml_s1,
        ds_ml_jit=ds_ml_jit,
        ds_ml_clean=ds_ml_clean,
        ds_v3_s1=None,
        ds_v3_jit=None,
        folds=folds,
        out_npz=OUT_24R_NPZ,
    )

    rep_joint = run_ensemble_mode(
        mode_name="joint_24rooms_plus_v3_train",
        ds_ml_s1=ds_ml_s1,
        ds_ml_jit=ds_ml_jit,
        ds_ml_clean=ds_ml_clean,
        ds_v3_s1=ds_v3_s1,
        ds_v3_jit=ds_v3_jit,
        folds=folds,
        out_npz=OUT_JOINT_NPZ,
    )

    total_s = time.perf_counter() - t0
    report = {
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_runtime_s": round(total_s, 2),
        "feature_extraction_s": round(feat_s, 2),
        "zero_leakage_protocol": {
            "never_loaded": [
                "synthetic_fire_3d_v3/val.jsonl",
                "synthetic_fire_3d_v3/test.jsonl",
                "synthetic_fire_3d_multilayout/test_cross_room.jsonl",
            ],
            "calibration_split": "OOF cross-room across ML layouts 0..23 (K=5 disjoint room folds)",
            "b2_var_bias_note": "b2[:, 3:5] stores RAW unfolded aleatoric log-variance bias; temp_ze/temp_lz and ood_scale_ze/ood_scale_lz are stored separately.",
            "runtime_formula": "var_total = temp^2 * var_alea + var_epi + ood_scale * max(0, d2 - ood_d2_ref)",
        },
        "hyperparams": {
            "k_folds": K_FOLDS,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "weight_decay_stage1": WEIGHT_DECAY,
            "weight_decay_stage2": VAR_WEIGHT_DECAY,
            "input_noise_std": INPUT_NOISE_STD,
            "pos_weight": POS_WEIGHT,
            "huber_beta": HUBER_BETA,
            "n_aug_stage1": N_AUG_STAGE1,
            "n_aug_stage2_jit": N_AUG_STAGE2_JIT,
            "ood_shrinkage": OOD_SHRINKAGE,
            "ood_percentile": OOD_PERCENTILE,
            "temp_bounds": [TEMP_MIN, TEMP_MAX],
            "ood_scale_bounds": [0.0, OOD_SCALE_MAX],
            "elev_thresh_bounds": list(ELEV_THRESH_BOUNDS),
            "log_var_ze_bounds": list(LOG_VAR_ZE_BOUNDS),
            "log_var_lz_bounds": list(LOG_VAR_LZ_BOUNDS),
            "folds": folds,
        },
        "modes": {
            "24rooms": rep_24r,
            "joint": rep_joint,
        },
    }

    OUT_REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved report -> {OUT_REPORT_JSON}", flush=True)
    print(f"Total runtime: {total_s:.1f}s", flush=True)


if __name__ == "__main__":
    main()

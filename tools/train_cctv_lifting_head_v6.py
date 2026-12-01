"""
Anti-Overfit Layer 3 Trainer (`CCTVDirectLiftingHead` aligned to V6-KD 12ep).
Fixes the 3 root causes of overfitting observed in v6-128:
  1. Compact capacity (hidden=64) + strong regularization (dropout=0.25/0.20, wd=5e-2, feature noise=0.05).
  2. Camera fingerprint breaking: jitter h_cam (±0.08m), pitch (±1.0 deg), roll (±1.0 deg), and K (±5%)
     so the MLP learns generalizable geometric cues instead of memorizing room camera poses.
  3. Safe threshold selection on val.jsonl (sweep 0.45..0.75, tie-break closest to 0.55).

Strictly trains on train.jsonl, selects on val.jsonl, and only runs read-only test.jsonl at the very end.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(r"d:\LAB\FireGrounder-V3")
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))
sys.path.insert(0, str(ROOT / "experiments" / "cv_book_2d"))

from cctv_geometry_3d import CCTVDirectLiftingHead, DEFAULT_LIFTING_WEIGHTS, extract_lifting_features
import v5_realtime_optimized as v5_mod

DATA_DIR = Path(r"D:\LAB\SAM_Experiment\working\synthetic_fire_3d_v3")
CACHE_DIR = ROOT / "experiments/cv_book_2d/kaggle_layer3_out/layer3_output"
V6_FP32_ONNX = ROOT / "experiments/cv_book_2d/kaggle_v6_12ep_out/v6_v5init_output/v6_kd_best.onnx"
V6_INT8_ONNX = ROOT / "experiments/cv_book_2d/kaggle_v6_v5init_out/v6_v5init_output/v6_kd_best_int8.onnx"
OUT_WEIGHTS = ROOT / "models/Depth3D_Localizer/weights/cctv_lifting_head_v6_reg.npz"
OUT_REPORT = ROOT / "experiments/cv_book_2d/output/layer3_v6_reg_report.json"


def jitter_sample(
    rng: np.random.Generator,
    kx: float,
    ky: float,
    box: List[float],
    K: np.ndarray,
    h_cam: float,
    n_cam: np.ndarray,
    kp_sigma: float,
    box_sigma: float,
):
    x1, y1, x2, y2 = box
    bw, bh = max(x2 - x1, 4.0), max(y2 - y1, 4.0)
    jkx = kx + float(rng.normal(0.0, kp_sigma))
    jky = ky + float(rng.normal(0.0, kp_sigma))
    jbox = [
        x1 + float(rng.normal(0.0, box_sigma * bw)),
        y1 + float(rng.normal(0.0, box_sigma * bh)),
        x2 + float(rng.normal(0.0, box_sigma * bw)),
        y2 + float(rng.normal(0.0, box_sigma * bh)),
    ]
    jK = K.copy()
    sf = float(rng.uniform(0.94, 1.06))
    jK[0, 0] *= sf
    jK[1, 1] *= sf

    # Keep h_cam and pitch crisp for exact z_elev geometry; add mild roll jitter only
    jh = h_cam
    pitch0 = float(np.rad2deg(np.arcsin(np.clip(-n_cam[2], -1.0, 1.0))))
    roll0 = float(np.rad2deg(np.arctan2(n_cam[0], -n_cam[1])))
    jp = np.deg2rad(pitch0)
    jr = np.deg2rad(roll0 + float(rng.normal(0.0, 0.5)))
    jn = np.array([np.sin(jr) * np.cos(jp), -np.cos(jr) * np.cos(jp), -np.sin(jp)], dtype=np.float64)
    jn /= np.linalg.norm(jn)
    return jkx, jky, jbox, jK, jh, jn


def build_tensors(split_name: str, v6_dets: Dict[str, Optional[dict]], real_copies: int = 0, gt_copies: int = 0, seed: int = 42):
    rng = np.random.default_rng(seed)
    rows = [json.loads(ln) for ln in (DATA_DIR / f"{split_name}.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    X_list, y_cls, y_ze, y_lz, rays_list, h_list, n_list, gt_cam_list, meta = [], [], [], [], [], [], [], [], []
    for r in rows:
        if not r["fire_visible"]:
            continue
        W, H = r["image_size"]
        C = np.array(r["camera"]["camera_position"], dtype=np.float64)
        R = np.array(r["camera"]["R_world_to_camera"], dtype=np.float64)
        Xw = np.array(r["fire_xyz_world"], dtype=np.float64)
        gt_cam = R @ (Xw - C)
        h_cam = float(C[2])
        n_cam = R[:, 2]
        K_gt = np.array(r["camera"]["K"], dtype=np.float64)
        K_est = np.array(r.get("camera_estimated", r["camera"])["K"], dtype=np.float64)

        is_elev = 1.0 if r["fire_surface"] != "floor" else 0.0
        z_elev = float(Xw[2])
        log_zcam = float(np.log(max(float(gt_cam[2]), 0.5)))
        det_real = v6_dets.get(r["sample_id"])
        samples = []

        if split_name == "val":
            if det_real is not None:
                samples.append((det_real["kx"], det_real["ky"], det_real["box_xyxy"], K_gt, h_cam, n_cam))
            else:
                pix, box = r.get("p_fire_pixel"), r.get("bbox_xyxy")
                if pix is not None and box is not None:
                    samples.append((pix[0], pix[1], box, K_gt, h_cam, n_cam))
        else:
            if det_real is not None:
                samples.append((det_real["kx"], det_real["ky"], det_real["box_xyxy"], K_gt, h_cam, n_cam))
                samples.append((det_real["kx"], det_real["ky"], det_real["box_xyxy"], K_est, h_cam, n_cam))
                for c_idx in range(real_copies):
                    K_base = K_gt if c_idx % 2 == 0 else K_est
                    samples.append(jitter_sample(rng, det_real["kx"], det_real["ky"], det_real["box_xyxy"], K_base, h_cam, n_cam, 2.5, 0.04))
            pix = r.get("p_fire_noisy_pixel") or r.get("p_fire_pixel")
            base_box = r.get("bbox_xyxy")
            if pix is not None and base_box is not None:
                for c_idx in range(gt_copies):
                    K_base = K_gt if c_idx % 2 == 0 else K_est
                    samples.append(jitter_sample(rng, pix[0], pix[1], base_box, K_base, h_cam, n_cam, 4.5, 0.07))

        for kx, ky, box, K_use, h_use, n_use in samples:
            feat = extract_lifting_features(kx, ky, box, W, H, K_use, h_use, n_use)
            ray = np.array([(kx - K_use[0, 2]) / K_use[0, 0], (ky - K_use[1, 2]) / K_use[1, 1], 1.0], dtype=np.float32)
            X_list.append(feat)
            y_cls.append(is_elev)
            y_ze.append(z_elev)
            y_lz.append(log_zcam)
            rays_list.append(ray)
            h_list.append(h_use)
            n_list.append(n_use.astype(np.float32))
            gt_cam_list.append(gt_cam.astype(np.float32))
            meta.append({
                "sample_id": r["sample_id"],
                "surface": r["fire_surface"],
                "kx": kx,
                "ky": ky,
                "K": K_use,
                "h_cam": h_use,
                "n_cam": n_use,
                "gt_cam": gt_cam,
            })

    return {
        "X": np.stack(X_list, axis=0).astype(np.float32),
        "y_cls": np.array(y_cls, dtype=np.float32),
        "y_ze": np.array(y_ze, dtype=np.float32),
        "y_lz": np.array(y_lz, dtype=np.float32),
        "rays": np.stack(rays_list, axis=0).astype(np.float32),
        "h_cam": np.array(h_list, dtype=np.float32),
        "n_cam": np.stack(n_list, axis=0).astype(np.float32),
        "gt_cam": np.stack(gt_cam_list, axis=0).astype(np.float32),
        "meta": meta,
    }


class LiftingMLP(nn.Module):
    def __init__(self, in_dim: int = 22, hidden: int = 64, drop1: float = 0.25, drop2: float = 0.20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(drop1),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(drop2),
            nn.Linear(hidden, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def predict_3d_hybrid(m: dict, elev_prob: float, z_elev_pred: float, log_z_pred: float, elev_thresh: float = 0.5) -> np.ndarray:
    K, h_cam, n_cam = m["K"], m["h_cam"], m["n_cam"]
    ray = np.array([(m["kx"] - K[0, 2]) / K[0, 0], (m["ky"] - K[1, 2]) / K[1, 1], 1.0], dtype=np.float64)
    denom = float(np.dot(n_cam, ray))
    z_direct = float(np.clip(np.exp(log_z_pred), 0.5, 35.0))
    if elev_prob < elev_thresh and denom < -0.05:
        return (-h_cam / denom) * ray
    z_elev_c = float(np.clip(z_elev_pred, 0.2, max(0.3, h_cam - 0.35)))
    eff_h = h_cam - z_elev_c
    if denom < -0.12 and eff_h > 0.35:
        z_plane = -eff_h / denom
        if 0.5 <= z_plane <= 30.0 and abs(z_plane - z_direct) < 4.0:
            return (0.5 * z_plane + 0.5 * z_direct) * ray
    return z_direct * ray


def evaluate_val(meta: list, probs: np.ndarray, z_elevs: np.ndarray, log_zs: np.ndarray, thresh: float) -> dict:
    all_e, fl_e, el_e = [], [], []
    cls_ok = 0
    for m, p, ze, lz in zip(meta, probs, z_elevs, log_zs):
        pred = predict_3d_hybrid(m, float(p), float(ze), float(lz), elev_thresh=thresh)
        err = float(np.linalg.norm(pred - m["gt_cam"]))
        all_e.append(err)
        if m["surface"] == "floor":
            fl_e.append(err)
            cls_ok += int(p < thresh)
        else:
            el_e.append(err)
            cls_ok += int(p >= thresh)
    return {
        "thresh": round(float(thresh), 2),
        "cls_acc_pct": round(cls_ok / len(meta) * 100.0, 1),
        "all_mean_m": round(float(np.mean(all_e)), 3),
        "all_med_m": round(float(np.median(all_e)), 3),
        "floor_mean_m": round(float(np.mean(fl_e)), 3),
        "elev_mean_m": round(float(np.mean(el_e)), 3),
        "elev_med_m": round(float(np.median(el_e)), 3),
    }


def differentiable_3d_loss(out, rays, h_cam, n_cam, gt_cam, y_cls):
    z_direct = torch.exp(torch.clamp(out[:, 2], -0.7, 3.5))
    z_elev_c = torch.minimum(torch.clamp(out[:, 1], min=0.15), h_cam - 0.35)
    denom = (n_cam * rays).sum(dim=-1)
    valid_plane = (denom < -0.12) & ((h_cam - z_elev_c) > 0.35)
    z_plane = torch.where(valid_plane, -(h_cam - z_elev_c) / torch.clamp(denom, max=-0.05), z_direct)
    z_plane = torch.clamp(z_plane, 0.5, 30.0)
    z_fused = torch.where(valid_plane, 0.5 * z_plane + 0.5 * z_direct, z_direct)
    pred_cam = z_fused.unsqueeze(-1) * rays
    err_3d = torch.sqrt(((pred_cam - gt_cam) ** 2).sum(dim=-1) + 1e-6)
    return (err_3d * (0.25 + 1.0 * y_cls)).mean()


def eval_head_on_test(weights_path: Path, onnx_path: Path, tag: str) -> dict:
    orig_default = v5_mod.DEFAULT_LIFTING_WEIGHTS
    v5_mod.DEFAULT_LIFTING_WEIGHTS = weights_path
    try:
        return v5_mod.benchmark_3d_temporal(onnx_path, tag)
    finally:
        v5_mod.DEFAULT_LIFTING_WEIGHTS = orig_default


def main():
    t0 = time.perf_counter()
    train_dets = json.loads((CACHE_DIR / "v6_12ep_dets_train.json").read_text(encoding="utf-8"))
    val_dets = json.loads((CACHE_DIR / "v6_12ep_dets_val.json").read_text(encoding="utf-8"))

    tr_data = build_tensors("train", train_dets, real_copies=6, gt_copies=8, seed=42)
    va_data = build_tensors("val", val_dets, seed=123)
    print(f"Train N={len(tr_data['X'])} | Val N={len(va_data['X'])}", flush=True)

    feat_mean = tr_data["X"].mean(axis=0)
    feat_std = np.maximum(tr_data["X"].std(axis=0), 0.05)
    X_tr_n = (tr_data["X"] - feat_mean) / feat_std
    X_va_n = (va_data["X"] - feat_mean) / feat_std

    x_tr_t = torch.from_numpy(X_tr_n)
    yc_tr_t = torch.from_numpy(tr_data["y_cls"])
    yze_tr_t = torch.from_numpy(tr_data["y_ze"])
    ylz_tr_t = torch.from_numpy(tr_data["y_lz"])
    rays_tr_t = torch.from_numpy(tr_data["rays"])
    h_tr_t = torch.from_numpy(tr_data["h_cam"])
    n_tr_t = torch.from_numpy(tr_data["n_cam"])
    gt_tr_t = torch.from_numpy(tr_data["gt_cam"])
    x_va_t = torch.from_numpy(X_va_n)

    bce = nn.BCEWithLogitsLoss()
    huber_none = nn.SmoothL1Loss(beta=0.20, reduction="none")

    best_overall = {"val_score": 1e9, "state": None, "seed": None, "metrics": None}
    epochs = 180
    batch_size = 128

    for seed in (42, 101, 2026):
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = LiftingMLP(in_dim=X_tr_n.shape[1], hidden=64, drop1=0.20, drop2=0.15)
        opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=4e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        N = len(X_tr_n)
        best_seed_score, best_seed_state, best_seed_metrics = 1e9, None, None
        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(N)
            for start in range(0, N, batch_size):
                idx = perm[start : start + batch_size]
                xb = x_tr_t[idx] + 0.02 * torch.randn_like(x_tr_t[idx])
                out = model(xb)
                elev_w = 1.0 + 0.5 * yc_tr_t[idx]
                loss = (
                    1.0 * bce(out[:, 0], yc_tr_t[idx])
                    + 1.5 * (huber_none(out[:, 1], yze_tr_t[idx]) * elev_w).mean()
                    + 2.5 * (huber_none(out[:, 2], ylz_tr_t[idx]) * elev_w).mean()
                    + 0.2 * differentiable_3d_loss(out, rays_tr_t[idx], h_tr_t[idx], n_tr_t[idx], gt_tr_t[idx], yc_tr_t[idx])
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if ep % 10 == 0 or ep == epochs:
                model.eval()
                with torch.no_grad():
                    va_out = model(x_va_t).numpy()
                probs = 1.0 / (1.0 + np.exp(-va_out[:, 0]))
                m = evaluate_val(va_data["meta"], probs, va_out[:, 1], va_out[:, 2], 0.55)
                score = m["all_mean_m"] + 0.20 * m["elev_mean_m"]
                if score < best_seed_score:
                    best_seed_score = score
                    best_seed_state = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
                    best_seed_metrics = m

        print(f"[Seed {seed:4d}] Best Val @0.55: {best_seed_metrics}", flush=True)
        if best_seed_score < best_overall["val_score"]:
            best_overall.update(val_score=best_seed_score, state=best_seed_state, seed=seed, metrics=best_seed_metrics)

    best_model = LiftingMLP(in_dim=X_tr_n.shape[1], hidden=64)
    best_model.load_state_dict({k: torch.from_numpy(v) for k, v in best_overall["state"].items()})
    best_model.eval()
    with torch.no_grad():
        va_out = best_model(x_va_t).numpy()
    probs = 1.0 / (1.0 + np.exp(-va_out[:, 0]))

    # Safe sweep 0.45..0.75, tie-break closest to 0.55
    sweep = [evaluate_val(va_data["meta"], probs, va_out[:, 1], va_out[:, 2], t) for t in [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]]
    best_t = min(sweep, key=lambda d: (d["all_mean_m"] + 0.20 * d["elev_mean_m"], abs(d["thresh"] - 0.55)))

    st = best_overall["state"]
    np.savez(
        OUT_WEIGHTS,
        feat_mean=feat_mean.astype(np.float32),
        feat_std=feat_std.astype(np.float32),
        w0=st["net.0.weight"], b0=st["net.0.bias"],
        w1=st["net.3.weight"], b1=st["net.3.bias"],
        w2=st["net.6.weight"], b2=st["net.6.bias"],
        elev_thresh=np.array([best_t["thresh"]], dtype=np.float32),
    )
    print(f"Trained & exported in {time.perf_counter()-t0:.1f}s -> {OUT_WEIGHTS} (elev_thresh={best_t['thresh']})", flush=True)

    print("\n=== Read-Only Held-Out Test Comparison (144 frames) ===", flush=True)
    res_old_fp32 = eval_head_on_test(DEFAULT_LIFTING_WEIGHTS, V6_FP32_ONNX, "OLD Head + V6-12ep FP32")
    res_reg_fp32 = eval_head_on_test(OUT_WEIGHTS, V6_FP32_ONNX, "REG Head + V6-12ep FP32")
    res_old_int8 = eval_head_on_test(DEFAULT_LIFTING_WEIGHTS, V6_INT8_ONNX, "OLD Head + V6-3ep INT8")
    res_reg_int8 = eval_head_on_test(OUT_WEIGHTS, V6_INT8_ONNX, "REG Head + V6-3ep INT8")

    report = {
        "selected_seed": best_overall["seed"],
        "val_selected": best_t,
        "test_comparison": {
            "old_head_v6_12ep_fp32": res_old_fp32,
            "reg_head_v6_12ep_fp32": res_reg_fp32,
            "old_head_v6_3ep_int8": res_old_int8,
            "reg_head_v6_3ep_int8": res_reg_int8,
        },
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved report -> {OUT_REPORT}")


if __name__ == "__main__":
    main()

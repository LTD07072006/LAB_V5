"""
Train & validate lightweight 2D-to-3D Direct Lifting Head for 1-CCTV Ground-Plane Localizer.

Strictly trains on `train.jsonl` (344 visible) and selects/validates on `val.jsonl` (88 visible).
Zero access to `test.jsonl` during training or hyperparameter selection.
Exports pure-NumPy MLP weights (.npz) so runtime inference in `cctv_geometry_3d.py` is <0.1 ms CPU.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn


DATA_DIR = Path("D:/LAB/SAM_Experiment/working/synthetic_fire_3d_v3")
OUT_WEIGHTS = Path("D:/LAB/FireGrounder-V3/models/Depth3D_Localizer/weights/cctv_lifting_head.npz")
VAL_REPORT = Path("D:/LAB/FireGrounder-V3/output/cctv_geometry_3d_test/val_lifting_report.json")


def extract_features(
    kx: float,
    ky: float,
    box_xyxy: list[float],
    W: int,
    H: int,
    K: np.ndarray,
    h_cam: float,
    n_cam: np.ndarray,
) -> np.ndarray:
    """
    20-D physics-informed geometric feature vector from 2D detection + 1-CCTV (h, tilt, K).
    Zero room mesh, zero AI depth, zero camera (x, y, yaw).
    """
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bw = max(x2 - x1, 1.0)
    bh = max(y2 - y1, 1.0)
    bcx = 0.5 * (x1 + x2)
    bcy = 0.5 * (y1 + y2)

    # Rays for base keypoint, box top, box bottom
    r_base = np.array([(kx - cx) / fx, (ky - cy) / fy, 1.0], dtype=np.float64)
    r_base_u = r_base / np.linalg.norm(r_base)
    r_top = np.array([(bcx - cx) / fx, (y1 - cy) / fy, 1.0], dtype=np.float64)
    r_top_u = r_top / np.linalg.norm(r_top)
    r_bot = np.array([(bcx - cx) / fx, (y2 - cy) / fy, 1.0], dtype=np.float64)
    r_bot_u = r_bot / np.linalg.norm(r_bot)

    # Smooth inverse floor distance (never blows up near horizon!)
    denom_base = float(np.dot(n_cam, r_base))
    inv_z_floor = -denom_base / max(h_cam, 0.2)
    sin_dep_base = -float(np.dot(n_cam, r_base_u))
    sin_dep_top = -float(np.dot(n_cam, r_top_u))
    sin_dep_bot = -float(np.dot(n_cam, r_bot_u))

    # Angular box dimensions
    ang_w = bw / fx
    ang_h = bh / fy

    # Floor-implied physical fire size (explodes when fire is elevated!)
    z_floor_clip = float(np.clip(-h_cam / denom_base, 0.5, 40.0)) if denom_base < -0.02 else 40.0
    implied_h = np.log1p(z_floor_clip * ang_h)
    implied_w = np.log1p(z_floor_clip * ang_w)

    return np.array(
        [
            (kx - cx) / fx,
            (ky - cy) / fy,
            (bcx - cx) / fx,
            (bcy - cy) / fy,
            kx / W,
            ky / H,
            bw / W,
            bh / H,
            np.log(ang_w + 1e-4),
            np.log(ang_h + 1e-4),
            np.log(bw / bh + 1e-4),
            (ky - y2) / bh,
            h_cam,
            float(n_cam[0]),
            float(n_cam[1]),
            float(n_cam[2]),
            inv_z_floor,
            sin_dep_base,
            sin_dep_top,
            sin_dep_bot,
            implied_h,
            implied_w,
        ],
        dtype=np.float32,
    )


def load_split(path: Path, use_k_est: bool = True, jitter_copies: int = 0, seed: int = 42):
    rng = np.random.default_rng(seed)
    X_list, y_elev_cls, y_z_elev, y_log_zcam, meta = [], [], [], [], []
    with path.open("r", encoding="utf-8") as f:
        rows = [json.loads(ln) for ln in f]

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
        K = np.array(r["camera_estimated"]["K"] if use_k_est else r["camera"]["K"], dtype=np.float64)

        is_elev = 1.0 if r["fire_surface"] != "floor" else 0.0
        z_elev = float(Xw[2])
        log_zcam = float(np.log(max(float(gt_cam[2]), 0.5)))

        pix = r.get("p_fire_noisy_pixel") or r.get("p_fire_pixel")
        base_box = r.get("bbox_xyxy")
        if pix is None or base_box is None:
            continue
        base_kx, base_ky = pix

        pitch0 = float(np.rad2deg(np.arcsin(np.clip(-n_cam[2], -1.0, 1.0))))
        roll0 = float(np.rad2deg(np.arctan2(n_cam[0], -n_cam[1])))

        # Copy 0: clean/original noisy
        samples_to_add = [(base_kx, base_ky, base_box, K, h_cam, n_cam)]
        for c_idx in range(jitter_copies):
            # Simulate YOLO26n keypoint & box jitter + slight K_est variation
            x1, y1, x2, y2 = base_box
            bw, bh = max(x2 - x1, 4.0), max(y2 - y1, 4.0)
            jkx = base_kx + float(rng.normal(0.0, 4.0))
            jky = base_ky + float(rng.normal(0.0, 4.0))
            jbox = [
                x1 + float(rng.normal(0.0, 0.06 * bw)),
                y1 + float(rng.normal(0.0, 0.06 * bh)),
                x2 + float(rng.normal(0.0, 0.06 * bw)),
                y2 + float(rng.normal(0.0, 0.06 * bh)),
            ]
            jK = K.copy()
            sf = float(rng.uniform(0.95, 1.05))
            jK[0, 0] *= sf
            jK[1, 1] *= sf
            # Keep h_cam and pitch crisp for z_elev regression; add only tiny roll jitter to avoid roll=0 degeneracy
            if c_idx % 2 == 1:
                jh = h_cam
                jp = np.deg2rad(pitch0)
                jr = np.deg2rad(roll0 + float(rng.normal(0.0, 0.5)))
                jn = np.array([np.sin(jr) * np.cos(jp), -np.cos(jr) * np.cos(jp), -np.sin(jp)], dtype=np.float64)
                jn /= np.linalg.norm(jn)
            else:
                jh, jn = h_cam, n_cam
            samples_to_add.append((jkx, jky, jbox, jK, jh, jn))

        for kx, ky, box, K_use, h_use, n_use in samples_to_add:
            feat = extract_features(kx, ky, box, W, H, K_use, h_use, n_use)
            X_list.append(feat)
            y_elev_cls.append(is_elev)
            y_z_elev.append(z_elev)
            y_log_zcam.append(log_zcam)
            meta.append({
                "sample_id": r["sample_id"],
                "scene_id": r["scene_id"],
                "surface": r["fire_surface"],
                "kx": kx,
                "ky": ky,
                "K": K_use,
                "h_cam": h_use,
                "n_cam": n_use,
                "gt_cam": gt_cam,
                "z_elev_gt": z_elev,
            })

    return (
        np.stack(X_list, axis=0),
        np.array(y_elev_cls, dtype=np.float32),
        np.array(y_z_elev, dtype=np.float32),
        np.array(y_log_zcam, dtype=np.float32),
        meta,
    )


class LiftingMLP(nn.Module):
    """Tiny 2-hidden-layer MLP predicting [elev_logit, z_elev_m, log_z_cam]."""

    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def predict_3d_from_head(
    meta_item: dict,
    elev_prob: float,
    z_elev_pred: float,
    log_z_pred: float,
    elev_thresh: float = 0.5,
    blend_direct_thresh: float = 0.12,
) -> Tuple[np.ndarray, str]:
    """
    Hybrid geometry + lifting decoding:
      1. If predicted floor (elev_prob < elev_thresh) and ray hits floor cleanly -> Pure Geometry z=0.
      2. If predicted elevated -> intersect horizontal plane at z = z_elev_pred if well-conditioned;
         if near-horizon or z_elev approaches h_cam -> use direct depth exp(log_z_pred).
    """
    K = meta_item["K"]
    h_cam = meta_item["h_cam"]
    n_cam = meta_item["n_cam"]
    kx, ky = meta_item["kx"], meta_item["ky"]
    ray = np.array([(kx - K[0, 2]) / K[0, 0], (ky - K[1, 2]) / K[1, 1], 1.0], dtype=np.float64)
    denom = float(np.dot(n_cam, ray))
    z_direct = float(np.clip(np.exp(log_z_pred), 0.5, 35.0))

    if elev_prob < elev_thresh and denom < -0.05:
        z = -h_cam / denom
        return z * ray, "floor_geom"

    # Elevated branch
    z_elev_c = float(np.clip(z_elev_pred, 0.2, max(0.3, h_cam - 0.35)))
    eff_h = h_cam - z_elev_c
    if denom < -blend_direct_thresh and eff_h > 0.35:
        z_plane = -eff_h / denom
        # Sanity fuse if plane depth diverges wildly from direct depth
        if 0.5 <= z_plane <= 30.0 and abs(z_plane - z_direct) < 4.0:
            z = 0.5 * z_plane + 0.5 * z_direct
            return z * ray, "elev_plane_fused"
    return z_direct * ray, "elev_direct_depth"


def evaluate_preds(meta: list[dict], probs: np.ndarray, z_elevs: np.ndarray, log_zs: np.ndarray, thresh: float):
    all_e, fl_e, el_e = [], [], []
    cls_ok = 0
    for m, p, ze, lz in zip(meta, probs, z_elevs, log_zs):
        pred, _ = predict_3d_from_head(m, float(p), float(ze), float(lz), elev_thresh=thresh)
        err = float(np.linalg.norm(pred - m["gt_cam"]))
        all_e.append(err)
        is_fl = m["surface"] == "floor"
        if is_fl:
            fl_e.append(err)
            cls_ok += int(p < thresh)
        else:
            el_e.append(err)
            cls_ok += int(p >= thresh)
    return {
        "thresh": thresh,
        "cls_acc_pct": round(cls_ok / len(meta) * 100.0, 1),
        "all_mean_m": round(float(np.mean(all_e)), 3),
        "all_med_m": round(float(np.median(all_e)), 3),
        "all_le50_pct": round(float((np.array(all_e) <= 0.5).mean() * 100), 1),
        "all_le1m_pct": round(float((np.array(all_e) <= 1.0).mean() * 100), 1),
        "floor_mean_m": round(float(np.mean(fl_e)), 3),
        "elev_mean_m": round(float(np.mean(el_e)), 3),
        "elev_med_m": round(float(np.median(el_e)), 3),
    }


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    X_tr, y_cls_tr, y_ze_tr, y_lz_tr, _ = load_split(DATA_DIR / "train.jsonl", use_k_est=True, jitter_copies=8, seed=42)
    X_va, y_cls_va, y_ze_va, y_lz_va, meta_va = load_split(DATA_DIR / "val.jsonl", use_k_est=True, jitter_copies=0, seed=123)
    print(f"Train samples (with jitter): {len(X_tr)}, Val samples: {len(X_va)}, feat_dim={X_tr.shape[1]}", flush=True)

    mean = X_tr.mean(axis=0)
    # Guard zero-variance synthetic features (e.g., roll=0 -> n_cam[0]=0) so tiny real roll won't explode
    std = np.maximum(X_tr.std(axis=0), 0.05)
    X_tr_n = (X_tr - mean) / std
    X_va_n = (X_va - mean) / std

    model = LiftingMLP(in_dim=X_tr.shape[1], hidden=64)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=220)

    bce = nn.BCEWithLogitsLoss()
    huber = nn.SmoothL1Loss(beta=0.15)

    x_tr_t = torch.from_numpy(X_tr_n)
    yc_tr_t = torch.from_numpy(y_cls_tr)
    yze_tr_t = torch.from_numpy(y_ze_tr)
    ylz_tr_t = torch.from_numpy(y_lz_tr)
    x_va_t = torch.from_numpy(X_va_n)

    best_val_mean = 1e9
    best_state = None
    best_metrics = None

    batch_size = 128
    N = len(X_tr_n)
    for epoch in range(1, 221):
        model.train()
        perm = torch.randperm(N)
        for start in range(0, N, batch_size):
            idx = perm[start : start + batch_size]
            out = model(x_tr_t[idx])
            loss_cls = bce(out[:, 0], yc_tr_t[idx])
            # Train z_elev primarily on all samples (0 for floor, >0 for elev)
            loss_ze = huber(out[:, 1], yze_tr_t[idx])
            loss_lz = huber(out[:, 2], ylz_tr_t[idx])
            loss = loss_cls + 1.5 * loss_ze + 2.5 * loss_lz
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        if epoch % 10 == 0 or epoch == 220:
            model.eval()
            with torch.no_grad():
                va_out = model(x_va_t).numpy()
            probs = 1.0 / (1.0 + np.exp(-va_out[:, 0]))
            m = evaluate_preds(meta_va, probs, va_out[:, 1], va_out[:, 2], thresh=0.5)
            if m["all_mean_m"] < best_val_mean:
                best_val_mean = m["all_mean_m"]
                best_state = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
                best_metrics = m

    # Threshold sweep strictly on VAL
    model.load_state_dict({k: torch.from_numpy(v) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        va_out = model(x_va_t).numpy()
    probs = 1.0 / (1.0 + np.exp(-va_out[:, 0]))

    sweep = [evaluate_preds(meta_va, probs, va_out[:, 1], va_out[:, 2], thresh=t) for t in [0.4, 0.5, 0.6, 0.7, 0.8]]
    best_t = min(sweep, key=lambda d: d["all_mean_m"])

    # Export pure-NumPy weights
    OUT_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT_WEIGHTS,
        feat_mean=mean.astype(np.float32),
        feat_std=std.astype(np.float32),
        w0=best_state["net.0.weight"],
        b0=best_state["net.0.bias"],
        w1=best_state["net.3.weight"],
        b1=best_state["net.3.bias"],
        w2=best_state["net.6.weight"],
        b2=best_state["net.6.bias"],
        elev_thresh=np.array([best_t["thresh"]], dtype=np.float32),
    )

    report = {"best_val_default_0.5": best_metrics, "val_threshold_sweep": sweep, "selected": best_t}
    VAL_REPORT.parent.mkdir(parents=True, exist_ok=True)
    VAL_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved pure-NumPy lifting weights to:", OUT_WEIGHTS)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

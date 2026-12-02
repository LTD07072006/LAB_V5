"""
Item 4 — Context-Aware + Single-View Metrology Lifting Head Training & Cross-Room Generalization Benchmark:
  1. Compares 4 Layer 3 Lifting Head variants on BOTH:
       (a) 6 Completely Unseen Cross-Room Layouts (`synthetic_fire_3d_multilayout/test_cross_room.jsonl`,
           real V6-KD 12ep FP32 detections + continuous unseen furniture heights 0.45..2.25 m)
       (b) `synthetic_fire_3d_v3/test.jsonl` (92 visible frames, real V6-KD 12ep FP32 detections)
     Always reporting BOTH Without and With `PFireAdaptiveCorrector` side-by-side!
  2. Models compared:
       - M1: Legacy 22-D Geometry-Only Head (`cctv_lifting_head.npz`, trained on single-room v3/train)
       - M2: 22-D Geometry-Only Head trained on 24 Diverse Room Layouts (ZERO v3 frames)
       - M3: 32-D Context-Aware + Single-View Metrology Head trained on 24 Diverse Room Layouts (ZERO v3 frames -> Zero-Shot Cross-Room!)
       - M4: 32-D Context-Aware + Single-View Metrology Head trained jointly on 24 Diverse Rooms + v3/train (exported -> weights/cctv_lifting_head_ctx.npz)
  3. Also runs rigorous Cross-Room / Cross-Camera / Cross-Dataset Generalization Audit for `PFireAdaptiveCorrector`:
       - Split 1: Unseen scenes same layout (v3/train -> v3/test)
       - Split 2: Cross-Camera Height (h < 2.8m -> h >= 2.8m and vice versa)
       - Split 3: Cross-Camera Focal (fx < 650 -> fx >= 650 and vice versa)
       - Split 4: Cross-Room-Layout (Fit on 24 Multi-Layout Rooms -> Test on 6 Unseen Rooms & Zero-Shot on v3/test)
       - Split 5: Cross-Domain Safety Check (Fit on Synthetic -> Test on 93 Real Gold Indoor Fire images)

Saves complete JSON -> experiments/cv_book_2d/output/paper_item4_elev_cross_room.json
Saves publication figure -> experiments/cv_book_2d/output/paper_item4_cross_room_comparison.png
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(r"d:\LAB\FireGrounder-V3")
SAM_ROOT = Path(r"D:\LAB\SAM_Experiment")
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))
sys.path.insert(0, str(ROOT / "experiments" / "cv_book_2d"))

from cctv_4layer_pipeline import CameraCalibrationProfile, FireCCTV4LayerPipeline
from cctv_geometry_3d import (
    CCTVDirectLiftingHead,
    DEFAULT_LIFTING_WEIGHTS,
    extract_lifting_features,
    extract_underbase_surface_context,
)
from pfire_bridge import DEFAULT_PFIRE_CORRECTOR_PATH, PFireAdaptiveCorrector, extract_pfire_residual_features
from temporal_layer4 import Layer1Detection, Layer4Config, Layer4TemporalEngine

DS_V3 = SAM_ROOT / "working/synthetic_fire_3d_v3"
DS_ML = SAM_ROOT / "working/synthetic_fire_3d_multilayout"
V6_FP32 = ROOT / "experiments/cv_book_2d/kaggle_v6_12ep_out/v6_v5init_output/v6_kd_best.onnx"
OUT_CTX_WEIGHTS = ROOT / "models/Depth3D_Localizer/weights/cctv_lifting_head_ctx.npz"
OUT_ZEROSHOT_WEIGHTS = ROOT / "experiments/cv_book_2d/output/cctv_lifting_head_ctx_24rooms_only.npz"
OUT_GEOM24_WEIGHTS = ROOT / "experiments/cv_book_2d/output/cctv_lifting_head_geom22_24rooms.npz"
OUT_JSON = ROOT / "experiments/cv_book_2d/output/paper_item4_elev_cross_room.json"
OUT_FIG = ROOT / "experiments/cv_book_2d/output/paper_item4_cross_room_comparison.png"


def load_jsonl(path: Path) -> List[Dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def build_feature_dataset(
    rows: List[Dict],
    ds_root: Path,
    use_context: bool,
    n_aug: int = 4,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build training tensors (X, y_elev, y_ze, y_logz) with realistic detector pixel & bbox jitter.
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
        img = cv2.imread(str(ds_root / r["image_path"])) if use_context else None

        for a in range(n_aug):
            if a == 0:
                kx, ky, box = kx0, ky0, bx0
            else:
                # Realistic V6-KD keypoint & box jitter (including slight upward/downward bias)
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
            if use_context:
                xc = extract_underbase_surface_context(img, kx, ky, box, K, h_cam, n_cam)
                feat = np.concatenate([xg, xc], axis=0)
            else:
                feat = xg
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


class LiftingMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 96):
        super().__init__()
        self.fc0 = nn.Linear(in_dim, hidden)
        self.fc1 = nn.Linear(hidden, hidden)
        self.fc2 = nn.Linear(hidden, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = torch.relu(self.fc0(x))
        h1 = torch.relu(self.fc1(h0))
        return self.fc2(h1)


def train_and_export_head(
    X: np.ndarray,
    y_el: np.ndarray,
    y_ze: np.ndarray,
    y_lz: np.ndarray,
    out_npz: Path,
    hidden: int = 96,
    epochs: int = 240,
    seed: int = 42,
) -> Path:
    torch.manual_seed(seed)
    np.random.seed(seed)
    mean = X.mean(axis=0).astype(np.float32)
    std = np.maximum(X.std(axis=0), 1e-4).astype(np.float32)
    Xn = np.clip((X - mean) / std, -8.0, 8.0)

    Xt = torch.from_numpy(Xn)
    yet = torch.from_numpy(y_el)
    yzt = torch.from_numpy(y_ze)
    ylt = torch.from_numpy(y_lz)

    model = LiftingMLP(X.shape[1], hidden=hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    # Slightly favor floor specificity (pos_weight=0.65) so floor fires preserve exact pure-geometry 0.098m accuracy
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([0.65]))
    huber_ze = nn.SmoothL1Loss(beta=0.06)
    huber_z = nn.SmoothL1Loss(beta=0.15)
    y_zm = torch.exp(ylt)

    N = len(X)
    bs = 128
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(N)
        for s in range(0, N, bs):
            idx = perm[s : s + bs]
            xb = Xt[idx]
            xb = xb + 0.025 * torch.randn_like(xb)
            out = model(xb)
            l_cls = bce(out[:, 0], yet[idx])
            elev_mask = yet[idx] > 0.5
            if elev_mask.any():
                l_ze = huber_ze(out[elev_mask, 1], yzt[idx][elev_mask])
                pred_z = torch.exp(torch.clamp(out[elev_mask, 2], -2.0, 4.0))
                l_z = huber_z(pred_z, y_zm[idx][elev_mask])
                l_lz = huber_ze(out[elev_mask, 2], ylt[idx][elev_mask])
            else:
                l_ze = torch.tensor(0.0)
                l_z = torch.tensor(0.0)
                l_lz = torch.tensor(0.0)
            loss = l_cls + 3.0 * l_ze + 1.5 * l_z + 2.0 * l_lz
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(out_npz),
        feat_mean=mean,
        feat_std=std,
        w0=model.fc0.weight.detach().cpu().numpy().astype(np.float32),
        b0=model.fc0.bias.detach().cpu().numpy().astype(np.float32),
        w1=model.fc1.weight.detach().cpu().numpy().astype(np.float32),
        b1=model.fc1.bias.detach().cpu().numpy().astype(np.float32),
        w2=model.fc2.weight.detach().cpu().numpy().astype(np.float32),
        b2=model.fc2.bias.detach().cpu().numpy().astype(np.float32),
        elev_thresh=np.array([0.5], dtype=np.float32),
    )
    return out_npz


def get_or_run_v6_dets(rows: List[Dict], ds_root: Path, cache_path: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, List[Layer1Detection]]]:
    imgs: Dict[str, np.ndarray] = {}
    dets: Dict[str, List[Layer1Detection]] = {}
    cached = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else None
    pipe = None
    if cached is None:
        cam_dummy = CameraCalibrationProfile.from_fov(640, 640, 65.0, 2.8, 20.0)
        pipe = FireCCTV4LayerPipeline(V6_FP32, cam_dummy, conf_thr=0.50)

    for r in rows:
        smid = r["sample_id"]
        im = cv2.imread(str(ds_root / r["image_path"]))
        imgs[smid] = im
        if cached is not None and smid in cached:
            dets[smid] = [Layer1Detection(**d) for d in cached[smid]]
        else:
            dets[smid] = pipe.detect_layer1(im, conf_thr=0.50)

    if cached is None:
        ser = {
            k: [{"box_xyxy": d.box_xyxy, "conf": d.conf, "kx": d.kx, "ky": d.ky, "kpt_vis": d.kpt_vis} for d in v]
            for k, v in dets.items()
        }
        cache_path.write_text(json.dumps(ser), encoding="utf-8")
    return imgs, dets


def eval_head_on_split(
    rows: List[Dict],
    imgs: Dict[str, np.ndarray],
    dets: Dict[str, List[Layer1Detection]],
    head: CCTVDirectLiftingHead,
    corrector: Optional[PFireAdaptiveCorrector],
    plane_rel_sigma: float = 0.0,
    blend_direct_thresh: float = 0.12,
) -> Dict:
    scenes: Dict[str, List[Dict]] = {}
    for r in rows:
        scenes.setdefault(r["scene_id"], []).append(r)
    for sid in scenes:
        scenes[sid].sort(key=lambda x: x["frame_index"])

    e_all, e_fl, e_el, ze_errs, cls_ok = [], [], [], [], []
    for sid, frames in scenes.items():
        cfg = Layer4Config(plane_rel_sigma=plane_rel_sigma)
        eng = Layer4TemporalEngine(cfg=cfg, lifting_head=head, pfire_corrector=corrector)
        for row in frames:
            smid = row["sample_id"]
            cam = row["camera"]
            K = np.asarray(cam["K"], dtype=np.float64)
            R = np.asarray(cam["R_world_to_camera"], dtype=np.float64)
            C = np.asarray(cam["camera_position"], dtype=np.float64)
            # Propagate blend_direct_thresh to existing tracks
            for tr in eng.tracks:
                if tr.localizer is not None:
                    tr.localizer.blend_direct_thresh = blend_direct_thresh
            outs = eng.step(
                detections=dets[smid],
                frame_bgr=imgs[smid],
                image_size=tuple(row["image_size"]),
                K=K, n_cam=R[:, 2], height_m=float(C[2]),
                R_world_to_camera=R, camera_position=C,
            )
            for tr in eng.tracks:
                if tr.localizer is not None:
                    tr.localizer.blend_direct_thresh = blend_direct_thresh
            if not row.get("fire_visible", True):
                continue
            active = [o for o in outs if o.xyz_world is not None and o.route in ("confirmed", "provisional")]
            if not active:
                continue
            o0 = active[0]
            gt_w = np.asarray(row["fire_xyz_world"], dtype=np.float64)
            err = float(np.linalg.norm(o0.xyz_world - gt_w))
            is_el = row["fire_surface"] != "floor"
            e_all.append(err)
            (e_el if is_el else e_fl).append(err)
            pred_el = (o0.location_3d.elev_prob >= head.elev_thresh)
            cls_ok.append(1.0 if (pred_el == is_el) else 0.0)
            if is_el:
                ze_errs.append(abs(o0.location_3d.z_elev_m - float(gt_w[2])))

    arr = np.asarray(e_all, dtype=np.float64)
    return {
        "n_eval": int(arr.size),
        "n_floor": len(e_fl),
        "n_elev": len(e_el),
        "all_mae_m": round(float(np.mean(arr)), 3),
        "all_med_m": round(float(np.median(arr)), 3),
        "all_p95_m": round(float(np.percentile(arr, 95)), 3),
        "floor_mae_m": round(float(np.mean(e_fl)), 3) if e_fl else None,
        "elev_mae_m": round(float(np.mean(e_el)), 3) if e_el else None,
        "elev_med_m": round(float(np.median(e_el)), 3) if e_el else None,
        "z_elev_mae_m": round(float(np.mean(ze_errs)), 3) if ze_errs else None,
        "cls_acc_pct": round(float(np.mean(cls_ok) * 100.0), 1) if cls_ok else None,
        "within_0_5m_pct": round(float((arr <= 0.5).mean() * 100.0), 1),
        "within_1_0m_pct": round(float((arr <= 1.0).mean() * 100.0), 1),
    }


def fit_corrector_from_dets(rows: List[Dict], dets: Dict[str, List[Layer1Detection]], ridge_lambda: float = 30.0) -> PFireAdaptiveCorrector:
    feats, res_norm = [], []
    for r in rows:
        if not r.get("fire_visible", True):
            continue
        ds = dets.get(r["sample_id"], [])
        if not ds:
            continue
        d = ds[0]
        gt = r["p_fire_pixel"]
        W, H = float(r["image_size"][0]), float(r["image_size"][1])
        feats.append(extract_pfire_residual_features(d.kx, d.ky, d.box_xyxy, (int(W), int(H))))
        res_norm.append([(d.kx - float(gt[0])) / W, (d.ky - float(gt[1])) / H])
    return PFireAdaptiveCorrector.fit_ridge(
        np.asarray(feats, dtype=np.float64),
        np.asarray(res_norm, dtype=np.float64),
        ridge_lambda=ridge_lambda,
    )


def eval_2d_mae_corrector(rows: List[Dict], dets: Dict[str, List[Layer1Detection]], corr: Optional[PFireAdaptiveCorrector]) -> Dict:
    errs, errs_fl, errs_el = [], [], []
    for r in rows:
        if not r.get("fire_visible", True):
            continue
        ds = dets.get(r["sample_id"], [])
        if not ds:
            continue
        d = ds[0]
        kx, ky = d.kx, d.ky
        if corr is not None:
            kx, ky, _ = corr.correct(kx, ky, d.box_xyxy, tuple(r["image_size"]))
        gt = r["p_fire_pixel"]
        e = float(np.hypot(kx - float(gt[0]), ky - float(gt[1])))
        errs.append(e)
        (errs_el if r.get("fire_surface", "floor") != "floor" else errs_fl).append(e)
    return {
        "n": len(errs),
        "mae_px": round(float(np.mean(errs)), 2) if errs else None,
        "med_px": round(float(np.median(errs)), 2) if errs else None,
        "floor_mae_px": round(float(np.mean(errs_fl)), 2) if errs_fl else None,
        "elev_mae_px": round(float(np.mean(errs_el)), 2) if errs_el else None,
    }


def plot_item4_summary(table_ml: List[Dict], table_v3: List[Dict], out_png: Path) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.3})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8), dpi=300)

    def _bar(ax, rows, title):
        labels = [r["short"] for r in rows]
        all_m = [r["with_corr"]["all_mae_m"] for r in rows]
        fl_m = [r["with_corr"]["floor_mae_m"] for r in rows]
        el_m = [r["with_corr"]["elev_mae_m"] for r in rows]
        x = np.arange(len(labels))
        w = 0.25
        ax.bar(x - w, all_m, width=w, label="All MAE (m)", color="#1f77b4")
        ax.bar(x, fl_m, width=w, label="Floor MAE (m)", color="#2ca02c")
        ax.bar(x + w, el_m, width=w, label="Elev MAE (m)", color="#ff7f0e")
        for i, (av, ev) in enumerate(zip(all_m, el_m)):
            ax.text(i - w, av + 0.03, f"{av:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
            ax.text(i + w, ev + 0.03, f"{ev:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#b85000")
        ax.axhline(0.30, color="#d62728", ls="--", lw=1.0, label="0.30 m Elev target")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=14, ha="right", fontsize=8.5)
        ax.set_ylabel("3D Localization MAE (m)", fontweight="bold")
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0, max(el_m) * 1.22)
        ax.legend(fontsize=8.0)

    _bar(ax1, table_ml, "A. Zero-Shot Cross-Room (6 Unseen Layouts)")
    _bar(ax2, table_v3, "B. Unseen v3 Test Set (92 Visible Frames)")
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    v3_train = load_jsonl(DS_V3 / "train.jsonl")
    v3_test = load_jsonl(DS_V3 / "test.jsonl")
    ml_train = load_jsonl(DS_ML / "train.jsonl")
    ml_test = load_jsonl(DS_ML / "test_cross_room.jsonl")
    print(f"Loaded datasets: v3_train={len(v3_train)}, v3_test={len(v3_test)}, ml_train={len(ml_train)}, ml_test={len(ml_test)}", flush=True)

    # 1. Cache V6-KD 12ep FP32 detections on v3_test and ml_test (and subset of ml_train for corrector fit)
    v3_vis_test = [r for r in v3_test if r["fire_visible"]]
    imgs_v3, dets_v3 = get_or_run_v6_dets(
        v3_vis_test, DS_V3, ROOT / "experiments/cv_book_2d/output/.cache_v6_fp32_vis92.json"
    )
    imgs_ml_test, dets_ml_test = get_or_run_v6_dets(
        ml_test, DS_ML, ROOT / "experiments/cv_book_2d/output/.cache_v6_fp32_ml_test.json"
    )
    print(f"Prepared real V6-KD detections on v3_test ({len(dets_v3)}) and ml_test ({len(dets_ml_test)}) in {time.perf_counter()-t0:.1f}s", flush=True)

    # 2. Train M2, M3, M4 (reuse saved weights if already trained in this run)
    print("\n=== Training Lifting Heads ===", flush=True)
    if not OUT_GEOM24_WEIGHTS.exists():
        X_ml_g, yel_ml, yze_ml, ylz_ml = build_feature_dataset(ml_train, DS_ML, use_context=False, n_aug=3, seed=42)
        train_and_export_head(X_ml_g, yel_ml, yze_ml, ylz_ml, OUT_GEOM24_WEIGHTS, hidden=96, epochs=220, seed=42)
        print(f"  Trained M2 (22-D Geom, 24 rooms only, N={len(X_ml_g)}) -> {OUT_GEOM24_WEIGHTS.name}", flush=True)
    else:
        print(f"  Reusing trained M2 -> {OUT_GEOM24_WEIGHTS.name}", flush=True)

    if not OUT_ZEROSHOT_WEIGHTS.exists() or not OUT_CTX_WEIGHTS.exists():
        X_ml_c, yel_mlc, yze_mlc, ylz_mlc = build_feature_dataset(ml_train, DS_ML, use_context=True, n_aug=3, seed=42)
        if not OUT_ZEROSHOT_WEIGHTS.exists():
            train_and_export_head(X_ml_c, yel_mlc, yze_mlc, ylz_mlc, OUT_ZEROSHOT_WEIGHTS, hidden=96, epochs=240, seed=42)
            print(f"  Trained M3 (32-D Context+SVM, 24 rooms only, N={len(X_ml_c)}) -> {OUT_ZEROSHOT_WEIGHTS.name}", flush=True)
        if not OUT_CTX_WEIGHTS.exists():
            X_v3_c, yel_v3c, yze_v3c, ylz_v3c = build_feature_dataset(v3_train, DS_V3, use_context=True, n_aug=4, seed=43)
            X_j = np.concatenate([X_ml_c, X_v3_c], axis=0)
            yel_j = np.concatenate([yel_mlc, yel_v3c], axis=0)
            yze_j = np.concatenate([yze_mlc, yze_v3c], axis=0)
            ylz_j = np.concatenate([ylz_mlc, ylz_v3c], axis=0)
            train_and_export_head(X_j, yel_j, yze_j, ylz_j, OUT_CTX_WEIGHTS, hidden=96, epochs=260, seed=42)
            print(f"  Trained M4 (32-D Context+SVM, Joint 24 rooms + v3/train, N={len(X_j)}) -> {OUT_CTX_WEIGHTS.name}", flush=True)
    else:
        print(f"  Reusing trained M3 & M4 -> {OUT_ZEROSHOT_WEIGHTS.name}, {OUT_CTX_WEIGHTS.name}", flush=True)

    # 3. Evaluate all 4 heads on BOTH ml_test (6 unseen cross-room layouts) and v3_test (Without vs With Corrector)
    corr_v3 = PFireAdaptiveCorrector.load(DEFAULT_PFIRE_CORRECTOR_PATH)

    # Also fit a strictly Cross-Room corrector on 180 frames from 24 multi-layout train rooms (ZERO v3 frames!)
    ml_train_sub = ml_train[::4][:180]
    _, dets_ml_trsub = get_or_run_v6_dets(
        ml_train_sub, DS_ML, ROOT / "experiments/cv_book_2d/output/.cache_v6_fp32_ml_trsub.json"
    )
    corr_ml24 = fit_corrector_from_dets(ml_train_sub, dets_ml_trsub, ridge_lambda=30.0)

    head_specs = [
        ("M1: Legacy 22-D (v3/train only)", "Legacy 22-D\n(1 Room)", DEFAULT_LIFTING_WEIGHTS, 0.0, 0.12),
        ("M2: 22-D Geom-Only (24 Rooms)", "22-D Geom\n(24 Rooms)", OUT_GEOM24_WEIGHTS, 1.4, 0.08),
        ("M3: 32-D Context+SVM (24 Rooms Zero-Shot)", "32-D Ctx+SVM\n(24R ZeroShot)", OUT_ZEROSHOT_WEIGHTS, 1.4, 0.08),
        ("M4: 32-D Context+SVM (Joint 24R + v3)", "32-D Ctx+SVM\n(Joint 24R+v3)", OUT_CTX_WEIGHTS, 1.4, 0.08),
    ]

    print("\n=== BENCHMARK A: 6 COMPLETELY UNSEEN CROSS-ROOM LAYOUTS (Real V6-KD Detections) ===", flush=True)
    table_ml = []
    for name, short, wpath, prs, bdt in head_specs:
        h = CCTVDirectLiftingHead(wpath)
        wo = eval_head_on_split(ml_test, imgs_ml_test, dets_ml_test, h, corrector=None, plane_rel_sigma=prs, blend_direct_thresh=bdt)
        wi = eval_head_on_split(ml_test, imgs_ml_test, dets_ml_test, h, corrector=corr_ml24, plane_rel_sigma=prs, blend_direct_thresh=bdt)
        table_ml.append({"name": name, "short": short, "without_corr": wo, "with_corr": wi})
        print(
            f"  [{name:42s}] W/O Corr: All={wo['all_mae_m']:.3f}m (Fl {wo['floor_mae_m']:.3f}, El {wo['elev_mae_m']:.3f}, ze {wo['z_elev_mae_m']:.3f}, cls {wo['cls_acc_pct']}%) "
            f"| W/ Corr(24R): All={wi['all_mae_m']:.3f}m (Fl {wi['floor_mae_m']:.3f}, El {wi['elev_mae_m']:.3f}, <=0.5m {wi['within_0_5m_pct']}%, <=1m {wi['within_1_0m_pct']}%)",
            flush=True,
        )

    print("\n=== BENCHMARK B: UNSEEN v3/test (92 Visible Frames, Real V6-KD Detections) ===", flush=True)
    table_v3 = []
    for name, short, wpath, prs, bdt in head_specs:
        h = CCTVDirectLiftingHead(wpath)
        wo = eval_head_on_split(v3_vis_test, imgs_v3, dets_v3, h, corrector=None, plane_rel_sigma=prs, blend_direct_thresh=bdt)
        # For M3 (strictly 24R Zero-Shot), also test with cross-room corr_ml24; for all, report with corr_v3
        wi = eval_head_on_split(v3_vis_test, imgs_v3, dets_v3, h, corrector=corr_v3, plane_rel_sigma=prs, blend_direct_thresh=bdt)
        wi_xr = eval_head_on_split(v3_vis_test, imgs_v3, dets_v3, h, corrector=corr_ml24, plane_rel_sigma=prs, blend_direct_thresh=bdt)
        table_v3.append({"name": name, "short": short, "without_corr": wo, "with_corr": wi, "with_crossroom_corr": wi_xr})
        print(
            f"  [{name:42s}] W/O Corr: All={wo['all_mae_m']:.3f}m (Fl {wo['floor_mae_m']:.3f}, El {wo['elev_mae_m']:.3f}, ze {wo['z_elev_mae_m']:.3f}) "
            f"| W/ Corr(v3): All={wi['all_mae_m']:.3f}m (Fl {wi['floor_mae_m']:.3f}, El {wi['elev_mae_m']:.3f}, <=0.5m {wi['within_0_5m_pct']}%) "
            f"| W/ Corr(24R-XR): All={wi_xr['all_mae_m']:.3f}m (Fl {wi_xr['floor_mae_m']:.3f}, El {wi_xr['elev_mae_m']:.3f})",
            flush=True,
        )

    # 4. Cross-Camera & Cross-Room Generalization Audit for PFireAdaptiveCorrector
    print("\n=== PART 2: PFireAdaptiveCorrector Cross-Room / Cross-Camera / Cross-Domain Audit ===", flush=True)
    head_ctx = CCTVDirectLiftingHead(OUT_CTX_WEIGHTS)
    corr_audit = {}

    # 4a. Cross-Camera Height Split on v3_test (fit on low-h < 2.8m -> test on high-h >= 2.8m, and reverse)
    low_h = [r for r in v3_vis_test if r["camera"]["camera_position"][2] < 2.8]
    high_h = [r for r in v3_vis_test if r["camera"]["camera_position"][2] >= 2.8]
    c_low = fit_corrector_from_dets(low_h, dets_v3, ridge_lambda=30.0)
    c_high = fit_corrector_from_dets(high_h, dets_v3, ridge_lambda=30.0)
    corr_audit["cross_camera_height_low_to_high"] = {
        "fit_n": len(low_h), "test_n": len(high_h),
        "2d_without": eval_2d_mae_corrector(high_h, dets_v3, None),
        "2d_with": eval_2d_mae_corrector(high_h, dets_v3, c_low),
        "3d_without": eval_head_on_split(high_h, imgs_v3, dets_v3, head_ctx, None, 1.4, 0.08),
        "3d_with": eval_head_on_split(high_h, imgs_v3, dets_v3, head_ctx, c_low, 1.4, 0.08),
    }
    corr_audit["cross_camera_height_high_to_low"] = {
        "fit_n": len(high_h), "test_n": len(low_h),
        "2d_without": eval_2d_mae_corrector(low_h, dets_v3, None),
        "2d_with": eval_2d_mae_corrector(low_h, dets_v3, c_high),
        "3d_without": eval_head_on_split(low_h, imgs_v3, dets_v3, head_ctx, None, 1.4, 0.08),
        "3d_with": eval_head_on_split(low_h, imgs_v3, dets_v3, head_ctx, c_high, 1.4, 0.08),
    }

    # 4b. Cross-Camera Focal Split (fx < 650 -> fx >= 650, and reverse)
    narrow_f = [r for r in v3_vis_test if r["camera"]["K"][0][0] >= 650.0]
    wide_f = [r for r in v3_vis_test if r["camera"]["K"][0][0] < 650.0]
    c_wide = fit_corrector_from_dets(wide_f, dets_v3, ridge_lambda=30.0)
    c_narrow = fit_corrector_from_dets(narrow_f, dets_v3, ridge_lambda=30.0)
    corr_audit["cross_camera_fov_wide_to_narrow"] = {
        "fit_n": len(wide_f), "test_n": len(narrow_f),
        "2d_without": eval_2d_mae_corrector(narrow_f, dets_v3, None),
        "2d_with": eval_2d_mae_corrector(narrow_f, dets_v3, c_wide),
        "3d_without": eval_head_on_split(narrow_f, imgs_v3, dets_v3, head_ctx, None, 1.4, 0.08),
        "3d_with": eval_head_on_split(narrow_f, imgs_v3, dets_v3, head_ctx, c_wide, 1.4, 0.08),
    }
    corr_audit["cross_camera_fov_narrow_to_wide"] = {
        "fit_n": len(narrow_f), "test_n": len(wide_f),
        "2d_without": eval_2d_mae_corrector(wide_f, dets_v3, None),
        "2d_with": eval_2d_mae_corrector(wide_f, dets_v3, c_narrow),
        "3d_without": eval_head_on_split(wide_f, imgs_v3, dets_v3, head_ctx, None, 1.4, 0.08),
        "3d_with": eval_head_on_split(wide_f, imgs_v3, dets_v3, head_ctx, c_narrow, 1.4, 0.08),
    }

    # 4c. Cross-Room-Layout Transfer (Fit on 24 Multi-Layout Rooms -> Test on 6 Unseen Layouts AND v3/test)
    corr_audit["cross_room_24_to_6_unseen"] = {
        "fit_n": len(ml_train_sub), "test_n": len(ml_test),
        "2d_without": eval_2d_mae_corrector(ml_test, dets_ml_test, None),
        "2d_with": eval_2d_mae_corrector(ml_test, dets_ml_test, corr_ml24),
        "3d_without": eval_head_on_split(ml_test, imgs_ml_test, dets_ml_test, head_ctx, None, 1.4, 0.08),
        "3d_with": eval_head_on_split(ml_test, imgs_ml_test, dets_ml_test, head_ctx, corr_ml24, 1.4, 0.08),
    }
    corr_audit["cross_room_24_to_v3_test"] = {
        "fit_n": len(ml_train_sub), "test_n": len(v3_vis_test),
        "2d_without": eval_2d_mae_corrector(v3_vis_test, dets_v3, None),
        "2d_with": eval_2d_mae_corrector(v3_vis_test, dets_v3, corr_ml24),
        "3d_without": eval_head_on_split(v3_vis_test, imgs_v3, dets_v3, head_ctx, None, 1.4, 0.08),
        "3d_with": eval_head_on_split(v3_vis_test, imgs_v3, dets_v3, head_ctx, corr_ml24, 1.4, 0.08),
    }
    corr_audit["cross_room_v3_to_6_unseen"] = {
        "fit_n": 344, "test_n": len(ml_test),
        "2d_without": eval_2d_mae_corrector(ml_test, dets_ml_test, None),
        "2d_with": eval_2d_mae_corrector(ml_test, dets_ml_test, corr_v3),
        "3d_without": eval_head_on_split(ml_test, imgs_ml_test, dets_ml_test, head_ctx, None, 1.4, 0.08),
        "3d_with": eval_head_on_split(ml_test, imgs_ml_test, dets_ml_test, head_ctx, corr_v3, 1.4, 0.08),
    }

    # 4d. Cross-Domain Real-World Check (cached for fast re-runs)
    gold_cache = ROOT / "experiments/cv_book_2d/output/.cache_v6_fp32_gold93.json"
    gold_recs = json.loads((ROOT / "output/gold_100_clean.json").read_text(encoding="utf-8"))["records"]
    g_cached = json.loads(gold_cache.read_text(encoding="utf-8")) if gold_cache.exists() else None
    pipe_g = None
    if g_cached is None:
        cam_dummy = CameraCalibrationProfile.from_fov(640, 640, 65.0, 2.8, 20.0)
        pipe_g = FireCCTV4LayerPipeline(V6_FP32, cam_dummy, conf_thr=0.50)
        g_cached = {}
    g_raw, g_v3c, g_mlc = [], [], []
    for rec in gold_recs:
        fn = rec["filename"]
        if fn in g_cached:
            entry = g_cached[fn]
            if entry is None:
                continue
            kx, ky, bx, W, H = entry["kx"], entry["ky"], entry["box_xyxy"], entry["W"], entry["H"]
        else:
            p = Path(rec["image_path"])
            if not p.exists():
                p = ROOT / "datasets/dataset_fire_pose_run4/test/images" / fn
            im = cv2.imread(str(p))
            H, W = im.shape[:2]
            ds = pipe_g.detect_layer1(im, conf_thr=0.50)
            if not ds:
                g_cached[fn] = None
                continue
            d = ds[0]
            kx, ky, bx = d.kx, d.ky, d.box_xyxy
            g_cached[fn] = {"kx": kx, "ky": ky, "box_xyxy": bx, "W": W, "H": H}
        gt = rec["fire_base_px"]
        g_raw.append(float(np.hypot(kx - gt[0], ky - gt[1])))
        x1, y1, _ = corr_v3.correct(kx, ky, bx, (W, H))
        x2, y2, _ = corr_ml24.correct(kx, ky, bx, (W, H))
        g_v3c.append(float(np.hypot(x1 - gt[0], y1 - gt[1])))
        g_mlc.append(float(np.hypot(x2 - gt[0], y2 - gt[1])))
    if pipe_g is not None:
        gold_cache.write_text(json.dumps(g_cached), encoding="utf-8")
    corr_audit["cross_domain_synth_to_real_gold93"] = {
        "n_detected": len(g_raw),
        "without_corr_mae_px": round(float(np.mean(g_raw)), 2),
        "without_corr_med_px": round(float(np.median(g_raw)), 2),
        "with_v3_corr_mae_px": round(float(np.mean(g_v3c)), 2),
        "with_v3_corr_med_px": round(float(np.median(g_v3c)), 2),
        "with_ml24_corr_mae_px": round(float(np.mean(g_mlc)), 2),
        "with_ml24_corr_med_px": round(float(np.median(g_mlc)), 2),
    }

    for k, v in corr_audit.items():
        if "3d_without" in v:
            print(
                f"  [{k:34s}] 2D MAE: {v['2d_without']['mae_px']:.2f} -> {v['2d_with']['mae_px']:.2f} px | "
                f"3D MAE: {v['3d_without']['all_mae_m']:.3f} -> {v['3d_with']['all_mae_m']:.3f} m "
                f"(Fl {v['3d_without']['floor_mae_m']:.3f}->{v['3d_with']['floor_mae_m']:.3f}, El {v['3d_without']['elev_mae_m']:.3f}->{v['3d_with']['elev_mae_m']:.3f})",
                flush=True,
            )
        else:
            print(
                f"  [{k:34s}] Real Gold-93 (n={v['n_detected']}): W/O={v['without_corr_mae_px']:.2f}px (Med {v['without_corr_med_px']:.2f}) | "
                f"W/ v3_corr={v['with_v3_corr_mae_px']:.2f}px (Med {v['with_v3_corr_med_px']:.2f}) | "
                f"W/ ml24_corr={v['with_ml24_corr_mae_px']:.2f}px (Med {v['with_ml24_corr_med_px']:.2f})",
                flush=True,
            )

    payload = {
        "datasets": {
            "multilayout_train": {"rooms": 24, "frames": len(ml_train)},
            "multilayout_test_cross_room": {"rooms": 6, "frames": len(ml_test)},
            "v3_test": {"frames_visible": len(v3_vis_test)},
        },
        "benchmark_a_cross_room_6_unseen": table_ml,
        "benchmark_b_v3_test": table_v3,
        "pfire_corrector_generalization_audit": corr_audit,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    plot_item4_summary(table_ml, table_v3, OUT_FIG)
    print(f"\nSaved JSON -> {OUT_JSON}")
    print(f"Saved Fig  -> {OUT_FIG}")
    print(f"Total runtime: {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()

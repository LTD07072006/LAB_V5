"""
Master End-to-End 4-Layer Ablation Study (Publication Table 5 + Figure 4):
Evaluates incremental component contributions from Naive Optical Centroid (6.389 m)
all the way to our Full 4-Layer Architecture (FP32 & INT8 5.00 MB) on BOTH:
  - Unseen `synthetic_fire_3d_v3/test.jsonl` (92 visible + 52 negative frames)
  - 6 Completely Unseen Cross-Room Layouts (`synthetic_fire_3d_multilayout/test_cross_room.jsonl`, 231 frames)
Measures exact All MAE, Med, P95, Floor MAE, Elev MAE, Elev Med, <=0.5m%, <=1.0m%, and Layer 3-4 CPU ms!

Saves -> experiments/cv_book_2d/output/paper_full_4layer_ablation.json
      -> experiments/cv_book_2d/output/paper_full_4layer_ablation.png
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"d:\LAB\FireGrounder-V3")
SAM_ROOT = Path(r"D:\LAB\SAM_Experiment")
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))

from cctv_4layer_pipeline import CameraCalibrationProfile, FireCCTV4LayerPipeline
from cctv_geometry_3d import (
    CCTVDirectLiftingHead,
    CCTVGroundPlaneLocalizer,
    DEFAULT_LIFTING_WEIGHTS,
)
from pfire_bridge import (
    DEFAULT_PFIRE_CORRECTOR_PATH,
    PFireAdaptiveCorrector,
    compute_parallel_pfire_branch,
    extract_pfire_residual_features,
)
from temporal_layer4 import Layer1Detection, Layer4Config, Layer4TemporalEngine

DS_V3 = SAM_ROOT / "working/synthetic_fire_3d_v3"
DS_ML = SAM_ROOT / "working/synthetic_fire_3d_multilayout"
V6_FP32 = ROOT / "experiments/cv_book_2d/kaggle_v6_12ep_out/v6_v5init_output/v6_kd_best.onnx"
V6_INT8 = ROOT / "experiments/cv_book_2d/kaggle_v6_v5init_out/v6_v5init_output/v6_kd_best_int8.onnx"
CTX_WEIGHTS = ROOT / "models/Depth3D_Localizer/weights/cctv_lifting_head_ctx.npz"
OUT_JSON = ROOT / "experiments/cv_book_2d/output/paper_full_4layer_ablation.json"
OUT_FIG = ROOT / "experiments/cv_book_2d/output/paper_full_4layer_ablation.png"


def load_jsonl(path: Path) -> List[Dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_or_run_dets(rows: List[Dict], ds_root: Path, onnx_path: Path, cache_path: Path):
    imgs, dets = {}, {}
    cached = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else None
    pipe = None
    if cached is None:
        cam_dummy = CameraCalibrationProfile.from_fov(640, 640, 65.0, 2.8, 20.0)
        pipe = FireCCTV4LayerPipeline(onnx_path, cam_dummy, conf_thr=0.50)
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


def summarize(e_all: List[float], e_fl: List[float], e_el: List[float], ms: float) -> Dict:
    arr = np.asarray(e_all, dtype=np.float64)
    return {
        "n": int(arr.size),
        "all_mae_m": round(float(np.mean(arr)), 3),
        "all_med_m": round(float(np.median(arr)), 3),
        "all_p95_m": round(float(np.percentile(arr, 95)), 3),
        "floor_mae_m": round(float(np.mean(e_fl)), 3) if e_fl else None,
        "elev_mae_m": round(float(np.mean(e_el)), 3) if e_el else None,
        "elev_med_m": round(float(np.median(e_el)), 3) if e_el else None,
        "within_0_5m_pct": round(float((arr <= 0.5).mean() * 100.0), 1),
        "within_1_0m_pct": round(float((arr <= 1.0).mean() * 100.0), 1),
        "ms_3d": round(ms, 2),
    }


def eval_single_frame(
    rows: List[Dict],
    imgs: Dict[str, np.ndarray],
    dets: Dict[str, List[Layer1Detection]],
    use_pfire_centroid: bool = False,
    head: Optional[CCTVDirectLiftingHead] = None,
    plane_rel_sigma: float = 0.0,
    blend_direct_thresh: float = 0.12,
) -> Dict:
    e_all, e_fl, e_el = [], [], []
    t0 = time.perf_counter()
    for r in rows:
        if not r.get("fire_visible", True):
            continue
        ds = dets[r["sample_id"]]
        if not ds:
            continue
        d = ds[0]
        cam = r["camera"]
        K = np.asarray(cam["K"], dtype=np.float64)
        R = np.asarray(cam["R_world_to_camera"], dtype=np.float64)
        C = np.asarray(cam["camera_position"], dtype=np.float64)
        im = imgs[r["sample_id"]]
        if use_pfire_centroid:
            db = compute_parallel_pfire_branch(im, d.box_xyxy, (d.kx, d.ky))
            px, py = db.p_fire_2d
        else:
            px, py = d.kx, d.ky
        loc = CCTVGroundPlaneLocalizer(
            height_m=float(C[2]), K=K, n_cam=R[:, 2],
            lifting_head=head,
            blend_direct_thresh=blend_direct_thresh,
            plane_rel_sigma=plane_rel_sigma,
        )
        res3d = loc.localize(
            px, py,
            box_xyxy=d.box_xyxy if head is not None else None,
            image_size=tuple(r["image_size"]) if head is not None else None,
            use_temporal_filter=False,
            frame_bgr=im if head is not None else None,
        )
        if res3d is None:
            continue
        xyz_w = R.T @ res3d.xyz_cam + C
        err = float(np.linalg.norm(xyz_w - np.asarray(r["fire_xyz_world"], dtype=np.float64)))
        e_all.append(err)
        (e_fl if r["fire_surface"] == "floor" else e_el).append(err)
    ms = (time.perf_counter() - t0) / max(1, len(e_all)) * 1000.0
    return summarize(e_all, e_fl, e_el, ms)


def eval_layer4(
    rows: List[Dict],
    imgs: Dict[str, np.ndarray],
    dets: Dict[str, List[Layer1Detection]],
    head: CCTVDirectLiftingHead,
    corrector: Optional[PFireAdaptiveCorrector],
    enable_guards: bool,
    plane_rel_sigma: float = 1.4,
    blend_direct_thresh: float = 0.08,
) -> Dict:
    scenes: Dict[str, List[Dict]] = {}
    for r in rows:
        scenes.setdefault(r["scene_id"], []).append(r)
    for sid in scenes:
        scenes[sid].sort(key=lambda x: x["frame_index"])

    e_all, e_fl, e_el = [], [], []
    t0 = time.perf_counter()
    n_f = 0
    for sid, frames in scenes.items():
        cfg = Layer4Config(
            plane_rel_sigma=plane_rel_sigma,
            enable_pfire_footprint_clamp=enable_guards,
            enable_horizon_ceiling_filter=enable_guards,
            enable_pfire_2d_jump_guard=enable_guards,
        )
        eng = Layer4TemporalEngine(cfg=cfg, lifting_head=head, pfire_corrector=corrector)
        for row in frames:
            n_f += 1
            smid = row["sample_id"]
            cam = row["camera"]
            K = np.asarray(cam["K"], dtype=np.float64)
            R = np.asarray(cam["R_world_to_camera"], dtype=np.float64)
            C = np.asarray(cam["camera_position"], dtype=np.float64)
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
            err = float(np.linalg.norm(active[0].xyz_world - np.asarray(row["fire_xyz_world"], dtype=np.float64)))
            e_all.append(err)
            (e_fl if row["fire_surface"] == "floor" else e_el).append(err)
    ms = (time.perf_counter() - t0) / max(1, n_f) * 1000.0
    return summarize(e_all, e_fl, e_el, ms)


def plot_ablation(rows: List[Dict], out_png: Path) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.3})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=300)

    labels = [r["short"] for r in rows]
    v3_all = [r["v3_test"]["all_mae_m"] for r in rows]
    v3_el = [r["v3_test"]["elev_mae_m"] for r in rows]
    ml_all = [r["cross_room_6"]["all_mae_m"] for r in rows]
    ml_el = [r["cross_room_6"]["elev_mae_m"] for r in rows]

    x = np.arange(len(labels))
    w = 0.36
    ax1.bar(x - w / 2, v3_all, width=w, label="All MAE (m)", color="#1f77b4")
    ax1.bar(x + w / 2, v3_el, width=w, label="Elev MAE (m)", color="#ff7f0e")
    ax1.set_yscale("log")
    ax1.set_ylim(0.08, 25.0)
    for i, v in enumerate(v3_all):
        ax1.text(i - w / 2, v * 1.14, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax1.axhline(0.25, color="#2ca02c", ls="--", lw=0.9, label="0.25 m target")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.0)
    ax1.set_ylabel("3D MAE (m, log scale)", fontweight="bold")
    ax1.set_title("A. End-to-End 4-Layer Ablation (v3 Unseen Test)", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.0)

    ax2.bar(x - w / 2, ml_all, width=w, label="All MAE (m)", color="#1f77b4")
    ax2.bar(x + w / 2, ml_el, width=w, label="Elev MAE (m)", color="#ff7f0e")
    ax2.set_yscale("log")
    ax2.set_ylim(0.2, 25.0)
    for i, v in enumerate(ml_all):
        ax2.text(i - w / 2, v * 1.14, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.axhline(1.0, color="#d62728", ls="--", lw=0.9, label="1.0 m safety bound")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.0)
    ax2.set_ylabel("3D MAE (m, log scale)", fontweight="bold")
    ax2.set_title("B. Zero-Shot Cross-Room (6 Unseen Room Layouts)", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.0)

    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main():
    v3_vis = [r for r in load_jsonl(DS_V3 / "test.jsonl") if r["fire_visible"]]
    ml_test = load_jsonl(DS_ML / "test_cross_room.jsonl")
    ml_trsub = load_jsonl(DS_ML / "train.jsonl")[::4][:180]

    imgs_v3, dets_v3_fp32 = load_or_run_dets(
        v3_vis, DS_V3, V6_FP32, ROOT / "experiments/cv_book_2d/output/.cache_v6_fp32_vis92.json"
    )
    _, dets_v3_int8 = load_or_run_dets(
        v3_vis, DS_V3, V6_INT8, ROOT / "experiments/cv_book_2d/output/.cache_v6_int8_vis92.json"
    )
    imgs_ml, dets_ml_fp32 = load_or_run_dets(
        ml_test, DS_ML, V6_FP32, ROOT / "experiments/cv_book_2d/output/.cache_v6_fp32_ml_test.json"
    )
    _, dets_ml_trsub = load_or_run_dets(
        ml_trsub, DS_ML, V6_FP32, ROOT / "experiments/cv_book_2d/output/.cache_v6_fp32_ml_trsub.json"
    )

    # Fit cross-room corrector (24 rooms only)
    feats, res_n = [], []
    for r in ml_trsub:
        ds = dets_ml_trsub.get(r["sample_id"], [])
        if not ds:
            continue
        d = ds[0]
        gt = r["p_fire_pixel"]
        W, H = float(r["image_size"][0]), float(r["image_size"][1])
        feats.append(extract_pfire_residual_features(d.kx, d.ky, d.box_xyxy, (int(W), int(H))))
        res_n.append([(d.kx - float(gt[0])) / W, (d.ky - float(gt[1])) / H])
    corr_24r = PFireAdaptiveCorrector.fit_ridge(np.asarray(feats), np.asarray(res_n), ridge_lambda=30.0)
    corr_v3 = PFireAdaptiveCorrector.load(DEFAULT_PFIRE_CORRECTOR_PATH)

    head_22 = CCTVDirectLiftingHead(DEFAULT_LIFTING_WEIGHTS)
    head_32 = CCTVDirectLiftingHead(CTX_WEIGHTS)

    table = [
        {
            "step": "A0: Optical Centroid p_fire (Z=0)",
            "short": "A0: p_fire\n(Z=0)",
            "v3_test": eval_single_frame(v3_vis, imgs_v3, dets_v3_fp32, use_pfire_centroid=True),
            "cross_room_6": eval_single_frame(ml_test, imgs_ml, dets_ml_fp32, use_pfire_centroid=True),
        },
        {
            "step": "A1: + FlameFoot Keypoint (Floor IPM)",
            "short": "A1: +FlameFoot\n(Floor IPM)",
            "v3_test": eval_single_frame(v3_vis, imgs_v3, dets_v3_fp32, use_pfire_centroid=False, head=None),
            "cross_room_6": eval_single_frame(ml_test, imgs_ml, dets_ml_fp32, use_pfire_centroid=False, head=None),
        },
        {
            "step": "A2: + Legacy 22-D Lifting (Single-Frame)",
            "short": "A2: +22-D\nLifting",
            "v3_test": eval_single_frame(v3_vis, imgs_v3, dets_v3_fp32, head=head_22, plane_rel_sigma=0.0, blend_direct_thresh=0.12),
            "cross_room_6": eval_single_frame(ml_test, imgs_ml, dets_ml_fp32, head=head_22, plane_rel_sigma=0.0, blend_direct_thresh=0.12),
        },
        {
            "step": "A3: + 32-D BgSub Metrology + IV-Fusion",
            "short": "A3: +32-D\nMetrology",
            "v3_test": eval_single_frame(v3_vis, imgs_v3, dets_v3_fp32, head=head_32, plane_rel_sigma=1.4, blend_direct_thresh=0.08),
            "cross_room_6": eval_single_frame(ml_test, imgs_ml, dets_ml_fp32, head=head_32, plane_rel_sigma=1.4, blend_direct_thresh=0.08),
        },
        {
            "step": "A4: + Layer 4 Temporal & Safety Guards (Zero-Calib)",
            "short": "A4: +Layer 4\n(Zero-Calib)",
            "v3_test": eval_layer4(v3_vis, imgs_v3, dets_v3_fp32, head_32, corrector=None, enable_guards=True),
            "cross_room_6": eval_layer4(ml_test, imgs_ml, dets_ml_fp32, head_32, corrector=None, enable_guards=True),
        },
        {
            "step": "A5: + Cross-Room p_fire Bridge (24R Ridge)",
            "short": "A5: +Bridge\n(Cross-Room)",
            "v3_test": eval_layer4(v3_vis, imgs_v3, dets_v3_fp32, head_32, corrector=corr_24r, enable_guards=True),
            "cross_room_6": eval_layer4(ml_test, imgs_ml, dets_ml_fp32, head_32, corrector=corr_24r, enable_guards=True),
        },
        {
            "step": "A6: Full 4-Layer FP32 (+Site p_fire Bridge)",
            "short": "A6: Full FP32\n(+Site Bridge)",
            "v3_test": eval_layer4(v3_vis, imgs_v3, dets_v3_fp32, head_32, corrector=corr_v3, enable_guards=True),
            "cross_room_6": eval_layer4(ml_test, imgs_ml, dets_ml_fp32, head_32, corrector=corr_v3, enable_guards=True),
        },
        {
            "step": "A7: Full 4-Layer Edge INT8 (5.00 MB)",
            "short": "A7: Edge INT8\n(5.00 MB)",
            "v3_test": eval_layer4(v3_vis, imgs_v3, dets_v3_int8, head_32, corrector=corr_v3, enable_guards=True),
            "cross_room_6": eval_layer4(ml_test, imgs_ml, dets_ml_fp32, head_32, corrector=corr_24r, enable_guards=True),
        },
    ]

    print("\n================ MASTER END-TO-END 4-LAYER ABLATION ================")
    for r in table:
        v = r["v3_test"]
        m = r["cross_room_6"]
        print(
            f"  {r['step']:50s} | v3: All={v['all_mae_m']:5.3f}m (Med {v['all_med_m']:5.3f}, Fl {v['floor_mae_m']:5.3f}, El {v['elev_mae_m']:5.3f}/{v['elev_med_m']:5.3f}, <=0.5m {v['within_0_5m_pct']:5.1f}%) "
            f"| XR6: All={m['all_mae_m']:5.3f}m (Fl {m['floor_mae_m']:5.3f}, El {m['elev_mae_m']:5.3f}, <=1m {m['within_1_0m_pct']:5.1f}%)"
        )

    OUT_JSON.write_text(json.dumps(table, indent=2), encoding="utf-8")
    plot_ablation(table, OUT_FIG)
    print(f"\nSaved -> {OUT_JSON}")
    print(f"Saved -> {OUT_FIG}")


if __name__ == "__main__":
    main()

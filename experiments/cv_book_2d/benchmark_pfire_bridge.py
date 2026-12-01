"""
Fit & Benchmark the `D:\LAB\SAM_Experiment` `p_fire` Bridge integrated into our 4-Layer CCTV Pipeline:
  1. Fit `PFireAdaptiveCorrector` (7-D resolution-invariant Ridge residual) strictly on `train.jsonl`,
     select regularization on `val.jsonl`, save -> `models/Depth3D_Localizer/weights/pfire_adaptive_v6.json`.
  2. Benchmark Before (Baseline 4-Layer) vs After (4-Layer + SAM_Experiment `p_fire` Bridge)
     on held-out 144-frame `test.jsonl` for BOTH `V6-12ep FP32` and `V6-3ep INT8`.
  3. Verify 2D Jump-Spike Interception, Horizon Ceiling-Light Filtering, Jacobian 3D Covariance,
     and Gold-93 Footprint Safety.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np

ROOT = Path(r"d:\LAB\FireGrounder-V3")
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))
sys.path.insert(0, str(ROOT / "experiments" / "cv_book_2d"))

from pfire_bridge import (
    DEFAULT_PFIRE_CORRECTOR_PATH,
    PFireAdaptiveCorrector,
    clamp_pfire_to_footprint,
    extract_pfire_residual_features,
    is_above_horizon_ceiling_light,
)
from temporal_layer4 import Layer1Detection, Layer4Config, Layer4TemporalEngine
from cctv_geometry_3d import CCTVDirectLiftingHead, DEFAULT_LIFTING_WEIGHTS
from cctv_4layer_pipeline import CameraCalibrationProfile, FireCCTV4LayerPipeline
from benchmark_v6_gold93 import load_benchmark_data

DATASET_3D = Path(r"D:\LAB\SAM_Experiment\working\synthetic_fire_3d_v3")
CACHE_DIR = ROOT / "experiments/cv_book_2d/kaggle_layer3_out/layer3_output"
V6_FP32 = ROOT / "experiments/cv_book_2d/kaggle_v6_12ep_out/v6_v5init_output/v6_kd_best.onnx"
V6_INT8 = ROOT / "experiments/cv_book_2d/kaggle_v6_v5init_out/v6_v5init_output/v6_kd_best_int8.onnx"
OUT_JSON = ROOT / "experiments/cv_book_2d/output/pfire_bridge_benchmark.json"


def fit_and_select_corrector() -> Dict:
    def load_split(split: str):
        dets = json.loads((CACHE_DIR / f"v6_12ep_dets_{split}.json").read_text(encoding="utf-8"))
        rows = [json.loads(l) for l in (DATASET_3D / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        feats, res_norm, raw_px, gt_px, boxes, sizes = [], [], [], [], [], []
        for r in rows:
            if not r["fire_visible"]:
                continue
            d = dets.get(r["sample_id"])
            if d is None:
                continue
            W, H = r["image_size"]
            kx, ky = d["kx"], d["ky"]
            gx, gy = r["p_fire_pixel"]
            feats.append(extract_pfire_residual_features(kx, ky, d["box_xyxy"], (W, H)))
            res_norm.append([(kx - gx) / W, (ky - gy) / H])
            raw_px.append([kx, ky])
            gt_px.append([gx, gy])
            boxes.append(d["box_xyxy"])
            sizes.append((W, H))
        return np.array(feats), np.array(res_norm), np.array(raw_px), np.array(gt_px), boxes, sizes

    Xtr, Rtr, _, _, _, _ = load_split("train")
    Xva, _, Pva, Gva, Bva, Sva = load_split("val")
    raw_val_mae = float(np.mean(np.linalg.norm(Pva - Gva, axis=1)))

    best_lam, best_mae, best_corr = None, 1e9, None
    for lam in (5.0, 15.0, 30.0, 50.0, 100.0):
        corr = PFireAdaptiveCorrector.fit_ridge(Xtr, Rtr, ridge_lambda=lam)
        errs = []
        for (kx, ky), (gx, gy), box, sz in zip(Pva, Gva, Bva, Sva):
            nx, ny, _ = corr.correct(kx, ky, box, sz)
            errs.append(float(np.hypot(nx - gx, ny - gy)))
        mae = float(np.mean(errs))
        if mae < best_mae:
            best_mae, best_lam, best_corr = mae, lam, corr

    best_corr.save(DEFAULT_PFIRE_CORRECTOR_PATH)
    print(f"[Fit Corrector] Selected ridge_lambda={best_lam} on VAL: 2D MAE {raw_val_mae:.3f}px -> {best_mae:.3f}px (saved -> {DEFAULT_PFIRE_CORRECTOR_PATH.name})")
    return {"ridge_lambda": best_lam, "val_raw_mae_px": round(raw_val_mae, 3), "val_corrected_mae_px": round(best_mae, 3)}


def eval_test_144(onnx_path: Path, use_corrector: bool, label: str) -> Dict:
    cam_dummy = CameraCalibrationProfile.from_fov(1280, 720, 70.0, 2.8, 20.0)
    pipe = FireCCTV4LayerPipeline(
        onnx_path=onnx_path,
        camera=cam_dummy,
        pfire_corrector_path=DEFAULT_PFIRE_CORRECTOR_PATH if use_corrector else None,
        conf_thr=0.50,
    )
    scenes: Dict[str, List[dict]] = {}
    for ln in (DATASET_3D / "test.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            scenes.setdefault(r["scene_id"], []).append(r)
    for sid in scenes:
        scenes[sid].sort(key=lambda r: r["frame_index"])

    errs_all, errs_fl, errs_el, errs_2d, sig_norms, within_2sigma = [], [], [], [], [], []
    total_vis = total_neg = fp_neg = 0

    for sid, frames in scenes.items():
        pipe.reset()
        for row in frames:
            img = cv2.imread(str(DATASET_3D / row["image_path"]))
            cam = row["camera"]
            prof = CameraCalibrationProfile(
                K=np.asarray(cam["K"], dtype=np.float64),
                height_m=float(cam["camera_position"][2]),
                R_world_to_camera=np.asarray(cam["R_world_to_camera"], dtype=np.float64),
                camera_position=np.asarray(cam["camera_position"], dtype=np.float64),
            )
            outs = pipe.process_frame(img, camera_override=prof)
            active = [o for o in outs if o.location_3d is not None and o.xyz_world is not None and o.route in ("confirmed", "provisional")]
            if row["fire_visible"]:
                total_vis += 1
                if active:
                    best = active[0]
                    err = float(np.linalg.norm(best.xyz_world - np.asarray(row["fire_xyz_world"], dtype=np.float64)))
                    errs_all.append(err)
                    (errs_fl if row["fire_surface"] == "floor" else errs_el).append(err)
                    errs_2d.append(float(np.hypot(best.detection.kx - row["p_fire_pixel"][0], best.detection.ky - row["p_fire_pixel"][1])))
                    if best.location_3d.sigma_xyz_m is not None:
                        sn = float(np.linalg.norm(best.location_3d.sigma_xyz_m))
                        sig_norms.append(sn)
                        within_2sigma.append(err <= 2.5 * sn)
            else:
                total_neg += 1
                fp_neg += int(any(o.alert for o in outs))

    res = {
        "label": label,
        "vis_recall_pct": round(len(errs_all) / total_vis * 100.0, 1),
        "fp_neg": fp_neg,
        "2d_mae_px": round(float(np.mean(errs_2d)), 2),
        "2d_med_px": round(float(np.median(errs_2d)), 2),
        "3d_all_mae_m": round(float(np.mean(errs_all)), 3),
        "3d_all_med_m": round(float(np.median(errs_all)), 3),
        "3d_floor_mae_m": round(float(np.mean(errs_fl)), 3),
        "3d_elev_mae_m": round(float(np.mean(errs_el)), 3),
        "mean_jacobian_sigma_3d_m": round(float(np.mean(sig_norms)), 3) if sig_norms else None,
        "cov_2_5sigma_capture_pct": round(float(np.mean(within_2sigma) * 100.0), 1) if within_2sigma else None,
    }
    print(
        f"[{label:30s}] 2D={res['2d_mae_px']:4.2f}px (Med {res['2d_med_px']:4.2f}px) | "
        f"3D_All={res['3d_all_mae_m']}m (Med {res['3d_all_med_m']}m) | "
        f"Floor={res['3d_floor_mae_m']}m | Elev={res['3d_elev_mae_m']}m | "
        f"JacSigma={res['mean_jacobian_sigma_3d_m']}m"
    )
    return res


def test_2d_jump_and_horizon_guards() -> Dict:
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    lifting = CCTVDirectLiftingHead(DEFAULT_LIFTING_WEIGHTS)
    eng = Layer4TemporalEngine(cfg=Layer4Config(), lifting_head=lifting, default_K=K, default_height_m=2.8, default_pitch_deg=20.0)
    frame = np.full((480, 640, 3), 50, dtype=np.uint8)

    # 1. Ceiling light strictly above horizon (pitch=10 deg down, y=20 -> ray points ~10 deg upward into ceiling)
    eng_ceil = Layer4TemporalEngine(cfg=Layer4Config(), lifting_head=lifting, default_K=K, default_height_m=2.8, default_pitch_deg=10.0)
    ceiling_det = Layer1Detection([300.0, 10.0, 340.0, 35.0], 0.90, 320.0, 20.0)
    assert is_above_horizon_ceiling_light(320.0, 20.0, K, eng_ceil.default_n_cam), "Ceiling light should be rejected!"
    assert not is_above_horizon_ceiling_light(320.0, 360.0, K, eng_ceil.default_n_cam), "Floor fire should pass!"
    assert len(eng_ceil.step([ceiling_det], frame_bgr=frame)) == 0, "Horizon filter failed in engine!"

    # 2. Isolated 1-frame 50px 2D p_fire glitch interception BEFORE Layer 3
    eng.reset()
    normal_det = Layer1Detection([280.0, 300.0, 360.0, 400.0], 0.88, 320.0, 395.0)
    glitch_det = Layer1Detection([280.0, 300.0, 360.0, 400.0], 0.88, 368.0, 365.0)  # 56px jump!
    o0 = eng.step([normal_det], frame_bgr=frame)[0]
    o1 = eng.step([normal_det], frame_bgr=frame)[0]
    o2 = eng.step([glitch_det], frame_bgr=frame)[0]
    # Guard must replace glitch (368, 365) back to (320, 395)
    assert abs(o2.detection.kx - 320.0) < 1e-3 and abs(o2.detection.ky - 395.0) < 1e-3, f"2D glitch leaked: {o2.detection}"
    print("[Guards PASS] Horizon ceiling-light filter + 1-frame 56px 2D p_fire glitch intercepted 100% before Layer 3!")
    return {"ceiling_filter_pass": True, "isolated_2d_jump_intercepted": True}


def test_gold93_footprint_safety() -> Dict:
    gold_recs, _ = load_benchmark_data()
    cam = CameraCalibrationProfile.from_fov(1280, 720, 70.0, 2.8, 20.0)
    pipe = FireCCTV4LayerPipeline(V6_FP32, cam, conf_thr=0.50)
    neg_img_dir = ROOT / "datasets/dataset_fire_pose_run4/test/images"

    raw_errs, clamp_errs = [], []
    n_clamped = 0
    for rec in gold_recs:
        p = Path(rec["image_path"])
        if not p.exists():
            p = neg_img_dir / rec["filename"]
        img = cv2.imread(str(p))
        dets = pipe.detect_layer1(img, conf_thr=0.50)
        if not dets:
            continue
        best = dets[0]
        gt = rec["fire_base_px"]
        raw_errs.append(float(np.hypot(best.kx - gt[0], best.ky - gt[1])))
        cx, cy, was_c = clamp_pfire_to_footprint(best.kx, best.ky, best.box_xyxy, bottom_ratio=0.35)
        n_clamped += int(was_c)
        clamp_errs.append(float(np.hypot(cx - gt[0], cy - gt[1])))

    res = {
        "detected": len(raw_errs),
        "raw_mae_px": round(float(np.mean(raw_errs)), 2),
        "clamped_mae_px": round(float(np.mean(clamp_errs)), 2),
        "n_clamped": n_clamped,
    }
    print(f"[Gold-93 Safety] Detected={res['detected']}/93 | Raw MAE={res['raw_mae_px']}px -> Clamped MAE={res['clamped_mae_px']}px (clamped={n_clamped})")
    return res


def main():
    fit_info = fit_and_select_corrector()
    guards_info = test_2d_jump_and_horizon_guards()

    print("\n=== 144-Frame 3D Test Comparison: Baseline 4-Layer vs 4-Layer + SAM_Experiment p_fire Bridge ===")
    b_fp32 = eval_test_144(V6_FP32, False, "FP32 Baseline 4-Layer")
    a_fp32 = eval_test_144(V6_FP32, True,  "FP32 + p_fire Bridge")
    b_int8 = eval_test_144(V6_INT8, False, "INT8 Baseline 4-Layer")
    a_int8 = eval_test_144(V6_INT8, True,  "INT8 + p_fire Bridge")

    gold_info = test_gold93_footprint_safety()

    report = {
        "corrector_fit_val": fit_info,
        "guards": guards_info,
        "test_144_3d": {
            "fp32_baseline": b_fp32,
            "fp32_pfire_bridge": a_fp32,
            "int8_baseline": b_int8,
            "int8_pfire_bridge": a_int8,
        },
        "gold93_footprint_safety": gold_info,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved report -> {OUT_JSON}")


if __name__ == "__main__":
    main()

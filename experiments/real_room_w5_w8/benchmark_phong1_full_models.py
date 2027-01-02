"""Full-Model Real-Room W5-W8 Benchmark on IMOU 1080p CCTV Footage (phong1).

Runs ALL available Tier 1 (offline cached) + Tier 2 (MoGe-2 ViT-S / ViT-L) models:
  - Part 1: 3D & 1-Shot H_bg benchmark on 3 independent ArUco elevated markers + 3 held-out floor corners
            (Z=0 IPM, DAv2-Metric Zero-Shot, DepthART-MNV4-S H_bg, DAv2-Rel-Small H_bg,
             DAv2-Metric-Indoor-Small H_bg, MoGe-2-ViT-S-Normal H_bg, MoGe-2-ViT-L-Normal H_bg, Oracle z_gt)
  - Part 2: Full Production FireCCTV4LayerPipeline (fast_edge_cpu()) on FULL-LENGTH real videos:
            * 010831.mp4 (667 frames, real elevated fire on blue stool 0.30 m) across all available H_bg priors
            * 005907.mp4 (1,014 frames, empty room + human walking in) with StaticBgGate + M-of-N
  - Part 3: Full 2D SOTA Detector & Layer-1 Component Ablation on sampled IMOU frames:
            * YOLO26n V6-KD (FP32, FP32+Stage2-Micro, FP32+Stage2-MNV3S, M3-INT8, INT8)
            * Teacher YOLO26s, YOLOv9s (D-Fire), YOLO12s (D-Fire), RT-DETR-L (D-Fire), DDAF Dense-b16
            * Keypoint refiner ablation: YOLO raw vs DSNT v7 (32.4K) vs DSNT v8b (13.5K)
  - Part 4: Save JSON summary + 2 high-DPI comparison charts.
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort

ROOT = Path(r"d:\LAB\FireGrounder-V3")
PHONG1 = ROOT / "experiments" / "real_room_w5_w8" / "phong1"
PRIORS_DIR = PHONG1 / "priors"
PRIORS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))

import real_room_calib_geom as g
from real_room_hbg_eval import compute_calibration_cov_3x3
from cctv_geometry_3d import CCTVGroundPlaneLocalizer
from cctv_4layer_pipeline import (
    AdaptiveLayer1Config,
    CameraCalibrationProfile,
    FireCCTV4LayerPipeline,
)
from conformal_3d_ellipsoid import MondrianConformal3DCalibrator, classify_conformal_stratum
from dsnt_uncertainty import DSNTUncertaintyEstimator
from stage2_roi_verifier import Stage2ContextROIVerifier
from static_bg_foreground_gate import StaticBackgroundForegroundGate
from static_elevation_prior import StaticRoomElevationPrior
from temporal_layer4 import Layer4Config

# Verified physical ground truth of phong1 (from user tape + ArUco measurements)
L_TILE = 2.01 / 5.0          # 0.402 m
H_CAM_GT = 1.905             # 190.5 cm
ARUCO_SIZE_M = 0.144         # 14.4 cm
TAPE_TOL_M = 0.012           # 1.2 cm

DARK_GROUT_SEEDS: Dict[Tuple[int, int], Tuple[float, float]] = {
    (1, 0): (804.0, 1022.0), (2, 0): (1071.0, 1018.0),
    (0, 1): (562.0, 804.0),  (1, 1): (811.0, 802.0),  (2, 1): (1055.0, 796.0), (3, 1): (1298.0, 789.0),
    (1, 2): (815.0, 615.0),  (2, 2): (1038.0, 611.0), (3, 2): (1258.0, 603.0),
}
C6_FAST_KEYS = [(0, 1), (3, 1), (1, 0), (2, 0), (1, 2), (3, 2)]

ARUCO_SPECS = [
    ("phong1_20270101_010619.jpg", "blue_stool_fire_pos", 0.30),
    ("phong1_20270101_015754.jpg", "metal_stool_back",    0.70),
    ("phong1_20270101_021940.jpg", "metal_stool_front",   0.70),
]

# Local model paths
HF_CACHE_DAV2 = r"C:\Users\Hp\.cache\huggingface\hub"
HF_HOME_MOGE = r"D:\LAB\.hf_cache"

YOLO_FP32 = ROOT / "experiments" / "cv_book_2d" / "kaggle_v6_12ep_out" / "v6_v5init_output" / "v6_kd_best.onnx"
YOLO_INT8 = ROOT / "experiments" / "cv_book_2d" / "kaggle_v6_12ep_out" / "v6_v5init_output" / "v6_kd_best_int8.onnx"
YOLO_M3_768 = ROOT / "experiments" / "cv_book_2d" / "output" / "mixed_int8_models" / "v6_soup_a50_M3_StemAndHeadFP32.onnx"
YOLO_M3_384 = ROOT / "experiments" / "cv_book_2d" / "output" / "mixed_int8_models" / "v6_soup_a50_384_M3_StemAndHeadFP32.onnx"

TEACHER_YOLO26S = ROOT / "experiments" / "cv_book_2d" / "kaggle_v6_12ep_out" / "v6_v5init_output" / "teacher_yolo26s_best.pt"
YOLOV9S_PT = ROOT / "experiments" / "cv_book_2d" / "kaggle_dfire_out" / "dfire_3detectors" / "yolov9s_best.pt"
YOLO12S_PT = ROOT / "experiments" / "cv_book_2d" / "kaggle_dfire_out" / "dfire_3detectors" / "yolo12s_best.pt"
RTDETR_L_PT = ROOT / "experiments" / "cv_book_2d" / "kaggle_dfire_out" / "dfire_3detectors" / "rtdetr_l_best.pt"
DDAF_PT = ROOT / "DDAF_Reproduction" / "results" / "kaggle_60ep" / "ddaf_comparison" / "dense_b16" / "weights" / "best.pt"

STAGE2_MICRO = ROOT / "models" / "Depth3D_Localizer" / "weights" / "stage2_roi_verifier_micro_v2.onnx"
STAGE2_MNV3S = ROOT / "models" / "Depth3D_Localizer" / "weights" / "stage2_roi_verifier_mnv3s.onnx"
DSNT_V8B = ROOT / "models" / "Depth3D_Localizer" / "weights" / "v8_dsnt_pw_compact.onnx"
DSNT_V7 = ROOT / "models" / "Depth3D_Localizer" / "weights" / "v7_dsnt_pw_refiner.onnx"
LIFTING_COMPACT = ROOT / "models" / "Depth3D_Localizer" / "weights" / "cctv_lifting_head_ctx_hetero_compact.npz"
CONFORMAL_V2 = ROOT / "models" / "Depth3D_Localizer" / "weights" / "mondrian_conformal_3d_v2.json"

FIRE_VIDEO = PHONG1 / "phong1_20270101_010831.mp4"
IDLE_VIDEO = PHONG1 / "phong1_20270101_005907.mp4"


def refine_grout_dark(gray_img: np.ndarray, u0: float, v0: float, rad: int = 8) -> Tuple[float, float]:
    H, W = gray_img.shape
    x0, x1 = max(0, int(u0 - rad)), min(W, int(u0 + rad + 1))
    y0, y1 = max(0, int(v0 - rad)), min(H, int(v0 + rad + 1))
    patch = cv2.GaussianBlur(gray_img[y0:y1, x0:x1], (3, 3), 0.7)
    bg_p = cv2.GaussianBlur(patch, (13, 13), 3.5)
    sig = np.clip(bg_p - patch, 0.0, None)
    row_prof = sig.mean(axis=1)
    col_prof = sig.mean(axis=0)

    def subpix_max(prof: np.ndarray) -> float:
        i = int(np.argmax(prof))
        if 0 < i < len(prof) - 1:
            a, b, c = float(prof[i - 1]), float(prof[i]), float(prof[i + 1])
            denom = a - 2.0 * b + c
            if abs(denom) > 1e-6:
                return i + 0.5 * (a - c) / denom
        return float(i)

    return float(x0 + subpix_max(col_prof)), float(y0 + subpix_max(row_prof))


def make_markers(keys: List[Tuple[int, int]], pts_uv: Dict[Tuple[int, int], Tuple[float, float]]) -> List[Dict]:
    return [
        {
            "id": f"C{i}",
            "uv_px": [float(pts_uv[k][0]), float(pts_uv[k][1])],
            "gt_xyz_m": [k[0] * L_TILE, k[1] * L_TILE, 0.0],
        }
        for i, k in enumerate(keys, 1)
    ]


def ray_intersect_z_world(
    uv_px: Tuple[float, float],
    K: np.ndarray,
    dist: Optional[np.ndarray],
    R_wc: np.ndarray,
    C_w: np.ndarray,
    z_world: float,
    undistort: bool = True,
) -> np.ndarray:
    u, v = float(uv_px[0]), float(uv_px[1])
    if undistort and dist is not None:
        und = cv2.undistortPoints(np.array([[[u, v]]], dtype=np.float64), K, dist).reshape(2)
        ray_c = np.array([und[0], und[1], 1.0], dtype=np.float64)
    else:
        ray_c = np.linalg.inv(K) @ np.array([u, v, 1.0], dtype=np.float64)
    ray_w = R_wc.T @ ray_c
    denom = float(ray_w[2])
    if abs(denom) < 1e-6:
        denom = -1e-6
    lam = (float(z_world) - float(C_w[2])) / denom
    return C_w + lam * ray_w


def _score_prob(s2_out: Any) -> float:
    if isinstance(s2_out, dict):
        return float(s2_out.get("prob", 0.0))
    if isinstance(s2_out, (tuple, list)):
        return float(s2_out[0])
    return float(s2_out)


def yolo_onnx_detect(sess: ort.InferenceSession, img_bgr: np.ndarray, imgsz: int = 768, conf_thr: float = 0.25) -> List[Dict]:
    h0, w0 = img_bgr.shape[:2]
    sc = float(imgsz) / max(h0, w0)
    nw, nh = int(round(w0 * sc)), int(round(h0 * sc))
    rz = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    px, py = (imgsz - nw) // 2, (imgsz - nh) // 2
    canvas[py:py + nh, px:px + nw] = rz
    inp = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32)[None] / 255.0
    out = sess.run(None, {sess.get_inputs()[0].name: inp})[0][0]
    if out.shape[0] < out.shape[1]:
        out = out.T
    dets = []
    for row in out:
        conf = float(row[4])
        if conf < conf_thr:
            continue
        x1, y1, x2, y2 = (float(v) for v in row[:4])
        if x2 <= x1 or y2 <= y1:
            cx, cy, bw, bh = x1, y1, x2, y2
            x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
        x1 = (x1 - px) / sc; x2 = (x2 - px) / sc
        y1 = (y1 - py) / sc; y2 = (y2 - py) / sc
        if row.shape[0] >= 9:
            kx, ky, kv = float(row[6]), float(row[7]), float(row[8])
        elif row.shape[0] >= 8:
            kx, ky, kv = float(row[5]), float(row[6]), float(row[7])
        else:
            kx, ky, kv = 0.5 * (x1 + x2) * sc + px, y2 * sc + py, 1.0
        kx = (kx - px) / sc
        ky = (ky - py) / sc
        dets.append({
            "box": [float(np.clip(x1, 0, w0)), float(np.clip(y1, 0, h0)),
                    float(np.clip(x2, 0, w0)), float(np.clip(y2, 0, h0))],
            "conf": conf,
            "kpt": [kx, ky],
            "kpt_vis": kv,
        })
    dets.sort(key=lambda d: -d["conf"])
    return dets


def eval_prior_on_markers(
    name: str,
    prior: StaticRoomElevationPrior,
    infer_times: Dict[str, float],
    priors_by_key: Dict[str, StaticRoomElevationPrior],
    aruco_results: List[Dict],
    ho3_keys: List[Tuple[int, int]],
    ref_uv: Dict[Tuple[int, int], Tuple[float, float]],
    K: np.ndarray,
    dist: np.ndarray,
    R_wc: np.ndarray,
    t_wc: np.ndarray,
    C_w: np.ndarray,
    n_cam: np.ndarray,
    h_cam: float,
    cov9: np.ndarray,
    cal: MondrianConformal3DCalibrator,
) -> Dict[str, Any]:
    bg_prior = priors_by_key["bg_clean"]
    # Held-out 3 floor intersections
    fl_errs = []
    for k in ho3_keys:
        uu, vv = g.undistort_uv(ref_uv[k], K, dist)
        qr = bg_prior.query(float(uu), float(vv))
        fl_errs.append(abs(float(qr.z_elev_m) - 0.0))

    marker_rows = []
    direct_3d_errs = []
    loc_3d_errs = []
    conf_hits = []
    conf_vols = []
    abs_dh_list = []

    cov_2d_click = np.diag([1.0, 1.0])
    for rec in aruco_results:
        lbl = rec["label"]
        pr = priors_by_key[lbl]
        uu, vv = g.undistort_uv(tuple(rec["uv_ctr"]), K, dist)
        gt_w = np.asarray(rec["P_w_aruco"], dtype=np.float64)
        gt_cam = R_wc @ gt_w + t_wc

        qr = pr.query(float(uu), float(vv), cov_2d_px=cov_2d_click)
        hz = float(qr.z_elev_m)
        P_ray = ray_intersect_z_world(tuple(rec["uv_ctr"]), K, dist, R_wc, C_w, hz, undistort=True)
        err_direct = float(np.linalg.norm(P_ray - gt_w))

        loc = CCTVGroundPlaneLocalizer(
            height_m=h_cam,
            K=K,
            n_cam=n_cam,
            min_grazing_cos=1e-4,
            lifting_head=None,
            elevation_prior=pr,
            calib_cov=cov9,
            conformal_calibrator=cal,
            conformal_alpha=0.05,
            use_fullstack_cov=True,
        )
        res = loc.localize(float(uu), float(vv), use_temporal_filter=False, cov_2d_px=cov_2d_click)
        if res is not None and res.xyz_cam is not None:
            pred_w = C_w + R_wc.T @ np.asarray(res.xyz_cam, dtype=np.float64).reshape(3)
            err_loc = float(np.linalg.norm(pred_w - gt_w))
            src = str(res.source)
            z_loc = float(res.z_elev_m)
            ell = res.conformal_ellipsoid
            if ell is None and res.cov_3d_m is not None:
                stratum = classify_conformal_stratum(src, z_elev_m=z_loc, prior_confidence=float(qr.confidence), elev_prob=float(res.elev_prob))
                ell = cal.predict_ellipsoid(res.xyz_cam, res.cov_3d_m, stratum, alpha=0.05)
            hit = bool(ell.contains(gt_cam)) if ell is not None else False
            vol = float(ell.volume_m3) if ell is not None else None
        else:
            err_loc = err_direct
            src = "fallback_ray"
            z_loc = hz
            hit = False
            vol = None

        direct_3d_errs.append(err_direct)
        loc_3d_errs.append(err_loc)
        abs_dh_list.append(abs(hz - rec["z_gt_m"]))
        conf_hits.append(hit)
        if vol is not None:
            conf_vols.append(vol)

        marker_rows.append({
            "label": lbl,
            "z_gt_m": rec["z_gt_m"],
            "h_bg_m": round(hz, 4),
            "z_loc_m": round(z_loc, 4),
            "abs_dh_m": round(abs(hz - rec["z_gt_m"]), 4),
            "err_3d_ray_m": round(err_direct, 4),
            "err_3d_loc_m": round(err_loc, 4),
            "source": src,
            "inlier_ratio": round(float(pr.floor_inlier_ratio), 4),
            "n_planes": int(len(pr.plane_instances)),
            "clean_far": bool(pr.has_clean_far_floor_alignment),
            "conformal_95_hit": hit,
            "conformal_vol_m3": round(vol, 5) if vol is not None else None,
        })

    # Pre-fire blue stool query
    pre_prior = priors_by_key.get("pre_fire_bg")
    pre_stool_h = None
    if pre_prior is not None:
        uu0, vv0 = g.undistort_uv(tuple(aruco_results[0]["uv_ctr"]), K, dist)
        pre_stool_h = round(float(pre_prior.query(float(uu0), float(vv0)).z_elev_m), 4)

    return {
        "status": "ok",
        "backend": name,
        "alignment_mode": str(bg_prior.alignment_mode),
        "avg_infer_time_sec": round(float(np.mean(list(infer_times.values()))), 2),
        "bg_floor_inlier_ratio": round(float(bg_prior.floor_inlier_ratio), 4),
        "bg_floor_rel_mae": round(float(bg_prior.floor_rel_mae), 4),
        "bg_n_planes": int(len(bg_prior.plane_instances)),
        "bg_clean_far": bool(bg_prior.has_clean_far_floor_alignment),
        "held_out_3_floor_h_mae_m": round(float(np.mean(fl_errs)), 4),
        "pre_fire_blue_stool_h_bg_m": pre_stool_h,
        "elevated_abs_dh_mae_m": round(float(np.mean(abs_dh_list)), 4),
        "elevated_3d_ray_mae_m": round(float(np.mean(direct_3d_errs)), 4),
        "elevated_3d_loc_mae_m": round(float(np.mean(loc_3d_errs)), 4),
        "conformal_95_hits": int(sum(conf_hits)),
        "conformal_95_total": len(conf_hits),
        "conformal_mean_vol_m3": round(float(np.mean(conf_vols)), 5) if conf_vols else None,
        "markers": marker_rows,
    }


def run_dav2_hf_priors(
    model_id: str,
    short_key: str,
    backend_label: str,
    is_disparity: bool,
    images_und: Dict[str, np.ndarray],
    K: np.ndarray,
    h_cam: float,
    n_cam: np.ndarray,
    aruco_results: Optional[List[Dict]] = None,
    ho3_keys: Optional[List[Tuple[int, int]]] = None,
    ref_uv: Optional[Dict[Tuple[int, int], Tuple[float, float]]] = None,
    dist: Optional[np.ndarray] = None,
    R_wc: Optional[np.ndarray] = None,
    t_wc: Optional[np.ndarray] = None,
    C_w: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, StaticRoomElevationPrior], Dict[str, float], Optional[Dict[str, Any]]]:
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    print(f"\n[LOAD] {backend_label} (local_files_only from {HF_CACHE_DAV2}) ...")
    processor = AutoImageProcessor.from_pretrained(model_id, cache_dir=HF_CACHE_DAV2, local_files_only=True)
    model = AutoModelForDepthEstimation.from_pretrained(model_id, cache_dir=HF_CACHE_DAV2, local_files_only=True).to("cpu").eval()

    priors: Dict[str, StaticRoomElevationPrior] = {}
    times: Dict[str, float] = {}
    raw_preds: Dict[str, np.ndarray] = {}

    for key, img_bgr in images_und.items():
        H, W = img_bgr.shape[:2]
        pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        inputs = processor(images=pil, return_tensors="pt")
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(**inputs)
            pred = torch.nn.functional.interpolate(
                out.predicted_depth.unsqueeze(1),
                size=(H, W),
                mode="bicubic",
                align_corners=False,
            ).squeeze().detach().cpu().numpy().astype(np.float32)
        dt = time.perf_counter() - t0
        times[key] = float(dt)
        raw_preds[key] = pred
        prior = StaticRoomElevationPrior.from_raw_depth_map(
            raw_map=pred,
            K=K,
            height_m=h_cam,
            n_cam=n_cam,
            is_disparity=is_disparity,
            backend_name=backend_label,
            build_plane_instances=True,
        )
        prior.save(PRIORS_DIR / f"{short_key}_{key}.npz")
        priors[key] = prior
        print(f"  {key:20s} | {dt:.2f}s | inlier={prior.floor_inlier_ratio:.3f} planes={len(prior.plane_instances)}")

    zero_shot_eval = None
    if (not is_disparity) and aruco_results is not None and R_wc is not None and t_wc is not None and dist is not None:
        # Zero-shot metric depth backprojection (NO floor alignment!)
        K_inv = np.linalg.inv(K)
        zs_rows = []
        zs_errs = []
        for rec in aruco_results:
            pred = raw_preds[rec["label"]]
            uu, vv = g.undistort_uv(tuple(rec["uv_ctr"]), K, dist)
            x, y = int(round(uu)), int(round(vv))
            patch = pred[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
            z_pred = float(np.median(patch))
            ray_c = K_inv @ np.array([uu, vv, 1.0], dtype=np.float64)
            P_c = z_pred * ray_c
            P_w = R_wc.T @ (P_c - t_wc)
            gt_w = np.asarray(rec["P_w_aruco"], dtype=np.float64)
            err = float(np.linalg.norm(P_w - gt_w))
            zs_errs.append(err)
            zs_rows.append({
                "label": rec["label"],
                "z_gt_m": rec["z_gt_m"],
                "z_cam_pred_m": round(z_pred, 4),
                "h_world_pred_m": round(float(P_w[2]), 4),
                "abs_dh_m": round(abs(float(P_w[2]) - rec["z_gt_m"]), 4),
                "err_3d_m": round(err, 4),
            })
        fl_errs = []
        if ho3_keys is not None and ref_uv is not None:
            pred_bg = raw_preds["bg_clean"]
            for k in ho3_keys:
                uu, vv = g.undistort_uv(ref_uv[k], K, dist)
                x, y = int(round(uu)), int(round(vv))
                z_p = float(np.median(pred_bg[max(0, y - 2):y + 3, max(0, x - 2):x + 3]))
                P_w = R_wc.T @ (z_p * (K_inv @ np.array([uu, vv, 1.0])) - t_wc)
                fl_errs.append(float(np.linalg.norm(P_w - np.array([k[0] * L_TILE, k[1] * L_TILE, 0.0]))))
        zero_shot_eval = {
            "status": "ok",
            "backend": f"{backend_label} (Zero-Shot direct)",
            "alignment_mode": "none_zero_shot",
            "avg_infer_time_sec": round(float(np.mean(list(times.values()))), 2),
            "held_out_3_floor_3d_mae_m": round(float(np.mean(fl_errs)), 4) if fl_errs else None,
            "elevated_3d_mae_m": round(float(np.mean(zs_errs)), 4),
            "elevated_abs_dh_mae_m": round(float(np.mean([r["abs_dh_m"] for r in zs_rows])), 4),
            "markers": zs_rows,
        }

    del model, processor, raw_preds
    gc.collect()
    return priors, times, zero_shot_eval


def run_moge2_priors(
    model_id: str,
    short_key: str,
    backend_label: str,
    images_und: Dict[str, np.ndarray],
    K: np.ndarray,
    h_cam: float,
    n_cam: np.ndarray,
    resolution_level: int = 5,
) -> Tuple[Dict[str, StaticRoomElevationPrior], Dict[str, float]]:
    os.environ["HF_HOME"] = HF_HOME_MOGE
    import torch
    from moge.model.v2 import MoGeModel

    print(f"\n[LOAD] {backend_label} ({model_id}, HF_HOME={HF_HOME_MOGE}) ...")
    model = MoGeModel.from_pretrained(model_id).to("cpu")
    model.eval()

    priors: Dict[str, StaticRoomElevationPrior] = {}
    times: Dict[str, float] = {}
    for key, img_bgr in images_und.items():
        H, W = img_bgr.shape[:2]
        fx = float(K[0, 0])
        fov_x_deg = 2.0 * math.degrees(math.atan(W / (2.0 * fx)))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_t = (torch.from_numpy(img_rgb).to(dtype=torch.float32) / 255.0).permute(2, 0, 1).contiguous()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.infer(img_t, fov_x=fov_x_deg, resolution_level=int(resolution_level), use_fp16=False)
        dt = time.perf_counter() - t0
        times[key] = float(dt)

        pts = out["points"].detach().cpu().numpy().astype(np.float32)
        msk = out["mask"].detach().cpu().numpy().astype(bool)
        nrm_t = out.get("normal")
        nrm = nrm_t.detach().cpu().numpy().astype(np.float32) if nrm_t is not None else np.zeros_like(pts, dtype=np.float32)
        bad = ~np.isfinite(pts).all(axis=-1)
        msk = msk & (~bad)
        pts = np.clip(np.where(msk[..., None], pts, 0.0), -200.0, 200.0).astype(np.float32)
        nrm_bad = ~np.isfinite(nrm).all(axis=-1)
        nrm = np.where(nrm_bad[..., None], 0.0, nrm)
        nrm_norm = np.linalg.norm(nrm, axis=-1, keepdims=True)
        nrm = np.where(nrm_norm > 1e-6, nrm / np.maximum(nrm_norm, 1e-6), 0.0).astype(np.float32)

        prior = StaticRoomElevationPrior.from_point_map_and_normals(
            pts,
            nrm,
            K,
            h_cam,
            n_cam,
            valid_mask=msk,
            backend_name=backend_label,
            align_mode="scaleshift3d",
        )
        prior.save(PRIORS_DIR / f"{short_key}_{key}.npz")
        priors[key] = prior
        print(f"  {key:20s} | {dt:.2f}s | inlier={prior.floor_inlier_ratio:.3f} planes={len(prior.plane_instances)} mode={prior.alignment_mode}")

    del model
    gc.collect()
    return priors, times


def run_full_pipeline_video(
    video_path: Path,
    map1: np.ndarray,
    map2: np.ndarray,
    bg_und: np.ndarray,
    K: np.ndarray,
    h_cam: float,
    info: Dict[str, Any],
    n_cam: np.ndarray,
    R_wc: np.ndarray,
    C_w: np.ndarray,
    cov9: np.ndarray,
    elevation_prior: Optional[StaticRoomElevationPrior],
    is_fire_video: bool,
    P_w_stool_gt: Optional[np.ndarray] = None,
    t_wc: Optional[np.ndarray] = None,
    store_trace: bool = False,
) -> Dict[str, Any]:
    cam_profile = CameraCalibrationProfile(
        K=K,
        height_m=h_cam,
        pitch_deg=float(info["pitch_deg"]),
        roll_deg=float(info["roll_deg"]),
        n_cam=n_cam,
        R_world_to_camera=R_wc,
        camera_position=C_w,
        dist_coeffs=None,
        calib_cov=cov9,
    )
    fg_gate = StaticBackgroundForegroundGate(bg_und)
    dsnt_est = DSNTUncertaintyEstimator(str(DSNT_V8B), refine_blend=1.0, adaptive_scale_gate=True)
    l4_cfg = Layer4Config(calib_cov=cov9)
    adapt_cfg = AdaptiveLayer1Config.fast_edge_cpu()

    pipe = FireCCTV4LayerPipeline(
        onnx_path=YOLO_M3_768,
        fast_onnx_path=YOLO_M3_384,
        fast_imgsz=384,
        imgsz=768,
        camera=cam_profile,
        lifting_weights=LIFTING_COMPACT,
        elevation_prior=elevation_prior,
        foreground_gate=fg_gate,
        roi_verifier_path=STAGE2_MICRO,
        dsnt_estimator=dsnt_est,
        layer4_cfg=l4_cfg,
        adaptive_cfg=adapt_cfg,
        conformal_calibrator_path=CONFORMAL_V2,
    )

    cap = cv2.VideoCapture(str(video_path))
    fps_vid = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = 0
    t_pipe_total = 0.0
    t_remap_total = 0.0

    first_confirmed_s = None
    n_confirmed = 0
    n_candidate = 0
    max_conf = 0.0

    errs_all = []
    errs_steady = []
    z0_steady = []
    oracle_steady = []
    z_preds = []
    p_elevs = []
    conf_hits = []
    conf_vols = []
    sources: Dict[str, int] = {}
    trace: List[Dict[str, Any]] = []

    gt_cam = (R_wc @ P_w_stool_gt + t_wc) if (P_w_stool_gt is not None and t_wc is not None) else None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ts = total_frames / fps_vid
        total_frames += 1

        tr0 = time.perf_counter()
        frame_und = cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)
        t_remap_total += time.perf_counter() - tr0

        tp0 = time.perf_counter()
        outs = pipe.process_frame(frame_und)
        t_pipe_total += time.perf_counter() - tp0

        if not outs:
            continue

        # Pick highest-confidence / alerted track
        for out in outs:
            det = out.detection
            if det is not None and float(det.conf) > max_conf:
                max_conf = float(det.conf)
            if out.alert:
                n_confirmed += 1
                if first_confirmed_s is None:
                    first_confirmed_s = round(ts, 2)
                if is_fire_video and P_w_stool_gt is not None and out.xyz_world is not None:
                    pw = np.asarray(out.xyz_world, dtype=np.float64)
                    err = float(np.linalg.norm(pw - P_w_stool_gt))
                    errs_all.append(err)
                    loc3d = out.location_3d
                    ze = float(loc3d.z_elev_m) if loc3d is not None else 0.0
                    pe = float(loc3d.elev_prob) if loc3d is not None else 0.0
                    src = str(loc3d.source) if loc3d is not None else "unknown"
                    z_preds.append(ze)
                    p_elevs.append(pe)
                    sources[src] = sources.get(src, 0) + 1

                    hit_c = None
                    vol_c = None
                    if loc3d is not None and loc3d.conformal_ellipsoid is not None:
                        vol_c = float(loc3d.conformal_ellipsoid.volume_m3)
                        conf_vols.append(vol_c)
                        if gt_cam is not None:
                            hit_c = bool(loc3d.conformal_ellipsoid.contains(gt_cam))
                            conf_hits.append(hit_c)

                    if ts >= 14.0:
                        errs_steady.append(err)
                        if det is not None:
                            pz0 = ray_intersect_z_world((det.kx, det.ky), K, None, R_wc, C_w, 0.0, undistort=False)
                            por = ray_intersect_z_world((det.kx, det.ky), K, None, R_wc, C_w, 0.30, undistort=False)
                            z0_steady.append(float(np.linalg.norm(pz0 - P_w_stool_gt)))
                            oracle_steady.append(float(np.linalg.norm(por - P_w_stool_gt)))
                    if store_trace and (total_frames % 5 == 0):
                        trace.append({
                            "t_s": round(ts, 2),
                            "err_3d_m": round(err, 4),
                            "z_elev_m": round(ze, 3),
                            "source": src,
                            "hit": hit_c,
                        })
                break
            else:
                n_candidate += 1

    cap.release()
    gate_stats = pipe.adaptive_gate.stats if pipe.adaptive_gate is not None else {}
    fg_stats = fg_gate.stats

    res = {
        "total_frames": int(total_frames),
        "video_duration_s": round(total_frames / fps_vid, 2),
        "pipeline_fps": round(total_frames / max(t_pipe_total, 1e-6), 2),
        "end_to_end_with_remap_fps": round(total_frames / max(t_pipe_total + t_remap_total, 1e-6), 2),
        "avg_pipe_ms": round(1000.0 * t_pipe_total / max(1, total_frames), 2),
        "avg_remap_ms": round(1000.0 * t_remap_total / max(1, total_frames), 2),
        "first_confirmed_alert_s": first_confirmed_s,
        "confirmed_alert_frames": int(n_confirmed),
        "candidate_only_frames": int(n_candidate),
        "max_conf_seen": round(max_conf, 4),
        "adaptive_gate_stats": gate_stats,
        "foreground_gate_stats": fg_stats,
    }
    if is_fire_video:
        res.update({
            "mae_3d_all_m": round(float(np.mean(errs_all)), 4) if errs_all else None,
            "mae_3d_steady_t14_m": round(float(np.mean(errs_steady)), 4) if errs_steady else None,
            "z0_ipm_mae_steady_t14_m": round(float(np.mean(z0_steady)), 4) if z0_steady else None,
            "oracle_z030_mae_steady_t14_m": round(float(np.mean(oracle_steady)), 4) if oracle_steady else None,
            "mean_z_elev_m": round(float(np.mean(z_preds)), 4) if z_preds else None,
            "mean_p_elev": round(float(np.mean(p_elevs)), 4) if p_elevs else None,
            "conformal_95_cov_pct": round(100.0 * sum(conf_hits) / len(conf_hits), 2) if conf_hits else None,
            "conformal_mean_vol_m3": round(float(np.mean(conf_vols)), 5) if conf_vols else None,
            "sources_breakdown": sources,
        })
        if store_trace:
            res["trace_sample"] = trace
    return res


def get_fire_class_ids(model) -> set:
    names = getattr(model, "names", {})
    if isinstance(names, dict):
        return {int(k) for k, v in names.items() if "fire" in str(v).lower() or "flame" in str(v).lower()}
    if isinstance(names, (list, tuple)):
        return {i for i, v in enumerate(names) if "fire" in str(v).lower() or "flame" in str(v).lower()}
    return {0}


def benchmark_2d_ultralytics(
    label: str,
    pt_path: Path,
    imgsz: int,
    fire_frames: List[Tuple[float, np.ndarray]],
    idle_frames: List[np.ndarray],
    is_rtdetr: bool = False,
    conf_thr: float = 0.25,
) -> Dict[str, Any]:
    if not pt_path.exists():
        return {"model": label, "status": "missing_file", "path": str(pt_path)}
    try:
        from ultralytics import RTDETR, YOLO

        cls = RTDETR if is_rtdetr else YOLO
        model = cls(str(pt_path))
        fire_ids = get_fire_class_ids(model)
        # Warmup
        _ = model.predict(fire_frames[0][1], imgsz=imgsz, conf=conf_thr, device="cpu", verbose=False)

        t_tot = 0.0
        n_det = 0
        n_steady = 0
        first_s = None
        confs = []
        for ts, fr in fire_frames:
            t0 = time.perf_counter()
            rs = model.predict(fr, imgsz=imgsz, conf=conf_thr, device="cpu", verbose=False)
            t_tot += time.perf_counter() - t0
            boxes = rs[0].boxes
            hit_conf = 0.0
            if boxes is not None and len(boxes) > 0:
                for b in boxes:
                    cid = int(b.cls.item())
                    cf = float(b.conf.item())
                    if cid in fire_ids and cf > hit_conf:
                        hit_conf = cf
            if hit_conf >= conf_thr:
                n_det += 1
                confs.append(hit_conf)
                if first_s is None:
                    first_s = round(ts, 2)
                if ts >= 14.0:
                    n_steady += 1

        idle_fp = 0
        for fr in idle_frames:
            rs = model.predict(fr, imgsz=imgsz, conf=conf_thr, device="cpu", verbose=False)
            boxes = rs[0].boxes
            if boxes is not None and len(boxes) > 0:
                for b in boxes:
                    if int(b.cls.item()) in fire_ids and float(b.conf.item()) >= conf_thr:
                        idle_fp += 1
                        break

        n_steady_tot = sum(1 for ts, _ in fire_frames if ts >= 14.0)
        return {
            "model": label,
            "status": "ok",
            "file_mb": round(pt_path.stat().st_size / (1024 * 1024), 2),
            "imgsz": imgsz,
            "fire_class_ids": sorted(list(fire_ids)),
            "avg_cpu_ms": round(1000.0 * t_tot / max(1, len(fire_frames)), 1),
            "fire_det_frames": n_det,
            "fire_total_frames": len(fire_frames),
            "fire_recall_pct": round(100.0 * n_det / max(1, len(fire_frames)), 1),
            "fire_steady_det": n_steady,
            "fire_steady_total": n_steady_tot,
            "first_det_s": first_s,
            "mean_conf_fire": round(float(np.mean(confs)), 3) if confs else 0.0,
            "idle_fp_frames": idle_fp,
            "idle_total_frames": len(idle_frames),
        }
    except Exception as e:
        return {"model": label, "status": "error", "error": f"{type(e).__name__}: {e}"}


def benchmark_2d_onnx(
    label: str,
    onnx_path: Path,
    imgsz: int,
    fire_frames: List[Tuple[float, np.ndarray]],
    idle_frames: List[np.ndarray],
    stage2: Optional[Stage2ContextROIVerifier] = None,
    conf_thr: float = 0.25,
    capture_dets: bool = False,
) -> Tuple[Dict[str, Any], List[Tuple[float, np.ndarray, Dict]]]:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    # Warmup
    _ = yolo_onnx_detect(sess, fire_frames[0][1], imgsz=imgsz, conf_thr=conf_thr)

    t_tot = 0.0
    n_det = 0
    n_steady = 0
    first_s = None
    confs = []
    captured: List[Tuple[float, np.ndarray, Dict]] = []

    for ts, fr in fire_frames:
        t0 = time.perf_counter()
        dets = yolo_onnx_detect(sess, fr, imgsz=imgsz, conf_thr=conf_thr)
        hit = False
        top_cf = 0.0
        if dets:
            if stage2 is not None:
                p_s2 = _score_prob(stage2.score_roi(fr, dets[0]["box"]))
                if p_s2 >= 0.50:
                    hit = True
                    top_cf = dets[0]["conf"]
            else:
                hit = True
                top_cf = dets[0]["conf"]
        t_tot += time.perf_counter() - t0
        if hit:
            n_det += 1
            confs.append(top_cf)
            if first_s is None:
                first_s = round(ts, 2)
            if ts >= 14.0:
                n_steady += 1
            if capture_dets:
                captured.append((ts, fr, dets[0]))

    idle_fp = 0
    for fr in idle_frames:
        dets = yolo_onnx_detect(sess, fr, imgsz=imgsz, conf_thr=conf_thr)
        if dets:
            if stage2 is not None:
                if _score_prob(stage2.score_roi(fr, dets[0]["box"])) >= 0.50:
                    idle_fp += 1
            else:
                idle_fp += 1

    n_steady_tot = sum(1 for ts, _ in fire_frames if ts >= 14.0)
    res = {
        "model": label,
        "status": "ok",
        "file_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "imgsz": imgsz,
        "avg_cpu_ms": round(1000.0 * t_tot / max(1, len(fire_frames)), 1),
        "fire_det_frames": n_det,
        "fire_total_frames": len(fire_frames),
        "fire_recall_pct": round(100.0 * n_det / max(1, len(fire_frames)), 1),
        "fire_steady_det": n_steady,
        "fire_steady_total": n_steady_tot,
        "first_det_s": first_s,
        "mean_conf_fire": round(float(np.mean(confs)), 3) if confs else 0.0,
        "idle_fp_frames": idle_fp,
        "idle_total_frames": len(idle_frames),
    }
    return res, captured


def make_charts(
    out_3d_methods: List[Dict[str, Any]],
    pipeline_fire_runs: Dict[str, Dict[str, Any]],
    pipeline_idle_run: Dict[str, Any],
    det_2d_rows: List[Dict[str, Any]],
    out_png_3d: Path,
    out_png_2d: Path,
):
    # Chart 1: 3D Models on 3 ArUco Markers + Live 010831.mp4 Error Over Time
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=150)

    ok_3d = [m for m in out_3d_methods if m.get("status") == "ok" and "markers" in m]
    names = [m["short_name"] for m in ok_3d]
    x = np.arange(len(names))
    w = 0.24
    m_labels = ["blue_stool_fire_pos", "metal_stool_back", "metal_stool_front"]
    m_titles = ["Ghế xanh (0,30 m)", "Ghế sắt sau (0,70 m)", "Ghế sắt trước (0,70 m)"]
    colors = ["#2563eb", "#16a34a", "#f59e0b"]

    for i, (ml, mt, col) in enumerate(zip(m_labels, m_titles, colors)):
        vals = []
        for m in ok_3d:
            row = next((r for r in m["markers"] if r["label"] == ml), None)
            val = row.get("err_3d_loc_m", row.get("err_3d_m", 0.0)) if row else 0.0
            vals.append(float(val))
        bars = ax1.bar(x + (i - 1) * w, vals, w, label=mt, color=col, alpha=0.9)
        for b, v in zip(bars, vals):
            if v < 2.2:
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=6.2, rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=24, ha="right", fontsize=8)
    ax1.set_ylabel("Sai số định vị 3D (m)")
    ax1.set_title("1. So sánh đầy đủ mô hình 3D trên 3 mốc ArUco thật (phong1)", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    # Panel 2: Live 010831.mp4 trace over time across H_bg backends
    p_cols = {
        "no_hbg": ("#ef4444", "--", "4L v2 (không H_bg)"),
        "depthart_hbg": ("#f59e0b", "-", "4L v2 + DepthART H_bg"),
        "dav2_rel_hbg": ("#8b5cf6", "-", "4L v2 + DAv2-Rel H_bg"),
        "dav2_metric_hbg": ("#0ea5e9", "-", "4L v2 + DAv2-Metric H_bg"),
        "moge2_vits_hbg": ("#16a34a", "-", "4L v2 + MoGe-2 ViT-S H_bg"),
        "moge2_vitl_hbg": ("#0f766e", "-", "4L v2 + MoGe-2 ViT-L H_bg"),
    }
    for k, (col, ls, lbl) in p_cols.items():
        run = pipeline_fire_runs.get(k)
        if not run or not run.get("trace_sample"):
            continue
        ts = [r["t_s"] for r in run["trace_sample"]]
        es = [r["err_3d_m"] for r in run["trace_sample"]]
        mae_s = run.get("mae_3d_steady_t14_m")
        tag = f"{lbl} (t≥14s: {mae_s:.3f}m)" if mae_s is not None else lbl
        ax2.plot(ts, es, linestyle=ls, color=col, lw=1.8, label=tag)

    ax2.set_xlabel("Thời gian video thật 010831.mp4 (s)")
    ax2.set_ylabel("Sai số 3D so với ArUco GT ghế xanh (m)")
    ax2.set_title("2. Full FireCCTV4LayerPipeline (667 frame) theo từng H_bg prior", fontsize=10, fontweight="bold")
    ax2.axvline(14.0, color="gray", linestyle=":", lw=1.0, label="Mốc cháy ổn định (t=14s)")
    ax2.legend(fontsize=7.3, loc="upper right")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(str(out_png_3d))
    plt.close(fig)

    # Chart 2: 2D SOTA Detectors + Real-Time fast_edge_cpu() Tier Breakdown
    fig2, (bx1, bx2) = plt.subplots(1, 2, figsize=(15.0, 5.9), dpi=150)

    ok_2d = [r for r in det_2d_rows if r.get("status") == "ok"]
    for r in ok_2d:
        lat = r["avg_cpu_ms"]
        rec = r["fire_recall_pct"]
        fp = r["idle_fp_frames"]
        col = "#16a34a" if fp == 0 else "#dc2626"
        bx1.scatter([lat], [rec], s=70 + 18 * fp, color=col, alpha=0.85, edgecolors="black", linewidth=0.7)
        bx1.annotate(
            f"{r['model']} (FP={fp})",
            (lat, rec),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=6.8,
        )
    bx1.set_xlabel("Độ trễ CPU mỗi frame (ms)")
    bx1.set_ylabel("Tỉ lệ phát hiện khung lửa thật 010831.mp4 (%)")
    bx1.set_title("1. Đối chứng 2D SOTA trên video IMOU thật (Xanh: 0 FP · Đỏ: có FP)", fontsize=9.8, fontweight="bold")
    bx1.grid(alpha=0.3)

    # Panel 2: fast_edge_cpu() Tier breakdown on full videos
    v_labels = ["010831.mp4\n(667f, lửa thật)", "005907.mp4\n(1.014f, nền+người)"]
    fire_ref = pipeline_fire_runs.get("moge2_vits_hbg") or pipeline_fire_runs.get("dav2_rel_hbg") or pipeline_fire_runs.get("no_hbg")
    runs_pair = [fire_ref, pipeline_idle_run]
    tiers = [
        ("tier0_skip", "Tier-0 Skip", "#94a3b8"),
        ("tier1_fast_only", "Tier-1 384px Fast", "#38bdf8"),
        ("tier25_dsnt", "Tier-2.5 DSNT Track", "#22c55e"),
        ("tier2_track_roi", "Tier-2 ROI-384", "#f59e0b"),
        ("tier2_highres", "Tier-2 768px Full", "#ef4444"),
    ]
    xp = np.arange(2)
    bottom = np.zeros(2)
    for tk, tl, tc in tiers:
        vals = [100.0 * r["adaptive_gate_stats"].get(tk, 0) / max(1, r["total_frames"]) for r in runs_pair]
        bx2.bar(xp, vals, width=0.48, bottom=bottom, color=tc, label=tl)
        bottom += np.array(vals)
    for i, r in enumerate(runs_pair):
        bx2.text(i, 102.0, f"{r['pipeline_fps']:.1f} FPS\n({r['avg_pipe_ms']:.1f} ms/f)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    bx2.set_xticks(xp)
    bx2.set_xticklabels(v_labels, fontsize=9)
    bx2.set_ylim(0, 122)
    bx2.set_ylabel("Tỉ lệ frame theo tầng (%)")
    bx2.set_title("2. Phân bổ tầng fast_edge_cpu() & tốc độ CPU thực tế (IMOU 1080p)", fontsize=9.8, fontweight="bold")
    bx2.legend(fontsize=7.6, loc="lower center", ncol=2)
    bx2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig2.savefig(str(out_png_2d))
    plt.close(fig2)


def main():
    t0_all = time.perf_counter()
    print("=== FULL-MODEL REAL-ROOM BENCHMARK ON PHONG1 (TIER 1 + TIER 2) ===")

    # 0. Shared calibration & undistort maps
    bg_clean = cv2.imread(str(PHONG1 / "phong1_bg_clean.jpg"))
    assert bg_clean is not None, "Missing phong1_bg_clean.jpg"
    H, W = bg_clean.shape[:2]
    gray = cv2.cvtColor(bg_clean, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ref = {k: refine_grout_dark(gray, u, v, rad=8) for k, (u, v) in DARK_GROUT_SEEDS.items()}
    markers9 = make_markers(sorted(DARK_GROUT_SEEDS.keys()), ref)
    K9, dist9, info9 = g.self_calibrate_from_floor_plane(markers9, (W, H), solve_k1=True)
    cov9 = compute_calibration_cov_3x3(info9, K9, markers9, sigma_click_px=1.0, dist=dist9)
    C_w = np.asarray(info9["C_w"], dtype=np.float64)
    R_wc = np.asarray(info9["R_c_from_w"], dtype=np.float64)
    t_wc = np.asarray(info9["t_c_from_w"], dtype=np.float64).reshape(3)
    n_cam = np.asarray(info9["n_cam"], dtype=np.float64)
    h_cam = float(C_w[2])
    ho3_keys = [k for k in sorted(DARK_GROUT_SEEDS.keys()) if k not in C6_FAST_KEYS]

    map1, map2 = cv2.initUndistortRectifyMap(K9, dist9, None, K9, (W, H), cv2.CV_32FC1)
    bg_clean_und = cv2.remap(bg_clean, map1, map2, cv2.INTER_LINEAR)

    # Extract pre-ignition clean static frame (t=0.6s, frame 15) from 010831.mp4 with blue stool in place
    cap_f0 = cv2.VideoCapture(str(FIRE_VIDEO))
    cap_f0.set(cv2.CAP_PROP_POS_FRAMES, 15)
    ok_f0, pre_fire_bg = cap_f0.read()
    cap_f0.release()
    assert ok_f0, "Failed to read frame 15 of 010831.mp4"
    pre_fire_bg_und = cv2.remap(pre_fire_bg, map1, map2, cv2.INTER_LINEAR)
    cv2.imwrite(str(PHONG1 / "phong1_fire_prefire_bg.jpg"), pre_fire_bg_und)

    # ArUco 0.144 m GT poses
    ad = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    ap = cv2.aruco.DetectorParameters()
    ap.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det_ar = cv2.aruco.ArucoDetector(ad, ap)
    s_half = ARUCO_SIZE_M / 2.0
    obj_sq = np.array([[-s_half, s_half, 0], [s_half, s_half, 0], [s_half, -s_half, 0], [-s_half, -s_half, 0]], dtype=np.float64)

    aruco_results = []
    images_und: Dict[str, np.ndarray] = {
        "bg_clean": bg_clean_und,
        "pre_fire_bg": pre_fire_bg_und,
    }
    for fn, label, z_gt in ARUCO_SPECS:
        im = cv2.imread(str(PHONG1 / fn))
        images_und[label] = cv2.remap(im, map1, map2, cv2.INTER_LINEAR)
        corners, ids, _ = det_ar.detectMarkers(im)
        assert ids is not None and len(corners) > 0, f"ArUco missing in {fn}"
        c = corners[0][0].astype(np.float64)
        uv_ctr = (float(c[:, 0].mean()), float(c[:, 1].mean()))
        _, _, tm = cv2.solvePnP(obj_sq, c, K9, dist9, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        P_w_ar = R_wc.T @ (tm.reshape(3) - t_wc)
        aruco_results.append({
            "file": fn,
            "label": label,
            "z_gt_m": z_gt,
            "uv_ctr": [round(uv_ctr[0], 2), round(uv_ctr[1], 2)],
            "P_w_aruco": [round(float(x), 4) for x in P_w_ar],
            "Z_aruco_m": round(float(P_w_ar[2]), 4),
        })

    cal = MondrianConformal3DCalibrator.load_json(str(CONFORMAL_V2))
    print(f"[CALIB 9-corner] h={h_cam:.4f}m (GT {H_CAM_GT}m), pitch={info9['pitch_deg']:.2f}°, reproj={info9['reproj_rmse_px']:.2f}px")

    # =========================================================================
    # PART 1: ALL 3D & 1-SHOT H_BG MODELS ON 3 ARUCO MARKERS + 3 FLOOR CORNERS
    # =========================================================================
    print("\n=== PART 1: FULL 3D & 1-SHOT H_BG BENCHMARK ===")
    methods_3d_summary: List[Dict[str, Any]] = []
    prefire_priors: Dict[str, Optional[StaticRoomElevationPrior]] = {"no_hbg": None}

    # (M1) Z=0 IPM
    z0_rows = []
    for rec in aruco_results:
        gt_w = np.asarray(rec["P_w_aruco"])
        pz0 = ray_intersect_z_world(tuple(rec["uv_ctr"]), K9, dist9, R_wc, C_w, 0.0, undistort=True)
        z0_rows.append({"label": rec["label"], "z_gt_m": rec["z_gt_m"], "h_bg_m": 0.0, "abs_dh_m": rec["z_gt_m"], "err_3d_m": round(float(np.linalg.norm(pz0 - gt_w)), 4)})
    methods_3d_summary.append({
        "short_name": "Z=0 IPM",
        "status": "ok",
        "backend": "Z=0 IPM baseline",
        "alignment_mode": "flat_floor",
        "elevated_3d_mae_m": round(float(np.mean([r["err_3d_m"] for r in z0_rows])), 4),
        "markers": z0_rows,
    })

    # (M3) DepthART-MNV4-S (224px)
    print("\n[LOAD] DepthART-MNV4-S (224px) ...")
    da_priors: Dict[str, StaticRoomElevationPrior] = {}
    da_times: Dict[str, float] = {}
    from depth_model import DepthBackend
    da_be = DepthBackend(prefer="depthart", depthart_encoder="MNV4-S", device="cpu")
    da_be.load()
    for key, img_u in images_und.items():
        t0 = time.perf_counter()
        pr = StaticRoomElevationPrior.from_background_image_depthart(img_u, K=K9, height_m=h_cam, n_cam=n_cam, depth_backend=da_be)
        da_times[key] = time.perf_counter() - t0
        pr.save(PRIORS_DIR / f"depthart_{key}.npz")
        da_priors[key] = pr
        print(f"  {key:20s} | {da_times[key]:.2f}s | inlier={pr.floor_inlier_ratio:.3f} planes={len(pr.plane_instances)}")
    del da_be
    gc.collect()
    res_da = eval_prior_on_markers("DepthART-MNV4-S (224px)", da_priors["bg_clean"], da_times, da_priors, aruco_results, ho3_keys, ref, K9, dist9, R_wc, t_wc, C_w, n_cam, h_cam, cov9, cal)
    res_da["short_name"] = "DepthART\nH_bg"
    methods_3d_summary.append(res_da)
    prefire_priors["depthart_hbg"] = da_priors["pre_fire_bg"]

    # (M4) DAv2-Rel-Small (518px disparity)
    try:
        d2r_priors, d2r_times, _ = run_dav2_hf_priors(
            "depth-anything/Depth-Anything-V2-Small-hf", "dav2_rel", "DAv2-Rel-Small (518px)",
            True, images_und, K9, h_cam, n_cam,
        )
        res_d2r = eval_prior_on_markers("DAv2-Rel-Small (518px)", d2r_priors["bg_clean"], d2r_times, d2r_priors, aruco_results, ho3_keys, ref, K9, dist9, R_wc, t_wc, C_w, n_cam, h_cam, cov9, cal)
        res_d2r["short_name"] = "DAv2-Rel\nH_bg"
        methods_3d_summary.append(res_d2r)
        prefire_priors["dav2_rel_hbg"] = d2r_priors["pre_fire_bg"]
    except Exception as e:
        print(f"[ERR] DAv2-Rel-Small: {e}")
        methods_3d_summary.append({"short_name": "DAv2-Rel\nH_bg", "status": "error", "error": str(e)})

    # (M2 + M5) DAv2-Metric-Indoor-Small (Zero-Shot + Floor-Anchored H_bg)
    try:
        d2m_priors, d2m_times, d2m_zs = run_dav2_hf_priors(
            "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf", "dav2_metric", "DAv2-Metric-Indoor-Small (518px)",
            False, images_und, K9, h_cam, n_cam,
            aruco_results=aruco_results, ho3_keys=ho3_keys, ref_uv=ref, dist=dist9, R_wc=R_wc, t_wc=t_wc, C_w=C_w,
        )
        if d2m_zs is not None:
            d2m_zs["short_name"] = "DAv2-Met\nZeroShot"
            methods_3d_summary.append(d2m_zs)
        res_d2m = eval_prior_on_markers("DAv2-Metric-Indoor-Small H_bg (518px)", d2m_priors["bg_clean"], d2m_times, d2m_priors, aruco_results, ho3_keys, ref, K9, dist9, R_wc, t_wc, C_w, n_cam, h_cam, cov9, cal)
        res_d2m["short_name"] = "DAv2-Met\nH_bg"
        methods_3d_summary.append(res_d2m)
        prefire_priors["dav2_metric_hbg"] = d2m_priors["pre_fire_bg"]
    except Exception as e:
        print(f"[ERR] DAv2-Metric-Indoor-Small: {e}")
        methods_3d_summary.append({"short_name": "DAv2-Met\nH_bg", "status": "error", "error": str(e)})

    # (M6) MoGe-2-ViT-S-Normal (already cached offline in D:\LAB\.hf_cache!)
    try:
        ms_priors, ms_times = run_moge2_priors(
            "microsoft/moge-2-vits-normal", "moge2_vits", "MoGe-2-ViT-S-Normal",
            images_und, K9, h_cam, n_cam, resolution_level=5,
        )
        res_ms = eval_prior_on_markers("MoGe-2-ViT-S-Normal (ScaleShift3D+R_nrm)", ms_priors["bg_clean"], ms_times, ms_priors, aruco_results, ho3_keys, ref, K9, dist9, R_wc, t_wc, C_w, n_cam, h_cam, cov9, cal)
        res_ms["short_name"] = "MoGe-2\nViT-S"
        methods_3d_summary.append(res_ms)
        prefire_priors["moge2_vits_hbg"] = ms_priors["pre_fire_bg"]
    except Exception as e:
        print(f"[ERR] MoGe-2-ViT-S-Normal: {e}")
        traceback.print_exc()
        methods_3d_summary.append({"short_name": "MoGe-2\nViT-S", "status": "error", "error": str(e)})

    # (M7) MoGe-2-ViT-L-Normal (Tier 2 — downloads into D:\LAB\.hf_cache if not cached)
    try:
        ml_priors, ml_times = run_moge2_priors(
            "microsoft/moge-2-vitl-normal", "moge2_vitl", "MoGe-2-ViT-L-Normal",
            images_und, K9, h_cam, n_cam, resolution_level=5,
        )
        res_ml = eval_prior_on_markers("MoGe-2-ViT-L-Normal (ScaleShift3D+R_nrm)", ml_priors["bg_clean"], ml_times, ml_priors, aruco_results, ho3_keys, ref, K9, dist9, R_wc, t_wc, C_w, n_cam, h_cam, cov9, cal)
        res_ml["short_name"] = "MoGe-2\nViT-L"
        methods_3d_summary.append(res_ml)
        prefire_priors["moge2_vitl_hbg"] = ml_priors["pre_fire_bg"]
    except Exception as e:
        print(f"[WARN] MoGe-2-ViT-L-Normal skipped/failed: {type(e).__name__}: {e}")
        methods_3d_summary.append({"short_name": "MoGe-2\nViT-L", "status": "error", "error": f"{type(e).__name__}: {e}"})

    # (M8) Oracle z_gt upper bound
    or_rows = []
    for rec in aruco_results:
        gt_w = np.asarray(rec["P_w_aruco"])
        po = ray_intersect_z_world(tuple(rec["uv_ctr"]), K9, dist9, R_wc, C_w, rec["z_gt_m"], undistort=True)
        or_rows.append({"label": rec["label"], "z_gt_m": rec["z_gt_m"], "h_bg_m": rec["z_gt_m"], "abs_dh_m": 0.0, "err_3d_m": round(float(np.linalg.norm(po - gt_w)), 4)})
    methods_3d_summary.append({
        "short_name": "Oracle\nz_gt",
        "status": "ok",
        "backend": "Oracle z_gt (Ray + k1)",
        "alignment_mode": "oracle",
        "elevated_3d_mae_m": round(float(np.mean([r["err_3d_m"] for r in or_rows])), 4),
        "markers": or_rows,
    })

    print("\n--- PART 1 SUMMARY (3 ArUco Elevated Markers) ---")
    for m in methods_3d_summary:
        if m.get("status") != "ok":
            print(f"  {m.get('short_name','?').replace(chr(10),' '):18s} | ERROR: {m.get('error','')[:80]}")
        else:
            err = m.get("elevated_3d_loc_mae_m", m.get("elevated_3d_mae_m"))
            dt = m.get("avg_infer_time_sec", "-")
            fl = m.get("held_out_3_floor_h_mae_m", m.get("held_out_3_floor_3d_mae_m", "-"))
            print(f"  {m['backend']:42s} | 3D MAE={err:.4f}m | floor={fl} | infer={dt}s")

    # =========================================================================
    # PART 2: FULL PRODUCTION FireCCTV4LayerPipeline (fast_edge_cpu())
    # =========================================================================
    print("\n=== PART 2: FULL PRODUCTION FireCCTV4LayerPipeline (fast_edge_cpu()) ===")
    P_w_stool_gt = np.asarray(aruco_results[0]["P_w_aruco"], dtype=np.float64)
    uv_stool_gt = np.asarray(aruco_results[0]["uv_ctr"], dtype=np.float64)

    pipeline_fire_runs: Dict[str, Dict[str, Any]] = {}
    for pk, pr_obj in prefire_priors.items():
        if pk != "no_hbg" and pr_obj is None:
            continue
        print(f"  [FIRE 667f] mode={pk} ...")
        r_run = run_full_pipeline_video(
            FIRE_VIDEO, map1, map2, pre_fire_bg_und,
            K9, h_cam, info9, n_cam, R_wc, C_w, cov9,
            elevation_prior=pr_obj,
            is_fire_video=True,
            P_w_stool_gt=P_w_stool_gt,
            t_wc=t_wc,
            store_trace=True,
        )
        pipeline_fire_runs[pk] = r_run
        print(f"    FPS={r_run['pipeline_fps']:.1f} (w/remap {r_run['end_to_end_with_remap_fps']:.1f}) | alert={r_run['first_confirmed_alert_s']}s ({r_run['confirmed_alert_frames']}f) | steady_MAE={r_run['mae_3d_steady_t14_m']}m | z_mean={r_run['mean_z_elev_m']}m | Conf95={r_run['conformal_95_cov_pct']}%")

    print("  [IDLE 1,014f] StaticBgGate + fast_edge_cpu() + Stage-2 + Layer 4 ...")
    pipeline_idle_run = run_full_pipeline_video(
        IDLE_VIDEO, map1, map2, bg_clean_und,
        K9, h_cam, info9, n_cam, R_wc, C_w, cov9,
        elevation_prior=prefire_priors.get("moge2_vits_hbg") or prefire_priors.get("dav2_rel_hbg"),
        is_fire_video=False,
    )
    print(f"    FPS={pipeline_idle_run['pipeline_fps']:.1f} (w/remap {pipeline_idle_run['end_to_end_with_remap_fps']:.1f}) | confirmed_FP={pipeline_idle_run['confirmed_alert_frames']} | cand={pipeline_idle_run['candidate_only_frames']} | max_conf={pipeline_idle_run['max_conf_seen']}")

    # =========================================================================
    # PART 3: FULL 2D SOTA DETECTOR & LAYER-1 COMPONENT ABLATION
    # =========================================================================
    print("\n=== PART 3: 2D SOTA DETECTOR & LAYER-1 ABLATION (67 fire / 41 idle frames) ===")
    fire_frames: List[Tuple[float, np.ndarray]] = []
    cap_f = cv2.VideoCapture(str(FIRE_VIDEO))
    nf_f = int(cap_f.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_f = cap_f.get(cv2.CAP_PROP_FPS) or 25.0
    for fidx in range(0, nf_f, 10):
        cap_f.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, fr = cap_f.read()
        if ok:
            fire_frames.append((fidx / fps_f, fr))
    cap_f.release()

    idle_frames: List[np.ndarray] = []
    cap_i = cv2.VideoCapture(str(IDLE_VIDEO))
    nf_i = int(cap_i.get(cv2.CAP_PROP_FRAME_COUNT))
    for fidx in range(0, nf_i, 25):
        cap_i.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, fr = cap_i.read()
        if ok:
            idle_frames.append(fr)
    cap_i.release()

    s2_micro = Stage2ContextROIVerifier(str(STAGE2_MICRO))
    s2_mnv3s = Stage2ContextROIVerifier(str(STAGE2_MNV3S))

    det_2d_rows: List[Dict[str, Any]] = []
    r_fp32, fp32_dets = benchmark_2d_onnx("YOLO26n V6-KD FP32", YOLO_FP32, 768, fire_frames, idle_frames, stage2=None, capture_dets=True)
    det_2d_rows.append(r_fp32)
    r_fp32_micro, _ = benchmark_2d_onnx("YOLO26n + S2-Micro v2", YOLO_FP32, 768, fire_frames, idle_frames, stage2=s2_micro)
    det_2d_rows.append(r_fp32_micro)
    r_fp32_mnv3, _ = benchmark_2d_onnx("YOLO26n + S2-MNV3-S", YOLO_FP32, 768, fire_frames, idle_frames, stage2=s2_mnv3s)
    det_2d_rows.append(r_fp32_mnv3)
    r_m3, _ = benchmark_2d_onnx("YOLO26n M3-INT8 (768)", YOLO_M3_768, 768, fire_frames, idle_frames, stage2=s2_micro)
    det_2d_rows.append(r_m3)
    r_int8, _ = benchmark_2d_onnx("YOLO26n INT8 (768)", YOLO_INT8, 768, fire_frames, idle_frames, stage2=s2_micro)
    det_2d_rows.append(r_int8)

    for lbl, pth, isz, is_rt in [
        ("Teacher YOLO26s", TEACHER_YOLO26S, 768, False),
        ("YOLOv9s (D-Fire)", YOLOV9S_PT, 640, False),
        ("YOLO12s (D-Fire)", YOLO12S_PT, 640, False),
        ("RT-DETR-L (D-Fire)", RTDETR_L_PT, 640, True),
        ("DDAF Dense-b16", DDAF_PT, 640, False),
    ]:
        det_2d_rows.append(benchmark_2d_ultralytics(lbl, pth, isz, fire_frames, idle_frames, is_rtdetr=is_rt))

    for r in det_2d_rows:
        if r.get("status") == "ok":
            print(f"  {r['model']:24s} | {r['file_mb']:5.1f}MB | {r['avg_cpu_ms']:6.1f}ms | Fire={r['fire_det_frames']:2d}/{r['fire_total_frames']} ({r['fire_recall_pct']:5.1f}%) | Steady={r['fire_steady_det']}/{r['fire_steady_total']} | IdleFP={r['idle_fp_frames']}/{r['idle_total_frames']}")
        else:
            print(f"  {r['model']:24s} | {r['status']}: {r.get('error','')[:80]}")

    # Layer-1 Keypoint Refiner Ablation (YOLO raw vs DSNT v7 vs DSNT v8b)
    dsnt_v7 = DSNTUncertaintyEstimator(str(DSNT_V7), refine_blend=1.0, adaptive_scale_gate=True)
    dsnt_v8b = DSNTUncertaintyEstimator(str(DSNT_V8B), refine_blend=1.0, adaptive_scale_gate=True)

    raw_px_all, v7_px_all, v8_px_all = [], [], []
    raw_px_st, v7_px_st, v8_px_st = [], [], []
    t_v7, t_v8 = 0.0, 0.0
    for ts, fr, det in fp32_dets:
        box = det["box"]
        kx0, ky0 = float(det["kpt"][0]), float(det["kpt"][1])
        d_raw = float(np.hypot(kx0 - uv_stool_gt[0], ky0 - uv_stool_gt[1]))

        t0 = time.perf_counter()
        o7 = dsnt_v7.estimate(fr, box, kx0, ky0)
        t_v7 += time.perf_counter() - t0
        x7, y7 = (float(o7.refined_xy[0]), float(o7.refined_xy[1])) if (o7 is not None and getattr(o7, "refined_xy", None) is not None) else (kx0, ky0)
        d_v7 = float(np.hypot(x7 - uv_stool_gt[0], y7 - uv_stool_gt[1]))

        t0 = time.perf_counter()
        o8 = dsnt_v8b.estimate(fr, box, kx0, ky0)
        t_v8 += time.perf_counter() - t0
        x8, y8 = (float(o8.refined_xy[0]), float(o8.refined_xy[1])) if (o8 is not None and getattr(o8, "refined_xy", None) is not None) else (kx0, ky0)
        d_v8 = float(np.hypot(x8 - uv_stool_gt[0], y8 - uv_stool_gt[1]))

        raw_px_all.append(d_raw); v7_px_all.append(d_v7); v8_px_all.append(d_v8)
        if ts >= 14.0:
            raw_px_st.append(d_raw); v7_px_st.append(d_v7); v8_px_st.append(d_v8)

    kpt_ablation = {
        "n_frames_all": len(raw_px_all),
        "n_frames_steady_t14": len(raw_px_st),
        "yolo_raw_px_all": round(float(np.mean(raw_px_all)), 2) if raw_px_all else None,
        "yolo_raw_px_steady": round(float(np.mean(raw_px_st)), 2) if raw_px_st else None,
        "dsnt_v7_32k_px_all": round(float(np.mean(v7_px_all)), 2) if v7_px_all else None,
        "dsnt_v7_32k_px_steady": round(float(np.mean(v7_px_st)), 2) if v7_px_st else None,
        "dsnt_v7_avg_ms": round(1000.0 * t_v7 / max(1, len(raw_px_all)), 2),
        "dsnt_v8b_13k_px_all": round(float(np.mean(v8_px_all)), 2) if v8_px_all else None,
        "dsnt_v8b_13k_px_steady": round(float(np.mean(v8_px_st)), 2) if v8_px_st else None,
        "dsnt_v8b_avg_ms": round(1000.0 * t_v8 / max(1, len(raw_px_all)), 2),
    }
    print(f"  [KPT ABLATION] Raw={kpt_ablation['yolo_raw_px_steady']}px | DSNT v7={kpt_ablation['dsnt_v7_32k_px_steady']}px ({kpt_ablation['dsnt_v7_avg_ms']}ms) | DSNT v8b={kpt_ablation['dsnt_v8b_13k_px_steady']}px ({kpt_ablation['dsnt_v8b_avg_ms']}ms)")

    # =========================================================================
    # PART 4: SAVE JSON & CHARTS
    # =========================================================================
    out_png_3d = PHONG1 / "phong1_full_models_3d_compare.png"
    out_png_2d = PHONG1 / "phong1_full_models_2d_and_fps.png"
    make_charts(methods_3d_summary, pipeline_fire_runs, pipeline_idle_run, det_2d_rows, out_png_3d, out_png_2d)

    out_json = {
        "room": "phong1_imou_1080p",
        "elapsed_s": round(time.perf_counter() - t0_all, 2),
        "calibration_9corner": {
            "f_px": round(float(K9[0, 0]), 2),
            "k1": round(float(dist9[0]), 5),
            "h_cam_m": round(h_cam, 4),
            "h_cam_gt_m": H_CAM_GT,
            "pitch_deg": round(float(info9["pitch_deg"]), 2),
            "roll_deg": round(float(info9["roll_deg"]), 2),
            "reproj_rmse_px": round(float(info9["reproj_rmse_px"]), 3),
        },
        "aruco_gt_markers": aruco_results,
        "part1_3d_models_benchmark": methods_3d_summary,
        "part2_full_pipeline_fire_010831": {
            k: {kk: vv for kk, vv in v.items() if kk != "trace_sample"}
            for k, v in pipeline_fire_runs.items()
        },
        "part2_full_pipeline_idle_005907": pipeline_idle_run,
        "part3_2d_sota_detectors": det_2d_rows,
        "part3_layer1_keypoint_ablation": kpt_ablation,
    }
    json_path = PHONG1 / "phong1_full_models_benchmark.json"
    json_path.write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE in {time.perf_counter() - t0_all:.1f}s")
    print(f"SAVED: {json_path}\nSAVED: {out_png_3d}\nSAVED: {out_png_2d}")


if __name__ == "__main__":
    main()

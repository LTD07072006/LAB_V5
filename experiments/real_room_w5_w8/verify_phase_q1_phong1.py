"""Verify Phase Q1 upgrade on real IMOU 1080p CCTV footage (phong1).

Reuses cached .npz priors in phong1/priors/ (zero depth re-inference!).
Crucial test: runs DEFAULT FireCCTV4LayerPipeline WITH lifting_weights=LIFTING_COMPACT
(NO manual None!) on steep pitch=44.4 deg mount to verify automatic OOD delegation + soft H_bg.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

ROOT = Path(r"d:\LAB\FireGrounder-V3")
PHONG1 = ROOT / "experiments" / "real_room_w5_w8" / "phong1"
PRIORS_DIR = PHONG1 / "priors"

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
from static_bg_foreground_gate import StaticBackgroundForegroundGate
from static_elevation_prior import StaticRoomElevationPrior
from temporal_layer4 import Layer4Config

L_TILE = 2.01 / 5.0
DARK_GROUT_SEEDS = {
    (1, 0): (804.0, 1022.0), (2, 0): (1071.0, 1018.0),
    (0, 1): (562.0, 804.0),  (1, 1): (811.0, 802.0),  (2, 1): (1055.0, 796.0), (3, 1): (1298.0, 789.0),
    (1, 2): (815.0, 615.0),  (2, 2): (1038.0, 611.0), (3, 2): (1258.0, 603.0),
}
YOLO_M3_768 = ROOT / "experiments" / "cv_book_2d" / "output" / "mixed_int8_models" / "v6_soup_a50_M3_StemAndHeadFP32.onnx"
YOLO_M3_384 = ROOT / "experiments" / "cv_book_2d" / "output" / "mixed_int8_models" / "v6_soup_a50_384_M3_StemAndHeadFP32.onnx"
STAGE2_MICRO = ROOT / "models" / "Depth3D_Localizer" / "weights" / "stage2_roi_verifier_micro_v2.onnx"
DSNT_V8B = ROOT / "models" / "Depth3D_Localizer" / "weights" / "v8_dsnt_pw_compact.onnx"
LIFTING_COMPACT = ROOT / "models" / "Depth3D_Localizer" / "weights" / "cctv_lifting_head_ctx_hetero_compact.npz"
CONFORMAL_V2 = ROOT / "models" / "Depth3D_Localizer" / "weights" / "mondrian_conformal_3d_v2.json"
FIRE_VIDEO = PHONG1 / "phong1_20270101_010831.mp4"


def refine_grout_dark(gray_img: np.ndarray, u0: float, v0: float, rad: int = 8) -> Tuple[float, float]:
    H, W = gray_img.shape
    x0, x1 = max(0, int(u0 - rad)), min(W, int(u0 + rad + 1))
    y0, y1 = max(0, int(v0 - rad)), min(H, int(v0 + rad + 1))
    patch = cv2.GaussianBlur(gray_img[y0:y1, x0:x1], (3, 3), 0.7)
    bg_p = cv2.GaussianBlur(patch, (13, 13), 3.5)
    sig = np.clip(bg_p - patch, 0.0, None)
    rp, cp = sig.mean(axis=1), sig.mean(axis=0)

    def smax(p):
        i = int(np.argmax(p))
        if 0 < i < len(p) - 1:
            a, b, c = float(p[i - 1]), float(p[i]), float(p[i + 1])
            d = a - 2.0 * b + c
            if abs(d) > 1e-6:
                return i + 0.5 * (a - c) / d
        return float(i)

    return float(x0 + smax(cp)), float(y0 + smax(rp))


def main():
    t0_all = time.perf_counter()
    full_json = json.loads((PHONG1 / "phong1_full_models_benchmark.json").read_text(encoding="utf-8"))
    aruco = full_json["aruco_gt_markers"]

    bg_clean = cv2.imread(str(PHONG1 / "phong1_bg_clean.jpg"))
    H, W = bg_clean.shape[:2]
    gray = cv2.cvtColor(bg_clean, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ref = {k: refine_grout_dark(gray, u, v, rad=8) for k, (u, v) in DARK_GROUT_SEEDS.items()}
    markers9 = [
        {"id": f"C{i}", "uv_px": [ref[k][0], ref[k][1]], "gt_xyz_m": [k[0] * L_TILE, k[1] * L_TILE, 0.0]}
        for i, k in enumerate(sorted(DARK_GROUT_SEEDS.keys()), 1)
    ]
    K9, dist9, info9 = g.self_calibrate_from_floor_plane(markers9, (W, H), solve_k1=True)
    cov9 = compute_calibration_cov_3x3(info9, K9, markers9, sigma_click_px=1.0, dist=dist9)
    C_w = np.asarray(info9["C_w"], dtype=np.float64)
    R_wc = np.asarray(info9["R_c_from_w"], dtype=np.float64)
    t_wc = np.asarray(info9["t_c_from_w"], dtype=np.float64).reshape(3)
    n_cam = np.asarray(info9["n_cam"], dtype=np.float64)
    h_cam = float(C_w[2])
    cal = MondrianConformal3DCalibrator.load_json(str(CONFORMAL_V2))

    # Part A: 3 ArUco markers across all 5 cached H_bg backends
    print("=== PHASE Q1 PHONG1 — 3 ARUCO ELEVATED MARKERS (SOFT H_bg + SAFE SNAP) ===")
    marker_summary = {}
    for bkey, blbl in [
        ("depthart", "DepthART-MNV4-S H_bg"),
        ("dav2_rel", "DAv2-Rel-S H_bg"),
        ("dav2_metric", "DAv2-Metric-S H_bg"),
        ("moge2_vits", "MoGe-2 ViT-S H_bg"),
        ("moge2_vitl", "MoGe-2 ViT-L H_bg"),
    ]:
        errs, hits = [], []
        for rec in aruco:
            pr = StaticRoomElevationPrior.load(PRIORS_DIR / f"{bkey}_{rec['label']}.npz")
            uu, vv = g.undistort_uv(tuple(rec["uv_ctr"]), K9, dist9)
            gt_w = np.asarray(rec["P_w_aruco"], dtype=np.float64)
            gt_cam = R_wc @ gt_w + t_wc
            loc = CCTVGroundPlaneLocalizer(
                height_m=h_cam, K=K9, n_cam=n_cam, min_grazing_cos=1e-4,
                lifting_head=None, elevation_prior=pr, calib_cov=cov9,
                conformal_calibrator=cal, conformal_alpha=0.05, use_fullstack_cov=True,
            )
            res = loc.localize(float(uu), float(vv), use_temporal_filter=False, cov_2d_px=np.diag([1.0, 1.0]))
            pred_w = C_w + R_wc.T @ np.asarray(res.xyz_cam, dtype=np.float64)
            err = float(np.linalg.norm(pred_w - gt_w))
            hit = bool(res.conformal_ellipsoid.contains(gt_cam)) if res.conformal_ellipsoid is not None else False
            errs.append(err); hits.append(hit)
        marker_summary[bkey] = {"label": blbl, "mae_3d_m": round(float(np.mean(errs)), 4), "conf95_hits": int(sum(hits)), "per_marker_m": [round(e, 4) for e in errs]}
        print(f"  {blbl:24s} | MAE={marker_summary[bkey]['mae_3d_m']:.4f}m | Conf95={sum(hits)}/3 | markers={marker_summary[bkey]['per_marker_m']}")

    # Part B: DEFAULT full FireCCTV4LayerPipeline (WITH lifting_weights=LIFTING_COMPACT!) on 010831.mp4
    print("\n=== PHASE Q1 PHONG1 — DEFAULT FULL 4-LAYER PIPELINE (WITH lifting_head!) ON 010831.mp4 ===")
    map1, map2 = cv2.initUndistortRectifyMap(K9, dist9, None, K9, (W, H), cv2.CV_32FC1)
    pre_fire_bg_und = cv2.imread(str(PHONG1 / "phong1_fire_prefire_bg.jpg"))
    cap = cv2.VideoCapture(str(FIRE_VIDEO))
    fps_vid = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames_und = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames_und.append(cv2.remap(fr, map1, map2, cv2.INTER_LINEAR))
    cap.release()

    P_w_stool_gt = np.asarray(aruco[0]["P_w_aruco"], dtype=np.float64)
    gt_cam = R_wc @ P_w_stool_gt + t_wc
    cam_prof = CameraCalibrationProfile(
        K=K9, height_m=h_cam, pitch_deg=float(info9["pitch_deg"]), roll_deg=float(info9["roll_deg"]),
        n_cam=n_cam, R_world_to_camera=R_wc, camera_position=C_w, dist_coeffs=None, calib_cov=cov9,
    )

    video_summary = {}
    for key, npz_name, lbl in [
        ("moge2_vitl_prefire", "moge2_vitl_pre_fire_bg.npz", "MoGe-2 ViT-L (pre-fire, AUTO OOD)"),
        ("moge2_vits_prefire", "moge2_vits_pre_fire_bg.npz", "MoGe-2 ViT-S (pre-fire, AUTO OOD)"),
        ("dav2_rel_prefire", "dav2_rel_pre_fire_bg.npz", "DAv2-Rel-S (pre-fire, AUTO OOD)"),
        ("dav2_metric_prefire", "dav2_metric_pre_fire_bg.npz", "DAv2-Metric-S (pre-fire, AUTO OOD)"),
        ("depthart_prefire", "depthart_pre_fire_bg.npz", "DepthART (pre-fire, AUTO OOD)"),
    ]:
        pr = StaticRoomElevationPrior.load(PRIORS_DIR / npz_name)
        pipe = FireCCTV4LayerPipeline(
            onnx_path=YOLO_M3_768,
            fast_onnx_path=YOLO_M3_384,
            fast_imgsz=384,
            imgsz=768,
            camera=cam_prof,
            lifting_weights=LIFTING_COMPACT,  # DEFAULT! NO manual None!
            elevation_prior=pr,
            foreground_gate=StaticBackgroundForegroundGate(pre_fire_bg_und),
            roi_verifier_path=STAGE2_MICRO,
            dsnt_estimator=DSNTUncertaintyEstimator(str(DSNT_V8B), refine_blend=1.0, adaptive_scale_gate=True),
            layer4_cfg=Layer4Config(calib_cov=cov9),
            adaptive_cfg=AdaptiveLayer1Config.fast_edge_cpu(),
            conformal_calibrator_path=CONFORMAL_V2,
        )
        t0 = time.perf_counter()
        errs_all, errs_st, z_preds, hits, srcs = [], [], [], [], {}
        for idx, fr in enumerate(frames_und):
            ts = idx / fps_vid
            for out in pipe.process_frame(fr):
                if not out.alert:
                    continue
                pw = np.asarray(out.xyz_world, dtype=np.float64)
                err = float(np.linalg.norm(pw - P_w_stool_gt))
                errs_all.append(err)
                z_preds.append(float(out.location_3d.z_elev_m))
                src = str(out.location_3d.source)
                srcs[src] = srcs.get(src, 0) + 1
                if out.location_3d.conformal_ellipsoid is not None:
                    hits.append(bool(out.location_3d.conformal_ellipsoid.contains(gt_cam)))
                if ts >= 14.0:
                    errs_st.append(err)
                break
        dt = time.perf_counter() - t0
        video_summary[key] = {
            "label": lbl,
            "mae_3d_all_m": round(float(np.mean(errs_all)), 4) if errs_all else None,
            "mae_3d_steady_t14_m": round(float(np.mean(errs_st)), 4) if errs_st else None,
            "mean_z_elev_m": round(float(np.mean(z_preds)), 4) if z_preds else None,
            "conf95_cov_pct": round(100.0 * sum(hits) / len(hits), 1) if hits else None,
            "fps": round(len(frames_und) / max(dt, 1e-6), 2),
            "sources": srcs,
        }
        v = video_summary[key]
        print(f"  {lbl:36s} | steady={v['mae_3d_steady_t14_m']}m | z={v['mean_z_elev_m']}m | Conf95={v['conf95_cov_pct']}% | FPS={v['fps']} | src={v['sources']}")

    out_path = PHONG1 / "phong1_phase_q1_verified.json"
    out_path.write_text(json.dumps({
        "elapsed_s": round(time.perf_counter() - t0_all, 2),
        "aruco_markers": marker_summary,
        "video_default_pipeline_auto_ood": video_summary,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE in {time.perf_counter() - t0_all:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()

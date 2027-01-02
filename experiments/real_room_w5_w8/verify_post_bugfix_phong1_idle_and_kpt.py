"""Post-Bugfix Verification on real IMOU 1080p CCTV footage (phong1).

Part A: Idle room 005907.mp4 (1,014 frames) — tests cooldown_left fix, Tier-1 static pre-veto,
        scan_skipped suppressor retention, and StaticBackgroundForegroundGate self-luminous+noise fix.
Part B: Live fire 010831.mp4 (667 frames) — tests steady vs all MAE, Conformal 3-stratum volumes,
        and Conf@95 breakdown on moge2_vitl_pre_fire_bg.npz and dav2_rel_pre_fire_bg.npz.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

ROOT = Path(r"d:\LAB\FireGrounder-V3")
PHONG1 = ROOT / "experiments" / "real_room_w5_w8" / "phong1"
PRIORS_DIR = PHONG1 / "priors"
OUT_JSON = PHONG1 / "phong1_post_bugfix_idle_kpt.json"

sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))

import real_room_calib_geom as g
from real_room_hbg_eval import compute_calibration_cov_3x3
from cctv_4layer_pipeline import (
    AdaptiveLayer1Config,
    CameraCalibrationProfile,
    FireCCTV4LayerPipeline,
)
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
IDLE_VIDEO = PHONG1 / "phong1_20270101_005907.mp4"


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
    base_idle = full_json.get("part2_full_pipeline_idle_005907", {})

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
    map1, map2 = cv2.initUndistortRectifyMap(K9, dist9, None, K9, (W, H), cv2.CV_32FC1)
    bg_clean_und = cv2.remap(bg_clean, map1, map2, cv2.INTER_LINEAR)

    cam_prof = CameraCalibrationProfile(
        K=K9, height_m=h_cam, pitch_deg=float(info9["pitch_deg"]), roll_deg=float(info9["roll_deg"]),
        n_cam=n_cam, R_world_to_camera=R_wc, camera_position=C_w, dist_coeffs=None, calib_cov=cov9,
    )

    # Part A: Idle room 005907.mp4 (1,014 frames)
    print("=== PART A: IDLE ROOM 005907.mp4 (1,014 frames) POST-BUGFIX ===")
    pipe_idle = FireCCTV4LayerPipeline(
        onnx_path=YOLO_M3_768,
        fast_onnx_path=YOLO_M3_384,
        fast_imgsz=384,
        imgsz=768,
        camera=cam_prof,
        lifting_weights=LIFTING_COMPACT,
        elevation_prior=None,
        foreground_gate=StaticBackgroundForegroundGate(bg_clean_und),
        roi_verifier_path=STAGE2_MICRO,
        dsnt_estimator=DSNTUncertaintyEstimator(str(DSNT_V8B), refine_blend=1.0, adaptive_scale_gate=True),
        layer4_cfg=Layer4Config(calib_cov=cov9),
        adaptive_cfg=AdaptiveLayer1Config.fast_edge_cpu(),
        conformal_calibrator_path=CONFORMAL_V2,
    )
    cap = cv2.VideoCapture(str(IDLE_VIDEO))
    fps_idle_vid = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_idle = 0
    t_pipe = 0.0
    t_remap = 0.0
    first_alert_s = None
    confirmed_frames = 0
    candidate_frames = 0
    max_conf = 0.0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        ts = n_idle / fps_idle_vid
        n_idle += 1
        tr0 = time.perf_counter()
        fr_u = cv2.remap(fr, map1, map2, cv2.INTER_LINEAR)
        t_remap += time.perf_counter() - tr0
        tp0 = time.perf_counter()
        outs = pipe_idle.process_frame(fr_u)
        t_pipe += time.perf_counter() - tp0
        if not outs:
            continue
        for o in outs:
            if o.detection is not None and float(o.detection.conf) > max_conf:
                max_conf = float(o.detection.conf)
            if o.alert:
                confirmed_frames += 1
                if first_alert_s is None:
                    first_alert_s = round(ts, 2)
            else:
                candidate_frames += 1
    cap.release()

    idle_res = {
        "total_frames": n_idle,
        "pipeline_fps": round(n_idle / max(t_pipe, 1e-6), 2),
        "end_to_end_with_remap_fps": round(n_idle / max(t_pipe + t_remap, 1e-6), 2),
        "avg_pipe_ms": round(1000.0 * t_pipe / max(n_idle, 1), 2),
        "avg_remap_ms": round(1000.0 * t_remap / max(n_idle, 1), 2),
        "first_confirmed_alert_s": first_alert_s,
        "confirmed_alert_frames": confirmed_frames,
        "candidate_only_frames": candidate_frames,
        "max_conf_seen": round(max_conf, 4),
        "adaptive_gate_stats": pipe_idle.adaptive_gate.stats if pipe_idle.adaptive_gate is not None else {},
        "foreground_gate_stats": pipe_idle.foreground_gate.stats if pipe_idle.foreground_gate is not None else {},
    }
    print(
        f"  FPS: {base_idle.get('pipeline_fps')} -> {idle_res['pipeline_fps']} | "
        f"Tier2: {base_idle.get('adaptive_gate_stats', {}).get('tier2_highres')} -> {idle_res['adaptive_gate_stats'].get('tier2_highres')} | "
        f"cooldown_tier2: {base_idle.get('adaptive_gate_stats', {}).get('reasons', {}).get('cooldown_tier2', 0)} -> {idle_res['adaptive_gate_stats'].get('reasons', {}).get('cooldown_tier2', 0)} | "
        f"FP_confirmed: {base_idle.get('confirmed_alert_frames')} -> {idle_res['confirmed_alert_frames']}"
    )

    # Part B: Live Fire 010831.mp4 (667 frames) — steady vs all + Conformal breakdown
    print("\n=== PART B: LIVE FIRE 010831.mp4 (667 frames) STEADY VS ALL + CONFORMAL ===")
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
    fire_summary: Dict[str, Any] = {}
    for key, npz_name, lbl in [
        ("moge2_vitl_prefire", "moge2_vitl_pre_fire_bg.npz", "MoGe-2 ViT-L (pre-fire)"),
        ("dav2_rel_prefire", "dav2_rel_pre_fire_bg.npz", "DAv2-Rel-S (pre-fire)"),
    ]:
        pr = StaticRoomElevationPrior.load(PRIORS_DIR / npz_name)
        pipe = FireCCTV4LayerPipeline(
            onnx_path=YOLO_M3_768,
            fast_onnx_path=YOLO_M3_384,
            fast_imgsz=384,
            imgsz=768,
            camera=cam_prof,
            lifting_weights=LIFTING_COMPACT,
            elevation_prior=pr,
            foreground_gate=StaticBackgroundForegroundGate(pre_fire_bg_und),
            roi_verifier_path=STAGE2_MICRO,
            dsnt_estimator=DSNTUncertaintyEstimator(str(DSNT_V8B), refine_blend=1.0, adaptive_scale_gate=True),
            layer4_cfg=Layer4Config(calib_cov=cov9),
            adaptive_cfg=AdaptiveLayer1Config.fast_edge_cpu(),
            conformal_calibrator_path=CONFORMAL_V2,
        )
        t0 = time.perf_counter()
        errs_all, errs_st = [], []
        hits_all, hits_st, vols_st = [], [], []
        srcs, strata = {}, {}
        for idx, fr in enumerate(frames_und):
            ts = idx / fps_vid
            for o in pipe.process_frame(fr):
                if not o.alert or o.location_3d is None:
                    continue
                pw = np.asarray(o.xyz_world, dtype=np.float64)
                err = float(np.linalg.norm(pw - P_w_stool_gt))
                errs_all.append(err)
                src = str(o.location_3d.source)
                srcs[src] = srcs.get(src, 0) + 1
                ell = o.location_3d.conformal_ellipsoid
                hit = bool(ell.contains(gt_cam)) if ell is not None else None
                if hit is not None:
                    hits_all.append(hit)
                    strata[str(ell.stratum)] = strata.get(str(ell.stratum), 0) + 1
                if ts >= 14.0:
                    errs_st.append(err)
                    if hit is not None:
                        hits_st.append(hit)
                        vols_st.append(float(ell.volume_m3))
                break
        dt = time.perf_counter() - t0
        fire_summary[key] = {
            "label": lbl,
            "pipeline_fps": round(len(frames_und) / max(dt, 1e-6), 2),
            "mae_3d_all_m": round(float(np.mean(errs_all)), 4) if errs_all else None,
            "mae_3d_steady_t14_m": round(float(np.mean(errs_st)), 4) if errs_st else None,
            "conf95_all_pct": round(100.0 * sum(hits_all) / len(hits_all), 1) if hits_all else None,
            "conf95_steady_t14_pct": round(100.0 * sum(hits_st) / len(hits_st), 1) if hits_st else None,
            "med_vol_steady_m3": round(float(np.median(vols_st)), 5) if vols_st else None,
            "sources": srcs,
            "strata": strata,
        }
        r = fire_summary[key]
        print(
            f"  {lbl:24s} | all={r['mae_3d_all_m']}m | steady={r['mae_3d_steady_t14_m']}m | "
            f"Conf95 all={r['conf95_all_pct']}% steady={r['conf95_steady_t14_pct']}% | "
            f"MedV_st={r['med_vol_steady_m3']}m3 | FPS={r['pipeline_fps']} | strata={r['strata']}"
        )

    out = {
        "elapsed_s": round(time.perf_counter() - t0_all, 2),
        "idle_005907_baseline": {
            "pipeline_fps": base_idle.get("pipeline_fps"),
            "tier2_highres": base_idle.get("adaptive_gate_stats", {}).get("tier2_highres"),
            "cooldown_tier2": base_idle.get("adaptive_gate_stats", {}).get("reasons", {}).get("cooldown_tier2", 0),
            "confirmed_alert_frames": base_idle.get("confirmed_alert_frames"),
        },
        "idle_005907_post_bugfix": idle_res,
        "fire_010831_post_bugfix": fire_summary,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE in {out['elapsed_s']}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()

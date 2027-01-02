"""Fast steep-mount H_bg video evaluation (lifting_weights=None) & chart polish for phong1.

Reuses already-cached .npz priors in phong1/priors/ (zero depth model re-inference!)
and regenerates non-overlapping high-DPI charts for the 4-page quick comparison PDF.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"d:\LAB\FireGrounder-V3")
PHONG1 = ROOT / "experiments" / "real_room_w5_w8" / "phong1"
PRIORS_DIR = PHONG1 / "priors"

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
CONFORMAL_V2 = ROOT / "models" / "Depth3D_Localizer" / "weights" / "mondrian_conformal_3d_v2.json"
FIRE_VIDEO = PHONG1 / "phong1_20270101_010831.mp4"


def refine_grout_dark(gray_img: np.ndarray, u0: float, v0: float, rad: int = 8):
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


def ray_z(uv, K, R_wc, C_w, z_world):
    ray_c = np.linalg.inv(K) @ np.array([uv[0], uv[1], 1.0], dtype=np.float64)
    ray_w = R_wc.T @ ray_c
    lam = (z_world - C_w[2]) / ray_w[2]
    return C_w + lam * ray_w


def run_steep_video(
    frames_und: List[np.ndarray],
    fps_vid: float,
    pre_fire_bg_und: np.ndarray,
    K: np.ndarray,
    h_cam: float,
    info: Dict[str, Any],
    n_cam: np.ndarray,
    R_wc: np.ndarray,
    t_wc: np.ndarray,
    C_w: np.ndarray,
    cov9: np.ndarray,
    prior: Optional[StaticRoomElevationPrior],
    P_w_stool_gt: np.ndarray,
    label: str,
) -> Dict[str, Any]:
    cam = CameraCalibrationProfile(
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
    pipe = FireCCTV4LayerPipeline(
        onnx_path=YOLO_M3_768,
        fast_onnx_path=YOLO_M3_384,
        fast_imgsz=384,
        imgsz=768,
        camera=cam,
        lifting_weights=None,  # Pure 1-shot H_bg mode for steep OOD camera mount (pitch=44.4 deg)
        elevation_prior=prior,
        foreground_gate=StaticBackgroundForegroundGate(pre_fire_bg_und),
        roi_verifier_path=STAGE2_MICRO,
        dsnt_estimator=DSNTUncertaintyEstimator(str(DSNT_V8B), refine_blend=1.0, adaptive_scale_gate=True),
        layer4_cfg=Layer4Config(calib_cov=cov9),
        adaptive_cfg=AdaptiveLayer1Config.fast_edge_cpu(),
        conformal_calibrator_path=CONFORMAL_V2,
    )
    gt_cam = R_wc @ P_w_stool_gt + t_wc
    t0 = time.perf_counter()
    errs_all, errs_st, z0_st, or_st, z_preds = [], [], [], [], []
    hits, vols, sources = [], [], {}
    trace = []
    first_s = None
    n_conf = 0
    for idx, fr in enumerate(frames_und):
        ts = idx / fps_vid
        outs = pipe.process_frame(fr)
        for out in outs:
            if not out.alert:
                continue
            n_conf += 1
            if first_s is None:
                first_s = round(ts, 2)
            loc3d = out.location_3d
            pw = np.asarray(out.xyz_world, dtype=np.float64)
            err = float(np.linalg.norm(pw - P_w_stool_gt))
            ze = float(loc3d.z_elev_m) if loc3d is not None else 0.0
            src = str(loc3d.source) if loc3d is not None else "unknown"
            errs_all.append(err)
            z_preds.append(ze)
            sources[src] = sources.get(src, 0) + 1
            if loc3d is not None and loc3d.conformal_ellipsoid is not None:
                vols.append(float(loc3d.conformal_ellipsoid.volume_m3))
                hits.append(bool(loc3d.conformal_ellipsoid.contains(gt_cam)))
            if ts >= 14.0:
                errs_st.append(err)
                if out.detection is not None:
                    z0_st.append(float(np.linalg.norm(ray_z((out.detection.kx, out.detection.ky), K, R_wc, C_w, 0.0) - P_w_stool_gt)))
                    or_st.append(float(np.linalg.norm(ray_z((out.detection.kx, out.detection.ky), K, R_wc, C_w, 0.30) - P_w_stool_gt)))
            if idx % 5 == 0:
                trace.append({"t_s": round(ts, 2), "err_3d_m": round(err, 4), "z_elev_m": round(ze, 3), "source": src})
            break
    dt = time.perf_counter() - t0
    return {
        "label": label,
        "pipeline_fps": round(len(frames_und) / max(dt, 1e-6), 2),
        "avg_pipe_ms": round(1000.0 * dt / max(1, len(frames_und)), 2),
        "first_confirmed_alert_s": first_s,
        "confirmed_alert_frames": n_conf,
        "mae_3d_all_m": round(float(np.mean(errs_all)), 4) if errs_all else None,
        "mae_3d_steady_t14_m": round(float(np.mean(errs_st)), 4) if errs_st else None,
        "z0_ipm_mae_steady_t14_m": round(float(np.mean(z0_st)), 4) if z0_st else None,
        "oracle_z030_mae_steady_t14_m": round(float(np.mean(or_st)), 4) if or_st else None,
        "mean_z_elev_m": round(float(np.mean(z_preds)), 4) if z_preds else None,
        "conformal_95_cov_pct": round(100.0 * sum(hits) / len(hits), 1) if hits else None,
        "conformal_mean_vol_m3": round(float(np.mean(vols)), 5) if vols else None,
        "sources_breakdown": sources,
        "trace_sample": trace,
    }


def main():
    t0_all = time.perf_counter()
    full_json = json.loads((PHONG1 / "phong1_full_models_benchmark.json").read_text(encoding="utf-8"))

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
    P_w_stool_gt = np.asarray(full_json["aruco_gt_markers"][0]["P_w_aruco"], dtype=np.float64)

    map1, map2 = cv2.initUndistortRectifyMap(K9, dist9, None, K9, (W, H), cv2.CV_32FC1)
    pre_fire_bg_und = cv2.imread(str(PHONG1 / "phong1_fire_prefire_bg.jpg"))

    print("Pre-decoding 667 undistorted frames of 010831.mp4 ...")
    cap = cv2.VideoCapture(str(FIRE_VIDEO))
    fps_vid = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames_und = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames_und.append(cv2.remap(fr, map1, map2, cv2.INTER_LINEAR))
    cap.release()
    print(f"Loaded {len(frames_und)} frames.")

    steep_runs: Dict[str, Dict[str, Any]] = {}
    specs = [
        ("depthart_prefire", "depthart_pre_fire_bg.npz", "DepthART H_bg (pre-fire)"),
        ("dav2_rel_prefire", "dav2_rel_pre_fire_bg.npz", "DAv2-Rel H_bg (pre-fire)"),
        ("dav2_metric_prefire", "dav2_metric_pre_fire_bg.npz", "DAv2-Metric H_bg (pre-fire)"),
        ("moge2_vits_prefire", "moge2_vits_pre_fire_bg.npz", "MoGe-2 ViT-S H_bg (pre-fire)"),
        ("moge2_vitl_prefire", "moge2_vitl_pre_fire_bg.npz", "MoGe-2 ViT-L H_bg (pre-fire)"),
        ("moge2_vitl_clean_stool", "moge2_vitl_blue_stool_fire_pos.npz", "MoGe-2 ViT-L H_bg (clean stool bg)"),
    ]
    for key, npz_name, lbl in specs:
        pr = StaticRoomElevationPrior.load(PRIORS_DIR / npz_name)
        r = run_steep_video(frames_und, fps_vid, pre_fire_bg_und, K9, h_cam, info9, n_cam, R_wc, t_wc, C_w, cov9, pr, P_w_stool_gt, lbl)
        steep_runs[key] = r
        print(f"  {lbl:36s} | steady={r['mae_3d_steady_t14_m']}m | z={r['mean_z_elev_m']}m | Conf95={r['conformal_95_cov_pct']}% | FPS={r['pipeline_fps']} | src={r['sources_breakdown']}")

    # Save JSON (without verbose traces)
    out_steep = {
        "note": "Steep-mount mode (lifting_weights=None) for OOD pitch=44.4 deg IMOU mount, using cached .npz priors.",
        "elapsed_s": round(time.perf_counter() - t0_all, 2),
        "runs": {k: {kk: vv for kk, vv in v.items() if kk != "trace_sample"} for k, v in steep_runs.items()},
    }
    (PHONG1 / "phong1_steep_hbg_video.json").write_text(json.dumps(out_steep, indent=2, ensure_ascii=False), encoding="utf-8")

    # Also get a baseline trace with no_hbg for Chart 1 Panel 2
    base_no_hbg = run_steep_video(frames_und, fps_vid, pre_fire_bg_und, K9, h_cam, info9, n_cam, R_wc, t_wc, C_w, cov9, None, P_w_stool_gt, "Z=0 / Default L3 OOD")

    # ---- POLISHED CHART 1: 3D Models + Steep-Mount H_bg Live Video ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.9), dpi=160)
    ok_3d = [m for m in full_json["part1_3d_models_benchmark"] if m.get("status") == "ok" and "markers" in m]
    names = [m["short_name"] for m in ok_3d]
    x = np.arange(len(names))
    w = 0.25
    m_specs = [
        ("blue_stool_fire_pos", "Ghế xanh (0,30 m)", "#2563eb"),
        ("metal_stool_back", "Ghế sắt sau (0,70 m)", "#16a34a"),
        ("metal_stool_front", "Ghế sắt trước (0,70 m)", "#f59e0b"),
    ]
    for i, (ml, mt, col) in enumerate(m_specs):
        vals = [float(next(r for r in m["markers"] if r["label"] == ml).get("err_3d_loc_m", next(r for r in m["markers"] if r["label"] == ml).get("err_3d_m", 0.0))) for m in ok_3d]
        bars = ax1.bar(x + (i - 1) * w, vals, w, label=mt, color=col, alpha=0.92, edgecolor="white", linewidth=0.4)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=6.1, rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=7.9)
    ax1.set_ylim(0, 1.58)
    ax1.set_ylabel("Sai số định vị 3D (m)", fontsize=9)
    ax1.set_title("1. So sánh 8 mô hình 3D trên 3 mốc ArUco thật (phong1, 0 Oracle)", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=7.8, loc="upper right")
    ax1.grid(axis="y", alpha=0.28)

    # Panel 2: Live 010831.mp4 667 frames steep-mount H_bg comparison
    plot_specs = [
        (base_no_hbg, "#ef4444", "--", 1.8, "Default L3 OOD / Z=0"),
        (steep_runs["depthart_prefire"], "#94a3b8", "-.", 1.4, "DepthART H_bg (pre-fire)"),
        (steep_runs["dav2_rel_prefire"], "#7c3aed", "-", 1.9, "DAv2-Rel H_bg (pre-fire)"),
        (steep_runs["moge2_vits_prefire"], "#0284c7", "-", 1.9, "MoGe-2 ViT-S H_bg (pre-fire)"),
        (steep_runs["moge2_vitl_prefire"], "#f59e0b", ":", 2.0, "MoGe-2 ViT-L H_bg (pre-fire, 0,276m)"),
        (steep_runs["moge2_vitl_clean_stool"], "#16a34a", "-", 2.2, "MoGe-2 ViT-L H_bg (clean stool)"),
    ]
    for run, col, ls, lw, tag in plot_specs:
        tr = run.get("trace_sample", [])
        if not tr:
            continue
        ax2.plot([p["t_s"] for p in tr], [p["err_3d_m"] for p in tr], linestyle=ls, color=col, lw=lw, label=f"{tag} (t≥14s: {run['mae_3d_steady_t14_m']:.3f}m)")
    ax2.axhline(0.0359, color="#0f172a", linestyle=":", lw=1.2, label="Oracle z=0,30m (t≥14s: 0,036m)")
    ax2.axvline(14.0, color="gray", linestyle="--", lw=0.9, alpha=0.7)
    ax2.text(14.15, 0.94, "Mốc cháy ổn định\n(t ≥ 14 s)", fontsize=7.0, color="#475569", va="top")
    ax2.set_xlabel("Thời gian video thật 010831.mp4 (s)", fontsize=9)
    ax2.set_ylabel("Sai số 3D so với ArUco GT ghế xanh (m)", fontsize=9)
    ax2.set_ylim(0, 1.02)
    ax2.set_title("2. Full FireCCTV4LayerPipeline (667 frame, steep H_bg mode)", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=7.0, loc="upper right")
    ax2.grid(alpha=0.28)
    plt.tight_layout()
    fig.savefig(str(PHONG1 / "phong1_full_models_3d_compare.png"))
    plt.close(fig)

    # ---- POLISHED CHART 2: 2D SOTA Horizontal Bars + fast_edge_cpu() Breakdown ----
    fig2, (bx1, bx2) = plt.subplots(1, 2, figsize=(15.2, 5.7), dpi=160, gridspec_kw={"width_ratios": [1.35, 1.0]})
    ok_2d = [r for r in full_json["part3_2d_sota_detectors"] if r.get("status") == "ok"]
    labels_2d = [r["model"] for r in ok_2d]
    y_pos = np.arange(len(ok_2d))
    bh = 0.36
    rec_steady = [100.0 * r["fire_steady_det"] / max(1, r["fire_steady_total"]) for r in ok_2d]
    fpr_idle = [100.0 * r["idle_fp_frames"] / max(1, r["idle_total_frames"]) for r in ok_2d]

    b1 = bx1.barh(y_pos - bh / 2, rec_steady, bh, color="#2563eb", label="Recall lửa ổn định t≥14s (%)")
    b2 = bx1.barh(y_pos + bh / 2, fpr_idle, bh, color="#ef4444", label="Báo giả video nền+người 005907 (%)")
    for i, r in enumerate(ok_2d):
        bx1.text(rec_steady[i] + 1.2, y_pos[i] - bh / 2, f"{r['fire_steady_det']}/{r['fire_steady_total']} ({r['avg_cpu_ms']:.0f}ms)", va="center", fontsize=6.8, color="#1e3a8a", fontweight="bold")
        bx1.text(fpr_idle[i] + 1.2, y_pos[i] + bh / 2, f"FP {r['idle_fp_frames']}/{r['idle_total_frames']}", va="center", fontsize=6.6, color="#991b1b")
    bx1.set_yticks(y_pos)
    bx1.set_yticklabels(labels_2d, fontsize=8.0)
    bx1.invert_yaxis()
    bx1.set_xlim(0, 128)
    bx1.set_xlabel("Tỉ lệ (%)", fontsize=9)
    bx1.set_title("1. Đối chứng 9 mô hình 2D SOTA trên video IMOU thật (phong1)", fontsize=10, fontweight="bold")
    bx1.legend(fontsize=7.6, loc="lower right")
    bx1.grid(axis="x", alpha=0.28)

    fire_ref = full_json["part2_full_pipeline_fire_010831"]["moge2_vitl_hbg"]
    idle_ref = full_json["part2_full_pipeline_idle_005907"]
    v_labels = ["010831.mp4\n(667f, lửa thật)", "005907.mp4\n(1.014f, nền+người)"]
    runs_pair = [fire_ref, idle_ref]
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
        bx2.bar(xp, vals, width=0.46, bottom=bottom, color=tc, label=tl, edgecolor="white", linewidth=0.5)
        for i, v in enumerate(vals):
            if v >= 7.0:
                bx2.text(i, bottom[i] + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")
        bottom += np.array(vals)
    for i, r in enumerate(runs_pair):
        bx2.text(i, 102.0, f"{r['pipeline_fps']:.1f} FPS\n({r['avg_pipe_ms']:.0f} ms/f)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    bx2.set_xticks(xp)
    bx2.set_xticklabels(v_labels, fontsize=8.8)
    bx2.set_ylim(0, 120)
    bx2.set_ylabel("Tỉ lệ frame theo tầng (%)", fontsize=9)
    bx2.set_title("2. Phân bổ tầng fast_edge_cpu() (IMOU 1080p CPU)", fontsize=10, fontweight="bold")
    bx2.legend(fontsize=7.3, loc="lower center", ncol=2, framealpha=0.92)
    bx2.grid(axis="y", alpha=0.28)
    plt.tight_layout()
    fig2.savefig(str(PHONG1 / "phong1_full_models_2d_and_fps.png"))
    plt.close(fig2)
    print(f"DONE in {time.perf_counter() - t0_all:.1f}s")


if __name__ == "__main__":
    main()

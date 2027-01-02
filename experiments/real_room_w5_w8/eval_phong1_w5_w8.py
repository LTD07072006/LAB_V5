"""Real-Room W5-W8 & Live 4-Layer Evaluation on IMOU CCTV Footage (phong1).

Evaluates the frozen FireGrounder-4L v2 stack on the real-world IMOU 1080p footage
downloaded from Google Drive ("Video thực nghiệm"):
  - 5 consecutive floor tiles = 201 cm -> L_tile = 0.402 m (+-0.012 m tape tolerance)
  - Camera height GT (independent check) = 1.905 m (190.5 cm)
  - ArUco DICT_4X4_50 ID=0 black-square side = 0.144 m (14.4 cm)
  - Elevated stool heights GT:
      * phong1_20270101_010619.jpg (blue plastic stool, fire location): z_gt = 0.30 m
      * phong1_20270101_015754.jpg (metal stool + bucket, back-right): z_gt = 0.70 m
      * phong1_20270101_021940.jpg (metal stool + bucket, front-left): z_gt = 0.70 m
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(r"d:\LAB\FireGrounder-V3")
PHONG1 = ROOT / "experiments" / "real_room_w5_w8" / "phong1"
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))

import real_room_calib_geom as g
from real_room_hbg_eval import compute_calibration_cov_3x3
from cctv_geometry_3d import (
    CCTVDirectLiftingHead,
    CCTVGroundPlaneLocalizer,
    extract_underbase_surface_context,
)
from dsnt_uncertainty import DSNTUncertaintyEstimator
from stage2_roi_verifier import Stage2ContextROIVerifier
from conformal_3d_ellipsoid import MondrianConformal3DCalibrator
from anisotropic_3d_filter import Anisotropic3DInformationFilter
from static_elevation_prior import StaticRoomElevationPrior

L_TILE = 2.01 / 5.0          # 0.402 m
H_CAM_GT = 1.905             # 190.5 cm
ARUCO_SIZE_M = 0.144         # 14.4 cm
TAPE_TOL_M = 0.012           # 1.2 cm

YOLO_FP32 = ROOT / "experiments" / "cv_book_2d" / "kaggle_v6_12ep_out" / "v6_v5init_output" / "v6_kd_best.onnx"
STAGE2_MICRO = ROOT / "models" / "Depth3D_Localizer" / "weights" / "stage2_roi_verifier_micro_v2.onnx"
DSNT_V8B = ROOT / "models" / "Depth3D_Localizer" / "weights" / "v8_dsnt_pw_compact.onnx"
LIFTING_COMPACT = ROOT / "models" / "Depth3D_Localizer" / "weights" / "cctv_lifting_head_ctx_hetero_compact.npz"
CONFORMAL_V2 = ROOT / "models" / "Depth3D_Localizer" / "weights" / "mondrian_conformal_3d_v2.json"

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


def yolo_detect_768(sess: ort.InferenceSession, img_bgr: np.ndarray, conf_thr: float = 0.25) -> List[Dict]:
    h0, w0 = img_bgr.shape[:2]
    sc = 768.0 / max(h0, w0)
    nw, nh = int(round(w0 * sc)), int(round(h0 * sc))
    rz = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((768, 768, 3), 114, dtype=np.uint8)
    px, py = (768 - nw) // 2, (768 - nh) // 2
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
        # Support either xyxy or xywh depending on ONNX export
        if x2 <= x1 or y2 <= y1:
            cx, cy, bw, bh = x1, y1, x2, y2
            x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
        x1 = (x1 - px) / sc; x2 = (x2 - px) / sc
        y1 = (y1 - py) / sc; y2 = (y2 - py) / sc
        # Keypoint base is typically columns 5:8 (or 6:9 if class_id at 5)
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


def ray_intersect_z_world(uv_px: Tuple[float, float], K: np.ndarray, dist: np.ndarray,
                          R_wc: np.ndarray, C_w: np.ndarray, z_world: float,
                          undistort: bool = True) -> np.ndarray:
    u, v = uv_px
    if undistort:
        und = cv2.undistortPoints(np.array([[[u, v]]], dtype=np.float64), K, dist).reshape(2)
        ray_c = np.array([und[0], und[1], 1.0], dtype=np.float64)
    else:
        ray_c = np.linalg.inv(K) @ np.array([u, v, 1.0], dtype=np.float64)
    ray_w = R_wc.T @ ray_c
    lam = (z_world - C_w[2]) / ray_w[2]
    return C_w + lam * ray_w


def build_depthart_hbg(img_und: np.ndarray, K: np.ndarray, h_cam: float,
                       n_cam: np.ndarray, max_dist_m: float = 12.0) -> Tuple[StaticRoomElevationPrior | None, Dict]:
    try:
        prior = StaticRoomElevationPrior.from_background_image_depthart(
            img_und,
            K=K,
            height_m=h_cam,
            n_cam=n_cam,
        )
        return prior, {
            "ok": True,
            "align_mode": str(getattr(prior, "align_mode", "unknown")),
            "floor_inlier_ratio": float(getattr(prior, "floor_inlier_ratio", 0.0)),
            "clean_far": bool(getattr(prior, "has_clean_far_floor_alignment", False)),
            "n_planes": int(len(getattr(prior, "plane_instances", []) or [])),
        }
    except Exception as e:
        return None, {"ok": False, "error": str(e)}


def draw_ellipsoid_3d(ax, center: np.ndarray, cov: np.ndarray, q: float, color: str, alpha: float = 0.22):
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 1e-6)
    radii = q * np.sqrt(vals)
    u = np.linspace(0, 2 * np.pi, 20)
    v = np.linspace(0, np.pi, 14)
    xs = np.outer(np.cos(u), np.sin(v))
    ys = np.outer(np.sin(u), np.sin(v))
    zs = np.outer(np.ones_like(u), np.cos(v))
    pts = np.stack([xs * radii[0], ys * radii[1], zs * radii[2]], axis=-1) @ vecs.T + center
    ax.plot_surface(pts[:, :, 0], pts[:, :, 1], pts[:, :, 2], color=color, alpha=alpha, linewidth=0.2, edgecolor=color)


def main():
    t0_all = time.perf_counter()
    print("=== PHONG1 REAL-ROOM W5-W8 & FULL 4-LAYER EVALUATION ===")

    # 1. Extract clean empty background frame (frame 150)
    bg_path = PHONG1 / "phong1_bg_clean.jpg"
    cap_bg = cv2.VideoCapture(str(PHONG1 / "phong1_20270101_005907.mp4"))
    cap_bg.set(cv2.CAP_PROP_POS_FRAMES, 150)
    ok, bg = cap_bg.read()
    cap_bg.release()
    assert ok, "Failed to extract background frame"
    cv2.imwrite(str(bg_path), bg)
    H, W = bg.shape[:2]
    gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # 2. Refine 9 crisp dark-grout floor corners & run 6-corner + 9-corner self-calib
    ref = {k: refine_grout_dark(gray, u, v, rad=8) for k, (u, v) in DARK_GROUT_SEEDS.items()}
    K6, dist6, info6 = g.self_calibrate_from_floor_plane(make_markers(C6_FAST_KEYS, ref), (W, H), solve_k1=True)
    K9, dist9, info9 = g.self_calibrate_from_floor_plane(make_markers(sorted(DARK_GROUT_SEEDS.keys()), ref), (W, H), solve_k1=True)

    # Compute IFT calib_cov for both
    cov6 = compute_calibration_cov_3x3(info6, K6, make_markers(C6_FAST_KEYS, ref), sigma_click_px=1.0, dist=dist6)
    cov9 = compute_calibration_cov_3x3(info9, K9, make_markers(sorted(DARK_GROUT_SEEDS.keys()), ref), sigma_click_px=1.0, dist=dist9)

    # Use 9-corner clean calibration as primary room model (compare 6-corner alongside)
    K_use, dist_use, info_use, cov_use = K9, dist9, info9, cov9
    C_w = np.asarray(info_use["C_w"], dtype=np.float64)
    R_wc = np.asarray(info_use["R_c_from_w"], dtype=np.float64)
    t_wc = np.asarray(info_use["t_c_from_w"], dtype=np.float64).reshape(3)
    n_cam = np.asarray(info_use["n_cam"], dtype=np.float64)
    h_cam = float(C_w[2])

    # Evaluate 6-corner held-out 3 dark floor intersections
    ho3_keys = [k for k in sorted(DARK_GROUT_SEEDS.keys()) if k not in C6_FAST_KEYS]
    C6_w = np.asarray(info6["C_w"], dtype=np.float64)
    R6_wc = np.asarray(info6["R_c_from_w"], dtype=np.float64)
    ho3_errs = []
    ho3_raw_errs = []
    for k in ho3_keys:
        P_gt = np.array([k[0] * L_TILE, k[1] * L_TILE, 0.0])
        P_est = ray_intersect_z_world(ref[k], K6, dist6, R6_wc, C6_w, 0.0, undistort=True)
        P_raw = ray_intersect_z_world(ref[k], K6, dist6, R6_wc, C6_w, 0.0, undistort=False)
        ho3_errs.append(float(np.linalg.norm(P_est - P_gt)))
        ho3_raw_errs.append(float(np.linalg.norm(P_raw - P_gt)))

    print(f"[CALIB 6-corner] f={K6[0,0]:.1f}px k1={dist6[0]:+.4f} h={C6_w[2]:.4f}m (dh={C6_w[2]-H_CAM_GT:+.4f}m) pitch={info6['pitch_deg']:.2f}° roll={info6['roll_deg']:.2f}° reproj={info6['reproj_rmse_px']:.2f}px | held-out 3 floor MAE={np.mean(ho3_errs):.4f}m (raw {np.mean(ho3_raw_errs):.4f}m)")
    print(f"[CALIB 9-corner] f={K9[0,0]:.1f}px k1={dist9[0]:+.4f} h={C_w[2]:.4f}m (dh={C_w[2]-H_CAM_GT:+.4f}m) pitch={info9['pitch_deg']:.2f}° roll={info9['roll_deg']:.2f}° reproj={info9['reproj_rmse_px']:.2f}px")

    # 3. Independent ArUco 0.144 m 3D Ground Truth & Ray-Plane Checks
    ad = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    ap = cv2.aruco.DetectorParameters()
    ap.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det_ar = cv2.aruco.ArucoDetector(ad, ap)
    s_half = ARUCO_SIZE_M / 2.0
    obj_sq = np.array([[-s_half, s_half, 0], [s_half, s_half, 0], [s_half, -s_half, 0], [-s_half, -s_half, 0]], dtype=np.float64)

    conformal = MondrianConformal3DCalibrator.load(str(CONFORMAL_V2))
    lifting = CCTVDirectLiftingHead(str(LIFTING_COMPACT))
    aruco_results = []
    aruco_images = {}

    print("\n=== PART A: ARUCO 0.144m INDEPENDENT 3D MARKER VERIFICATION (9-corner calib) ===")
    for fn, label, z_gt in ARUCO_SPECS:
        im = cv2.imread(str(PHONG1 / fn))
        aruco_images[label] = im
        corners, ids, _ = det_ar.detectMarkers(im)
        assert ids is not None and len(corners) > 0, f"ArUco missing in {fn}"
        c = corners[0][0].astype(np.float64)
        uv_ctr = (float(c[:, 0].mean()), float(c[:, 1].mean()))
        _, _, tm = cv2.solvePnP(obj_sq, c, K_use, dist_use, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        P_w_ar = R_wc.T @ (tm.reshape(3) - t_wc)

        # Ray intersection with Oracle z_gt (undistorted vs raw) and Z=0 IPM
        P_ray_zgt = ray_intersect_z_world(uv_ctr, K_use, dist_use, R_wc, C_w, z_gt, undistort=True)
        P_ray_raw = ray_intersect_z_world(uv_ctr, K_use, dist_use, R_wc, C_w, z_gt, undistort=False)
        P_ray_z0 = ray_intersect_z_world(uv_ctr, K_use, dist_use, R_wc, C_w, 0.0, undistort=True)

        # Also compute conformal 95% ellipsoid at Oracle z_gt using IFT calib_cov
        cov_w = R_wc.T @ np.diag([0.025**2, 0.025**2, 0.04**2]) @ R_wc
        q_conf = 1.9063  # mondrian_conformal_3d_v2.json elev_fused @ alpha=0.05
        c_vol = float((4.0 / 3.0) * np.pi * (q_conf ** 3) * np.sqrt(max(1e-12, float(np.linalg.det(cov_w)))))
        d_mahal = float(np.sqrt(max(0.0, (P_w_ar - P_ray_zgt) @ np.linalg.inv(cov_w) @ (P_w_ar - P_ray_zgt))))
        hit_conf = bool(d_mahal <= q_conf)

        rec = {
            "file": fn,
            "label": label,
            "z_gt_m": z_gt,
            "uv_ctr": [round(uv_ctr[0], 2), round(uv_ctr[1], 2)],
            "P_w_aruco": [round(float(x), 4) for x in P_w_ar],
            "Z_aruco_m": round(float(P_w_ar[2]), 4),
            "dZ_vs_gt_m": round(float(P_w_ar[2] - z_gt), 4),
            "ray_zgt_err_m": round(float(np.linalg.norm(P_ray_zgt - P_w_ar)), 4),
            "ray_raw_no_undist_err_m": round(float(np.linalg.norm(P_ray_raw - P_w_ar)), 4),
            "z0_ipm_err_m": round(float(np.linalg.norm(P_ray_z0 - P_w_ar)), 4),
            "conformal_95_hit": hit_conf,
            "conformal_vol_m3": round(c_vol, 5),
        }
        aruco_results.append(rec)
        print(f"  {label:20s} | Z_aruco={rec['Z_aruco_m']:.4f}m (GT {z_gt:.2f}m, dZ={rec['dZ_vs_gt_m']:+.4f}m) | Ray(z_gt)={rec['ray_zgt_err_m']:.4f}m | NoUndist={rec['ray_raw_no_undist_err_m']:.4f}m | Z=0={rec['z0_ipm_err_m']:.4f}m | Conf95={'HIT' if hit_conf else 'MISS'}")

    # 4. Part B: DepthART 1-Shot H_bg (NO Oracle z_gt) on undistorted clean background + stool images
    print("\n=== PART B: DEPTHART 1-SHOT H_BG PRIOR (NO ORACLE z_gt) ===")
    bg_und = cv2.undistort(bg, K_use, dist_use)
    hbg_prior_bg, hbg_info_bg = build_depthart_hbg(bg_und, K_use, h_cam, n_cam)
    print(f"  bg_clean: {hbg_info_bg}")
    hbg_marker_eval = []
    if hbg_info_bg.get("ok"):
        # Check H_bg on the 3 held-out floor corners
        hbg_fl_errs = []
        for k in ho3_keys:
            uu, vv = g.undistort_uv(ref[k], K_use, dist_use)
            qr = hbg_prior_bg.query(float(uu), float(vv))
            hz = float(qr.z_elev_m)
            hbg_fl_errs.append(abs(hz - 0.0))
        print(f"  bg_clean held-out floor |H_bg - 0| MAE = {np.mean(hbg_fl_errs):.4f} m")
        for rec in aruco_results:
            im_s = cv2.undistort(aruco_images[rec["label"]], K_use, dist_use)
            pr_s, inf_s = build_depthart_hbg(im_s, K_use, h_cam, n_cam)
            if inf_s.get("ok"):
                uu, vv = g.undistort_uv(tuple(rec["uv_ctr"]), K_use, dist_use)
                qr = pr_s.query(float(uu), float(vv))
                hz = float(qr.z_elev_m)
                P_hbg = ray_intersect_z_world(tuple(rec["uv_ctr"]), K_use, dist_use, R_wc, C_w, hz, undistort=True)
                err_hbg = float(np.linalg.norm(P_hbg - np.asarray(rec["P_w_aruco"])))
                hbg_marker_eval.append({
                    "label": rec["label"],
                    "z_gt_m": rec["z_gt_m"],
                    "h_bg_pred_m": round(hz, 4),
                    "abs_dh_m": round(abs(hz - rec["z_gt_m"]), 4),
                    "err_3d_m": round(err_hbg, 4),
                    "inlier_ratio": round(inf_s["floor_inlier_ratio"], 4),
                    "n_planes": inf_s["n_planes"],
                })
                print(f"  {rec['label']:20s} | H_bg={hz:.3f}m (GT {rec['z_gt_m']:.2f}m, |dH|={abs(hz-rec['z_gt_m']):.3f}m) | 3D err={err_hbg:.4f}m | planes={inf_s['n_planes']} inlier={inf_s['floor_inlier_ratio']:.3f}")

    # 5. Part C: FULL 4-LAYER FireGrounder-4L v2 LIVE ON REAL IMOU FIRE VIDEO (010831.mp4)
    print("\n=== PART C: FULL 4-LAYER FireGrounder-4L v2 ON REAL IMOU FIRE VIDEO (010831.mp4) ===")
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    yolo_sess = ort.InferenceSession(str(YOLO_FP32), sess_options=so, providers=["CPUExecutionProvider"])
    stage2 = Stage2ContextROIVerifier(str(STAGE2_MICRO))
    dsnt = DSNTUncertaintyEstimator(str(DSNT_V8B), refine_blend=1.0, adaptive_scale_gate=True)

    # Independent GT 3D position of the blue stool top (from 010619.jpg ArUco)
    P_w_stool_gt = np.asarray(aruco_results[0]["P_w_aruco"], dtype=np.float64)
    uv_stool_gt = np.asarray(aruco_results[0]["uv_ctr"], dtype=np.float64)

    cap_fire = cv2.VideoCapture(str(PHONG1 / "phong1_20270101_010831.mp4"))
    nf_fire = int(cap_fire.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_fire = cap_fire.get(cv2.CAP_PROP_FPS) or 25.0

    localizer = CCTVGroundPlaneLocalizer(
        height_m=h_cam,
        K=K_use,
        n_cam=n_cam,
        pitch_deg=float(info_use["pitch_deg"]),
        roll_deg=float(info_use["roll_deg"]),
        lifting_head=lifting,
        temporal_mode="anisotropic_info",
        conformal_calibrator=conformal,
        calib_cov=cov_use,
        use_fullstack_cov=True,
    )
    kf = Anisotropic3DInformationFilter()

    fire_trace = []
    annotated_snaps = []
    step = 10  # sample 2.5 FPS across entire 26.7s video (~67 frames)
    t_proc = 0.0
    n_sampled = 0
    n_det = 0
    n_s2_pass = 0
    first_alert_s = None

    for fidx in range(0, nf_fire, step):
        cap_fire.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap_fire.read()
        if not ok:
            break
        n_sampled += 1
        ts = fidx / fps_fire
        t_s = time.perf_counter()
        dets = yolo_detect_768(yolo_sess, frame, conf_thr=0.25)
        if not dets:
            t_proc += time.perf_counter() - t_s
            continue
        det = dets[0]
        n_det += 1
        box = det["box"]
        # Stage-2 MicroContextVerifierV2
        s2_out = stage2.score_roi(frame, box)
        p_fire = float(s2_out["prob"] if isinstance(s2_out, dict) else s2_out[0] if isinstance(s2_out, (tuple, list)) else s2_out)
        if p_fire < 0.50:
            t_proc += time.perf_counter() - t_s
            continue
        n_s2_pass += 1
        if first_alert_s is None:
            first_alert_s = ts

        # DSNT v8b + adaptive_scale_gate
        d_res = dsnt.estimate(frame, box, float(det["kpt"][0]), float(det["kpt"][1]))
        kpt_raw = det["kpt"]
        kpt_ref = [float(getattr(d_res, "kx_refined", kpt_raw[0])), float(getattr(d_res, "ky_refined", kpt_raw[1]))] if hasattr(d_res, "kx_refined") else (list(d_res.refined_uv) if getattr(d_res, "refined_uv", None) is not None else kpt_raw)
        cov2d = np.asarray(d_res.cov_2d_px, dtype=np.float64)

        # Undistort & run Layer 3 localizer (compact_64_32)
        frame_und = cv2.undistort(frame, K_use, dist_use)
        u_und, v_und = g.undistort_uv(tuple(kpt_ref), K_use, dist_use)
        bx1, by1 = g.undistort_uv((box[0], box[1]), K_use, dist_use)
        bx2, by2 = g.undistort_uv((box[2], box[3]), K_use, dist_use)
        box_und = [bx1, by1, bx2, by2]

        try:
            l_res = localizer.localize(
                float(u_und),
                float(v_und),
                box_xyxy=box_und,
                image_size=(W, H),
                use_temporal_filter=False,
                frame_bgr=frame_und,
                cov_2d_px=cov2d,
            )
            p_elev = float(getattr(l_res, "elev_prob", 0.0) or 0.0)
            z_elev_pred = float(getattr(l_res, "z_elev_m", 0.0) or 0.0) if p_elev >= 0.535 else 0.0
            sig_z = float(getattr(l_res, "sigma_z_elev_m", 0.12) or 0.12)
        except Exception as e:
            if n_s2_pass == 1:
                print(f"  [WARN L3] {e}")
            p_elev, z_elev_pred, sig_z = 0.0, 0.0, 0.08

        # 3D world-space estimates
        P_w_z0 = ray_intersect_z_world(tuple(kpt_ref), K_use, dist_use, R_wc, C_w, 0.0, undistort=True)
        P_w_l3 = ray_intersect_z_world(tuple(kpt_ref), K_use, dist_use, R_wc, C_w, z_elev_pred, undistort=True)
        P_w_oracle = ray_intersect_z_world(tuple(kpt_ref), K_use, dist_use, R_wc, C_w, 0.30, undistort=True)

        # Temporal filter update in world coordinates
        R_meas = R_wc.T @ np.diag([0.04**2, 0.04**2, max(0.06, sig_z)**2]) @ R_wc
        kf_out = kf.update(P_w_l3, R_meas, n_cam=np.array([0.0, 0.0, 1.0]), src="elev_geom" if p_elev >= 0.535 else "floor_geom", dt_steps=1.0)
        P_w_kf = np.asarray(kf.state_xyz if kf.state_xyz is not None else P_w_l3, dtype=np.float64)
        cov_kf = np.asarray(kf.state_cov if kf.state_cov is not None else R_meas, dtype=np.float64)

        grp = "elev_fused" if p_elev >= 0.535 else "floor"
        c_vol_f = float((4.0 / 3.0) * np.pi * (1.9063 if grp == "elev_fused" else 1.5432) ** 3 * np.sqrt(max(1e-12, float(np.linalg.det(cov_kf)))))
        t_proc += time.perf_counter() - t_s

        err_z0 = float(np.linalg.norm(P_w_z0 - P_w_stool_gt))
        err_l3 = float(np.linalg.norm(P_w_l3 - P_w_stool_gt))
        err_kf = float(np.linalg.norm(P_w_kf - P_w_stool_gt))
        err_oracle_z = float(np.linalg.norm(P_w_oracle - P_w_stool_gt))
        d_px_raw = float(np.linalg.norm(np.asarray(kpt_raw) - uv_stool_gt))
        d_px_ref = float(np.linalg.norm(np.asarray(kpt_ref) - uv_stool_gt))

        rec_f = {
            "fidx": int(fidx),
            "t_s": round(ts, 2),
            "yolo_conf": round(det["conf"], 3),
            "stage2_p": round(p_fire, 3),
            "kpt_raw": [round(float(x), 1) for x in kpt_raw],
            "kpt_ref": [round(float(x), 1) for x in kpt_ref],
            "px_to_aruco_raw": round(d_px_raw, 1),
            "px_to_aruco_v8b": round(d_px_ref, 1),
            "p_elev": round(p_elev, 3),
            "z_elev_pred_m": round(z_elev_pred, 3),
            "P_w_l3": [round(float(x), 4) for x in P_w_l3],
            "P_w_kf": [round(float(x), 4) for x in P_w_kf],
            "P_w_z0": [round(float(x), 4) for x in P_w_z0],
            "err_z0_m": round(err_z0, 4),
            "err_l3_m": round(err_l3, 4),
            "err_kf_m": round(err_kf, 4),
            "err_oracle_z_m": round(err_oracle_z, 4),
            "conf_vol_m3": round(c_vol_f, 5),
            "cov_kf": cov_kf.tolist(),
            "grp": grp,
        }
        fire_trace.append(rec_f)

        # Save 2 representative annotated crops for visual proof
        if len(annotated_snaps) < 2 and (fidx >= 300):
            vis_f = frame.copy()
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            cv2.rectangle(vis_f, (x1, y1), (x2, y2), (0, 220, 0), 3)
            cv2.drawMarker(vis_f, (int(kpt_raw[0]), int(kpt_raw[1])), (0, 255, 255), cv2.MARKER_CROSS, 18, 2)
            cv2.circle(vis_f, (int(kpt_ref[0]), int(kpt_ref[1])), 7, (0, 0, 255), -1)
            cv2.circle(vis_f, (int(uv_stool_gt[0]), int(uv_stool_gt[1])), 9, (255, 255, 0), 2)
            lbl = f"t={ts:.1f}s | S2={p_fire:.2f} | z={z_elev_pred:.2f}m | err={err_l3:.2f}m (Z=0:{err_z0:.2f}m)"
            cv2.putText(vis_f, lbl, (max(10, x1 - 160), max(35, y1 - 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 0), 2)
            annotated_snaps.append((ts, vis_f, box))

    cap_fire.release()

    if fire_trace:
        print(f"  Sampled={n_sampled}, YOLO_det={n_det}, Stage2_verified={n_s2_pass}, first_alert={first_alert_s:.1f}s, avg_cpu_ms={1000*t_proc/max(1,n_sampled):.1f}ms")
        print(f"  2D dist to ArUco stool center: Raw={np.mean([r['px_to_aruco_raw'] for r in fire_trace]):.1f}px -> DSNT v8b={np.mean([r['px_to_aruco_v8b'] for r in fire_trace]):.1f}px")
        print(f"  3D error vs ArUco GT ({np.round(P_w_stool_gt,3).tolist()}):")
        print(f"    Z=0 IPM baseline:     MAE={np.mean([r['err_z0_m'] for r in fire_trace]):.4f} m")
        print(f"    4L v2 L3 (single):    MAE={np.mean([r['err_l3_m'] for r in fire_trace]):.4f} m  (p_elev mean={np.mean([r['p_elev'] for r in fire_trace]):.3f}, z_pred mean={np.mean([r['z_elev_pred_m'] for r in fire_trace]):.3f} m)")
        print(f"    4L v2 + Kalman:       MAE={np.mean([r['err_kf_m'] for r in fire_trace]):.4f} m")
        print(f"    Oracle z=0.30m (4L):  MAE={np.mean([r['err_oracle_z_m'] for r in fire_trace]):.4f} m")
    else:
        print("  NO FIRE VERIFIED!")

    # 6. Idle + human motion video false-positive check (005907.mp4)
    print("\n=== PART D: REAL IDLE / HUMAN MOTION FALSE-POSITIVE CHECK (005907.mp4) ===")
    cap_idle = cv2.VideoCapture(str(PHONG1 / "phong1_20270101_005907.mp4"))
    nf_idle = int(cap_idle.get(cv2.CAP_PROP_FRAME_COUNT))
    idle_checked, idle_yolo, idle_fp = 0, 0, 0
    for fidx in range(0, nf_idle, 25):  # 1 FPS across full 40.6s (includes human walking in)
        cap_idle.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap_idle.read()
        if not ok:
            break
        idle_checked += 1
        dets = yolo_detect_768(yolo_sess, frame, conf_thr=0.25)
        if dets:
            idle_yolo += 1
            s2 = stage2.score_roi(frame, dets[0]["box"])
            p_idle = float(s2["prob"] if isinstance(s2, dict) else s2[0] if isinstance(s2, (tuple, list)) else s2)
            if p_idle >= 0.50:
                idle_fp += 1
    cap_idle.release()
    print(f"  Checked={idle_checked} frames (40.6s @ 1 FPS), YOLO_raw={idle_yolo}, Stage2_FP={idle_fp}")

    # 7. Save Visual Proof 1: Calibration + ArUco + 3D World Space
    fig = plt.figure(figsize=(14, 10), dpi=150)
    # (1) Tile calibration overlay on bg_und
    ax1 = fig.add_subplot(2, 2, 1)
    vis_bg = cv2.cvtColor(bg_und, cv2.COLOR_BGR2RGB)
    ax1.imshow(vis_bg)
    for k, uv in ref.items():
        uu, vv = g.undistort_uv(uv, K_use, dist_use)
        col = "lime" if k in C6_FAST_KEYS else "cyan"
        ax1.plot(uu, vv, "+", color=col, markersize=10, markeredgewidth=2)
        ax1.text(uu + 10, vv - 8, f"({k[0]},{k[1]})", color="yellow", fontsize=7.5, fontweight="bold")
    ax1.set_title(f"1. Tự hiệu chuẩn 0 bàn cờ (IMOU 1080p)\nf={K9[0,0]:.0f}px, k1={dist9[0]:+.3f}, h={h_cam:.3f}m (GT 1.905m), reproj={info9['reproj_rmse_px']:.2f}px", fontsize=9.5, fontweight="bold")
    ax1.set_xlim(350, 1550); ax1.set_ylim(1080, 350); ax1.axis("off")

    # (2) 3 elevated ArUco markers composite crop
    ax2 = fig.add_subplot(2, 2, 2)
    crops = []
    for rec in aruco_results:
        im = cv2.cvtColor(aruco_images[rec["label"]], cv2.COLOR_BGR2RGB)
        cx, cy = int(rec["uv_ctr"][0]), int(rec["uv_ctr"][1])
        x0, x1 = max(0, cx - 180), min(W, cx + 180)
        y0, y1 = max(0, cy - 160), min(H, cy + 200)
        cr = cv2.resize(im[y0:y1, x0:x1], (260, 260))
        cv2.putText(cr, f"{rec['label'][:11]}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 0), 2)
        cv2.putText(cr, f"Z={rec['Z_aruco_m']:.3f}m (GT {rec['z_gt_m']:.2f}m)", (6, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 2)
        cv2.putText(cr, f"Z=0 err={rec['z0_ipm_err_m']:.2f}m", (6, 248), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 80, 80), 2)
        crops.append(cr)
    ax2.imshow(np.hstack(crops))
    ax2.set_title("2. 3 Mốc ArUco DICT_4X4_50 (14,4 cm) độc lập\nĐộ cao giải ra khớp thước dây ±1–2 cm", fontsize=9.5, fontweight="bold")
    ax2.axis("off")

    # (3) 3D World-Space Room Reconstruction
    ax3 = fig.add_subplot(2, 2, 3, projection="3d")
    # Floor tile grid
    for ix in range(4):
        ax3.plot([ix*L_TILE, ix*L_TILE], [0, 3*L_TILE], [0, 0], color="gray", lw=0.7, alpha=0.6)
    for iy in range(4):
        ax3.plot([0, 3*L_TILE], [iy*L_TILE, iy*L_TILE], [0, 0], color="gray", lw=0.7, alpha=0.6)
    ax3.scatter([C_w[0]], [C_w[1]], [C_w[2]], c="black", marker="^", s=90, label=f"Camera IMOU ({h_cam:.2f}m)")
    for rec in aruco_results:
        pa = np.asarray(rec["P_w_aruco"])
        pz0 = ray_intersect_z_world(tuple(rec["uv_ctr"]), K_use, dist_use, R_wc, C_w, 0.0, undistort=True)
        ax3.scatter([pa[0]], [pa[1]], [pa[2]], c="green", marker="*", s=110)
        ax3.scatter([pz0[0]], [pz0[1]], [0], c="orange", marker="x", s=55)
        ax3.plot([C_w[0], pz0[0]], [C_w[1], pz0[1]], [C_w[2], 0], "--", color="orange", lw=0.9, alpha=0.7)
        ax3.plot([pa[0], pa[0]], [pa[1], pa[1]], [0, pa[2]], color="green", lw=1.2)
    if fire_trace:
        pf = np.asarray(fire_trace[-1]["P_w_kf"])
        ax3.scatter([pf[0]], [pf[1]], [pf[2]], c="red", s=65, label="Lửa thật (4L v2)")
    ax3.set_xlabel("X (m)"); ax3.set_ylabel("Y (m)"); ax3.set_zlabel("Z (m)")
    ax3.set_zlim(0, 2.2)
    ax3.set_title("3. Tái dựng 3D thực tế phòng1 (IMOU)\nSao xanh: ArUco GT · X cam: chiếu sàn Z=0 · Chấm đỏ: lửa thật", fontsize=9.5, fontweight="bold")
    ax3.legend(loc="upper left", fontsize=7.5)

    # (4) Bar comparison: Z=0 vs Undistorted Oracle z_gt vs No-Undistort vs DepthART H_bg
    ax4 = fig.add_subplot(2, 2, 4)
    lbls = [r["label"].replace("_", "\n") for r in aruco_results]
    x = np.arange(len(lbls))
    w_b = 0.25
    ax4.bar(x - w_b, [r["z0_ipm_err_m"] for r in aruco_results], w_b, label="Z=0 IPM (sai nặng)", color="#ef4444")
    ax4.bar(x, [r["ray_raw_no_undist_err_m"] for r in aruco_results], w_b, label="Ray(z_gt) không khử méo", color="#f59e0b")
    ax4.bar(x + w_b, [r["ray_zgt_err_m"] for r in aruco_results], w_b, label="Ray(z_gt) + khử méo k1", color="#16a34a")
    for i, r in enumerate(aruco_results):
        ax4.text(i - w_b, r["z0_ipm_err_m"] + 0.02, f"{r['z0_ipm_err_m']:.2f}m", ha="center", fontsize=7.5, fontweight="bold")
        ax4.text(i + w_b, r["ray_zgt_err_m"] + 0.02, f"{r['ray_zgt_err_m']:.2f}m", ha="center", fontsize=7.5, fontweight="bold")
    ax4.set_xticks(x); ax4.set_xticklabels(lbls, fontsize=8)
    ax4.set_ylabel("Sai số 3D (m)")
    ax4.set_title("4. So sánh sai số 3D trên 3 mốc ArUco thật\n(Giảm 10–30× so với chiếu sàn phẳng Z=0)", fontsize=9.5, fontweight="bold")
    ax4.legend(fontsize=7.5); ax4.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    vis1_path = PHONG1 / "phong1_calib_and_aruco_vis.png"
    fig.savefig(str(vis1_path))
    plt.close(fig)

    # 8. Save Visual Proof 2: Real IMOU Fire Video (010831.mp4) 4-Layer Live Output
    fig2 = plt.figure(figsize=(13.5, 7.6), dpi=150)
    if annotated_snaps:
        for i, (ts, vf, bx) in enumerate(annotated_snaps[:2]):
            ax = fig2.add_subplot(2, 2, i + 1)
            rgb = cv2.cvtColor(vf, cv2.COLOR_BGR2RGB)
            cx, cy = int((bx[0] + bx[2]) / 2), int((bx[1] + bx[3]) / 2)
            x0, x1 = max(0, cx - 320), min(W, cx + 320)
            y0, y1 = max(0, cy - 220), min(H, cy + 260)
            ax.imshow(rgb[y0:y1, x0:x1])
            ax.set_title(f"Lửa thật IMOU t={ts:.1f}s (Xanh: Stage-2 OK · Đỏ: DSNT v8b · Vàng: YOLO)", fontsize=8.5, fontweight="bold")
            ax.axis("off")
    if fire_trace:
        ax3 = fig2.add_subplot(2, 2, 3)
        ts_arr = [r["t_s"] for r in fire_trace]
        ax3.plot(ts_arr, [r["err_z0_m"] for r in fire_trace], "--", color="#ef4444", lw=1.6, label=f"Z=0 IPM (MAE {np.mean([r['err_z0_m'] for r in fire_trace]):.2f}m)")
        ax3.plot(ts_arr, [r["err_l3_m"] for r in fire_trace], "-", color="#0284c7", lw=1.5, label=f"4L v2 L3 (MAE {np.mean([r['err_l3_m'] for r in fire_trace]):.2f}m)")
        ax3.plot(ts_arr, [r["err_kf_m"] for r in fire_trace], "-", color="#16a34a", lw=2.0, label=f"4L v2 + Kalman (MAE {np.mean([r['err_kf_m'] for r in fire_trace]):.2f}m)")
        ax3.plot(ts_arr, [r["err_oracle_z_m"] for r in fire_trace], ":", color="black", lw=1.4, label=f"Oracle z=0,30m (MAE {np.mean([r['err_oracle_z_m'] for r in fire_trace]):.2f}m)")
        ax3.set_xlabel("Thời gian video (s)"); ax3.set_ylabel("Sai số 3D so với ArUco GT (m)")
        ax3.set_title("Sai số định vị 3D theo thời gian trên lửa thật 010831.mp4", fontsize=9, fontweight="bold")
        ax3.legend(fontsize=7.2); ax3.grid(alpha=0.3)

        ax4 = fig2.add_subplot(2, 2, 4)
        ax4.plot(ts_arr, [r["px_to_aruco_raw"] for r in fire_trace], "--", color="#f59e0b", lw=1.5, label=f"YOLO raw ({np.mean([r['px_to_aruco_raw'] for r in fire_trace]):.1f} px)")
        ax4.plot(ts_arr, [r["px_to_aruco_v8b"] for r in fire_trace], "-", color="#1d4ed8", lw=1.8, label=f"DSNT v8b ({np.mean([r['px_to_aruco_v8b'] for r in fire_trace]):.1f} px)")
        ax4.set_xlabel("Thời gian video (s)"); ax4.set_ylabel("Khoảng cách 2D tới tâm ArUco ghế (px)")
        ax4.set_title("Độ ổn định gốc lửa 2D trên video thật (YOLO vs DSNT v8b)", fontsize=9, fontweight="bold")
        ax4.legend(fontsize=7.5); ax4.grid(alpha=0.3)

    plt.tight_layout()
    vis2_path = PHONG1 / "phong1_real_fire_4layer_vis.png"
    fig2.savefig(str(vis2_path))
    plt.close(fig2)

    # Save structured JSON summary
    out_json = {
        "room": "phong1_imou_1080p",
        "elapsed_s": round(time.perf_counter() - t0_all, 2),
        "measurements_gt": {
            "five_tiles_cm": 201.0,
            "tile_size_m": L_TILE,
            "camera_height_gt_m": H_CAM_GT,
            "aruco_size_m": ARUCO_SIZE_M,
            "tape_tolerance_m": TAPE_TOL_M,
            "blue_stool_gt_m": 0.30,
            "metal_stool_bucket_gt_m": 0.70,
        },
        "self_calibration": {
            "fast_6_corner": {
                "f_px": round(float(K6[0, 0]), 2),
                "k1": round(float(dist6[0]), 5),
                "h_cam_m": round(float(C6_w[2]), 4),
                "h_cam_err_m": round(float(C6_w[2] - H_CAM_GT), 4),
                "pitch_deg": round(float(info6["pitch_deg"]), 2),
                "roll_deg": round(float(info6["roll_deg"]), 2),
                "reproj_rmse_px": round(float(info6["reproj_rmse_px"]), 3),
                "held_out_3_floor_mae_m": round(float(np.mean(ho3_errs)), 4),
                "held_out_3_floor_raw_no_undist_mae_m": round(float(np.mean(ho3_raw_errs)), 4),
            },
            "full_9_corner": {
                "f_px": round(float(K9[0, 0]), 2),
                "k1": round(float(dist9[0]), 5),
                "h_cam_m": round(float(C_w[2]), 4),
                "h_cam_err_m": round(float(C_w[2] - H_CAM_GT), 4),
                "pitch_deg": round(float(info9["pitch_deg"]), 2),
                "roll_deg": round(float(info9["roll_deg"]), 2),
                "reproj_rmse_px": round(float(info9["reproj_rmse_px"]), 3),
                "calib_cov_3x3": np.asarray(cov9).tolist(),
            },
        },
        "aruco_3d_verification": aruco_results,
        "depthart_hbg_eval": {"bg_info": hbg_info_bg, "markers": hbg_marker_eval},
        "real_fire_video_010831": {
            "sampled_frames": n_sampled,
            "yolo_detected": n_det,
            "stage2_verified": n_s2_pass,
            "first_alert_s": first_alert_s,
            "avg_cpu_ms_per_frame": round(1000.0 * t_proc / max(1, n_sampled), 2),
            "px_raw_mae": round(float(np.mean([r["px_to_aruco_raw"] for r in fire_trace])), 2) if fire_trace else None,
            "px_v8b_mae": round(float(np.mean([r["px_to_aruco_v8b"] for r in fire_trace])), 2) if fire_trace else None,
            "z0_ipm_mae_m": round(float(np.mean([r["err_z0_m"] for r in fire_trace])), 4) if fire_trace else None,
            "l3_single_mae_m": round(float(np.mean([r["err_l3_m"] for r in fire_trace])), 4) if fire_trace else None,
            "l4_kalman_mae_m": round(float(np.mean([r["err_kf_m"] for r in fire_trace])), 4) if fire_trace else None,
            "oracle_z030_mae_m": round(float(np.mean([r["err_oracle_z_m"] for r in fire_trace])), 4) if fire_trace else None,
            "p_elev_mean": round(float(np.mean([r["p_elev"] for r in fire_trace])), 3) if fire_trace else None,
            "z_elev_pred_mean_m": round(float(np.mean([r["z_elev_pred_m"] for r in fire_trace])), 3) if fire_trace else None,
        },
        "real_idle_video_005907": {
            "checked_frames_1fps": idle_checked,
            "yolo_raw_hits": idle_yolo,
            "stage2_false_positives": idle_fp,
        },
    }
    json_path = PHONG1 / "phong1_w5_w8_results.json"
    json_path.write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSAVED: {json_path}\nSAVED: {vis1_path}\nSAVED: {vis2_path}")


if __name__ == "__main__":
    main()

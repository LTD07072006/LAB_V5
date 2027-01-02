"""
Exact 8-Scene Real-World Benchmark for Old Code (git commit f250287).
Works strictly inside experiments/q4_phong1_full_comparison/.
Imports f250287 modules from _old_f250287_src/models/Depth3D_Localizer/ (verified by assert).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# 1. Force-load ONLY the archived f250287 Depth3D_Localizer modules
# ---------------------------------------------------------------------------
REPO_ROOT = Path(r"d:\LAB\FireGrounder-V3")
OUT_DIR = REPO_ROOT / "experiments" / "q4_phong1_full_comparison"
OLD_SRC_DIR = OUT_DIR / "_old_f250287_src" / "models" / "Depth3D_Localizer"
assert OLD_SRC_DIR.is_dir(), f"Missing extracted f250287 source at {OLD_SRC_DIR}"
sys.path.insert(0, str(OLD_SRC_DIR))

import cv2
import numpy as np

import cctv_geometry_3d as cg
import cctv_4layer_pipeline as p4
import conformal_3d_ellipsoid as ce
import depth_model as dm
import dsnt_uncertainty as dsnt_mod
import stage2_roi_verifier as s2_mod
import static_elevation_prior as sep
import temporal_layer4 as tl4

# Strict provenance check: ensure NOT a single module came from current repo Q4 code
for _mod in (cg, p4, ce, dm, dsnt_mod, s2_mod, sep, tl4):
    _p = Path(_mod.__file__).resolve()
    assert str(OLD_SRC_DIR.resolve()) in str(_p), (
        f"PROVENANCE ERROR: {_mod.__name__} loaded from {_p}, expected inside {OLD_SRC_DIR}"
    )

print(f"[OK] Verified all f250287 modules loaded from: {OLD_SRC_DIR}")

# ---------------------------------------------------------------------------
# 2. Paths & Weights
# ---------------------------------------------------------------------------
DATASET_DIR = REPO_ROOT / "experiments" / "real_room_w5_w8" / "phong1_full"
VIDEO_DIR = DATASET_DIR / "01_8_canh_lua_va_clip_am"
MANIFEST_PATH = DATASET_DIR / "03_ground_truth_va_thong_so_calib" / "ground_truth_manifest.json"
INTRINSICS_PATH = DATASET_DIR / "03_ground_truth_va_thong_so_calib" / "intrinsics.json"

OLD_WEIGHTS_DIR = OLD_SRC_DIR / "weights"
LIFTING_COMPACT_PATH = OLD_WEIGHTS_DIR / "cctv_lifting_head_ctx_hetero_compact.npz"
STAGE2_MICRO_PATH = OLD_WEIGHTS_DIR / "stage2_roi_verifier_micro_v2.onnx"
DSNT_V8B_PATH = OLD_WEIGHTS_DIR / "v8_dsnt_pw_compact.onnx"
CONFORMAL_V2_PATH = OLD_WEIGHTS_DIR / "mondrian_conformal_3d_v2.json"

ONNX_DIR = REPO_ROOT / "experiments" / "cv_book_2d" / "output" / "mixed_int8_models"
YOLO_768_ONNX = ONNX_DIR / "v6_soup_a50_M3_StemAndHeadFP32.onnx"
YOLO_384_ONNX = ONNX_DIR / "v6_soup_a50_384_M3_StemAndHeadFP32.onnx"

for _req in (
    MANIFEST_PATH,
    INTRINSICS_PATH,
    LIFTING_COMPACT_PATH,
    STAGE2_MICRO_PATH,
    DSNT_V8B_PATH,
    CONFORMAL_V2_PATH,
    YOLO_768_ONNX,
    YOLO_384_ONNX,
):
    assert _req.exists(), f"Missing required file: {_req}"


# ---------------------------------------------------------------------------
# 3. Helpers: Undistortion, Video Frame Access, Camera Profiles
# ---------------------------------------------------------------------------
def build_undistort_maps(intr: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    K = np.array(
        [[intr["fx"], 0.0, intr["cx"]], [0.0, intr["fy"], intr["cy"]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist = np.array(intr["dist_coeffs"], dtype=np.float64)
    W, H = int(intr["width"]), int(intr["height"])
    map1, map2 = cv2.initUndistortRectifyMap(K, dist, None, K, (W, H), cv2.CV_16SC2)
    return K, map1, map2


def read_frame_at_sec(video_path: Path, sec: float, map1: np.ndarray, map2: np.ndarray) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened(), f"Cannot open video: {video_path}"
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    idx = int(round(sec * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None, f"Failed to read frame {idx} ({sec}s) from {video_path}"
    return cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR)


def iter_window_frames(
    video_path: Path,
    window_sec: List[float],
    step: int,
    map1: np.ndarray,
    map2: np.ndarray,
) -> List[Tuple[int, np.ndarray]]:
    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened(), f"Cannot open video: {video_path}"
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f0 = int(round(window_sec[0] * fps))
    f1 = min(n_tot - 1, int(round(window_sec[1] * fps)))
    target_indices = list(range(f0, f1 + 1, step))
    frames: List[Tuple[int, np.ndarray]] = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    cur = f0
    t_ptr = 0
    while t_ptr < len(target_indices):
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if cur == target_indices[t_ptr]:
            frames.append((cur, cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR)))
            t_ptr += 1
        cur += 1
    cap.release()
    assert len(frames) == len(target_indices), (
        f"Expected {len(target_indices)} frames from {video_path} [{f0}..{f1}:{step}], got {len(frames)}"
    )
    return frames


def make_camera_profile(K: np.ndarray, ref_cam: Dict[str, Any]) -> p4.CameraCalibrationProfile:
    n_cam = np.array(ref_cam["n_cam"], dtype=np.float64)
    n_cam = n_cam / np.linalg.norm(n_cam)
    return p4.CameraCalibrationProfile(
        K=K.copy(),
        height_m=float(ref_cam["height_m"]),
        pitch_deg=float(ref_cam["pitch_deg"]),
        roll_deg=float(ref_cam["roll_deg"]),
        n_cam=n_cam,
        dist_coeffs=None,
    )


def bg_key_for_segment(seg_id: str) -> str:
    if seg_id.startswith("S1_"):
        return "p1_empty_floor"
    if seg_id == "S2a_30cm":
        return "s2a_blue_stool"
    if seg_id in ("S2b_70cm", "S3a_dark_70cm"):
        return "s2b_inox_bucket"
    if seg_id == "S3b_newobj_70cm":
        return "s3b_empty_before_newobj"
    raise ValueError(f"Unknown segment id: {seg_id}")


# ---------------------------------------------------------------------------
# 4. Build StaticRoomElevationPrior maps (DepthART & DAv2-Rel-S)
# ---------------------------------------------------------------------------
def build_all_priors(
    manifest: Dict[str, Any],
    K: np.ndarray,
    cams: Dict[str, p4.CameraCalibrationProfile],
    map1: np.ndarray,
    map2: np.ndarray,
) -> Tuple[Dict[str, sep.StaticRoomElevationPrior], Dict[str, sep.StaticRoomElevationPrior]]:
    bg_specs = manifest["background_frames"]
    bg_images: Dict[str, Tuple[np.ndarray, p4.CameraCalibrationProfile]] = {}
    for k, spec in bg_specs.items():
        img = read_frame_at_sec(VIDEO_DIR / spec["video"], float(spec["sec"]), map1, map2)
        bg_images[k] = (img, cams[spec["phase"]])

    print("\n--- Building StaticRoomElevationPrior (DepthART MNV4-S) ---")
    da_backend = dm.DepthBackend(
        prefer="depthart",
        device="cpu",
        depthart_repo=str(REPO_ROOT / "models" / "Depth3D_Localizer" / "DepthART"),
        depthart_encoder="MNV4-S",
    )
    da_backend.load()
    priors_depthart: Dict[str, sep.StaticRoomElevationPrior] = {}
    t0 = time.perf_counter()
    for k, (img, cam) in bg_images.items():
        t_k = time.perf_counter()
        pr = sep.StaticRoomElevationPrior.from_background_image_depthart(
            img, cam.K, cam.height_m, cam.floor_normal(), encoder="MNV4-S", device="cpu", depth_backend=da_backend
        )
        priors_depthart[k] = pr
        print(
            f"  [DepthART] {k:24s}: inl={pr.floor_inlier_ratio:.3f} rel_mae={pr.floor_rel_mae:.3f} "
            f"clean={pr.has_clean_far_floor_alignment} ({time.perf_counter() - t_k:.2f}s)"
        )
    print(f"  DepthART priors built in {time.perf_counter() - t0:.2f}s")

    print("\n--- Building StaticRoomElevationPrior (DAv2-Rel-S) ---")
    priors_dav2: Dict[str, sep.StaticRoomElevationPrior] = {}
    t0 = time.perf_counter()
    for k, (img, cam) in bg_images.items():
        t_k = time.perf_counter()
        pr = sep.StaticRoomElevationPrior.from_background_image_dav2(
            img,
            cam.K,
            cam.height_m,
            cam.floor_normal(),
            model_id="depth-anything/Depth-Anything-V2-Small-hf",
            hf_home=None,
            device="cpu",
        )
        priors_dav2[k] = pr
        print(
            f"  [DAv2-Rel-S] {k:22s}: inl={pr.floor_inlier_ratio:.3f} rel_mae={pr.floor_rel_mae:.3f} "
            f"clean={pr.has_clean_far_floor_alignment} ({time.perf_counter() - t_k:.2f}s)"
        )
    print(f"  DAv2-Rel-S priors built in {time.perf_counter() - t0:.2f}s")
    return priors_depthart, priors_dav2


# ---------------------------------------------------------------------------
# 5. Part A: Pure-3D Oracle 2D GT Keypoint across 8 fire segments
# ---------------------------------------------------------------------------
def run_part_a(
    manifest: Dict[str, Any],
    cams: Dict[str, p4.CameraCalibrationProfile],
    map1: np.ndarray,
    map2: np.ndarray,
    priors_depthart: Dict[str, sep.StaticRoomElevationPrior],
    priors_dav2: Dict[str, sep.StaticRoomElevationPrior],
    l1_pipe_for_box: p4.FireCCTV4LayerPipeline,
) -> Dict[str, Any]:
    print("\n================ PART A: Pure-3D Oracle 2D GT Keypoint ================")
    lifting_head = cg.CCTVDirectLiftingHead(LIFTING_COMPACT_PATH)

    # Pre-read keyframes & get realistic fire box (detected or fallback around GT keypoint)
    kf_cache: Dict[str, Tuple[np.ndarray, List[float]]] = {}
    for seg in manifest["fire_segments"]:
        kf = read_frame_at_sec(VIDEO_DIR / seg["video"], float(seg["keyframe_sec"]), map1, map2)
        u, v = [float(x) for x in seg["gt_uv_undist"]]
        dets = l1_pipe_for_box.detect_layer1(kf, conf_thr=0.22)
        if dets:
            best = min(dets, key=lambda d: float(np.hypot(d.kx - u, d.ky - v)))
            box = list(best.box_xyxy)
        else:
            box = [max(0.0, u - 45.0), max(0.0, v - 110.0), min(1920.0, u + 45.0), min(1080.0, v + 10.0)]
        kf_cache[seg["id"]] = (kf, box)

    methods = [
        ("f250287_Compact_NoPrior", None),
        ("f250287_Compact_DepthART_Hbg", priors_depthart),
        ("f250287_Compact_DAv2RelS_Hbg", priors_dav2),
    ]

    out: Dict[str, Any] = {}
    for m_name, prior_dict in methods:
        per_seg = []
        grp_errs: Dict[str, List[float]] = {}
        all_errs: List[float] = []
        all_h_errs: List[float] = []

        for seg in manifest["fire_segments"]:
            sid = seg["id"]
            grp = seg["group"]
            cam = cams[seg["phase"]]
            u, v = [float(x) for x in seg["gt_uv_undist"]]
            gt_xyz = np.array(seg["gt_t_cam_m"], dtype=np.float64)
            z_true = float(seg["z_surface_m"])
            kf, box = kf_cache[sid]
            prior = prior_dict[bg_key_for_segment(sid)] if prior_dict is not None else None

            loc = cg.CCTVGroundPlaneLocalizer(
                height_m=cam.height_m,
                K=cam.K,
                n_cam=cam.floor_normal(),
                dist_coeffs=None,
                lifting_head=lifting_head,
                elevation_prior=prior,
            )
            res = loc.localize(
                kx=u,
                ky=v,
                box_xyxy=box,
                image_size=(1920, 1080),
                use_temporal_filter=False,
                frame_bgr=kf,
                elevation_prior=prior,
            )
            assert res is not None, f"localize returned None for {m_name} / {sid}"
            xyz = np.array(res.xyz_cam, dtype=np.float64)
            err_cm = float(np.linalg.norm(xyz - gt_xyz) * 100.0)
            h_err_cm = float(abs(float(res.z_elev_m) - z_true) * 100.0)

            grp_errs.setdefault(grp, []).append(err_cm)
            all_errs.append(err_cm)
            all_h_errs.append(h_err_cm)
            per_seg.append(
                {
                    "seg": sid,
                    "group": grp,
                    "err_cm": round(err_cm, 2),
                    "h_err_cm": round(h_err_cm, 2),
                    "z_pred": round(float(res.z_elev_m), 3),
                    "z_true": z_true,
                    "elev_prob": round(float(res.elev_prob), 4),
                    "xyz": [round(float(x), 4) for x in xyz],
                    "src": str(res.source),
                }
            )

        summary = {
            "S1_Floor_cm": round(float(np.mean(grp_errs["S1_Floor"])), 1),
            "S2_Elev_Static_cm": round(float(np.mean(grp_errs["S2_Elevated_Static"])), 1),
            "S3a_Dark_cm": round(float(np.mean(grp_errs["S3a_Dark_Room"])), 1),
            "S3b_NewObj_cm": round(float(np.mean(grp_errs["S3b_New_Object"])), 1),
            "Overall_MAE_cm": round(float(np.mean(all_errs)), 1),
            "Height_MAE_cm": round(float(np.mean(all_h_errs)), 1),
            "per_segment": per_seg,
        }
        out[m_name] = summary
        print(
            f"  {m_name:30s} | S1={summary['S1_Floor_cm']:5.1f}  S2={summary['S2_Elev_Static_cm']:5.1f}  "
            f"S3a={summary['S3a_Dark_cm']:5.1f}  S3b={summary['S3b_NewObj_cm']:5.1f}  "
            f"Overall={summary['Overall_MAE_cm']:5.1f}  H_MAE={summary['Height_MAE_cm']:4.1f}"
        )

    # Dark H_bg diagnostic (querying s3a_dark_empty directly)
    s3a = [s for s in manifest["fire_segments"] if s["id"] == "S3a_dark_70cm"][0]
    u, v = [float(x) for x in s3a["gt_uv_undist"]]
    q_da = priors_depthart["s3a_dark_empty"].query(u, v)
    q_dv = priors_dav2["s3a_dark_empty"].query(u, v)
    out["s3a_dark_hbg_diagnostic"] = {
        "DepthART": {
            "z_elev_m": round(float(q_da.z_elev_m), 3),
            "inl": round(float(priors_depthart["s3a_dark_empty"].floor_inlier_ratio), 3),
        },
        "DAv2_Rel_S": {
            "z_elev_m": round(float(q_dv.z_elev_m), 3),
            "inl": round(float(priors_dav2["s3a_dark_empty"].floor_inlier_ratio), 3),
        },
    }
    return out


# ---------------------------------------------------------------------------
# 6. Part B: 2D Detection & FPR @ 5 FPS (pos=330, empty=422) + Lure @ 25 FPS (109)
# ---------------------------------------------------------------------------
def run_part_b(
    manifest: Dict[str, Any],
    cams: Dict[str, p4.CameraCalibrationProfile],
    map1: np.ndarray,
    map2: np.ndarray,
    l1_pipe: p4.FireCCTV4LayerPipeline,
) -> Dict[str, Any]:
    print("\n================ PART B: 2D Detection & FPR (5 FPS + Lure 25 FPS) ================")
    verifier = s2_mod.Stage2ContextROIVerifier(
        STAGE2_MICRO_PATH,
        cfg=s2_mod.Stage2VerifierConfig(
            mode="soft_rescue",
            high_conf_thr=0.50,
            high_conf_ver_floor=0.25,
            ver_thr=0.425,
        ),
    )
    dsnt = dsnt_mod.DSNTUncertaintyEstimator(DSNT_V8B_PATH, refine_blend=1.0)

    # Track modes: raw_0.50, raw_0.28, soft_rescue_Micro32K, soft_rescue_Micro32K_plus_DSNT_v8b
    mode_names = ["raw_0.50", "raw_0.28", "soft_rescue_Micro32K", "soft_rescue_Micro32K_DSNT_v8b"]
    pos_stats: Dict[str, Dict[str, Any]] = {
        m: {"hits": 0, "n": 0, "kpt_errs": [], "per_seg": {}} for m in mode_names
    }
    empty_fp: Dict[str, int] = {m: 0 for m in mode_names}
    lure_fp: Dict[str, int] = {m: 0 for m in mode_names}

    t_l1_list: List[float] = []
    t_s2_list: List[float] = []
    t_dsnt_list: List[float] = []
    t_full_frame_list: List[float] = []

    def eval_frame(frame: np.ndarray) -> Dict[str, List[tl4.Layer1Detection]]:
        t0 = time.perf_counter()
        raw_dets = l1_pipe.detect_layer1(frame, conf_thr=0.22)
        t1 = time.perf_counter()
        t_l1_list.append((t1 - t0) * 1000.0)

        d_50 = [d for d in raw_dets if d.conf >= 0.50]
        d_28 = [d for d in raw_dets if d.conf >= 0.28]

        ts0 = time.perf_counter()
        if raw_dets:
            d_s2, _ = verifier.filter_detections(frame, raw_dets)
        else:
            d_s2 = []
        ts1 = time.perf_counter()
        if raw_dets:
            t_s2_list.append((ts1 - ts0) * 1000.0 / len(raw_dets))

        d_dsnt: List[tl4.Layer1Detection] = []
        td0 = time.perf_counter()
        for d in d_s2:
            ures = dsnt.estimate(frame, d.box_xyxy, d.kx, d.ky)
            if ures is not None and ures.refined_xy is not None:
                rx, ry = ures.refined_xy
                d_dsnt.append(
                    tl4.Layer1Detection(
                        box_xyxy=d.box_xyxy,
                        conf=d.conf,
                        kx=float(rx),
                        ky=float(ry),
                        kpt_vis=d.kpt_vis,
                    )
                )
            else:
                d_dsnt.append(d)
        td1 = time.perf_counter()
        if d_s2:
            t_dsnt_list.append((td1 - td0) * 1000.0 / len(d_s2))

        t_full_frame_list.append((td1 - t0) * 1000.0)
        return {
            "raw_0.50": d_50,
            "raw_0.28": d_28,
            "soft_rescue_Micro32K": d_s2,
            "soft_rescue_Micro32K_DSNT_v8b": d_dsnt,
        }

    # 1. Positive fire windows @ 5 FPS (step=5) -> 330 frames
    n_pos_total = 0
    for seg in manifest["fire_segments"]:
        sid = seg["id"]
        gt_u, gt_v = [float(x) for x in seg["gt_uv_undist"]]
        frames = iter_window_frames(VIDEO_DIR / seg["video"], seg["window_sec"], 5, map1, map2)
        n_pos_total += len(frames)
        for m in mode_names:
            pos_stats[m]["per_seg"][sid] = {"n": len(frames), "hits": 0, "kpt_errs": []}
        for _, frame in frames:
            res_map = eval_frame(frame)
            for m in mode_names:
                dets = res_map[m]
                pos_stats[m]["n"] += 1
                if dets:
                    pos_stats[m]["hits"] += 1
                    pos_stats[m]["per_seg"][sid]["hits"] += 1
                    best = max(dets, key=lambda d: d.conf)
                    err_px = float(np.hypot(best.kx - gt_u, best.ky - gt_v))
                    pos_stats[m]["kpt_errs"].append(err_px)
                    pos_stats[m]["per_seg"][sid]["kpt_errs"].append(err_px)
        s2_seg = pos_stats["soft_rescue_Micro32K_DSNT_v8b"]["per_seg"][sid]
        print(
            f"  [POS 5FPS] {sid:16s} n={len(frames):2d} | "
            f"S2+DSNT recall={100.0 * s2_seg['hits'] / len(frames):5.1f}%"
        )

    # 2. Negative windows @ 5 FPS (empty = 422) & Phone lure @ 25 FPS (109)
    n_empty_total = 0
    n_lure_total = 0
    for nw in manifest["negative_windows"]:
        is_lure = nw["kind"] == "phone_fire_lure"
        step = 1 if is_lure else 5
        frames = iter_window_frames(VIDEO_DIR / nw["video"], nw["window_sec"], step, map1, map2)
        if is_lure:
            n_lure_total += len(frames)
        else:
            n_empty_total += len(frames)
        for _, frame in frames:
            res_map = eval_frame(frame)
            for m in mode_names:
                if res_map[m]:
                    if is_lure:
                        lure_fp[m] += 1
                    else:
                        empty_fp[m] += 1

    print(f"  [COUNTS] pos={n_pos_total}, empty={n_empty_total}, phone_lure={n_lure_total}")

    avg_ms = float(np.mean(t_full_frame_list))
    cpu_fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    combos_out: Dict[str, Any] = {}
    for m in mode_names:
        st = pos_stats[m]
        rec = 100.0 * st["hits"] / max(1, st["n"])
        efpr = 100.0 * empty_fp[m] / max(1, n_empty_total)
        lfpr = 100.0 * lure_fp[m] / max(1, n_lure_total)
        k_mae = round(float(np.mean(st["kpt_errs"])), 2) if st["kpt_errs"] else None
        k_med = round(float(np.median(st["kpt_errs"])), 2) if st["kpt_errs"] else None
        per_seg_clean = {}
        for sid, ps in st["per_seg"].items():
            per_seg_clean[sid] = {
                "n": ps["n"],
                "recall_pct": round(100.0 * ps["hits"] / max(1, ps["n"]), 1),
                "kpt_mae_px": round(float(np.mean(ps["kpt_errs"])), 1) if ps["kpt_errs"] else None,
                "kpt_med_px": round(float(np.median(ps["kpt_errs"])), 1) if ps["kpt_errs"] else None,
            }
        combos_out[m] = {
            "overall_recall_pct": round(rec, 1),
            "empty_fpr_pct": round(efpr, 2),
            "empty_fp_frames": f"{empty_fp[m]}/{n_empty_total}",
            "phone_lure_fpr_pct": round(lfpr, 1),
            "phone_lure_fp_frames": f"{lure_fp[m]}/{n_lure_total}",
            "kpt_mae_px": k_mae,
            "kpt_med_px": k_med,
            "cpu_fps": round(cpu_fps, 2),
            "per_segment": per_seg_clean,
        }
        print(
            f"  [{m:30s}] Recall={rec:5.1f}% | EmptyFP={empty_fp[m]}/{n_empty_total} ({efpr:.2f}%) | "
            f"LureFP={lure_fp[m]}/{n_lure_total} ({lfpr:.1f}%) | kpt_med={k_med}px"
        )

    return {
        "n_positive_frames_5fps": n_pos_total,
        "n_empty_frames_5fps": n_empty_total,
        "n_phone_lure_frames_25fps": n_lure_total,
        "cpu_fps_full_l1_s2_dsnt": round(cpu_fps, 2),
        "latencies_ms_median": {
            "l1_yolo768_ms": round(float(np.median(t_l1_list)), 2),
            "stage2_micro32k_per_roi_ms": round(float(np.median(t_s2_list)), 2) if t_s2_list else None,
            "dsnt_v8b_per_roi_ms": round(float(np.median(t_dsnt_list)), 2) if t_dsnt_list else None,
            "full_frame_avg_ms": round(avg_ms, 2),
        },
        "modes": combos_out,
    }


# ---------------------------------------------------------------------------
# 7. Part C: True End-to-End 4-Layer Video Stack @ 12.5 FPS (step=2, 820 frames)
# ---------------------------------------------------------------------------
def run_part_c_stack(
    label: str,
    manifest: Dict[str, Any],
    cams: Dict[str, p4.CameraCalibrationProfile],
    map1: np.ndarray,
    map2: np.ndarray,
    prior_dict: Dict[str, sep.StaticRoomElevationPrior],
) -> Dict[str, Any]:
    print(f"\n================ PART C ({label}): E2E 4-Layer Stack @ 12.5 FPS ================")
    verifier = s2_mod.Stage2ContextROIVerifier(
        STAGE2_MICRO_PATH,
        cfg=s2_mod.Stage2VerifierConfig(
            mode="soft_rescue",
            high_conf_thr=0.50,
            high_conf_ver_floor=0.25,
            ver_thr=0.425,
        ),
    )
    dsnt = dsnt_mod.DSNTUncertaintyEstimator(DSNT_V8B_PATH, refine_blend=1.0)
    layer4_cfg = tl4.Layer4Config(
        enable_dual_threshold=True,
        dual_high_conf=0.50,
        dual_low_conf=0.22,
        confirm_window=4,
        candidate_max_miss=2,
        enable_smoke_core_veto=True,
    )
    adaptive_cfg = p4.AdaptiveLayer1Config.fast_edge_cpu()

    pipe = p4.FireCCTV4LayerPipeline(
        onnx_path=YOLO_768_ONNX,
        camera=cams["p1"],
        fast_onnx_path=YOLO_384_ONNX,
        fast_imgsz=384,
        adaptive_cfg=adaptive_cfg,
        imgsz=768,
        conf_thr=0.50,
        lifting_weights=LIFTING_COMPACT_PATH,
        roi_verifier=verifier,
        dsnt_estimator=dsnt,
        conformal_calibrator_path=CONFORMAL_V2_PATH,
        layer4_cfg=layer4_cfg,
    )

    total_frames = 0
    total_alerts = 0
    all_errs_cm: List[float] = []
    all_h_errs_cm: List[float] = []
    all_cov_hits: List[int] = []
    all_vols: List[float] = []
    total_infer_s = 0.0
    per_segment: Dict[str, Any] = {}

    for seg in manifest["fire_segments"]:
        sid = seg["id"]
        grp = seg["group"]
        cam = cams[seg["phase"]]
        gt_xyz = np.array(seg["gt_t_cam_m"], dtype=np.float64)
        z_true = float(seg["z_surface_m"])
        prior = prior_dict[bg_key_for_segment(sid)]

        # Reset pipeline state and attach exact phase camera + pre-fire H_bg prior
        pipe.reset()
        pipe.camera = cam
        pipe.elevation_prior = prior
        pipe.layer4.elevation_prior = prior
        pipe.layer4.default_K = cam.K
        pipe.layer4.default_height_m = cam.height_m
        pipe.layer4.default_n_cam = cam.floor_normal()
        pipe.layer4.default_dist_coeffs = None

        frames = iter_window_frames(VIDEO_DIR / seg["video"], seg["window_sec"], 2, map1, map2)
        seg_errs: List[float] = []
        seg_h_errs: List[float] = []
        seg_cov: List[int] = []
        seg_vols: List[float] = []
        seg_xyzs: List[np.ndarray] = []

        t_seg0 = time.perf_counter()
        for _, frame in frames:
            tracks = pipe.process_frame(frame, camera_override=cam)
            alert_tracks = [t for t in tracks if t.alert and t.location_3d is not None]
            if alert_tracks:
                # Pick highest-confidence / primary alert track
                best = max(alert_tracks, key=lambda t: float(t.detection.conf) if t.detection is not None else 0.0)
                loc = best.location_3d
                xyz = np.array(loc.xyz_cam, dtype=np.float64)
                err_cm = float(np.linalg.norm(xyz - gt_xyz) * 100.0)
                h_err_cm = float(abs(float(loc.z_elev_m) - z_true) * 100.0)
                seg_errs.append(err_cm)
                seg_h_errs.append(h_err_cm)
                seg_xyzs.append(xyz)
                if loc.conformal_ellipsoid is not None:
                    inside = 1 if loc.conformal_ellipsoid.contains(gt_xyz) else 0
                    vol = float(loc.conformal_ellipsoid.volume_m3)
                    seg_cov.append(inside)
                    seg_vols.append(vol)
        dt_seg = time.perf_counter() - t_seg0
        total_infer_s += dt_seg

        n_f = len(frames)
        n_a = len(seg_errs)
        total_frames += n_f
        total_alerts += n_a
        all_errs_cm.extend(seg_errs)
        all_h_errs_cm.extend(seg_h_errs)
        all_cov_hits.extend(seg_cov)
        all_vols.extend(seg_vols)

        if n_a > 0:
            med_xyz = np.median(np.stack(seg_xyzs, axis=0), axis=0)
            per_segment[sid] = {
                "group": grp,
                "n_frames": n_f,
                "n_alert_frames": n_a,
                "alert_rate_pct": round(100.0 * n_a / n_f, 1),
                "mae_cm": round(float(np.mean(seg_errs)), 1),
                "med_cm": round(float(np.median(seg_errs)), 1),
                "p95_cm": round(float(np.percentile(seg_errs, 95)), 1),
                "h_mae_cm": round(float(np.mean(seg_h_errs)), 1),
                "conformal_cov_pct": round(100.0 * float(np.mean(seg_cov)), 1) if seg_cov else None,
                "conformal_vol_m3": round(float(np.mean(seg_vols)), 4) if seg_vols else None,
                "median_xyz_cam_m": [round(float(x), 4) for x in med_xyz],
                "seg_fps": round(n_f / max(dt_seg, 1e-6), 2),
            }
        else:
            per_segment[sid] = {
                "group": grp,
                "n_frames": n_f,
                "n_alert_frames": 0,
                "alert_rate_pct": 0.0,
                "mae_cm": None,
                "med_cm": None,
                "p95_cm": None,
                "h_mae_cm": None,
                "conformal_cov_pct": None,
                "conformal_vol_m3": None,
                "median_xyz_cam_m": None,
                "seg_fps": round(n_f / max(dt_seg, 1e-6), 2),
            }
        ps = per_segment[sid]
        print(
            f"  {sid:16s} | alerts={n_a:3d}/{n_f:3d} ({ps['alert_rate_pct']:5.1f}%) | "
            f"MAE={str(ps['mae_cm']):>5s} cm | Med={str(ps['med_cm']):>5s} | "
            f"H_MAE={str(ps['h_mae_cm']):>4s} | Cov={str(ps['conformal_cov_pct']):>5s}% | {ps['seg_fps']:.2f} FPS"
        )

    cpu_fps = total_frames / max(total_infer_s, 1e-6)
    res = {
        "n_total_frames": total_frames,
        "n_total_alerts": total_alerts,
        "overall_alert_rate_pct": round(100.0 * total_alerts / max(1, total_frames), 1),
        "overall_mae_cm": round(float(np.mean(all_errs_cm)), 1) if all_errs_cm else None,
        "overall_med_cm": round(float(np.median(all_errs_cm)), 1) if all_errs_cm else None,
        "overall_p95_cm": round(float(np.percentile(all_errs_cm, 95)), 1) if all_errs_cm else None,
        "overall_h_mae_cm": round(float(np.mean(all_h_errs_cm)), 1) if all_h_errs_cm else None,
        "conformal_cov_pct": round(100.0 * float(np.mean(all_cov_hits)), 1) if all_cov_hits else None,
        "conformal_vol_m3": round(float(np.mean(all_vols)), 4) if all_vols else None,
        "cpu_fps": round(cpu_fps, 2),
        "total_infer_s": round(total_infer_s, 2),
        "per_segment": per_segment,
    }
    print(
        f"  >> [{label}] Alert={res['overall_alert_rate_pct']}% | MAE={res['overall_mae_cm']} cm | "
        f"Med={res['overall_med_cm']} cm | P95={res['overall_p95_cm']} cm | "
        f"H_MAE={res['overall_h_mae_cm']} cm | Cov={res['conformal_cov_pct']}% | "
        f"Vol={res['conformal_vol_m3']} m3 | CPU={res['cpu_fps']} FPS"
    )
    return res


def main() -> None:
    t_start = time.perf_counter()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    intr = json.loads(INTRINSICS_PATH.read_text(encoding="utf-8"))
    K, map1, map2 = build_undistort_maps(intr)
    cams = {
        "p1": make_camera_profile(K, manifest["ref_camera_phase1"]),
        "p2": make_camera_profile(K, manifest["ref_camera_phase2"]),
    }

    priors_depthart, priors_dav2 = build_all_priors(manifest, K, cams, map1, map2)

    # Lightweight Layer-1 pipeline for Part A box lookup & Part B 2D eval
    l1_pipe = p4.FireCCTV4LayerPipeline(
        onnx_path=YOLO_768_ONNX,
        camera=cams["p1"],
        imgsz=768,
        conf_thr=0.22,
        lifting_weights=None,
        conformal_calibrator_path=None,
    )

    part_a = run_part_a(manifest, cams, map1, map2, priors_depthart, priors_dav2, l1_pipe)
    part_b = run_part_b(manifest, cams, map1, map2, l1_pipe)
    part_c_dav2 = run_part_c_stack("f250287_Full4L_DAv2RelS", manifest, cams, map1, map2, priors_dav2)
    part_c_da = run_part_c_stack("f250287_Full4L_DepthART", manifest, cams, map1, map2, priors_depthart)

    results = {
        "meta": {
            "git_commit": "f250287",
            "verified_module_dir": str(OLD_SRC_DIR),
            "weights": {
                "yolo_768": str(YOLO_768_ONNX),
                "yolo_384": str(YOLO_384_ONNX),
                "stage2_verifier": str(STAGE2_MICRO_PATH),
                "dsnt_refiner": str(DSNT_V8B_PATH),
                "lifting_head": str(LIFTING_COMPACT_PATH),
                "conformal_calibrator": str(CONFORMAL_V2_PATH),
            },
            "protocol": {
                "undistort": "initUndistortRectifyMap(K, dist, None, K, (1920,1080), CV_16SC2) + remap, dist_coeffs=None",
                "camera_poses": "ref_camera_phase1 (p1) & ref_camera_phase2 (p2)",
                "part_b_fps": "5 FPS (step=5) on 8 pos + 11 empty, 25 FPS (step=1) on phone lure",
                "part_c_fps": "12.5 FPS (step=2) across 8 steady-burn windows",
            },
            "elapsed_s": round(time.perf_counter() - t_start, 2),
        },
        "part_a_oracle_2d_pure_3d": part_a,
        "part_b_2d_detection_and_fpr": part_b,
        "part_c_e2e_4layer_video": {
            "f250287_Full4L_DAv2RelS": part_c_dav2,
            "f250287_Full4L_DepthART": part_c_da,
        },
    }

    out_path = OUT_DIR / "eval_old_f250287.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved results to {out_path} (total elapsed {results['meta']['elapsed_s']}s)")


if __name__ == "__main__":
    main()

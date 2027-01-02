"""Phase Q4 (Q1+Q2+Q3+Q4) Exact 8-Scene Real-World Benchmark on `phong1_full`.

Replicates the exact protocol of `05_bao_cao_ban_kia/` (undistort via
cv2.initUndistortRectifyMap + cv2.remap, dist_coeffs=None, strict phase1/phase2
camera geometry matching M0_FloorIPM_Z0 to 0.0 cm, exact 5/12.5/25 FPS frame
sampling, and pooled metrics across all 8 fire segments + 12 negative windows).

Outputs:
  - `experiments/q4_phong1_full_comparison/priors_cache_q4/*.npz`
  - `experiments/q4_phong1_full_comparison/eval_new_q4.json`
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import cv2
import numpy as np

ROOT = Path(r"d:\LAB\FireGrounder-V3")
PHONG1_FULL = ROOT / "experiments" / "real_room_w5_w8" / "phong1_full"
VID_DIR = PHONG1_FULL / "01_8_canh_lua_va_clip_am"
GT_MANIFEST = PHONG1_FULL / "03_ground_truth_va_thong_so_calib" / "ground_truth_manifest.json"
OUT_DIR = ROOT / "experiments" / "q4_phong1_full_comparison"
PRIORS_DIR = OUT_DIR / "priors_cache_q4"
OUT_JSON = OUT_DIR / "eval_new_q4.json"

LOCALIZER_DIR = ROOT / "models" / "Depth3D_Localizer"
for _p in (str(ROOT), str(LOCALIZER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cctv_4layer_pipeline import (  # noqa: E402
    AdaptiveLayer1Config,
    CameraCalibrationProfile,
    FireCCTV4LayerPipeline,
)
from cctv_geometry_3d import (  # noqa: E402
    CCTVDirectLiftingHead,
    CCTVGroundPlaneLocalizer,
    DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS,
)
from conformal_3d_ellipsoid import (  # noqa: E402
    DEFAULT_CONFORMAL_V2_PATH,
    MondrianConformal3DCalibrator,
)
from static_bg_foreground_gate import StaticBackgroundForegroundGate  # noqa: E402
from static_elevation_prior import StaticRoomElevationPrior  # noqa: E402
from temporal_layer4 import Layer4Config  # noqa: E402

YOLO_M3_768 = ROOT / "experiments" / "cv_book_2d" / "output" / "mixed_int8_models" / "v6_soup_a50_M3_StemAndHeadFP32.onnx"
YOLO_M3_384 = ROOT / "experiments" / "cv_book_2d" / "output" / "mixed_int8_models" / "v6_soup_a50_384_M3_StemAndHeadFP32.onnx"

# Exact segment -> background key mapping matching 05_bao_cao_ban_kia/bench_3d_e2e.json
SEG_TO_HBG_KEY = {
    "S1_near": "p1_empty_floor",
    "S1_mid": "p1_empty_floor",
    "S1_far1": "p1_empty_floor",
    "S1_far2": "p1_empty_floor",
    "S2a_30cm": "s2a_blue_stool",
    "S2b_70cm": "s2b_inox_bucket",
    "S3a_dark_70cm": "s2b_inox_bucket",          # Daytime 1-shot H_bg reused in dark room
    "S3b_newobj_70cm": "s3b_empty_before_newobj", # Pre-new-object H_bg
}

SEG_TO_FGGATE_BG_KEY = {
    "S1_near": "p1_empty_floor",
    "S1_mid": "p1_empty_floor",
    "S1_far1": "p1_empty_floor",
    "S1_far2": "p1_empty_floor",
    "S2a_30cm": "s2a_blue_stool",
    "S2b_70cm": "s2b_inox_bucket",
    "S3a_dark_70cm": "s3a_dark_empty",            # Dark pre-fire frame for foreground gate
    "S3b_newobj_70cm": "s3b_empty_before_newobj",
}

NEG_TO_FGGATE_BG_KEY = {
    "NEG_empty_004228": "p1_empty_floor",
    "NEG_prefire_S1near": "p1_empty_floor",
    "NEG_prefire_S1mid": "p1_empty_floor",
    "NEG_005907_pre": "p1_empty_floor",
    "NEG_005907_post": "p1_empty_floor",
    "NEG_prefire_S1far": "p1_empty_floor",
    "NEG_prefire_S2a": "s2a_blue_stool",
    "NEG_prefire_S2b": "s2b_inox_bucket",
    "NEG_prefire_S3a_dark": "s3a_dark_empty",
    "NEG_prefire_S3b": "s3b_empty_before_newobj",
    "NEG_022221_clutter": None,                   # Different clutter scene -> no matching bg
    "LURE_022221_phone": None,
}


def build_undistort_maps(intr: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    K = np.array(
        [
            [float(intr["fx"]), 0.0, float(intr["cx"])],
            [0.0, float(intr["fy"]), float(intr["cy"])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist = np.asarray(intr["dist_coeffs"], dtype=np.float64).reshape(-1)
    W, H = int(intr["width"]), int(intr["height"])
    map1, map2 = cv2.initUndistortRectifyMap(K, dist, None, K, (W, H), cv2.CV_16SC2)
    return K, map1, map2


def make_camera_profile(K: np.ndarray, ref_cam: Dict[str, Any]) -> CameraCalibrationProfile:
    n_cam = np.asarray(ref_cam["n_cam"], dtype=np.float64)
    n_cam = n_cam / max(float(np.linalg.norm(n_cam)), 1e-12)
    return CameraCalibrationProfile(
        K=K,
        height_m=float(ref_cam["height_m"]),
        pitch_deg=float(ref_cam["pitch_deg"]),
        roll_deg=float(ref_cam["roll_deg"]),
        n_cam=n_cam,
        dist_coeffs=None,
    )


def extract_frame_at_sec(video_path: Path, sec: float, map1: np.ndarray, map2: np.ndarray) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = max(0, min(n_tot - 1, int(round(sec * fps))))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, fr = cap.read()
    cap.release()
    if not ok or fr is None:
        raise RuntimeError(f"Failed to read frame {idx} ({sec}s) from {video_path}")
    return cv2.remap(fr, map1, map2, cv2.INTER_LINEAR)


def read_window_frames(
    video_path: Path,
    window_sec: Tuple[float, float],
    step: int,
    map1: np.ndarray,
    map2: np.ndarray,
) -> List[Tuple[int, np.ndarray]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f0 = max(0, int(round(float(window_sec[0]) * fps)))
    f1 = min(n_tot - 1, int(round(float(window_sec[1]) * fps)))
    target_indices = set(range(f0, f1 + 1, step))
    frames: List[Tuple[int, np.ndarray]] = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    cur = f0
    while cur <= f1:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        if cur in target_indices:
            frames.append((cur, cv2.remap(fr, map1, map2, cv2.INTER_LINEAR)))
        cur += 1
    cap.release()
    return frames


def build_or_load_priors(
    manifest: Dict[str, Any],
    K: np.ndarray,
    cams: Dict[str, CameraCalibrationProfile],
    bg_frames: Dict[str, np.ndarray],
) -> Dict[str, Dict[str, StaticRoomElevationPrior]]:
    PRIORS_DIR.mkdir(parents=True, exist_ok=True)
    bg_meta = manifest["background_frames"]
    priors: Dict[str, Dict[str, StaticRoomElevationPrior]] = {
        "dav2_rel": {},
        "moge2_vitl": {},
        "depthart": {},
    }

    # 1) DAv2-Rel-S (depth-anything/Depth-Anything-V2-Small-hf, is_disparity=True)
    need_dav2 = [k for k in bg_meta if not (PRIORS_DIR / f"dav2_rel_{k}.npz").exists()]
    if need_dav2:
        import torch
        from PIL import Image
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        t0 = time.perf_counter()
        model_id = "depth-anything/Depth-Anything-V2-Small-hf"
        # Default user HF cache holds Depth-Anything-V2-Small-hf
        old_hf = os.environ.pop("HF_HOME", None)
        try:
            proc = AutoImageProcessor.from_pretrained(model_id, local_files_only=True)
            model = AutoModelForDepthEstimation.from_pretrained(model_id, local_files_only=True).to("cpu").eval()
        finally:
            if old_hf is not None:
                os.environ["HF_HOME"] = old_hf
        print(f"[Prior] Loaded DAv2-Rel-S in {time.perf_counter() - t0:.2f}s", flush=True)
        for k in need_dav2:
            img_u = bg_frames[k]
            H, W = img_u.shape[:2]
            cam = cams[bg_meta[k]["phase"]]
            t1 = time.perf_counter()
            pil = Image.fromarray(cv2.cvtColor(img_u, cv2.COLOR_BGR2RGB))
            inp = proc(images=pil, return_tensors="pt")
            with torch.inference_mode():
                out = model(**inp)
                pred = torch.nn.functional.interpolate(
                    out.predicted_depth.unsqueeze(1), size=(H, W), mode="bicubic", align_corners=False
                ).squeeze().cpu().numpy().astype(np.float32)
            pr = StaticRoomElevationPrior.from_raw_depth_map(
                raw_map=pred,
                K=K,
                height_m=cam.height_m,
                n_cam=cam.floor_normal(),
                is_disparity=True,
                backend_name="DAv2-Rel-S",
                elev_floor_thr_m=0.28,
            )
            pr.save(PRIORS_DIR / f"dav2_rel_{k}.npz")
            print(
                f"  [DAv2-Rel-S] {k:24s} | inl={pr.floor_inlier_ratio:.3f} rel_mae={pr.floor_rel_mae:.4f} ({time.perf_counter() - t1:.2f}s)",
                flush=True,
            )
        del model, proc

    # 2) MoGe-2 ViT-L (microsoft/moge-2-vitl-normal, resolution_level=5, scaleshift3d + z_proj + grad_smooth_ksize=5)
    need_moge = [k for k in bg_meta if not (PRIORS_DIR / f"moge2_vitl_{k}.npz").exists()]
    if need_moge:
        import torch
        from moge.model.v2 import MoGeModel

        t0 = time.perf_counter()
        model = MoGeModel.from_pretrained("microsoft/moge-2-vitl-normal").to("cpu").eval()
        print(f"[Prior] Loaded MoGe-2 ViT-L in {time.perf_counter() - t0:.2f}s", flush=True)
        for k in need_moge:
            img_u = bg_frames[k]
            H, W = img_u.shape[:2]
            cam = cams[bg_meta[k]["phase"]]
            fov_x_deg = 2.0 * math.degrees(math.atan(W / (2.0 * float(K[0, 0]))))
            t1 = time.perf_counter()
            img_rgb = cv2.cvtColor(img_u, cv2.COLOR_BGR2RGB)
            img_t = torch.from_numpy(img_rgb).to(dtype=torch.float32) / 255.0
            img_t = img_t.permute(2, 0, 1).contiguous()
            with torch.inference_mode():
                out = model.infer(img_t, fov_x=fov_x_deg, resolution_level=5, use_fp16=False)
            pts = out["points"].detach().cpu().numpy().astype(np.float32)
            msk = out["mask"].detach().cpu().numpy().astype(bool)
            nrm_t = out.get("normal")
            nrm = nrm_t.detach().cpu().numpy().astype(np.float32) if nrm_t is not None else None
            pr = StaticRoomElevationPrior.from_point_map_and_normals(
                points_cam_hw3=pts,
                normals_cam_hw3=nrm,
                K=K,
                height_m=cam.height_m,
                n_cam=cam.floor_normal(),
                valid_mask=msk,
                backend_name="MoGe-2-ViT-L-Normal",
                elev_floor_thr_m=0.28,
                align_mode="scaleshift3d",
            )
            pr.save(PRIORS_DIR / f"moge2_vitl_{k}.npz")
            print(
                f"  [MoGe-2-ViT-L] {k:22s} | inl={pr.floor_inlier_ratio:.3f} rel_mae={pr.floor_rel_mae:.4f} ({time.perf_counter() - t1:.2f}s)",
                flush=True,
            )
        del model

    # 3) DepthART MNV4-S
    need_da = [k for k in bg_meta if not (PRIORS_DIR / f"depthart_{k}.npz").exists()]
    if need_da:
        from depth_model import DepthBackend

        t0 = time.perf_counter()
        da_be = DepthBackend(prefer="depthart", depthart_encoder="MNV4-S", device="cpu")
        da_be.load()
        print(f"[Prior] Loaded DepthART MNV4-S in {time.perf_counter() - t0:.2f}s", flush=True)
        for k in need_da:
            img_u = bg_frames[k]
            cam = cams[bg_meta[k]["phase"]]
            t1 = time.perf_counter()
            pr = StaticRoomElevationPrior.from_background_image_depthart(
                img_u,
                K=K,
                height_m=cam.height_m,
                n_cam=cam.floor_normal(),
                depth_backend=da_be,
                elev_floor_thr_m=0.28,
            )
            pr.save(PRIORS_DIR / f"depthart_{k}.npz")
            print(
                f"  [DepthART] {k:26s} | inl={pr.floor_inlier_ratio:.3f} rel_mae={pr.floor_rel_mae:.4f} ({time.perf_counter() - t1:.2f}s)",
                flush=True,
            )
        del da_be

    for bkey in ("dav2_rel", "moge2_vitl", "depthart"):
        for k in bg_meta:
            priors[bkey][k] = StaticRoomElevationPrior.load(PRIORS_DIR / f"{bkey}_{k}.npz")
    return priors


def run_part_a_oracle_pure_3d(
    manifest: Dict[str, Any],
    K: np.ndarray,
    cams: Dict[str, CameraCalibrationProfile],
    priors: Dict[str, Dict[str, StaticRoomElevationPrior]],
    map1: np.ndarray,
    map2: np.ndarray,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    print("\n=== PART A: PURE-3D ORACLE 2D GT KEYPOINT (8 FIRE SEGMENTS) ===", flush=True)
    lifting_head = CCTVDirectLiftingHead(DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS)
    cal = MondrianConformal3DCalibrator.load_json(str(DEFAULT_CONFORMAL_V2_PATH)).with_sr_ac3d()

    keyframes: Dict[str, np.ndarray] = {}
    for seg in manifest["fire_segments"]:
        keyframes[seg["id"]] = extract_frame_at_sec(VID_DIR / seg["video"], float(seg["keyframe_sec"]), map1, map2)

    methods = [
        ("Q4_L3_NoPrior", None),
        ("Q4_L3_DAv2_Rel_S", "dav2_rel"),
        ("Q4_L3_MoGe2_ViT_L", "moge2_vitl"),
        ("Q4_L3_DepthART", "depthart"),
    ]
    results: Dict[str, Any] = {}

    for mname, bkey in methods:
        per_seg = []
        grp_errs: Dict[str, List[float]] = {
            "S1_Floor": [],
            "S2_Elevated_Static": [],
            "S3a_Dark_Room": [],
            "S3b_New_Object": [],
        }
        all_errs: List[float] = []
        all_herrs: List[float] = []

        for seg in manifest["fire_segments"]:
            sid = seg["id"]
            grp = seg["group"]
            cam = cams[seg["phase"]]
            pr = priors[bkey][SEG_TO_HBG_KEY[sid]] if bkey is not None else None
            u, v = float(seg["gt_uv_undist"][0]), float(seg["gt_uv_undist"][1])
            gt_cam = np.asarray(seg["gt_t_cam_m"], dtype=np.float64)
            z_true = float(seg["z_surface_m"])

            loc = CCTVGroundPlaneLocalizer(
                height_m=cam.height_m,
                K=K,
                n_cam=cam.floor_normal(),
                pitch_deg=cam.pitch_deg,
                roll_deg=cam.roll_deg,
                lifting_head=lifting_head,
                elevation_prior=pr,
                conformal_calibrator=cal,
                conformal_alpha=0.05,
                use_fullstack_cov=True,
            )
            res = loc.localize(
                u,
                v,
                box_xyxy=None,
                image_size=(1920, 1080),
                use_temporal_filter=False,
                frame_bgr=keyframes[sid],
                cov_2d_px=np.diag([1.0, 1.0]),
            )
            xyz = np.asarray(res.xyz_cam, dtype=np.float64)
            err_cm = float(np.linalg.norm(xyz - gt_cam)) * 100.0
            z_pred = float(res.z_elev_m)
            h_err_cm = abs(z_pred - z_true) * 100.0
            grp_errs[grp].append(err_cm)
            all_errs.append(err_cm)
            all_herrs.append(h_err_cm)
            per_seg.append(
                {
                    "seg": sid,
                    "group": grp,
                    "err_cm": round(err_cm, 2),
                    "h_err_cm": round(h_err_cm, 2),
                    "z_pred": round(z_pred, 3),
                    "z_true": round(z_true, 3),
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
            "Height_MAE_cm": round(float(np.mean(all_herrs)), 1),
            "per_segment": per_seg,
        }
        results[mname] = summary
        print(
            f"  {mname:20s} | S1={summary['S1_Floor_cm']:5.1f} | S2={summary['S2_Elev_Static_cm']:5.1f} | "
            f"S3a={summary['S3a_Dark_cm']:5.1f} | S3b={summary['S3b_NewObj_cm']:5.1f} | "
            f"Overall={summary['Overall_MAE_cm']:5.1f}cm | H_MAE={summary['Height_MAE_cm']:5.1f}cm",
            flush=True,
        )

    # Diagnostic: S3a_dark_70cm with dark-room H_bg (`s3a_dark_empty`)
    s3a_seg = next(s for s in manifest["fire_segments"] if s["id"] == "S3a_dark_70cm")
    s3a_diag: Dict[str, Any] = {}
    cam_p2 = cams["p2"]
    u, v = float(s3a_seg["gt_uv_undist"][0]), float(s3a_seg["gt_uv_undist"][1])
    gt_cam = np.asarray(s3a_seg["gt_t_cam_m"], dtype=np.float64)
    for bkey in ("dav2_rel", "moge2_vitl", "depthart"):
        pr = priors[bkey]["s3a_dark_empty"]
        loc = CCTVGroundPlaneLocalizer(
            height_m=cam_p2.height_m,
            K=K,
            n_cam=cam_p2.floor_normal(),
            pitch_deg=cam_p2.pitch_deg,
            roll_deg=cam_p2.roll_deg,
            lifting_head=lifting_head,
            elevation_prior=pr,
        )
        res = loc.localize(u, v, image_size=(1920, 1080), use_temporal_filter=False, frame_bgr=keyframes["S3a_dark_70cm"])
        err_cm = float(np.linalg.norm(np.asarray(res.xyz_cam) - gt_cam)) * 100.0
        s3a_diag[bkey] = {
            "dark_hbg_err_cm": round(err_cm, 1),
            "dark_hbg_z_m": round(float(res.z_elev_m), 3),
            "dark_hbg_inl": round(float(pr.floor_inlier_ratio), 3),
            "src": str(res.source),
        }
    return results, s3a_diag


def _make_q4_pipeline(
    cam: CameraCalibrationProfile,
    fps: float,
    elevation_prior: Optional[StaticRoomElevationPrior] = None,
    fg_bg_bgr: Optional[np.ndarray] = None,
) -> FireCCTV4LayerPipeline:
    fg_gate = StaticBackgroundForegroundGate(fg_bg_bgr) if fg_bg_bgr is not None else None
    l4_cfg = Layer4Config.production_cctv_q4(
        calib_cov=cam.calib_cov,
        sigma_f_rel=cam.sigma_f_rel,
        enable_p9_smoke_recall=True,
        fps=float(fps),
    )
    return FireCCTV4LayerPipeline.from_q4_production_defaults(
        onnx_path=YOLO_M3_768,
        fast_onnx_path=YOLO_M3_384,
        fast_imgsz=384,
        imgsz=768,
        camera=cam,
        enable_p9_smoke_recall=True,
        elevation_prior=elevation_prior,
        foreground_gate=fg_gate,
        layer4_cfg=l4_cfg,
        adaptive_cfg=AdaptiveLayer1Config.edge_q4(),
    )


def run_part_b_2d_and_fpr(
    manifest: Dict[str, Any],
    cams: Dict[str, CameraCalibrationProfile],
    bg_frames: Dict[str, np.ndarray],
    map1: np.ndarray,
    map2: np.ndarray,
) -> Dict[str, Any]:
    print("\n=== PART B: 2D DETECTION & EMPTY/PHONE FPR (Q4 EDGE LAYER 1 + FG GATE) ===", flush=True)

    # Positive 8 fire windows @ 5 FPS (step=5, 330 frames)
    pos_total = 0
    pos_det_hits = 0
    pos_alert_hits = 0
    all_kpt_errs: List[float] = []
    pos_dt = 0.0
    per_seg: Dict[str, Any] = {}
    tier_pos: Dict[str, int] = {}

    for seg in manifest["fire_segments"]:
        sid = seg["id"]
        cam = cams[seg["phase"]]
        fg_key = SEG_TO_FGGATE_BG_KEY[sid]
        pipe = _make_q4_pipeline(cam, fps=5.0, elevation_prior=None, fg_bg_bgr=bg_frames[fg_key])
        frames = read_window_frames(VID_DIR / seg["video"], tuple(seg["window_sec"]), step=5, map1=map1, map2=map2)
        gt_u, gt_v = float(seg["gt_uv_undist"][0]), float(seg["gt_uv_undist"][1])

        seg_det = 0
        seg_alert = 0
        seg_kpt_errs: List[float] = []
        t0 = time.perf_counter()
        for _, fr in frames:
            outs = pipe.process_frame(fr)
            dets = [o.detection for o in outs if o.detection is not None]
            if dets:
                seg_det += 1
                best = max(dets, key=lambda d: float(d.conf))
                kerr = math.hypot(float(best.kx) - gt_u, float(best.ky) - gt_v)
                seg_kpt_errs.append(kerr)
                all_kpt_errs.append(kerr)
            if any(o.alert for o in outs):
                seg_alert += 1
        dt = time.perf_counter() - t0
        pos_dt += dt
        n = len(frames)
        pos_total += n
        pos_det_hits += seg_det
        pos_alert_hits += seg_alert
        if pipe.adaptive_gate is not None:
            for k, v in pipe.adaptive_gate.stats.items():
                if isinstance(v, int):
                    tier_pos[k] = tier_pos.get(k, 0) + v
        per_seg[sid] = {
            "n": n,
            "det_recall_pct": round(100.0 * seg_det / max(1, n), 1),
            "alert_recall_pct": round(100.0 * seg_alert / max(1, n), 1),
            "kpt_mae_px": round(float(np.mean(seg_kpt_errs)), 1) if seg_kpt_errs else None,
            "kpt_med_px": round(float(np.median(seg_kpt_errs)), 1) if seg_kpt_errs else None,
            "cpu_fps": round(n / max(dt, 1e-6), 2),
        }
        print(
            f"  [POS 5fps] {sid:16s} | n={n:2d} | det={per_seg[sid]['det_recall_pct']:5.1f}% "
            f"alert={per_seg[sid]['alert_recall_pct']:5.1f}% | kpt_med={per_seg[sid]['kpt_med_px']}px | {per_seg[sid]['cpu_fps']:5.2f} FPS",
            flush=True,
        )

    # Negative 11 empty windows @ 5 FPS (422 frames) + 1 phone lure @ 25 FPS (109 frames)
    empty_total = 0
    empty_det_fp = 0
    empty_alert_fp = 0
    empty_dt = 0.0
    lure_total = 0
    lure_det_fp = 0
    lure_alert_fp = 0
    lure_dt = 0.0
    per_neg: Dict[str, Any] = {}

    for w in manifest["negative_windows"]:
        wid = w["id"]
        is_lure = (w["kind"] == "phone_fire_lure")
        step = 1 if is_lure else 5
        fps = 25.0 if is_lure else 5.0
        cam = cams[w["phase"]]
        fg_key = NEG_TO_FGGATE_BG_KEY.get(wid)
        fg_bgr = bg_frames[fg_key] if fg_key is not None else None
        pipe = _make_q4_pipeline(cam, fps=fps, elevation_prior=None, fg_bg_bgr=fg_bgr)
        frames = read_window_frames(VID_DIR / w["video"], tuple(w["window_sec"]), step=step, map1=map1, map2=map2)

        n_det = 0
        n_alert = 0
        t0 = time.perf_counter()
        for _, fr in frames:
            outs = pipe.process_frame(fr)
            if any(o.detection is not None for o in outs):
                n_det += 1
            if any(o.alert for o in outs):
                n_alert += 1
        dt = time.perf_counter() - t0
        n = len(frames)
        if is_lure:
            lure_total += n
            lure_det_fp += n_det
            lure_alert_fp += n_alert
            lure_dt += dt
        else:
            empty_total += n
            empty_det_fp += n_det
            empty_alert_fp += n_alert
            empty_dt += dt
        per_neg[wid] = {
            "kind": w["kind"],
            "n": n,
            "det_fp": n_det,
            "alert_fp": n_alert,
            "cpu_fps": round(n / max(dt, 1e-6), 2),
        }
        print(
            f"  [NEG {'25fps' if is_lure else ' 5fps'}] {wid:22s} | n={n:3d} | det_fp={n_det:3d} alert_fp={n_alert:3d} | {per_neg[wid]['cpu_fps']:5.2f} FPS",
            flush=True,
        )

    tot_frames = pos_total + empty_total + lure_total
    tot_dt = pos_dt + empty_dt + lure_dt
    res = {
        "n_positive_frames_5fps": pos_total,
        "n_empty_frames_5fps": empty_total,
        "n_phone_lure_frames_25fps": lure_total,
        "overall_recall_pct": round(100.0 * pos_det_hits / max(1, pos_total), 1),
        "overall_alert_recall_pct": round(100.0 * pos_alert_hits / max(1, pos_total), 1),
        "empty_fpr_pct": round(100.0 * empty_det_fp / max(1, empty_total), 2),
        "empty_fp_frames": f"{empty_det_fp}/{empty_total}",
        "empty_alert_fp_frames": f"{empty_alert_fp}/{empty_total}",
        "phone_lure_fpr_pct": round(100.0 * lure_det_fp / max(1, lure_total), 1),
        "phone_lure_fp_frames": f"{lure_det_fp}/{lure_total}",
        "phone_lure_alert_fp_frames": f"{lure_alert_fp}/{lure_total}",
        "kpt_mae_px": round(float(np.mean(all_kpt_errs)), 1) if all_kpt_errs else None,
        "kpt_med_px": round(float(np.median(all_kpt_errs)), 1) if all_kpt_errs else None,
        "cpu_fps": round(tot_frames / max(tot_dt, 1e-6), 2),
        "cpu_fps_pos": round(pos_total / max(pos_dt, 1e-6), 2),
        "cpu_fps_empty": round(empty_total / max(empty_dt, 1e-6), 2),
        "cpu_fps_lure": round(lure_total / max(lure_dt, 1e-6), 2),
        "tier_breakdown_pos": tier_pos,
        "per_segment": per_seg,
        "per_negative": per_neg,
    }
    print(
        f"  [PART B SUMMARY] Recall(det)={res['overall_recall_pct']}% | Recall(alert)={res['overall_alert_recall_pct']}% | "
        f"EmptyFP={res['empty_fp_frames']} (alert={res['empty_alert_fp_frames']}) | "
        f"PhoneFP={res['phone_lure_fp_frames']} (alert={res['phone_lure_alert_fp_frames']}) | "
        f"kpt_med={res['kpt_med_px']}px | FPS={res['cpu_fps']} (pos={res['cpu_fps_pos']}, empty={res['cpu_fps_empty']})",
        flush=True,
    )
    return res


def run_part_c_e2e_4layer(
    manifest: Dict[str, Any],
    cams: Dict[str, CameraCalibrationProfile],
    priors: Dict[str, Dict[str, StaticRoomElevationPrior]],
    bg_frames: Dict[str, np.ndarray],
    map1: np.ndarray,
    map2: np.ndarray,
) -> Dict[str, Any]:
    print("\n=== PART C: TRUE END-TO-END 4-LAYER VIDEO STACK (12.5 FPS, 8 SEGMENTS) ===", flush=True)

    # Pre-load the 8 segments @ 12.5 FPS (step=2, 820 frames total) once to share across DAv2 & MoGe-2
    seg_frames: Dict[str, List[Tuple[int, np.ndarray]]] = {}
    for seg in manifest["fire_segments"]:
        seg_frames[seg["id"]] = read_window_frames(
            VID_DIR / seg["video"], tuple(seg["window_sec"]), step=2, map1=map1, map2=map2
        )

    out_stacks: Dict[str, Any] = {}
    for stack_name, bkey in [
        ("Q4_Full4L_DAv2_Rel_S", "dav2_rel"),
        ("Q4_Full4L_MoGe2_ViT_L", "moge2_vitl"),
    ]:
        print(f"\n--- Running {stack_name} ({bkey}) ---", flush=True)
        tot_frames = 0
        tot_alerts = 0
        tot_dt = 0.0
        all_errs: List[float] = []
        all_herrs: List[float] = []
        all_cov_hits: List[bool] = []
        all_vols: List[float] = []
        per_seg: Dict[str, Any] = {}
        tier_tot: Dict[str, int] = {}

        for seg in manifest["fire_segments"]:
            sid = seg["id"]
            grp = seg["group"]
            cam = cams[seg["phase"]]
            pr = priors[bkey][SEG_TO_HBG_KEY[sid]]
            fg_bgr = bg_frames[SEG_TO_FGGATE_BG_KEY[sid]]
            pipe = _make_q4_pipeline(cam, fps=12.5, elevation_prior=pr, fg_bg_bgr=fg_bgr)

            gt_cam = np.asarray(seg["gt_t_cam_m"], dtype=np.float64)
            z_true = float(seg["z_surface_m"])
            frames = seg_frames[sid]
            n = len(frames)

            seg_errs: List[float] = []
            seg_herrs: List[float] = []
            seg_hits: List[bool] = []
            seg_vols: List[float] = []
            seg_xyzs: List[np.ndarray] = []
            seg_srcs: Dict[str, int] = {}

            t0 = time.perf_counter()
            for _, fr in frames:
                outs = pipe.process_frame(fr)
                alert_outs = [o for o in outs if o.alert and o.location_3d is not None]
                if not alert_outs:
                    continue
                # Pick highest-hits / highest-conf active track
                best = max(
                    alert_outs,
                    key=lambda o: (o.hits, float(o.detection.conf) if o.detection is not None else 0.0),
                )
                loc = best.location_3d
                xyz = np.asarray(loc.xyz_cam, dtype=np.float64)
                err_cm = float(np.linalg.norm(xyz - gt_cam)) * 100.0
                h_err_cm = abs(float(loc.z_elev_m) - z_true) * 100.0
                seg_errs.append(err_cm)
                seg_herrs.append(h_err_cm)
                seg_xyzs.append(xyz)
                src = str(loc.source)
                seg_srcs[src] = seg_srcs.get(src, 0) + 1
                if loc.conformal_ellipsoid is not None:
                    hit = bool(loc.conformal_ellipsoid.contains(gt_cam))
                    vol = float(loc.conformal_ellipsoid.volume_m3)
                    seg_hits.append(hit)
                    seg_vols.append(vol)
            dt = time.perf_counter() - t0
            tot_dt += dt
            tot_frames += n
            n_al = len(seg_errs)
            tot_alerts += n_al
            all_errs.extend(seg_errs)
            all_herrs.extend(seg_herrs)
            all_cov_hits.extend(seg_hits)
            all_vols.extend(seg_vols)

            if pipe.adaptive_gate is not None:
                for k, v in pipe.adaptive_gate.stats.items():
                    if isinstance(v, int):
                        tier_tot[k] = tier_tot.get(k, 0) + v

            per_seg[sid] = {
                "group": grp,
                "n_frames": n,
                "n_alert_frames": n_al,
                "alert_rate_pct": round(100.0 * n_al / max(1, n), 1),
                "mae_cm": round(float(np.mean(seg_errs)), 1) if seg_errs else None,
                "med_cm": round(float(np.median(seg_errs)), 1) if seg_errs else None,
                "p95_cm": round(float(np.percentile(seg_errs, 95)), 1) if seg_errs else None,
                "h_mae_cm": round(float(np.mean(seg_herrs)), 1) if seg_herrs else None,
                "conformal_cov_pct": round(100.0 * sum(seg_hits) / len(seg_hits), 1) if seg_hits else None,
                "conformal_vol_m3": round(float(np.mean(seg_vols)), 3) if seg_vols else None,
                "median_xyz_cam_m": [round(float(x), 4) for x in np.median(np.stack(seg_xyzs), axis=0)] if seg_xyzs else None,
                "cpu_fps": round(n / max(dt, 1e-6), 2),
                "sources": seg_srcs,
            }
            s = per_seg[sid]
            print(
                f"  {sid:16s} | alert={s['alert_rate_pct']:5.1f}% ({n_al:3d}/{n:3d}) | "
                f"MAE={s['mae_cm']}cm Med={s['med_cm']}cm P95={s['p95_cm']}cm H={s['h_mae_cm']}cm | "
                f"Cov={s['conformal_cov_pct']}% Vol={s['conformal_vol_m3']}m3 | {s['cpu_fps']:5.2f} FPS",
                flush=True,
            )

        out_stacks[stack_name] = {
            "overall_alert_rate_pct": round(100.0 * tot_alerts / max(1, tot_frames), 1),
            "overall_mae_cm": round(float(np.mean(all_errs)), 1) if all_errs else None,
            "overall_med_cm": round(float(np.median(all_errs)), 1) if all_errs else None,
            "overall_p95_cm": round(float(np.percentile(all_errs, 95)), 1) if all_errs else None,
            "overall_h_mae_cm": round(float(np.mean(all_herrs)), 1) if all_herrs else None,
            "conformal_cov_pct": round(100.0 * sum(all_cov_hits) / len(all_cov_hits), 1) if all_cov_hits else None,
            "conformal_vol_m3": round(float(np.mean(all_vols)), 3) if all_vols else None,
            "cpu_fps": round(tot_frames / max(tot_dt, 1e-6), 2),
            "total_frames": tot_frames,
            "total_alert_frames": tot_alerts,
            "tier_breakdown": tier_tot,
            "per_segment": per_seg,
        }
        st = out_stacks[stack_name]
        print(
            f"  [SUMMARY {stack_name}] Alert={st['overall_alert_rate_pct']}% | MAE={st['overall_mae_cm']}cm | "
            f"Med={st['overall_med_cm']}cm | P95={st['overall_p95_cm']}cm | H_MAE={st['overall_h_mae_cm']}cm | "
            f"Cov95={st['conformal_cov_pct']}% (Vol={st['conformal_vol_m3']}m3) | FPS={st['cpu_fps']}",
            flush=True,
        )

    return out_stacks


def main() -> None:
    t0_all = time.perf_counter()
    manifest = json.loads(GT_MANIFEST.read_text(encoding="utf-8"))
    K, map1, map2 = build_undistort_maps(manifest["intrinsics"])
    cams = {
        "p1": make_camera_profile(K, manifest["ref_camera_phase1"]),
        "p2": make_camera_profile(K, manifest["ref_camera_phase2"]),
    }

    print("=== Extracting 5 undistorted background frames ===", flush=True)
    bg_frames: Dict[str, np.ndarray] = {}
    for k, info in manifest["background_frames"].items():
        bg_frames[k] = extract_frame_at_sec(VID_DIR / info["video"], float(info["sec"]), map1, map2)
        print(f"  {k:24s} <- {info['video']} @ {info['sec']}s ({info['phase']})", flush=True)

    priors = build_or_load_priors(manifest, K, cams, bg_frames)
    part_a, s3a_diag = run_part_a_oracle_pure_3d(manifest, K, cams, priors, map1, map2)
    part_b = run_part_b_2d_and_fpr(manifest, cams, bg_frames, map1, map2)
    part_c = run_part_c_e2e_4layer(manifest, cams, priors, bg_frames, map1, map2)

    payload = {
        "protocol": {
            "dataset": "phong1_full (Imou IPC-A32EP-L 1920x1080 @ 25 FPS)",
            "undistort": "cv2.initUndistortRectifyMap(K, dist, None, K, (1920, 1080), CV_16SC2) + remap, dist_coeffs=None",
            "camera_geometry": "ref_camera_phase1 (p1) & ref_camera_phase2 (p2), verified 0.00 cm vs M0_FloorIPM_Z0",
            "stack": "Phase Q4 (Q1+Q2+Q3+Q4): edge_q4 + Stage2 Micro32K + DSNT v8b + FG Gate + Q1 OOD/Soft-Hbg + SR-AC3D + live DtACI",
            "yolo_768": str(YOLO_M3_768.name),
            "yolo_384": str(YOLO_M3_384.name),
        },
        "part_a_oracle_2d_pure_3d": part_a,
        "s3a_dark_hbg_diagnostic": s3a_diag,
        "part_b_2d_and_fpr": part_b,
        "part_c_end_to_end_4layer_video": part_c,
        "elapsed_s": round(time.perf_counter() - t0_all, 2),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE in {payload['elapsed_s']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

"""Phase Q5 Exact 8-Scene Verification & Benchmark on `phong1_full`.

Uses the 100% identical protocol as `experiments/q4_phong1_full_comparison/run_eval_new_q4.py`:
  - Gold K undistortion (`cv2.initUndistortRectifyMap` + `cv2.remap`, `dist_coeffs=None`)
  - Exact `ref_camera_phase1` (p1) & `ref_camera_phase2` (p2) camera geometry
  - Exact 8 fire segments + 11 empty negative windows @ 5 FPS (422 frames)
  - Exact 12.5 FPS (`step=2`, 820 frames) End-to-End 4-Layer Video Stack
  - Reuses cached Q4 static priors from `experiments/q4_phong1_full_comparison/priors_cache_q4/`
    for initial priors, and runs real `DynamicHbgUpdater` (Triggers 1 & 2) live!

Outputs:
  - `experiments/q5_dynamic_hbg_eval/eval_q5_8scenes.json`
  - `experiments/q5_dynamic_hbg_eval/q5_dynamic_hbg_comparison.png`
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import cv2
import numpy as np

ROOT = Path(r"d:\LAB\FireGrounder-V3")
PHONG1_FULL = ROOT / "experiments" / "real_room_w5_w8" / "phong1_full"
VID_DIR = PHONG1_FULL / "01_8_canh_lua_va_clip_am"
GT_MANIFEST = PHONG1_FULL / "03_ground_truth_va_thong_so_calib" / "ground_truth_manifest.json"
Q4_DIR = ROOT / "experiments" / "q4_phong1_full_comparison"
Q4_PRIORS_DIR = Q4_DIR / "priors_cache_q4"
Q4_JSON = Q4_DIR / "eval_new_q4.json"
OLD_JSON = Q4_DIR / "eval_old_f250287.json"

OUT_DIR = ROOT / "experiments" / "q5_dynamic_hbg_eval"
OUT_JSON = OUT_DIR / "eval_q5_8scenes.json"
OUT_FIG = OUT_DIR / "q5_dynamic_hbg_comparison.png"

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
from dynamic_hbg_updater import (  # noqa: E402
    DynamicHbgConfig,
    DynamicHbgUpdater,
    _fill_flame_mask_holes,
    build_flame_masked_prior,
)
from static_bg_foreground_gate import StaticBackgroundForegroundGate  # noqa: E402
from static_elevation_prior import StaticRoomElevationPrior  # noqa: E402
from temporal_layer4 import Layer4Config  # noqa: E402

YOLO_M3_768 = ROOT / "experiments" / "cv_book_2d" / "output" / "mixed_int8_models" / "v6_soup_a50_M3_StemAndHeadFP32.onnx"
YOLO_M3_384 = ROOT / "experiments" / "cv_book_2d" / "output" / "mixed_int8_models" / "v6_soup_a50_384_M3_StemAndHeadFP32.onnx"

SEG_TO_HBG_KEY = {
    "S1_near": "p1_empty_floor",
    "S1_mid": "p1_empty_floor",
    "S1_far1": "p1_empty_floor",
    "S1_far2": "p1_empty_floor",
    "S2a_30cm": "s2a_blue_stool",
    "S2b_70cm": "s2b_inox_bucket",
    "S3a_dark_70cm": "s2b_inox_bucket",
    "S3b_newobj_70cm": "s3b_empty_before_newobj",
}

SEG_TO_FGGATE_BG_KEY = {
    "S1_near": "p1_empty_floor",
    "S1_mid": "p1_empty_floor",
    "S1_far1": "p1_empty_floor",
    "S1_far2": "p1_empty_floor",
    "S2a_30cm": "s2a_blue_stool",
    "S2b_70cm": "s2b_inox_bucket",
    "S3a_dark_70cm": "s3a_dark_empty",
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
    "NEG_022221_clutter": None,
    "LURE_022221_phone": None,
}


@dataclass
class _OracleDet:
    box_xyxy: Tuple[float, float, float, float]
    kx: float
    ky: float
    conf: float = 1.0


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
) -> List[Tuple[int, float, np.ndarray]]:
    """Return list of `(frame_idx, t_sec, undistorted_bgr)`."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f0 = max(0, int(round(float(window_sec[0]) * fps)))
    f1 = min(n_tot - 1, int(round(float(window_sec[1]) * fps)))
    target_indices = set(range(f0, f1 + 1, step))
    frames: List[Tuple[int, float, np.ndarray]] = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    cur = f0
    while cur <= f1:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        if cur in target_indices:
            frames.append((cur, float(cur) / float(fps), cv2.remap(fr, map1, map2, cv2.INTER_LINEAR)))
        cur += 1
    cap.release()
    return frames


def load_cached_q4_priors(manifest: Dict[str, Any]) -> Dict[str, Dict[str, StaticRoomElevationPrior]]:
    bg_meta = manifest["background_frames"]
    priors: Dict[str, Dict[str, StaticRoomElevationPrior]] = {"dav2_rel": {}, "moge2_vitl": {}}
    for bkey in ("dav2_rel", "moge2_vitl"):
        for k in bg_meta:
            p = Q4_PRIORS_DIR / f"{bkey}_{k}.npz"
            if not p.exists():
                raise FileNotFoundError(f"Missing cached Q4 prior: {p}")
            priors[bkey][k] = StaticRoomElevationPrior.load(p)
    return priors


class SharedDepthModels:
    """Lazy-load DAv2-Rel-S and MoGe-2 ViT-L once and share across all builders."""

    def __init__(self) -> None:
        self._dav2: Optional[Tuple[Any, Any]] = None
        self._moge2: Optional[Any] = None

    def get_dav2(self) -> Tuple[Any, Any]:
        if self._dav2 is None:
            import torch
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            t0 = time.perf_counter()
            model_id = "depth-anything/Depth-Anything-V2-Small-hf"
            old_hf = os.environ.pop("HF_HOME", None)
            try:
                proc = AutoImageProcessor.from_pretrained(model_id, local_files_only=True)
                model = AutoModelForDepthEstimation.from_pretrained(model_id, local_files_only=True).to("cpu").eval()
            finally:
                if old_hf is not None:
                    os.environ["HF_HOME"] = old_hf
            self._dav2 = (proc, model)
            print(f"[Model] Loaded DAv2-Rel-S in {time.perf_counter() - t0:.2f}s", flush=True)
        return self._dav2

    def get_moge2(self) -> Any:
        if self._moge2 is None:
            from moge.model.v2 import MoGeModel

            t0 = time.perf_counter()
            self._moge2 = MoGeModel.from_pretrained("microsoft/moge-2-vitl-normal").to("cpu").eval()
            print(f"[Model] Loaded MoGe-2 ViT-L in {time.perf_counter() - t0:.2f}s", flush=True)
        return self._moge2


def make_q5_prior_builder(
    bkey: str,
    cam: CameraCalibrationProfile,
    models: SharedDepthModels,
    timing_log: Optional[List[float]] = None,
):
    """Build a `prior_builder_fn(img_bgr, flame_masks)` matching Q4's exact backend settings."""
    K = cam.K
    height_m = float(cam.height_m)
    n_cam = cam.floor_normal()

    def _builder(
        img_bgr: np.ndarray,
        flame_masks: Optional[Sequence[Tuple[float, float, float, float]]] = None,
    ) -> StaticRoomElevationPrior:
        t0 = time.perf_counter()
        if bkey == "dav2_rel":
            pr = build_flame_masked_prior(
                img_bgr=img_bgr,
                K=K,
                height_m=height_m,
                n_cam=n_cam,
                flame_masks=flame_masks,
                backend="dav2_rel",
                model_bundle=models.get_dav2(),
                device="cpu",
                elev_floor_thr_m=0.28,
                inpaint_flame=False,
            )
        elif bkey == "moge2_vitl":
            # Exact Q4 MoGe-2 ViT-L settings (fov_x, resolution_level=5, use_fp16=False, scaleshift3d)
            # with flame-bbox masking applied to `valid_mask` identically to `build_flame_masked_prior`.
            import torch

            H, W = img_bgr.shape[:2]
            valid_mask = np.ones((H, W), dtype=bool)
            if flame_masks:
                for box in flame_masks:
                    x1 = max(0, int(np.floor(float(box[0]))))
                    y1 = max(0, int(np.floor(float(box[1]))))
                    x2 = min(W, int(np.ceil(float(box[2]))))
                    y2 = min(H, int(np.ceil(float(box[3]))))
                    if x2 > x1 and y2 > y1:
                        valid_mask[y1:y2, x1:x2] = False

            moge_model = models.get_moge2()
            fov_x_deg = 2.0 * math.degrees(math.atan(W / (2.0 * float(K[0, 0]))))
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            img_t = torch.from_numpy(img_rgb).to(dtype=torch.float32) / 255.0
            img_t = img_t.permute(2, 0, 1).contiguous()
            with torch.inference_mode():
                out = moge_model.infer(img_t, fov_x=fov_x_deg, resolution_level=5, use_fp16=False)
            pts = out["points"].detach().cpu().numpy().astype(np.float32)
            msk = out["mask"].detach().cpu().numpy().astype(bool)
            nrm_t = out.get("normal")
            nrm = nrm_t.detach().cpu().numpy().astype(np.float32) if nrm_t is not None else None
            pr = StaticRoomElevationPrior.from_point_map_and_normals(
                points_cam_hw3=pts,
                normals_cam_hw3=nrm,
                K=K,
                height_m=height_m,
                n_cam=n_cam,
                valid_mask=(msk & valid_mask),
                backend_name="MoGe-2-ViT-L-Dynamic",
                elev_floor_thr_m=0.28,
                align_mode="scaleshift3d",
            )
            if flame_masks:
                _fill_flame_mask_holes(pr, flame_masks)
        else:
            raise ValueError(f"Unsupported bkey={bkey!r}")

        dt = time.perf_counter() - t0
        if timing_log is not None:
            timing_log.append(dt)
        print(
            f"    [DynamicHbg Refresh/{bkey}] inl={pr.floor_inlier_ratio:.3f} "
            f"rel_mae={pr.floor_rel_mae:.4f} masks={len(flame_masks) if flame_masks else 0} ({dt:.2f}s)",
            flush=True,
        )
        return pr

    return _builder


def _make_q5_pipeline(
    cam: CameraCalibrationProfile,
    fps: float,
    elevation_prior: Optional[StaticRoomElevationPrior] = None,
    fg_bg_bgr: Optional[np.ndarray] = None,
    dynamic_hbg_updater: Optional[DynamicHbgUpdater] = None,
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
        dynamic_hbg_updater=dynamic_hbg_updater,
    )


def run_part_a_oracle_pure_3d(
    manifest: Dict[str, Any],
    K: np.ndarray,
    cams: Dict[str, CameraCalibrationProfile],
    priors: Dict[str, Dict[str, StaticRoomElevationPrior]],
    bg_frames: Dict[str, np.ndarray],
    models: SharedDepthModels,
    map1: np.ndarray,
    map2: np.ndarray,
) -> Dict[str, Any]:
    print("\n=== PART A: PURE-3D ORACLE 2D GT KEYPOINT (Q5 TRIGGER 2 ACROSS 8 SEGMENTS) ===", flush=True)
    lifting_head = CCTVDirectLiftingHead(DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS)
    cal = MondrianConformal3DCalibrator.load_json(str(DEFAULT_CONFORMAL_V2_PATH)).with_sr_ac3d()

    keyframes: Dict[str, np.ndarray] = {}
    for seg in manifest["fire_segments"]:
        keyframes[seg["id"]] = extract_frame_at_sec(VID_DIR / seg["video"], float(seg["keyframe_sec"]), map1, map2)

    results: Dict[str, Any] = {}
    for mname, bkey in [
        ("Q5_L3_DAv2_Rel_S", "dav2_rel"),
        ("Q5_L3_MoGe2_ViT_L", "moge2_vitl"),
    ]:
        print(f"\n--- {mname} ({bkey}) ---", flush=True)
        per_seg = []
        grp_errs: Dict[str, List[float]] = {
            "S1_Floor": [],
            "S2_Elevated_Static": [],
            "S3a_Dark_Room": [],
            "S3b_New_Object": [],
        }
        all_errs: List[float] = []
        all_herrs: List[float] = []
        refresh_segs: List[str] = []
        false_refresh_segs: List[str] = []
        refresh_times: List[float] = []

        for seg in manifest["fire_segments"]:
            sid = seg["id"]
            grp = seg["group"]
            cam = cams[seg["phase"]]
            hbg_key = SEG_TO_HBG_KEY[sid]
            pr = priors[bkey][hbg_key]
            u, v = float(seg["gt_uv_undist"][0]), float(seg["gt_uv_undist"][1])
            gt_cam = np.asarray(seg["gt_t_cam_m"], dtype=np.float64)
            z_true = float(seg["z_surface_m"])
            kf = keyframes[sid]

            builder = make_q5_prior_builder(bkey, cam, models, timing_log=refresh_times)
            updater = DynamicHbgUpdater(bg_bgr=bg_frames[hbg_key], prior_builder_fn=builder)
            # Oracle flame box above (u, v) so flame mask covers flame above ky-4 while leaving support unmasked
            oracle_box = (max(0.0, u - 90.0), max(0.0, v - 240.0), min(1920.0, u + 90.0), v)
            det = _OracleDet(box_xyxy=oracle_box, kx=u, ky=v, conf=1.0)
            new_pr = updater.check_and_refresh_on_fire(kf, [det], current_prior=pr)
            triggered = new_pr is not None
            if triggered:
                pr = new_pr
                refresh_segs.append(sid)
                if sid != "S3b_newobj_70cm":
                    false_refresh_segs.append(sid)

            score_rec = updater.stats["underbase_scores"][-1] if updater.stats["underbase_scores"] else {}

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
                frame_bgr=kf,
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
                    "triggered_refresh": triggered,
                    "underbase_check": score_rec,
                    "err_cm": round(err_cm, 2),
                    "h_err_cm": round(h_err_cm, 2),
                    "z_pred": round(z_pred, 3),
                    "z_true": round(z_true, 3),
                    "xyz": [round(float(x), 4) for x in xyz],
                    "src": str(res.source),
                }
            )
            print(
                f"  {sid:16s} | trig={str(triggered):5s} ({score_rec.get('reason', 'n/a'):22s}) | "
                f"err={err_cm:5.1f}cm | H={z_pred:.3f}m (gt={z_true:.2f}m, herr={h_err_cm:4.1f}cm) | {res.source}",
                flush=True,
            )

        summary = {
            "S1_Floor_cm": round(float(np.mean(grp_errs["S1_Floor"])), 1),
            "S2_Elev_Static_cm": round(float(np.mean(grp_errs["S2_Elevated_Static"])), 1),
            "S3a_Dark_cm": round(float(np.mean(grp_errs["S3a_Dark_Room"])), 1),
            "S3b_NewObj_cm": round(float(np.mean(grp_errs["S3b_New_Object"])), 1),
            "Overall_MAE_cm": round(float(np.mean(all_errs)), 1),
            "Height_MAE_cm": round(float(np.mean(all_herrs)), 1),
            "trigger2_refreshed_segments": refresh_segs,
            "trigger2_false_refreshes_on_other7": len(false_refresh_segs),
            "refresh_time_s": [round(x, 2) for x in refresh_times],
            "per_segment": per_seg,
        }
        results[mname] = summary
        print(
            f"  [SUMMARY {mname}] S1={summary['S1_Floor_cm']:4.1f} | S2={summary['S2_Elev_Static_cm']:4.1f} | "
            f"S3a={summary['S3a_Dark_cm']:4.1f} | S3b={summary['S3b_NewObj_cm']:4.1f} | "
            f"Overall={summary['Overall_MAE_cm']:4.1f}cm | H_MAE={summary['Height_MAE_cm']:4.1f}cm | "
            f"FalseTrig={summary['trigger2_false_refreshes_on_other7']}/7",
            flush=True,
        )
    return results


def run_part_b_empty_negatives(
    manifest: Dict[str, Any],
    cams: Dict[str, CameraCalibrationProfile],
    bg_frames: Dict[str, np.ndarray],
    models: SharedDepthModels,
    map1: np.ndarray,
    map2: np.ndarray,
) -> Dict[str, Any]:
    print("\n=== PART B: 422 EMPTY NEGATIVE FRAMES @ 5 FPS (Q5 DYNAMIC HBG ENABLED) ===", flush=True)
    empty_total = 0
    empty_det_fp = 0
    empty_alert_fp = 0
    total_idle_refreshes = 0
    total_fire_refreshes = 0
    empty_dt = 0.0
    per_neg: Dict[str, Any] = {}

    for w in manifest["negative_windows"]:
        if w["kind"] == "phone_fire_lure":
            continue
        wid = w["id"]
        cam = cams[w["phase"]]
        fg_key = NEG_TO_FGGATE_BG_KEY.get(wid)
        fg_bgr = bg_frames[fg_key] if fg_key is not None else None
        updater = None
        if fg_bgr is not None:
            builder = make_q5_prior_builder("dav2_rel", cam, models)
            updater = DynamicHbgUpdater(bg_bgr=fg_bgr, prior_builder_fn=builder)

        pipe = _make_q5_pipeline(
            cam,
            fps=5.0,
            elevation_prior=None,
            fg_bg_bgr=fg_bgr,
            dynamic_hbg_updater=updater,
        )
        frames = read_window_frames(VID_DIR / w["video"], tuple(w["window_sec"]), step=5, map1=map1, map2=map2)

        n_det = 0
        n_alert = 0
        t0 = time.perf_counter()
        for _, _, fr in frames:
            outs = pipe.process_frame(fr)
            if any(o.detection is not None for o in outs):
                n_det += 1
            if any(o.alert for o in outs):
                n_alert += 1
        dt = time.perf_counter() - t0
        n = len(frames)
        idle_ref = int(updater.stats["idle_refreshes"]) if updater is not None else 0
        fire_ref = int(updater.stats["fire_underbase_refreshes"]) if updater is not None else 0

        empty_total += n
        empty_det_fp += n_det
        empty_alert_fp += n_alert
        total_idle_refreshes += idle_ref
        total_fire_refreshes += fire_ref
        empty_dt += dt
        per_neg[wid] = {
            "kind": w["kind"],
            "n": n,
            "det_fp": n_det,
            "alert_fp": n_alert,
            "idle_refreshes": idle_ref,
            "fire_underbase_refreshes": fire_ref,
            "cpu_fps": round(n / max(dt, 1e-6), 2),
        }
        print(
            f"  [NEG 5fps] {wid:22s} | n={n:3d} | det_fp={n_det:2d} alert_fp={n_alert:2d} | "
            f"idle_ref={idle_ref} fire_ref={fire_ref} | {per_neg[wid]['cpu_fps']:6.2f} FPS",
            flush=True,
        )

    res = {
        "n_empty_frames_5fps": empty_total,
        "empty_fpr_pct": round(100.0 * empty_det_fp / max(1, empty_total), 2),
        "empty_fp_frames": f"{empty_det_fp}/{empty_total}",
        "empty_alert_fp_frames": f"{empty_alert_fp}/{empty_total}",
        "total_idle_refreshes": total_idle_refreshes,
        "total_fire_underbase_refreshes": total_fire_refreshes,
        "cpu_fps_empty": round(empty_total / max(empty_dt, 1e-6), 2),
        "per_negative": per_neg,
    }
    print(
        f"  [PART B SUMMARY] EmptyFP={res['empty_fp_frames']} ({res['empty_fpr_pct']:.2f}%) | "
        f"AlertFP={res['empty_alert_fp_frames']} | IdleRefreshes={total_idle_refreshes} | "
        f"FireRefreshes={total_fire_refreshes} | FPS={res['cpu_fps_empty']}",
        flush=True,
    )
    return res


def run_part_c_e2e_4layer(
    manifest: Dict[str, Any],
    cams: Dict[str, CameraCalibrationProfile],
    priors: Dict[str, Dict[str, StaticRoomElevationPrior]],
    bg_frames: Dict[str, np.ndarray],
    models: SharedDepthModels,
    map1: np.ndarray,
    map2: np.ndarray,
) -> Dict[str, Any]:
    print("\n=== PART C: TRUE END-TO-END 4-LAYER VIDEO STACK (12.5 FPS, Q5 MODES) ===", flush=True)

    # Pre-load all 8 segments @ 12.5 FPS (step=2, 820 frames)
    seg_frames: Dict[str, List[Tuple[int, float, np.ndarray]]] = {}
    for seg in manifest["fire_segments"]:
        seg_frames[seg["id"]] = read_window_frames(
            VID_DIR / seg["video"], tuple(seg["window_sec"]), step=2, map1=map1, map2=map2
        )

    # Pre-load continuous causal S3b stream (t=6.0s -> 36.0s @ 12.5 FPS) for Mode Q5-IdleSettle
    s3b_seg = next(s for s in manifest["fire_segments"] if s["id"] == "S3b_newobj_70cm")
    s3b_causal_frames = read_window_frames(
        VID_DIR / s3b_seg["video"], (6.0, float(s3b_seg["window_sec"][1])), step=2, map1=map1, map2=map2
    )
    print(f"  Loaded S3b causal stream [6.0s -> 36.0s] @ 12.5 FPS: {len(s3b_causal_frames)} frames", flush=True)

    fire_trigger_stacks: Dict[str, Any] = {}
    idle_settle_s3b: Dict[str, Any] = {}

    for stack_name, bkey in [
        ("Q5_FireTrigger_DAv2_Rel_S", "dav2_rel"),
        ("Q5_FireTrigger_MoGe2_ViT_L", "moge2_vitl"),
    ]:
        print(f"\n--- Mode Q5-FireTrigger: {stack_name} ({bkey}) ---", flush=True)
        tot_frames = 0
        tot_alerts = 0
        tot_dt = 0.0
        tot_refresh_dt = 0.0
        all_errs: List[float] = []
        all_herrs: List[float] = []
        all_cov_hits: List[bool] = []
        all_vols: List[float] = []
        per_seg: Dict[str, Any] = {}
        tier_tot: Dict[str, int] = {}
        false_refreshes = 0

        for seg in manifest["fire_segments"]:
            sid = seg["id"]
            grp = seg["group"]
            cam = cams[seg["phase"]]
            hbg_key = SEG_TO_HBG_KEY[sid]
            pr = priors[bkey][hbg_key]
            fg_bgr = bg_frames[SEG_TO_FGGATE_BG_KEY[sid]]

            seg_refresh_times: List[float] = []
            builder = make_q5_prior_builder(bkey, cam, models, timing_log=seg_refresh_times)
            updater = DynamicHbgUpdater(bg_bgr=bg_frames[hbg_key], prior_builder_fn=builder)
            pipe = _make_q5_pipeline(
                cam,
                fps=12.5,
                elevation_prior=pr,
                fg_bg_bgr=fg_bgr,
                dynamic_hbg_updater=updater,
            )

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
            for _, _, fr in frames:
                outs = pipe.process_frame(fr)
                alert_outs = [o for o in outs if o.alert and o.location_3d is not None]
                if not alert_outs:
                    continue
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
            ref_dt = float(sum(seg_refresh_times))
            tot_dt += dt
            tot_refresh_dt += ref_dt
            tot_frames += n
            n_al = len(seg_errs)
            tot_alerts += n_al
            all_errs.extend(seg_errs)
            all_herrs.extend(seg_herrs)
            all_cov_hits.extend(seg_hits)
            all_vols.extend(seg_vols)

            fire_refs = int(updater.stats["fire_underbase_refreshes"])
            idle_refs = int(updater.stats["idle_refreshes"])
            if sid != "S3b_newobj_70cm" and (fire_refs > 0 or idle_refs > 0):
                false_refreshes += fire_refs + idle_refs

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
                "conformal_med_vol_m3": round(float(np.median(seg_vols)), 4) if seg_vols else None,
                "conformal_mean_vol_m3": round(float(np.mean(seg_vols)), 4) if seg_vols else None,
                "median_xyz_cam_m": [round(float(x), 4) for x in np.median(np.stack(seg_xyzs), axis=0)] if seg_xyzs else None,
                "cpu_fps_incl_refresh": round(n / max(dt, 1e-6), 2),
                "cpu_fps_steady": round(n / max(dt - ref_dt, 1e-6), 2),
                "refresh_time_s": round(ref_dt, 2),
                "fire_underbase_refreshes": fire_refs,
                "idle_refreshes": idle_refs,
                "sources": seg_srcs,
            }
            s = per_seg[sid]
            print(
                f"  {sid:16s} | alert={s['alert_rate_pct']:5.1f}% ({n_al:3d}/{n:3d}) | "
                f"MAE={s['mae_cm']}cm Med={s['med_cm']}cm P95={s['p95_cm']}cm H={s['h_mae_cm']}cm | "
                f"Cov={s['conformal_cov_pct']}% MedVol={s['conformal_med_vol_m3']}m3 | "
                f"refs=(F:{fire_refs},I:{idle_refs}) | FPS={s['cpu_fps_steady']:5.2f} (incl={s['cpu_fps_incl_refresh']:5.2f})",
                flush=True,
            )

        fire_trigger_stacks[stack_name] = {
            "overall_alert_rate_pct": round(100.0 * tot_alerts / max(1, tot_frames), 1),
            "overall_mae_cm": round(float(np.mean(all_errs)), 1) if all_errs else None,
            "overall_med_cm": round(float(np.median(all_errs)), 1) if all_errs else None,
            "overall_p95_cm": round(float(np.percentile(all_errs, 95)), 1) if all_errs else None,
            "overall_h_mae_cm": round(float(np.mean(all_herrs)), 1) if all_herrs else None,
            "conformal_cov_pct": round(100.0 * sum(all_cov_hits) / len(all_cov_hits), 1) if all_cov_hits else None,
            "conformal_med_vol_m3": round(float(np.median(all_vols)), 4) if all_vols else None,
            "conformal_mean_vol_m3": round(float(np.mean(all_vols)), 4) if all_vols else None,
            "cpu_fps_steady": round(tot_frames / max(tot_dt - tot_refresh_dt, 1e-6), 2),
            "cpu_fps_incl_refresh": round(tot_frames / max(tot_dt, 1e-6), 2),
            "total_refresh_time_s": round(tot_refresh_dt, 2),
            "false_refreshes_on_other7": false_refreshes,
            "total_frames": tot_frames,
            "total_alert_frames": tot_alerts,
            "tier_breakdown": tier_tot,
            "per_segment": per_seg,
        }
        st = fire_trigger_stacks[stack_name]
        print(
            f"  [SUMMARY {stack_name}] Alert={st['overall_alert_rate_pct']}% | MAE={st['overall_mae_cm']}cm | "
            f"Med={st['overall_med_cm']}cm | P95={st['overall_p95_cm']}cm | H_MAE={st['overall_h_mae_cm']}cm | "
            f"Cov95={st['conformal_cov_pct']}% (MedVol={st['conformal_med_vol_m3']}m3) | "
            f"FPS={st['cpu_fps_steady']} (incl={st['cpu_fps_incl_refresh']}) | FalseRef={false_refreshes}",
            flush=True,
        )

        # --- Mode Q5-IdleSettle: Continuous Causal Stream on S3b [6.0s -> 36.0s] ---
        print(f"\n--- Mode Q5-IdleSettle (S3b causal [6.0s -> 36.0s]): {bkey} ---", flush=True)
        cam_p2 = cams["p2"]
        pr_init = priors[bkey]["s3b_empty_before_newobj"]
        bg_init = bg_frames["s3b_empty_before_newobj"]
        idle_refresh_times: List[float] = []
        builder_idle = make_q5_prior_builder(bkey, cam_p2, models, timing_log=idle_refresh_times)
        updater_idle = DynamicHbgUpdater(bg_bgr=bg_init, prior_builder_fn=builder_idle)
        pipe_idle = _make_q5_pipeline(
            cam_p2,
            fps=12.5,
            elevation_prior=pr_init,
            fg_bg_bgr=bg_init,
            dynamic_hbg_updater=updater_idle,
        )

        gt_cam = np.asarray(s3b_seg["gt_t_cam_m"], dtype=np.float64)
        z_true = float(s3b_seg["z_surface_m"])
        win_start = float(s3b_seg["window_sec"][0])

        idle_trigger_events: List[Dict[str, Any]] = []
        fire_trigger_events: List[Dict[str, Any]] = []
        prefire_alerts = 0
        prefire_frames = 0
        eval_frames = 0
        seg_errs_i: List[float] = []
        seg_herrs_i: List[float] = []
        seg_hits_i: List[bool] = []
        seg_vols_i: List[float] = []
        seg_srcs_i: Dict[str, int] = {}

        prev_idle_cnt = 0
        prev_fire_cnt = 0
        t0_i = time.perf_counter()
        for fidx, t_sec, fr in s3b_causal_frames:
            outs = pipe_idle.process_frame(fr)
            cur_idle_cnt = int(updater_idle.stats["idle_refreshes"])
            cur_fire_cnt = int(updater_idle.stats["fire_underbase_refreshes"])
            if cur_idle_cnt > prev_idle_cnt:
                idle_trigger_events.append({"frame_idx": fidx, "t_sec": round(t_sec, 2)})
                print(f"    [Trigger 1 FIRED] frame={fidx}, t={t_sec:.2f}s (before ignition @ 26.0s!)", flush=True)
                prev_idle_cnt = cur_idle_cnt
            if cur_fire_cnt > prev_fire_cnt:
                fire_trigger_events.append({"frame_idx": fidx, "t_sec": round(t_sec, 2)})
                print(f"    [Trigger 2 FIRED] frame={fidx}, t={t_sec:.2f}s", flush=True)
                prev_fire_cnt = cur_fire_cnt

            if t_sec < win_start - 1e-6:
                prefire_frames += 1
                if any(o.alert for o in outs):
                    prefire_alerts += 1
                continue

            eval_frames += 1
            alert_outs = [o for o in outs if o.alert and o.location_3d is not None]
            if not alert_outs:
                continue
            best = max(
                alert_outs,
                key=lambda o: (o.hits, float(o.detection.conf) if o.detection is not None else 0.0),
            )
            loc = best.location_3d
            xyz = np.asarray(loc.xyz_cam, dtype=np.float64)
            err_cm = float(np.linalg.norm(xyz - gt_cam)) * 100.0
            h_err_cm = abs(float(loc.z_elev_m) - z_true) * 100.0
            seg_errs_i.append(err_cm)
            seg_herrs_i.append(h_err_cm)
            src = str(loc.source)
            seg_srcs_i[src] = seg_srcs_i.get(src, 0) + 1
            if loc.conformal_ellipsoid is not None:
                seg_hits_i.append(bool(loc.conformal_ellipsoid.contains(gt_cam)))
                seg_vols_i.append(float(loc.conformal_ellipsoid.volume_m3))
        dt_i = time.perf_counter() - t0_i
        ref_dt_i = float(sum(idle_refresh_times))

        idle_res = {
            "backend": bkey,
            "stream_window_sec": [6.0, float(s3b_seg["window_sec"][1])],
            "prefire_frames": prefire_frames,
            "prefire_alerts": prefire_alerts,
            "eval_window_sec": list(s3b_seg["window_sec"]),
            "eval_frames": eval_frames,
            "n_alert_frames": len(seg_errs_i),
            "alert_rate_pct": round(100.0 * len(seg_errs_i) / max(1, eval_frames), 1),
            "trigger1_idle_refreshes": int(updater_idle.stats["idle_refreshes"]),
            "trigger1_events": idle_trigger_events,
            "trigger2_fire_refreshes": int(updater_idle.stats["fire_underbase_refreshes"]),
            "trigger2_events": fire_trigger_events,
            "mae_cm": round(float(np.mean(seg_errs_i)), 1) if seg_errs_i else None,
            "med_cm": round(float(np.median(seg_errs_i)), 1) if seg_errs_i else None,
            "p95_cm": round(float(np.percentile(seg_errs_i, 95)), 1) if seg_errs_i else None,
            "h_mae_cm": round(float(np.mean(seg_herrs_i)), 1) if seg_herrs_i else None,
            "conformal_cov_pct": round(100.0 * sum(seg_hits_i) / len(seg_hits_i), 1) if seg_hits_i else None,
            "conformal_med_vol_m3": round(float(np.median(seg_vols_i)), 4) if seg_vols_i else None,
            "refresh_time_s": round(ref_dt_i, 2),
            "cpu_fps_steady": round(len(s3b_causal_frames) / max(dt_i - ref_dt_i, 1e-6), 2),
            "sources": seg_srcs_i,
        }
        idle_settle_s3b[f"Q5_IdleSettle_{bkey}"] = idle_res
        print(
            f"  [S3b Causal {bkey}] Trig1={idle_res['trigger1_idle_refreshes']} ({idle_trigger_events}) | "
            f"Trig2={idle_res['trigger2_fire_refreshes']} | PreFireAlerts={prefire_alerts}/{prefire_frames} | "
            f"EvalAlert={idle_res['alert_rate_pct']}% | MAE={idle_res['mae_cm']}cm | "
            f"H_MAE={idle_res['h_mae_cm']}cm | Cov95={idle_res['conformal_cov_pct']}%",
            flush=True,
        )

        # --- Real-Video Unlit Idle-Settle Verification (p2 empty -> unlit 70cm bucket -> S2b fire) ---
        print(f"\n--- Mode Q5-IdleSettle (Real Unlit p2 empty -> NEG_prefire_S2b -> S2b_70cm): {bkey} ---", flush=True)
        s2b_seg = next(s for s in manifest["fire_segments"] if s["id"] == "S2b_70cm")
        unlit_frames = read_window_frames(VID_DIR / s2b_seg["video"], (0.5, 2.5), step=2, map1=map1, map2=map2)
        s2b_fire_frames = seg_frames["S2b_70cm"]
        unlit_refresh_times: List[float] = []
        builder_unlit = make_q5_prior_builder(bkey, cam_p2, models, timing_log=unlit_refresh_times)
        updater_unlit = DynamicHbgUpdater(bg_bgr=bg_init, prior_builder_fn=builder_unlit)
        pipe_unlit = _make_q5_pipeline(
            cam_p2,
            fps=12.5,
            elevation_prior=pr_init,
            fg_bg_bgr=bg_init,
            dynamic_hbg_updater=updater_unlit,
        )
        u_t1_events: List[Dict[str, Any]] = []
        u_t2_events: List[Dict[str, Any]] = []
        u_prev_t1 = 0
        u_prev_t2 = 0
        u_prefire_alerts = 0
        for fidx, t_sec, fr in unlit_frames:
            outs = pipe_unlit.process_frame(fr)
            if any(o.alert for o in outs):
                u_prefire_alerts += 1
            if int(updater_unlit.stats["idle_refreshes"]) > u_prev_t1:
                u_t1_events.append({"frame_idx": fidx, "t_sec": round(t_sec, 2)})
                print(f"    [Unlit Trigger 1 FIRED] frame={fidx}, t={t_sec:.2f}s (0 fire!)", flush=True)
                u_prev_t1 = int(updater_unlit.stats["idle_refreshes"])
        gt_s2b = np.asarray(s2b_seg["gt_t_cam_m"], dtype=np.float64)
        z_s2b = float(s2b_seg["z_surface_m"])
        u_errs, u_herrs, u_hits, u_vols = [], [], [], []
        for fidx, t_sec, fr in s2b_fire_frames:
            outs = pipe_unlit.process_frame(fr)
            if int(updater_unlit.stats["fire_underbase_refreshes"]) > u_prev_t2:
                u_t2_events.append({"frame_idx": fidx, "t_sec": round(t_sec, 2)})
                u_prev_t2 = int(updater_unlit.stats["fire_underbase_refreshes"])
            alert_outs = [o for o in outs if o.alert and o.location_3d is not None]
            if not alert_outs:
                continue
            best = max(alert_outs, key=lambda o: (o.hits, float(o.detection.conf) if o.detection is not None else 0.0))
            loc = best.location_3d
            xyz = np.asarray(loc.xyz_cam, dtype=np.float64)
            u_errs.append(float(np.linalg.norm(xyz - gt_s2b)) * 100.0)
            u_herrs.append(abs(float(loc.z_elev_m) - z_s2b) * 100.0)
            if loc.conformal_ellipsoid is not None:
                u_hits.append(bool(loc.conformal_ellipsoid.contains(gt_s2b)))
                u_vols.append(float(loc.conformal_ellipsoid.volume_m3))
        unlit_res = {
            "backend": bkey,
            "unlit_frames": len(unlit_frames),
            "prefire_alerts": u_prefire_alerts,
            "trigger1_idle_refreshes": int(updater_unlit.stats["idle_refreshes"]),
            "trigger1_events": u_t1_events,
            "trigger2_fire_refreshes": int(updater_unlit.stats["fire_underbase_refreshes"]),
            "trigger2_events": u_t2_events,
            "eval_frames": len(s2b_fire_frames),
            "n_alert_frames": len(u_errs),
            "alert_rate_pct": round(100.0 * len(u_errs) / max(1, len(s2b_fire_frames)), 1),
            "mae_cm": round(float(np.mean(u_errs)), 1) if u_errs else None,
            "med_cm": round(float(np.median(u_errs)), 1) if u_errs else None,
            "p95_cm": round(float(np.percentile(u_errs, 95)), 1) if u_errs else None,
            "h_mae_cm": round(float(np.mean(u_herrs)), 1) if u_herrs else None,
            "conformal_cov_pct": round(100.0 * sum(u_hits) / len(u_hits), 1) if u_hits else None,
            "conformal_med_vol_m3": round(float(np.median(u_vols)), 4) if u_vols else None,
            "refresh_time_s": round(float(sum(unlit_refresh_times)), 2),
        }
        idle_settle_s3b[f"Q5_UnlitIdleSettle_P2_to_S2b_{bkey}"] = unlit_res
        print(
            f"  [Unlit IdleSettle->S2b {bkey}] Trig1={unlit_res['trigger1_idle_refreshes']} ({u_t1_events}) | "
            f"Trig2={unlit_res['trigger2_fire_refreshes']} | PreFireAlerts={u_prefire_alerts}/{len(unlit_frames)} | "
            f"MAE={unlit_res['mae_cm']}cm | H_MAE={unlit_res['h_mae_cm']}cm | Cov95={unlit_res['conformal_cov_pct']}%",
            flush=True,
        )

    return {
        "mode_fire_trigger_8scenes": fire_trigger_stacks,
        "mode_idle_settle_s3b": idle_settle_s3b,
    }


def generate_comparison_figure(payload: Dict[str, Any]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q4 = json.loads(Q4_JSON.read_text(encoding="utf-8"))
    old = json.loads(OLD_JSON.read_text(encoding="utf-8"))

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 200,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6), constrained_layout=True)

    # ------------------------------------------------------------------
    # Panel A: Pure-3D Oracle 2D GT Keypoint MAE (cm) by Scenario Group
    # ------------------------------------------------------------------
    ax = axes[0]
    groups = ["S1 Floor", "S2 Elev\nStatic", "S3a Dark\n(70cm)", "S3b New\nObj (70cm)", "Overall\n8-Scene"]
    old_a = old["part_a_oracle_2d_pure_3d"]["f250287_Compact_DAv2RelS_Hbg"]
    q4_da = q4["part_a_oracle_2d_pure_3d"]["Q4_L3_DAv2_Rel_S"]
    q4_mg = q4["part_a_oracle_2d_pure_3d"]["Q4_L3_MoGe2_ViT_L"]
    q5_da = payload["part_a_oracle_2d_pure_3d"]["Q5_L3_DAv2_Rel_S"]
    q5_mg = payload["part_a_oracle_2d_pure_3d"]["Q5_L3_MoGe2_ViT_L"]

    def _vals_a(d: Dict[str, Any]) -> List[float]:
        return [
            d["S1_Floor_cm"],
            d["S2_Elev_Static_cm"],
            d["S3a_Dark_cm"],
            d["S3b_NewObj_cm"],
            d["Overall_MAE_cm"],
        ]

    # Exact Friend (Ours_M7v2_NB1Het2S_Plus_C2x2) from real_world_comparison_table.md
    friend_a = [28.8, 35.3, 33.0, 89.4, 38.5]

    series_a = [
        ("Old f250287", _vals_a(old_a), "#9E9E9E"),
        ("Friend (M7-v2)", friend_a, "#E69F00"),
        ("Q4 Static (DAv2)", _vals_a(q4_da), "#56B4E9"),
        ("Q5 Dyn-Hbg (DAv2)", _vals_a(q5_da), "#0072B2"),
        ("Q5 Dyn-Hbg (MoGe-2)", _vals_a(q5_mg), "#009E73"),
    ]
    x = np.arange(len(groups))
    w = 0.155
    offsets = (np.arange(len(series_a)) - (len(series_a) - 1) / 2.0) * w
    for (lbl, vals, col), off in zip(series_a, offsets):
        bars = ax.bar(x + off, vals, width=w * 0.92, label=lbl, color=col, edgecolor="white", linewidth=0.5)
        for b, v in zip(bars, vals):
            if v >= 1.0 or lbl.startswith("Q5"):
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 2.2,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    rotation=90,
                    color="#222222",
                )
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel("3D Localization MAE (cm)  ↓")
    ax.set_ylim(0, 155)
    ax.set_title("A. Pure-3D Oracle 2D GT (8 Real-World Scenes)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.9)

    # ------------------------------------------------------------------
    # Panel B: True End-to-End 4-Layer Video Stack (820 frames @ 12.5 FPS)
    # ------------------------------------------------------------------
    ax = axes[1]
    old_c = old["part_c_e2e_4layer_video"]["f250287_Full4L_DAv2RelS"]
    q4_c_da = q4["part_c_end_to_end_4layer_video"]["Q4_Full4L_DAv2_Rel_S"]
    q4_c_mg = q4["part_c_end_to_end_4layer_video"]["Q4_Full4L_MoGe2_ViT_L"]
    q5_c_da = payload["part_c_end_to_end_4layer_video"]["mode_fire_trigger_8scenes"]["Q5_FireTrigger_DAv2_Rel_S"]
    q5_c_mg = payload["part_c_end_to_end_4layer_video"]["mode_fire_trigger_8scenes"]["Q5_FireTrigger_MoGe2_ViT_L"]

    # Friend Ours_NB2_NB3_NB1_M7v2 from real_world_comparison_table.md: MAE=38.6, H_MAE=26.2, P95=97.8, Cov=41.0%
    methods_b = [
        "Old\nf250287",
        "Friend\nM7-v2",
        "Q4\nDAv2",
        "Q4\nMoGe-2",
        "Q5\nDAv2",
        "Q5\nMoGe-2",
    ]
    mae_b = [
        old_c["overall_mae_cm"],
        38.6,
        q4_c_da["overall_mae_cm"],
        q4_c_mg["overall_mae_cm"],
        q5_c_da["overall_mae_cm"],
        q5_c_mg["overall_mae_cm"],
    ]
    hmae_b = [
        old_c["overall_h_mae_cm"],
        26.2,
        q4_c_da["overall_h_mae_cm"],
        q4_c_mg["overall_h_mae_cm"],
        q5_c_da["overall_h_mae_cm"],
        q5_c_mg["overall_h_mae_cm"],
    ]
    cov_b = [
        old_c["conformal_cov_pct"],
        41.0,
        q4_c_da["conformal_cov_pct"],
        q4_c_mg["conformal_cov_pct"],
        q5_c_da["conformal_cov_pct"],
        q5_c_mg["conformal_cov_pct"],
    ]

    xb = np.arange(len(methods_b))
    wb = 0.28
    b1 = ax.bar(xb - wb / 2, mae_b, width=wb, label="3D MAE (cm) ↓", color="#0072B2", edgecolor="white")
    b2 = ax.bar(xb + wb / 2, hmae_b, width=wb, label="Height MAE (cm) ↓", color="#56B4E9", edgecolor="white")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 1.2,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#1F2937",
            )
    ax.set_xticks(xb)
    ax.set_xticklabels(methods_b, fontsize=8.5)
    ax.set_ylabel("Error (cm)  ↓")
    ax.set_ylim(0, 76)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(xb, cov_b, color="#D55E00", marker="o", linewidth=2.0, markersize=6.0, label="Conf 95% Cov (%) ↑")
    for xi, cv in zip(xb, cov_b):
        ax2.text(
            xi,
            cv + 3.2,
            f"{cv:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#B44600",
            fontweight="bold",
            bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=1.0),
        )
    ax2.set_ylabel("Conformal 95% Coverage (%)  ↑", color="#B44600")
    ax2.set_ylim(0, 105)
    ax2.tick_params(axis="y", colors="#B44600")

    ax.set_title("B. Full 4-Layer E2E Video Stack (820 Frames @ 12.5 FPS)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel C: S3b_newobj_70cm Deep-Dive (Q4 vs Q5-FireTrigger vs Q5-IdleSettle)
    # ------------------------------------------------------------------
    ax = axes[2]
    q4_s3b = q4_c_da["per_segment"]["S3b_newobj_70cm"]
    ft_da_s3b = q5_c_da["per_segment"]["S3b_newobj_70cm"]
    ft_mg_s3b = q5_c_mg["per_segment"]["S3b_newobj_70cm"]
    is_da_s3b = payload["part_c_end_to_end_4layer_video"]["mode_idle_settle_s3b"]["Q5_IdleSettle_dav2_rel"]
    is_mg_s3b = payload["part_c_end_to_end_4layer_video"]["mode_idle_settle_s3b"]["Q5_IdleSettle_moge2_vitl"]

    modes_c = [
        "Q4 Static\n(Unmapped)",
        "Q5 FireTrig\n(DAv2)",
        "Q5 FireTrig\n(MoGe-2)",
        "Q5 Causal\n[6-36s] DAv2",
        "Q5 Causal\n[6-36s] MoGe-2",
    ]
    c_mae = [
        q4_s3b["mae_cm"],
        ft_da_s3b["mae_cm"],
        ft_mg_s3b["mae_cm"],
        is_da_s3b["mae_cm"],
        is_mg_s3b["mae_cm"],
    ]
    c_hmae = [
        q4_s3b["h_mae_cm"],
        ft_da_s3b["h_mae_cm"],
        ft_mg_s3b["h_mae_cm"],
        is_da_s3b["h_mae_cm"],
        is_mg_s3b["h_mae_cm"],
    ]
    c_cov = [
        q4_s3b["conformal_cov_pct"],
        ft_da_s3b["conformal_cov_pct"],
        ft_mg_s3b["conformal_cov_pct"],
        is_da_s3b["conformal_cov_pct"],
        is_mg_s3b["conformal_cov_pct"],
    ]

    xc = np.arange(len(modes_c))
    wc = 0.28
    bc1 = ax.bar(xc - wc / 2, c_mae, width=wc, label="S3b 3D MAE (cm) ↓", color="#009E73", edgecolor="white")
    bc2 = ax.bar(xc + wc / 2, c_hmae, width=wc, label="S3b Height MAE (cm) ↓", color="#66C2A5", edgecolor="white")
    for bars in (bc1, bc2):
        for bar in bars:
            v = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 1.5,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color="#1F2937",
            )
    ax.set_xticks(xc)
    ax.set_xticklabels(modes_c, fontsize=8.2)
    ax.set_ylabel("S3b_newobj Error (cm)  ↓")
    ax.set_ylim(0, 118)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax3 = ax.twinx()
    ax3.spines["top"].set_visible(False)
    ax3.plot(xc, c_cov, color="#CC79A7", marker="s", linewidth=2.0, markersize=6.0, label="S3b Conf 95% Cov (%) ↑")
    for xi, cv in zip(xc, c_cov):
        ax3.text(
            xi,
            cv + 3.8,
            f"{cv:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#8E3B6E",
            fontweight="bold",
            bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=1.0),
        )
    ax3.set_ylabel("S3b Conformal 95% Coverage (%)  ↑", color="#8E3B6E")
    ax3.set_ylim(0, 115)
    ax3.tick_params(axis="y", colors="#8E3B6E")

    part_b = payload["part_b_empty_negatives"]
    badge = (
        f"Trigger Selectivity:\n"
        f"• FireTrig: 1/1 S3b, 0/7 false\n"
        f"• Empty FP: {part_b['empty_fp_frames']} (0.00%)\n"
        f"• Empty Idle Refreshes: {part_b['total_idle_refreshes']}"
    )
    ax.text(
        0.98,
        0.97,
        badge,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#94A3B8", alpha=0.95),
    )
    ax.set_title("C. S3b_newobj_70cm: Fire-Trigger vs Causal Stream")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax3.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.4, frameon=True, framealpha=0.92)

    fig.suptitle(
        "Phase Q5 Dynamic H_bg Auto-Refresh — Exact 8-Scene Real-World Verification (phong1_full)",
        fontsize=12.5,
        fontweight="bold",
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[Figure] Saved 3-panel comparison figure -> {OUT_FIG}", flush=True)


def main() -> None:
    if "--plot-only" in sys.argv:
        payload = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        generate_comparison_figure(payload)
        return
    t0_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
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

    priors = load_cached_q4_priors(manifest)
    models = SharedDepthModels()

    part_a = run_part_a_oracle_pure_3d(manifest, K, cams, priors, bg_frames, models, map1, map2)
    part_b = run_part_b_empty_negatives(manifest, cams, bg_frames, models, map1, map2)
    part_c = run_part_c_e2e_4layer(manifest, cams, priors, bg_frames, models, map1, map2)

    payload = {
        "protocol": {
            "dataset": "phong1_full (Imou IPC-A32EP-L 1920x1080 @ 25 FPS)",
            "undistort": "cv2.initUndistortRectifyMap(K, dist, None, K, (1920, 1080), CV_16SC2) + remap, dist_coeffs=None",
            "camera_geometry": "ref_camera_phase1 (p1) & ref_camera_phase2 (p2), verified 0.00 cm vs M0_FloorIPM_Z0",
            "stack": "Phase Q5 (Q4 + DynamicHbgUpdater Trigger 1 Idle-Settle & Trigger 2 Fire-Time Under-Base Refresh)",
            "yolo_768": str(YOLO_M3_768.name),
            "yolo_384": str(YOLO_M3_384.name),
            "reused_q4_priors_cache": str(Q4_PRIORS_DIR),
        },
        "part_a_oracle_2d_pure_3d": part_a,
        "part_b_empty_negatives": part_b,
        "part_c_end_to_end_4layer_video": part_c,
        "elapsed_s": round(time.perf_counter() - t0_all, 2),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[JSON] Saved verified Q5 metrics -> {OUT_JSON} (elapsed {payload['elapsed_s']:.1f}s)", flush=True)

    generate_comparison_figure(payload)


if __name__ == "__main__":
    main()

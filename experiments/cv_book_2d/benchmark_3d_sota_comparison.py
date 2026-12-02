"""
Fair 3D SOTA Comparison on the exact same 144-frame `synthetic_fire_3d_v3/test.jsonl` split:
  1. Monocular Metric Depth (`Depth-Anything-V2-Metric-Indoor-Small`, zero mesh)
  2. Direct `p_fire` Optical Centroid Floor Projection (demonstrates parallax error without FlameFoot)
  3. Floor-Only Homography / IPM (`FlameFoot` without Layer 3 Lifting Head)
  4. Ours: 4-Layer Mesh-Free (`V6-KD 12ep FP32`, zero domain residual calibration)
  5. Ours: 4-Layer Mesh-Free + `p_fire` Adaptive Bridge (`V6-KD 12ep FP32`)
  6. Ours: 4-Layer Edge INT8 + `p_fire` Adaptive Bridge (`V6-KD 3ep INT8`, 5.00 MB)
  7. Upper Bound: Full Room-Mesh Ray Casting (requires exact 3D CAD `room_mesh.json`)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np

ROOT = Path(r"d:\LAB\FireGrounder-V3")
SAM_ROOT = Path(r"D:\LAB\SAM_Experiment")
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))
sys.path.insert(0, str(SAM_ROOT))

from cctv_4layer_pipeline import CameraCalibrationProfile, FireCCTV4LayerPipeline
from cctv_geometry_3d import CCTVDirectLiftingHead, CCTVGroundPlaneLocalizer, DEFAULT_LIFTING_WEIGHTS
from pfire_bridge import DEFAULT_PFIRE_CORRECTOR_PATH, PFireAdaptiveCorrector, compute_parallel_pfire_branch
from temporal_layer4 import Layer1Detection, Layer4Config, Layer4TemporalEngine
from locator import CameraGeometry
from mesh_loader import load_triangle_mesh

DATASET_3D = SAM_ROOT / "working/synthetic_fire_3d_v3"
V6_FP32 = ROOT / "experiments/cv_book_2d/kaggle_v6_12ep_out/v6_v5init_output/v6_kd_best.onnx"
V6_INT8 = ROOT / "experiments/cv_book_2d/kaggle_v6_v5init_out/v6_v5init_output/v6_kd_best_int8.onnx"
DAV2_JSON = ROOT / "output/zeroshot_metric_3d_test/dav2_metric_indoor_small.json"
OUT_JSON = ROOT / "experiments/cv_book_2d/output/paper_3d_sota_comparison.json"


def summarize_errors(name: str, errs_all: List[float], errs_fl: List[float], errs_el: List[float], lat_3d_ms: float, requires: str) -> Dict:
    arr = np.asarray(errs_all, dtype=np.float64)
    res = {
        "method": name,
        "requires": requires,
        "frames_eval": len(errs_all),
        "all_mae_m": round(float(np.mean(arr)), 3),
        "all_med_m": round(float(np.median(arr)), 3),
        "all_p95_m": round(float(np.percentile(arr, 95)), 3),
        "floor_mae_m": round(float(np.mean(errs_fl)), 3) if errs_fl else None,
        "elev_mae_m": round(float(np.mean(errs_el)), 3) if errs_el else None,
        "within_0_5m_pct": round(float((arr <= 0.5).mean() * 100.0), 1),
        "within_1_0m_pct": round(float((arr <= 1.0).mean() * 100.0), 1),
        "stage3_4_ms": round(lat_3d_ms, 2),
    }
    print(
        f"[{name:42s}] All={res['all_mae_m']:5.3f}m (Med {res['all_med_m']:5.3f}m, P95 {res['all_p95_m']:5.3f}m) | "
        f"Floor={str(res['floor_mae_m']):5s}m | Elev={str(res['elev_mae_m']):5s}m | "
        f"<=0.5m: {res['within_0_5m_pct']:5.1f}% | <=1m: {res['within_1_0m_pct']:5.1f}% | 3D_ms={res['stage3_4_ms']}"
    )
    return res


def main():
    scenes: Dict[str, List[dict]] = {}
    for ln in (DATASET_3D / "test.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            scenes.setdefault(r["scene_id"], []).append(r)
    for sid in scenes:
        scenes[sid].sort(key=lambda r: r["frame_index"])

    # Pre-load images & run V6-12ep FP32 and V6-3ep INT8 ONCE so all 3D methods share identical 2D inputs
    cam_dummy = CameraCalibrationProfile.from_fov(640, 640, 65.0, 2.8, 20.0)
    pipe_fp32 = FireCCTV4LayerPipeline(V6_FP32, cam_dummy, conf_thr=0.50)
    pipe_int8 = FireCCTV4LayerPipeline(V6_INT8, cam_dummy, conf_thr=0.50)

    imgs: Dict[str, np.ndarray] = {}
    dets_fp32: Dict[str, List[Layer1Detection]] = {}
    dets_int8: Dict[str, List[Layer1Detection]] = {}
    for frames in scenes.values():
        for row in frames:
            sid = row["sample_id"]
            img = cv2.imread(str(DATASET_3D / row["image_path"]))
            imgs[sid] = img
            dets_fp32[sid] = pipe_fp32.detect_layer1(img, conf_thr=0.50)
            dets_int8[sid] = pipe_int8.detect_layer1(img, conf_thr=0.50)

    results = []

    # 1. Monocular Metric Depth (Depth-Anything-V2-Metric-Indoor-Small) from exact same 92 visible frames
    if DAV2_JSON.exists():
        dav = json.loads(DAV2_JSON.read_text(encoding="utf-8"))
        d_all = [s["err_3d_K_m"] for s in dav["samples"]]
        d_fl = [s["err_3d_K_m"] for s in dav["samples"] if s["surface"] == "floor"]
        d_el = [s["err_3d_K_m"] for s in dav["samples"] if s["surface"] != "floor"]
        results.append(
            summarize_errors(
                "Depth-Anything-V2 Metric-Indoor (Zero-Shot)",
                d_all, d_fl, d_el,
                dav["summary"]["avg_latency_ms_cpu"],
                "K only (Monocular Metric Depth)",
            )
        )

    # 2. Direct `p_fire` Optical Centroid Floor Projection (shows parallax penalty without FlameFoot)
    e_all, e_fl, e_el = [], [], []
    t0 = time.perf_counter()
    for frames in scenes.values():
        for row in frames:
            if not row["fire_visible"]:
                continue
            ds = dets_fp32[row["sample_id"]]
            if not ds:
                continue
            d = ds[0]
            cam = row["camera"]
            K = np.asarray(cam["K"], dtype=np.float64)
            R = np.asarray(cam["R_world_to_camera"], dtype=np.float64)
            C = np.asarray(cam["camera_position"], dtype=np.float64)
            n_cam = R[:, 2]
            db = compute_parallel_pfire_branch(imgs[row["sample_id"]], d.box_xyxy, (d.kx, d.ky))
            px, py = db.p_fire_2d
            loc_floor = CCTVGroundPlaneLocalizer(height_m=float(C[2]), K=K, n_cam=n_cam, lifting_head=None)
            res3d = loc_floor.localize(px, py, use_temporal_filter=False)
            if res3d is not None:
                xyz_w = R.T @ res3d.xyz_cam + C
                err = float(np.linalg.norm(xyz_w - np.asarray(row["fire_xyz_world"], dtype=np.float64)))
                e_all.append(err)
                (e_fl if row["fire_surface"] == "floor" else e_el).append(err)
    ms_pfire = (time.perf_counter() - t0) / max(1, len(e_all)) * 1000.0
    results.append(summarize_errors("Direct p_fire Optical Centroid (Z=0)", e_all, e_fl, e_el, ms_pfire, "h + tilt + K (no FlameFoot)"))

    # 3. Floor-Only Homography / IPM (FlameFoot, no Layer 3 Lifting Head)
    e_all, e_fl, e_el = [], [], []
    t0 = time.perf_counter()
    for frames in scenes.values():
        for row in frames:
            if not row["fire_visible"]:
                continue
            ds = dets_fp32[row["sample_id"]]
            if not ds:
                continue
            d = ds[0]
            cam = row["camera"]
            K = np.asarray(cam["K"], dtype=np.float64)
            R = np.asarray(cam["R_world_to_camera"], dtype=np.float64)
            C = np.asarray(cam["camera_position"], dtype=np.float64)
            loc_floor = CCTVGroundPlaneLocalizer(height_m=float(C[2]), K=K, n_cam=R[:, 2], lifting_head=None)
            res3d = loc_floor.localize(d.kx, d.ky, use_temporal_filter=False)
            if res3d is not None:
                xyz_w = R.T @ res3d.xyz_cam + C
                err = float(np.linalg.norm(xyz_w - np.asarray(row["fire_xyz_world"], dtype=np.float64)))
                e_all.append(err)
                (e_fl if row["fire_surface"] == "floor" else e_el).append(err)
    ms_ipm = (time.perf_counter() - t0) / max(1, len(e_all)) * 1000.0
    results.append(summarize_errors("Floor-Only IPM / Homography (No Lifting)", e_all, e_fl, e_el, ms_ipm, "h + tilt + K (no Lifting)"))

    # Helper for our 4-layer engine
    lifting = CCTVDirectLiftingHead(DEFAULT_LIFTING_WEIGHTS)
    corrector = PFireAdaptiveCorrector.load(DEFAULT_PFIRE_CORRECTOR_PATH)

    def run_ours(label: str, dets_map: dict, use_corr: bool, req: str):
        e_all, e_fl, e_el = [], [], []
        t0 = time.perf_counter()
        n_frames = 0
        for sid, frames in scenes.items():
            eng = Layer4TemporalEngine(
                cfg=Layer4Config(),
                lifting_head=lifting,
                pfire_corrector=corrector if use_corr else None,
            )
            for row in frames:
                n_frames += 1
                cam = row["camera"]
                K = np.asarray(cam["K"], dtype=np.float64)
                R = np.asarray(cam["R_world_to_camera"], dtype=np.float64)
                C = np.asarray(cam["camera_position"], dtype=np.float64)
                outs = eng.step(
                    detections=dets_map[row["sample_id"]],
                    frame_bgr=imgs[row["sample_id"]],
                    image_size=tuple(row["image_size"]),
                    K=K, n_cam=R[:, 2], height_m=float(C[2]),
                    R_world_to_camera=R, camera_position=C,
                )
                active = [o for o in outs if o.xyz_world is not None and o.route in ("confirmed", "provisional")]
                if row["fire_visible"] and active:
                    err = float(np.linalg.norm(active[0].xyz_world - np.asarray(row["fire_xyz_world"], dtype=np.float64)))
                    e_all.append(err)
                    (e_fl if row["fire_surface"] == "floor" else e_el).append(err)
        ms = (time.perf_counter() - t0) / max(1, n_frames) * 1000.0
        return summarize_errors(label, e_all, e_fl, e_el, ms, req)

    # 4, 5, 6. Our 4-Layer Mesh-Free Architecture
    results.append(run_ours("Ours 4-Layer Mesh-Free (FP32, Zero-Calib)", dets_fp32, False, "h + tilt + K (no mesh)"))
    results.append(run_ours("Ours 4-Layer + p_fire Bridge (FP32)", dets_fp32, True, "h + tilt + K + residual (no mesh)"))
    results.append(run_ours("Ours 4-Layer + p_fire Bridge (INT8 5MB)", dets_int8, True, "h + tilt + K + residual (no mesh)"))

    # 7. Upper Bound: Full Room-Mesh Ray Casting (requires exact 3D CAD room_mesh.json!)
    mesh = load_triangle_mesh(DATASET_3D / "room_mesh.json")
    for use_corr, tag in ((False, "Oracle Room-Mesh RayCast (Raw V6-FP32)"), (True, "Oracle Room-Mesh RayCast (+p_fire Bridge)")):
        e_all, e_fl, e_el = [], [], []
        t0 = time.perf_counter()
        for frames in scenes.values():
            for row in frames:
                if not row["fire_visible"]:
                    continue
                ds = dets_fp32[row["sample_id"]]
                if not ds:
                    continue
                d = ds[0]
                kx, ky = d.kx, d.ky
                if use_corr:
                    kx, ky, _ = corrector.correct(kx, ky, d.box_xyxy, tuple(row["image_size"]))
                cam = row["camera"]
                K = np.asarray(cam["K"], dtype=np.float64)
                R = np.asarray(cam["R_world_to_camera"], dtype=np.float64)
                C = np.asarray(cam["camera_position"], dtype=np.float64)
                t_vec = -R @ C
                cg = CameraGeometry(K, R, t_vec)
                origin, direction = cg.pixel_to_ray(kx, ky)
                hit = mesh.intersect_ray(origin, direction)
                if hit is not None and hit[0] is not None:
                    hit_pt = hit[0]
                    err = float(np.linalg.norm(hit_pt - np.asarray(row["fire_xyz_world"], dtype=np.float64)))
                    e_all.append(err)
                    (e_fl if row["fire_surface"] == "floor" else e_el).append(err)
        ms_mesh = (time.perf_counter() - t0) / max(1, len(e_all)) * 1000.0
        results.append(summarize_errors(tag, e_all, e_fl, e_el, ms_mesh, "Full 3D Room CAD Mesh + Exact Pose"))

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved 3D SOTA comparison -> {OUT_JSON}")


if __name__ == "__main__":
    main()

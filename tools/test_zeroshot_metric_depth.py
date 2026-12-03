"""Test Zero-Shot Metric Depth (Direction 1: NO room mesh, NO PnP, NO room calibration)
paired with V4 Targeted 768px 2D keypoints on held-out 3D test frames.
"""
import os
os.environ["HF_HOME"] = "D:/LAB/.hf_cache"
os.environ["TORCH_HOME"] = "D:/LAB/.torch_cache"

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

TEST_MAN = Path("D:/LAB/SAM_Experiment/working/synthetic_fire_3d_v3/test.jsonl")
RAW_TEST = Path("D:/LAB/FireGrounder-V3/output/v4_v7_3d_test/test_inference_768.json")
OUT_PATH = Path("D:/LAB/FireGrounder-V3/output/zeroshot_metric_3d_test/dav2_metric_indoor_small.json")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def world_to_camera_xyz(xyz_world: list[float], cam_dict: dict) -> np.ndarray:
    """Transform ground-truth world XYZ into camera-frame (X right, Y down, Z forward) in meters."""
    R = np.asarray(cam_dict["R_world_to_camera"], dtype=np.float64)
    C = np.asarray(cam_dict["camera_position"], dtype=np.float64)
    Xw = np.asarray(xyz_world, dtype=np.float64)
    return R @ (Xw - C)


def sample_patch_median(depth_m: np.ndarray, kx: float, ky: float, r: int = 3) -> float:
    H, W = depth_m.shape[:2]
    x = int(np.clip(round(kx), 0, W - 1))
    y = int(np.clip(round(ky), 0, H - 1))
    y0, y1 = max(0, y - r), min(H, y + r + 1)
    x0, x1 = max(0, x - r), min(W, x + r + 1)
    return float(np.median(depth_m[y0:y1, x0:x1]))


def pixel_to_cam_xyz(kx: float, ky: float, depth_z: float, K: np.ndarray) -> np.ndarray:
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    return np.array([(kx - cx) * depth_z / fx, (ky - cy) * depth_z / fy, depth_z], dtype=np.float64)


def main() -> None:
    model_id = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
    print(f"Loading {model_id} (HF_HOME={os.environ['HF_HOME']})...", flush=True)
    t0 = time.perf_counter()
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id)
    model.eval()
    print(f"Loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    man = {}
    for ln in TEST_MAN.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            man[r["sample_id"]] = r

    raw_test = json.loads(RAW_TEST.read_text(encoding="utf-8"))
    vis_samples = [s for s in raw_test["samples"] if man[s["sample_id"]]["fire_visible"] and s.get("prediction_2d") is not None]
    print(f"Evaluating on {len(vis_samples)} visible test frames (V4 768px keypoints, ZERO room mesh)...", flush=True)

    errs_3d_fov90 = []
    errs_3d_K = []
    errs_z_only = []
    latencies = []
    per_sample = []

    for i, s in enumerate(vis_samples, 1):
        sid = s["sample_id"]
        rec = man[sid]
        img_path = Path(rec["image_path"])
        if not img_path.is_absolute():
            img_path = TEST_MAN.parent / img_path
        pil = Image.open(img_path).convert("RGB")
        W, H = pil.size
        kx, ky = s["prediction_2d"]["pixel"]

        t1 = time.perf_counter()
        inputs = processor(images=pil, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
            pred_depth = torch.nn.functional.interpolate(
                outputs.predicted_depth.unsqueeze(1),
                size=(H, W),
                mode="bicubic",
                align_corners=False,
            ).squeeze().cpu().numpy()
        latencies.append((time.perf_counter() - t1) * 1000.0)

        z_pred = sample_patch_median(pred_depth, kx, ky, r=3)

        # Ground-truth in camera frame (X, Y, Z)
        gt_cam_xyz = world_to_camera_xyz(rec["fire_xyz_world"], rec["camera"])
        gt_z = float(gt_cam_xyz[2])

        # 1) Completely uncalibrated FOV=60 deg estimate (NO K needed!)
        fx_est = W / (2.0 * math.tan(math.radians(55.0) / 2.0))
        K_fov = np.array([[fx_est, 0.0, W / 2.0], [0.0, fx_est, H / 2.0], [0.0, 0.0, 1.0]])
        pred_xyz_fov = pixel_to_cam_xyz(kx, ky, z_pred, K_fov)

        # 2) With calibrated K only (still NO room mesh, NO extrinsics R/t!)
        K_true = np.asarray(rec["camera"]["K"], dtype=np.float64)
        pred_xyz_K = pixel_to_cam_xyz(kx, ky, z_pred, K_true)

        ez = abs(z_pred - gt_z)
        e_fov = float(np.linalg.norm(pred_xyz_fov - gt_cam_xyz))
        e_K = float(np.linalg.norm(pred_xyz_K - gt_cam_xyz))

        errs_z_only.append(ez)
        errs_3d_fov90.append(e_fov)
        errs_3d_K.append(e_K)

        per_sample.append({
            "sample_id": sid,
            "surface": rec["fire_surface"],
            "gt_z_m": round(gt_z, 3),
            "pred_z_m": round(z_pred, 3),
            "err_z_m": round(ez, 3),
            "err_3d_K_m": round(e_K, 3),
            "err_3d_fov55_m": round(e_fov, 3),
        })

        if i % 20 == 0 or i == len(vis_samples):
            print(f"  Processed {i}/{len(vis_samples)} | mean_z_err={np.mean(errs_z_only):.3f}m | mean_3d_K={np.mean(errs_3d_K):.3f}m | avg={np.mean(latencies):.0f}ms", flush=True)

    def summarize(arr_l):
        a = np.asarray(arr_l, dtype=np.float64)
        return {
            "mean_m": round(float(a.mean()), 3),
            "median_m": round(float(np.median(a)), 3),
            "p95_m": round(float(np.percentile(a, 95)), 3),
            "within_50cm_pct": round(float(np.mean(a <= 0.50) * 100.0), 1),
            "within_1m_pct": round(float(np.mean(a <= 1.00) * 100.0), 1),
        }

    summary = {
        "model": model_id,
        "frames": len(vis_samples),
        "avg_latency_ms_cpu": round(float(np.mean(latencies)), 1),
        "depth_z_error": summarize(errs_z_only),
        "xyz_3d_with_K_only_no_mesh": summarize(errs_3d_K),
        "xyz_3d_uncalibrated_fov55": summarize(errs_3d_fov90),
    }
    OUT_PATH.write_text(json.dumps({"summary": summary, "samples": per_sample}, indent=2), encoding="utf-8")
    print("\n=== SUMMARY (ZERO ROOM MESH / ZERO PnP / ZERO FLOOR ASSUMPTION) ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

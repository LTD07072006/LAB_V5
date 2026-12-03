"""
benchmark_flamefoot_to_3d.py
============================
End-to-end benchmark connecting 2D flame_foot detection (FireBase-YOLO26-Pose V4)
to 3D metric spatial localization via physical ray-plane intersection.

Evaluates on synthetic_fire_3d_v3 with ground-truth 3D coordinates.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from ultralytics import YOLO

# Reconfigure stdout for utf-8 on Windows
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


def ray_plane_intersect(
    pixel_xy: np.ndarray,
    K: np.ndarray,
    R_w2c: np.ndarray,
    C_w: np.ndarray,
    plane_z: float = 0.0,
) -> np.ndarray:
    """
    Project 2D pixel to 3D world coordinate intersecting plane Z = plane_z.
    Camera model: X_c = R_w2c @ (X_w - C_w)
    """
    K_inv = np.linalg.inv(K)
    p_homo = np.array([pixel_xy[0], pixel_xy[1], 1.0], dtype=np.float64)
    ray_c = K_inv @ p_homo
    norm = np.linalg.norm(ray_c)
    if norm < 1e-12:
        return np.full(3, np.nan)
    ray_c /= norm

    # ray in world coordinates:
    ray_w = R_w2c.T @ ray_c

    # Check for near-parallel ray:
    if abs(ray_w[2]) < 1e-6:
        return np.full(3, np.nan)

    # Solve: C_w[2] + t * ray_w[2] = plane_z
    t = (plane_z - C_w[2]) / ray_w[2]
    if t <= 0:  # intersection behind camera
        return np.full(3, np.nan)

    P_w = C_w + t * ray_w
    return P_w


def calc_metrics(errors: List[float]) -> Dict[str, float]:
    arr = np.array([e for e in errors if not np.isnan(e) and not np.isinf(e)])
    if len(arr) == 0:
        return {
            "count": 0,
            "mae": np.nan,
            "median": np.nan,
            "rmse": np.nan,
            "p90": np.nan,
            "p95": np.nan,
            "max": np.nan,
            "acc_15cm": 0.0,
            "acc_25cm": 0.0,
            "acc_50cm": 0.0,
            "acc_100cm": 0.0,
        }
    return {
        "count": int(len(arr)),
        "mae": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "rmse": float(np.sqrt(np.mean(arr**2))),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
        "acc_15cm": float(np.mean(arr <= 0.15) * 100),
        "acc_25cm": float(np.mean(arr <= 0.25) * 100),
        "acc_50cm": float(np.mean(arr <= 0.50) * 100),
        "acc_100cm": float(np.mean(arr <= 1.00) * 100),
    }


def main():
    base_dir = Path("D:/LAB/FireGrounder-V3")
    sam_dir = Path("D:/LAB/SAM_Experiment")
    
    model_path = base_dir / "kaggle_outputs/flamefoot-train/runs/v4_targeted/weights/best.pt"
    data_dir = sam_dir / "working/synthetic_fire_3d_v3"
    test_manifest = data_dir / "test.jsonl"
    out_dir = base_dir / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "flamefoot_to_3d_benchmark.json"

    print("=" * 70)
    print("BENCHMARK END-TO-END: FLAME_FOOT 2D -> 3D SPATIAL LOCALIZATION")
    print("=" * 70)
    print(f"Model: {model_path}")
    print(f"Dataset: {test_manifest}")

    if not model_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {model_path}")
    if not test_manifest.is_file():
        raise FileNotFoundError(f"Test manifest not found: {test_manifest}")

    # Load model
    print("\nLoading FireBase-YOLO26-Pose V4 model...")
    t0 = time.perf_counter()
    model = YOLO(str(model_path))
    print(f"Model loaded in {time.perf_counter() - t0:.2f}s")

    # Read records
    with test_manifest.open("r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    print(f"Total test samples loaded: {len(records)}")

    # Containers for benchmark
    results_detailed = []

    # 2D detection tracking
    tp_detect = 0
    fp_detect = 0
    fn_detect = 0
    tn_detect = 0

    err_2d_pixels = []
    err_3d_true_cam = []
    err_3d_est_cam = []

    # Oracle baselines
    oracle_gt_true_cam = []
    oracle_gt_est_cam = []
    oracle_noisy_true_cam = []
    oracle_noisy_est_cam = []

    times_2d = []
    times_3d = []

    print("\nRunning inference & 3D ray-plane projection across test samples...", flush=True)
    for idx, rec in enumerate(records):
        if (idx + 1) % 25 == 0 or (idx + 1) == len(records):
            print(f"  Processed {idx + 1}/{len(records)} samples...", flush=True)
        img_rel = rec["image_path"]
        img_full = data_dir / img_rel
        has_fire = bool(rec.get("has_fire", 0))
        fire_visible = bool(rec.get("fire_visible", 0))
        fire_surface = rec.get("fire_surface", "unknown")

        t_start_2d = time.perf_counter()
        preds = model(str(img_full), conf=0.10, verbose=False)[0]
        dt_2d = (time.perf_counter() - t_start_2d) * 1000.0  # ms
        times_2d.append(dt_2d)

        num_boxes = len(preds.boxes)
        has_detection = num_boxes > 0 and preds.keypoints is not None

        # Evaluate detection classification
        if fire_visible and has_detection:
            tp_detect += 1
        elif fire_visible and not has_detection:
            fn_detect += 1
        elif not fire_visible and has_detection:
            fp_detect += 1
        else:
            tn_detect += 1

        rec_res = {
            "sample_id": rec.get("sample_id", f"sample_{idx}"),
            "fire_visible": fire_visible,
            "fire_surface": fire_surface,
            "has_detection": has_detection,
            "latency_2d_ms": dt_2d,
        }

        if fire_visible and has_detection:
            # Pick highest confidence box
            best_idx = int(preds.boxes.conf.argmax().item())
            pred_conf = float(preds.boxes.conf[best_idx].item())
            
            # Keypoint coords: shape is (1, 1, 2)
            kp_tensor = preds.keypoints[best_idx].xy
            if kp_tensor.dim() == 3:
                pred_kp = kp_tensor[0, 0].cpu().numpy()
            else:
                pred_kp = kp_tensor[0].cpu().numpy()

            gt_kp = np.array(rec["p_fire_pixel"], dtype=np.float64)
            gt_xyz = np.array(rec["fire_xyz_world"], dtype=np.float64)
            raw_noisy = rec.get("p_fire_noisy_pixel")
            noisy_kp = np.array(raw_noisy, dtype=np.float64) if raw_noisy is not None else None

            # 2D error
            d2_err = float(np.linalg.norm(pred_kp - gt_kp))
            err_2d_pixels.append(d2_err)

            rec_res["pred_conf"] = pred_conf
            rec_res["pred_kp_2d"] = pred_kp.tolist()
            rec_res["gt_kp_2d"] = gt_kp.tolist()
            rec_res["error_2d_px"] = d2_err

            # 3D projection on floor samples
            if fire_surface == "floor":
                t_start_3d = time.perf_counter()

                # Camera true
                cam = rec["camera"]
                K_true = np.array(cam["K"], dtype=np.float64)
                R_true = np.array(cam["R_world_to_camera"], dtype=np.float64)
                C_true = np.array(cam["camera_position"], dtype=np.float64)

                # Camera estimated (calibration noise)
                cam_est = rec["camera_estimated"]
                K_est = np.array(cam_est["K"], dtype=np.float64)
                R_est = np.array(cam_est["R_world_to_camera"], dtype=np.float64)
                C_est = np.array(cam_est["camera_position"], dtype=np.float64)

                # 1. Model prediction
                P3_true = ray_plane_intersect(pred_kp, K_true, R_true, C_true, plane_z=0.0)
                P3_est = ray_plane_intersect(pred_kp, K_est, R_est, C_est, plane_z=0.0)

                dt_3d = (time.perf_counter() - t_start_3d) * 1000.0  # ms
                times_3d.append(dt_3d)

                # 2. Oracles
                P3_gt_true = ray_plane_intersect(gt_kp, K_true, R_true, C_true, plane_z=0.0)
                P3_gt_est = ray_plane_intersect(gt_kp, K_est, R_est, C_est, plane_z=0.0)
                oracle_gt_true_cam.append(float(np.linalg.norm(P3_gt_true - gt_xyz)))
                oracle_gt_est_cam.append(float(np.linalg.norm(P3_gt_est - gt_xyz)))

                if noisy_kp is not None:
                    P3_noisy_true = ray_plane_intersect(noisy_kp, K_true, R_true, C_true, plane_z=0.0)
                    P3_noisy_est = ray_plane_intersect(noisy_kp, K_est, R_est, C_est, plane_z=0.0)
                    if not np.isnan(P3_noisy_true[0]):
                        oracle_noisy_true_cam.append(float(np.linalg.norm(P3_noisy_true - gt_xyz)))
                    if not np.isnan(P3_noisy_est[0]):
                        oracle_noisy_est_cam.append(float(np.linalg.norm(P3_noisy_est - gt_xyz)))

                d3_err_true = float(np.linalg.norm(P3_true - gt_xyz)) if not np.isnan(P3_true[0]) else np.nan
                d3_err_est = float(np.linalg.norm(P3_est - gt_xyz)) if not np.isnan(P3_est[0]) else np.nan

                err_3d_true_cam.append(d3_err_true)
                err_3d_est_cam.append(d3_err_est)

                rec_res["pred_3d_true_cam"] = P3_true.tolist()
                rec_res["pred_3d_est_cam"] = P3_est.tolist()
                rec_res["gt_3d"] = gt_xyz.tolist()
                rec_res["error_3d_true_cam_m"] = d3_err_true
                rec_res["error_3d_est_cam_m"] = d3_err_est

        results_detailed.append(rec_res)

    # Compute overall statistics
    prec = tp_detect / (tp_detect + fp_detect) if (tp_detect + fp_detect) > 0 else 0.0
    rec = tp_detect / (tp_detect + fn_detect) if (tp_detect + fn_detect) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    arr_2d = np.array(err_2d_pixels)
    pck_10 = float(np.mean(arr_2d <= 10.0) * 100) if len(arr_2d) > 0 else 0.0
    pck_25 = float(np.mean(arr_2d <= 25.0) * 100) if len(arr_2d) > 0 else 0.0

    summary = {
        "dataset_split": "test",
        "total_samples": len(records),
        "visible_fire_samples": int(sum(1 for r in records if r.get("fire_visible"))),
        "floor_samples": int(sum(1 for r in records if r.get("fire_visible") and r.get("fire_surface") == "floor")),
        "classification": {
            "tp": tp_detect,
            "fp": fp_detect,
            "fn": fn_detect,
            "tn": tn_detect,
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
        },
        "metrics_2d_flame_foot": {
            "count": len(err_2d_pixels),
            "mae_px": float(np.mean(arr_2d)) if len(arr_2d) > 0 else np.nan,
            "median_px": float(np.median(arr_2d)) if len(arr_2d) > 0 else np.nan,
            "p90_px": float(np.percentile(arr_2d, 90)) if len(arr_2d) > 0 else np.nan,
            "pck_10_percent": pck_10,
            "pck_25_percent": pck_25,
        },
        "metrics_3d_true_calibration": calc_metrics(err_3d_true_cam),
        "metrics_3d_estimated_calibration": calc_metrics(err_3d_est_cam),
        "oracles_3d": {
            "gt_pixel_true_cam": calc_metrics(oracle_gt_true_cam),
            "gt_pixel_est_cam": calc_metrics(oracle_gt_est_cam),
            "noisy_pixel_true_cam": calc_metrics(oracle_noisy_true_cam),
            "noisy_pixel_est_cam": calc_metrics(oracle_noisy_est_cam),
        },
        "latency": {
            "mean_2d_detector_ms": float(np.mean(times_2d)),
            "mean_3d_ray_ms": float(np.mean(times_3d)) if times_3d else 0.0,
            "total_end_to_end_ms": float(np.mean(times_2d) + (np.mean(times_3d) if times_3d else 0.0)),
            "fps_end_to_end": float(1000.0 / (np.mean(times_2d) + (np.mean(times_3d) if times_3d else 0.0))),
        },
    }

    # Save to JSON
    with out_json.open("w", encoding="utf-8") as f:
        json.dump({"summary": summary, "samples": results_detailed}, f, indent=2)

    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print(f"1. PHÁT HIỆN 2D:")
    print(f"   Precision : {summary['classification']['precision']*100:.2f}% ({tp_detect}/{tp_detect+fp_detect})")
    print(f"   Recall    : {summary['classification']['recall']*100:.2f}% ({tp_detect}/{tp_detect+fn_detect})")
    print(f"   F1-Score  : {summary['classification']['f1']*100:.2f}%")
    print(f"\n2. ĐỘ CHÍNH XÁC CHÂN LỬA 2D (FLAME_FOOT KEYPOINT):")
    print(f"   MAE       : {summary['metrics_2d_flame_foot']['mae_px']:.2f} px")
    print(f"   Median    : {summary['metrics_2d_flame_foot']['median_px']:.2f} px")
    print(f"   P90       : {summary['metrics_2d_flame_foot']['p90_px']:.2f} px")
    print(f"   PCK@10    : {summary['metrics_2d_flame_foot']['pck_10_percent']:.2f}%")
    print(f"   PCK@25    : {summary['metrics_2d_flame_foot']['pck_25_percent']:.2f}%")
    print(f"\n3. ĐỊNH VỊ 3D METRIC (TRUE CALIBRATION):")
    m3_true = summary["metrics_3d_true_calibration"]
    print(f"   MAE       : {m3_true['mae']:.3f} m ({m3_true['mae']*100:.1f} cm)")
    print(f"   Median    : {m3_true['median']:.3f} m ({m3_true['median']*100:.1f} cm)")
    print(f"   RMSE      : {m3_true['rmse']:.3f} m")
    print(f"   P90       : {m3_true['p90']:.3f} m")
    print(f"   Độ phủ trong bán kính dập lửa:")
    print(f"     <= 15 cm : {m3_true['acc_15cm']:.1f}%")
    print(f"     <= 25 cm : {m3_true['acc_25cm']:.1f}%  (Mục tiêu tâm vòi phun)")
    print(f"     <= 50 cm : {m3_true['acc_50cm']:.1f}%  (Vùng dập tia nước chuẩn)")
    print(f"     <= 1.0 m : {m3_true['acc_100cm']:.1f}% (Hình nón nước bao phủ)")
    print(f"\n4. ĐỊNH VỊ 3D METRIC (ESTIMATED CALIBRATION - NHIỄU THỰC TẾ):")
    m3_est = summary["metrics_3d_estimated_calibration"]
    print(f"   MAE       : {m3_est['mae']:.3f} m ({m3_est['mae']*100:.1f} cm)")
    print(f"   Median    : {m3_est['median']:.3f} m ({m3_est['median']*100:.1f} cm)")
    print(f"   RMSE      : {m3_est['rmse']:.3f} m")
    print(f"   <= 25 cm  : {m3_est['acc_25cm']:.1f}%")
    print(f"   <= 50 cm  : {m3_est['acc_50cm']:.1f}%")
    print(f"\n5. HIỆU NĂNG TỐC ĐỘ:")
    lat = summary["latency"]
    print(f"   Thời gian 2D Detector : {lat['mean_2d_detector_ms']:.2f} ms")
    print(f"   Thời gian 3D Ray-Cast : {lat['mean_3d_ray_ms']:.4f} ms")
    print(f"   Tổng thời gian E2E    : {lat['total_end_to_end_ms']:.2f} ms (~{lat['fps_end_to_end']:.1f} FPS trên CPU)")
    print("=" * 70)
    print(f"Full benchmark report saved to: {out_json}")


if __name__ == "__main__":
    main()

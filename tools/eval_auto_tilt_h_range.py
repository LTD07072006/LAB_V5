"""
Benchmark Item 1: Zero-manual-tilt (1-shot auto n_cam from DAv2 RANSAC + Vertical VP roll)
under fluctuating / range-bounded mounting height h on 92 held-out test frames (V4 768px 2D).

Zero room mesh, zero PnP, zero manual pitch/roll!
"""

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "D:/LAB/.hf_cache")
os.environ.setdefault("TORCH_HOME", "D:/LAB/.torch_cache")

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

ROOT = Path("D:/LAB/FireGrounder-V3")
LOC_DIR = ROOT / "models" / "Depth3D_Localizer"
sys.path.insert(0, str(LOC_DIR))

from cctv_geometry_3d import (  # noqa: E402
    CCTVDirectLiftingHead,
    CCTVGroundPlaneLocalizer,
    auto_estimate_floor_normal,
    tilt_from_floor_normal,
)


TEST_MAN = Path("D:/LAB/SAM_Experiment/working/synthetic_fire_3d_v3/test.jsonl")
RAW_TEST = ROOT / "output" / "v4_v7_3d_test" / "test_inference_768.json"
OUT_PATH = ROOT / "output" / "cctv_geometry_3d_test" / "results_auto_tilt_h_range.json"


def summarize(errs: list[float]) -> dict:
    if not errs:
        return {"n": 0}
    a = np.array(errs, dtype=np.float64)
    return {
        "n": int(len(a)),
        "mean_m": round(float(a.mean()), 3),
        "median_m": round(float(np.median(a)), 3),
        "p95_m": round(float(np.percentile(a, 95)), 3),
        "within_50cm_pct": round(float((a <= 0.5).mean() * 100), 1),
        "within_1m_pct": round(float((a <= 1.0).mean() * 100), 1),
        "gt_1m_count": int((a > 1.0).sum()),
    }


def main():
    man = {}
    with TEST_MAN.open("r", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            man[r["sample_id"]] = r

    raw_test = json.loads(RAW_TEST.read_text(encoding="utf-8"))
    vis_samples = [
        s for s in raw_test["samples"]
        if man[s["sample_id"]]["fire_visible"] and s.get("prediction_2d") is not None
    ]
    print(f"Loaded {len(vis_samples)} visible test frames.", flush=True)

    # 1-shot startup depth estimation once per scene
    model_id = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
    print(f"Loading {model_id} for 1-shot per-scene auto-tilt...", flush=True)
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id)
    model.eval()

    scene_ncam_raw = {}
    scene_ncam_debiased = {}
    ang_raw, ang_deb, p_err_raw, p_err_deb, r_err = [], [], [], [], []
    startup_ms = []

    for s in vis_samples:
        rec = man[s["sample_id"]]
        sc = rec["scene_id"]
        if sc in scene_ncam_raw:
            continue

        img_path = Path(rec["image_path"])
        if not img_path.is_absolute():
            img_path = TEST_MAN.parent / img_path
        pil = Image.open(img_path).convert("RGB")
        bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        W, H = pil.size
        K_est = np.array(rec["camera_estimated"]["K"], dtype=np.float64)

        t0 = time.perf_counter()
        inputs = processor(images=pil, return_tensors="pt")
        with torch.no_grad():
            out = model(**inputs)
            depth = torch.nn.functional.interpolate(
                out.predicted_depth.unsqueeze(1), size=(H, W), mode="bicubic", align_corners=False
            ).squeeze().cpu().numpy()

        n_raw = auto_estimate_floor_normal(depth, K_est, bgr=bgr, v_min=0.62, pitch_bias_deg=0.0)
        # Val-calibrated bias = -1.39 deg (measured strictly on val.jsonl)
        n_deb = auto_estimate_floor_normal(depth, K_est, bgr=bgr, v_min=0.62, pitch_bias_deg=-1.39)
        startup_ms.append((time.perf_counter() - t0) * 1000.0)

        R_true = np.array(rec["camera"]["R_world_to_camera"], dtype=np.float64)
        n_gt = R_true[:, 2]
        p_gt, r_gt = tilt_from_floor_normal(n_gt)

        if n_raw is not None:
            scene_ncam_raw[sc] = n_raw
            ang_raw.append(float(np.rad2deg(np.arccos(np.clip(np.dot(n_raw, n_gt), -1.0, 1.0)))))
            pr, rr = tilt_from_floor_normal(n_raw)
            p_err_raw.append(abs(pr - p_gt))
            r_err.append(abs(rr - r_gt))
        if n_deb is not None:
            scene_ncam_debiased[sc] = n_deb
            ang_deb.append(float(np.rad2deg(np.arccos(np.clip(np.dot(n_deb, n_gt), -1.0, 1.0)))))
            pd, _ = tilt_from_floor_normal(n_deb)
            p_err_deb.append(abs(pd - p_gt))

    print(
        f"Auto-tilt startup ({len(scene_ncam_raw)} scenes, avg {np.mean(startup_ms):.0f} ms/scene): "
        f"raw ang={np.mean(ang_raw):.2f} deg (pitch_mae={np.mean(p_err_raw):.2f}, roll_mae={np.mean(r_err):.2f}) | "
        f"val-debiased ang={np.mean(ang_deb):.2f} deg (pitch_mae={np.mean(p_err_deb):.2f})",
        flush=True,
    )

    lifting_head = CCTVDirectLiftingHead(elev_thresh=0.5)
    rng = np.random.default_rng(2026)

    # Pre-generate scene-level height perturbations for reproducibility
    unique_scenes = sorted({man[s["sample_id"]]["scene_id"] for s in vis_samples})
    noise_015 = {sc: float(rng.uniform(-0.15, 0.15)) for sc in unique_scenes}
    noise_030 = {sc: float(rng.uniform(-0.30, 0.30)) for sc in unique_scenes}

    # Scenarios to evaluate: (name, tilt_mode, h_mode)
    # h_mode: "exact", "pm_0.15", "pm_0.30", "fixed_2.80" (only knowing range [2.3, 3.3]m)
    scenarios = [
        ("gt_tilt__h_exact", "gt", "exact"),
        ("gt_tilt__h_pm_0.15", "gt", "pm_0.15"),
        ("gt_tilt__h_pm_0.30", "gt", "pm_0.30"),
        ("gt_tilt__h_range_mid_2.80", "gt", "fixed_2.80"),
        ("auto_tilt_raw__h_exact", "auto_raw", "exact"),
        ("auto_tilt_deb__h_exact", "auto_deb", "exact"),
        ("auto_tilt_deb__h_pm_0.15", "auto_deb", "pm_0.15"),
        ("auto_tilt_deb__h_pm_0.30", "auto_deb", "pm_0.30"),
        ("auto_tilt_deb__h_range_mid_2.80", "auto_deb", "fixed_2.80"),
        ("auto_tilt_raw__h_range_mid_2.80", "auto_raw", "fixed_2.80"),
    ]

    results = {}
    for sname, tmode, hmode in scenarios:
        all_errs, floor_errs, elev_errs = [], [], []
        last_scene = None
        loc = None

        for s in vis_samples:
            sid = s["sample_id"]
            rec = man[sid]
            sc = rec["scene_id"]
            W, H = rec["image_size"]
            kx, ky = s["prediction_2d"]["pixel"]
            box_xyxy = s["prediction_2d"]["box_xyxy"]

            C = np.array(rec["camera"]["camera_position"], dtype=np.float64)
            R = np.array(rec["camera"]["R_world_to_camera"], dtype=np.float64)
            Xw = np.array(rec["fire_xyz_world"], dtype=np.float64)
            gt_cam = R @ (Xw - C)

            K_est = np.array(rec["camera_estimated"]["K"], dtype=np.float64)
            h_true = float(C[2])

            if hmode == "exact":
                h_use = h_true
            elif hmode == "pm_0.15":
                h_use = h_true + noise_015[sc]
            elif hmode == "pm_0.30":
                h_use = h_true + noise_030[sc]
            else:
                h_use = 2.80  # Midpoint of [2.3, 3.3]m range without knowing scene h

            if tmode == "gt":
                n_use = R[:, 2]
            elif tmode == "auto_raw":
                n_use = scene_ncam_raw[sc]
            else:
                n_use = scene_ncam_debiased[sc]

            if sc != last_scene or loc is None:
                last_scene = sc
                loc = CCTVGroundPlaneLocalizer(
                    height_m=h_use,
                    K=K_est,
                    n_cam=n_use,
                    jump_gate_m=0.85,
                    confirm_frames=2,
                    ema_alpha=0.65,
                    lifting_head=lifting_head,
                )

            out = loc.localize(
                kx,
                ky,
                box_xyxy=box_xyxy,
                image_size=(W, H),
                use_temporal_filter=True,
            )
            if out is None:
                continue
            err = float(np.linalg.norm(out.xyz_cam - gt_cam))
            all_errs.append(err)
            if rec["fire_surface"] == "floor":
                floor_errs.append(err)
            else:
                elev_errs.append(err)

        results[sname] = {
            "all": summarize(all_errs),
            "floor": summarize(floor_errs),
            "elevated": summarize(elev_errs),
        }

    summary = {
        "frames": len(vis_samples),
        "scenes": len(scene_ncam_raw),
        "startup_auto_tilt_ms": round(float(np.mean(startup_ms)), 1),
        "auto_tilt_accuracy_deg": {
            "raw_ang_mean": round(float(np.mean(ang_raw)), 2),
            "raw_ang_med": round(float(np.median(ang_raw)), 2),
            "raw_pitch_mae": round(float(np.mean(p_err_raw)), 2),
            "roll_mae": round(float(np.mean(r_err)), 2),
            "val_debiased_ang_mean": round(float(np.mean(ang_deb)), 2),
            "val_debiased_ang_med": round(float(np.median(ang_deb)), 2),
            "val_debiased_pitch_mae": round(float(np.mean(p_err_deb)), 2),
        },
        "results": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SUMMARY (AUTO-TILT + FLUCTUATING h RANGE, K_est, LIFTING + GATE) ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

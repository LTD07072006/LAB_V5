"""
Benchmark GeoCalib (ECCV 2024) integrated into CCTVGroundPlaneLocalizer + Lifting Head
on 92 held-out test frames (23 scenes, V4 768px 2D output).
"""

import json
import os
import sys
import time
from pathlib import Path

import certifi

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()
os.environ.setdefault("TORCH_HOME", "D:/LAB/.torch_cache")
os.environ.setdefault("HF_HOME", "D:/LAB/.hf_cache")

import numpy as np
from geocalib import GeoCalib

ROOT = Path("D:/LAB/FireGrounder-V3")
LOC_DIR = ROOT / "models" / "Depth3D_Localizer"
sys.path.insert(0, str(LOC_DIR))

from cctv_geometry_3d import (  # noqa: E402
    CCTVDirectLiftingHead,
    CCTVGroundPlaneLocalizer,
    estimate_floor_normal_geocalib,
    tilt_from_floor_normal,
)


TEST_MAN = Path("D:/LAB/SAM_Experiment/working/synthetic_fire_3d_v3/test.jsonl")
RAW_TEST = ROOT / "output" / "v4_v7_3d_test" / "test_inference_768.json"
OUT_PATH = ROOT / "output" / "cctv_geometry_3d_test" / "results_geocalib.json"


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
    print(f"Running GeoCalib (ECCV 2024) on 23 test scenes ({len(vis_samples)} visible frames)...", flush=True)

    geo_model = GeoCalib().to("cpu").eval()
    lifting_head = CCTVDirectLiftingHead(elev_thresh=0.5)

    scene_free = {}
    scene_prior = {}
    ang_free, ang_prior, p_free, p_prior, r_free, r_prior, fx_free = [], [], [], [], [], [], []
    lats = []

    for s in vis_samples:
        rec = man[s["sample_id"]]
        sc = rec["scene_id"]
        if sc in scene_free:
            continue

        img_path = Path(rec["image_path"])
        if not img_path.is_absolute():
            img_path = TEST_MAN.parent / img_path
        K_est = np.array(rec["camera_estimated"]["K"], dtype=np.float64)
        K_gt = np.array(rec["camera"]["K"], dtype=np.float64)
        R_gt = np.array(rec["camera"]["R_world_to_camera"], dtype=np.float64)
        n_gt = R_gt[:, 2]
        p_gt, r_gt = tilt_from_floor_normal(n_gt)

        t0 = time.perf_counter()
        n_f, K_f, pf, rf = estimate_floor_normal_geocalib(img_path, fx_prior=None, geocalib_model=geo_model)
        lats.append((time.perf_counter() - t0) * 1000.0)
        n_p, K_p, pp, rp = estimate_floor_normal_geocalib(
            img_path, fx_prior=float(K_est[0, 0]), geocalib_model=geo_model
        )

        scene_free[sc] = (n_f, K_f)
        scene_prior[sc] = (n_p, K_est)

        ang_free.append(float(np.rad2deg(np.arccos(np.clip(np.dot(n_f, n_gt), -1.0, 1.0)))))
        ang_prior.append(float(np.rad2deg(np.arccos(np.clip(np.dot(n_p, n_gt), -1.0, 1.0)))))
        p_free.append(abs(pf - p_gt))
        p_prior.append(abs(pp - p_gt))
        r_free.append(abs(rf - r_gt))
        r_prior.append(abs(rp - r_gt))
        fx_free.append(abs(float(K_f[0, 0]) - float(K_gt[0, 0])))

    print(
        f"[GeoCalib test 23 scenes] avg={np.mean(lats):.0f}ms | "
        f"free: pitch_mae={np.mean(p_free):.2f} deg, roll_mae={np.mean(r_free):.2f} deg, fx_mae={np.mean(fx_free):.1f} px | "
        f"focal_prior(K_est): pitch_mae={np.mean(p_prior):.2f} deg, roll_mae={np.mean(r_prior):.2f} deg",
        flush=True,
    )

    configs = [
        ("geocalib_free__h_exact", scene_free, "exact"),
        ("geocalib_priorK__h_exact", scene_prior, "exact"),
        ("geocalib_priorK__h_range_mid_2.80", scene_prior, "fixed_2.80"),
    ]

    results = {}
    for cname, sc_map, hmode in configs:
        all_errs, floor_errs, elev_errs = [], [], []
        last_scene = None
        loc = None
        for s in vis_samples:
            rec = man[s["sample_id"]]
            sc = rec["scene_id"]
            W, H = rec["image_size"]
            kx, ky = s["prediction_2d"]["pixel"]
            box_xyxy = s["prediction_2d"]["box_xyxy"]

            C = np.array(rec["camera"]["camera_position"], dtype=np.float64)
            R = np.array(rec["camera"]["R_world_to_camera"], dtype=np.float64)
            Xw = np.array(rec["fire_xyz_world"], dtype=np.float64)
            gt_cam = R @ (Xw - C)
            h_use = float(C[2]) if hmode == "exact" else 2.80
            n_use, K_use = sc_map[sc]

            if sc != last_scene or loc is None:
                last_scene = sc
                loc = CCTVGroundPlaneLocalizer(
                    height_m=h_use,
                    K=K_use,
                    n_cam=n_use,
                    jump_gate_m=0.85,
                    confirm_frames=2,
                    ema_alpha=0.65,
                    lifting_head=lifting_head,
                )

            out = loc.localize(kx, ky, box_xyxy=box_xyxy, image_size=(W, H), use_temporal_filter=True)
            if out is None:
                continue
            err = float(np.linalg.norm(out.xyz_cam - gt_cam))
            all_errs.append(err)
            if rec["fire_surface"] == "floor":
                floor_errs.append(err)
            else:
                elev_errs.append(err)

        results[cname] = {
            "all": summarize(all_errs),
            "floor": summarize(floor_errs),
            "elevated": summarize(elev_errs),
        }

    summary = {
        "frames": len(vis_samples),
        "scenes": len(scene_free),
        "startup_geocalib_ms": round(float(np.mean(lats)), 1),
        "geocalib_accuracy_deg": {
            "free_pitch_mae": round(float(np.mean(p_free)), 2),
            "free_roll_mae": round(float(np.mean(r_free)), 2),
            "free_fx_mae_px": round(float(np.mean(fx_free)), 1),
            "priorK_pitch_mae": round(float(np.mean(p_prior)), 2),
            "priorK_roll_mae": round(float(np.mean(r_prior)), 2),
        },
        "results": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SUMMARY (GeoCalib ECCV 2024 on 92 test frames) ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

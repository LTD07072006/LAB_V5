import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("D:/LAB/FireGrounder-V3")
LOC_DIR = ROOT / "models" / "Depth3D_Localizer"
sys.path.insert(0, str(LOC_DIR))

from cctv_geometry_3d import CCTVDirectLiftingHead, CCTVGroundPlaneLocalizer  # noqa: E402
from depth_model import DepthBackend  # noqa: E402


TEST_MAN = Path("D:/LAB/SAM_Experiment/working/synthetic_fire_3d_v3/test.jsonl")
RAW_TEST = ROOT / "output" / "v4_v7_3d_test" / "test_inference_768.json"
OUT_PATH = ROOT / "output" / "cctv_geometry_3d_test" / "results_with_lifting.json"


def make_fov_K(W: int, H: int, fov_deg: float = 55.0) -> np.ndarray:
    fx = (W / 2.0) / np.tan(np.deg2rad(fov_deg / 2.0))
    return np.array([[fx, 0.0, W / 2.0], [0.0, fx, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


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
    print(f"Evaluating on {len(vis_samples)} held-out visible test frames (V4 768px 2D output)...", flush=True)

    lifting_head = CCTVDirectLiftingHead(elev_thresh=0.5)
    print(f"Loaded pure-NumPy CCTVDirectLiftingHead (elev_thresh={lifting_head.elev_thresh}).", flush=True)

    depth_backend = None
    try:
        depth_backend = DepthBackend(prefer="depthart", depthart_encoder="MNV4-S")
        depth_backend.load()
        print(f"Loaded local {depth_backend.model_name} for fallback-only check.", flush=True)
    except Exception as e:
        print(f"DepthART skipped: {e}", flush=True)

    disp_cache = {}
    if depth_backend is not None:
        # Only need DepthART for scenes where fallback triggers, but cache all for fair timing
        for s in vis_samples:
            sid = s["sample_id"]
            rec = man[sid]
            img_path = Path(rec["image_path"])
            if not img_path.is_absolute():
                img_path = TEST_MAN.parent / img_path
            pil = Image.open(img_path).convert("RGB")
            disp_cache[sid] = depth_backend.infer_pil(pil)

    configs = [
        ("pure_K_est_filtered", "K_est", True, False, False),
        ("pure_plus_depthart_fallback_only", "K_est", True, False, True),
        ("lifting_K_est_raw", "K_est", False, True, False),
        ("lifting_K_est_filtered", "K_est", True, True, False),
        ("lifting_K_true_filtered", "K_true", True, True, False),
        ("lifting_fov55_filtered", "fov55", True, True, False),
    ]

    results = {}
    lifting_lat_ms = []

    for cname, k_mode, use_filt, use_lifting, use_depth_fb in configs:
        all_errs, floor_errs, elev_errs = [], [], []
        src_counts = {}
        cls_ok = 0
        last_scene = None
        loc = None
        disp_ab = None

        for s in vis_samples:
            sid = s["sample_id"]
            rec = man[sid]
            W, H = rec["image_size"]
            kx, ky = s["prediction_2d"]["pixel"]
            box_xyxy = s["prediction_2d"]["box_xyxy"]

            C = np.array(rec["camera"]["camera_position"], dtype=np.float64)
            R = np.array(rec["camera"]["R_world_to_camera"], dtype=np.float64)
            Xw = np.array(rec["fire_xyz_world"], dtype=np.float64)
            gt_cam = R @ (Xw - C)

            h_cam = float(C[2])
            n_cam = R[:, 2]

            if k_mode == "K_true":
                K_use = np.array(rec["camera"]["K"], dtype=np.float64)
            elif k_mode == "K_est":
                K_use = np.array(rec["camera_estimated"]["K"], dtype=np.float64)
            else:
                K_use = make_fov_K(W, H, 55.0)

            scene_id = rec["scene_id"]
            if scene_id != last_scene or loc is None:
                last_scene = scene_id
                loc = CCTVGroundPlaneLocalizer(
                    height_m=h_cam,
                    K=K_use,
                    n_cam=n_cam,
                    jump_gate_m=0.85,
                    confirm_frames=2,
                    ema_alpha=0.65,
                    lifting_head=lifting_head if use_lifting else None,
                )
                disp_ab = loc.fit_disparity_to_floor(disp_cache[sid]) if (use_depth_fb and sid in disp_cache) else None

            t0 = time.perf_counter()
            out = loc.localize(
                kx,
                ky,
                box_xyxy=box_xyxy if use_lifting else None,
                image_size=(W, H) if use_lifting else None,
                rel_disparity=disp_cache.get(sid) if use_depth_fb else None,
                disp_ab=disp_ab,
                depth_fallback_only=True,
                use_temporal_filter=use_filt,
            )
            if cname == "lifting_K_est_filtered":
                lifting_lat_ms.append((time.perf_counter() - t0) * 1000.0)

            if out is None:
                continue
            src_counts[out.source] = src_counts.get(out.source, 0) + 1
            if use_lifting:
                is_fl = rec["fire_surface"] == "floor"
                cls_ok += int((out.elev_prob < lifting_head.elev_thresh) if is_fl else (out.elev_prob >= lifting_head.elev_thresh))

            err = float(np.linalg.norm(out.xyz_cam - gt_cam))
            all_errs.append(err)
            if rec["fire_surface"] == "floor":
                floor_errs.append(err)
            else:
                elev_errs.append(err)

        entry = {
            "all": summarize(all_errs),
            "floor": summarize(floor_errs),
            "elevated": summarize(elev_errs),
            "sources": src_counts,
        }
        if use_lifting:
            entry["floor_vs_elev_cls_acc_pct"] = round(cls_ok / len(vis_samples) * 100.0, 1)
        results[cname] = entry

    summary = {
        "frames": len(vis_samples),
        "lifting_latency_ms_cpu": round(float(np.mean(lifting_lat_ms)), 3) if lifting_lat_ms else None,
        "results": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

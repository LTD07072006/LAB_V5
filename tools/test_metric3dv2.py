import json
import os
import time
from pathlib import Path

import certifi

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()
os.environ.setdefault("TORCH_HOME", "D:/LAB/.torch_cache")
os.environ.setdefault("HF_HOME", "D:/LAB/.hf_cache")

import cv2
import numpy as np
import torch


TEST_MAN = Path("D:/LAB/SAM_Experiment/working/synthetic_fire_3d_v3/test.jsonl")
RAW_TEST = Path("D:/LAB/FireGrounder-V3/output/v4_v7_3d_test/test_inference_768.json")
OUT_PATH = Path("D:/LAB/FireGrounder-V3/output/zeroshot_metric_3d_test/metric3d_vit_small.json")


def sample_bottom_band_depth(depth_map: np.ndarray, kx: float, ky: float) -> float:
    H, W = depth_map.shape
    offsets = [(0, 0), (-3, 0), (3, 0), (0, 3), (0, 6)]
    vals = []
    for dx, dy in offsets:
        px = int(np.clip(round(kx + dx), 0, W - 1))
        py = int(np.clip(round(ky + dy), 0, H - 1))
        v = float(depth_map[py, px])
        if np.isfinite(v) and v > 0.1:
            vals.append(v)
    if not vals:
        px = int(np.clip(round(kx), 0, W - 1))
        py = int(np.clip(round(ky), 0, H - 1))
        return float(depth_map[py, px])
    arr = np.sort(np.array(vals, dtype=np.float64))
    near = arr[arr <= arr[0] * 1.15]
    return float(np.median(near))


def backproject(kx: float, ky: float, z: float, K: np.ndarray) -> np.ndarray:
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    return np.array([(kx - cx) / fx * z, (ky - cy) / fy * z, z], dtype=np.float64)


def make_fov_K(W: int, H: int, fov_deg: float = 55.0) -> np.ndarray:
    fx = (W / 2.0) / np.tan(np.deg2rad(fov_deg / 2.0))
    return np.array([[fx, 0.0, W / 2.0], [0.0, fx, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def summarize(errs: list[float]) -> dict:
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


def apply_temporal_gate(seq_preds: list[tuple[str, np.ndarray, np.ndarray]], jump_m: float = 0.85) -> list[float]:
    errs = []
    last_scene = None
    stable_pos = None
    pending_pos = None
    pending_count = 0
    for scene_id, pred, gt in seq_preds:
        if scene_id != last_scene:
            last_scene = scene_id
            stable_pos = pred.copy()
            pending_pos = None
            pending_count = 0
        else:
            dist = float(np.linalg.norm(pred - stable_pos))
            if dist <= jump_m:
                stable_pos = pred.copy()
                pending_pos = None
                pending_count = 0
            else:
                if pending_pos is not None and float(np.linalg.norm(pred - pending_pos)) <= jump_m:
                    pending_count += 1
                else:
                    pending_pos = pred.copy()
                    pending_count = 1
                if pending_count >= 2:
                    stable_pos = pred.copy()
                    pending_pos = None
                    pending_count = 0
        errs.append(float(np.linalg.norm(stable_pos - gt)))
    return errs


def main():
    print("Loading Metric3Dv2 (metric3d_vit_small) on CPU...", flush=True)
    t0 = time.perf_counter()
    model = torch.hub.load("yvanyin/metric3d", "metric3d_vit_small", pretrain=True, trust_repo=True)
    model.eval()
    # Patch hardcoded device="cuda" in RAFTDepthNormalDPTDecoder5.get_bins for CPU execution
    dec = model.depth_model.decoder
    def _cpu_get_bins(bins_num, _dec=dec):
        return torch.exp(torch.linspace(np.log(_dec.min_val), np.log(_dec.max_val), bins_num, device="cpu"))
    dec.get_bins = _cpu_get_bins
    print(f"Loaded in {time.perf_counter() - t0:.1f}s", flush=True)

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
    print(f"Evaluating Metric3Dv2 on {len(vis_samples)} visible test frames (ZERO mesh, ZERO h)...", flush=True)

    input_size = (616, 1064)
    padding_val = [123.675, 116.28, 103.53]
    mean_t = torch.tensor([123.675, 116.28, 103.53]).float()[:, None, None]
    std_t = torch.tensor([58.395, 57.12, 57.375]).float()[:, None, None]

    errs_z = []
    modes = {
        "K_true_single_ray": [],
        "K_true_5ray": [],
        "K_est_5ray": [],
        "fov55_5ray": [],
    }
    seqs = {k: [] for k in modes}
    floor_errs = {k: [] for k in modes}
    elev_errs = {k: [] for k in modes}
    latencies = []
    per_sample = []

    for i, s in enumerate(vis_samples, 1):
        sid = s["sample_id"]
        rec = man[sid]
        img_path = Path(rec["image_path"])
        if not img_path.is_absolute():
            img_path = TEST_MAN.parent / img_path
        bgr = cv2.imread(str(img_path))
        rgb_origin = bgr[:, :, ::-1].copy()
        H, W = rgb_origin.shape[:2]
        kx, ky = s["prediction_2d"]["pixel"]

        t1 = time.perf_counter()
        scale = min(input_size[0] / H, input_size[1] / W)
        rgb = cv2.resize(rgb_origin, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_LINEAR)
        rh, rw = rgb.shape[:2]
        pad_h = input_size[0] - rh
        pad_w = input_size[1] - rw
        pad_h_half = pad_h // 2
        pad_w_half = pad_w // 2
        rgb = cv2.copyMakeBorder(
            rgb,
            pad_h_half,
            pad_h - pad_h_half,
            pad_w_half,
            pad_w - pad_w_half,
            cv2.BORDER_CONSTANT,
            value=padding_val,
        )
        pad_info = [pad_h_half, pad_h - pad_h_half, pad_w_half, pad_w - pad_w_half]

        inp = torch.from_numpy(rgb.transpose((2, 0, 1))).float()
        inp = torch.div((inp - mean_t), std_t)[None, :, :, :]

        with torch.no_grad():
            pred_depth, _, _ = model.inference({"input": inp})

        pred_depth = pred_depth.squeeze()
        pred_depth = pred_depth[
            pad_info[0] : pred_depth.shape[0] - pad_info[1],
            pad_info[2] : pred_depth.shape[1] - pad_info[3],
        ]
        pred_depth = torch.nn.functional.interpolate(
            pred_depth[None, None, :, :], (H, W), mode="bilinear", align_corners=False
        ).squeeze().cpu().numpy()
        latencies.append((time.perf_counter() - t1) * 1000.0)

        # Canonical depth before focal de-canonicalization
        px = int(np.clip(round(kx), 0, W - 1))
        py = int(np.clip(round(ky), 0, H - 1))
        d_canon_1ray = float(pred_depth[py, px])
        d_canon_5ray = sample_bottom_band_depth(pred_depth, kx, ky)

        Xw = np.array(rec["fire_xyz_world"], dtype=np.float64)
        C = np.array(rec["camera"]["camera_position"], dtype=np.float64)
        R = np.array(rec["camera"]["R_world_to_camera"], dtype=np.float64)
        gt_cam = R @ (Xw - C)

        K_true = np.array(rec["camera"]["K"], dtype=np.float64)
        K_est = np.array(rec["camera_estimated"]["K"], dtype=np.float64)
        K_fov55 = make_fov_K(W, H, 55.0)

        z_true_1 = float(np.clip(d_canon_1ray * (float(K_true[0, 0]) * scale / 1000.0), 0.1, 300.0))
        z_true_5 = float(np.clip(d_canon_5ray * (float(K_true[0, 0]) * scale / 1000.0), 0.1, 300.0))
        z_est_5 = float(np.clip(d_canon_5ray * (float(K_est[0, 0]) * scale / 1000.0), 0.1, 300.0))
        z_fov55_5 = float(np.clip(d_canon_5ray * (float(K_fov55[0, 0]) * scale / 1000.0), 0.1, 300.0))

        errs_z.append(abs(z_true_5 - float(gt_cam[2])))

        preds = {
            "K_true_single_ray": backproject(kx, ky, z_true_1, K_true),
            "K_true_5ray": backproject(kx, ky, z_true_5, K_true),
            "K_est_5ray": backproject(kx, ky, z_est_5, K_est),
            "fov55_5ray": backproject(kx, ky, z_fov55_5, K_fov55),
        }
        for mname, p_pred in preds.items():
            err = float(np.linalg.norm(p_pred - gt_cam))
            modes[mname].append(err)
            seqs[mname].append((rec["scene_id"], p_pred, gt_cam))
            if rec["fire_surface"] == "floor":
                floor_errs[mname].append(err)
            else:
                elev_errs[mname].append(err)

        per_sample.append({
            "sample_id": sid,
            "surface": rec["fire_surface"],
            "gt_z_m": round(float(gt_cam[2]), 3),
            "pred_z_K_true_m": round(z_true_5, 3),
            "err_3d_K_true_m": round(modes["K_true_5ray"][-1], 3),
            "err_3d_K_est_m": round(modes["K_est_5ray"][-1], 3),
            "err_3d_fov55_m": round(modes["fov55_5ray"][-1], 3),
        })

        if i % 15 == 0 or i == len(vis_samples):
            print(
                f"  Processed {i}/{len(vis_samples)} | "
                f"K_true_5ray={np.mean(modes['K_true_5ray']):.3f}m | "
                f"K_est_5ray={np.mean(modes['K_est_5ray']):.3f}m | "
                f"avg={np.mean(latencies):.0f}ms",
                flush=True,
            )

    summary = {
        "model": "yvanyin/metric3d:metric3d_vit_small",
        "frames": len(vis_samples),
        "avg_latency_ms_cpu": round(float(np.mean(latencies)), 1),
        "depth_z_error_K_true": summarize(errs_z),
        "results": {},
    }
    for mname in modes:
        gated = apply_temporal_gate(seqs[mname], jump_m=0.85)
        summary["results"][mname] = {
            "all_raw": summarize(modes[mname]),
            "all_with_gate_0.85m": summarize(gated),
            "floor_raw": summarize(floor_errs[mname]),
            "elevated_raw": summarize(elev_errs[mname]),
        }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({"summary": summary, "samples": per_sample}, indent=2), encoding="utf-8")
    print("\n=== SUMMARY (Metric3Dv2 ViT-Small, ZERO MESH / ZERO h) ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

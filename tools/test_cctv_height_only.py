import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "D:/LAB/.hf_cache")
os.environ.setdefault("TORCH_HOME", "D:/LAB/.torch_cache")

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


TEST_MAN = Path("D:/LAB/SAM_Experiment/working/synthetic_fire_3d_v3/test.jsonl")
RAW_TEST = Path("D:/LAB/FireGrounder-V3/output/v4_v7_3d_test/test_inference_768.json")
OUT_PATH = Path("D:/LAB/FireGrounder-V3/output/cctv_height_only_test/results.json")


def fit_floor_plane_ransac(
    depth_map: np.ndarray,
    K: np.ndarray,
    n_iter: int = 250,
    dist_thresh_rel: float = 0.04,
    seed: int = 42,
):
    """
    Fit dominant floor plane (n^T X + d = 0, ||n||=1, d < 0 or > 0) in camera frame
    using ONLY lower-half pixels of the depth map and intrinsics K.
    Returns (n, d_raw) where |d_raw| is camera height in raw depth units, or None.
    """
    H, W = depth_map.shape
    # Sample grid in lower 55% of image (v in [0.45*H, 0.96*H])
    vs = np.linspace(int(0.45 * H), int(0.96 * H), 48, dtype=int)
    us = np.linspace(int(0.05 * W), int(0.95 * W), 64, dtype=int)
    uu, vv = np.meshgrid(us, vs)
    uu = uu.ravel().astype(np.float64)
    vv = vv.ravel().astype(np.float64)
    zz = depth_map[vv.astype(int), uu.astype(int)].astype(np.float64)

    valid = np.isfinite(zz) & (zz > 0.2)
    uu, vv, zz = uu[valid], vv[valid], zz[valid]
    if len(zz) < 50:
        return None

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    X = (uu - cx) / fx * zz
    Y = (vv - cy) / fy * zz
    pts = np.stack([X, Y, zz], axis=1)  # (N, 3)

    rng = np.random.default_rng(seed)
    N = len(pts)
    best_inliers = None
    best_count = -1
    # Adaptive threshold relative to median depth
    thresh = max(0.05, dist_thresh_rel * float(np.median(zz)))

    for _ in range(n_iter):
        idx = rng.choice(N, size=3, replace=False)
        p0, p1, p2 = pts[idx[0]], pts[idx[1]], pts[idx[2]]
        n = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(n)
        if norm < 1e-6:
            continue
        n = n / norm
        # Floor normal in OpenCV camera frame (Y down) should point roughly along -Y or +Y
        if abs(n[1]) < 0.55:
            continue
        # Orient n so that n_y < 0 (pointing upward from floor toward camera)
        if n[1] > 0:
            n = -n
        d = -float(np.dot(n, p0))
        # Camera origin (0,0,0) must be above the floor: n^T (0) + d = d > 0
        if d <= 0.2:
            continue
        dists = np.abs(pts @ n + d)
        inliers = dists < thresh
        cnt = int(inliers.sum())
        if cnt > best_count:
            best_count = cnt
            best_inliers = inliers

    if best_inliers is None or best_count < 20:
        return None

    # Refine plane with SVD on inliers
    in_pts = pts[best_inliers]
    centroid = in_pts.mean(axis=0)
    _, _, vt = np.linalg.svd(in_pts - centroid, full_matrices=False)
    n = vt[-1]
    if n[1] > 0:
        n = -n
    d = -float(np.dot(n, centroid))
    if d <= 0.1 or abs(n[1]) < 0.45:
        return None
    return n, d


def sample_bottom_band_depth(depth_map: np.ndarray, kx: float, ky: float) -> float:
    """5-ray bottom-band consensus around keypoint (kx, ky), nearest-surface cluster median."""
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
    # Nearest cluster within 15% of min depth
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
    """seq_preds: list of (scene_id, pred_xyz_cam, gt_xyz_cam) ordered by frame_index."""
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
    model_id = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
    print(f"Loading {model_id} (cached on D:/LAB/.hf_cache)...", flush=True)
    t0 = time.perf_counter()
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id)
    model.eval()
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
    print(f"Evaluating 1-CCTV height-only (NO mesh, NO PnP, NO R_ext) on {len(vis_samples)} frames...", flush=True)

    # Trackers for 3 modes under K_est and FOV=55
    modes = {
        "height_depth_K_est": [],
        "height_hybrid_K_est": [],
        "height_depth_fov55": [],
        "height_hybrid_fov55": [],
        "height_depth_K_true": [],
        "height_hybrid_K_true": [],
    }
    floor_errs = {k: [] for k in modes}
    elev_errs = {k: [] for k in modes}
    seqs = {k: [] for k in modes}
    ransac_ok = 0
    scales = []

    for i, s in enumerate(vis_samples, 1):
        sid = s["sample_id"]
        rec = man[sid]
        img_path = Path(rec["image_path"])
        if not img_path.is_absolute():
            img_path = TEST_MAN.parent / img_path
        pil = Image.open(img_path).convert("RGB")
        W, H = pil.size
        kx, ky = s["prediction_2d"]["pixel"]

        # Ground truth in camera frame (ONLY used for evaluation)
        Xw = np.array(rec["fire_xyz_world"], dtype=np.float64)
        C = np.array(rec["camera"]["camera_position"], dtype=np.float64)
        R = np.array(rec["camera"]["R_world_to_camera"], dtype=np.float64)
        gt_cam = R @ (Xw - C)

        # ONLY physical parameter given to CCTV: mounting height h above floor
        h_cam = float(C[2])

        inputs = processor(images=pil, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
            pred_depth = torch.nn.functional.interpolate(
                outputs.predicted_depth.unsqueeze(1),
                size=(H, W),
                mode="bicubic",
                align_corners=False,
            ).squeeze().cpu().numpy()

        d_raw = sample_bottom_band_depth(pred_depth, kx, ky)

        K_true = np.array(rec["camera"]["K"], dtype=np.float64)
        K_est = np.array(rec["camera_estimated"]["K"], dtype=np.float64)
        K_fov55 = make_fov_K(W, H, 55.0)

        for tag, K_use in [("K_est", K_est), ("fov55", K_fov55), ("K_true", K_true)]:
            plane = fit_floor_plane_ransac(pred_depth, K_use)
            if plane is not None:
                n, d_plane_raw = plane
                scale = h_cam / d_plane_raw
                if tag == "K_est":
                    ransac_ok += 1
                    scales.append(scale)
            else:
                n = None
                scale = 1.0

            z_scaled = d_raw * scale
            p_depth = backproject(kx, ky, z_scaled, K_use)

            if n is not None:
                # Ray intersection with floor plane: n^T (z * ray) + h_cam = 0 => z = -h_cam / (n^T ray)
                fx, fy = float(K_use[0, 0]), float(K_use[1, 1])
                cx, cy = float(K_use[0, 2]), float(K_use[1, 2])
                ray = np.array([(kx - cx) / fx, (ky - cy) / fy, 1.0], dtype=np.float64)
                denom = float(np.dot(n, ray))
                if denom < -0.05:
                    z_floor = -h_cam / denom
                    # Hybrid: if depth point is within 0.6m of floor plane or behind floor, trust floor intersection
                    signed_dist_to_floor = abs(float(np.dot(n, p_depth)) + h_cam)
                    if signed_dist_to_floor < 0.6 or z_scaled > z_floor:
                        p_hybrid = backproject(kx, ky, z_floor, K_use)
                    else:
                        p_hybrid = p_depth
                else:
                    p_hybrid = p_depth
            else:
                p_hybrid = p_depth

            for mname, p_pred in [(f"height_depth_{tag}", p_depth), (f"height_hybrid_{tag}", p_hybrid)]:
                err = float(np.linalg.norm(p_pred - gt_cam))
                modes[mname].append(err)
                seqs[mname].append((rec["scene_id"], p_pred, gt_cam))
                if rec["fire_surface"] == "floor":
                    floor_errs[mname].append(err)
                else:
                    elev_errs[mname].append(err)

        if i % 20 == 0 or i == len(vis_samples):
            print(
                f"  Processed {i}/{len(vis_samples)} | "
                f"K_est depth={np.mean(modes['height_depth_K_est']):.3f}m | "
                f"K_est hybrid={np.mean(modes['height_hybrid_K_est']):.3f}m | "
                f"fov55 hybrid={np.mean(modes['height_hybrid_fov55']):.3f}m",
                flush=True,
            )

    summary = {
        "model": model_id,
        "frames": len(vis_samples),
        "ransac_floor_success": f"{ransac_ok}/{len(vis_samples)}",
        "mean_scale_factor": round(float(np.mean(scales)), 3) if scales else None,
        "results": {},
    }
    for mname in modes:
        gated_errs = apply_temporal_gate(seqs[mname], jump_m=0.85)
        summary["results"][mname] = {
            "all_raw": summarize(modes[mname]),
            "all_with_gate_0.85m": summarize(gated_errs),
            "floor_raw": summarize(floor_errs[mname]),
            "elevated_raw": summarize(elev_errs[mname]),
        }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SUMMARY (1-CCTV HEIGHT-ONLY, ZERO MESH / ZERO PnP) ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

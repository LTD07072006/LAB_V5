"""
Validate zero-manual-tilt (auto n_cam) estimators on `val.jsonl` (88 visible frames, 36 scenes).
Strict val-only tuning before touching `test.jsonl`.
"""

import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "D:/LAB/.hf_cache")
os.environ.setdefault("TORCH_HOME", "D:/LAB/.torch_cache")

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


DATA_DIR = Path("D:/LAB/SAM_Experiment/working/synthetic_fire_3d_v3")
VAL_MAN = DATA_DIR / "val.jsonl"


def estimate_ncam_vertical_vp(bgr: np.ndarray, K: np.ndarray, seed: int = 42):
    """
    Estimate camera-frame floor normal n_cam (= world +Z direction in camera frame)
    from vertical structural edges using OpenCV LSD + RANSAC vanishing point.
    Note: vertical lines in indoor rooms are parallel to world +Z = floor normal!
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines, _, _, _ = lsd.detect(gray)
    if lines is None or len(lines) < 4:
        return None

    H, W = gray.shape
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])

    # Convert near-vertical segments (within +-18 deg of image vertical) to great-circle normals in K^-1 space
    great_circles = []
    weights = []
    for ln in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = [float(v) for v in ln]
        dx, dy = x2 - x1, y2 - y1
        length = float(np.hypot(dx, dy))
        if length < max(18.0, 0.03 * H):
            continue
        ang_from_vert = np.rad2deg(np.arctan2(abs(dx), abs(dy) + 1e-9))
        if ang_from_vert > 18.0:
            continue
        p1 = np.array([(x1 - cx) / fx, (y1 - cy) / fy, 1.0], dtype=np.float64)
        p2 = np.array([(x2 - cx) / fx, (y2 - cy) / fy, 1.0], dtype=np.float64)
        gc = np.cross(p1, p2)
        gn = np.linalg.norm(gc)
        if gn < 1e-8:
            continue
        great_circles.append(gc / gn)
        weights.append(length)

    if len(great_circles) < 3:
        return None

    G = np.array(great_circles, dtype=np.float64)  # (M, 3)
    W_arr = np.array(weights, dtype=np.float64)
    M = len(G)

    rng = np.random.default_rng(seed)
    best_score = -1.0
    best_inliers = None
    # Angular residual threshold: sin(1.5 deg) ~ 0.026
    ang_thresh = np.sin(np.deg2rad(1.5))

    n_iters = min(300, M * (M - 1) // 2 + 1)
    for _ in range(n_iters):
        i, j = rng.choice(M, size=2, replace=False)
        v = np.cross(G[i], G[j])
        vn = np.linalg.norm(v)
        if vn < 1e-8:
            continue
        v = v / vn
        # Vertical VP must point roughly along camera Y (|v_y| > 0.75)
        if abs(v[1]) < 0.75:
            continue
        if v[1] > 0:
            v = -v
        # Physical CCTV tilt check: pitch_down = arcsin(-v_z) in [-5, 45] deg
        pitch_deg = np.rad2deg(np.arcsin(np.clip(-v[2], -1.0, 1.0)))
        if not (-2.0 <= pitch_deg <= 45.0):
            continue
        res = np.abs(G @ v)
        inliers = res < ang_thresh
        score = float((W_arr * inliers).sum())
        if score > best_score:
            best_score = score
            best_inliers = inliers

    if best_inliers is None or best_inliers.sum() < 3:
        return None

    # Weighted SVD refinement on inlier great-circle normals
    G_in = G[best_inliers] * np.sqrt(W_arr[best_inliers])[:, None]
    _, _, vt = np.linalg.svd(G_in, full_matrices=False)
    v_ref = vt[-1]
    if v_ref[1] > 0:
        v_ref = -v_ref
    return v_ref / np.linalg.norm(v_ref)


def estimate_ncam_depth_ransac(depth_map: np.ndarray, K: np.ndarray, v_min: float = 0.50, n_iter: int = 250, seed: int = 42):
    """Estimate floor normal n_cam from RANSAC plane fit on lower-half metric depth."""
    H, W = depth_map.shape
    vs = np.linspace(int(v_min * H), int(0.96 * H), 44, dtype=int)
    us = np.linspace(int(0.06 * W), int(0.94 * W), 60, dtype=int)
    uu, vv = np.meshgrid(us, vs)
    uu = uu.ravel().astype(np.float64)
    vv = vv.ravel().astype(np.float64)
    zz = depth_map[vv.astype(int), uu.astype(int)].astype(np.float64)
    valid = np.isfinite(zz) & (zz > 0.3)
    uu, vv, zz = uu[valid], vv[valid], zz[valid]
    if len(zz) < 50:
        return None

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    pts = np.stack([(uu - cx) / fx * zz, (vv - cy) / fy * zz, zz], axis=1)

    rng = np.random.default_rng(seed)
    N = len(pts)
    best_inliers = None
    best_cnt = -1
    thresh = max(0.05, 0.035 * float(np.median(zz)))

    for _ in range(n_iter):
        idx = rng.choice(N, size=3, replace=False)
        p0, p1, p2 = pts[idx[0]], pts[idx[1]], pts[idx[2]]
        n = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(n)
        if norm < 1e-6:
            continue
        n = n / norm
        if abs(n[1]) < 0.65:
            continue
        if n[1] > 0:
            n = -n
        d = -float(np.dot(n, p0))
        if d <= 0.3:
            continue
        inliers = np.abs(pts @ n + d) < thresh
        cnt = int(inliers.sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_inliers = inliers

    if best_inliers is None or best_cnt < 25:
        return None
    in_pts = pts[best_inliers]
    centroid = in_pts.mean(axis=0)
    _, _, vt = np.linalg.svd(in_pts - centroid, full_matrices=False)
    n = vt[-1]
    if n[1] > 0:
        n = -n
    return n / np.linalg.norm(n)


def angles_from_ncam(n: np.ndarray):
    pitch = float(np.rad2deg(np.arcsin(np.clip(-n[2], -1.0, 1.0))))
    roll = float(np.rad2deg(np.arctan2(n[0], -n[1])))
    return pitch, roll


def main():
    rows = [json.loads(ln) for ln in VAL_MAN.open("r", encoding="utf-8")]
    vis = [r for r in rows if r["fire_visible"]]
    print(f"Loaded {len(vis)} visible val frames across {len(set(r['scene_id'] for r in vis))} scenes.", flush=True)

    # First check VP (fast, <2s) on all 88 frames
    vp_ok = 0
    vp_ang_errs, vp_pitch_errs, vp_roll_errs = [], [], []
    scene_cache_vp = {}
    for r in vis:
        img_path = Path(r["image_path"])
        if not img_path.is_absolute():
            img_path = DATA_DIR / img_path
        bgr = cv2.imread(str(img_path))
        K_est = np.array(r["camera_estimated"]["K"], dtype=np.float64)
        R_true = np.array(r["camera"]["R_world_to_camera"], dtype=np.float64)
        n_gt = R_true[:, 2]
        p_gt, r_gt = angles_from_ncam(n_gt)

        n_vp = estimate_ncam_vertical_vp(bgr, K_est)
        if n_vp is not None:
            vp_ok += 1
            ang = float(np.rad2deg(np.arccos(np.clip(np.dot(n_vp, n_gt), -1.0, 1.0))))
            p_vp, r_vp = angles_from_ncam(n_vp)
            vp_ang_errs.append(ang)
            vp_pitch_errs.append(abs(p_vp - p_gt))
            vp_roll_errs.append(abs(r_vp - r_gt))

    print(
        f"[Vertical VP] success={vp_ok}/{len(vis)} | "
        f"angle_err mean={np.mean(vp_ang_errs):.2f} deg med={np.median(vp_ang_errs):.2f} deg | "
        f"pitch_mae={np.mean(vp_pitch_errs):.2f} deg | roll_mae={np.mean(vp_roll_errs):.2f} deg",
        flush=True,
    )

    # Second check DAv2 floor normal RANSAC on 1st visible frame per val scene (only ~22 scenes!)
    model_id = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id)
    model.eval()

    seen_scenes = {}
    for r in vis:
        sc = r["scene_id"]
        if sc not in seen_scenes:
            seen_scenes[sc] = r

    depths = {}
    for sc, r in seen_scenes.items():
        img_path = Path(r["image_path"])
        if not img_path.is_absolute():
            img_path = DATA_DIR / img_path
        pil = Image.open(img_path).convert("RGB")
        W, H = pil.size
        inputs = processor(images=pil, return_tensors="pt")
        with torch.no_grad():
            out = model(**inputs)
            depth = torch.nn.functional.interpolate(
                out.predicted_depth.unsqueeze(1), size=(H, W), mode="bicubic", align_corners=False
            ).squeeze().cpu().numpy()
        depths[sc] = depth

    for vmin in [0.50, 0.62, 0.72]:
        dav_ang_errs, dav_pitch_errs, dav_pitch_signed, dav_roll_errs = [], [], [], []
        for sc, r in seen_scenes.items():
            K_est = np.array(r["camera_estimated"]["K"], dtype=np.float64)
            R_true = np.array(r["camera"]["R_world_to_camera"], dtype=np.float64)
            n_gt = R_true[:, 2]
            p_gt, r_gt = angles_from_ncam(n_gt)
            n_dav = estimate_ncam_depth_ransac(depths[sc], K_est, v_min=vmin)
            if n_dav is not None:
                ang = float(np.rad2deg(np.arccos(np.clip(np.dot(n_dav, n_gt), -1.0, 1.0))))
                p_d, r_d = angles_from_ncam(n_dav)
                dav_ang_errs.append(ang)
                dav_pitch_errs.append(abs(p_d - p_gt))
                dav_pitch_signed.append(p_d - p_gt)
                dav_roll_errs.append(abs(r_d - r_gt))
        print(
            f"[DAv2 RANSAC vmin={vmin:.2f}] ok={len(dav_ang_errs)}/{len(seen_scenes)} | "
            f"ang mean={np.mean(dav_ang_errs):.2f} med={np.median(dav_ang_errs):.2f} | "
            f"pitch_mae={np.mean(dav_pitch_errs):.2f} bias={np.mean(dav_pitch_signed):+.2f} | "
            f"roll_mae={np.mean(dav_roll_errs):.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()

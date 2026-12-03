"""
Test Direction 2: Pure-Geometry Manhattan Horizontal Vanishing Point + Vertical VP Roll
on `val.jsonl` (22 scenes), using 4-frame CCTV startup temporal averaging (denoises sensor grain
without blurring 1-px structural floor lines!) + morphological Top-Hat + HoughLinesP + RANSAC.
Zero AI models, pure OpenCV geometry!
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("D:/LAB/FireGrounder-V3")
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))

from cctv_geometry_3d import (  # noqa: E402
    estimate_roll_from_vertical_vp,
    floor_normal_from_tilt,
    tilt_from_floor_normal,
)


DATA_DIR = Path("D:/LAB/SAM_Experiment/working/synthetic_fire_3d_v3")
VAL_MAN = DATA_DIR / "val.jsonl"


def detect_floor_perspective_lines(bgr: np.ndarray, fire_box=None) -> np.ndarray:
    """
    Detect thin receding floor/structural lines without blurring 1-px edges:
      - Morphological White Top-Hat (7x7) isolates thin bright tile/grid/grout lines
      - Also combines LSD on unblurred grayscale for high-contrast architectural edges
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    y0 = int(0.60 * H)

    # Mask: lower 40% floor zone minus fire box
    mask = np.zeros((H, W), dtype=np.uint8)
    mask[y0:, :] = 255
    if fire_box is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in fire_box]
        mask[max(0, y1 - 12) : min(H, y2 + 12), max(0, x1 - 12) : min(W, x2 + 12)] = 0

    segs = []
    # 1. White Top-Hat + Black Top-Hat on lower floor region
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
    roi_th = cv2.bitwise_and(tophat, mask)
    # Threshold top 8% strongest thin-line pixels inside floor ROI
    vals = roi_th[mask > 0]
    thr = max(4, int(np.percentile(vals, 93))) if len(vals) > 0 else 8
    bw = (roi_th >= thr).astype(np.uint8) * 255

    lines_h = cv2.HoughLinesP(
        bw,
        rho=1.0,
        theta=np.pi / 720.0,
        threshold=30,
        minLineLength=max(35, int(0.06 * W)),
        maxLineGap=14,
    )
    if lines_h is not None:
        segs.append(np.asarray(lines_h, dtype=np.float64).reshape(-1, 4))

    # 2. Also LSD on lower region for real-world high-contrast edges
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines_lsd, _, _, _ = lsd.detect(gray[y0:, :])
    if lines_lsd is not None:
        arr = np.asarray(lines_lsd, dtype=np.float64).reshape(-1, 4)
        arr[:, 1] += y0
        arr[:, 3] += y0
        segs.append(arr)

    if not segs:
        return np.zeros((0, 4), dtype=np.float64)
    return np.vstack(segs)


def estimate_ncam_horizontal_vp(
    bgr: np.ndarray,
    K: np.ndarray,
    fire_box=None,
    seed: int = 42,
):
    H, W = bgr.shape[:2]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])

    roll_deg = estimate_roll_from_vertical_vp(bgr, K, seed=seed)
    if roll_deg is None or abs(roll_deg) > 15.0:
        roll_deg = 0.0
    r_rad = np.deg2rad(roll_deg)

    all_segs = detect_floor_perspective_lines(bgr, fire_box=fire_box)
    if len(all_segs) < 4:
        return None

    great_circles = []
    weights = []
    for x1, y1, x2, y2 in all_segs:
        dx, dy = x2 - x1, y2 - y1
        length = float(np.hypot(dx, dy))
        if length < max(30.0, 0.05 * W):
            continue
        ang_from_vert = float(np.rad2deg(np.arctan2(abs(dx), abs(dy) + 1e-9)))
        if not (6.0 <= ang_from_vert <= 84.0):
            continue
        p1 = np.array([(x1 - cx) / fx, (y1 - cy) / fy, 1.0], dtype=np.float64)
        p2 = np.array([(x2 - cx) / fx, (y2 - cy) / fy, 1.0], dtype=np.float64)
        gc = np.cross(p1, p2)
        gn = np.linalg.norm(gc)
        if gn < 1e-8:
            continue
        great_circles.append(gc / gn)
        weights.append(length * length)

    if len(great_circles) < 3:
        return None

    G = np.array(great_circles, dtype=np.float64)
    W_arr = np.array(weights, dtype=np.float64)
    M = len(G)

    rng = np.random.default_rng(seed)
    ang_thresh = np.sin(np.deg2rad(0.5))
    best_score = -1.0
    best_inliers = None

    n_iters = min(1000, M * (M - 1) // 2 + 1)
    for _ in range(n_iters):
        i, j = rng.choice(M, size=2, replace=False)
        v = np.cross(G[i], G[j])
        vn = np.linalg.norm(v)
        if vn < 1e-8:
            continue
        v = v / vn
        if v[2] < 0:
            v = -v
        if v[2] < 0.45:
            continue
        # Implied pitch from n_cam(p, r)^T v = 0:
        #   n_cam = [sin(r)cos(p), -cos(r)cos(p), -sin(p)]
        #   (sin(r)*vx - cos(r)*vy)*cos(p) - vz*sin(p) = 0
        #   => tan(p) = (sin(r)*vx - cos(r)*vy) / vz
        pitch_cand = float(np.rad2deg(np.arctan2(np.sin(r_rad) * v[0] - np.cos(r_rad) * v[1], v[2])))
        if not (1.0 <= pitch_cand <= 45.0):
            continue
        inliers = np.abs(G @ v) < ang_thresh
        score = float((W_arr * inliers).sum())
        if score > best_score:
            best_score = score
            best_inliers = inliers

    if best_inliers is None or int(best_inliers.sum()) < 3:
        return None

    G_in = G[best_inliers] * np.sqrt(W_arr[best_inliers])[:, None]
    _, _, vt = np.linalg.svd(G_in, full_matrices=False)
    v1 = vt[-1]
    if v1[2] < 0:
        v1 = -v1
    v1 /= np.linalg.norm(v1)

    pitch_deg = float(np.rad2deg(np.arctan2(np.sin(r_rad) * v1[0] - np.cos(r_rad) * v1[1], v1[2])))
    pitch_deg = float(np.clip(pitch_deg, 1.0, 60.0))
    n_cam = floor_normal_from_tilt(pitch_deg, roll_deg)
    return n_cam, pitch_deg, roll_deg, int(best_inliers.sum()), M


def main():
    rows = [json.loads(l) for l in VAL_MAN.open("r", encoding="utf-8")]
    by_scene = defaultdict(list)
    for r in rows:
        by_scene[r["scene_id"]].append(r)

    vis_scenes = sorted({r["scene_id"] for r in rows if r["fire_visible"]})
    p_errs, r_errs, ang_errs, lats = [], [], [], []
    ok = 0

    for sc in vis_scenes:
        sc_rows = by_scene[sc]
        # Average the 4 startup frames of the static CCTV scene to cancel sensor grain
        imgs = []
        for rr in sc_rows:
            img_p = Path(rr["image_path"])
            if not img_p.is_absolute():
                img_p = DATA_DIR / img_p
            imgs.append(cv2.imread(str(img_p)).astype(np.float32))
        bgr_mean = np.mean(imgs, axis=0).astype(np.uint8)

        r0 = [rr for rr in sc_rows if rr["fire_visible"]][0]
        K_est = np.array(r0["camera_estimated"]["K"], dtype=np.float64)
        R_gt = np.array(r0["camera"]["R_world_to_camera"], dtype=np.float64)
        n_gt = R_gt[:, 2]
        p_gt, r_gt = tilt_from_floor_normal(n_gt)

        t0 = time.perf_counter()
        res = estimate_ncam_horizontal_vp(bgr_mean, K_est, fire_box=r0.get("bbox_xyxy"))
        lats.append((time.perf_counter() - t0) * 1000.0)

        if res is None:
            print(f"{sc}: FAILED", flush=True)
            continue
        ok += 1
        n_est, p_est, r_est, n_in, n_tot = res
        ang = float(np.rad2deg(np.arccos(np.clip(np.dot(n_est, n_gt), -1.0, 1.0))))
        p_errs.append(abs(p_est - p_gt))
        r_errs.append(abs(r_est - r_gt))
        ang_errs.append(ang)
        if ok <= 12:
            print(
                f"{sc} | {lats[-1]:.1f}ms | gt_p={p_gt:.2f} est_p={p_est:.2f} (err={abs(p_est-p_gt):.2f}) | "
                f"est_r={r_est:.2f} | inliers={n_in}/{n_tot}",
                flush=True,
            )

    if p_errs:
        print(
            f"\n[Horizontal VP (4-frame mean + TopHat) on val] ok={ok}/{len(vis_scenes)} | avg={np.mean(lats):.1f}ms | "
            f"pitch_mae={np.mean(p_errs):.2f} deg (med={np.median(p_errs):.2f}, p95={np.percentile(p_errs, 95):.2f}) | "
            f"roll_mae={np.mean(r_errs):.2f} deg | ang_mae={np.mean(ang_errs):.2f} deg",
            flush=True,
        )


if __name__ == "__main__":
    main()

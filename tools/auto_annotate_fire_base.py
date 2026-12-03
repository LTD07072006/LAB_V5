"""Auto-Annotation of Fire BASE Keypoint from Bounding Boxes (Ding et al. 2025 style).

Converts standard 5-column YOLO fire detection labels (cls cx cy w h) into
8-column YOLO-Pose labels (cls cx cy w h kx ky vis) with an automatic QA gate
(auto_accept vs needs_review).

Usage:
  # 1. Benchmark against hand-labeled GT validation set (blind to GT keypoints)
  python tools/auto_annotate_fire_base.py --benchmark

  # 2. Auto-annotate a new external 5-column YOLO dataset
  python tools/auto_annotate_fire_base.py \
      --images path/to/images \
      --labels path/to/5col_labels \
      --out path/to/8col_labels_out \
      --vis-out path/to/vis_samples
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


@dataclass
class AutoKeypointResult:
    kx: float
    ky: float
    qa_score: float          # [0, 1] confidence in auto-annotation
    tier: str                # "auto_accept" | "needs_review"
    reason: str
    mask_frac: float = 0.0
    x_spread_norm: float = 0.0
    bottom_gap_norm: float = 0.0


def is_grayscale_bgr(bgr: np.ndarray, thr: float = 0.05) -> bool:
    """Detect IR / grayscale frames where color rules do not apply."""
    a = bgr.astype(np.float32)
    mx = a.max(axis=2)
    mn = a.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1.0), 0.0)
    return float(sat.mean()) < thr


def extract_flame_mask(roi_bgr: np.ndarray, is_ir: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Extract binary flame mask and intensity weight map inside a bounding box ROI.

    Returns:
        mask (H, W) uint8 {0, 255}
        weight (H, W) float32 intensity weight for centroid calculation
    """
    h, w = roi_bgr.shape[:2]
    if h < 2 or w < 2:
        return np.zeros((h, w), dtype=np.uint8), np.zeros((h, w), dtype=np.float32)

    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    if is_ir:
        # In IR / grayscale images, flame is typically the brightest region
        thr_val, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if thr_val < 120:
            _, mask = cv2.threshold(gray, max(140, int(np.percentile(gray, 75))), 255, cv2.THRESH_BINARY)
        weight = gray.astype(np.float32) / 255.0
        return mask, weight

    # RGB/BGR color + luminance multi-cue flame segmentation
    ycrcb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)
    Y, Cr, Cb = cv2.split(ycrcb)

    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)

    B, G, R = cv2.split(roi_bgr)

    # Cue 1: Classic YCrCb flame rule (Celik et al. / Chen et al.)
    ycrcb_fire = (Y > 110) & (Cr > 138) & (Cr > Cb + 12)

    # Cue 2: HSV warm saturated flame
    hsv_fire = ((H <= 38) | (H >= 168)) & (S >= 55) & (V >= 130)

    # Cue 3: White-hot flame core (very bright, often saturated to white in center)
    # Require R >= B - 5 so pure blue LEDs are excluded
    bright_core = (V >= 235) & (R >= 220) & (G >= 180) & (R.astype(np.int16) >= B.astype(np.int16) - 5)

    # Cue 4: Warm RGB dominance
    rgb_warm = (R > 160) & (R.astype(np.int16) > B.astype(np.int16) + 35) & (G.astype(np.int16) > B.astype(np.int16) + 5)

    raw_mask = ((ycrcb_fire & hsv_fire) | (rgb_warm & (V >= 140)) | bright_core).astype(np.uint8) * 255

    # Morphological cleanup (remove 1-pixel salt noise while preserving thin flames)
    if min(h, w) >= 12:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        raw_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, k)
        raw_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, k)

    # Keep significant connected components (drop tiny isolated glare specks)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_mask, connectivity=8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = int(areas.max())
        keep_mask = np.zeros_like(raw_mask)
        for lbl in range(1, num_labels):
            a = int(stats[lbl, cv2.CC_STAT_AREA])
            # Keep main flame and any substantial secondary lobe (>= 15% of largest)
            if a >= max(6, int(0.15 * max_area)):
                keep_mask[labels == lbl] = 255
        raw_mask = keep_mask

    # Intensity weight: combine luminance and Cr redness
    weight = (0.65 * (V.astype(np.float32) / 255.0) + 0.35 * np.clip((Cr.astype(np.float32) - 128.0) / 127.0, 0.0, 1.0))
    return raw_mask, weight


def auto_annotate_m0_box_bottom(box_xyxy: tuple[float, float, float, float]) -> tuple[float, float]:
    """Method 0: Naive box bottom-center."""
    x1, y1, x2, y2 = box_xyxy
    return (0.5 * (x1 + x2), y2)


def auto_annotate_m1_mask_bottom_band(
    img_bgr: np.ndarray,
    box_xyxy: tuple[float, float, float, float],
    is_ir: bool = False,
    band_frac: float = 0.15,
) -> tuple[float, float, dict]:
    """Method 1: Flame-Mask Bottom-Band Centroid (Ding et al. 2025 style)."""
    H_img, W_img = img_bgr.shape[:2]
    x1, y1, x2, y2 = box_xyxy
    ix1 = max(0, min(W_img - 1, int(math.floor(x1))))
    iy1 = max(0, min(H_img - 1, int(math.floor(y1))))
    ix2 = max(ix1 + 1, min(W_img, int(math.ceil(x2))))
    iy2 = max(iy1 + 1, min(H_img, int(math.ceil(y2))))

    roi = img_bgr[iy1:iy2, ix1:ix2]
    rh, rw = roi.shape[:2]
    mask, weight = extract_flame_mask(roi, is_ir=is_ir)

    ys, xs = np.nonzero(mask)
    total_px = max(1, rh * rw)
    mask_frac = float(len(ys)) / total_px

    if len(ys) < 4 or mask_frac < 0.015:
        # Fallback to box bottom-center
        return 0.5 * (x1 + x2), y2, {
            "mask_frac": mask_frac,
            "x_spread_norm": 1.0,
            "bottom_gap_norm": 1.0,
            "used_fallback": True,
        }

    # Robust bottom of flame mask (98th percentile of y)
    y_bot = float(np.percentile(ys, 98))
    y_top = float(np.percentile(ys, 2))
    flame_h = max(1.0, y_bot - y_top)

    # Select bottom band of the flame mask
    band_h = max(2.0, band_frac * flame_h)
    band_sel = ys >= (y_bot - band_h)
    b_xs = xs[band_sel]
    b_ys = ys[band_sel]
    b_w = weight[b_ys, b_xs] + 1e-4

    kx_local = float(np.sum(b_xs * b_w) / np.sum(b_w))
    ky_local = y_bot

    # Diagnostic metrics for QA gate
    x_spread_norm = float(np.std(b_xs) / max(1.0, rw))
    bottom_gap_norm = float(max(0.0, (rh - 1) - y_bot) / max(1.0, rh))

    return ix1 + kx_local, iy1 + ky_local, {
        "mask_frac": mask_frac,
        "x_spread_norm": x_spread_norm,
        "bottom_gap_norm": bottom_gap_norm,
        "used_fallback": False,
        "y_bot_local": y_bot,
        "rh": rh,
        "rw": rw,
    }


def auto_annotate_m2_adaptive_qa(
    img_bgr: np.ndarray,
    box_xyxy: tuple[float, float, float, float],
    is_ir: bool = False,
) -> AutoKeypointResult:
    """Method 2: Adaptive Flame-Mask + Box-Bottom Prior + Automatic QA Gate."""
    x1, y1, x2, y2 = box_xyxy
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    kx_m1, ky_m1, info = auto_annotate_m1_mask_bottom_band(img_bgr, box_xyxy, is_ir=is_ir, band_frac=0.15)
    mask_frac = info["mask_frac"]
    x_spread = info["x_spread_norm"]
    bottom_gap = info["bottom_gap_norm"]

    if info["used_fallback"]:
        return AutoKeypointResult(
            kx=0.5 * (x1 + x2),
            ky=y2,
            qa_score=0.20,
            tier="needs_review",
            reason="sparse_flame_mask",
            mask_frac=mask_frac,
            x_spread_norm=x_spread,
            bottom_gap_norm=bottom_gap,
        )

    # Physics-informed Y refinement:
    # Human annotators place BASE at the physical fuel/floor contact at the bottom of the fire.
    # Sometimes dark smoke or fuel obscures the last 3-10% of the flame bottom, making mask y_bot
    # sit slightly higher than the true box bottom y2.
    # If bottom_gap <= 0.12 (mask reaches near box bottom), trust mask y_bot closely (weight 0.65) + y2 (0.35).
    # If bottom_gap > 0.25 (mask ends high up inside box, e.g. floating flame or dark base), flag for review.
    if bottom_gap <= 0.15:
        ky_final = 0.55 * ky_m1 + 0.45 * y2
    else:
        ky_final = 0.30 * ky_m1 + 0.70 * y2

    # Clamp cleanly inside box
    kx_final = float(np.clip(kx_m1, x1, x2))
    ky_final = float(np.clip(ky_final, y1 + 0.5 * bh, y2))

    # QA confidence score [0, 1]
    # High QA when:
    #   - Clear flame mask (mask_frac >= 0.05)
    #   - Flame reaches bottom of box (bottom_gap <= 0.12)
    #   - Narrow/focused base (x_spread <= 0.22) -> low horizontal ambiguity
    #   - Box is not huge full-frame wall of fire (bw * bh < 35% of image)
    H_img, W_img = img_bgr.shape[:2]
    area_frac = (bw * bh) / max(1.0, float(H_img * W_img))

    score = 1.0
    reasons = []
    if mask_frac < 0.05:
        score -= 0.30
        reasons.append("low_mask_frac")
    if bottom_gap > 0.15:
        score -= 0.35
        reasons.append("high_bottom_gap")
    if x_spread > 0.22:
        score -= 0.25
        reasons.append("wide_ambiguous_base")
    if area_frac > 0.25:
        score -= 0.25
        reasons.append("very_large_fire")
    if is_ir:
        score -= 0.15
        reasons.append("ir_grayscale")

    score = float(np.clip(score, 0.0, 1.0))
    tier = "auto_accept" if score >= 0.70 else "needs_review"
    reason = "ok" if not reasons else ",".join(reasons)

    return AutoKeypointResult(
        kx=kx_final,
        ky=ky_final,
        qa_score=score,
        tier=tier,
        reason=reason,
        mask_frac=mask_frac,
        x_spread_norm=x_spread,
        bottom_gap_norm=bottom_gap,
    )


def run_benchmark(vis_out: Optional[Path] = None) -> None:
    """Benchmark M0, M1, M2 blindly against hand-labeled GT keypoints on validation set."""
    val_img_dir = Path("DDAF_Reproduction/work/data/val/images")
    val_lbl_dir = Path("datasets/home-fire-dataset/val/labels")

    if not val_img_dir.exists() or not val_lbl_dir.exists():
        raise FileNotFoundError(f"Missing validation dirs: {val_img_dir} or {val_lbl_dir}")

    if vis_out is not None:
        vis_out.mkdir(parents=True, exist_ok=True)

    errs_m0, errs_m1, errs_m2 = [], [], []
    dx_m0, dx_m1, dx_m2 = [], [], []
    dy_m0, dy_m1, dy_m2 = [], [], []
    norm_errs_m0, norm_errs_m1, norm_errs_m2 = [], [], []
    m2_accept_errs, m2_review_errs = [], []
    m2_accept_norm, m2_review_norm = [], []
    reason_counts: dict[str, int] = {}

    vis_saved = 0
    total_instances = 0
    skipped_foreign_kpt = 0
    total_images = 0

    for lbl_path in sorted(val_lbl_dir.glob("*.txt")):
        lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
        if not lines:
            continue
        img_path = val_img_dir / lbl_path.with_suffix(".jpg").name
        if not img_path.exists():
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        H, W = img.shape[:2]
        is_ir = is_grayscale_bgr(img)
        total_images += 1

        vis_img = img.copy() if (vis_out is not None and vis_saved < 12) else None

        for ln in lines:
            parts = ln.split()
            if len(parts) < 8:
                continue
            cx, cy, bw, bh, gx, gy, vis = map(float, parts[1:8])
            if vis <= 0 or min(bw, bh) <= 0:
                continue

            x1 = (cx - bw / 2.0) * W
            y1 = (cy - bh / 2.0) * H
            x2 = (cx + bw / 2.0) * W
            y2 = (cy + bh / 2.0) * H
            box = (x1, y1, x2, y2)
            gt_pt = (gx * W, gy * H)
            diag = max(1.0, math.hypot(x2 - x1, y2 - y1))

            # Skip secondary boxes in multi-fire labels that carry a foreign primary keypoint
            pad_x = max(15.0, 0.25 * (x2 - x1))
            pad_y = max(15.0, 0.25 * (y2 - y1))
            if not (x1 - pad_x <= gt_pt[0] <= x2 + pad_x and y1 - pad_y <= gt_pt[1] <= y2 + pad_y):
                skipped_foreign_kpt += 1
                continue

            # Blind predictions (only image + box, ZERO access to gt_pt)
            p0 = auto_annotate_m0_box_bottom(box)
            p1_x, p1_y, _ = auto_annotate_m1_mask_bottom_band(img, box, is_ir=is_ir)
            res2 = auto_annotate_m2_adaptive_qa(img, box, is_ir=is_ir)

            e0 = math.dist(p0, gt_pt)
            e1 = math.dist((p1_x, p1_y), gt_pt)
            e2 = math.dist((res2.kx, res2.ky), gt_pt)

            errs_m0.append(e0); dx_m0.append(abs(p0[0] - gt_pt[0])); dy_m0.append(abs(p0[1] - gt_pt[1]))
            errs_m1.append(e1); dx_m1.append(abs(p1_x - gt_pt[0])); dy_m1.append(abs(p1_y - gt_pt[1]))
            errs_m2.append(e2); dx_m2.append(abs(res2.kx - gt_pt[0])); dy_m2.append(abs(res2.ky - gt_pt[1]))

            norm_errs_m0.append(e0 / diag)
            norm_errs_m1.append(e1 / diag)
            norm_errs_m2.append(e2 / diag)

            if res2.tier == "auto_accept":
                m2_accept_errs.append(e2)
                m2_accept_norm.append(e2 / diag)
            else:
                m2_review_errs.append(e2)
                m2_review_norm.append(e2 / diag)

            reason_counts[res2.reason] = reason_counts.get(res2.reason, 0) + 1
            total_instances += 1

            if vis_img is not None:
                cv2.rectangle(vis_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 255), 2)
                # Green = Human GT, Blue = M0 box bottom, Red = M2 Auto-Annotated
                cv2.circle(vis_img, (int(gt_pt[0]), int(gt_pt[1])), 6, (0, 255, 0), -1)
                cv2.circle(vis_img, (int(p0[0]), int(p0[1])), 4, (255, 100, 0), -1)
                cv2.circle(vis_img, (int(res2.kx), int(res2.ky)), 5, (0, 0, 255), 2)
                cv2.putText(
                    vis_img,
                    f"{res2.tier} ({res2.qa_score:.2f}) e={e2:.1f}px",
                    (int(x1), max(16, int(y1) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA
                )

        if vis_img is not None and vis_out is not None:
            cv2.imwrite(str(vis_out / f"auto_{img_path.name}"), vis_img)
            vis_saved += 1

    def summarize(name: str, errs: list[float], nerrs: list[float]) -> dict:
        a = np.asarray(errs, dtype=np.float64)
        na = np.asarray(nerrs, dtype=np.float64)
        return {
            "method": name,
            "count": len(errs),
            "mean_px": float(a.mean()),
            "median_px": float(np.median(a)),
            "p90_px": float(np.percentile(a, 90)),
            "pck5_pct": float(np.mean(a <= 5.0) * 100.0),
            "pck10_pct": float(np.mean(a <= 10.0) * 100.0),
            "pck25_pct": float(np.mean(a <= 25.0) * 100.0),
            "norm_mean_pct_diag": float(na.mean() * 100.0),
            "norm_median_pct_diag": float(np.median(na) * 100.0),
        }

    s0 = summarize("M0: Box Bottom-Center (Naive)", errs_m0, norm_errs_m0)
    s1 = summarize("M1: Flame-Mask Bottom-Band (Ding et al.)", errs_m1, norm_errs_m1)
    s2 = summarize("M2: Adaptive Mask + Box Prior (All)", errs_m2, norm_errs_m2)
    s2_acc = summarize("M2 [Auto-Accept Tier]", m2_accept_errs, m2_accept_norm)
    s2_rev = summarize("M2 [Needs-Review Tier]", m2_review_errs, m2_review_norm)

    print("=" * 95)
    print(f"AUTO-ANNOTATION BENCHMARK — {total_images} images, {total_instances} matched boxes (skipped {skipped_foreign_kpt} foreign multi-box copies)")
    print("=" * 95)
    header = f"{'Method':<42} | {'N':>4} | {'Mean':>6} | {'Med':>5} | {'P90':>6} | {'@5px':>5} | {'@10px':>5} | {'@25px':>5} | {'%Diag':>5}"
    print(header)
    print("-" * 95)
    for s in (s0, s1, s2, s2_acc, s2_rev):
        print(
            f"{s['method']:<42} | {s['count']:>4} | "
            f"{s['mean_px']:>5.2f}p | {s['median_px']:>4.2f}p | {s['p90_px']:>5.1f}p | "
            f"{s['pck5_pct']:>4.1f}% | {s['pck10_pct']:>4.1f}% | {s['pck25_pct']:>4.1f}% | "
            f"{s['norm_mean_pct_diag']:>4.1f}%"
        )
    print("=" * 95)
    print(f"X/Y Median Error Breakdown:")
    print(f"  M0 (Box Bottom-Center) : |dx| med={np.median(dx_m0):.2f}px, |dy| med={np.median(dy_m0):.2f}px")
    print(f"  M1 (Mask Bottom-Band)  : |dx| med={np.median(dx_m1):.2f}px, |dy| med={np.median(dy_m1):.2f}px")
    print(f"  M2 (Adaptive + Prior)  : |dx| med={np.median(dx_m2):.2f}px, |dy| med={np.median(dy_m2):.2f}px")
    print(f"Auto-Accept Rate: {len(m2_accept_errs)}/{total_instances} ({len(m2_accept_errs)/max(1,total_instances)*100:.1f}%)")
    print("Top QA reasons:", sorted(reason_counts.items(), key=lambda kv: -kv[1])[:8])

    out_dir = Path("output/auto_annotate_benchmark")
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "total_images": total_images,
        "total_instances": total_instances,
        "summary": [s0, s1, s2, s2_acc, s2_rev],
        "auto_accept_rate": len(m2_accept_errs) / max(1, total_instances),
        "reason_counts": reason_counts,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved benchmark report to {out_dir / 'report.json'}")


def run_convert(images_dir: Path, labels_dir: Path, out_dir: Path, vis_out: Optional[Path] = None) -> None:
    """Convert a 5-column YOLO detection dataset into 8-column YOLO-Pose labels with QA report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if vis_out is not None:
        vis_out.mkdir(parents=True, exist_ok=True)

    qa_records = []
    accept_cnt, review_cnt, empty_cnt = 0, 0, 0
    vis_saved = 0

    for lbl_path in sorted(labels_dir.glob("*.txt")):
        lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
        out_lbl = out_dir / lbl_path.name
        if not lines:
            out_lbl.write_text("", encoding="utf-8")
            empty_cnt += 1
            continue

        img_path = None
        for ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
            cand = images_dir / lbl_path.with_suffix(ext).name
            if cand.exists():
                img_path = cand
                break
        if img_path is None:
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        H, W = img.shape[:2]
        is_ir = is_grayscale_bgr(img)

        out_lines = []
        vis_img = img.copy() if (vis_out is not None and vis_saved < 20) else None

        for ln in lines:
            parts = ln.split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            cx, cy, bw, bh = map(float, parts[1:5])
            x1 = (cx - bw / 2.0) * W
            y1 = (cy - bh / 2.0) * H
            x2 = (cx + bw / 2.0) * W
            y2 = (cy + bh / 2.0) * H

            res = auto_annotate_m2_adaptive_qa(img, (x1, y1, x2, y2), is_ir=is_ir)
            kx_n = float(np.clip(res.kx / W, 0.0, 1.0))
            ky_n = float(np.clip(res.ky / H, 0.0, 1.0))
            out_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {kx_n:.6f} {ky_n:.6f} 2")

            if res.tier == "auto_accept":
                accept_cnt += 1
            else:
                review_cnt += 1

            qa_records.append({
                "image": img_path.name,
                "tier": res.tier,
                "qa_score": round(res.qa_score, 3),
                "reason": res.reason,
                "keypoint_px": [round(res.kx, 1), round(res.ky, 1)],
            })

            if vis_img is not None:
                col = (0, 220, 0) if res.tier == "auto_accept" else (0, 165, 255)
                cv2.rectangle(vis_img, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
                cv2.circle(vis_img, (int(res.kx), int(res.ky)), 5, (0, 0, 255), -1)

        out_lbl.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")
        if vis_img is not None and vis_out is not None:
            cv2.imwrite(str(vis_out / f"vis_{img_path.name}"), vis_img)
            vis_saved += 1

    (out_dir / "qa_report.json").write_text(
        json.dumps({
            "auto_accept": accept_cnt,
            "needs_review": review_cnt,
            "empty_negatives": empty_cnt,
            "records": qa_records,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Converted labels -> {out_dir}: auto_accept={accept_cnt}, needs_review={review_cnt}, negatives={empty_cnt}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fire BASE Keypoint Auto-Annotation Tool")
    parser.add_argument("--benchmark", action="store_true", help="Benchmark on GT validation set")
    parser.add_argument("--images", type=Path, help="Input images dir (for convert mode)")
    parser.add_argument("--labels", type=Path, help="Input 5-col YOLO labels dir (for convert mode)")
    parser.add_argument("--out", type=Path, help="Output 8-col YOLO-Pose labels dir")
    parser.add_argument("--vis-out", type=Path, default=None, help="Optional dir to save sample visualizations")
    args = parser.parse_args()

    if args.benchmark:
        run_benchmark(vis_out=args.vis_out)
    elif args.images and args.labels and args.out:
        run_convert(args.images, args.labels, args.out, vis_out=args.vis_out)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

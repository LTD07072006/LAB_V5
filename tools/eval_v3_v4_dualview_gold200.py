"""Evaluate V3, V4 Targeted, Dual-View (Full+Flip @ 768px), and V3+V4+P0 Ensemble on Gold-200."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np

sys.path.insert(0, "tools")
import v4_pairwise_verifier as v

from ultralytics import YOLO
import ultralytics.nn.modules as modules
import ultralytics.nn.modules.head as head

if not hasattr(head, "Pose26") and hasattr(head, "Pose"):
    head.Pose26 = head.Pose
if not hasattr(modules, "Pose26") and hasattr(head, "Pose"):
    modules.Pose26 = head.Pose

GOLD_PATH = Path("kaggle_push/bundle/gold_200_clean.json")
IMG_DIR = Path("DDAF_Reproduction/work/data/test/images")
V3_WEIGHTS = Path("kaggle_push/bundle/v3_best.pt")
V4_WEIGHTS = Path("output/kaggle_run4_v7_results/runs/v4_targeted/weights/best.pt")
P0_PATH = Path("output/v4_research_rescue/pairwise_verifier.joblib")
OUT_DIR = Path("output/v4_dualview_gold200")


def run_yolo_view(model: YOLO, img_bgr: np.ndarray, source: str, conf: float = 0.15, imgsz: int = 768, flipped: bool = False) -> list[v.Detection]:
    H, W = img_bgr.shape[:2]
    inp = cv2.flip(img_bgr, 1) if flipped else img_bgr
    res = model.predict(inp, conf=conf, imgsz=imgsz, verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0 or res.keypoints is None:
        return []

    boxes = res.boxes.xyxy.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    kpts = res.keypoints.xy.cpu().numpy()
    kp_confs = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else None

    out = []
    for i, (bx, cf) in enumerate(zip(boxes, confs)):
        if i >= len(kpts) or len(kpts[i]) == 0:
            continue
        x1, y1, x2, y2 = map(float, bx)
        kx, ky = map(float, kpts[i][0])
        if flipped:
            x1, x2 = W - x2, W - x1
            kx = W - kx
        kc = float(kp_confs[i][0]) if (kp_confs is not None and i < len(kp_confs) and len(kp_confs[i]) > 0) else float(cf)
        if x2 <= x1 or y2 <= y1:
            continue
        out.append(v.Detection(
            point=(kx, ky),
            box=(x1, y1, x2, y2),
            confidence=float(cf),
            keypoint_confidence=kc,
            source=source,
        ))
    return out


def det_to_dict(d: v.Detection) -> dict:
    return {
        "point": list(d.point),
        "box": list(d.box),
        "conf": d.confidence,
        "kp_conf": d.keypoint_confidence,
        "source": d.source,
    }


def summarize_metrics(label: str, errs: list[float], total: int) -> dict:
    finite = [e for e in errs if e is not None and math.isfinite(e)]
    n = len(finite)
    arr = np.asarray(finite, dtype=np.float64) if n else np.empty(0)
    res = {
        "label": label,
        "detected": n,
        "total": total,
        "recall_pct": round(100.0 * n / total, 1),
        "mae_px": round(float(arr.mean()), 2) if n else None,
        "median_px": round(float(np.median(arr)), 2) if n else None,
        "pck10_pct": round(float(np.mean(arr <= 10.0) * 100.0), 1) if n else 0.0,
        "pck25_pct": round(float(np.mean(arr <= 25.0) * 100.0), 1) if n else 0.0,
        "pck50_pct": round(float(np.mean(arr <= 50.0) * 100.0), 1) if n else 0.0,
        "over100": int(np.sum(arr > 100.0)) if n else 0,
    }
    print(
        f"{label:<36} | MAE={res['mae_px']:6.2f}px | Med={res['median_px']:5.2f}px | "
        f"PCK@10={res['pck10_pct']:5.1f}% | PCK@25={res['pck25_pct']:5.1f}% | "
        f"PCK@50={res['pck50_pct']:5.1f}% | >100={res['over100']:>2} | Recall={n}/{total} ({res['recall_pct']:.1f}%)"
    )
    return res


def dual_view_consensus_pick(full_cands: list[v.Detection], flip_cands: list[v.Detection], base: v.Detection | None) -> v.Detection | None:
    """Pick strongest Dual-View (full+flip <= 15px) pair, or fallback to base/full."""
    pairs = []
    for cf in full_cands:
        for cl in flip_cands:
            d_ff = math.dist(cf.point, cl.point)
            if d_ff <= 15.0:
                min_c = min(cf.confidence, cl.confidence)
                avg_pt = (0.5 * (cf.point[0] + cl.point[0]), 0.5 * (cf.point[1] + cl.point[1]))
                avg_kp = 0.5 * (cf.keypoint_confidence + cl.keypoint_confidence)
                pairs.append((min_c, -d_ff, v.Detection(
                    point=avg_pt, box=cf.box, confidence=max(cf.confidence, cl.confidence),
                    keypoint_confidence=avg_kp, source="dual_view"
                )))
    if pairs:
        pairs.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return pairs[0][2]
    if base is not None:
        return base
    return max(flip_cands, key=lambda c: c.confidence, default=None)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gold = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    records = gold["records"]

    cache_path = OUT_DIR / "gold200_v3_v4_cache.jsonl"
    cached_rows = {}
    if cache_path.is_file():
        for ln in cache_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                cached_rows[r["filename"]] = r

    if len(cached_rows) < len(records):
        print(f"Running V3 & V4 (Full + Flip @ 768px) on {len(records)} Gold-200 images...", flush=True)
        m_v3 = YOLO(str(V3_WEIGHTS))
        m_v4 = YOLO(str(V4_WEIGHTS))
        with cache_path.open("a", encoding="utf-8") as stream:
            for idx, rec in enumerate(records, 1):
                fn = rec["filename"]
                if fn in cached_rows:
                    continue
                img_p = IMG_DIR / fn
                if not img_p.is_file():
                    img_p = Path(rec["image_path"])
                img = cv2.imread(str(img_p))
                if img is None:
                    raise FileNotFoundError(fn)

                v3_full = run_yolo_view(m_v3, img, "full", conf=0.15, imgsz=768, flipped=False)
                v3_flip = run_yolo_view(m_v3, img, "flip", conf=0.15, imgsz=768, flipped=True)
                v4_full = run_yolo_view(m_v4, img, "full", conf=0.15, imgsz=768, flipped=False)
                v4_flip = run_yolo_view(m_v4, img, "flip", conf=0.15, imgsz=768, flipped=True)

                row = {
                    "filename": fn,
                    "gt_px": rec["fire_base_px"],
                    "v3_full": [det_to_dict(d) for d in v3_full],
                    "v3_flip": [det_to_dict(d) for d in v3_flip],
                    "v4_full": [det_to_dict(d) for d in v4_full],
                    "v4_flip": [det_to_dict(d) for d in v4_flip],
                }
                cached_rows[fn] = row
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                if idx % 25 == 0 or idx == len(records):
                    print(f"  Inference {idx}/{len(records)}", flush=True)

    # Load P0 Pairwise Verifier
    state = joblib.load(P0_PATH)
    geom_model = state["variants"]["geometry"]["model"]
    p0_policy = state["variants"]["geometry"]["lock"]["policy"]

    errs_v3_single, errs_v4_single = [], []
    errs_v3_dv, errs_v4_dv = [], []
    errs_ens_dv_p0 = []
    diffs_ens_vs_v3 = []

    for rec in records:
        fn = rec["filename"]
        row = cached_rows[fn]
        gt = tuple(row["gt_px"])
        img_p = IMG_DIR / fn
        if not img_p.is_file():
            img_p = Path(rec["image_path"])
        img = cv2.imread(str(img_p))

        v3_full = [v.Detection.from_record(d) for d in row["v3_full"]]
        v3_flip = [v.Detection.from_record(d) for d in row["v3_flip"]]
        v4_full = [v.Detection.from_record(d) for d in row["v4_full"]]
        v4_flip = [v.Detection.from_record(d) for d in row["v4_flip"]]

        b_v3 = max(v3_full, key=lambda c: c.confidence, default=None)
        b_v4 = max(v4_full, key=lambda c: c.confidence, default=None)

        dv_v3 = dual_view_consensus_pick(v3_full, v3_flip, b_v3)
        dv_v4 = dual_view_consensus_pick(v4_full, v4_flip, b_v4)

        # Ensemble V3 + V4 Dual-View + P0 Pairwise Verifier:
        # Base = V3 full (sharpest localization, Med=5.47px)
        # Pool = V3 full/flip + V4 full/flip
        pool = tuple(v3_full + v3_flip + v4_full + v4_flip)
        pick_ens = b_v3
        if b_v3 is not None and pool:
            pairs = v.pair_features(img, b_v3, pool)
            if pairs.options:
                scores = v.score(pairs, geom_model)
                gain, damage, _ = scores
                p0_idx = v.select_index(pairs, scores, p0_policy)
                if p0_idx is not None:
                    pick_ens = pairs.options[p0_idx]
                else:
                    # Remote Dual-View rescue from V4 or V3 (full+flip <= 10px, pred_gain >= 50, pred_dmg <= 0.15)
                    rc_list = []
                    for cf_list, cl_list, tag in [(v4_full, v4_flip, "v4_dv"), (v3_full, v3_flip, "v3_dv")]:
                        for cf in cf_list:
                            for cl in cl_list:
                                d_ff = math.dist(cf.point, cl.point)
                                if d_ff > 10.0 or min(cf.confidence, cl.confidence) < 0.40:
                                    continue
                                avg_pt = (0.5 * (cf.point[0] + cl.point[0]), 0.5 * (cf.point[1] + cl.point[1]))
                                if math.dist(avg_pt, b_v3.point) < 50.0:
                                    continue
                                opt_idx = next((i for i, o in enumerate(pairs.options) if math.dist(o.point, cf.point) < 2.0), None)
                                if opt_idx is not None and gain[opt_idx] >= 50.0 and damage[opt_idx] <= 0.15:
                                    rc_list.append((gain[opt_idx], -damage[opt_idx], v.Detection(
                                        point=avg_pt, box=cf.box, confidence=min(cf.confidence, cl.confidence),
                                        keypoint_confidence=0.95, source=tag
                                    )))
                    if rc_list:
                        rc_list.sort(key=lambda x: (x[0], x[1]), reverse=True)
                        pick_ens = rc_list[0][2]
        elif b_v3 is None:
            # Missing base in V3 -> rescue via V4 Dual-View (or V4 full if conf >= 0.35)
            dv4 = dual_view_consensus_pick(v4_full, v4_flip, None)
            if dv4 is not None and dv4.confidence >= 0.30:
                pick_ens = dv4
            elif b_v4 is not None and b_v4.confidence >= 0.35:
                pick_ens = b_v4

        def err(d):
            return math.dist(d.point, gt) if d is not None else math.inf

        e3 = err(b_v3)
        e4 = err(b_v4)
        e_ens = err(pick_ens)

        errs_v3_single.append(e3)
        errs_v4_single.append(e4)
        errs_v3_dv.append(err(dv_v3))
        errs_v4_dv.append(err(dv_v4))
        errs_ens_dv_p0.append(e_ens)

        if abs(e_ens - e3) > 1.0 or (math.isfinite(e_ens) != math.isfinite(e3)):
            diffs_ens_vs_v3.append((fn, e3, e_ens, pick_ens.source if pick_ens else None))

    N = len(records)
    print("\n" + "=" * 105)
    print(f"GOLD-200 BLIND EVALUATION (Raw detector + Dual-View + P0, N={N})")
    print("=" * 105)
    s_v3 = summarize_metrics("A. V3 Single-View (full 768)", errs_v3_single, N)
    s_v4 = summarize_metrics("B. V4 Single-View (full 768)", errs_v4_single, N)
    s_v3_dv = summarize_metrics("C. V3 Dual-View (full+flip 768)", errs_v3_dv, N)
    s_v4_dv = summarize_metrics("D. V4 Dual-View (full+flip 768)", errs_v4_dv, N)
    s_ens = summarize_metrics("E. V3+V4 Dual-View + P0 Ensemble", errs_ens_dv_p0, N)
    print("=" * 105)

    print(f"\nChanges in E (Ensemble) vs A (V3 Single): {len(diffs_ens_vs_v3)}")
    for fn, e3, ee, src in diffs_ens_vs_v3:
        print(f"  {fn:<14}: V3={e3:6.1f}px -> Ens={ee:6.1f}px (src={src})")

    (OUT_DIR / "summary.json").write_text(
        json.dumps({"results": [s_v3, s_v4, s_v3_dv, s_v4_dv, s_ens], "changes": diffs_ens_vs_v3}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

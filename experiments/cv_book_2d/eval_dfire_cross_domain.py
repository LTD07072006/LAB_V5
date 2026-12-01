"""
Cross-domain evaluation of D-Fire trained detectors (YOLOv9s, YOLO12s, RT-DETR-L)
on the existing indoor fire hard-negative cases (test_418, test_888, test_99)
and the 93 clean gold real-fire benchmark images (output/gold_100_clean.json).
Strictly read-only on datasets/.
"""

import gc
import json
import time
from pathlib import Path
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO, RTDETR

ROOT = Path(r"d:\LAB\FireGrounder-V3")
WEIGHT_DIR = ROOT / "experiments/cv_book_2d/kaggle_dfire_out/dfire_3detectors"
OUT_DIR = ROOT / "experiments/cv_book_2d/output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FP_IMAGES = [
    ("test_418 (Thảm đỏ #1)", ROOT / "datasets/dataset_fire_pose_run4/test/images/test_418.jpg"),
    ("test_888 (Thảm đỏ #2)", ROOT / "datasets/dataset_fire_pose_run4/test/images/test_888.jpg"),
    ("test_99 (Đèn LED trắng)", ROOT / "datasets/dataset_fire_pose_run4/test/images/test_99.jpg"),
]

GOLD_JSON = ROOT / "output/gold_100_clean.json"

MODELS = [
    {"key": "yolov9s",  "label": "YOLOv9s",   "weight": WEIGHT_DIR / "yolov9s_best.pt",  "cls": YOLO},
    {"key": "yolo12s",  "label": "YOLO12s",   "weight": WEIGHT_DIR / "yolo12s_best.pt",  "cls": YOLO},
    {"key": "rtdetr_l", "label": "RT-DETR-L", "weight": WEIGHT_DIR / "rtdetr_l_best.pt", "cls": RTDETR},
]


def resolve_img_path(rec):
    p = Path(rec["image_path"])
    if p.exists():
        return p
    alt = ROOT / "datasets/dataset_fire_pose_run4/test/images" / rec["filename"]
    if alt.exists():
        return alt
    return p


def draw_dets(img_bgr, res, conf_thr=0.25, gt_base=None):
    vis = img_bgr.copy()
    names = res.names
    if res.boxes is not None and len(res.boxes) > 0:
        for b in res.boxes:
            c = float(b.conf[0].item())
            if c < conf_thr:
                continue
            cls_id = int(b.cls[0].item())
            cname = names[cls_id]
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
            color = (0, 0, 255) if cname == "fire" else (255, 165, 0)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 3)
            cv2.putText(vis, f"{cname} {c:.2f}", (x1, max(24, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
            if cname == "fire":
                bc = (int((x1 + x2) / 2), y2)
                cv2.circle(vis, bc, 6, (0, 255, 255), -1)
    if gt_base is not None:
        gx, gy = int(round(gt_base[0])), int(round(gt_base[1]))
        cv2.drawMarker(vis, (gx, gy), (0, 255, 0), cv2.MARKER_CROSS, 18, 3)
    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)


def main():
    with open(GOLD_JSON, "r", encoding="utf-8") as f:
        gold = json.load(f)
    gold_recs = gold["records"]
    print(f"Loaded {len(gold_recs)} gold real-fire records + {len(FP_IMAGES)} hard-negative FP cases.", flush=True)

    # Pick 3 representative gold images (indices 1, 20, 50) for visual grid
    sample_gold_idx = [1, 20, 50]
    viz_items = [(label, p, None) for label, p in FP_IMAGES]
    for gi in sample_gold_idx:
        rec = gold_recs[gi]
        viz_items.append((f"Gold: {rec['filename']}", resolve_img_path(rec), rec.get("fire_base_px")))

    summary = []
    viz_panels = {m["label"]: [] for m in MODELS}

    for m in MODELS:
        label = m["label"]
        print(f"\n=== Evaluating {label} ({m['weight'].name}) ===", flush=True)
        model = m["cls"](str(m["weight"]))

        # 1) Hard-negative FP checks (conf=0.01 to see exact max score even below 0.25)
        fp_results = {}
        for fp_name, fp_path in FP_IMAGES:
            res = model.predict(str(fp_path), imgsz=640, conf=0.01, device="cpu", verbose=False)[0]
            names = res.names
            max_fire, max_smoke = 0.0, 0.0
            if res.boxes is not None and len(res.boxes) > 0:
                for b in res.boxes:
                    c = float(b.conf[0].item())
                    cname = names[int(b.cls[0].item())]
                    if cname == "fire" and c > max_fire:
                        max_fire = c
                    elif cname == "smoke" and c > max_smoke:
                        max_smoke = c
            fp_results[fp_name] = {
                "max_fire_conf": round(max_fire, 4),
                "max_smoke_conf": round(max_smoke, 4),
                "pass_fire_lt_025": max_fire < 0.25,
            }
            print(f"  [FP] {fp_name:24s} -> max_fire={max_fire:.3f} ({'PASS' if max_fire < 0.25 else 'FAIL'}) | max_smoke={max_smoke:.3f}", flush=True)

        # 2) Gold 93 real-fire benchmark
        det_fire_025 = 0
        det_fire_010 = 0
        det_any_025 = 0
        base_errors_px = []
        latencies_ms = []

        for idx, rec in enumerate(gold_recs):
            img_p = resolve_img_path(rec)
            t0 = time.perf_counter()
            res = model.predict(str(img_p), imgsz=640, conf=0.05, device="cpu", verbose=False)[0]
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            names = res.names
            fire_boxes_025 = []
            fire_boxes_010 = []
            any_025 = False
            if res.boxes is not None and len(res.boxes) > 0:
                for b in res.boxes:
                    c = float(b.conf[0].item())
                    cname = names[int(b.cls[0].item())]
                    xyxy = b.xyxy[0].tolist()
                    if c >= 0.25:
                        any_025 = True
                    if cname == "fire":
                        if c >= 0.25:
                            fire_boxes_025.append((c, xyxy))
                        if c >= 0.10:
                            fire_boxes_010.append((c, xyxy))

            if fire_boxes_025:
                det_fire_025 += 1
                # Compare highest-conf fire box bottom-center vs GT fire_base_px
                gt_base = rec.get("fire_base_px")
                if gt_base is not None:
                    best_box = max(fire_boxes_025, key=lambda t: t[0])[1]
                    bx = 0.5 * (best_box[0] + best_box[2])
                    by = best_box[3]
                    err = float(np.hypot(bx - gt_base[0], by - gt_base[1]))
                    base_errors_px.append(err)
            if fire_boxes_010:
                det_fire_010 += 1
            if any_025:
                det_any_025 += 1

        n_gold = len(gold_recs)
        rec_fire_025 = det_fire_025 / n_gold * 100.0
        rec_fire_010 = det_fire_010 / n_gold * 100.0
        rec_any_025 = det_any_025 / n_gold * 100.0
        mae_px = float(np.mean(base_errors_px)) if base_errors_px else None
        med_px = float(np.median(base_errors_px)) if base_errors_px else None
        avg_ms = float(np.mean(latencies_ms))

        print(
            f"  [Gold 93] Fire Recall@0.25={rec_fire_025:.1f}% ({det_fire_025}/{n_gold}) | "
            f"Fire Recall@0.10={rec_fire_010:.1f}% | Fire|Smoke@0.25={rec_any_025:.1f}% | "
            f"Bottom-Center Base MAE={mae_px:.1f}px (Med {med_px:.1f}px) | CPU={avg_ms:.1f}ms/img",
            flush=True,
        )

        # 3) Visual panels (resize to 640x360 to save RAM)
        for v_label, v_path, gt_base in viz_items:
            img_bgr = cv2.imread(str(v_path))
            res = model.predict(str(v_path), imgsz=640, conf=0.05, device="cpu", verbose=False)[0]
            vis_rgb = draw_dets(img_bgr, res, conf_thr=0.25, gt_base=gt_base)
            vis_rgb = cv2.resize(vis_rgb, (640, 360), interpolation=cv2.INTER_AREA)
            viz_panels[label].append(vis_rgb)

        del model
        gc.collect()

        summary.append({
            "model": label,
            "fp_checks": fp_results,
            "gold93_fire_recall_025": round(rec_fire_025, 2),
            "gold93_fire_detected_025": det_fire_025,
            "gold93_fire_recall_010": round(rec_fire_010, 2),
            "gold93_fire_or_smoke_recall_025": round(rec_any_025, 2),
            "bottom_center_mae_px": round(mae_px, 2) if mae_px is not None else None,
            "bottom_center_med_px": round(med_px, 2) if med_px is not None else None,
            "cpu_ms_per_img": round(avg_ms, 1),
        })
        with open(OUT_DIR / "dfire_cross_domain_results.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    out_json = OUT_DIR / "dfire_cross_domain_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Plot 6x3 visual comparison
    n_rows = len(viz_items)
    n_cols = len(MODELS)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.2 * n_cols, 3.3 * n_rows), dpi=120)
    for r_i, (v_label, _, _) in enumerate(viz_items):
        for c_i, m in enumerate(MODELS):
            ax = axes[r_i, c_i]
            ax.imshow(viz_panels[m["label"]][r_i])
            ax.set_xticks([]); ax.set_yticks([])
            if r_i == 0:
                ax.set_title(m["label"], fontsize=12, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel(v_label, fontsize=10, fontweight="bold")
    plt.suptitle("Cross-Domain Check (D-Fire Models on Indoor Hard Negatives & Gold Fire, conf >= 0.25)", fontsize=13, fontweight="bold", y=0.995)
    plt.tight_layout()
    out_png = OUT_DIR / "dfire_cross_domain_check.png"
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved JSON: {out_json}", flush=True)
    print(f"Saved PNG:  {out_png}", flush=True)


if __name__ == "__main__":
    main()

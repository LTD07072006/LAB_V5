"""
Layer 1 (2D): Production HybridFire2DDetector
Combines:
  - Primary 2D Detector + BASE Keypoint: V4 Targeted v7 (YOLO pose @ 768px)
  - Cross-Domain Fire-Guard Verifier:    RT-DETR-L (trained on D-Fire)

Cascade logic (zero extra latency on high-confidence fires):
  1. Run primary V4 @ 768px.
  2. If primary_conf < lo_conf_floor -> reject (background).
  3. If primary_conf >= hi_conf_bypass -> accept immediately (fast path).
  4. If lo_conf_floor <= primary_conf < hi_conf_bypass -> run RT-DETR-L verifier:
     accept only if verifier finds `fire` with conf >= verifier_fire_thr overlapping primary bbox (IoU >= min_iou).

Evaluates LIVE on:
  - 93 clean Gold real-fire images (output/gold_100_clean.json)
  - All 448 real indoor negative test images (dataset_fire_pose_run4/test, empty labels)
Strictly read-only on datasets/.
"""

from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from ultralytics import YOLO, RTDETR

ROOT = Path(r"d:\LAB\FireGrounder-V3")
V4_WEIGHT = ROOT / "output/kaggle_run4_v7_results/runs/v4_targeted/weights/best.pt"
VERIFIER_WEIGHT = ROOT / "experiments/cv_book_2d/kaggle_dfire_out/dfire_3detectors/rtdetr_l_best.pt"
GOLD_JSON = ROOT / "output/gold_100_clean.json"
NEG_IMG_DIR = ROOT / "datasets/dataset_fire_pose_run4/test/images"
NEG_LBL_DIR = ROOT / "datasets/dataset_fire_pose_run4/test/labels"
OUT_DIR = ROOT / "experiments/cv_book_2d/output"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 1e-9 else 0.0


@dataclass
class Fire2DResult:
    detected: bool
    kx: float = 0.0
    ky: float = 0.0
    box_xyxy: Optional[List[float]] = None
    primary_conf: float = 0.0
    verifier_conf: float = 0.0
    verifier_iou: float = 0.0
    route: str = "none"  # "none" | "fast_bypass" | "verifier_confirmed" | "verifier_vetoed"


class HybridFire2DDetector:
    """Reusable Layer 1 2D detector with lazy-loaded RT-DETR-L Fire-Guard verifier."""

    def __init__(
        self,
        primary_weight: Path | str = V4_WEIGHT,
        verifier_weight: Path | str = VERIFIER_WEIGHT,
        primary_imgsz: int = 768,
        verifier_imgsz: int = 640,
        lo_conf_floor: float = 0.25,
        hi_conf_bypass: float = 0.75,
        verifier_fire_thr: float = 0.15,
        min_iou: float = 0.05,
        device: str = "cpu",
    ):
        self.primary = YOLO(str(primary_weight))
        self.verifier_weight = str(verifier_weight)
        self._verifier: Optional[RTDETR] = None
        self.primary_imgsz = int(primary_imgsz)
        self.verifier_imgsz = int(verifier_imgsz)
        self.lo_conf_floor = float(lo_conf_floor)
        self.hi_conf_bypass = float(hi_conf_bypass)
        self.verifier_fire_thr = float(verifier_fire_thr)
        self.min_iou = float(min_iou)
        self.device = device

    @property
    def verifier(self) -> RTDETR:
        if self._verifier is None:
            self._verifier = RTDETR(self.verifier_weight)
        return self._verifier

    def predict(self, source) -> Fire2DResult:
        res = self.primary.predict(
            source, imgsz=self.primary_imgsz, conf=self.lo_conf_floor, device=self.device, verbose=False
        )[0]
        if res.boxes is None or len(res.boxes) == 0:
            return Fire2DResult(detected=False, route="none")

        best_i = int(res.boxes.conf.argmax().item())
        p_conf = float(res.boxes.conf[best_i].item())
        box = [float(v) for v in res.boxes.xyxy[best_i].tolist()]
        if res.keypoints is not None and res.keypoints.xy is not None and len(res.keypoints.xy) > best_i:
            kx, ky = [float(v) for v in res.keypoints.xy[best_i][0].tolist()]
        else:
            kx, ky = 0.5 * (box[0] + box[2]), box[3]

        if p_conf >= self.hi_conf_bypass:
            return Fire2DResult(
                detected=True, kx=kx, ky=ky, box_xyxy=box, primary_conf=p_conf, route="fast_bypass"
            )

        # Uncertain zone -> cross-verify with RT-DETR-L
        vres = self.verifier.predict(
            source, imgsz=self.verifier_imgsz, conf=0.05, device=self.device, verbose=False
        )[0]
        vnames = vres.names
        best_vconf, best_viou = 0.0, 0.0
        if vres.boxes is not None and len(vres.boxes) > 0:
            for b in vres.boxes:
                if vnames[int(b.cls[0].item())] != "fire":
                    continue
                vc = float(b.conf[0].item())
                vbox = [float(v) for v in b.xyxy[0].tolist()]
                viou = bbox_iou(box, vbox)
                if vc > best_vconf:
                    best_vconf = vc
                if vc >= self.verifier_fire_thr and viou >= self.min_iou:
                    best_viou = max(best_viou, viou)

        if best_viou >= self.min_iou:
            return Fire2DResult(
                detected=True, kx=kx, ky=ky, box_xyxy=box,
                primary_conf=p_conf, verifier_conf=best_vconf, verifier_iou=best_viou,
                route="verifier_confirmed",
            )
        return Fire2DResult(
            detected=False, kx=kx, ky=ky, box_xyxy=box,
            primary_conf=p_conf, verifier_conf=best_vconf, verifier_iou=best_viou,
            route="verifier_vetoed",
        )


def resolve_gold_path(rec) -> Path:
    p = Path(rec["image_path"])
    if p.exists():
        return p
    return NEG_IMG_DIR / rec["filename"]


def run_benchmark():
    with open(GOLD_JSON, "r", encoding="utf-8") as f:
        gold_recs = json.load(f)["records"]

    # Collect all 448 negative test images (empty .txt label)
    neg_paths = []
    for lbl in sorted(NEG_LBL_DIR.glob("*.txt")):
        if lbl.stat().st_size == 0:
            img_p = NEG_IMG_DIR / f"{lbl.stem}.jpg"
            if img_p.exists():
                neg_paths.append(img_p)

    print(f"Dataset: {len(gold_recs)} Gold positive + {len(neg_paths)} real indoor negative images.", flush=True)

    # Stage 1: Run V4 Targeted v7 @ 768px on all 541 images (keep low RAM by unloading before Stage 2)
    t0 = time.perf_counter()
    v4 = YOLO(str(V4_WEIGHT))
    pos_preds = []
    for rec in gold_recs:
        img_p = resolve_gold_path(rec)
        res = v4.predict(str(img_p), imgsz=768, conf=0.20, device="cpu", verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            bi = int(res.boxes.conf.argmax().item())
            conf = float(res.boxes.conf[bi].item())
            box = [float(v) for v in res.boxes.xyxy[bi].tolist()]
            kx, ky = [float(v) for v in res.keypoints.xy[bi][0].tolist()]
            gt = rec["fire_base_px"]
            err = float(np.hypot(kx - gt[0], ky - gt[1]))
            pos_preds.append({"filename": rec["filename"], "path": str(img_p), "conf": conf, "box": box, "err_px": err})
        else:
            pos_preds.append({"filename": rec["filename"], "path": str(img_p), "conf": 0.0, "box": None, "err_px": None})

    neg_preds = []
    for img_p in neg_paths:
        res = v4.predict(str(img_p), imgsz=768, conf=0.20, device="cpu", verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            bi = int(res.boxes.conf.argmax().item())
            conf = float(res.boxes.conf[bi].item())
            box = [float(v) for v in res.boxes.xyxy[bi].tolist()]
            neg_preds.append({"filename": img_p.name, "path": str(img_p), "conf": conf, "box": box})
        else:
            neg_preds.append({"filename": img_p.name, "path": str(img_p), "conf": 0.0, "box": None})

    v4_sec = time.perf_counter() - t0
    del v4
    gc.collect()

    pos_unc = [p for p in pos_preds if 0.20 <= p["conf"] < 0.80]
    neg_det = [p for p in neg_preds if p["conf"] >= 0.20]
    print(
        f"Stage 1 (V4 @ 768px) done in {v4_sec:.1f}s: "
        f"Gold detected@0.25={sum(p['conf']>=0.25 for p in pos_preds)}/{len(pos_preds)} | "
        f"Neg FP@0.25={sum(p['conf']>=0.25 for p in neg_preds)}/{len(neg_preds)} | "
        f"To verify with RT-DETR-L: {len(pos_unc)} pos (<0.80) + {len(neg_det)} neg (>=0.20)",
        flush=True,
    )

    # Stage 2: Run RT-DETR-L ONLY on uncertain positives (<0.80) and detected negatives (>=0.20)
    t1 = time.perf_counter()
    verifier = RTDETR(str(VERIFIER_WEIGHT))
    verify_cache: Dict[str, List[Tuple[float, List[float]]]] = {}
    to_verify = list({p["path"] for p in pos_unc + neg_det})
    for p_str in to_verify:
        vres = verifier.predict(p_str, imgsz=640, conf=0.05, device="cpu", verbose=False)[0]
        vnames = vres.names
        fboxes = []
        if vres.boxes is not None and len(vres.boxes) > 0:
            for b in vres.boxes:
                if vnames[int(b.cls[0].item())] == "fire":
                    fboxes.append((float(b.conf[0].item()), [float(v) for v in b.xyxy[0].tolist()]))
        verify_cache[p_str] = fboxes
    ver_sec = time.perf_counter() - t1
    del verifier
    gc.collect()
    print(f"Stage 2 (RT-DETR-L verifier on {len(to_verify)} candidates) done in {ver_sec:.1f}s.", flush=True)

    # Stage 3: Evaluate V4 baseline vs Hybrid Fire-Guard sweep
    def eval_config(lo_thr: float, hi_bypass: float, ver_thr: float, use_guard: bool):
        tp, fp = 0, 0
        errs = []
        v_calls = 0
        fp_names = []
        for p in pos_preds:
            if p["conf"] < lo_thr:
                continue
            ok = True
            if use_guard and p["conf"] < hi_bypass:
                v_calls += 1
                fboxes = verify_cache.get(p["path"], [])
                ok = any(c >= ver_thr and bbox_iou(p["box"], b) >= 0.05 for c, b in fboxes)
            if ok:
                tp += 1
                errs.append(p["err_px"])
        for p in neg_preds:
            if p["conf"] < lo_thr:
                continue
            ok = True
            if use_guard and p["conf"] < hi_bypass:
                v_calls += 1
                fboxes = verify_cache.get(p["path"], [])
                ok = any(c >= ver_thr and bbox_iou(p["box"], b) >= 0.05 for c, b in fboxes)
            if ok:
                fp += 1
                fp_names.append((p["filename"], round(p["conf"], 3)))

        recall = tp / len(pos_preds) * 100.0
        fpr = fp / len(neg_preds) * 100.0
        prec = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 100.0
        f1 = (2 * prec * recall / (prec + recall)) if (prec + recall) > 0 else 0.0
        return {
            "lo_thr": lo_thr,
            "hi_bypass": hi_bypass if use_guard else None,
            "ver_thr": ver_thr if use_guard else None,
            "use_guard": use_guard,
            "tp": tp,
            "total_pos": len(pos_preds),
            "recall_pct": round(recall, 2),
            "fp": fp,
            "total_neg": len(neg_preds),
            "fpr_pct": round(fpr, 2),
            "precision_pct": round(prec, 2),
            "f1_pct": round(f1, 2),
            "base_mae_px": round(float(np.mean(errs)), 2) if errs else None,
            "base_med_px": round(float(np.median(errs)), 2) if errs else None,
            "verifier_calls": v_calls,
            "remaining_fp_sample": fp_names[:15],
        }

    configs = [
        ("V4 Baseline (conf>=0.25)", 0.25, 0.0, 0.0, False),
        ("V4 Baseline (conf>=0.50)", 0.50, 0.0, 0.0, False),
        ("Hybrid (hi=0.65, ver=0.15)", 0.25, 0.65, 0.15, True),
        ("Hybrid (hi=0.70, ver=0.15)", 0.25, 0.70, 0.15, True),
        ("Hybrid (hi=0.75, ver=0.15)", 0.25, 0.75, 0.15, True),
        ("Hybrid (hi=0.75, ver=0.20)", 0.25, 0.75, 0.20, True),
        ("Hybrid (hi=0.80, ver=0.20)", 0.25, 0.80, 0.20, True),
    ]

    rows = []
    print("\n=== Layer 1 Evaluation (93 Gold Pos + 448 Indoor Neg) ===", flush=True)
    for name, lo, hi, vt, ug in configs:
        r = eval_config(lo, hi, vt, ug)
        r["name"] = name
        rows.append(r)
        print(
            f"  {name:28s} | Recall={r['recall_pct']:5.1f}% ({r['tp']}/93) | "
            f"FP={r['fp']:2d}/448 ({r['fpr_pct']:4.2f}%) | Prec={r['precision_pct']:5.1f}% | "
            f"F1={r['f1_pct']:5.1f}% | MAE={r['base_mae_px']}px | VerCalls={r['verifier_calls']}",
            flush=True,
        )

    # Check specifically test_418, test_888, test_99
    classic_3 = {}
    for fname in ["test_418.jpg", "test_888.jpg", "test_99.jpg"]:
        rec_n = next((p for p in neg_preds if p["filename"] == fname), None)
        if rec_n:
            fboxes = verify_cache.get(rec_n["path"], [])
            max_vc = max((c for c, _ in fboxes), default=0.0)
            classic_3[fname] = {"v4_conf": round(rec_n["conf"], 3), "rtdetr_max_fire": round(max_vc, 3)}
    print("\nClassic 3 FP check:", classic_3, flush=True)

    out_json = OUT_DIR / "layer1_hybrid_guard_eval.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"classic_3_fp": classic_3, "configs": rows}, f, indent=2, ensure_ascii=False)
    print(f"Saved results to {out_json}", flush=True)


if __name__ == "__main__":
    run_benchmark()

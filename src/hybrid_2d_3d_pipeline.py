"""
Hybrid 2D -> 3D Fire Localization Pipeline
Integrates the newly trained D-Fire 2D detectors (YOLOv9s / RT-DETR-L)
with the existing 1-Camera CCTV 3D Geometry + Direct Lifting Head baseline.

Implements BOTH integration modes:
  - Mode 1 (Direct Bottom-Center): D-Fire 2D Detector -> bbox bottom-center (kx, ky)
    -> CCTVGroundPlaneLocalizer + CCTVDirectLiftingHead.
  - Mode 2 (Hybrid Fire-Guard): Primary FireBase/V4 keypoint (kx, ky, conf)
    + D-Fire cross-verification guard for uncertain detections (lo_thr <= conf < hi_thr)
    -> CCTVGroundPlaneLocalizer + CCTVDirectLiftingHead.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from ultralytics import YOLO, RTDETR

ROOT = Path(r"d:\LAB\FireGrounder-V3")
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))

from cctv_geometry_3d import (
    CCTVDirectLiftingHead,
    CCTVGroundPlaneLocalizer,
    DEFAULT_LIFTING_WEIGHTS,
)

DATASET_3D_ROOT = Path(r"D:\LAB\SAM_Experiment\working\synthetic_fire_3d_v3")
TEST_JSONL = DATASET_3D_ROOT / "test.jsonl"
V4_INFER_JSON = ROOT / "output" / "v4_v7_3d_test" / "test_inference_768.json"
WEIGHT_DIR = ROOT / "experiments" / "cv_book_2d" / "kaggle_dfire_out" / "dfire_3detectors"
OUT_DIR = ROOT / "experiments" / "cv_book_2d" / "output"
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
class GuardDecision:
    accepted: bool
    reason: str
    verifier_fire_conf: float
    verifier_iou: float


class HybridFire2D3DPipeline:
    """
    Production-ready wrapper combining:
      - Mode 1: D-Fire 2D detector bottom-center -> 3D CCTV geometry + lifting
      - Mode 2: Primary pose/keypoint detector + D-Fire cross-domain Fire-Guard -> 3D
    """

    def __init__(
        self,
        lifting_weights: Path = DEFAULT_LIFTING_WEIGHTS,
        hi_conf_bypass: float = 0.70,
        lo_conf_floor: float = 0.20,
        verifier_fire_thr: float = 0.20,
        min_iou: float = 0.05,
    ):
        self.lifting_head = CCTVDirectLiftingHead(lifting_weights)
        self.hi_conf_bypass = float(hi_conf_bypass)
        self.lo_conf_floor = float(lo_conf_floor)
        self.verifier_fire_thr = float(verifier_fire_thr)
        self.min_iou = float(min_iou)

    def build_localizer(self, K: np.ndarray, R_w2c: np.ndarray, cam_pos: np.ndarray) -> CCTVGroundPlaneLocalizer:
        # World Z is up -> floor normal in camera frame is R_w2c @ [0, 0, 1]
        n_cam = np.asarray(R_w2c, dtype=np.float64) @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        height_m = float(cam_pos[2])
        return CCTVGroundPlaneLocalizer(
            height_m=height_m,
            K=np.asarray(K, dtype=np.float64),
            n_cam=n_cam,
            lifting_head=self.lifting_head,
        )

    @staticmethod
    def cam_to_world(xyz_cam: np.ndarray, R_w2c: np.ndarray, cam_pos: np.ndarray) -> np.ndarray:
        return np.asarray(R_w2c, dtype=np.float64).T @ np.asarray(xyz_cam, dtype=np.float64) + np.asarray(cam_pos, dtype=np.float64)

    def verify_with_guard(
        self,
        primary_box: Sequence[float],
        primary_conf: float,
        verifier_fire_boxes: List[Tuple[float, List[float]]],
    ) -> GuardDecision:
        if primary_conf < self.lo_conf_floor:
            return GuardDecision(False, "below_floor", 0.0, 0.0)
        if primary_conf >= self.hi_conf_bypass:
            best_c = max((c for c, _ in verifier_fire_boxes), default=0.0)
            return GuardDecision(True, "high_conf_bypass", best_c, 1.0)

        # Uncertain zone [lo_conf_floor, hi_conf_bypass): require D-Fire verifier consensus
        best_conf, best_iou = 0.0, 0.0
        for c, box in verifier_fire_boxes:
            iou = bbox_iou(primary_box, box)
            if c > best_conf:
                best_conf = c
            if c >= self.verifier_fire_thr and iou >= self.min_iou:
                best_iou = max(best_iou, iou)
        if best_iou >= self.min_iou:
            return GuardDecision(True, "verifier_confirmed", best_conf, best_iou)
        return GuardDecision(False, "verifier_vetoed", best_conf, best_iou)


def extract_fire_boxes(model, img_path: Path, conf: float = 0.05) -> List[Tuple[float, List[float]]]:
    res = model.predict(str(img_path), imgsz=640, conf=conf, device="cpu", verbose=False)[0]
    names = res.names
    out = []
    if res.boxes is not None and len(res.boxes) > 0:
        for b in res.boxes:
            cname = names[int(b.cls[0].item())]
            if cname == "fire":
                out.append((float(b.conf[0].item()), [float(v) for v in b.xyxy[0].tolist()]))
    return out


def summarize_3d_errors(errs_all, errs_floor, errs_elev, total_vis, n_fp, total_neg):
    def _stats(arr):
        if not arr:
            return {"count": 0, "mean_m": None, "median_m": None, "within_50cm": 0.0}
        a = np.asarray(arr, dtype=np.float64)
        return {
            "count": int(len(a)),
            "mean_m": round(float(np.mean(a)), 3),
            "median_m": round(float(np.median(a)), 3),
            "within_50cm": round(float(np.mean(a <= 0.5) * 100.0), 1),
        }
    return {
        "recall_visible_pct": round(len(errs_all) / total_vis * 100.0, 1),
        "detected_visible": len(errs_all),
        "total_visible": total_vis,
        "fp_on_negative": n_fp,
        "total_negative": total_neg,
        "all": _stats(errs_all),
        "floor": _stats(errs_floor),
        "elevated": _stats(errs_elev),
    }


def main():
    pipe = HybridFire2D3DPipeline()

    # Load test.jsonl and V4 v7 768px predictions
    manifest_map = {}
    with open(TEST_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            manifest_map[row["sample_id"]] = row

    with open(V4_INFER_JSON, "r", encoding="utf-8") as f:
        v4_data = json.load(f)
    v4_samples = v4_data["samples"]
    vis_samples = [s for s in v4_samples if s["visible"]]
    neg_samples = [s for s in v4_samples if not s["visible"]]
    print(f"Loaded {len(v4_samples)} 3D test frames ({len(vis_samples)} visible fire, {len(neg_samples)} non-visible).", flush=True)

    # 1) Baseline: V4 v7 768px -> CCTVGroundPlaneLocalizer + Lifting (exact reference)
    base_all, base_fl, base_el = [], [], []
    for s in vis_samples:
        row = manifest_map[s["sample_id"]]
        cam = row["camera"]
        loc = pipe.build_localizer(cam["K"], cam["R_world_to_camera"], cam["camera_position"])
        p2d = s["prediction_2d"]
        kx, ky = p2d["pixel"]
        out3d = loc.localize(kx, ky, box_xyxy=p2d["box_xyxy"], image_size=tuple(row["image_size"]), use_temporal_filter=False)
        if out3d is not None:
            xyz_w = pipe.cam_to_world(out3d.xyz_cam, cam["R_world_to_camera"], cam["camera_position"])
            err = float(np.linalg.norm(xyz_w - np.asarray(row["fire_xyz_world"], dtype=np.float64)))
            base_all.append(err)
            (base_fl if row["fire_surface"] == "floor" else base_el).append(err)

    res_baseline = summarize_3d_errors(base_all, base_fl, base_el, len(vis_samples), 0, len(neg_samples))
    print(
        f"\n[Baseline V4 v7 + PureGeom/Lifting] Recall={res_baseline['recall_visible_pct']}% | "
        f"All={res_baseline['all']['mean_m']}m (Med {res_baseline['all']['median_m']}m) | "
        f"Floor={res_baseline['floor']['mean_m']}m | Elev={res_baseline['elevated']['mean_m']}m",
        flush=True,
    )

    results = {"baseline_v4_3d": res_baseline, "mode1_direct_bottom_center": {}, "mode2_hybrid_fire_guard": {}}

    # Evaluate Mode 1 (Direct Bottom-Center) & Mode 2 (Hybrid Fire-Guard) for YOLOv9s and RT-DETR-L
    detectors = [
        ("YOLOv9s", WEIGHT_DIR / "yolov9s_best.pt", YOLO),
        ("RT-DETR-L", WEIGHT_DIR / "rtdetr_l_best.pt", RTDETR),
    ]

    for det_name, det_weight, det_cls in detectors:
        print(f"\n=== Running {det_name} on 3D test set ===", flush=True)
        model = det_cls(str(det_weight))

        # Mode 1: Direct bottom-center on visible frames + FP check on negative frames
        m1_all, m1_fl, m1_el, m1_px_errs = [], [], [], []
        m1_fp = 0

        # Mode 2: Hybrid Fire-Guard (V4 keypoint + D-Fire verifier)
        m2_all, m2_fl, m2_el = [], [], []
        m2_vetoed_vis = 0
        m2_verifier_calls = 0

        for s in vis_samples:
            row = manifest_map[s["sample_id"]]
            img_p = DATASET_3D_ROOT / row["image_path"]
            cam = row["camera"]
            loc = pipe.build_localizer(cam["K"], cam["R_world_to_camera"], cam["camera_position"])

            fire_boxes = extract_fire_boxes(model, img_p, conf=0.05)
            fire_boxes_025 = [(c, b) for c, b in fire_boxes if c >= 0.25]

            # Mode 1: Direct Bottom-Center (conf >= 0.25)
            if fire_boxes_025:
                best_c, best_box = max(fire_boxes_025, key=lambda t: t[0])
                kx = 0.5 * (best_box[0] + best_box[2])
                ky = best_box[3]
                gt_px = row["p_fire_pixel"]
                m1_px_errs.append(float(np.hypot(kx - gt_px[0], ky - gt_px[1])))

                out3d = loc.localize(kx, ky, box_xyxy=best_box, image_size=tuple(row["image_size"]), use_temporal_filter=False)
                if out3d is not None:
                    xyz_w = pipe.cam_to_world(out3d.xyz_cam, cam["R_world_to_camera"], cam["camera_position"])
                    err = float(np.linalg.norm(xyz_w - np.asarray(row["fire_xyz_world"], dtype=np.float64)))
                    m1_all.append(err)
                    (m1_fl if row["fire_surface"] == "floor" else m1_el).append(err)

            # Mode 2: Hybrid Fire-Guard on V4 predictions
            p2d = s["prediction_2d"]
            p_conf = float(p2d["box_confidence"])
            if p_conf < pipe.hi_conf_bypass:
                m2_verifier_calls += 1
            dec = pipe.verify_with_guard(p2d["box_xyxy"], p_conf, fire_boxes)
            if dec.accepted:
                kx, ky = p2d["pixel"]
                out3d = loc.localize(kx, ky, box_xyxy=p2d["box_xyxy"], image_size=tuple(row["image_size"]), use_temporal_filter=False)
                if out3d is not None:
                    xyz_w = pipe.cam_to_world(out3d.xyz_cam, cam["R_world_to_camera"], cam["camera_position"])
                    err = float(np.linalg.norm(xyz_w - np.asarray(row["fire_xyz_world"], dtype=np.float64)))
                    m2_all.append(err)
                    (m2_fl if row["fire_surface"] == "floor" else m2_el).append(err)
            else:
                m2_vetoed_vis += 1

        # Check FP on the 52 non-visible negative frames (only for YOLOv9s fast + RT-DETR-L)
        for s in neg_samples:
            row = manifest_map[s["sample_id"]]
            img_p = DATASET_3D_ROOT / row["image_path"]
            fire_boxes_025 = [(c, b) for c, b in extract_fire_boxes(model, img_p, conf=0.25)]
            if fire_boxes_025:
                m1_fp += 1

        # Also test Hybrid Fire-Guard explicitly on the 3 indoor FP cases from AGENTS.md
        indoor_fp_cases = [
            ("test_418", ROOT / "datasets/dataset_fire_pose_run4/test/images/test_418.jpg", 0.35),
            ("test_888", ROOT / "datasets/dataset_fire_pose_run4/test/images/test_888.jpg", 0.28),
            ("test_99",  ROOT / "datasets/dataset_fire_pose_run4/test/images/test_99.jpg",  0.55),
        ]
        indoor_fp_vetoed = 0
        indoor_fp_detail = {}
        for name_fp, path_fp, approx_primary_conf in indoor_fp_cases:
            v_boxes = extract_fire_boxes(model, path_fp, conf=0.05)
            # Dummy full-frame box since we check if verifier even finds fire >= 0.20
            dec = pipe.verify_with_guard([0, 0, 1280, 720], approx_primary_conf, v_boxes)
            if not dec.accepted:
                indoor_fp_vetoed += 1
            indoor_fp_detail[name_fp] = {
                "primary_conf": approx_primary_conf,
                "verifier_max_fire": round(dec.verifier_fire_conf, 3),
                "accepted": dec.accepted,
                "reason": dec.reason,
            }

        del model
        gc.collect()

        m1_res = summarize_3d_errors(m1_all, m1_fl, m1_el, len(vis_samples), m1_fp, len(neg_samples))
        m1_res["keypoint_2d_mae_px"] = round(float(np.mean(m1_px_errs)), 2) if m1_px_errs else None
        m1_res["keypoint_2d_med_px"] = round(float(np.median(m1_px_errs)), 2) if m1_px_errs else None

        m2_res = summarize_3d_errors(m2_all, m2_fl, m2_el, len(vis_samples), 0, len(neg_samples))
        m2_res["verifier_triggered_on_vis"] = m2_verifier_calls
        m2_res["vetoed_on_vis"] = m2_vetoed_vis
        m2_res["indoor_fp_vetoed"] = f"{indoor_fp_vetoed}/3"
        m2_res["indoor_fp_detail"] = indoor_fp_detail

        results["mode1_direct_bottom_center"][det_name] = m1_res
        results["mode2_hybrid_fire_guard"][det_name] = m2_res

        print(
            f"  [Mode 1 Direct Bottom-Center] Recall={m1_res['recall_visible_pct']}% ({m1_res['detected_visible']}/92) | "
            f"FP_neg={m1_fp}/52 | 2D_MAE={m1_res['keypoint_2d_mae_px']}px | "
            f"3D_All={m1_res['all']['mean_m']}m (Med {m1_res['all']['median_m']}m) | "
            f"Floor={m1_res['floor']['mean_m']}m | Elev={m1_res['elevated']['mean_m']}m",
            flush=True,
        )
        print(
            f"  [Mode 2 Hybrid Fire-Guard]    Recall={m2_res['recall_visible_pct']}% ({m2_res['detected_visible']}/92) | "
            f"VerifierCalls={m2_verifier_calls}/92 | IndoorFP_Blocked={indoor_fp_vetoed}/3 | "
            f"3D_All={m2_res['all']['mean_m']}m (Med {m2_res['all']['median_m']}m) | "
            f"Floor={m2_res['floor']['mean_m']}m | Elev={m2_res['elevated']['mean_m']}m",
            flush=True,
        )

    out_json = OUT_DIR / "hybrid_2d_3d_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved full results to {out_json}", flush=True)


if __name__ == "__main__":
    main()

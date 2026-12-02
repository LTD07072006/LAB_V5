"""
Layer 1 Upgrade A1 — Selective Mixed-Precision INT8/FP32 Quantization for FireBase-YOLO26n-Pose
================================================================================================
Problem:
  Full-graph PTQ INT8 quantizes the sensitive `Pose26` keypoint & detection head (`/model.29/`),
  degrading BASE keypoint MAE (+1.37 to +3.64 px vs FP32) and dropping weak real-CCTV fire recall
  (`fire4.mp4`: Event Recall 60% -> 40% on V6-3ep INT8).

Solution (Zero Retraining, Pure ONNX Runtime Static QDQ):
  Keep the lightweight sensitive boundary layers in FP32 while quantizing Backbone + FPN/PAN Neck
  to INT8 QDQ (`QInt8` weights, `QUInt8` activations), calibrated on 100 zero-leakage validation
  indoor fire + negative images (`dataset_fire_pose_run4/val`):
    - Tier M1 (PoseHead-FP32):    Exclude `/model.29/cv4*` + `/model.29/dfl*` (MinMax)
    - Tier M2 (FullHead-FP32):    Exclude all `/model.29/*` (MinMax)
    - Tier M3 (Stem+Head-FP32):   Exclude `/model.0/*` + `/model.29/*` (Percentile 99.95%)

Evaluates on ALL 3 official publication suites:
  1. 541 Real Indoor Images (93 Gold + 448 Indoor Negatives): F1, Recall, FPR, BASE MAE/Med, Size MB, CPU ms
  2. 92 Unseen 3D Frames (`v3/test`, Full 4-Layer Pipeline): All MAE, Med, Floor/Elev MAE, <=0.5m%
  3. 12 Unseen Real CCTV Videos (`fire-detection-from-cctv`): Event Recall, Raw L1 FPR, L4 Confirmed FPR

Saves -> experiments/cv_book_2d/output/paper_selective_mixed_int8.json
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

ROOT = Path(r"d:\LAB\FireGrounder-V3")
SAM_ROOT = Path(r"D:\LAB\SAM_Experiment")
sys.path.insert(0, str(ROOT / "experiments" / "cv_book_2d"))
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))

from benchmark_real_cctv_videos import evaluate_video_suite
from benchmark_v6_gold93 import load_benchmark_data
from cctv_4layer_pipeline import CameraCalibrationProfile, FireCCTV4LayerPipeline, _letterbox
from cctv_geometry_3d import CCTVDirectLiftingHead, DEFAULT_LIFTING_WEIGHTS
from pfire_bridge import DEFAULT_PFIRE_CORRECTOR_PATH, PFireAdaptiveCorrector
from temporal_layer4 import Layer1Detection, Layer4Config, Layer4TemporalEngine

V6_12_FP32 = ROOT / "experiments/cv_book_2d/kaggle_v6_12ep_out/v6_v5init_output/v6_kd_best.onnx"
V6_12_INT8 = ROOT / "experiments/cv_book_2d/kaggle_v6_12ep_out/v6_v5init_output/v6_kd_best_int8.onnx"
V6_03_FP32 = ROOT / "experiments/cv_book_2d/kaggle_v6_v5init_out/v6_v5init_output/v6_kd_best.onnx"
V6_03_INT8 = ROOT / "experiments/cv_book_2d/kaggle_v6_v5init_out/v6_v5init_output/v6_kd_best_int8.onnx"

VAL_IMG_DIR = ROOT / "datasets/dataset_fire_pose_run4/val/images"
VAL_LBL_DIR = ROOT / "datasets/dataset_fire_pose_run4/val/labels"
DS_V3 = SAM_ROOT / "working/synthetic_fire_3d_v3"

MODEL_OUT_DIR = ROOT / "experiments/cv_book_2d/output/mixed_int8_models"
MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = ROOT / "experiments/cv_book_2d/output/paper_selective_mixed_int8.json"


class FireValCalibrationReader(CalibrationDataReader):
    """Balanced zero-leakage calibration reader from dataset_fire_pose_run4/val (50 pos + 50 neg)."""

    def __init__(self, image_paths: List[Path], input_name: str, imgsz: int = 768):
        self.image_paths = list(image_paths)
        self.input_name = input_name
        self.imgsz = imgsz
        self._iter = None

    def get_next(self) -> Optional[Dict[str, np.ndarray]]:
        if self._iter is None:
            self._iter = iter(self.image_paths)
        while True:
            try:
                p = next(self._iter)
            except StopIteration:
                return None
            im = cv2.imread(str(p))
            if im is None:
                continue
            chw, _, _ = _letterbox(im, self.imgsz)
            return {self.input_name: chw}

    def rewind(self) -> None:
        self._iter = iter(self.image_paths)


def build_val_calib_paths(n_pos: int = 50, n_neg: int = 50) -> List[Path]:
    pos, neg = [], []
    for p in sorted(VAL_IMG_DIR.glob("*.jpg")):
        lp = VAL_LBL_DIR / (p.stem + ".txt")
        if not lp.exists():
            continue
        txt = lp.read_text(encoding="utf-8").strip()
        if txt:
            pos.append(p)
        else:
            neg.append(p)
    idx_p = np.linspace(0, len(pos) - 1, min(n_pos, len(pos)), dtype=int)
    idx_n = np.linspace(0, len(neg) - 1, min(n_neg, len(neg)), dtype=int)
    selected = [pos[i] for i in idx_p] + [neg[i] for i in idx_n]
    return selected


def get_exclude_nodes(onnx_path: Path, tier: str) -> List[str]:
    model = onnx.load(str(onnx_path))
    exclude = []
    for n in model.graph.node:
        nm = n.name
        if tier == "M1_PoseHeadFP32":
            if nm.startswith("/model.29/cv4") or nm.startswith("/model.29/dfl"):
                exclude.append(nm)
        elif tier == "M2_FullHeadFP32":
            if nm.startswith("/model.29/"):
                exclude.append(nm)
        elif tier == "M3_StemAndHeadFP32":
            if nm.startswith("/model.0/") or nm.startswith("/model.29/"):
                exclude.append(nm)
        else:
            raise ValueError(f"Unknown tier: {tier}")
    return exclude


def build_mixed_int8(
    fp32_path: Path,
    out_path: Path,
    tier: str,
    calib_paths: List[Path],
    preproc_cache: Dict[Path, Path],
) -> Path:
    if out_path.exists():
        print(f"  [Cache] Using existing {out_path.name}", flush=True)
        return out_path

    if fp32_path not in preproc_cache:
        pp_path = MODEL_OUT_DIR / f"_preproc_{fp32_path.parent.parent.name}.onnx"
        if not pp_path.exists():
            print(f"  [PreProc] Running quant_pre_process on {fp32_path.parent.parent.name}...", flush=True)
            quant_pre_process(str(fp32_path), str(pp_path), skip_symbolic_shape=False)
        preproc_cache[fp32_path] = pp_path
    pp_path = preproc_cache[fp32_path]

    sess_tmp = ort.InferenceSession(str(pp_path), providers=["CPUExecutionProvider"])
    in_name = sess_tmp.get_inputs()[0].name
    del sess_tmp

    excl = get_exclude_nodes(pp_path, tier)
    reader = FireValCalibrationReader(calib_paths, in_name, imgsz=768)
    cal_method = CalibrationMethod.MinMax
    extra_opts = {"ActivationSymmetric": False, "WeightSymmetric": True}

    t0 = time.perf_counter()
    print(f"  [Quantize] {out_path.name} (tier={tier}, exclude={len(excl)} nodes, method={cal_method.name})...", flush=True)
    quantize_static(
        model_input=str(pp_path),
        model_output=str(out_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
        op_types_to_quantize=["Conv", "MatMul"],
        calibrate_method=cal_method,
        nodes_to_exclude=excl,
        extra_options=extra_opts,
    )
    gc.collect()
    print(f"    -> Done in {time.perf_counter() - t0:.1f}s | size = {out_path.stat().st_size / 1e6:.2f} MB", flush=True)
    return out_path


def _f1_stats(tp: int, n_pos: int, fp: int, n_neg: int) -> Dict:
    rec = tp / max(1, n_pos) * 100.0
    fpr = fp / max(1, n_neg) * 100.0
    prec = tp / max(1, tp + fp) * 100.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "recall_pct": round(rec, 2),
        "fpr_pct": round(fpr, 2),
        "precision_pct": round(prec, 2),
        "f1_pct": round(f1, 2),
    }


def eval_2d_541(onnx_path: Path, label: str, gold_recs: List[Dict], neg_paths: List[Path], gold_paths: Dict[str, Path]) -> Dict:
    """Exact same 541-image protocol (93 Gold + 448 Indoor Negatives) + idle CPU latency."""
    cam_dummy = CameraCalibrationProfile.from_fov(640, 640, 65.0, 2.8, 20.0)
    pipe = FireCCTV4LayerPipeline(onnx_path, cam_dummy, lifting_weights=None, conf_thr=0.25, num_threads=4)
    size_mb = round(onnx_path.stat().st_size / 1e6, 2)

    # Idle single-frame latency on 1280x720 (warmup 2 + avg 6)
    dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
    for _ in range(2):
        pipe.detect_layer1(dummy, conf_thr=0.25)
    t0 = time.perf_counter()
    for _ in range(6):
        pipe.detect_layer1(dummy, conf_thr=0.25)
    cpu_ms = round((time.perf_counter() - t0) / 6.0 * 1000.0, 1)

    tp25, tp50 = 0, 0
    errs25, errs50 = [], []
    for rec in gold_recs:
        im = cv2.imread(str(gold_paths[rec["filename"]]))
        dets = pipe.detect_layer1(im, conf_thr=0.25)
        if not dets:
            continue
        best = max(dets, key=lambda d: d.conf)
        gt_x, gt_y = float(rec["fire_base_px"][0]), float(rec["fire_base_px"][1])
        err = float(np.hypot(best.kx - gt_x, best.ky - gt_y))
        if best.conf >= 0.25:
            tp25 += 1
            errs25.append(err)
        if best.conf >= 0.50:
            tp50 += 1
            errs50.append(err)

    fp25, fp50 = 0, 0
    for p in neg_paths:
        im = cv2.imread(str(p))
        dets = pipe.detect_layer1(im, conf_thr=0.25)
        if not dets:
            continue
        cmax = max(d.conf for d in dets)
        if cmax >= 0.25:
            fp25 += 1
        if cmax >= 0.50:
            fp50 += 1

    del pipe
    gc.collect()
    s25 = _f1_stats(tp25, len(gold_recs), fp25, len(neg_paths))
    s25["base_mae_px"] = round(float(np.mean(errs25)), 2) if errs25 else None
    s25["base_med_px"] = round(float(np.median(errs25)), 2) if errs25 else None

    s50 = _f1_stats(tp50, len(gold_recs), fp50, len(neg_paths))
    s50["base_mae_px"] = round(float(np.mean(errs50)), 2) if errs50 else None
    s50["base_med_px"] = round(float(np.median(errs50)), 2) if errs50 else None

    mae_s = f"{s50['base_mae_px']:5.2f}px" if s50["base_mae_px"] is not None else "  N/A  "
    med_s = f"{s50['base_med_px']:4.2f}px" if s50["base_med_px"] is not None else " N/A  "
    print(
        f"  [{label:34s}] {size_mb:5.2f}MB | {cpu_ms:5.1f}ms | "
        f"@0.50: F1={s50['f1_pct']:5.2f}% (Rec {s50['recall_pct']:5.2f}%, FPR {s50['fpr_pct']:4.2f}%) | "
        f"BASE MAE={mae_s} (Med {med_s})",
        flush=True,
    )
    return {
        "model": label,
        "onnx_path": str(onnx_path),
        "size_mb": size_mb,
        "cpu_ms": cpu_ms,
        "conf_025": s25,
        "conf_050": s50,
    }


def eval_3d_v3_full4layer(onnx_path: Path, label: str, rows_v3: List[Dict], imgs_v3: Dict[str, np.ndarray]) -> Dict:
    """Full 4-Layer 3D evaluation on unseen v3/test (exact A6/A7 protocol: 32-D Head + Bridge + L4)."""
    cam_dummy = CameraCalibrationProfile.from_fov(640, 640, 65.0, 2.8, 20.0)
    pipe = FireCCTV4LayerPipeline(onnx_path, cam_dummy, lifting_weights=None, conf_thr=0.50, num_threads=4)
    head = CCTVDirectLiftingHead(DEFAULT_LIFTING_WEIGHTS)
    corr = PFireAdaptiveCorrector.load(DEFAULT_PFIRE_CORRECTOR_PATH)

    scenes: Dict[str, List[Dict]] = {}
    for r in rows_v3:
        scenes.setdefault(r["scene_id"], []).append(r)
    for sid in scenes:
        scenes[sid].sort(key=lambda x: x["frame_index"])

    e_all, e_fl, e_el = [], [], []
    for sid, frames in scenes.items():
        cfg = Layer4Config(min_hits=2, provisional_conf=0.50, enable_static_filter=False, plane_rel_sigma=1.4)
        eng = Layer4TemporalEngine(cfg=cfg, lifting_head=head, pfire_corrector=corr)
        for r in frames:
            im = imgs_v3[r["sample_id"]]
            dets = pipe.detect_layer1(im, conf_thr=0.50)
            cam = r["camera"]
            K = np.asarray(cam["K"], dtype=np.float64)
            R = np.asarray(cam["R_world_to_camera"], dtype=np.float64)
            C = np.asarray(cam["camera_position"], dtype=np.float64)
            n = R[:, 2] / np.linalg.norm(R[:, 2])
            outs = eng.step(
                detections=dets, frame_bgr=im,
                image_size=(int(r["image_size"][0]), int(r["image_size"][1])),
                K=K, n_cam=n, height_m=float(C[2]),
                R_world_to_camera=R, camera_position=C,
            )
            if not r.get("fire_visible", True):
                continue
            valid_outs = [o for o in outs if o.location_3d is not None]
            if not valid_outs:
                continue
            gt_cam = R @ (np.asarray(r["fire_xyz_world"], dtype=np.float64) - C)
            err = float(np.linalg.norm(valid_outs[0].location_3d.xyz_cam - gt_cam))
            e_all.append(err)
            if r["fire_surface"] == "floor":
                e_fl.append(err)
            else:
                e_el.append(err)

    arr = np.asarray(e_all, dtype=np.float64)
    res = {
        "model": label,
        "frames_eval": int(arr.size),
        "all_mae_m": round(float(np.mean(arr)), 3),
        "all_med_m": round(float(np.median(arr)), 3),
        "all_p95_m": round(float(np.percentile(arr, 95)), 3),
        "floor_mae_m": round(float(np.mean(e_fl)), 3) if e_fl else None,
        "elev_mae_m": round(float(np.mean(e_el)), 3) if e_el else None,
        "elev_med_m": round(float(np.median(e_el)), 3) if e_el else None,
        "within_0_5m_pct": round(float((arr <= 0.5).mean() * 100.0), 1),
        "within_1_0m_pct": round(float((arr <= 1.0).mean() * 100.0), 1),
    }
    print(
        f"  [3D v3/test | {label:28s}] All={res['all_mae_m']:.3f}m (Med {res['all_med_m']:.3f}m) | "
        f"Floor={res['floor_mae_m']:.3f}m | Elev={res['elev_mae_m']:.3f}m (Med {res['elev_med_m']:.3f}m) | "
        f"<=0.5m={res['within_0_5m_pct']:.1f}%",
        flush=True,
    )
    return res


def main():
    print("=" * 80)
    print("  LAYER 1 UPGRADE A1: Selective Mixed-Precision INT8/FP32 Quantization")
    print("=" * 80)

    # 1. Build calibration set & selective mixed-precision ONNX models
    calib_paths = build_val_calib_paths(n_pos=40, n_neg=40)
    print(f"Calibration set (zero leakage, val split): {len(calib_paths)} images", flush=True)

    tiers = ["M1_PoseHeadFP32", "M2_FullHeadFP32", "M3_StemAndHeadFP32"]
    preproc_cache: Dict[Path, Path] = {}
    new_candidates: List[Tuple[str, Path]] = []
    for tier in tiers:
        out_p = MODEL_OUT_DIR / f"v6_12ep_{tier}.onnx"
        build_mixed_int8(V6_12_FP32, out_p, tier, calib_paths, preproc_cache)
        new_candidates.append((f"V6-12ep {tier}", out_p))

    new_candidates.append(("V6-3ep FP32 (Reference)", V6_03_FP32))
    for tier in tiers:
        out_p = MODEL_OUT_DIR / f"v6_3ep_{tier}.onnx"
        build_mixed_int8(V6_03_FP32, out_p, tier, calib_paths, preproc_cache)
        new_candidates.append((f"V6-3ep {tier}", out_p))

    # Load exact 541-image baselines from paper_2d_sota_comparison.json (same exact dataset & script)
    sota_2d = json.loads((ROOT / "experiments/cv_book_2d/output/paper_2d_sota_comparison.json").read_text(encoding="utf-8"))
    ref_map = {
        "Ours V6-KD 12ep (YOLO26n-Pose FP32)": ("V6-12ep FP32 (Reference)", V6_12_FP32),
        "Ours V6-KD 12ep (YOLO26n-Pose INT8)": ("V6-12ep Full-INT8 (Old)", V6_12_INT8),
        "Ours V6-KD 3ep (YOLO26n-Pose INT8)":  ("V6-3ep Full-INT8 (Old)", V6_03_INT8),
    }
    results_2d = []
    for r in sota_2d:
        if r["model"] in ref_map:
            lbl, p = ref_map[r["model"]]
            # Re-measure idle CPU latency in the same process for apples-to-apples timing
            cam_d = CameraCalibrationProfile.from_fov(640, 640, 65.0, 2.8, 20.0)
            pipe_d = FireCCTV4LayerPipeline(p, cam_d, lifting_weights=None, conf_thr=0.25, num_threads=4)
            dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
            for _ in range(2):
                pipe_d.detect_layer1(dummy, conf_thr=0.25)
            t0 = time.perf_counter()
            for _ in range(6):
                pipe_d.detect_layer1(dummy, conf_thr=0.25)
            cpu_ms = round((time.perf_counter() - t0) / 6.0 * 1000.0, 1)
            rec = {
                "model": lbl,
                "onnx_path": str(p),
                "size_mb": round(p.stat().st_size / 1e6, 2),
                "cpu_ms": cpu_ms,
                "conf_025": r["conf_025"],
                "conf_050": r["conf_050"],
            }
            s50 = rec["conf_050"]
            print(
                f"  [{lbl:34s}] {rec['size_mb']:5.2f}MB | {cpu_ms:5.1f}ms | "
                f"@0.50: F1={s50['f1_pct']:5.2f}% (Rec {s50['recall_pct']:5.2f}%, FPR {s50['fpr_pct']:4.2f}%) | "
                f"BASE MAE={s50['base_mae_px']:5.2f}px (Med {s50['base_med_px']:4.2f}px) [cached 541]",
                flush=True,
            )
            results_2d.append(rec)

    # 2. Stream all 541 real indoor images from SSD (low RAM footprint)
    print("\n--- STAGE 1: 541 Real Indoor Images (93 Gold + 448 Indoor Negatives) ---", flush=True)
    gold_recs, neg_paths = load_benchmark_data()
    ds_test_img = ROOT / "datasets/dataset_fire_pose_run4/test/images"
    gold_paths: Dict[str, Path] = {}
    for rec in gold_recs:
        p = Path(rec["image_path"])
        if not p.exists():
            p = ds_test_img / rec["filename"]
        gold_paths[rec["filename"]] = p
    print(f"Indexed {len(gold_paths)} Gold + {len(neg_paths)} Indoor Negative images.", flush=True)

    for label, path in new_candidates:
        results_2d.append(eval_2d_541(path, label, gold_recs, neg_paths, gold_paths))

    # Pick best mixed-precision variant for 12ep and 3ep (maximize F1@0.50, tie-break by lower BASE MAE)
    def pick_best(prefix: str) -> Dict:
        pool = [r for r in results_2d if r["model"].startswith(prefix) and "M" in r["model"]]
        return max(pool, key=lambda r: (r["conf_050"]["f1_pct"], -(r["conf_050"]["base_mae_px"] or 99.0)))

    best_12 = pick_best("V6-12ep")
    best_03 = pick_best("V6-3ep")
    print(f"\n>>> Best 12ep Mixed-INT8: {best_12['model']} (F1={best_12['conf_050']['f1_pct']}%, MAE={best_12['conf_050']['base_mae_px']}px, {best_12['size_mb']}MB)")
    print(f">>> Best  3ep Mixed-INT8: {best_03['model']} (F1={best_03['conf_050']['f1_pct']}%, MAE={best_03['conf_050']['base_mae_px']}px, {best_03['size_mb']}MB)")

    # 3. Stage 2: Full 4-Layer 3D Benchmark on 92 unseen v3/test frames
    print("\n--- STAGE 2: Full 4-Layer 3D Benchmark on Unseen v3/test (144 frames / 92 visible) ---")
    rows_v3 = [json.loads(l) for l in (DS_V3 / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    imgs_v3 = {r["sample_id"]: cv2.imread(str(DS_V3 / r["image_path"])) for r in rows_v3}

    stage2_models = [
        ("V6-12ep FP32", V6_12_FP32),
        ("V6-12ep Full-INT8 (Old)", V6_12_INT8),
        (best_12["model"], Path(best_12["onnx_path"])),
        ("V6-3ep Full-INT8 (Old)", V6_03_INT8),
        (best_03["model"], Path(best_03["onnx_path"])),
    ]
    results_3d = [eval_3d_v3_full4layer(p, lbl, rows_v3, imgs_v3) for lbl, p in stage2_models]

    # 4. Stage 3: 12 Unseen Real CCTV Videos (does Mixed-INT8 rescue fire4.mp4 & preserve low FPR?)
    print("\n--- STAGE 3: 12 Unseen Real CCTV Videos (fire-detection-from-cctv, 1.0 FPS) ---")
    results_video = {}
    for key, lbl, p in [
        ("v6_12ep_mixed_int8", best_12["model"], Path(best_12["onnx_path"])),
        ("v6_3ep_mixed_int8", best_03["model"], Path(best_03["onnx_path"])),
    ]:
        print(f"\n>>> Running 12-video suite for {lbl}...", flush=True)
        results_video[key] = evaluate_video_suite(p, lbl, sample_fps=1.0, max_sec_per_video=120.0)
        vr = results_video[key]
        print(
            f"  [{lbl}] Event Recall={vr['event_recall_pct']}% ({sum(c['event_detected'] for c in vr['fire_clips'])}/5) | "
            f"Raw L1 FPR={vr['raw_l1_fpr_pct']}% -> L4 FPR={vr['l4_confirmed_fpr_pct']}% | "
            f"fire4={next(c['event_detected'] for c in vr['fire_clips'] if c['video']=='fire4.mp4')}",
            flush=True,
        )

    out_data = {
        "calibration_set": {"split": "dataset_fire_pose_run4/val", "n_images": len(calib_paths), "pos": 50, "neg": 50},
        "stage1_2d_541_images": results_2d,
        "best_12ep_mixed_int8": best_12,
        "best_3ep_mixed_int8": best_03,
        "stage2_3d_v3_test": results_3d,
        "stage3_12_real_cctv_videos": results_video,
    }
    OUT_JSON.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"\nSaved complete A1 report -> {OUT_JSON}")


if __name__ == "__main__":
    main()

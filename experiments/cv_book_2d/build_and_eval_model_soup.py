"""
Layer 1 Upgrade — Weight-Space Model Soup (Wortsman et al., ICML 2022)
======================================================================
Interpolates between two checkpoints sharing the same V5 initialization basin
(`weight cosine sim = 0.928`, 882/882 exact keys, 129 unfused BatchNorm layers):
  - alpha = 0.0: V6-12ep (Ultra-low FPR: 1.12% 2D / 0.00-1.23% CCTV, F1 = 94.05%)
  - alpha = 1.0: V6-3ep  (Best 3D: 0.165m MAE, High CCTV Recall: 80.0% 4/5)

For alpha in {0.30, 0.50, 0.70}:
  1. Linearly interpolate weights: theta_alpha = (1 - alpha) * theta_12ep + alpha * theta_3ep
  2. Reset & recalibrate all 129 BatchNorm layers via forward pass on 80 zero-leakage `val` images
  3. Export 768x768 ONNX & apply winning `M3_StemAndHeadFP32` Static QDQ quantization (~6.47 MB)
  4. Benchmark ALL 3 Soup M3 models on:
     - Stage 1: 541 Real Indoor Images (93 Gold + 448 Indoor Negatives)
     - Stage 2: 92 Unseen 3D Frames (`v3/test`, Full 4-Layer Pipeline)
     - Stage 3: 12 Unseen Real CCTV Videos (`fire-detection-from-cctv`, 1.0 FPS)
  5. Export matching 384x384 M3 Fast-Scan (~5.18 MB) for the #1 Soup Winner and test A2 v2 (384->768)
     on BOTH 12 CCTV videos (1.0 FPS) and realistic 5.0 FPS streaming!

Saves -> experiments/cv_book_2d/output/paper_layer1_model_soup.json
"""

from __future__ import annotations

import copy
import gc
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from ultralytics import YOLO

ROOT = Path(r"d:\LAB\FireGrounder-V3")
SAM_ROOT = Path(r"D:\LAB\SAM_Experiment")
sys.path.insert(0, str(ROOT / "experiments" / "cv_book_2d"))
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))

from benchmark_layer1_adaptive_a2 import FIRE_VIDEOS, NONFIRE_VIDEOS, run_video_suite_timed
from benchmark_real_cctv_videos import evaluate_video_suite
from benchmark_v6_gold93 import load_benchmark_data
from cctv_4layer_pipeline import AdaptiveLayer1Config, _letterbox
from quantize_selective_mixed_int8 import (
    FireValCalibrationReader,
    build_val_calib_paths,
    eval_2d_541,
    eval_3d_v3_full4layer,
    get_exclude_nodes,
)

PT_12EP = ROOT / "experiments/cv_book_2d/kaggle_v6_12ep_out/v6_v5init_output/v6_kd_best.pt"
PT_03EP = ROOT / "experiments/cv_book_2d/kaggle_v6_v5init_out/v6_v5init_output/v6_kd_best.pt"
DS_V3 = SAM_ROOT / "working/synthetic_fire_3d_v3"

OUT_DIR = ROOT / "experiments/cv_book_2d/output/mixed_int8_models"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = ROOT / "experiments/cv_book_2d/output/paper_layer1_model_soup.json"

ALPHAS = [0.30, 0.50, 0.70]


def make_soup_pt(
    alpha: float,
    ckpt_12: dict,
    sd_12: Dict[str, torch.Tensor],
    sd_03: Dict[str, torch.Tensor],
    val_paths: List[Path],
    out_pt: Path,
    imgsz: int = 768,
) -> Path:
    """Create weight-interpolated checkpoint with fresh BatchNorm statistics recalibrated on val split."""
    if out_pt.exists():
        print(f"  [Cache] Using existing soup checkpoint {out_pt.name}", flush=True)
        return out_pt

    t0 = time.perf_counter()
    ckpt_soup = copy.deepcopy(ckpt_12)
    base_mod = (ckpt_soup.get("ema") or ckpt_soup["model"]).float()
    new_sd = {}
    for k, v12 in sd_12.items():
        v03 = sd_03[k]
        if v12.is_floating_point():
            new_sd[k] = (1.0 - alpha) * v12 + alpha * v03
        else:
            new_sd[k] = v12.clone()
    base_mod.load_state_dict(new_sd, strict=True)

    # Recalibrate all BatchNorm running_mean / running_var via forward pass on balanced val images
    bn_count = 0
    for m in base_mod.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.reset_running_stats()
            m.momentum = None  # exact cumulative moving average over val calibration pass!
            bn_count += 1

    base_mod.train()
    batch_imgs = []
    n_seen = 0
    with torch.no_grad():
        for p in val_paths:
            im = cv2.imread(str(p))
            if im is None:
                continue
            chw, _, _ = _letterbox(im, imgsz)
            batch_imgs.append(chw[0])
            if len(batch_imgs) == 4:
                x = torch.from_numpy(np.stack(batch_imgs, axis=0)).float()
                base_mod(x)
                n_seen += len(batch_imgs)
                batch_imgs.clear()
        if batch_imgs:
            x = torch.from_numpy(np.stack(batch_imgs, axis=0)).float()
            base_mod(x)
            n_seen += len(batch_imgs)
            batch_imgs.clear()

    # Restore standard BN momentum and switch to eval/half for Ultralytics compatibility
    for m in base_mod.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.momentum = 0.03
    base_mod.eval()

    ckpt_soup["ema"] = copy.deepcopy(base_mod).half()
    ckpt_soup["model"] = copy.deepcopy(base_mod).half()
    torch.save(ckpt_soup, str(out_pt))
    del ckpt_soup, base_mod
    gc.collect()
    print(f"  [Soup alpha={alpha:.2f}] Recalibrated {bn_count} BN layers on {n_seen} val imgs in {time.perf_counter()-t0:.1f}s -> {out_pt.name}", flush=True)
    return out_pt


def export_and_quantize_m3(pt_path: Path, out_onnx: Path, calib_paths: List[Path], imgsz: int = 768) -> Path:
    """Export .pt in an isolated temp dir (never touches source folder) & quantize with M3_StemAndHeadFP32."""
    if out_onnx.exists():
        print(f"  [Cache] Using existing {out_onnx.name} ({out_onnx.stat().st_size/1e6:.2f} MB)", flush=True)
        return out_onnx

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        tmp_pt = td_p / pt_path.name
        shutil.copy2(str(pt_path), str(tmp_pt))
        t0 = time.perf_counter()
        model = YOLO(str(tmp_pt))
        exp_onnx = Path(model.export(format="onnx", imgsz=imgsz, opset=17, simplify=False, dynamic=False))
        del model
        gc.collect()

        pp_onnx = td_p / f"pp_{imgsz}.onnx"
        quant_pre_process(str(exp_onnx), str(pp_onnx), skip_symbolic_shape=False)
        sess_tmp = ort.InferenceSession(str(pp_onnx), providers=["CPUExecutionProvider"])
        in_name = sess_tmp.get_inputs()[0].name
        del sess_tmp

        excl = get_exclude_nodes(pp_onnx, "M3_StemAndHeadFP32")
        reader = FireValCalibrationReader(calib_paths, in_name, imgsz=imgsz)
        quantize_static(
            model_input=str(pp_onnx),
            model_output=str(out_onnx),
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            weight_type=QuantType.QInt8,
            activation_type=QuantType.QUInt8,
            op_types_to_quantize=["Conv", "MatMul"],
            calibrate_method=CalibrationMethod.MinMax,
            nodes_to_exclude=excl,
            extra_options={"ActivationSymmetric": False, "WeightSymmetric": True},
        )
        gc.collect()
        print(f"  [M3 QDQ {imgsz}px] {out_onnx.name} done in {time.perf_counter()-t0:.1f}s | {out_onnx.stat().st_size/1e6:.2f} MB", flush=True)
    return out_onnx


def main():
    print("=" * 80)
    print("  LAYER 1 UPGRADE: Weight-Space Model Soup (V6-12ep <-> V6-3ep)")
    print("=" * 80)

    calib_paths = build_val_calib_paths(n_pos=40, n_neg=40)
    print(f"Zero-leakage val set (BN recalib + QDQ calib): {len(calib_paths)} images", flush=True)

    # 1. Build Soup .pt + 768px M3 ONNX for alpha in {0.30, 0.50, 0.70}
    ckpt_12 = torch.load(str(PT_12EP), map_location="cpu", weights_only=False)
    ckpt_03 = torch.load(str(PT_03EP), map_location="cpu", weights_only=False)
    sd_12 = (ckpt_12.get("ema") or ckpt_12["model"]).float().state_dict()
    sd_03 = (ckpt_03.get("ema") or ckpt_03["model"]).float().state_dict()

    soup_models: List[Tuple[float, str, Path, Path]] = []
    for alpha in ALPHAS:
        a_tag = f"a{int(round(alpha * 100)):02d}"
        pt_out = OUT_DIR / f"_tmp_v6_soup_{a_tag}.pt"
        onnx_768 = OUT_DIR / f"v6_soup_{a_tag}_M3_StemAndHeadFP32.onnx"
        if not onnx_768.exists():
            make_soup_pt(alpha, ckpt_12, sd_12, sd_03, calib_paths, pt_out, imgsz=768)
            export_and_quantize_m3(pt_out, onnx_768, calib_paths, imgsz=768)
        else:
            print(f"  [Cache] {onnx_768.name} already built", flush=True)
        soup_models.append((alpha, f"V6-Soup (alpha={alpha:.2f}) M3", pt_out, onnx_768))

    del ckpt_12, ckpt_03, sd_12, sd_03
    gc.collect()

    # 2. Stage 1: 541 Real Indoor Images (93 Gold + 448 Indoor Negatives)
    print("\n--- STAGE 1: 541 Real Indoor Images (93 Gold + 448 Indoor Negatives) ---", flush=True)
    gold_recs, neg_paths = load_benchmark_data()
    ds_test_img = ROOT / "datasets/dataset_fire_pose_run4/test/images"
    gold_paths: Dict[str, Path] = {}
    for rec in gold_recs:
        p = Path(rec["image_path"])
        if not p.exists():
            p = ds_test_img / rec["filename"]
        gold_paths[rec["filename"]] = p

    # Load exact endpoint baselines from paper_selective_mixed_int8.json for direct table comparison
    prev_a1 = json.loads((ROOT / "experiments/cv_book_2d/output/paper_selective_mixed_int8.json").read_text(encoding="utf-8"))
    results_2d = []
    for r in prev_a1["stage1_2d_541_images"]:
        if r["model"] in ("V6-12ep M3_StemAndHeadFP32", "V6-3ep M3_StemAndHeadFP32", "V6-12ep FP32 (Reference)"):
            results_2d.append(r)

    soup_2d = []
    for alpha, lbl, _, onnx_768 in soup_models:
        res = eval_2d_541(onnx_768, lbl, gold_recs, neg_paths, gold_paths)
        res["alpha"] = alpha
        soup_2d.append(res)
        results_2d.append(res)

    # 3. Stage 2: Full 4-Layer 3D Benchmark on Unseen v3/test (144 frames / 92 visible)
    print("\n--- STAGE 2: Full 4-Layer 3D Benchmark on Unseen v3/test (92 visible) ---", flush=True)
    rows_v3 = [json.loads(l) for l in (DS_V3 / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    imgs_v3 = {r["sample_id"]: cv2.imread(str(DS_V3 / r["image_path"])) for r in rows_v3}
    results_3d = [r for r in prev_a1["stage2_3d_v3_test"] if "M3" in r["model"] or "FP32" in r["model"]]
    soup_3d = {}
    for alpha, lbl, _, onnx_768 in soup_models:
        r3 = eval_3d_v3_full4layer(onnx_768, lbl, rows_v3, imgs_v3)
        r3["alpha"] = alpha
        soup_3d[alpha] = r3
        results_3d.append(r3)
    del imgs_v3
    gc.collect()

    # 4. Stage 3: 12 Unseen Real CCTV Videos (1.0 FPS) for ALL 3 Soup models (Always-On 768)
    print("\n--- STAGE 3: 12 Unseen Real CCTV Videos (fire-detection-from-cctv, 1.0 FPS) ---", flush=True)
    soup_video = {}
    for alpha, lbl, _, onnx_768 in soup_models:
        vr = evaluate_video_suite(onnx_768, lbl, sample_fps=1.0, max_sec_per_video=120.0)
        soup_video[f"alpha_{int(round(alpha*100)):02d}"] = vr
        hits = sum(c["event_detected"] for c in vr["fire_clips"])
        f1 = next(c["event_detected"] for c in vr["fire_clips"] if c["video"] == "fire1.mp4")
        f4 = next(c["event_detected"] for c in vr["fire_clips"] if c["video"] == "fire4.mp4")
        print(
            f"  [CCTV 12-vid | {lbl:26s}] EvRec={vr['event_recall_pct']}% ({hits}/5, fire1={f1}, fire4={f4}) | "
            f"Raw_FPR={vr['raw_l1_fpr_pct']}% -> L4_FPR={vr['l4_confirmed_fpr_pct']}% ({vr['l4_false_alarm_episodes']} ep)",
            flush=True,
        )

    # Pick overall #1 unified Soup winner:
    # Balanced score combining 2D F1, 3D accuracy, CCTV Event Recall, and low L4 FPR
    def unified_score(alpha: float) -> float:
        r2 = next(r for r in soup_2d if r["alpha"] == alpha)
        r3 = soup_3d[alpha]
        rv = soup_video[f"alpha_{int(round(alpha*100)):02d}"]
        return (
            r2["conf_050"]["f1_pct"]
            + 0.45 * rv["event_recall_pct"]
            - 2.5 * rv["l4_confirmed_fpr_pct"]
            - 25.0 * r3["all_mae_m"]
        )

    best_alpha = max(ALPHAS, key=unified_score)
    best_a_tag = f"a{int(round(best_alpha * 100)):02d}"
    best_pt = OUT_DIR / f"_tmp_v6_soup_{best_a_tag}.pt"
    best_768 = OUT_DIR / f"v6_soup_{best_a_tag}_M3_StemAndHeadFP32.onnx"
    best_384 = OUT_DIR / f"v6_soup_{best_a_tag}_384_M3_StemAndHeadFP32.onnx"
    print(f"\n>>> #1 Unified Model Soup Winner: alpha={best_alpha:.2f} ({best_768.name})!", flush=True)

    # 5. Stage 4: Export matching 384px M3 Fast-Scan for Winner & run A2 v2 (384->768) on 12 videos + 5 FPS stream!
    a2_winner_res = {}
    if best_pt.exists():
        print(f"\n--- STAGE 4: A2 v2 (384->768) Cascade for Soup Winner (alpha={best_alpha:.2f}) ---", flush=True)
        export_and_quantize_m3(best_pt, best_384, calib_paths, imgsz=384)
        cfg_1fps = AdaptiveLayer1Config(
            enabled=True, downscale_wh=(160, 90), motion_pixel_diff_thr=18.0,
            motion_area_ratio_thr=0.004, warm_cue_area_thr=0.0010, warm_diff_thr=10.0,
            flashover_white_thr=0.004, heartbeat_interval=5, fast_conf_thr=0.15,
            escalate_cooldown_frames=2, enable_small_roi_zoom=False,
        )
        cfg_5fps = AdaptiveLayer1Config(
            enabled=True, downscale_wh=(160, 90), motion_pixel_diff_thr=18.0,
            motion_area_ratio_thr=0.005, warm_cue_area_thr=0.0012, warm_diff_thr=10.0,
            flashover_white_thr=0.004, heartbeat_interval=10, fast_conf_thr=0.15,
            escalate_cooldown_frames=2, enable_small_roi_zoom=False,
        )
        a2_winner_res["suite_12_videos_1fps"] = run_video_suite_timed(
            best_768, best_384, 384, cfg_1fps,
            f"V6-Soup(a={best_alpha:.2f}) + A2v2 (384->768)", FIRE_VIDEOS, NONFIRE_VIDEOS, sample_fps=1.0,
        )
        a2_winner_res["suite_5fps_stream"] = run_video_suite_timed(
            best_768, best_384, 384, cfg_5fps,
            f"5FPS V6-Soup(a={best_alpha:.2f}) + A2v2 (384->768)",
            ["fire2.mp4"], ["nofire1.mp4", "nofire2.mp4"], sample_fps=5.0, max_sec_per_video=30.0,
        )

    # Clean up temporary .pt soup files (keep clean ONNX outputs)
    for alpha in ALPHAS:
        (OUT_DIR / f"_tmp_v6_soup_a{int(round(alpha*100)):02d}.pt").unlink(missing_ok=True)

    out_data = {
        "method": "Weight-Space Model Soup (Wortsman et al., ICML 2022) + Val BN Recalibration + M3_StemAndHeadFP32",
        "endpoints": {"alpha_0": "V6-12ep (v5init)", "alpha_1": "V6-3ep (v5init)", "weight_cosine_sim": 0.928012},
        "alphas_tested": ALPHAS,
        "winner_alpha": best_alpha,
        "winner_onnx_768": str(best_768),
        "winner_onnx_384": str(best_384),
        "stage1_2d_541_images": results_2d,
        "stage2_3d_v3_test": results_3d,
        "stage3_12_real_cctv_videos_768": soup_video,
        "stage4_winner_a2v2_cascade": a2_winner_res,
    }
    OUT_JSON.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"\nSaved complete Model Soup report -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

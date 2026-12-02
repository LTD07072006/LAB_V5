"""
Benchmark for Layer 1 Upgrade #2: 1-Shot Static Background Foreground Gate (`I_bg` Frame-1 Veto)
================================================================================================
Validates `StaticBackgroundForegroundGate` (reusing the exact same single empty-room reference `I_bg`
as `StaticRoomElevationPrior`) across 3 realistic benchmarks using our unified `V6-Soup (a=0.50) M3`
(6.36 MB) and high-recall `V6-3ep M3` (6.47 MB):

  Exp 1 — Real Indoor Hard Static FP Stress Test (`dataset_fire_pose_run4/test`, 448 indoor negatives):
          Collects ALL real indoor false positives triggered by `V6-Soup (a=0.50) M3` (@conf>=0.25 & 0.50)
          and measures Frame-1 Veto Rate under 4 realistic CCTV perturbations:
            (a) Sensor noise (sigma=4) + JPEG Q=75
            (b) -25% Room Dimming + noise + JPEG
            (c) +25% Room Brightening + noise + JPEG
            (d) ±1.5 px camera vibration + noise + JPEG
  Exp 2 — Real Newly-Ignited Fire Preservation (93 Real Gold Fire images w/ inpainted empty `I_bg`):
          Verifies Frame-1 Real Fire Recall stays ~100% (zero harm to real flames!).
  Exp 3 — 12 Unseen Real CCTV Videos (`fire-detection-from-cctv`, 1.0 FPS, ZERO synthetic bias!):
          Uses REAL pre-fire frame (`t=0.4s`) as `I_bg` for fire videos and REAL temporal-median empty
          background as `I_bg` for non-fire/smoke videos; compares Without vs With `StaticBackgroundForegroundGate`
          on `V6-Soup (a=0.50) M3` and `V6-3ep M3`.
  Exp 4 — Fail-Safe Safety Audit (Camera Bump / Pan + Day-RGB -> Night-IR Switch) + Latency & Storage.

Saves -> experiments/cv_book_2d/output/paper_static_bg_fg_gate.json
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import cv2
import numpy as np

ROOT = Path(r"d:\LAB\FireGrounder-V3")
sys.path.insert(0, str(ROOT / "experiments" / "cv_book_2d"))
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))

from benchmark_v6_gold93 import load_benchmark_data
from cctv_4layer_pipeline import CameraCalibrationProfile, FireCCTV4LayerPipeline
from static_bg_foreground_gate import ForegroundGateConfig, StaticBackgroundForegroundGate
from temporal_layer4 import Layer4Config

M3_DIR = ROOT / "experiments/cv_book_2d/output/mixed_int8_models"
SOUP_A50 = M3_DIR / "v6_soup_a50_M3_StemAndHeadFP32.onnx"
V6_03_M3 = M3_DIR / "v6_3ep_M3_StemAndHeadFP32.onnx"
VIDEO_ROOT = Path(r"D:\LAB\SAM_Experiment\datasets\fire-detection-from-cctv\data\video_data\train_videos")
OUT_JSON = ROOT / "experiments/cv_book_2d/output/paper_static_bg_fg_gate.json"

FIRE_VIDEOS = ["fire1.mp4", "fire2.mp4", "fire3.mp4", "fire4.mp4", "fire and smoke.mp4"]
NONFIRE_VIDEOS = ["nofire1.mp4", "nofire2.mp4", "newsmoke1.mp4", "newsmoke2.mp4", "smoke1.mp4", "smoke2.mp4", "smoke5.mp4"]


def perturb_cctv(img_bgr: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    """Apply realistic fixed-CCTV sensor noise, JPEG compression, lighting shift, or micro-vibration."""
    x = img_bgr.astype(np.float32)
    if mode == "dim_25":
        x = x * 0.75
    elif mode == "bright_25":
        x = x * 1.25
    x = np.clip(x + rng.normal(0.0, 4.0, size=x.shape), 0.0, 255.0).astype(np.uint8)
    if mode == "jitter_1_5px":
        dx = float(rng.choice([-1.5, 1.5]))
        dy = float(rng.choice([-1.5, 1.5]))
        M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
        x = cv2.warpAffine(x, M, (x.shape[1], x.shape[0]), borderMode=cv2.BORDER_REFLECT101)
    ok, enc = cv2.imencode(".jpg", x, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    if ok:
        x = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return x


def extract_real_video_bg(vpath: Path, is_fire: bool) -> np.ndarray:
    """Extract a realistic 1-shot setup background frame `I_bg` for each real CCTV video."""
    cap = cv2.VideoCapture(str(vpath))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if is_fire:
        # Real pre-fire frame right after camera starts (skip dark intro frames if mean < 15)
        bg = None
        for fidx in (5, 10, 25, 50, 100):
            if fidx >= total:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, fr = cap.read()
            if ok and fr is not None and float(fr.mean()) > 15.0:
                bg = fr
                break
        cap.release()
        if bg is None:
            raise RuntimeError(f"Could not read pre-fire bg from {vpath}")
        return bg
    else:
        # Temporal median across valid frames erases moving people/fog cleanly!
        hi = min(total - 1, 3000)
        lo = min(20, hi)
        idxs = np.linspace(lo, hi, 11, dtype=int)
        frames = []
        for i in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, fr = cap.read()
            if ok and fr is not None and float(fr.mean()) > 15.0:
                frames.append(fr)
        cap.release()
        if not frames:
            raise RuntimeError(f"Could not read bg from {vpath}")
        return np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)


def eval_12_videos_compare(onnx_path: Path, tag: str, sample_fps: float = 1.0, max_sec: float = 120.0) -> Dict:
    """
    Runs Layer 1 ONCE per frame across all 12 real CCTV videos, then feeds the exact same detections
    into two parallel Layer 4 engines: (A) Without I_bg Gate vs (B) With 1-Shot I_bg Foreground Gate!
    (2x faster and 100% apples-to-apples!)
    """
    cam = CameraCalibrationProfile.from_fov(1280, 720, 70.0, 2.8, 20.0)
    pipe = FireCCTV4LayerPipeline(onnx_path, cam, lifting_weights=None, conf_thr=0.50, num_threads=4)

    from temporal_layer4 import Layer4TemporalEngine
    l4_cfg = Layer4Config(min_hits=2, provisional_conf=0.75, enable_static_filter=True, fps=sample_fps, enable_horizon_ceiling_filter=False)

    def run_all(is_fire_list: List[Tuple[str, bool]]):
        res_no, res_yes = [], []
        tot_veto_fire, tot_raw_fire = 0, 0
        tot_veto_nf, tot_raw_nf = 0, 0
        for vname, is_fire in is_fire_list:
            vpath = VIDEO_ROOT / vname
            bg_bgr = extract_real_video_bg(vpath, is_fire=is_fire)
            fg_gate = StaticBackgroundForegroundGate(bg_bgr)
            eng_no = Layer4TemporalEngine(cfg=l4_cfg)
            eng_yes = Layer4TemporalEngine(cfg=l4_cfg)

            cap = cv2.VideoCapture(str(vpath))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            n_tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            step = max(1, int(round(fps / sample_fps)))
            max_f = min(n_tot, int(max_sec * fps))

            n_eval = 0
            raw_no = raw_yes = al_no = al_yes = ep_no = ep_yes = 0
            in_no = in_yes = False
            fidx = 0
            while fidx < max_f:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                n_eval += 1
                dets = pipe.detect_layer1(fr, conf_thr=0.50)
                dets_yes, _ = fg_gate.filter_detections(fr, dets)

                if dets:
                    raw_no += 1
                if dets_yes:
                    raw_yes += 1

                outs_no = eng_no.step(dets, frame_bgr=fr)
                outs_yes = eng_yes.step(dets_yes, frame_bgr=fr)
                h_no = any(o.alert for o in outs_no)
                h_yes = any(o.alert for o in outs_yes)
                if h_no:
                    al_no += 1
                    if not in_no:
                        ep_no += 1
                        in_no = True
                else:
                    in_no = False
                if h_yes:
                    al_yes += 1
                    if not in_yes:
                        ep_yes += 1
                        in_yes = True
                else:
                    in_yes = False
                fidx += step
            cap.release()

            if is_fire:
                tot_raw_fire += fg_gate.stats["checked"]
                tot_veto_fire += fg_gate.stats["vetoed_static_bg"]
            else:
                tot_raw_nf += fg_gate.stats["checked"]
                tot_veto_nf += fg_gate.stats["vetoed_static_bg"]

            res_no.append({"video": vname, "is_fire": is_fire, "frames": n_eval, "raw_pos": raw_no, "l4_alerts": al_no, "episodes": ep_no, "detected": al_no > 0})
            res_yes.append({"video": vname, "is_fire": is_fire, "frames": n_eval, "raw_pos": raw_yes, "l4_alerts": al_yes, "episodes": ep_yes, "detected": al_yes > 0, "fg_stats": dict(fg_gate.stats)})
        return res_no, res_yes, (tot_veto_fire, tot_raw_fire, tot_veto_nf, tot_raw_nf)

    clips = [(v, True) for v in FIRE_VIDEOS] + [(v, False) for v in NONFIRE_VIDEOS]
    r_no, r_yes, veto_counts = run_all(clips)

    def summarize(rows: List[Dict]) -> Dict:
        f_rows = [r for r in rows if r["is_fire"]]
        nf_rows = [r for r in rows if not r["is_fire"]]
        nf_f = sum(r["frames"] for r in nf_rows)
        nf_raw = sum(r["raw_pos"] for r in nf_rows)
        nf_l4 = sum(r["l4_alerts"] for r in nf_rows)
        nf_ep = sum(r["episodes"] for r in nf_rows)
        ev_hits = sum(r["detected"] for r in f_rows)
        return {
            "event_recall_pct": round(ev_hits / max(1, len(f_rows)) * 100.0, 1),
            "event_hits": f"{ev_hits}/{len(f_rows)}",
            "raw_l1_fpr_pct": round(nf_raw / max(1, nf_f) * 100.0, 2),
            "raw_l1_fp_frames": f"{nf_raw}/{nf_f}",
            "l4_confirmed_fpr_pct": round(nf_l4 / max(1, nf_f) * 100.0, 2),
            "l4_fp_frames": f"{nf_l4}/{nf_f}",
            "l4_episodes": nf_ep,
            "clips": rows,
        }

    s_no = summarize(r_no)
    s_yes = summarize(r_yes)
    print(
        f"  [{tag:22s} WITHOUT I_bg] EvRec={s_no['event_recall_pct']}% ({s_no['event_hits']}) | "
        f"Raw_FPR={s_no['raw_l1_fpr_pct']}% ({s_no['raw_l1_fp_frames']}) -> L4_FPR={s_no['l4_confirmed_fpr_pct']}% ({s_no['l4_fp_frames']}, {s_no['l4_episodes']} ep)",
        flush=True,
    )
    print(
        f"  [{tag:22s} WITH    I_bg] EvRec={s_yes['event_recall_pct']}% ({s_yes['event_hits']}) | "
        f"Raw_FPR={s_yes['raw_l1_fpr_pct']}% ({s_yes['raw_l1_fp_frames']}) -> L4_FPR={s_yes['l4_confirmed_fpr_pct']}% ({s_yes['l4_fp_frames']}, {s_yes['l4_episodes']} ep) | "
        f"Vetoed: NF={veto_counts[2]}/{veto_counts[3]}, Fire={veto_counts[0]}/{veto_counts[1]}",
        flush=True,
    )
    return {"without_bg_gate": s_no, "with_bg_gate": s_yes, "veto_counts": {"fire_vetoed": veto_counts[0], "fire_checked": veto_counts[1], "nonfire_vetoed": veto_counts[2], "nonfire_checked": veto_counts[3]}}


def main():
    print("=" * 80)
    print("  UPGRADE #2 BENCHMARK: 1-Shot Static Background Foreground Gate (I_bg)")
    print("=" * 80)

    cam = CameraCalibrationProfile.from_fov(640, 640, 65.0, 2.8, 20.0)
    pipe = FireCCTV4LayerPipeline(SOUP_A50, cam, lifting_weights=None, conf_thr=0.25, num_threads=4)
    gold_recs, neg_paths = load_benchmark_data()
    ds_test_img = ROOT / "datasets/dataset_fire_pose_run4/test/images"

    # =========================================================================
    # EXP 1: Real Indoor Hard Static FPs under 4 Realistic CCTV Perturbations
    # =========================================================================
    print("\n--- EXP 1: Real Indoor Hard Static FPs (448 negatives -> Frame-1 Veto Stress Test) ---", flush=True)
    hard_fps = []
    for p in neg_paths:
        im = cv2.imread(str(p))
        dets = pipe.detect_layer1(im, conf_thr=0.25)
        if dets:
            best = max(dets, key=lambda d: d.conf)
            hard_fps.append((p.name, im, best))
    n_fp25 = len(hard_fps)
    n_fp50 = sum(1 for _, _, d in hard_fps if d.conf >= 0.50)
    print(f"  Found {n_fp25} real indoor FPs (@0.25) / {n_fp50} hard FPs (@0.50) across 448 negatives.", flush=True)

    modes = ["noise_jpeg", "dim_25", "bright_25", "jitter_1_5px"]
    rng = np.random.default_rng(2026)
    exp1_summary = {"n_neg_total": len(neg_paths), "raw_fp_025": n_fp25, "raw_fp_050": n_fp50, "by_perturbation": {}}
    lat_samples = []
    for mode in modes:
        v25 = v50 = 0
        for nm, im_bg, det in hard_fps:
            im_t = perturb_cctv(im_bg, mode, rng)
            gate = StaticBackgroundForegroundGate(im_bg)
            t0 = time.perf_counter()
            dec = gate.evaluate_detection(im_t, det.box_xyxy, conf=det.conf)
            lat_samples.append((time.perf_counter() - t0) * 1000.0)
            if not dec.keep:
                v25 += 1
                if det.conf >= 0.50:
                    v50 += 1
        r25 = round(v25 / max(1, n_fp25) * 100.0, 1)
        r50 = round(v50 / max(1, n_fp50) * 100.0, 1)
        eff_fpr50 = round((n_fp50 - v50) / len(neg_paths) * 100.0, 2)
        exp1_summary["by_perturbation"][mode] = {
            "vetoed_025": f"{v25}/{n_fp25}", "veto_rate_025_pct": r25,
            "vetoed_050": f"{v50}/{n_fp50}", "veto_rate_050_pct": r50,
            "effective_frame1_fpr_050_pct": eff_fpr50,
        }
        print(f"  [Perturb: {mode:13s}] Frame-1 Veto @0.50: {v50:2d}/{n_fp50:2d} ({r50:5.1f}%) -> Frame-1 FPR={eff_fpr50:.2f}% | @0.25: {v25:2d}/{n_fp25:2d} ({r25:5.1f}%)", flush=True)

    # =========================================================================
    # EXP 2: Real Newly-Ignited Fire Preservation (93 Real Gold Fire Images)
    # =========================================================================
    print("\n--- EXP 2: Real Fire Preservation (93 Real Gold Fire Images, Inpainted Empty I_bg) ---", flush=True)
    gold_checked = gold_kept = 0
    for rec in gold_recs:
        p = Path(rec["image_path"])
        if not p.exists():
            p = ds_test_img / rec["filename"]
        im = cv2.imread(str(p))
        dets = pipe.detect_layer1(im, conf_thr=0.50)
        if not dets:
            continue
        best = max(dets, key=lambda d: d.conf)
        # Synthesize empty room before ignition via Telea inpainting of fire bbox
        H, W = im.shape[:2]
        mask = np.zeros((H, W), dtype=np.uint8)
        x1, y1, x2, y2 = [int(round(v)) for v in best.box_xyxy]
        pad = 6
        mask[max(0, y1 - pad):min(H, y2 + pad), max(0, x1 - pad):min(W, x2 + pad)] = 255
        im_bg_empty = cv2.inpaint(im, mask, 7, cv2.INPAINT_TELEA)
        gate = StaticBackgroundForegroundGate(im_bg_empty)
        dec = gate.evaluate_detection(im, best.box_xyxy, conf=best.conf)
        gold_checked += 1
        if dec.keep:
            gold_kept += 1
    gold_keep_pct = round(gold_kept / max(1, gold_checked) * 100.0, 2)
    print(f"  [Gold-93 Newly-Ignited Fire] Preserved at Frame 1: {gold_kept}/{gold_checked} ({gold_keep_pct}%)", flush=True)

    # =========================================================================
    # EXP 3: 12 Unseen Real CCTV Videos (ZERO Synthetic Tricks!)
    # =========================================================================
    print("\n--- EXP 3: 12 Unseen Real CCTV Videos (Real Pre-Fire / Median I_bg) ---", flush=True)
    vid_soup = eval_12_videos_compare(SOUP_A50, "V6-Soup(a=0.50) M3", sample_fps=1.0)
    vid_3ep = eval_12_videos_compare(V6_03_M3, "V6-3ep M3", sample_fps=1.0)

    # =========================================================================
    # EXP 4: Fail-Safe Safety Audit + Storage & Runtime Latency
    # =========================================================================
    print("\n--- EXP 4: Fail-Safe Camera-Bump & Day->Night Switch + Storage/Latency ---", flush=True)
    # Test on 10 real indoor scenes: 90px camera bump + inverted-contrast IR mode switch
    bump_pass = ir_pass = n_fs = 0
    size_kbs = []
    for nm, im_bg, det in hard_fps[:10]:
        gate = StaticBackgroundForegroundGate(im_bg)
        with tempfile.TemporaryDirectory() as td:
            p_npz = gate.save(Path(td) / "bg.npz")
            size_kbs.append(p_npz.stat().st_size / 1024.0)
        n_fs += 1
        # 1) Camera bumped 100px right & 60px down
        fr_bump = np.roll(np.roll(im_bg, 100, axis=1), 60, axis=0)
        d_b = gate.evaluate_detection(fr_bump, det.box_xyxy, conf=det.conf)
        if d_b.keep:
            bump_pass += 1
        # 2) Extreme Day->Night IR inversion (dark room + bright IR hotspot)
        fr_ir = cv2.cvtColor(255 - cv2.cvtColor(im_bg, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        d_i = gate.evaluate_detection(fr_ir, det.box_xyxy, conf=det.conf)
        if d_i.keep:
            ir_pass += 1
    avg_ms = round(float(np.mean(lat_samples)), 3) if lat_samples else 0.0
    avg_kb = round(float(np.mean(size_kbs)), 1) if size_kbs else 0.0
    print(f"  [Fail-Safe] Camera-Bump Pass: {bump_pass}/{n_fs} | Day->Night IR Pass: {ir_pass}/{n_fs} | Avg Latency={avg_ms:.3f} ms/det | Storage={avg_kb:.1f} KB", flush=True)

    out = {
        "exp1_real_indoor_hard_fps": exp1_summary,
        "exp2_gold93_fire_preservation": {"kept": gold_kept, "checked": gold_checked, "preservation_pct": gold_keep_pct},
        "exp3_12_unseen_real_cctv_videos": {"v6_soup_a50_m3": vid_soup, "v6_3ep_m3": vid_3ep},
        "exp4_failsafe_and_cost": {
            "camera_bump_failsafe_pass": f"{bump_pass}/{n_fs}",
            "day_to_night_ir_failsafe_pass": f"{ir_pass}/{n_fs}",
            "avg_latency_ms_per_det": avg_ms,
            "avg_storage_npz_kb": avg_kb,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Upgrade #2 report -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

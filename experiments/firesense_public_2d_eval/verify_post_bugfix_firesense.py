"""Post-Bugfix apples-to-apples FIRESENSE Protocol B benchmark (27 official videos).

Supports resumable per-video checkpointing (`firesense_post_bugfix_ckpt.json`) and
optional `--start`/`--end` slicing so long CPU runs never lose progress.
Reads baseline Protocol B from `firesense_27videos_benchmark.json` (read-only) and saves
exact Before vs After comparison to `firesense_post_bugfix_proto_b.json` once all 27 videos complete.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

ROOT = Path(r"d:\LAB\FireGrounder-V3")
EVAL_DIR = ROOT / "experiments" / "firesense_public_2d_eval"
BASE_JSON = EVAL_DIR / "firesense_27videos_benchmark.json"
CKPT_JSON = EVAL_DIR / "firesense_post_bugfix_ckpt.json"
OUT_JSON = EVAL_DIR / "firesense_post_bugfix_proto_b.json"

sys.path.insert(0, str(EVAL_DIR))
import benchmark_firesense_27videos as bf


def aggregate_and_save(videos: List[Dict[str, Any]], ckpt: Dict[str, Any], base: Dict[str, Any]) -> Dict[str, Any]:
    tp = fp = fn = tn = 0
    pos_fr_tot = pos_fr_hit = neg_fr_tot = neg_fr_hit = 0
    t_pos = t_neg = 0.0
    f_pos = f_neg = 0
    tiers_tot = {"tier0_skip": 0, "tier1_fast_only": 0, "tier25_dsnt": 0, "tier2_track_roi": 0, "tier2_highres": 0}
    per_video = []
    ttfd_list = []

    for v in videos:
        rec = ckpt.get(v["rel"])
        if rec is None:
            continue
        for tk in tiers_tot:
            tiers_tot[tk] += int(rec["tiers"].get(tk, 0))
        n_proc = int(rec["frames"])
        n_alert = int(rec["alert_frames"])
        t_vid = float(rec["t_vid_s"])
        alerted = n_alert >= 1
        if rec["is_pos"]:
            pos_fr_tot += n_proc; pos_fr_hit += n_alert
            t_pos += t_vid; f_pos += n_proc
            if alerted:
                tp += 1
                if rec["first_alert_s"] is not None:
                    ttfd_list.append(float(rec["first_alert_s"]))
            else:
                fn += 1
        else:
            neg_fr_tot += n_proc; neg_fr_hit += n_alert
            t_neg += t_vid; f_neg += n_proc
            if alerted:
                fp += 1
            else:
                tn += 1
        per_video.append({
            "rel": rec["rel"],
            "is_pos": rec["is_pos"],
            "frames": n_proc,
            "alert_frames": n_alert,
            "first_alert_s": rec["first_alert_s"],
            "fps": rec["fps"],
        })

    n_vid = tp + fp + fn + tn
    n_pos = tp + fn
    n_neg = fp + tn
    prec = tp / max(1, tp + fp)
    rec_v = tp / max(1, n_pos)
    f1 = 2 * prec * rec_v / max(1e-9, prec + rec_v)
    after = {
        "video_level": {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "acc_pct": round(100.0 * (tp + tn) / max(1, n_vid), 1),
            "recall_pct": round(100.0 * rec_v, 1),
            "fpr_pct": round(100.0 * fp / max(1, n_neg), 1),
            "precision_pct": round(100.0 * prec, 1),
            "f1_pct": round(100.0 * f1, 1),
        },
        "pos_frame_recall_pct": round(100.0 * pos_fr_hit / max(1, pos_fr_tot), 2),
        "neg_frame_fpr_pct": round(100.0 * neg_fr_hit / max(1, neg_fr_tot), 2),
        "median_ttfd_s": round(float(np.median(ttfd_list)), 2) if ttfd_list else None,
        "fps_positive": round(f_pos / max(t_pos, 1e-6), 2),
        "fps_negative": round(f_neg / max(t_neg, 1e-6), 2),
        "fps_overall": round((f_pos + f_neg) / max(t_pos + t_neg, 1e-6), 2),
        "total_frames_processed": f_pos + f_neg,
        "tier_breakdown": tiers_tot,
        "per_video": per_video,
    }
    return after


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=999)
    args = ap.parse_args()

    t0_all = time.perf_counter()
    base = json.loads(BASE_JSON.read_text(encoding="utf-8")).get("protocol_b_full_pipeline", {})
    videos = [v for v in bf.discover_videos() if v["ok"]]
    ckpt: Dict[str, Any] = json.loads(CKPT_JSON.read_text(encoding="utf-8")) if CKPT_JSON.exists() else {}

    dsnt_est = bf.DSNTUncertaintyEstimator(str(bf.DSNT_V8B), refine_blend=1.0, adaptive_scale_gate=True)
    adapt_cfg = bf.AdaptiveLayer1Config.fast_edge_cpu()

    slice_vids = videos[args.start:args.end]
    print(f"FIRESENSE Post-Bugfix Protocol B: running slice [{args.start}:{min(args.end, len(videos))}] of {len(videos)} videos (cached={len(ckpt)})", flush=True)

    for idx, v in enumerate(slice_vids, start=args.start):
        if v["rel"] in ckpt:
            print(f"  [{idx+1:2d}/{len(videos)}] SKIP cached {v['rel']}", flush=True)
            continue
        cam = bf.CameraCalibrationProfile.from_fov(max(64, v["w"]), max(64, v["h"]), hfov_deg=65.0, height_m=2.5, pitch_deg=18.0)
        pipe = bf.FireCCTV4LayerPipeline(
            onnx_path=bf.YOLO_M3_768,
            fast_onnx_path=bf.YOLO_M3_384,
            fast_imgsz=384,
            imgsz=768,
            camera=cam,
            lifting_weights=bf.LIFTING_COMPACT,
            elevation_prior=None,
            foreground_gate=None,
            roi_verifier_path=bf.STAGE2_MICRO,
            dsnt_estimator=dsnt_est,
            layer4_cfg=bf.Layer4Config(),
            adaptive_cfg=adapt_cfg,
            conformal_calibrator_path=bf.CONFORMAL_V2,
        )
        cap = cv2.VideoCapture(str(v["path"]))
        n_proc = 0
        n_alert = 0
        first_s = None
        t_vid = 0.0
        while n_proc < bf.MAX_FULL_FRAMES_PER_VID:
            ok, fr = cap.read()
            if not ok:
                break
            ts = n_proc / v["fps"]
            t0 = time.perf_counter()
            outs = pipe.process_frame(fr)
            t_vid += time.perf_counter() - t0
            n_proc += 1
            if any(o.alert for o in outs):
                n_alert += 1
                if first_s is None:
                    first_s = round(ts, 2)
        cap.release()
        st = pipe.adaptive_gate.stats if pipe.adaptive_gate is not None else {}
        tiers = {k: int(st.get(k, 0)) for k in ("tier0_skip", "tier1_fast_only", "tier25_dsnt", "tier2_track_roi", "tier2_highres")}
        fps_v = round(n_proc / max(t_vid, 1e-6), 2)
        ckpt[v["rel"]] = {
            "rel": v["rel"],
            "is_pos": v["is_pos"],
            "frames": n_proc,
            "alert_frames": n_alert,
            "first_alert_s": first_s,
            "fps": fps_v,
            "t_vid_s": round(t_vid, 3),
            "tiers": tiers,
        }
        CKPT_JSON.write_text(json.dumps(ckpt, indent=2, ensure_ascii=False), encoding="utf-8")
        alerted = n_alert >= 1
        tag = "TP" if (v["is_pos"] and alerted) else ("FN" if v["is_pos"] else ("FP" if alerted else "TN"))
        print(f"  [{idx+1:2d}/{len(videos)}] {tag} {v['rel']:32s} | f={n_proc:4d} | alerts={n_alert:4d} | first={str(first_s):>5s}s | {fps_v:5.2f} FPS | T2={tiers['tier2_highres']}", flush=True)

    if len(ckpt) >= len(videos):
        after = aggregate_and_save(videos, ckpt, base)
        bv, av = base.get("video_level", {}), after.get("video_level", {})
        print("\n=== FIRESENSE PROTOCOL B (27/27 COMPLETE): BEFORE vs AFTER ===", flush=True)
        print(f"  Video Acc   : {bv.get('acc_pct')}% -> {av.get('acc_pct')}%", flush=True)
        print(f"  Video Recall: {bv.get('recall_pct')}% -> {av.get('recall_pct')}% (TP={av.get('tp')}, FN={av.get('fn')})", flush=True)
        print(f"  Video FPR   : {bv.get('fpr_pct')}% -> {av.get('fpr_pct')}% (FP={av.get('fp')}, TN={av.get('tn')})", flush=True)
        print(f"  NegFrFPR    : {base.get('neg_frame_fpr_pct')}% -> {after.get('neg_frame_fpr_pct')}%", flush=True)
        print(f"  PosFrRecall : {base.get('pos_frame_recall_pct')}% -> {after.get('pos_frame_recall_pct')}%", flush=True)
        print(f"  FPS Overall : {base.get('fps_overall')} -> {after.get('fps_overall')} (neg={after.get('fps_negative')}, pos={after.get('fps_positive')})", flush=True)
        print(f"  Tiers Before: {base.get('tier_breakdown')}", flush=True)
        print(f"  Tiers After : {after.get('tier_breakdown')}", flush=True)
        OUT_JSON.write_text(json.dumps({
            "elapsed_s": round(time.perf_counter() - t0_all, 2),
            "before": base,
            "after": after,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nDONE ALL 27 VIDEOS -> {OUT_JSON}", flush=True)
    else:
        print(f"\nSlice done in {time.perf_counter() - t0_all:.1f}s ({len(ckpt)}/{len(videos)} cached in {CKPT_JSON})", flush=True)


if __name__ == "__main__":
    main()


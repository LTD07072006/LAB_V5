"""Phase Q4 Master Benchmark & Progression Figure Generator.

Evaluates:
  1. Real-Room `phong1` Q3 vs Q4 (reads `phong1_suite_q3.json` and `phong1_suite_q4.json`,
     running `tools/eval_real_room_suite.py` automatically if either is missing).
  2. Fast representative 6-video `FIRESENSE` edge subset (`posVideo1`, `posVideo4`, `posVideo8`,
     `negsVideo1`, `negsVideo2`, `negsVideo3`) comparing Q3 (`fast_edge_cpu`) vs Q4 (`edge_q4` + `production_cctv_q4`).
  3. Aggregates 100% verified metrics from disk across Q0 -> Q1 -> Q2 -> Q3 -> Q4 into
     `experiments/q4_multiscene_eval/q4_master_benchmark.json`.
  4. Renders a publication-ready 3-panel figure `experiments/q4_multiscene_eval/q4_edge_progression.png`.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "experiments" / "q4_multiscene_eval"
PHONG1_DIR = ROOT / "experiments" / "real_room_w5_w8" / "phong1"
FIRESENSE_DATA = ROOT / "experiments" / "firesense_public_2d_eval" / "data" / "extracted" / "fire"
LOCALIZER_DIR = ROOT / "models" / "Depth3D_Localizer"

for _p in (str(ROOT), str(ROOT / "tools"), str(LOCALIZER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cctv_4layer_pipeline import (  # noqa: E402
    AdaptiveLayer1Config,
    CameraCalibrationProfile,
    FireCCTV4LayerPipeline,
)
from dsnt_uncertainty import DSNTUncertaintyEstimator  # noqa: E402
from temporal_layer4 import Layer4Config  # noqa: E402

YOLO_M3_768 = ROOT / "experiments" / "cv_book_2d" / "output" / "mixed_int8_models" / "v6_soup_a50_M3_StemAndHeadFP32.onnx"
YOLO_M3_384 = ROOT / "experiments" / "cv_book_2d" / "output" / "mixed_int8_models" / "v6_soup_a50_384_M3_StemAndHeadFP32.onnx"
STAGE2_MICRO = LOCALIZER_DIR / "weights" / "stage2_roi_verifier_micro_v2.onnx"
DSNT_V8B = LOCALIZER_DIR / "weights" / "v8_dsnt_pw_compact.onnx"
LIFTING_COMPACT = LOCALIZER_DIR / "weights" / "cctv_lifting_head_ctx_hetero_compact.npz"
CONFORMAL_V2 = LOCALIZER_DIR / "weights" / "mondrian_conformal_3d_v2.json"

FIRESENSE_SUBSET = [
    ("pos", "posVideo1.868.avi", True),
    ("pos", "posVideo4.873.avi", True),
    ("pos", "posVideo8.877.avi", True),
    ("neg", "negsVideo1.858.avi", False),
    ("neg", "negsVideo2.859.avi", False),
    ("neg", "negsVideo3.860.avi", False),
]


def _ensure_phong1_suite(preset: str, out_json: Path) -> Dict[str, Any]:
    if out_json.exists():
        return json.loads(out_json.read_text(encoding="utf-8"))
    cmd = [
        sys.executable,
        str(ROOT / "tools" / "eval_real_room_suite.py"),
        "--manifest", str(OUT_DIR / "phong1_manifest.json"),
        "--out", str(out_json),
        "--preset", preset,
        "--prior-backend", "dav2_rel,moge2_vitl",
    ]
    print(f"[RUN] {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, check=True)
    assert res.returncode == 0
    return json.loads(out_json.read_text(encoding="utf-8"))


def run_firesense_subset(preset: str) -> Dict[str, Any]:
    """Run 6-video FIRESENSE edge subset under Q3 or Q4 preset."""
    dsnt = DSNTUncertaintyEstimator(str(DSNT_V8B), refine_blend=1.0, adaptive_scale_gate=True)
    if preset == "q4_edge_dtaci":
        adapt_cfg = AdaptiveLayer1Config.edge_q4()
        l4_cfg = Layer4Config.production_cctv_q4()
    else:
        adapt_cfg = AdaptiveLayer1Config.fast_edge_cpu()
        l4_cfg = Layer4Config()

    per_video: List[Dict[str, Any]] = []
    tiers_tot = {
        "tier0_skip": 0,
        "tier1_fast_only": 0,
        "tier2_highres": 0,
        "tier2_roi_zoom": 0,
        "tier2_track_roi": 0,
        "tier2_warm_roi_zoom": 0,
        "tier25_dsnt": 0,
    }
    f_pos = f_neg = 0
    t_pos = t_neg = 0.0
    pos_alert_fr = neg_alert_fr = 0
    tp = fp = fn = tn = 0

    for sub, fname, is_pos in FIRESENSE_SUBSET:
        vpath = FIRESENSE_DATA / sub / fname
        if not vpath.exists():
            print(f"  [WARN] Missing FIRESENSE video: {vpath}")
            continue
        cap = cv2.VideoCapture(str(vpath))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 320
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 240
        fps_v = cap.get(cv2.CAP_PROP_FPS) or 25.0

        cam = CameraCalibrationProfile.from_fov(max(64, w), max(64, h), hfov_deg=65.0, height_m=2.5, pitch_deg=18.0)
        pipe = FireCCTV4LayerPipeline(
            onnx_path=YOLO_M3_768,
            fast_onnx_path=YOLO_M3_384,
            fast_imgsz=384,
            imgsz=768,
            camera=cam,
            lifting_weights=LIFTING_COMPACT,
            elevation_prior=None,
            foreground_gate=None,
            roi_verifier_path=STAGE2_MICRO,
            dsnt_estimator=dsnt,
            layer4_cfg=l4_cfg,
            adaptive_cfg=adapt_cfg,
            conformal_calibrator_path=CONFORMAL_V2,
        )

        n_fr = 0
        n_alert = 0
        first_alert_s = None
        t0 = time.perf_counter()
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            ts = n_fr / max(fps_v, 1e-6)
            n_fr += 1
            outs = pipe.process_frame(fr)
            if any(o.alert for o in outs):
                n_alert += 1
                if first_alert_s is None:
                    first_alert_s = round(ts, 2)
        dt = time.perf_counter() - t0
        cap.release()

        st = pipe.adaptive_gate.stats if pipe.adaptive_gate is not None else {}
        for tk in tiers_tot:
            tiers_tot[tk] += int(st.get(tk, 0))

        alerted = n_alert >= 1
        if is_pos:
            f_pos += n_fr
            t_pos += dt
            pos_alert_fr += n_alert
            if alerted:
                tp += 1
            else:
                fn += 1
        else:
            f_neg += n_fr
            t_neg += dt
            neg_alert_fr += n_alert
            if alerted:
                fp += 1
            else:
                tn += 1

        rec = {
            "video": f"{sub}/{fname}",
            "is_pos": is_pos,
            "frames": n_fr,
            "alert_frames": n_alert,
            "first_alert_s": first_alert_s,
            "cpu_fps": round(n_fr / max(dt, 1e-6), 2),
            "tier2_highres": int(st.get("tier2_highres", 0)),
            "tier2_track_roi": int(st.get("tier2_track_roi", 0)),
            "tier2_warm_roi_zoom": int(st.get("tier2_warm_roi_zoom", 0)),
        }
        per_video.append(rec)
        print(
            f"  [{preset}] {sub}/{fname:20s} | {n_fr:4d}f | {rec['cpu_fps']:6.2f} FPS "
            f"| alerts={n_alert:4d} | t2_768={rec['tier2_highres']:3d} t2_roi={rec['tier2_track_roi']:3d} warm_roi={rec['tier2_warm_roi_zoom']:3d}",
            flush=True,
        )

    return {
        "preset": preset,
        "n_videos": len(per_video),
        "video_level": {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "recall_pct": round(100.0 * tp / max(1, tp + fn), 1),
            "fpr_pct": round(100.0 * fp / max(1, fp + tn), 1),
        },
        "pos_frames_total": f_pos,
        "pos_alert_frames": pos_alert_fr,
        "pos_frame_recall_pct": round(100.0 * pos_alert_fr / max(1, f_pos), 2),
        "neg_frames_total": f_neg,
        "neg_alert_frames": neg_alert_fr,
        "neg_frame_fpr_pct": round(100.0 * neg_alert_fr / max(1, f_neg), 2),
        "fps_positive": round(f_pos / max(t_pos, 1e-6), 2),
        "fps_negative": round(f_neg / max(t_neg, 1e-6), 2),
        "fps_overall": round((f_pos + f_neg) / max(t_pos + t_neg, 1e-6), 2),
        "tier_breakdown": tiers_tot,
        "per_video": per_video,
    }


def load_verified_progression(
    phong1_q3: Dict[str, Any],
    phong1_q4: Dict[str, Any],
    fs_q3: Dict[str, Any],
    fs_q4: Dict[str, Any],
) -> Dict[str, Any]:
    """Read Q0..Q3 JSONs directly from disk + live Q4 results (zero fabricated numbers)."""
    q0_w58 = json.loads((PHONG1_DIR / "phong1_w5_w8_results.json").read_text(encoding="utf-8"))
    q1_ver = json.loads((PHONG1_DIR / "phong1_phase_q1_verified.json").read_text(encoding="utf-8"))
    q1_bug = json.loads((PHONG1_DIR / "phong1_post_bugfix_idle_kpt.json").read_text(encoding="utf-8"))
    q2_geo = json.loads((ROOT / "experiments" / "q2_geocalib_eval" / "geocalib_zero_target_benchmark.json").read_text(encoding="utf-8"))
    q3_sr = json.loads((ROOT / "experiments" / "q3_conformal_3d_eval" / "q3_sr_ac3d_benchmark.json").read_text(encoding="utf-8"))

    p1_q3 = phong1_q3["scenes"][0]
    p1_q4 = phong1_q4["scenes"][0]

    # Extract Q2 NYUv2 localization rows
    q2_nyu_rows = {r["mode"]: r for r in q2_geo["nyuv2_n30"]["localization_eval"]}
    q3_sun_dav2 = q3_sr["benchmark_1_sunrgbd_loso"]["dav2_rel"]["summary"]
    q3_drift = q3_sr["benchmark_3_online_dtaci"]["synthetic_drift_400f"]

    return {
        "Q0_baseline_pre_q1": {
            "source_files": ["phong1_w5_w8_results.json", "phong1_post_bugfix_idle_kpt.json"],
            "phong1_active_mae_3d_cm": round(q0_w58["real_fire_video_010831"]["l4_kalman_mae_m"] * 100.0, 2),
            "phong1_active_fps_raw768": round(1000.0 / q0_w58["real_fire_video_010831"]["avg_cpu_ms_per_frame"], 2),
            "phong1_idle_fps_pre_bugfix": q1_bug["idle_005907_baseline"]["pipeline_fps"],
            "phong1_idle_fp_pre_bugfix": q1_bug["idle_005907_baseline"]["confirmed_alert_frames"],
        },
        "Q1_steep_hbg_and_post_bugfix": {
            "source_files": ["phong1_phase_q1_verified.json", "phong1_post_bugfix_idle_kpt.json"],
            "phong1_moge2_mae_all_cm": round(q1_bug["fire_010831_post_bugfix"]["moge2_vitl_prefire"]["mae_3d_all_m"] * 100.0, 2),
            "phong1_moge2_mae_steady_cm": round(q1_bug["fire_010831_post_bugfix"]["moge2_vitl_prefire"]["mae_3d_steady_t14_m"] * 100.0, 2),
            "phong1_dav2_mae_all_cm": round(q1_bug["fire_010831_post_bugfix"]["dav2_rel_prefire"]["mae_3d_all_m"] * 100.0, 2),
            "phong1_dav2_mae_steady_cm": round(q1_bug["fire_010831_post_bugfix"]["dav2_rel_prefire"]["mae_3d_steady_t14_m"] * 100.0, 2),
            "phong1_moge2_conf95_steady_pct": q1_bug["fire_010831_post_bugfix"]["moge2_vitl_prefire"]["conf95_steady_t14_pct"],
            "phong1_idle_fps": q1_bug["idle_005907_post_bugfix"]["pipeline_fps"],
            "phong1_idle_fp": q1_bug["idle_005907_post_bugfix"]["confirmed_alert_frames"],
        },
        "Q2_zero_target_geocalib": {
            "source_files": ["geocalib_zero_target_benchmark.json"],
            "nyuv2_pinhole_mode_a_mae_cm": round(q2_nyu_rows["geocalib_pinhole_mode_a"]["mae_3d_all_m"] * 100.0, 2),
            "nyuv2_distorted_mode_a_mae_cm": round(q2_nyu_rows["geocalib_distorted_mode_a"]["mae_3d_all_m"] * 100.0, 2),
            "nyuv2_distorted_mode_b_mae_cm": round(q2_nyu_rows["geocalib_distorted_mode_b"]["mae_3d_all_m"] * 100.0, 2),
            "nyuv2_distorted_mode_b_hcam_mae_cm": round(q2_nyu_rows["geocalib_distorted_mode_b"]["h_cam_mae_m"] * 100.0, 2),
        },
        "Q3_sr_ac3d_and_dtaci_offline": {
            "source_files": ["q3_sr_ac3d_benchmark.json"],
            "sunrgbd_dav2_worst_sensor_v2_pct": q3_sun_dav2["static_v2_synth"]["worst_sensor_cov_pct"],
            "sunrgbd_dav2_worst_sensor_sr_pct": q3_sun_dav2["sr_ac3d_loso"]["worst_sensor_cov_pct"],
            "drift_400f_static_v2_cov_pct": q3_drift["static_v2"]["cov_all_pct"],
            "drift_400f_dtaci_nis_cov_pct": q3_drift["dtaci_nis"]["cov_all_pct"],
            "drift_400f_dtaci_shrinkage_ratio": q3_drift["dtaci_nis"]["steady_shrinkage_ratio"],
            "phong1_live_q3_moge2": p1_q3["fire_eval_by_prior"]["moge2_vitl"],
            "phong1_live_q3_dav2": p1_q3["fire_eval_by_prior"]["dav2_rel"],
            "phong1_live_q3_idle": p1_q3["idle_eval"],
        },
        "Q4_live_edge_roi_zoom_and_dtaci": {
            "source_files": ["phong1_suite_q4.json", "q4_master_benchmark.json"],
            "phong1_live_q4_moge2": p1_q4["fire_eval_by_prior"]["moge2_vitl"],
            "phong1_live_q4_dav2": p1_q4["fire_eval_by_prior"]["dav2_rel"],
            "phong1_live_q4_idle": p1_q4["idle_eval"],
            "firesense_6vid_q3": fs_q3,
            "firesense_6vid_q4": fs_q4,
        },
    }


def make_progression_figure(master: Dict[str, Any], out_png: Path) -> None:
    """Create a clean 3-panel publication figure (q4_edge_progression.png)."""
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=200)

    q3 = master["progression"]["Q3_sr_ac3d_and_dtaci_offline"]
    q4 = master["progression"]["Q4_live_edge_roi_zoom_and_dtaci"]
    q0 = master["progression"]["Q0_baseline_pre_q1"]
    q1 = master["progression"]["Q1_steep_hbg_and_post_bugfix"]

    # --- Panel A: Edge CPU FPS Comparison (Q3 vs Q4) ---
    ax = axes[0]
    cats = ["phong1\nActive (MoGe2)", "phong1\nActive (DAv2)", "phong1\nIdle (1014f)", "FIRESENSE\nPos (3v)", "FIRESENSE\nNeg (3v)"]
    fps_q3 = [
        q3["phong1_live_q3_moge2"]["active_cpu_fps"],
        q3["phong1_live_q3_dav2"]["active_cpu_fps"],
        q3["phong1_live_q3_idle"]["idle_cpu_fps"],
        q4["firesense_6vid_q3"]["fps_positive"],
        q4["firesense_6vid_q3"]["fps_negative"],
    ]
    fps_q4 = [
        q4["phong1_live_q4_moge2"]["active_cpu_fps"],
        q4["phong1_live_q4_dav2"]["active_cpu_fps"],
        q4["phong1_live_q4_idle"]["idle_cpu_fps"],
        q4["firesense_6vid_q4"]["fps_positive"],
        q4["firesense_6vid_q4"]["fps_negative"],
    ]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax.bar(x - w / 2, fps_q3, w, label="Q3 (fast_edge_cpu)", color="#5B8FF9", edgecolor="#2c3e50", linewidth=0.6)
    b2 = ax.bar(x + w / 2, fps_q4, w, label="Q4 (edge_q4 + DtACI)", color="#2ECC71", edgecolor="#1e8449", linewidth=0.6)
    for r1, r2 in zip(b1, b2):
        h1, h2 = r1.get_height(), r2.get_height()
        ax.text(r1.get_x() + r1.get_width() / 2, h1 + 0.35, f"{h1:.1f}", ha="center", va="bottom", fontsize=7.8, color="#2c3e50")
        ratio = h2 / max(h1, 1e-6)
        ax.text(r2.get_x() + r2.get_width() / 2, h2 + 0.35, f"{h2:.1f}\n({ratio:.2f}x)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#145a32")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.3)
    ax.set_ylabel("CPU Throughput (FPS)")
    ax.set_title("A. Edge CPU Speedup (Q3 vs Q4)")
    ax.set_ylim(0, max(max(fps_q3), max(fps_q4)) * 1.28)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)

    # --- Panel B: Q0 -> Q1 -> Q3 -> Q4 Real-Room phong1 3D Accuracy & Idle FP ---
    ax = axes[1]
    stages = ["Q0\n(Raw 768px\nZ=0 IPM)", "Q1\n(Steep H_bg\nMoGe2)", "Q3\n(Suite Q3\nMoGe2)", "Q4\n(edge_q4 +\nLive DtACI)"]
    mae_all = [
        q0["phong1_active_mae_3d_cm"],
        q1["phong1_moge2_mae_all_cm"],
        q3["phong1_live_q3_moge2"]["mae_3d_cm"],
        q4["phong1_live_q4_moge2"]["mae_3d_cm"],
    ]
    mae_st = [
        np.nan,
        q1["phong1_moge2_mae_steady_cm"],
        q3["phong1_live_q3_moge2"]["steady_mae_3d_cm"],
        q4["phong1_live_q4_moge2"]["steady_mae_3d_cm"],
    ]
    x2 = np.arange(len(stages))
    cols = ["#E74C3C", "#F39C12", "#3498DB", "#2ECC71"]
    bars = ax.bar(x2 - 0.16, mae_all, 0.32, color=cols, alpha=0.88, edgecolor="#2c3e50", linewidth=0.6, label="All-frame 3D MAE (cm)")
    st_vals = [0.0 if np.isnan(v) else v for v in mae_st]
    bars_st = ax.bar(x2 + 0.16, st_vals, 0.32, color="#34495E", alpha=0.82, edgecolor="#1b2631", linewidth=0.6, label="Steady-state MAE (t>=14s)")
    for i, r in enumerate(bars):
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.8, f"{mae_all[i]:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    for i, r in enumerate(bars_st):
        if not np.isnan(mae_st[i]):
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.8, f"{mae_st[i]:.1f}", ha="center", va="bottom", fontsize=8.0, color="#2c3e50")
    # Annotate Idle FP & Steady Conf@95%
    annots = [
        f"FP={q0['phong1_idle_fp_pre_bugfix']}",
        f"FP={q1['phong1_idle_fp']}\nC95={q1['phong1_moge2_conf95_steady_pct']:.0f}%",
        f"FP={q3['phong1_live_q3_idle']['idle_fp_count']}\nC95={q3['phong1_live_q3_moge2']['steady_conf95_cov_pct']:.0f}%",
        f"FP={q4['phong1_live_q4_idle']['idle_fp_count']}\nC95={q4['phong1_live_q4_moge2']['steady_conf95_cov_pct']:.0f}%",
    ]
    for i, txt in enumerate(annots):
        y_top = max(mae_all[i], st_vals[i]) + 5.2
        ax.text(x2[i], y_top, txt, ha="center", va="bottom", fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#f8f9fa", edgecolor="#bdc3c7", alpha=0.9))
    ax.set_xticks(x2)
    ax.set_xticklabels(stages, fontsize=8.2)
    ax.set_ylabel("3D Localization Error (cm)")
    ax.set_title("B. phong1 Real-Room Progression (Q0 → Q4)")
    ax.set_ylim(0, max(mae_all) * 1.38)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="upper right", fontsize=8.0)

    # --- Panel C: Tier Allocation Breakdown (phong1 Active + FIRESENSE 6-vid) ---
    ax = axes[2]
    groups = ["phong1 Active\nQ3", "phong1 Active\nQ4", "FIRESENSE 6v\nQ3", "FIRESENSE 6v\nQ4"]
    stats_list = [
        q3["phong1_live_q3_moge2"]["adaptive_gate_stats"],
        q4["phong1_live_q4_moge2"]["adaptive_gate_stats"],
        q4["firesense_6vid_q3"]["tier_breakdown"],
        q4["firesense_6vid_q4"]["tier_breakdown"],
    ]
    tier_defs = [
        ("Tier-0 Skip", ["tier0_skip"], "#BDC3C7"),
        ("Tier-1 384px", ["tier1_fast_only"], "#5DADE2"),
        ("Tier-2 Track/Warm ROI", ["tier2_track_roi", "tier2_warm_roi_zoom", "tier2_roi_zoom"], "#2ECC71"),
        ("Tier-2.5 DSNT Track", ["tier25_dsnt"], "#F5B041"),
        ("Tier-2 Full 768px", ["tier2_highres"], "#E74C3C"),
    ]
    x3 = np.arange(len(groups))
    bottom = np.zeros(len(groups), dtype=np.float64)
    totals = np.array([
        max(1, sum(int(st.get(k, 0)) for _, ks, _ in tier_defs for k in ks))
        for st in stats_list
    ], dtype=np.float64)

    for lbl, keys, col in tier_defs:
        pcts = np.array([
            100.0 * sum(int(st.get(k, 0)) for k in keys) / totals[i]
            for i, st in enumerate(stats_list)
        ])
        ax.bar(x3, pcts, 0.52, bottom=bottom, label=lbl, color=col, edgecolor="white", linewidth=0.5)
        for i, p in enumerate(pcts):
            if p >= 7.0:
                ax.text(x3[i], bottom[i] + p / 2.0, f"{p:.0f}%", ha="center", va="center", fontsize=7.6,
                        color="white" if col in ("#E74C3C", "#2ECC71") else "#1b2631", fontweight="bold")
        bottom += pcts

    # Annotate exact 768px count on top
    for i, st in enumerate(stats_list):
        c768 = int(st.get("tier2_highres", 0))
        ax.text(x3[i], 102.0, f"768px: {c768}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#c0392b")

    ax.set_xticks(x3)
    ax.set_xticklabels(groups, fontsize=8.3)
    ax.set_ylabel("Frame Allocation (%)")
    ax.set_title("C. Layer-1 Tier Allocation (768px Elimination)")
    ax.set_ylim(0, 118)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=7.6)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {out_png}")


def main() -> None:
    t0 = time.perf_counter()
    print("=== PHASE Q4 MASTER BENCHMARK (phong1 + FIRESENSE 6-vid + Q0..Q4 Progression) ===", flush=True)

    phong1_q3 = _ensure_phong1_suite("q3_default", OUT_DIR / "phong1_suite_q3.json")
    phong1_q4 = _ensure_phong1_suite("q4_edge_dtaci", OUT_DIR / "phong1_suite_q4.json")

    print("\n--- Running FIRESENSE 6-Video Edge Subset (Q3 vs Q4) ---", flush=True)
    fs_q3 = run_firesense_subset("q3_default")
    fs_q4 = run_firesense_subset("q4_edge_dtaci")

    progression = load_verified_progression(phong1_q3, phong1_q4, fs_q3, fs_q4)

    master = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "progression": progression,
    }
    out_json = OUT_DIR / "q4_master_benchmark.json"
    out_json.write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved master JSON: {out_json}")

    out_png = OUT_DIR / "q4_edge_progression.png"
    make_progression_figure(master, out_png)


if __name__ == "__main__":
    main()

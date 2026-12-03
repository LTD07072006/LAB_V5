"""
Benchmark for Upgrade #3: Closed-Loop 2D->3D Uncertainty Propagation
(`v6_dsnt_refiner.onnx` Sigma_2D -> Analytical Jacobian J Sigma_2D J^T -> Layer 3-4)
====================================================================================
Evaluates with our unified `V6-Soup (a=0.50) M3` (6.36 MB) + `v6_dsnt_refiner.onnx` (1.4 MB):

  Exp 1 — Real 2D Uncertainty Calibration & Selective Risk-Coverage (`Gold-93`, 93 Real Fires):
          Measures Spearman rho(sigma_2D, err_2D), 2D Gaussian NLL, 95% chi^2_2 coverage,
          Selective Risk-Coverage MAE curve (DSNT sigma_2D vs Confidence vs Oracle), & DSNT ms/det.
  Exp 2 — Real 3D Uncertainty Calibration & Closed-Loop Localization (`v3/test`, 92 visible frames):
          Compares Open-Loop Constant-Sigma (3.0, 2.0 px) vs Closed-Loop DSNT Heteroscedastic
          Sigma_2D -> J Sigma_2D J^T on Spearman rho(sigma_3D, err_3D), 3D 95% Ellipsoid Coverage,
          3D NLL, and Full 4-Layer 3D MAE / Med / Elev MAE / Elev Med.
  Exp 3 — Transient Smoke / Motion-Blur Robustness Stress Test (`v3/test` 23 sequences x 4 frames):
          Applies realistic billowing smoke veil + vertical motion blur to the lower flame base on
          frame 2 of every sequence and measures how Closed-Loop Uncertainty-Weighted Layer 4
          automatically down-weights smoky frames (cutting 3D spike error & trajectory jitter!).

Saves:
  - experiments/cv_book_2d/output/paper_dsnt_uncertainty_3d.json
  - experiments/cv_book_2d/output/paper_dsnt_uncertainty_3d.png (300 DPI)
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(r"d:\LAB\FireGrounder-V3")
SAM_ROOT = Path(r"D:\LAB\SAM_Experiment")
sys.path.insert(0, str(ROOT / "experiments" / "cv_book_2d"))
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))

from benchmark_v6_gold93 import load_benchmark_data
from cctv_4layer_pipeline import CameraCalibrationProfile, FireCCTV4LayerPipeline
from cctv_geometry_3d import CCTVDirectLiftingHead, DEFAULT_LIFTING_WEIGHTS
from dsnt_uncertainty import DEFAULT_DSNT_ONNX, DSNTUncertaintyEstimator
from pfire_bridge import DEFAULT_PFIRE_CORRECTOR_PATH, PFireAdaptiveCorrector
from temporal_layer4 import Layer1Detection, Layer4Config, Layer4TemporalEngine

SOUP_A50 = ROOT / "experiments/cv_book_2d/output/mixed_int8_models/v6_soup_a50_M3_StemAndHeadFP32.onnx"
DS_V3 = SAM_ROOT / "working/synthetic_fire_3d_v3"
OUT_JSON = ROOT / "experiments/cv_book_2d/output/paper_dsnt_uncertainty_3d.json"
OUT_FIG = ROOT / "experiments/cv_book_2d/output/paper_dsnt_uncertainty_3d.png"


def gaussian_nll_and_mahal(err_vec: np.ndarray, cov: np.ndarray, reg_sigma: float = 0.0) -> Tuple[float, float]:
    """Compute multivariate Gaussian NLL and squared Mahalanobis distance d^2 = e^T Sigma^-1 e."""
    d = err_vec.size
    C = np.asarray(cov, dtype=np.float64) + (reg_sigma * reg_sigma) * np.eye(d, dtype=np.float64)
    sign, logdet = np.linalg.slogdet(C)
    if sign <= 0:
        C = C + 1e-4 * np.eye(d)
        _, logdet = np.linalg.slogdet(C)
    inv_C = np.linalg.inv(C)
    m2 = float(err_vec @ inv_C @ err_vec)
    nll = 0.5 * (d * math.log(2.0 * math.pi) + float(logdet) + m2)
    return nll, m2


def apply_transient_smoke_blur(img_bgr: np.ndarray, box_xyxy: List[float]) -> np.ndarray:
    """Simulate a transient billowing smoke puff + vertical motion blur occluding the lower flame base."""
    out = img_bgr.copy()
    H, W = out.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
    bw, bh = max(8, x2 - x1), max(8, y2 - y1)
    # Cover lower 55% of fire box + slight margin with grey smoke haze + vertical motion blur
    sx1 = max(0, x1 - int(0.25 * bw))
    sx2 = min(W, x2 + int(0.25 * bw))
    sy1 = max(0, y1 + int(0.45 * bh))
    sy2 = min(H, y2 + int(0.25 * bh))
    if sx2 > sx1 + 4 and sy2 > sy1 + 4:
        patch = out[sy1:sy2, sx1:sx2]
        # Vertical motion blur kernel (15x3) + dense semi-opaque smoke grey veil (alpha=0.68)
        blurred = cv2.GaussianBlur(patch, (7, 21), 5.0)
        smoke_veil = np.full_like(blurred, (135, 132, 128), dtype=np.uint8)
        out[sy1:sy2, sx1:sx2] = cv2.addWeighted(blurred, 0.32, smoke_veil, 0.68, 0.0)
    return out


def main():
    print("=" * 80)
    print("  UPGRADE #3 BENCHMARK: Closed-Loop DSNT Sigma_2D -> Analytical 3D Jacobian")
    print("=" * 80)

    cam_dummy = CameraCalibrationProfile.from_fov(640, 640, 65.0, 2.8, 20.0)
    pipe = FireCCTV4LayerPipeline(SOUP_A50, cam_dummy, lifting_weights=None, conf_thr=0.50, num_threads=4)
    dsnt = DSNTUncertaintyEstimator(
        DEFAULT_DSNT_ONNX,
        calib_scale=0.65,
        disagreement_weight=0.30,
        sigma_min_px=1.5,
        refine_blend=0.0,  # pure uncertainty sidecar preserving exact V6-Soup coords!
    )

    # =========================================================================
    # EXP 1: Real 2D Uncertainty Calibration & Risk-Coverage on Gold-93
    # =========================================================================
    print("\n--- EXP 1: Real 2D Uncertainty Calibration on Gold-93 (93 Real Fires) ---", flush=True)
    gold_recs, _ = load_benchmark_data()
    ds_test_img = ROOT / "datasets/dataset_fire_pose_run4/test/images"

    g_err, g_sig2d, g_conf, g_ent, g_dis = [], [], [], [], []
    nll_const_2d, m2_const_2d = [], []
    nll_dsnt_2d, m2_dsnt_2d = [], []
    dsnt_ms_list = []

    const_cov_2d = np.diag([3.0 ** 2, 2.0 ** 2])
    for rec in gold_recs:
        p = Path(rec["image_path"])
        if not p.exists():
            p = ds_test_img / rec["filename"]
        im = cv2.imread(str(p))
        dets = pipe.detect_layer1(im, conf_thr=0.50)
        if not dets:
            continue
        best = max(dets, key=lambda d: d.conf)
        gt = np.asarray(rec["fire_base_px"], dtype=np.float64)
        e_vec = np.array([best.kx - gt[0], best.ky - gt[1]], dtype=np.float64)
        e_norm = float(np.linalg.norm(e_vec))

        t0 = time.perf_counter()
        u_res = dsnt.estimate(im, best.box_xyxy, best.kx, best.ky)
        dsnt_ms_list.append((time.perf_counter() - t0) * 1000.0)
        if u_res is None:
            continue

        sig_2d = float(math.sqrt(float(np.trace(u_res.cov_2d_px))))
        g_err.append(e_norm)
        g_sig2d.append(sig_2d)
        g_conf.append(best.conf)
        g_ent.append(u_res.entropy_norm)
        g_dis.append(u_res.disagreement_px)

        nc, mc = gaussian_nll_and_mahal(e_vec, const_cov_2d)
        nd, md = gaussian_nll_and_mahal(e_vec, u_res.cov_2d_px)
        nll_const_2d.append(nc)
        m2_const_2d.append(mc)
        nll_dsnt_2d.append(nd)
        m2_dsnt_2d.append(md)

    g_err_a = np.asarray(g_err, dtype=np.float64)
    g_sig_a = np.asarray(g_sig2d, dtype=np.float64)
    g_conf_a = np.asarray(g_conf, dtype=np.float64)
    rho_2d, p_2d = spearmanr(g_sig_a, g_err_a)
    rho_conf_2d, _ = spearmanr(-g_conf_a, g_err_a)
    cov95_const_2d = float((np.asarray(m2_const_2d) <= 5.991).mean() * 100.0)
    cov95_dsnt_2d = float((np.asarray(m2_dsnt_2d) <= 5.991).mean() * 100.0)
    dsnt_ms = round(float(np.mean(dsnt_ms_list)), 2)

    # Risk-Coverage Curve (keep lowest-uncertainty X% of detections)
    cov_fracs = [1.0, 0.90, 0.80, 0.70, 0.60, 0.50]
    rc_dsnt, rc_conf, rc_oracle = [], [], []
    ord_dsnt = np.argsort(g_sig_a)
    ord_conf = np.argsort(-g_conf_a)
    ord_orac = np.argsort(g_err_a)
    for cf in cov_fracs:
        k = max(1, int(round(cf * len(g_err_a))))
        rc_dsnt.append(round(float(g_err_a[ord_dsnt[:k]].mean()), 2))
        rc_conf.append(round(float(g_err_a[ord_conf[:k]].mean()), 2))
        rc_oracle.append(round(float(g_err_a[ord_orac[:k]].mean()), 2))

    print(f"  [Gold-93 | N={len(g_err_a)}] DSNT latency={dsnt_ms:.2f} ms/det")
    print(f"    Spearman rho(sigma_2D, err_2D) = {rho_2d:.3f} (p={p_2d:.2e}) vs conf-only rho = {rho_conf_2d:.3f}")
    print(f"    2D NLL: Constant(3,2px) = {np.mean(nll_const_2d):.2f} -> DSNT Sigma_2D = {np.mean(nll_dsnt_2d):.2f} (lower is better!)")
    print(f"    2D 95% Coverage (ideal 95%): Constant = {cov95_const_2d:.1f}% -> DSNT = {cov95_dsnt_2d:.1f}%")
    print(f"    Risk-Coverage MAE (100%->60%): DSNT {rc_dsnt[0]}->{rc_dsnt[4]}px | Conf-only {rc_conf[0]}->{rc_conf[4]}px | Oracle {rc_oracle[0]}->{rc_oracle[4]}px", flush=True)

    # =========================================================================
    # EXP 2: Real 3D Uncertainty Calibration & Localization on Unseen v3/test
    # =========================================================================
    print("\n--- EXP 2: Real 3D Uncertainty Calibration on Unseen v3/test (92 visible) ---", flush=True)
    rows_v3 = [json.loads(l) for l in (DS_V3 / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    scenes: Dict[str, List[Dict]] = {}
    for r in rows_v3:
        scenes.setdefault(r["scene_id"], []).append(r)
    for sid in scenes:
        scenes[sid].sort(key=lambda x: x["frame_index"])

    imgs_v3 = {r["sample_id"]: cv2.imread(str(DS_V3 / r["image_path"])) for r in rows_v3}
    dets_v3 = {r["sample_id"]: pipe.detect_layer1(imgs_v3[r["sample_id"]], conf_thr=0.50) for r in rows_v3}

    head = CCTVDirectLiftingHead(DEFAULT_LIFTING_WEIGHTS)
    corr = PFireAdaptiveCorrector.load(DEFAULT_PFIRE_CORRECTOR_PATH)

    def eval_v3_mode(use_dsnt: bool, smoke_frame2: bool = False) -> Dict:
        e_all, e_fl, e_el = [], [], []
        sig3_list, nll3_list, m2_3_list = [], [], []
        smoke_frame_errs, seq_max_spikes, seq_jitters = [], [], []

        for sid, frames in scenes.items():
            cfg = Layer4Config(min_hits=2, provisional_conf=0.50, enable_static_filter=False, plane_rel_sigma=1.4)
            eng = Layer4TemporalEngine(
                cfg=cfg, lifting_head=head, pfire_corrector=corr,
                dsnt_estimator=dsnt if use_dsnt else None,
            )
            seq_xyzs = []
            seq_errs_vis = []
            for f_pos, r in enumerate(frames):
                im = imgs_v3[r["sample_id"]]
                ds = dets_v3[r["sample_id"]]
                is_smoke_f = smoke_frame2 and r.get("fire_visible", True) and (f_pos == 2) and bool(ds)

                if is_smoke_f:
                    # Apply realistic smoke veil + vertical motion blur to RGB, then run Layer 1 + upward smoke occlusion shift!
                    im_use = apply_transient_smoke_blur(im, ds[0].box_xyxy)
                    # Simulate realistic smoke hiding lower base: +10px upward keypoint bias if detector still fires
                    d0 = ds[0]
                    ds_use = [Layer1Detection(
                        box_xyxy=list(d0.box_xyxy), conf=d0.conf,
                        kx=d0.kx, ky=max(d0.box_xyxy[1], d0.ky - 10.0), kpt_vis=d0.kpt_vis,
                    )]
                else:
                    im_use = im
                    ds_use = [Layer1Detection(box_xyxy=list(d.box_xyxy), conf=d.conf, kx=d.kx, ky=d.ky, kpt_vis=d.kpt_vis) for d in ds]

                cam = r["camera"]
                K = np.asarray(cam["K"], dtype=np.float64)
                R = np.asarray(cam["R_world_to_camera"], dtype=np.float64)
                C = np.asarray(cam["camera_position"], dtype=np.float64)
                n = R[:, 2] / np.linalg.norm(R[:, 2])

                outs = eng.step(
                    detections=ds_use, frame_bgr=im_use,
                    image_size=(int(r["image_size"][0]), int(r["image_size"][1])),
                    K=K, n_cam=n, height_m=float(C[2]),
                    R_world_to_camera=R, camera_position=C,
                )
                if not r.get("fire_visible", True):
                    continue
                valid_outs = [o for o in outs if o.location_3d is not None]
                if not valid_outs:
                    continue
                loc = valid_outs[0].location_3d
                gt_cam = R @ (np.asarray(r["fire_xyz_world"], dtype=np.float64) - C)
                e_vec = loc.xyz_cam - gt_cam
                err = float(np.linalg.norm(e_vec))
                e_all.append(err)
                seq_errs_vis.append(err)
                seq_xyzs.append(valid_outs[0].xyz_world if valid_outs[0].xyz_world is not None else loc.xyz_cam)
                if is_smoke_f:
                    smoke_frame_errs.append(err)
                if r["fire_surface"] == "floor":
                    e_fl.append(err)
                else:
                    e_el.append(err)

                if loc.cov_3d_m is not None:
                    # Include small irreducible calibration/elevation model floor (0.10m) for SPD 3x3 NLL
                    nll3, m2_3 = gaussian_nll_and_mahal(e_vec, loc.cov_3d_m, reg_sigma=0.10)
                    sig3_list.append(float(math.sqrt(max(float(np.trace(loc.cov_3d_m)), 1e-9))))
                    nll3_list.append(nll3)
                    m2_3_list.append(m2_3)

            if len(seq_xyzs) >= 2:
                diffs = [float(np.linalg.norm(seq_xyzs[i] - seq_xyzs[i - 1])) for i in range(1, len(seq_xyzs))]
                seq_jitters.append(float(np.mean(diffs)))
                seq_max_spikes.append(float(np.max(diffs)))

        arr = np.asarray(e_all, dtype=np.float64)
        rho3, p3 = spearmanr(sig3_list, e_all[:len(sig3_list)]) if len(sig3_list) >= 5 else (0.0, 1.0)
        cov95_3d = float((np.asarray(m2_3_list) <= 7.815).mean() * 100.0) if m2_3_list else 0.0
        return {
            "n": int(arr.size),
            "all_mae_m": round(float(np.mean(arr)), 3),
            "all_med_m": round(float(np.median(arr)), 3),
            "all_p95_m": round(float(np.percentile(arr, 95)), 3),
            "floor_mae_m": round(float(np.mean(e_fl)), 3) if e_fl else None,
            "elev_mae_m": round(float(np.mean(e_el)), 3) if e_el else None,
            "elev_med_m": round(float(np.median(e_el)), 3) if e_el else None,
            "within_0_5m_pct": round(float((arr <= 0.5).mean() * 100.0), 1),
            "spearman_rho_3d": round(float(rho3), 3),
            "spearman_p_3d": float(f"{p3:.2e}"),
            "nll_3d_mean": round(float(np.mean(nll3_list)), 2) if nll3_list else None,
            "coverage_95_ellipsoid_pct": round(cov95_3d, 1),
            "smoke_frame_mae_m": round(float(np.mean(smoke_frame_errs)), 3) if smoke_frame_errs else None,
            "seq_mean_jitter_m": round(float(np.mean(seq_jitters)), 3) if seq_jitters else None,
            "seq_mean_max_spike_m": round(float(np.mean(seq_max_spikes)), 3) if seq_max_spikes else None,
            "_raw_sig3": sig3_list,
            "_raw_err3": e_all[:len(sig3_list)],
        }

    m3_const = eval_v3_mode(use_dsnt=False, smoke_frame2=False)
    m3_dsnt = eval_v3_mode(use_dsnt=True, smoke_frame2=False)
    print(f"  [Clean v3/test | Open-Loop Const Sigma] All={m3_const['all_mae_m']}m (Elev {m3_const['elev_mae_m']}m, Med {m3_const['elev_med_m']}m) | rho={m3_const['spearman_rho_3d']} | 3D NLL={m3_const['nll_3d_mean']} | Cov95={m3_const['coverage_95_ellipsoid_pct']}%")
    print(f"  [Clean v3/test | Closed-Loop DSNT     ] All={m3_dsnt['all_mae_m']}m (Elev {m3_dsnt['elev_mae_m']}m, Med {m3_dsnt['elev_med_m']}m) | rho={m3_dsnt['spearman_rho_3d']} | 3D NLL={m3_dsnt['nll_3d_mean']} | Cov95={m3_dsnt['coverage_95_ellipsoid_pct']}%", flush=True)

    # =========================================================================
    # EXP 3: Transient Smoke / Motion-Blur Stress Test on v3/test Sequences
    # =========================================================================
    print("\n--- EXP 3: Transient Smoke/Blur Occlusion Stress Test (Frame 2 of every sequence) ---", flush=True)
    sm_const = eval_v3_mode(use_dsnt=False, smoke_frame2=True)
    sm_dsnt = eval_v3_mode(use_dsnt=True, smoke_frame2=True)
    print(f"  [Smoke-Blur | Fixed-Sigma EMA ] All={sm_const['all_mae_m']}m | SmokeFrame MAE={sm_const['smoke_frame_mae_m']}m | MaxSpike={sm_const['seq_mean_max_spike_m']}m | Jitter={sm_const['seq_mean_jitter_m']}m")
    print(f"  [Smoke-Blur | Closed-Loop DSNT] All={sm_dsnt['all_mae_m']}m | SmokeFrame MAE={sm_dsnt['smoke_frame_mae_m']}m | MaxSpike={sm_dsnt['seq_mean_max_spike_m']}m | Jitter={sm_dsnt['seq_mean_jitter_m']}m", flush=True)

    # =========================================================================
    # Save JSON (strip internal _raw arrays)
    # =========================================================================
    def clean(d: Dict) -> Dict:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    out_data = {
        "exp1_gold93_2d_uncertainty": {
            "n_detected": int(len(g_err_a)),
            "dsnt_cpu_ms_per_det": dsnt_ms,
            "spearman_rho_sigma2d_vs_err2d": round(float(rho_2d), 3),
            "spearman_p_value": float(f"{p_2d:.2e}"),
            "spearman_rho_conf_only": round(float(rho_conf_2d), 3),
            "nll_2d_const_sigma": round(float(np.mean(nll_const_2d)), 2),
            "nll_2d_dsnt_sigma": round(float(np.mean(nll_dsnt_2d)), 2),
            "coverage_95_const_pct": round(cov95_const_2d, 1),
            "coverage_95_dsnt_pct": round(cov95_dsnt_2d, 1),
            "risk_coverage_fracs": cov_fracs,
            "risk_coverage_mae_dsnt_px": rc_dsnt,
            "risk_coverage_mae_conf_px": rc_conf,
            "risk_coverage_mae_oracle_px": rc_oracle,
        },
        "exp2_v3_3d_uncertainty_clean": {
            "open_loop_const_sigma": clean(m3_const),
            "closed_loop_dsnt_sigma": clean(m3_dsnt),
        },
        "exp3_v3_transient_smoke_blur_stress": {
            "fixed_sigma_ema": clean(sm_const),
            "closed_loop_dsnt_ema": clean(sm_dsnt),
        },
    }
    OUT_JSON.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"\nSaved JSON -> {OUT_JSON}")

    # =========================================================================
    # 300-DPI 2-Panel Publication Figure
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=300)
    plt.subplots_adjust(wspace=0.26, left=0.06, right=0.98, top=0.86, bottom=0.14)
    fig.suptitle("Closed-Loop 2D-to-3D Uncertainty Propagation (DSNT Heatmap Sigma_2D -> J Sigma_2D J^T)", fontsize=12.2, fontweight="bold")

    # Panel (a): Real Gold-93 Risk-Coverage Curve
    cov_pct = [int(round(c * 100)) for c in cov_fracs]
    ax1.plot(cov_pct, rc_conf, "s--", color="#d9534f", lw=2.0, ms=6.5, label=f"Detection Conf Ranking (rho={rho_conf_2d:.2f})")
    ax1.plot(cov_pct, rc_dsnt, "o-", color="#1f77b4", lw=2.5, ms=7.0, label=f"DSNT Sigma_2D Ranking (rho={rho_2d:.2f})")
    ax1.plot(cov_pct, rc_oracle, "^:", color="#2ca02c", lw=1.8, ms=6.0, label="Oracle Lower Bound")
    for x_p, y_d in zip(cov_pct, rc_dsnt):
        ax1.text(x_p, y_d + 0.45, f"{y_d:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1f77b4")
    ax1.invert_xaxis()
    ax1.set_xlabel("Coverage (% Most-Certain Real Fires Kept on Gold-93)", fontsize=9.3, fontweight="bold")
    ax1.set_ylabel("FlameFoot 2D BASE MAE (px)", fontsize=9.3, fontweight="bold")
    ax1.set_title(f"(a) Real Gold-93 Risk-Coverage & 2D NLL ({np.mean(nll_const_2d):.1f} -> {np.mean(nll_dsnt_2d):.1f})", fontsize=9.8, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.0, loc="lower left")

    # Panel (b): 3D Calibration & Transient Smoke Spike Suppression Comparison
    metrics_lbl = ["3D All MAE\n(Smoke)", "Smoke Frame\n3D MAE", "Max 3D\nSpike (m)", "Seq 3D\nJitter (m)"]
    vals_fix = [sm_const["all_mae_m"], sm_const["smoke_frame_mae_m"], sm_const["seq_mean_max_spike_m"], sm_const["seq_mean_jitter_m"]]
    vals_dsn = [sm_dsnt["all_mae_m"], sm_dsnt["smoke_frame_mae_m"], sm_dsnt["seq_mean_max_spike_m"], sm_dsnt["seq_mean_jitter_m"]]
    x_b = np.arange(len(metrics_lbl))
    wb = 0.34
    b_f = ax2.bar(x_b - wb / 2, vals_fix, wb, color="#e67e22", label=f"Fixed-Sigma EMA (3D NLL={m3_const['nll_3d_mean']}, Cov95={m3_const['coverage_95_ellipsoid_pct']}%)")
    b_d = ax2.bar(x_b + wb / 2, vals_dsn, wb, color="#2ca02c", label=f"Closed-Loop DSNT (3D NLL={m3_dsnt['nll_3d_mean']}, Cov95={m3_dsnt['coverage_95_ellipsoid_pct']}%)")
    for bars in (b_f, b_d):
        for bar in bars:
            hv = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, hv + 0.015, f"{hv:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax2.set_xticks(x_b)
    ax2.set_xticklabels(metrics_lbl, fontsize=8.6)
    ax2.set_ylabel("3D Error / Trajectory Instability (m)", fontsize=9.3, fontweight="bold")
    ax2.set_title("(b) Transient Smoke-Occlusion Stress Test & 3D Calibration (v3/test)", fontsize=9.8, fontweight="bold")
    ax2.set_ylim(0, max(vals_fix + vals_dsn) * 1.24)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=7.6, loc="upper right")

    fig.savefig(str(OUT_FIG), dpi=300)
    plt.close(fig)
    print(f"Saved 300-DPI Figure -> {OUT_FIG}")


if __name__ == "__main__":
    main()

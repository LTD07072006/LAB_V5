from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2

ROOT = Path(r"d:\LAB\FireGrounder-V3")
SAM_ROOT = Path(r"D:\LAB\SAM_Experiment")
SOUP_A50 = ROOT / "experiments/cv_book_2d/output/mixed_int8_models/v6_soup_a50_M3_StemAndHeadFP32.onnx"
DS_V3 = SAM_ROOT / "working/synthetic_fire_3d_v3"
OUT_JSON = ROOT / "experiments/cv_book_2d/output/paper_theory_and_conformal_3d.json"
OUT_FIG = ROOT / "experiments/cv_book_2d/output/paper_theory_and_conformal_3d.png"
OUT_CALIB = ROOT / "models/Depth3D_Localizer/weights/mondrian_conformal_3d_v3val.json"

sys.path.insert(0, str(ROOT / "experiments" / "cv_book_2d"))
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))

from benchmark_v6_gold93 import load_benchmark_data
from benchmark_anisotropic_3d_filter import apply_transient_smoke_blur
from cctv_4layer_pipeline import CameraCalibrationProfile, FireCCTV4LayerPipeline
from cctv_geometry_3d import CCTVDirectLiftingHead, DEFAULT_LIFTING_WEIGHTS
from dsnt_uncertainty import DEFAULT_DSNT_ONNX, DSNTUncertaintyEstimator
from monocular_fire_theory import (
    compute_crlb_3d,
    compute_ray_plane_jacobians,
    run_monte_carlo_theory_validation,
    verify_jacobians_finite_diff,
)
from conformal_3d_ellipsoid import (
    AdaptiveConformal3DController,
    MondrianConformal3DCalibrator,
    SplitConformal2DCalibrator,
    ellipsoid_volume_m3,
    ellipse_area_px2,
    sphere_volume_m3,
    mahalanobis_score,
)
from pfire_bridge import DEFAULT_PFIRE_CORRECTOR_PATH, PFireAdaptiveCorrector
from temporal_layer4 import Layer1Detection, Layer4Config, Layer4TemporalEngine


def finite(x: Any) -> Any:
    if isinstance(x, np.ndarray):
        return [finite(v) for v in x.tolist()]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, dict):
        return {str(k): finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def read_rows(name: str) -> List[Dict[str, Any]]:
    return [
        json.loads(x)
        for x in (DS_V3 / name).read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]


def make_detection(d: Any, ky: float | None = None) -> Layer1Detection:
    return Layer1Detection(
        box_xyxy=list(d.box_xyxy),
        conf=float(d.conf),
        kx=float(d.kx),
        ky=float(d.ky if ky is None else ky),
        kpt_vis=float(d.kpt_vis),
    )


def make_engine(head: Any, corrector: Any, dsnt: Any) -> Layer4TemporalEngine:
    return Layer4TemporalEngine(
        cfg=Layer4Config(
            min_hits=2,
            provisional_conf=0.50,
            enable_static_filter=False,
            plane_rel_sigma=1.4,
            temporal_3d_mode="anisotropic_info",
        ),
        lifting_head=head,
        pfire_corrector=corrector,
        dsnt_estimator=dsnt,
    )


def setup() -> Tuple[Any, Any, Any, Any]:
    camera = CameraCalibrationProfile.from_fov(640, 640, 65.0, 2.8, 20.0)
    pipe = FireCCTV4LayerPipeline(
        SOUP_A50, camera, lifting_weights=None, conf_thr=0.50, num_threads=4
    )
    dsnt = DSNTUncertaintyEstimator(
        DEFAULT_DSNT_ONNX,
        calib_scale=0.65,
        disagreement_weight=0.30,
        sigma_min_px=1.5,
        refine_blend=0.0,
    )
    return (
        pipe,
        CCTVDirectLiftingHead(DEFAULT_LIFTING_WEIGHTS),
        PFireAdaptiveCorrector.load(DEFAULT_PFIRE_CORRECTOR_PATH),
        dsnt,
    )


def collect_split(
    rows: List[Dict[str, Any]],
    pipe: Any,
    head: Any,
    corrector: Any,
    dsnt: Any,
    smoke_frame2: bool = False,
) -> List[Dict[str, Any]]:
    scenes: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        scenes.setdefault(row["scene_id"], []).append(row)
    for scene in scenes.values():
        scene.sort(key=lambda r: r["frame_index"])

    images = {
        r["sample_id"]: cv2.imread(str(DS_V3 / r["image_path"])) for r in rows
    }
    detections = {
        r["sample_id"]: pipe.detect_layer1(images[r["sample_id"]], conf_thr=0.50)
        for r in rows
    }
    records: List[Dict[str, Any]] = []
    for scene in scenes.values():
        engine = make_engine(head, corrector, dsnt)
        for f_pos, row in enumerate(scene):
            if not row.get("fire_visible", True):
                continue
            raw = detections[row["sample_id"]]
            if not raw:
                continue
            image = images[row["sample_id"]]
            dets = [make_detection(d) for d in raw]
            if smoke_frame2 and f_pos == 2:
                first = raw[0]
                image = apply_transient_smoke_blur(image, first.box_xyxy)
                dets = [make_detection(first, max(first.box_xyxy[1], first.ky - 10.0))]
            cam = row["camera"]
            K = np.asarray(cam["K"], float)
            R = np.asarray(cam["R_world_to_camera"], float)
            C = np.asarray(cam["camera_position"], float)
            out = engine.step(
                dets, image, tuple(row["image_size"]), K,
                R[:, 2] / np.linalg.norm(R[:, 2]), float(C[2]), R, C
            )
            valid = [
                x for x in out
                if x.location_3d is not None and x.location_3d.cov_3d_m is not None
            ]
            if not valid:
                continue
            loc = valid[0].location_3d
            gt = R @ (np.asarray(row["fire_xyz_world"], float) - C)
            records.append({
                "err": np.asarray(loc.xyz_cam, float) - gt,
                "cov": np.asarray(loc.cov_3d_m, float),
                "cov_2d": loc.cov_2d_px,
                "group": "floor" if row["fire_surface"] == "floor" else "elevated",
                "gt": gt,
                "row": row,
            })
    return records


def exp_a(K: np.ndarray, records: List[Dict[str, Any]]) -> Dict[str, Any]:
    fd = verify_jacobians_finite_diff(410.0, 440.0, K, 18.0, 2.5, 2.8)
    if not all(float(v) < 1e-5 for v in fd.values()):
        raise AssertionError(f"finite-difference Jacobian check failed: {fd}")
    mc = run_monte_carlo_theory_validation(
        K, height_m=2.8, tilt_deg=18.0, n_trials=4000, seed=42
    )
    empirical, crlb, normals = [], [], []
    for r in records:
        if r["group"] != "floor":
            continue
        cam = r["row"]["camera"]
        kr = np.asarray(cam["K"], float)
        rr = np.asarray(cam["R_world_to_camera"], float)
        cc = np.asarray(cam["camera_position"], float)
        n = rr[:, 2] / np.linalg.norm(rr[:, 2])
        normals.append(n)
        uvw = kr @ r["gt"]
        uv = uvw[:2] / uvw[2]
        cov2 = r["cov_2d"]
        if cov2 is None:
            cov2 = np.diag([1.5 ** 2, 1.5 ** 2])
        analysis = compute_ray_plane_jacobians(
            float(uv[0]), float(uv[1]), kr, n, float(cc[2])
        )
        crlb.append(compute_crlb_3d(analysis, np.asarray(cov2))["crlb_rmse_m"])
        empirical.append(float(np.linalg.norm(r["err"])))
    ermse = float(np.sqrt(np.mean(np.square(empirical)))) if empirical else 0.0
    crmse = float(np.mean(crlb)) if crlb else 0.0
    return {
        "finite_difference": fd,
        "monte_carlo": mc,
        "n_floor": len(empirical),
        "n_floor_normals": normals,
        "floor_empirical_rmse_m": ermse,
        "floor_mean_crlb_rmse_m": crmse,
        "crlb_efficiency_ratio": ermse / max(crmse, 1e-12),
    }


def exp_b(rows: List[Dict[str, Any]], records: List[Dict[str, Any]]) -> Dict[str, Any]:
    overshoot, fr, fs, naive, zvals, angles = [], [], [], [], [], []
    for row in rows:
        if not row.get("fire_visible", True) or row["fire_surface"] == "floor":
            continue
        cam = row["camera"]
        K, R, C = map(lambda x: np.asarray(x, float), (
            cam["K"], cam["R_world_to_camera"], cam["camera_position"]
        ))
        gt = R @ (np.asarray(row["fire_xyz_world"], float) - C)
        uvw = K @ gt
        uv = uvw[:2] / uvw[2]
        n = R[:, 2] / np.linalg.norm(R[:, 2])
        ray = np.linalg.solve(K, [uv[0], uv[1], 1.0])
        d = float(n @ ray)
        floor = -float(C[2]) / d * ray
        true = -(float(C[2]) - float(row["fire_xyz_world"][2])) / d * ray
        theta = math.asin(np.clip(-n @ (ray / np.linalg.norm(ray)), 0, 1))
        ov = float(np.linalg.norm(floor - true))
        overshoot.append(ov)
        fr.append(float(row["fire_xyz_world"][2]) / (float(C[2]) - float(row["fire_xyz_world"][2])) * np.linalg.norm(true))
        fs.append(float(row["fire_xyz_world"][2]) / math.sin(theta))
        naive.append(float(np.linalg.norm(floor - gt)))
        zvals.append(float(row["fire_xyz_world"][2]))
        angles.append(float(np.degrees(theta)))
    elev = [r for r in records if r["group"] == "elevated"]
    model = [float(np.linalg.norm(r["err"])) for r in elev]
    discrepancy = max(
        [max(abs(a - b) for a, b in zip(overshoot, fr)),
         max(abs(a - b) for a, b in zip(overshoot, fs))] or [0.0]
    )
    return {
        "n": len(overshoot),
        "overshoot_formula_max_discrepancy_m": discrepancy,
        "strict_formula_assertion": bool(discrepancy < 1e-9),
        "naive_floor_projection_mae_m": float(np.mean(naive)) if naive else 0.0,
        "naive_floor_projection_median_m": float(np.median(naive)) if naive else 0.0,
        "m3_elevated_mae_m": float(np.mean(model)) if model else 0.0,
        "m3_elevated_median_m": float(np.median(model)) if model else 0.0,
        "empirical_error_reduction_pct": float(100 * (1 - np.mean(model) / max(np.mean(naive), 1e-12))) if model and naive else 0.0,
        "strict_gain_condition": bool(model and naive and np.mean(model) < np.mean(naive)),
        "grazing_angles_deg": angles,
        "naive_errors_m": naive,
        "m3_errors_m": model,
        "true_z_elev_m": zvals,
    }


def evaluate_conformal(cal: Any, records: List[Dict[str, Any]], alpha: float) -> Dict[str, Any]:
    e = np.asarray([r["err"] for r in records])
    c = np.asarray([r["cov"] for r in records])
    g = np.asarray([r["group"] for r in records])
    qa, qi = cal.q_aniso[alpha], cal.q_iso[alpha]
    qp = math.sqrt(float(chi2.ppf(1 - alpha, 3)))
    scores = np.array([mahalanobis_score(x, s, 0.10) for x, s in zip(e, c)])
    param = np.array([ellipsoid_volume_m3(x, qp, 0.10) for x in c])
    glob = np.array([ellipsoid_volume_m3(x, qa, 0.10) for x in c])
    mq = np.array([cal.group_q.get(x, {}).get(alpha, qa) for x in g])
    mon = np.array([ellipsoid_volume_m3(x, q, 0.10) for x, q in zip(c, mq)])
    per = {}
    for group in np.unique(g):
        mask = g == group
        per[group] = {
            "count": int(mask.sum()),
            "coverage_pct": float(np.mean(scores[mask] <= mq[mask]) * 100),
            "mean_volume_m3": float(np.mean(mon[mask])),
            "median_volume_m3": float(np.median(mon[mask])),
        }
    iso = sphere_volume_m3(qi)
    return {
        "target_pct": (1 - alpha) * 100,
        "parametric": {"coverage_pct": float(np.mean(scores <= qp) * 100), "mean_volume_m3": float(param.mean()), "median_volume_m3": float(np.median(param))},
        "conformal_isotropic": {"coverage_pct": float(np.mean(np.linalg.norm(e, axis=1) <= qi) * 100), "mean_volume_m3": iso, "median_volume_m3": iso},
        "global_anisotropic": {"coverage_pct": float(np.mean(scores <= qa) * 100), "mean_volume_m3": float(glob.mean()), "median_volume_m3": float(np.median(glob))},
        "mondrian_anisotropic": {
            "coverage_pct": float(np.mean(scores <= mq) * 100),
            "mean_volume_m3": float(mon.mean()),
            "median_volume_m3": float(np.median(mon)),
            "per_group": per,
        },
    }


def exp_d_aci(val: List[Dict[str, Any]], smoke_test: List[Dict[str, Any]], mondrian: Any) -> Dict[str, Any]:
    out = {}
    for alpha in (0.10, 0.05):
        base = evaluate_conformal(mondrian, smoke_test, alpha)
        e = np.asarray([r["err"] for r in smoke_test])
        c = np.asarray([r["cov"] for r in smoke_test])
        controller = AdaptiveConformal3DController(
            mondrian.sorted_aniso, target_alpha=alpha, gamma=0.05
        )
        qs, ats, covered = [], [], []
        for err, cov in zip(e, c):
            score = mahalanobis_score(err, cov, 0.10)
            step = controller.step(score)
            qs.append(step["q_t"])
            ats.append(step["alpha_t"])
            covered.append(step["covered"])
        vols = np.array([
            ellipsoid_volume_m3(cov, q, 0.10) for cov, q in zip(c, qs)
        ])
        out[str(alpha)] = {
            "parametric": base["parametric"],
            "static_split_conformal_anisotropic": base["global_anisotropic"],
            "static_mondrian_conformal_anisotropic": base["mondrian_anisotropic"],
            "online_aci": {
                "coverage_pct": float(np.mean(covered) * 100),
                "mean_volume_m3": float(np.mean(vols)),
                "median_volume_m3": float(np.median(vols)),
                "final_alpha_t": float(controller.alpha_t),
                "mean_q_t": float(np.mean(qs)),
            },
        }
    return out


def exp_e(pipe: Any, dsnt: Any) -> Dict[str, Any]:
    records, _ = load_benchmark_data()
    base = []
    for rec in records:
        p = Path(rec["image_path"])
        if not p.exists():
            p = ROOT / "datasets/dataset_fire_pose_run4/test/images" / rec["filename"]
        im = cv2.imread(str(p))
        det = pipe.detect_layer1(im, conf_thr=0.50)
        if not det:
            continue
        d = max(det, key=lambda x: x.conf)
        u = dsnt.estimate(im, d.box_xyxy, d.kx, d.ky)
        if u is not None:
            base.append((
                np.array([d.kx, d.ky]) - np.asarray(rec["fire_base_px"], float),
                np.asarray(u.cov_2d_px, float),
            ))
    out = {}
    for alpha in (0.20, 0.10, 0.05):
        vals = []
        for seed in range(42, 92):
            rng = np.random.default_rng(seed)
            idx = rng.permutation(len(base))
            n = len(idx) // 2
            cal = SplitConformal2DCalibrator().fit(
                [base[i][0] for i in idx[:n]],
                [base[i][1] for i in idx[:n]],
                (alpha,),
            )
            test = [base[i] for i in idx[n:]]
            ev = cal.evaluate([x[0] for x in test], [x[1] for x in test], alpha)
            vals.append({
                "parametric_coverage_pct": ev["parametric_coverage_pct"],
                "parametric_mean_area_px2": ev["parametric_mean_area_px2"],
                "iso_coverage_pct": ev["iso_coverage_pct"],
                "iso_area_px2": ev["iso_area_px2"],
                "coverage_pct": ev["coverage_pct"],
                "mean_area_px2": ev["mean_area_px2"],
                "median_area_px2": ev["median_area_px2"],
                "area_reduction_ratio": ev["area_reduction_ratio"],
                "median_area_reduction_ratio": ev["median_area_reduction_ratio"],
            })
        out[str(alpha)] = {
            k: {"mean": float(np.mean([v[k] for v in vals])), "std": float(np.std([v[k] for v in vals], ddof=1))}
            for k in vals[0]
        }
    return out


def make_figure(result: Dict[str, Any]) -> None:
    colors = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7"]
    fig, ax = plt.subplots(2, 2, figsize=(15.0, 10.2), dpi=300, constrained_layout=False)
    fig.subplots_adjust(left=0.07, right=0.94, bottom=0.08, top=0.92, hspace=0.36, wspace=0.32)

    a = ax[0, 0]
    sweep = result["exp_a_theorem_1"]["monte_carlo"]["sweep"]
    x = [z["range_m"] for z in sweep]
    a.plot(x, [z["analytical_rmse_m"] for z in sweep], "o-", color=colors[0], label="Analytical RMSE")
    a.plot(x, [z["monte_carlo_rmse_m"] for z in sweep], "s--", color=colors[1], label="True nonlinear MC RMSE")
    a2 = a.twinx()
    a2.plot(x, [z["anisotropy_exact"] for z in sweep], "-", color=colors[2], label="Exact anisotropy")
    a2.plot(x, [z["anisotropy_asymptotic"] for z in sweep], "--", color=colors[3], label="Asymptotic $1/\\sin\\theta_g$")
    a2.plot(x, [z["mc_anisotropy"] for z in sweep], ":", color=colors[4], label="MC anisotropy ratio")
    a.set_title("(a) Theorem 1: Ray-Plane Amplification & Anisotropy", pad=10)
    a.set_xlabel("Camera range (m)")
    a.set_ylabel("Analytical vs true nonlinear 3D RMSE (m)")
    a2.set_ylabel("Anisotropy ratio")
    lines = a.get_lines() + a2.get_lines()
    a.legend(lines, [q.get_label() for q in lines], loc="upper left", frameon=False, fontsize=8)

    b = ax[0, 1]
    angles = np.linspace(1.5, 22.0, 250)
    for z, ls, col in zip((0.5, 1.0, 1.5, 2.15), ("-", "--", ":", "-."), ("#0072B2", "#E69F00", "#CC79A7", "#56B4E9")):
        b.plot(angles, z / np.sin(np.deg2rad(angles)), ls=ls, color=col, lw=1.4, label=f"$z_{{elev}}={z:g}$ m")
    eb = result["exp_b_theorem_2"]
    b.scatter(eb["grazing_angles_deg"], eb["naive_errors_m"], marker="x", color="#D55E00", s=40, linewidths=1.4, label="Naive floor proj. (v3/test)", zorder=4)
    m = eb["m3_errors_m"]
    if m:
        b.scatter(eb["grazing_angles_deg"][:len(m)], m, facecolors="none", edgecolors="#009E73", marker="o", s=38, linewidths=1.3, label="FireGrounder-4L M3", zorder=5)
    b.set_title("(b) Theorem 2: Elevated Scale Non-Identifiability", pad=10)
    b.set_xlabel("Grazing angle $\\theta_g$ (deg)")
    b.set_ylabel("Overshoot / 3D error (m, log scale)")
    b.set_yscale("log")
    b.set_xlim(1.0, 18.0)
    b.set_ylim(0.008, 130.0)
    b.text(0.03, 0.05, f"v3/test elevated (n={eb['n']})\nNaive MAE: {eb['naive_floor_projection_mae_m']:.2f} m (Med {eb['naive_floor_projection_median_m']:.2f} m)\nM3 MAE: {eb['m3_elevated_mae_m']:.3f} m (-{eb['empirical_error_reduction_pct']:.1f}%)", transform=b.transAxes, ha="left", va="bottom", fontsize=7.6, bbox=dict(fc="white", ec="#999999", alpha=0.92))
    b.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, edgecolor="#cccccc", fontsize=7.0)

    c = ax[1, 0]
    levels = [80, 90, 95]
    alpha_keys = ["0.2", "0.1", "0.05"]
    names = ["parametric", "conformal_isotropic", "global_anisotropic", "mondrian_anisotropic"]
    labels = ["Parametric $\\chi^2_3$", "Conformal isotropic ball", "Global conformal anisotropic", "Mondrian conformal anisotropic"]
    xx = np.arange(3)
    w = 0.19
    for i, (name, label) in enumerate(zip(names, labels)):
        vals = [result["exp_c_theorem_3"]["levels"][ak][name]["coverage_pct"] for ak in alpha_keys]
        bars = c.bar(xx + (i - 1.5) * w, vals, w, color=colors[i], label=label)
        for bar, val in zip(bars, vals):
            c.text(bar.get_x() + bar.get_width() / 2.0, val + 1.2, f"{val:.0f}", ha="center", va="bottom", fontsize=6.5)
    for q in levels:
        c.axhline(q, color="#555555", ls="--", lw=0.7)
    red_mon = result["exp_c_theorem_3"]["levels"]["0.05"]["mondrian_anisotropic"]["median_volume_m3"]
    red_glob = result["exp_c_theorem_3"]["levels"]["0.05"]["global_anisotropic"]["median_volume_m3"]
    iso = result["exp_c_theorem_3"]["levels"]["0.05"]["conformal_isotropic"]["median_volume_m3"]
    c.text(0.98, 0.05, f"95% median vol vs Iso ({iso:.2f} m³)\nGlobal Aniso: {red_glob:.3f} m³ ({iso/max(red_glob,1e-12):.1f}× smaller)\nMondrian: {red_mon:.3f} m³ ({iso/max(red_mon,1e-12):.1f}× smaller)", transform=c.transAxes, ha="right", va="bottom", fontsize=7.4, bbox=dict(fc="white", ec="#999999", alpha=0.92))
    c.set_title("(c) Theorem 3: Zero-Leakage 3D Conformal (v3/val → v3/test)", pad=10)
    c.set_xticks(xx, ["80%", "90%", "95%"])
    c.set_ylabel("Coverage (%)")
    c.set_ylim(0, 128)
    c.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.9, edgecolor="#cccccc", fontsize=7.2)

    d = ax[1, 1]
    ge = result["exp_e_gold93"]
    names2 = ["parametric_coverage_pct", "iso_coverage_pct", "coverage_pct"]
    labels2 = ["Parametric $\\chi^2_2$", "Conformal isotropic disk", "Conformal anisotropic DSNT"]
    w2 = 0.24
    for i, (key, label) in enumerate(zip(names2, labels2)):
        means = [ge[ak][key]["mean"] for ak in alpha_keys]
        stds = [ge[ak][key]["std"] for ak in alpha_keys]
        d.bar(xx + (i - 1) * w2, means, w2, yerr=stds, capsize=2, color=colors[i], label=label)
        for j, value in enumerate(means):
            d.text(xx[j] + (i - 1) * w2, value + stds[j] + 1.5, f"{value:.1f}", ha="center", fontsize=6.8)
    for q in levels:
        d.axhline(q, color="#555555", ls="--", lw=0.7)
    ratio = ge["0.05"]["median_area_reduction_ratio"]["mean"]
    d.text(0.98, 0.05, f"95% median area reduction\nIso Disk → DSNT Ellipse: {ratio:.2f}× smaller", transform=d.transAxes, ha="right", va="bottom", fontsize=7.6, bbox=dict(fc="white", ec="#999999", alpha=0.92))
    d.set_title("(d) Real Gold-93: 2D Split-Conformal (50 Splits)", pad=10)
    d.set_xticks(xx, ["80%", "90%", "95%"])
    d.set_ylabel("Coverage (%)")
    d.set_ylim(0, 128)
    d.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", framealpha=0.9, edgecolor="#cccccc", fontsize=6.8)

    for axis in ax.flat:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.grid(axis="y", ls="--", alpha=0.22)
        axis.tick_params(labelsize=8)
    a2.spines["top"].set_visible(False)
    a2.spines["right"].set_visible(True)
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_CALIB.parent.mkdir(parents=True, exist_ok=True)
    if "--plot-only" in sys.argv and OUT_JSON.exists():
        result = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        make_figure(result)
        print(f"Regenerated figure from existing JSON: {OUT_FIG}")
        return
    pipe, head, corrector, dsnt = setup()
    K_ref = np.array([[600., 0., 320.], [0., 600., 320.], [0., 0., 1.]])
    val = collect_split(read_rows("val.jsonl"), pipe, head, corrector, dsnt)
    test_rows = read_rows("test.jsonl")
    test = collect_split(test_rows, pipe, head, corrector, dsnt)
    smoke_test = collect_split(test_rows, pipe, head, corrector, dsnt, smoke_frame2=True)

    errors = np.asarray([r["err"] for r in val])
    covs = np.asarray([r["cov"] for r in val])
    groups = [r["group"] for r in val]
    mondrian = MondrianConformal3DCalibrator(reg_sigma_m=0.10, min_group_size=8).fit(errors, covs, groups)
    mondrian.save_json(OUT_CALIB)
    exp_c = {str(a): evaluate_conformal(mondrian, test, a) for a in (0.20, 0.10, 0.05)}
    t0 = time.perf_counter()
    for _ in range(2000):
        mahalanobis_score(test[0]["err"], test[0]["cov"], 0.10)
    latency = (time.perf_counter() - t0) * 1e6 / 2000

    result = {
        "exp_a_theorem_1": exp_a(K_ref, test),
        "exp_b_theorem_2": exp_b(test_rows, test),
        "exp_c_theorem_3": {"n_calibration": len(val), "n_test": len(test), "levels": exp_c, "query_latency_us_per_step": latency},
        "exp_d_aci": exp_d_aci(val, smoke_test, mondrian),
        "exp_e_gold93": exp_e(pipe, dsnt),
    }
    OUT_JSON.write_text(json.dumps(finite(result), indent=2), encoding="utf-8")
    make_figure(result)

    print("Experiment summary")
    print(f"Exp A: floor N={result['exp_a_theorem_1']['n_floor']}  "
          f"RMSE={result['exp_a_theorem_1']['floor_empirical_rmse_m']:.4f} m  "
          f"CRLB={result['exp_a_theorem_1']['floor_mean_crlb_rmse_m']:.4f} m")
    for alpha, item in result["exp_c_theorem_3"]["levels"].items():
        print(f"Exp C target={(1-float(alpha))*100:.0f}%: "
              f"param={item['parametric']['coverage_pct']:.1f}%  "
              f"mondrian={item['mondrian_anisotropic']['coverage_pct']:.1f}%")
    for alpha, item in result["exp_d_aci"].items():
        print(f"Exp D alpha={alpha}: ACI coverage={item['online_aci']['coverage_pct']:.1f}%  "
              f"volume={item['online_aci']['mean_volume_m3']:.4f} m^3")
    for alpha, item in result["exp_e_gold93"].items():
        print(f"Exp E target={(1-float(alpha))*100:.0f}%: "
              f"ellipse coverage={item['coverage_pct']['mean']:.1f}% ± {item['coverage_pct']['std']:.1f}%")
    print(f"Saved JSON: {OUT_JSON}")
    print(f"Saved figure: {OUT_FIG}")
    print(f"Saved calibration: {OUT_CALIB}")


if __name__ == "__main__":
    main()

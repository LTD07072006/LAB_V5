"""
Priority-1 Live Benchmark: MoGe-2 ScaleShift3D + R_nrm vs 1-DOF scale1
======================================================================
Evaluates the EXACT paired v3/test (N=91) and XR-6 (N=231) sets with the live v2 stack
(`v8_dsnt_pw_compact.onnx`, `cctv_lifting_head_ctx_hetero_compact.npz`,
`mondrian_conformal_3d_v2.json`, single-frame, `use_temporal_filter=False`):

  v3/test : NoPrior | DAv2 | DepthART | MoGe-2 (1-DOF scale1) | MoGe-2 (ScaleShift3D + R_nrm) | S1
  XR-6    : NoPrior | DepthART | MoGe-2 (1-DOF scale1) | MoGe-2 (ScaleShift3D + R_nrm)

For every MoGe-2 config logs:
  - clean_far%, mean floor_inlier_ratio, mean floor_rel_mae, mean plane instances
  - raw |H_bg - z_gt| MAE (All / Floor / Elevated) & |Z_bg - Z_gt| MAE (All / Floor / Elevated)
  - end-to-end 3D All / Floor / Elevated MAE, P95, cls_acc, floor-FP, elev-miss, 3D NLL,
    cov95, Conformal Conf@0.05 + volume, and idle-CPU `query + joint MoP` latency (us).

Uses ALREADY-CACHED `.cache_moge2_v3_scenes.npz` and `.cache_moge2_ml_scenes.npz`.
Zero fabrication: every number is computed live.

Saves:
  - experiments/cv_book_2d/output/paper_p1_moge2_hbg.json
  - experiments/cv_book_2d/output/paper_p1_moge2_hbg.png (300 DPI, 3-panel)
"""

from __future__ import annotations

import gc
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DEPTH3D_DIR = ROOT / "models" / "Depth3D_Localizer"
for _p in (str(ROOT), str(DEPTH3D_DIR), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmark_priority2_hetero_mop import (  # noqa: E402
    CACHE_DAV2_V3,
    CACHE_DEPTHART_ML,
    CACHE_DEPTHART_V3,
    build_cached_depth_priors,
    build_v3_s1_priors,
    get_scene_reps,
)
from benchmark_priority3_roi_dsnt import load_v3_detected, load_xr6_detected  # noqa: E402
from benchmark_v2_4l import (  # noqa: E402
    CONFORMAL_V2_PATH,
    refine_xy_dsnt,
    summarize_records,
)
from cctv_geometry_3d import (  # noqa: E402
    CCTVDirectLiftingHead,
    CCTVGroundPlaneLocalizer,
    DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS,
)
from conformal_3d_ellipsoid import (  # noqa: E402
    MondrianConformal3DCalibrator,
    classify_conformal_stratum,
)
from dsnt_uncertainty import DEFAULT_DSNT_PW_ONNX, DSNTUncertaintyEstimator  # noqa: E402
from extract_moge2_priors import OUT_ML_NPZ, OUT_V3_NPZ  # noqa: E402
from static_elevation_prior import StaticRoomElevationPrior  # noqa: E402

OUT_JSON = HERE / "output" / "paper_p1_moge2_hbg.json"
OUT_PNG = HERE / "output" / "paper_p1_moge2_hbg.png"


def _r(obj: Any, nd: int = 4) -> Any:
    if isinstance(obj, dict):
        return {str(k): _r(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_r(v, nd) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else round(v, nd)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


# ---------------------------------------------------------------------------
# Prior construction
# ---------------------------------------------------------------------------

def build_moge2_priors(
    npz_path: Path,
    scene_reps: Dict[str, Dict[str, Any]],
    *,
    align_mode: str = "scaleshift3d",
    backend_name: str = "MoGe2-ViTS-Normal",
) -> Tuple[Dict[str, StaticRoomElevationPrior], Dict[str, Any]]:
    """Build MoGe-2 StaticRoomElevationPrior dict for a specific align_mode (streaming, low RAM)."""
    priors: Dict[str, StaticRoomElevationPrior] = {}
    scales, inls, rel_maes, n_inst, build_ms, modes = [], [], [], [], [], []
    n_clean = 0
    sids = sorted(scene_reps.keys())
    with np.load(str(npz_path)) as z:
        files = set(z.files)
        for idx, sid in enumerate(sids, 1):
            if f"{sid}__pts" not in files:
                continue
            r = scene_reps[sid]
            pts = z[f"{sid}__pts"].astype(np.float32)
            nrm = z[f"{sid}__nrm"].astype(np.float32) / 127.0
            msk = z[f"{sid}__msk"].astype(bool)
            t0 = time.perf_counter()
            p = StaticRoomElevationPrior.from_point_map_and_normals(
                pts,
                nrm,
                r["K"],
                r["height_m"],
                r["n_cam"],
                valid_mask=msk,
                backend_name=backend_name,
                align_mode=align_mode,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            build_ms.append(dt_ms)
            del pts, nrm, msk
            priors[sid] = p
            scales.append(float(p.fit_scale_a))
            inls.append(float(p.floor_inlier_ratio))
            rel_maes.append(float(p.floor_rel_mae))
            n_inst.append(len(p.plane_instances))
            modes.append(str(p.alignment_mode))
            if p.has_clean_far_floor_alignment:
                n_clean += 1
            if idx == 1 or idx % 25 == 0 or idx == len(sids):
                print(
                    f"    [build {backend_name} {align_mode}] {idx}/{len(sids)} "
                    f"(avg {np.mean(build_ms):.1f}ms/scene, clean_far={n_clean}/{len(priors)})",
                    flush=True,
                )
    n_sc = len(priors)
    stats = {
        "align_mode": align_mode,
        "alignment_modes_seen": sorted(set(modes)),
        "n_scenes": n_sc,
        "n_clean_far": n_clean,
        "clean_far_pct": float(100.0 * n_clean / n_sc) if n_sc else None,
        "mean_scale": float(np.mean(scales)) if scales else None,
        "mean_floor_inlier_ratio": float(np.mean(inls)) if inls else None,
        "mean_floor_rel_mae": float(np.mean(rel_maes)) if rel_maes else None,
        "mean_plane_instances": float(np.mean(n_inst)) if n_inst else None,
        "build_ms_per_scene": float(np.mean(build_ms)) if build_ms else None,
    }
    return priors, stats


# ---------------------------------------------------------------------------
# Raw H_bg / Z_bg GT audit
# ---------------------------------------------------------------------------

def _err_summary(vals: Sequence[float]) -> Optional[Dict[str, float]]:
    if not vals:
        return None
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(a.size),
        "mae_m": float(np.mean(a)),
        "med_m": float(np.median(a)),
        "p95_m": float(np.percentile(a, 95)),
    }


def eval_raw_maps_at_gt(
    items: Sequence[Dict[str, Any]],
    priors: Optional[Dict[str, StaticRoomElevationPrior]],
) -> Optional[Dict[str, Any]]:
    """Evaluate raw |H_bg - z_gt| and |Z_bg - Z_gt| at GT pixels (All / Floor / Elevated)."""
    if priors is None:
        return None
    buckets: Dict[str, Dict[str, List[float]]] = {
        "hbg_raw": {"all": [], "floor": [], "elevated": []},
        "zbg_raw": {"all": [], "floor": [], "elevated": []},
        "hbg_horiz5x5": {"all": [], "floor": [], "elevated": []},
        "zbg_horiz5x5": {"all": [], "floor": [], "elevated": []},
    }
    for it in items:
        p = priors.get(it["scene_id"])
        if p is None:
            continue
        hb = p.elevation_map_m
        zb = p.depth_map_m
        hc = p.horiz_cos_map
        H, W = hb.shape
        u = int(np.clip(round(float(it["gt_px"][0])), 0, W - 1))
        v = int(np.clip(round(float(it["gt_px"][1])), 0, H - 1))
        z_elev_gt = float(it["z_elev_gt_m"])
        z_cam_gt = float(it["gt_cam"][2])
        grp = "elevated" if it["surface_group"] == "elevated" else "floor"

        eh_raw = abs(float(hb[v, u]) - z_elev_gt)
        ez_raw = abs(float(zb[v, u]) - z_cam_gt)
        buckets["hbg_raw"]["all"].append(eh_raw)
        buckets["hbg_raw"][grp].append(eh_raw)
        buckets["zbg_raw"]["all"].append(ez_raw)
        buckets["zbg_raw"][grp].append(ez_raw)

        ph = hb[max(0, v - 2):min(H, v + 3), max(0, u - 2):min(W, u + 3)]
        pz = zb[max(0, v - 2):min(H, v + 3), max(0, u - 2):min(W, u + 3)]
        if hc is not None:
            pc = hc[max(0, v - 2):min(H, v + 3), max(0, u - 2):min(W, u + 3)]
            hm = pc >= 0.88
            h_med = float(np.median(ph[hm])) if hm.any() else float(np.median(ph))
            z_med = float(np.median(pz[hm])) if hm.any() else float(np.median(pz))
        else:
            h_med = float(np.median(ph))
            z_med = float(np.median(pz))
        eh_h = abs(h_med - z_elev_gt)
        ez_h = abs(z_med - z_cam_gt)
        buckets["hbg_horiz5x5"]["all"].append(eh_h)
        buckets["hbg_horiz5x5"][grp].append(eh_h)
        buckets["zbg_horiz5x5"]["all"].append(ez_h)
        buckets["zbg_horiz5x5"][grp].append(ez_h)

    return {
        k: {g: _err_summary(v) for g, v in gs.items()}
        for k, gs in buckets.items()
    }


# ---------------------------------------------------------------------------
# Paired evaluation
# ---------------------------------------------------------------------------

def precompute_dsnt(
    items: Sequence[Dict[str, Any]],
    imgs: Dict[str, np.ndarray],
    dsnt: DSNTUncertaintyEstimator,
) -> Dict[str, Tuple[float, float, Optional[np.ndarray]]]:
    out: Dict[str, Tuple[float, float, Optional[np.ndarray]]] = {}
    for it in items:
        out[it["sample_id"]] = refine_xy_dsnt(
            dsnt, imgs[it["sample_id"]], it["box_xyxy"], it["kx"], it["ky"], blend=1.0
        )
    return out


def eval_config(
    items: Sequence[Dict[str, Any]],
    imgs: Dict[str, np.ndarray],
    dsnt_cache: Dict[str, Tuple[float, float, Optional[np.ndarray]]],
    priors: Optional[Dict[str, StaticRoomElevationPrior]],
    head: CCTVDirectLiftingHead,
    cal: MondrianConformal3DCalibrator,
) -> Dict[str, Any]:
    recs: List[Dict[str, Any]] = []
    n_skipped = 0
    for it in items:
        kx_r, ky_r, cov2 = dsnt_cache[it["sample_id"]]
        prior = priors.get(it["scene_id"]) if priors is not None else None
        loc = CCTVGroundPlaneLocalizer(
            K=it["K"],
            height_m=it["height_m"],
            n_cam=it["n_cam"],
            lifting_head=head,
            elevation_prior=prior,
            use_plane_mixture=True,
            use_heteroscedastic_fusion=True,
            use_joint_surface_mop=True,
            use_fullstack_cov=True,
        )
        res = loc.localize(
            kx_r, ky_r, box_xyxy=it["box_xyxy"], image_size=(it["W"], it["H"]),
            frame_bgr=imgs[it["sample_id"]], cov_2d_px=cov2, use_temporal_filter=False,
        )
        if res is None or res.cov_3d_m is None:
            n_skipped += 1
            continue
        xyz = np.asarray(res.xyz_cam, dtype=np.float64)
        gt = np.asarray(it["gt_cam"], dtype=np.float64)
        pred_stratum = classify_conformal_stratum(
            source=str(getattr(res, "source", "")),
            z_elev_m=float(res.z_elev_m),
            prior_confidence=getattr(res, "prior_confidence", None),
            elev_prob=float(res.elev_prob),
        )
        recs.append({
            "group": it["surface_group"],
            "pred_stratum": pred_stratum,
            "xyz": xyz,
            "gt": gt,
            "err": xyz - gt,
            "cov": np.asarray(res.cov_3d_m, dtype=np.float64),
            "z_elev_m": float(res.z_elev_m),
            "elev_prob": float(res.elev_prob),
            "scene_id": it["scene_id"],
            "sample_id": it["sample_id"],
        })
    summ = summarize_records(recs, cal=cal)
    n_floor = sum(1 for r in recs if r["group"] == "floor")
    n_elev = sum(1 for r in recs if r["group"] == "elevated")
    fp_ids = sorted(r["sample_id"] for r in recs if r["group"] == "floor" and r["z_elev_m"] > 0.05)
    fn_ids = sorted(r["sample_id"] for r in recs if r["group"] == "elevated" and r["z_elev_m"] <= 0.05)
    summ["floor_fp"] = {"count": len(fp_ids), "of": n_floor, "sample_ids": fp_ids}
    summ["elev_miss"] = {"count": len(fn_ids), "of": n_elev, "sample_ids": fn_ids}
    summ["n_skipped"] = n_skipped
    summ["_recs"] = recs  # stripped before JSON
    return summ


def measure_query_mop_latency(
    items: Sequence[Dict[str, Any]],
    dsnt_cache: Dict[str, Tuple[float, float, Optional[np.ndarray]]],
    priors: Optional[Dict[str, StaticRoomElevationPrior]],
    max_items: int = 91,
    repeats: int = 5,
) -> Optional[Dict[str, float]]:
    """Mean per-call `prior.query(...)` + `infer_joint_surface_posterior(...)` latency in microseconds."""
    if priors is None:
        return None
    sample = [it for it in items if it["scene_id"] in priors][:max_items]
    if not sample:
        return None
    try:
        accepts_cov = "cov_2d_px" in inspect.signature(StaticRoomElevationPrior.query).parameters
    except Exception:
        accepts_cov = False

    def _run(do_mop: bool) -> float:
        best = 1e18
        for _ in range(repeats):
            t0 = time.perf_counter()
            for it in sample:
                p = priors[it["scene_id"]]
                kx, ky, cov2 = dsnt_cache[it["sample_id"]]
                q = p.query(kx, ky, cov_2d_px=cov2) if accepts_cov else p.query(kx, ky)
                if do_mop:
                    p.infer_joint_surface_posterior(0.65, 0.88, 0.12, prior_q=q)
            best = min(best, (time.perf_counter() - t0) * 1e6 / len(sample))
        return best

    for it in sample[:20]:  # warm-up
        p = priors[it["scene_id"]]
        kx, ky, cov2 = dsnt_cache[it["sample_id"]]
        q = p.query(kx, ky, cov_2d_px=cov2) if accepts_cov else p.query(kx, ky)
        p.infer_joint_surface_posterior(0.65, 0.88, 0.12, prior_q=q)
    q_us = _run(False)
    qm_us = _run(True)
    return {"query_us": float(q_us), "query_plus_joint_mop_us": float(qm_us), "n_calls": int(len(sample))}


def strip_internal(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def _fmt_opt(val: Optional[float], fmt: str = ".4f") -> str:
    return "n/a" if val is None else format(val, fmt)


def print_row(tag: str, s: Dict[str, Any], lat: Optional[Dict[str, float]]) -> None:
    a, f, e = s["all"], s["floor"], s["elevated"]
    lat_s = f" lat={lat['query_plus_joint_mop_us']:.1f}us" if lat else ""
    print(
        f"  {tag:32s}: All={a['mae_m']:.4f}m (Fl={f['mae_m']:.4f}, El={e['mae_m']:.4f}) P95={a['p95_m']:.4f} "
        f"cls={a['cls_acc_pct']:.1f}% FP={s['floor_fp']['count']}/{s['floor_fp']['of']} "
        f"FN={s['elev_miss']['count']}/{s['elev_miss']['of']} "
        f"NLL={a['nll_3d']:.3f} cov95={a['cov95_pct']:.1f}% Conf@.05={a['conf_cov_005_pct']:.1f}% "
        f"vol={a['conf_mean_vol_m3']:.4f}{lat_s}",
        flush=True,
    )
    ps = s.get("prior_stats")
    ra = s.get("raw_gt_audit")
    if ps is not None:
        print(
            f"     prior: clean_far={_fmt_opt(ps.get('clean_far_pct'), '.1f')}% ({ps.get('n_clean_far')}/{ps.get('n_scenes')}) "
            f"inl={_fmt_opt(ps.get('mean_floor_inlier_ratio'), '.4f')} rel_mae={_fmt_opt(ps.get('mean_floor_rel_mae'), '.4f')} "
            f"scale={_fmt_opt(ps.get('mean_scale'), '.4f')} inst={_fmt_opt(ps.get('mean_plane_instances'), '.1f')} "
            f"build={_fmt_opt(ps.get('build_ms_per_scene'), '.1f')}ms",
            flush=True,
        )
    if ra is not None:
        hr = ra["hbg_raw"]
        zr = ra["zbg_raw"]
        hh = ra["hbg_horiz5x5"]
        zh = ra["zbg_horiz5x5"]
        print(
            f"     raw |H_bg-z_gt|: All={hr['all']['mae_m']:.4f} Fl={hr['floor']['mae_m']:.4f} El={hr['elevated']['mae_m']:.4f} | "
            f"h5x5: All={hh['all']['mae_m']:.4f} Fl={hh['floor']['mae_m']:.4f} El={hh['elevated']['mae_m']:.4f}",
            flush=True,
        )
        print(
            f"     raw |Z_bg-Z_gt|: All={zr['all']['mae_m']:.4f} Fl={zr['floor']['mae_m']:.4f} El={zr['elevated']['mae_m']:.4f} | "
            f"h5x5: All={zh['all']['mae_m']:.4f} Fl={zh['floor']['mae_m']:.4f} El={zh['elevated']['mae_m']:.4f}",
            flush=True,
        )


def run_domain(
    name: str,
    items: Sequence[Dict[str, Any]],
    imgs: Dict[str, np.ndarray],
    config_builders: Sequence[Tuple[str, Any]],
    head: CCTVDirectLiftingHead,
    dsnt: DSNTUncertaintyEstimator,
    cal: MondrianConformal3DCalibrator,
) -> Dict[str, Any]:
    print(f"\n=== {name} (N={len(items)}) ===", flush=True)
    dsnt_cache = precompute_dsnt(items, imgs, dsnt)
    out: Dict[str, Any] = {}
    for cname, builder in config_builders:
        priors, pstats = builder()
        s = eval_config(items, imgs, dsnt_cache, priors, head, cal)
        lat = measure_query_mop_latency(items, dsnt_cache, priors)
        s["latency"] = lat
        s["prior_stats"] = pstats
        s["raw_gt_audit"] = eval_raw_maps_at_gt(items, priors)
        print_row(cname, s, lat)
        out[cname] = s
        del priors
        gc.collect()
    return out


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def _pretty_label(name: str) -> str:
    return {
        "NoPrior": "NoPrior",
        "DAv2": "DAv2",
        "DepthART": "DepthART",
        "MoGe2_1DOF_scale1": "MoGe-2\n(1-DOF\nscale1)",
        "MoGe2_ScaleShift3D_Rnrm": "MoGe-2\n(ScaleShift3D\n+ R_nrm)",
        "S1_mild_drift": "S1\n(mesh+\ndrift)",
    }.get(name, name.replace("_", "\n"))


def make_figure(res: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.4), gridspec_kw={"width_ratios": [1.18, 0.96, 1.15]})
    colors = ["#1565C0", "#2E7D32", "#E65100"]

    def _bars(ax, block: Dict[str, Any], order: Sequence[str], title: str) -> None:
        names = [n for n in order if n in block]
        x = np.arange(len(names))
        w = 0.25
        # Subtle highlight behind ScaleShift3D + R_nrm column
        if "MoGe2_ScaleShift3D_Rnrm" in names:
            idx_ss = names.index("MoGe2_ScaleShift3D_Rnrm")
            ax.axvspan(idx_ss - 0.45, idx_ss + 0.45, color="#E3F2FD", alpha=0.85, zorder=0)
            ax.axvline(idx_ss - 0.45, color="#1565C0", linestyle=":", linewidth=0.9, alpha=0.65, zorder=1)
            ax.axvline(idx_ss + 0.45, color="#1565C0", linestyle=":", linewidth=0.9, alpha=0.65, zorder=1)
        ymax = 0.0
        for j, grp in enumerate(("all", "floor", "elevated")):
            vals = [block[n][grp]["mae_m"] for n in names]
            ymax = max(ymax, max(vals) if vals else 0.0)
            bars = ax.bar(
                x + (j - 1) * w, vals, w, label=grp.capitalize(), color=colors[j], zorder=3
            )
            for b in bars:
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    b.get_height() + ymax * 0.012,
                    f"{b.get_height():.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.2,
                    rotation=90,
                )
        # Draw 1-DOF -> ScaleShift3D + R_nrm All-MAE jump callout
        if "MoGe2_1DOF_scale1" in names and "MoGe2_ScaleShift3D_Rnrm" in names:
            i1 = names.index("MoGe2_1DOF_scale1")
            i2 = names.index("MoGe2_ScaleShift3D_Rnrm")
            v1 = block["MoGe2_1DOF_scale1"]["all"]["mae_m"]
            v2 = block["MoGe2_ScaleShift3D_Rnrm"]["all"]["mae_m"]
            d = v2 - v1
            y_ann = ymax * 1.19
            ax.annotate(
                "",
                xy=(i2, y_ann * 0.96),
                xytext=(i1, y_ann * 0.96),
                arrowprops=dict(arrowstyle="->", color="#B71C1C" if d > 0 else "#1B5E20", lw=1.4),
                zorder=4,
            )
            ax.text(
                0.5 * (i1 + i2),
                y_ann * 0.99,
                f"ΔAll = {d:+.3f} m",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color="#B71C1C" if d > 0 else "#1B5E20",
            )
        ax.set_ylim(0, ymax * 1.31 if ymax > 0 else 1.0)
        ax.set_xticks(x)
        ax.set_xticklabels([_pretty_label(n) for n in names], fontsize=7.2)
        ax.set_ylabel("3D MAE (m)")
        ax.set_title(title, fontsize=10.2, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
        ax.legend(fontsize=7.4, loc="upper left")

    v3 = res["v3_test"]["configs"]
    xr = res["xr6"]["configs"]
    _bars(axes[0], v3, list(v3.keys()), f"(A) v3/test (N={res['v3_test']['n']}): End-to-End 3D MAE")
    _bars(axes[1], xr, list(xr.keys()), f"(B) XR-6 (N={res['xr6']['n']}): End-to-End 3D MAE")

    # Panel (C): Raw map accuracy & alignment jump (1-DOF scale1 -> ScaleShift3D + R_nrm)
    ax = axes[2]
    cats = [
        ("v3\n|H_bg| Fl", v3, "hbg_raw", "floor"),
        ("v3\n|H_bg| El", v3, "hbg_raw", "elevated"),
        ("v3\n|Z_bg| All", v3, "zbg_raw", "all"),
        ("XR-6\n|H_bg| Fl", xr, "hbg_raw", "floor"),
        ("XR-6\n|H_bg| El", xr, "hbg_raw", "elevated"),
        ("XR-6\n|Z_bg| All", xr, "zbg_raw", "all"),
    ]
    x = np.arange(len(cats))
    w = 0.36
    vals_1d = [blk["MoGe2_1DOF_scale1"]["raw_gt_audit"][mk][grp]["mae_m"] for _, blk, mk, grp in cats]
    vals_ss = [blk["MoGe2_ScaleShift3D_Rnrm"]["raw_gt_audit"][mk][grp]["mae_m"] for _, blk, mk, grp in cats]
    ymax_c = max(max(vals_1d), max(vals_ss), 0.1)
    b1 = ax.bar(x - w / 2, vals_1d, w, color="#90A4AE", edgecolor="#455A64", linewidth=0.6, label="MoGe-2 1-DOF scale1", zorder=3)
    b2 = ax.bar(x + w / 2, vals_ss, w, color="#00897B", edgecolor="#004D40", linewidth=0.6, label="MoGe-2 ScaleShift3D + R_nrm", zorder=3)
    for bars in (b1, b2):
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + ymax_c * 0.015,
                f"{b.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=6.6,
                rotation=90,
            )
    ax.axvline(2.5, color="#546E7A", linestyle="--", linewidth=0.9, alpha=0.6)
    v3_ps1 = v3["MoGe2_1DOF_scale1"]["prior_stats"]
    v3_pss = v3["MoGe2_ScaleShift3D_Rnrm"]["prior_stats"]
    xr_ps1 = xr["MoGe2_1DOF_scale1"]["prior_stats"]
    xr_pss = xr["MoGe2_ScaleShift3D_Rnrm"]["prior_stats"]
    v3_box = (
        f"v3/test clean_far: {v3_ps1['clean_far_pct']:.1f}% → {v3_pss['clean_far_pct']:.1f}%\n"
        f"inlier: {v3_ps1['mean_floor_inlier_ratio']:.2f} → {v3_pss['mean_floor_inlier_ratio']:.2f}"
    )
    xr_box = (
        f"XR-6 clean_far: {xr_ps1['clean_far_pct']:.1f}% → {xr_pss['clean_far_pct']:.1f}%\n"
        f"inlier: {xr_ps1['mean_floor_inlier_ratio']:.2f} → {xr_pss['mean_floor_inlier_ratio']:.2f}"
    )
    ax.text(
        1.0, ymax_c * 1.24, v3_box, ha="center", va="top", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#E0F2F1", edgecolor="#00695C", alpha=0.92),
    )
    ax.text(
        4.0, ymax_c * 1.24, xr_box, ha="center", va="top", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#E0F2F1", edgecolor="#00695C", alpha=0.92),
    )
    ax.set_ylim(0, ymax_c * 1.30)
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cats], fontsize=7.2)
    ax.set_ylabel("Raw Prior Map MAE (m)")
    ax.set_title("(C) Alignment Jump: 1-DOF → ScaleShift3D + R_nrm", fontsize=10.2, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.legend(fontsize=7.3, loc="upper left", bbox_to_anchor=(0.0, 0.80))

    fig.suptitle(
        "Priority-1 Live Benchmark: MoGe-2 (ScaleShift3D + R_nrm + Ray-Consistent Z_bg) vs 1-DOF scale1",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.935])
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)


def main() -> None:
    t_all = time.perf_counter()
    for p in (OUT_V3_NPZ, OUT_ML_NPZ):
        if not p.exists():
            raise FileNotFoundError(f"Missing MoGe-2 cache {p}; run extract_moge2_priors.py first.")
    print("=== Priority-1 MoGe-2 ScaleShift3D + R_nrm Live Benchmark ===", flush=True)
    head = CCTVDirectLiftingHead(DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS)
    dsnt = DSNTUncertaintyEstimator(
        DEFAULT_DSNT_PW_ONNX, calib_scale=0.65, disagreement_weight=0.30, sigma_min_px=1.5, refine_blend=1.0
    )
    cal = MondrianConformal3DCalibrator.load_json(CONFORMAL_V2_PATH)
    print(
        f"[Weights] DSNT={Path(DEFAULT_DSNT_PW_ONNX).name} "
        f"head={Path(str(DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS)).name} "
        f"conformal={CONFORMAL_V2_PATH.name}",
        flush=True,
    )

    v3_vis, v3_items, v3_imgs = load_v3_detected()
    xr_vis, xr_items, xr_imgs = load_xr6_detected()
    print(f"Loaded: v3/test={len(v3_items)}/{len(v3_vis)} XR-6={len(xr_items)}/{len(xr_vis)}", flush=True)
    v3_reps = get_scene_reps(v3_vis)
    xr_reps = get_scene_reps(xr_vis)

    def _depth_stats(pdict: Dict[str, StaticRoomElevationPrior], mode_label: str) -> Dict[str, Any]:
        vals = list(pdict.values())
        n_sc = len(vals)
        n_clean = sum(1 for p in vals if p.has_clean_far_floor_alignment)
        return {
            "align_mode": mode_label,
            "n_scenes": n_sc,
            "n_clean_far": n_clean,
            "clean_far_pct": float(100.0 * n_clean / n_sc) if n_sc else None,
            "mean_floor_inlier_ratio": float(np.mean([p.floor_inlier_ratio for p in vals])) if n_sc else None,
            "mean_floor_rel_mae": float(np.mean([p.floor_rel_mae for p in vals])) if n_sc else None,
            "mean_scale": float(np.mean([p.fit_scale_a for p in vals])) if n_sc else None,
            "mean_plane_instances": float(np.mean([len(p.plane_instances) for p in vals])) if n_sc else None,
        }

    def _wrap_depth(fn, label: str):
        def _b():
            p, _ = fn()
            return p, _depth_stats(p, label)
        return _b

    v3_cfgs = [
        ("NoPrior", lambda: (None, None)),
        ("DAv2", _wrap_depth(lambda: build_cached_depth_priors(CACHE_DAV2_V3, v3_reps, False, "DAv2-Small"), "dav2_cached")),
        ("DepthART", _wrap_depth(lambda: build_cached_depth_priors(CACHE_DEPTHART_V3, v3_reps, True, "DepthART-MNV4S"), "depthart_cached")),
        ("MoGe2_1DOF_scale1", lambda: build_moge2_priors(OUT_V3_NPZ, v3_reps, align_mode="scale1", backend_name="MoGe2-ViTS-Normal-1DOF")),
        ("MoGe2_ScaleShift3D_Rnrm", lambda: build_moge2_priors(OUT_V3_NPZ, v3_reps, align_mode="scaleshift3d", backend_name="MoGe2-ViTS-Normal-ScaleShift3D")),
        ("S1_mild_drift", _wrap_depth(lambda: build_v3_s1_priors(v3_reps), "s1_mesh_mild_drift")),
    ]
    xr_cfgs = [
        ("NoPrior", lambda: (None, None)),
        ("DepthART", _wrap_depth(lambda: build_cached_depth_priors(CACHE_DEPTHART_ML, xr_reps, True, "DepthART-MNV4S"), "depthart_cached")),
        ("MoGe2_1DOF_scale1", lambda: build_moge2_priors(OUT_ML_NPZ, xr_reps, align_mode="scale1", backend_name="MoGe2-ViTS-Normal-1DOF")),
        ("MoGe2_ScaleShift3D_Rnrm", lambda: build_moge2_priors(OUT_ML_NPZ, xr_reps, align_mode="scaleshift3d", backend_name="MoGe2-ViTS-Normal-ScaleShift3D")),
    ]

    v3_res = run_domain("v3/test", v3_items, v3_imgs, v3_cfgs, head, dsnt, cal)
    xr_res = run_domain("XR-6", xr_items, xr_imgs, xr_cfgs, head, dsnt, cal)

    v3_st_1dof = v3_res["MoGe2_1DOF_scale1"]["prior_stats"]
    v3_st_ss = v3_res["MoGe2_ScaleShift3D_Rnrm"]["prior_stats"]
    xr_st_1dof = xr_res["MoGe2_1DOF_scale1"]["prior_stats"]
    xr_st_ss = xr_res["MoGe2_ScaleShift3D_Rnrm"]["prior_stats"]

    def _delta(block: Dict[str, Any], a: str, b: str) -> Dict[str, Any]:
        return {g: block[a][g]["mae_m"] - block[b][g]["mae_m"] for g in ("all", "floor", "elevated")}

    deltas = {
        "v3_ss3d_minus_1dof": _delta(v3_res, "MoGe2_ScaleShift3D_Rnrm", "MoGe2_1DOF_scale1"),
        "v3_ss3d_minus_depthart": _delta(v3_res, "MoGe2_ScaleShift3D_Rnrm", "DepthART"),
        "v3_ss3d_minus_noprior": _delta(v3_res, "MoGe2_ScaleShift3D_Rnrm", "NoPrior"),
        "xr6_ss3d_minus_1dof": _delta(xr_res, "MoGe2_ScaleShift3D_Rnrm", "MoGe2_1DOF_scale1"),
        "xr6_ss3d_minus_depthart": _delta(xr_res, "MoGe2_ScaleShift3D_Rnrm", "DepthART"),
        "xr6_ss3d_minus_noprior": _delta(xr_res, "MoGe2_ScaleShift3D_Rnrm", "NoPrior"),
    }
    print("\n[Paired 3D MAE Deltas (m, negative = better)]", flush=True)
    for k, v in deltas.items():
        print(f"  {k:32s}: {_r(v)}", flush=True)

    def _clean(block: Dict[str, Any]) -> Dict[str, Any]:
        return {k: strip_internal(v) for k, v in block.items()}

    payload = _r({
        "benchmark": "p1_moge2_hbg_scaleshift3d",
        "elapsed_s": time.perf_counter() - t_all,
        "moge2_model": "microsoft/moge-2-vits-normal (cached 1-shot offline point-map + normals)",
        "weights": {
            "dsnt": Path(DEFAULT_DSNT_PW_ONNX).name,
            "lifting_head": Path(str(DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS)).name,
            "conformal": CONFORMAL_V2_PATH.name,
        },
        "moge2_prior_stats": {
            "v3_test": {"scale1": v3_st_1dof, "scaleshift3d": v3_st_ss},
            "xr6": {"scale1": xr_st_1dof, "scaleshift3d": xr_st_ss},
        },
        "v3_test": {"n": len(v3_items), "configs": _clean(v3_res)},
        "xr6": {"n": len(xr_items), "configs": _clean(xr_res)},
        "paired_mae_deltas_m": deltas,
    }, 4)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    make_figure(payload)
    print(f"Saved JSON: {OUT_JSON}\nSaved PNG : {OUT_PNG}\nDone in {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()

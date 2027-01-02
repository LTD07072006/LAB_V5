"""Detailed Post-Bugfix verification on NYU Depth v2 (N=30 cached rooms, 300 Kinect GT points).

Reuses `cache_n30/` (zero depth re-inference!). Logs floor vs elevated Conformal 3D coverage,
median ellipsoid volumes, and 3-stratum counts alongside MAE/Median/AbsRel/delta1.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(r"d:\LAB\FireGrounder-V3")
EVAL_DIR = ROOT / "experiments" / "nyuv2_public_3d_eval"
CACHE_DIR = EVAL_DIR / "cache_n30"
OUT_JSON = EVAL_DIR / "nyuv2_n30_post_bugfix.json"

sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))

import benchmark_nyuv2_100rooms as bn
from cctv_geometry_3d import CCTVGroundPlaneLocalizer
from conformal_3d_ellipsoid import MondrianConformal3DCalibrator
from static_elevation_prior import StaticRoomElevationPrior

N_ROOMS = 30


def eval_detailed(
    rooms: List[Dict[str, Any]],
    priors: List[StaticRoomElevationPrior],
    cal: MondrianConformal3DCalibrator,
) -> Dict[str, Any]:
    cov2d = np.diag([1.0, 1.0])
    recs: List[Dict[str, Any]] = []
    strata_counts: Dict[str, int] = {}
    for rm, pr in zip(rooms, priors):
        loc = CCTVGroundPlaneLocalizer(
            height_m=rm["h_cam"],
            K=bn.K_NYU,
            n_cam=rm["n_cam"],
            min_grazing_cos=1e-4,
            lifting_head=None,
            elevation_prior=pr,
            calib_cov=None,
            conformal_calibrator=cal,
            conformal_alpha=0.05,
            use_fullstack_cov=True,
        )
        for s in rm["samples"]:
            u, v = float(s["u"]), float(s["v"])
            P_gt = s["P_gt"]
            z_d_gt = float(s["z_depth_gt"])
            res = loc.localize(u, v, use_temporal_filter=False, cov_2d_px=cov2d)
            if res is None or res.xyz_cam is None:
                continue
            P_p = np.asarray(res.xyz_cam, dtype=np.float64).reshape(3)
            z_p = max(float(P_p[2]), 1e-3)
            ell = res.conformal_ellipsoid
            hit = bool(ell.contains(P_gt)) if ell is not None else None
            vol = float(ell.volume_m3) if ell is not None else None
            stratum = str(ell.stratum) if ell is not None else "none"
            strata_counts[stratum] = strata_counts.get(stratum, 0) + 1
            recs.append({
                "group": s["group"],
                "source": str(res.source),
                "stratum": stratum,
                "err_3d": float(np.linalg.norm(P_p - P_gt)),
                "abs_rel": abs(z_p - z_d_gt) / max(z_d_gt, 1e-3),
                "delta1": float(max(z_p / z_d_gt, z_d_gt / z_p) < 1.25),
                "conf_hit": hit,
                "conf_vol": vol,
            })

    fl = [r for r in recs if r["group"] == "floor"]
    el = [r for r in recs if r["group"] != "floor"]
    all_e = np.array([r["err_3d"] for r in recs], dtype=np.float64)
    fl_e = np.array([r["err_3d"] for r in fl], dtype=np.float64)
    el_e = np.array([r["err_3d"] for r in el], dtype=np.float64)

    def _cov(rows):
        h = [r["conf_hit"] for r in rows if r["conf_hit"] is not None]
        return round(100.0 * sum(h) / len(h), 2) if h else None

    def _mvol(rows):
        v = [r["conf_vol"] for r in rows if r["conf_vol"] is not None]
        return round(float(np.median(v)), 5) if v else None

    return {
        "n_pts": len(recs),
        "n_floor": len(fl),
        "n_elev": len(el),
        "mae_3d_all_m": round(float(all_e.mean()), 4),
        "mae_3d_floor_m": round(float(fl_e.mean()), 4),
        "mae_3d_elev_m": round(float(el_e.mean()), 4),
        "med_3d_all_m": round(float(np.median(all_e)), 4),
        "pct_le_050m": round(float(100.0 * (all_e <= 0.50).mean()), 1),
        "depth_abs_rel": round(float(np.mean([r["abs_rel"] for r in recs])), 4),
        "depth_delta_125_pct": round(float(100.0 * np.mean([r["delta1"] for r in recs])), 1),
        "conf95_all_pct": _cov(recs),
        "conf95_floor_pct": _cov(fl),
        "conf95_elev_pct": _cov(el),
        "med_vol_all_m3": _mvol(recs),
        "med_vol_floor_m3": _mvol(fl),
        "med_vol_elev_m3": _mvol(el),
        "strata_counts": strata_counts,
    }


def main():
    t0 = time.perf_counter()
    bn.N_TARGET_ROOMS = N_ROOMS
    rooms = bn.select_100_rooms()
    cal = MondrianConformal3DCalibrator.load_json(str(bn.CONFORMAL_V2))
    print(f"Loaded {len(rooms)} NYUv2 rooms | floor_chi2_2d_safeguard={cal.floor_chi2_2d_safeguard} | q_floor(0.05)={cal.get_quantile('floor', 0.05):.4f}")

    summary: Dict[str, Any] = {}
    for mkey, label, is_disp in [
        ("dav2_rel", "DAv2-Rel-S H_bg", True),
        ("dav2_metric", "DAv2-Metric-S H_bg", False),
    ]:
        priors = []
        for rm in rooms:
            pred = np.load(str(CACHE_DIR / f"{mkey}_{rm['index']}.npz"))["pred"]
            priors.append(
                StaticRoomElevationPrior.from_raw_depth_map(
                    pred, bn.K_NYU, rm["h_cam"], rm["n_cam"], is_disparity=is_disp, backend_name=mkey
                )
            )
        s = eval_detailed(rooms, priors, cal)
        summary[label] = s
        print(
            f"  {label:20s} | All={s['mae_3d_all_m']:.4f}m (Fl={s['mae_3d_floor_m']:.4f}, El={s['mae_3d_elev_m']:.4f}) "
            f"| Conf95={s['conf95_all_pct']:.1f}% (Fl={s['conf95_floor_pct']:.1f}%, El={s['conf95_elev_pct']:.1f}%) "
            f"| MedV_El={s['med_vol_elev_m3']:.4f}m3 | strata={s['strata_counts']}"
        )

    for mkey, label in [
        ("moge2_vits", "MoGe-2 ViT-S H_bg"),
        ("moge2_vitl", "MoGe-2 ViT-L H_bg"),
    ]:
        priors = []
        for rm in rooms:
            d = np.load(str(CACHE_DIR / f"{mkey}_{rm['index']}.npz"))
            pts = d["pts"].astype(np.float32)
            nrm = d["nrm"].astype(np.float32)
            msk = d["msk"].astype(bool)
            priors.append(
                StaticRoomElevationPrior.from_point_map_and_normals(
                    pts, nrm, bn.K_NYU, rm["h_cam"], rm["n_cam"],
                    valid_mask=msk, backend_name=mkey, align_mode="scaleshift3d",
                )
            )
        s = eval_detailed(rooms, priors, cal)
        summary[label] = s
        print(
            f"  {label:20s} | All={s['mae_3d_all_m']:.4f}m (Fl={s['mae_3d_floor_m']:.4f}, El={s['mae_3d_elev_m']:.4f}) "
            f"| Conf95={s['conf95_all_pct']:.1f}% (Fl={s['conf95_floor_pct']:.1f}%, El={s['conf95_elev_pct']:.1f}%) "
            f"| MedV_El={s['med_vol_elev_m3']:.4f}m3 | strata={s['strata_counts']}"
        )

    out = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_rooms": N_ROOMS,
        "conformal_v2_q_floor_005": round(float(cal.get_quantile("floor", 0.05)), 4),
        "conformal_v2_q_elev_fused_005": round(float(cal.get_quantile("elev_fused", 0.05)), 4),
        "conformal_v2_q_elev_lowconf_005": round(float(cal.get_quantile("elev_direct_or_lowconf", 0.05)), 4),
        "summary": summary,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE in {out['elapsed_s']}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()

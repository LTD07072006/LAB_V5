"""
Offline 1-Shot MoGe-2 Prior Extractor (Priority 1C)
==================================================
Runs `microsoft/moge-2-vits-normal` ONCE offline on CPU for:
  - All 23 `v3/test` scene representatives -> `output/.cache_moge2_v3_scenes.npz`
  - All 116 `XR-6` scene representatives   -> `output/.cache_moge2_ml_scenes.npz`

Cache format (compressed `.npz`, `allow_pickle=False`):
  - `{scene_id}__pts`: float16 (H, W, 3) camera-frame 3D point map (X right, Y down, Z forward)
  - `{scene_id}__nrm`: int8    (H, W, 3) quantized unit surface normals `clip(round(N * 127), -127, 127)`
  - `{scene_id}__msk`: uint8   (H, W)    valid-geometry mask {0, 1}

Usage:
  D:\\LAB\\.venv\\Scripts\\python.exe experiments/cv_book_2d/extract_moge2_priors.py --smoke
  D:\\LAB\\.venv\\Scripts\\python.exe experiments/cv_book_2d/extract_moge2_priors.py --dataset both --res-level 5
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("HF_HOME", "D:/LAB/.hf_cache")
os.environ.setdefault("TORCH_HOME", "D:/LAB/.torch_cache")

import cv2
import numpy as np
import torch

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
    get_scene_reps,
)
from benchmark_priority3_roi_dsnt import (  # noqa: E402
    load_v3_detected,
    load_xr6_detected,
)
from static_elevation_prior import StaticRoomElevationPrior  # noqa: E402

MODEL_ID = "microsoft/moge-2-vits-normal"
OUT_V3_NPZ = HERE / "output" / ".cache_moge2_v3_scenes.npz"
OUT_ML_NPZ = HERE / "output" / ".cache_moge2_ml_scenes.npz"


def load_moge2_model(model_id: str = MODEL_ID, device: str = "cpu"):
    from moge.model.v2 import MoGeModel

    t0 = time.perf_counter()
    model = MoGeModel.from_pretrained(model_id).to(device)
    model.eval()
    print(f"[MoGe-2] Loaded {model_id} on {device} in {time.perf_counter() - t0:.2f}s", flush=True)
    return model


def infer_scene_moge2(
    model: Any,
    img_bgr: np.ndarray,
    K: np.ndarray,
    *,
    resolution_level: int = 5,
    device: str = "cpu",
    use_fp16: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    H, W = img_bgr.shape[:2]
    fx = float(K[0, 0])
    fov_x_deg = 2.0 * math.degrees(math.atan(W / (2.0 * fx)))

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_t = torch.from_numpy(img_rgb).to(device=device, dtype=torch.float32) / 255.0
    img_t = img_t.permute(2, 0, 1).contiguous()

    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.infer(
            img_t,
            fov_x=fov_x_deg,
            resolution_level=int(resolution_level),
            use_fp16=use_fp16,
        )
    dt = time.perf_counter() - t0

    pts = out["points"].detach().cpu().numpy().astype(np.float32)
    msk = out["mask"].detach().cpu().numpy().astype(bool)
    nrm_t = out.get("normal")
    if nrm_t is not None:
        nrm = nrm_t.detach().cpu().numpy().astype(np.float32)
    else:
        nrm = np.zeros_like(pts, dtype=np.float32)

    # Guard against NaN/Inf in invalid regions before casting
    bad = ~np.isfinite(pts).all(axis=-1)
    msk = msk & (~bad)
    pts = np.where(msk[..., None], pts, 0.0)
    # Clamp extreme points for safe float16 range (max ~65504)
    pts = np.clip(pts, -200.0, 200.0).astype(np.float32)

    nrm_bad = ~np.isfinite(nrm).all(axis=-1)
    nrm = np.where(nrm_bad[..., None], 0.0, nrm)
    nrm_norm = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = np.where(nrm_norm > 1e-6, nrm / np.maximum(nrm_norm, 1e-6), 0.0)
    return pts, nrm.astype(np.float32), msk.astype(np.uint8), dt


def _standalone_1dof_hbg(
    pts: np.ndarray,
    nrm: np.ndarray,
    msk: np.ndarray,
    K: np.ndarray,
    height_m: float,
    n_cam: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Quick standalone 1-DOF floor-envelope alignment for H_bg sanity check."""
    H, W = msk.shape
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    nc = np.asarray(n_cam, dtype=np.float64)
    nc = nc / max(float(np.linalg.norm(nc)), 1e-12)

    us, vs = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    rx = (us - cx) / fx
    ry = (vs - cy) / fy
    rz = np.ones_like(rx)
    r_norm = np.sqrt(rx * rx + ry * ry + rz * rz)
    r_unit = np.stack([rx / r_norm, ry / r_norm, rz / r_norm], axis=-1)
    n_dot_r = rx * nc[0] + ry * nc[1] + rz * nc[2]

    N = nrm.astype(np.float64)
    flip = np.sum(N * r_unit, axis=-1) > 0.0
    N = np.where(flip[..., None], -N, N)
    horiz_cos = np.clip(np.sum(N * nc[None, None, :], axis=-1), 0.0, 1.0)

    P = pts.astype(np.float64)
    d_plane = -np.sum(P * nc[None, None, :], axis=-1)
    valid = (msk > 0) & np.isfinite(P).all(axis=-1) & (P[..., 2] > 0.1)
    v_ok = (vs >= 0.40 * H) & (vs <= 0.97 * H)
    cand = valid & (horiz_cos >= 0.90) & (n_dot_r < -0.04) & (d_plane > 0.05) & v_ok
    if int(cand.sum()) < 30:
        cand = valid & (horiz_cos >= 0.80) & (n_dot_r < -0.04) & (d_plane > 0.05) & v_ok
    if int(cand.sum()) < 30:
        cand = valid & (n_dot_r < -0.04) & (d_plane > 0.05) & v_ok

    s_cand = float(height_m) / np.clip(d_plane[cand], 0.05, 1e6)
    s_cand = s_cand[np.isfinite(s_cand) & (s_cand > 0.05) & (s_cand < 50.0)]
    if s_cand.size == 0:
        return np.zeros((H, W), np.float32), horiz_cos.astype(np.float32), 1.0, 0.0

    # Subsample for fast 256-quantile asymmetric floor envelope search
    if s_cand.size > 20000:
        s_eval = s_cand[:: max(1, s_cand.size // 20000)]
    else:
        s_eval = s_cand
    grid = np.quantile(s_eval, np.linspace(0.02, 0.98, 256))
    d_eval = d_plane[cand]
    if d_eval.size > 20000:
        d_eval = d_eval[:: max(1, d_eval.size // 20000)]
    best_s, best_sc = float(np.median(s_eval)), -1e18
    for s in grid:
        h_rel = float(height_m) - s * d_eval
        inl = int(np.sum(np.abs(h_rel) <= 0.06))
        und = int(np.sum(h_rel < -0.06))
        sc = inl - 2.5 * und
        if sc > best_sc:
            best_sc, best_s = sc, float(s)

    s = best_s
    for tol in (0.08, 0.05):
        h_rel = float(height_m) - s * d_plane[cand]
        m_in = np.abs(h_rel) <= tol
        if int(m_in.sum()) >= 20:
            s = float(np.median(float(height_m) / np.clip(d_plane[cand][m_in], 0.05, 1e6)))

    P_cal = s * P
    h_bg = np.clip(float(height_m) + np.sum(P_cal * nc[None, None, :], axis=-1), 0.0, max(0.1, float(height_m) - 0.10))
    inl_ratio = float(np.mean(np.abs(h_bg[cand]) <= 0.06)) if int(cand.sum()) > 0 else 0.0
    return h_bg.astype(np.float32), horiz_cos.astype(np.float32), s, inl_ratio


def _eval_hbg_at_gt_points(
    items: Sequence[Dict[str, Any]],
    moge_data: Dict[str, np.ndarray],
    other_priors: Dict[str, Dict[str, StaticRoomElevationPrior]],
    label: str,
) -> Dict[str, Any]:
    """Compare |H_bg(u_gt, v_gt) - z_elev_gt| across MoGe-2 vs DepthART/DAv2."""
    scene_reps = get_scene_reps(items)
    moge_hbg: Dict[str, np.ndarray] = {}
    moge_hc: Dict[str, np.ndarray] = {}
    use_native = hasattr(StaticRoomElevationPrior, "from_point_map_and_normals")
    scales, inliers = [], []
    for sid, r in sorted(scene_reps.items()):
        pts = moge_data[f"{sid}__pts"].astype(np.float32)
        nrm = moge_data[f"{sid}__nrm"].astype(np.float32) / 127.0
        msk = moge_data[f"{sid}__msk"].astype(bool)
        if use_native:
            try:
                p = StaticRoomElevationPrior.from_point_map_and_normals(
                    pts, nrm, r["K"], r["height_m"], r["n_cam"],
                    valid_mask=msk, backend_name="MoGe2-ViTS-Normal",
                )
                moge_hbg[sid] = p.elevation_map_m
                moge_hc[sid] = p.horiz_cos_map.astype(np.float32) if p.horiz_cos_map is not None else np.ones(msk.shape, np.float32)
                scales.append(float(p.fit_scale_a))
                inliers.append(float(p.floor_inlier_ratio))
                continue
            except Exception as e:
                print(f"  [warn] native from_point_map_and_normals failed on {sid}: {e}", flush=True)
        h_bg, hc, s, inl = _standalone_1dof_hbg(pts, nrm, msk.astype(np.uint8), r["K"], r["height_m"], r["n_cam"])
        moge_hbg[sid] = h_bg
        moge_hc[sid] = hc
        scales.append(s)
        inliers.append(inl)

    def _stats(errs_all: List[float], errs_fl: List[float], errs_el: List[float]) -> Dict[str, Any]:
        def _s(a: List[float]) -> Optional[Dict[str, float]]:
            if not a:
                return None
            x = np.asarray(a, dtype=np.float64)
            return {"n": int(x.size), "mae_m": round(float(np.mean(x)), 4), "med_m": round(float(np.median(x)), 4), "p95_m": round(float(np.percentile(x, 95)), 4)}
        return {"all": _s(errs_all), "floor": _s(errs_fl), "elevated": _s(errs_el)}

    results: Dict[str, Any] = {
        "moge2_mean_scale": round(float(np.mean(scales)), 4) if scales else None,
        "moge2_mean_floor_inlier": round(float(np.mean(inliers)), 4) if inliers else None,
        "used_native_class": use_native,
    }
    print(f"\n[H_bg GT Audit: {label}] (native_cls={use_native}, mean_s={results['moge2_mean_scale']}, mean_inl={results['moge2_mean_floor_inlier']})", flush=True)

    # MoGe-2 direct pixel + 5x5 median (preferring horizontal pixels if any)
    for mode in ("moge2_raw_gtpx", "moge2_horiz5x5_gtpx"):
        ea, ef, ee = [], [], []
        for it in items:
            sid = it["scene_id"]
            hb = moge_hbg[sid]
            hc = moge_hc[sid]
            H, W = hb.shape
            u = int(np.clip(round(float(it["gt_px"][0])), 0, W - 1))
            v = int(np.clip(round(float(it["gt_px"][1])), 0, H - 1))
            if mode == "moge2_raw_gtpx":
                h_pred = float(hb[v, u])
            else:
                patch_h = hb[max(0, v - 2):min(H, v + 3), max(0, u - 2):min(W, u + 3)]
                patch_c = hc[max(0, v - 2):min(H, v + 3), max(0, u - 2):min(W, u + 3)]
                hm = patch_c >= 0.88
                h_pred = float(np.median(patch_h[hm])) if hm.any() else float(np.median(patch_h))
            err = abs(h_pred - float(it["z_elev_gt_m"]))
            ea.append(err)
            (ee if it["surface_group"] == "elevated" else ef).append(err)
        st = _stats(ea, ef, ee)
        results[mode] = st
        print(f"  {mode:22s}: All={st['all']['mae_m']:.4f}m (P95={st['all']['p95_m']:.4f}) | Floor={st['floor']['mae_m']:.4f}m | Elev={st['elevated']['mae_m']:.4f}m (P95={st['elevated']['p95_m']:.4f})", flush=True)

    for pname, pdict in other_priors.items():
        ea, ef, ee = [], [], []
        for it in items:
            p = pdict.get(it["scene_id"])
            if p is None:
                continue
            q = p.query(float(it["gt_px"][0]), float(it["gt_px"][1]))
            err = abs(float(q.z_elev_m) - float(it["z_elev_gt_m"]))
            ea.append(err)
            (ee if it["surface_group"] == "elevated" else ef).append(err)
        st = _stats(ea, ef, ee)
        results[pname] = st
        print(f"  {pname:22s}: All={st['all']['mae_m']:.4f}m (P95={st['all']['p95_m']:.4f}) | Floor={st['floor']['mae_m']:.4f}m | Elev={st['elevated']['mae_m']:.4f}m (P95={st['elevated']['p95_m']:.4f})", flush=True)
    return results


def extract_dataset(
    model: Any,
    name: str,
    scene_reps: Dict[str, Dict[str, Any]],
    imgs: Dict[str, np.ndarray],
    out_path: Path,
    *,
    resolution_level: int = 5,
    resume: bool = True,
) -> Dict[str, np.ndarray]:
    arrays: Dict[str, np.ndarray] = {}
    if resume and out_path.exists():
        old = np.load(str(out_path))
        for k in old.files:
            arrays[k] = old[k]
        print(f"[{name}] Loaded {len(arrays)//3} cached scenes from {out_path.name}", flush=True)

    sids = sorted(scene_reps.keys())
    t_start = time.perf_counter()
    dts: List[float] = []
    n_new = 0
    for idx, sid in enumerate(sids, 1):
        if f"{sid}__pts" in arrays and f"{sid}__nrm" in arrays and f"{sid}__msk" in arrays:
            continue
        rep = scene_reps[sid]
        im = imgs[rep["sample_id"]]
        pts, nrm, msk, dt = infer_scene_moge2(
            model, im, rep["K"], resolution_level=resolution_level, device="cpu", use_fp16=False
        )
        arrays[f"{sid}__pts"] = pts.astype(np.float16)
        arrays[f"{sid}__nrm"] = np.clip(np.round(nrm * 127.0), -127, 127).astype(np.int8)
        arrays[f"{sid}__msk"] = msk.astype(np.uint8)
        dts.append(dt)
        n_new += 1
        if idx == 1 or idx % 5 == 0 or idx == len(sids):
            mean_dt = float(np.mean(dts))
            rem = (len(sids) - idx) * mean_dt
            valid_pct = 100.0 * float(np.mean(msk))
            z_med = float(np.median(pts[..., 2][msk > 0])) if (msk > 0).any() else 0.0
            print(
                f"  [{name}] {idx:3d}/{len(sids)} {sid}: {dt:.2f}s (avg {mean_dt:.2f}s, ETA {rem:.0f}s) | "
                f"valid={valid_pct:.1f}% Z_med={z_med:.2f}m",
                flush=True,
            )
        # Incremental checkpoint every 20 new scenes
        if n_new > 0 and n_new % 20 == 0:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(str(out_path), **arrays)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out_path), **arrays)
    total_s = time.perf_counter() - t_start
    mb = out_path.stat().st_size / (1024.0 * 1024.0)
    print(f"[{name}] Saved {len(sids)} scenes ({n_new} new) -> {out_path} ({mb:.2f} MB) in {total_s:.1f}s", flush=True)
    return arrays


def run_smoke(model: Any, res_levels: Sequence[int]) -> None:
    v3_vis, _, v3_imgs = load_v3_detected()
    v3_reps = get_scene_reps(v3_vis)
    sid = sorted(v3_reps.keys())[0]
    rep = v3_reps[sid]
    im = v3_imgs[rep["sample_id"]]
    H, W = im.shape[:2]
    fx = float(rep["K"][0, 0])
    fov_x_deg = 2.0 * math.degrees(math.atan(W / (2.0 * fx)))
    print(f"[Smoke] Scene={sid} size={W}x{H} fov_x={fov_x_deg:.2f} deg", flush=True)
    for rl in res_levels:
        pts, nrm, msk, dt = infer_scene_moge2(model, im, rep["K"], resolution_level=rl)
        h_bg, hc, s, inl = _standalone_1dof_hbg(pts, nrm, msk, rep["K"], rep["height_m"], rep["n_cam"])
        valid_pct = 100.0 * float(np.mean(msk))
        nrm_norm = np.linalg.norm(nrm[msk > 0], axis=-1) if (msk > 0).any() else np.array([0.0])
        print(
            f"  res_level={rl}: {dt:.2f}s/img (est 139 scenes={139*dt/60:.1f} min) | "
            f"pts={pts.shape} nrm={nrm.shape} msk={msk.shape} valid={valid_pct:.1f}% "
            f"|nrm|={float(np.median(nrm_norm)):.3f} s={s:.3f} floor_inl={inl:.3f}",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Benchmark 1 v3/test image across resolution levels")
    ap.add_argument("--smoke-levels", type=str, default="5,6", help="Comma-separated resolution levels for --smoke")
    ap.add_argument("--dataset", choices=("v3", "ml", "both"), default="both")
    ap.add_argument("--res-level", type=int, default=5)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--audit-only", action="store_true", help="Skip inference and run H_bg GT audit on existing caches")
    args = ap.parse_args()

    if args.audit_only:
        v3_vis, v3_items, _ = load_v3_detected()
        v3_reps = get_scene_reps(v3_vis)
        if OUT_V3_NPZ.exists():
            m_v3 = dict(np.load(str(OUT_V3_NPZ)))
            v3_dav2, _ = build_cached_depth_priors(CACHE_DAV2_V3, v3_reps, False, "DAv2-Small")
            v3_dart, _ = build_cached_depth_priors(CACHE_DEPTHART_V3, v3_reps, True, "DepthART-MNV4S")
            _eval_hbg_at_gt_points(v3_items, m_v3, {"dav2": v3_dav2, "depthart": v3_dart}, "v3/test (N=91)")
        xr_vis, xr_items, _ = load_xr6_detected()
        xr_reps = get_scene_reps(xr_vis)
        if OUT_ML_NPZ.exists():
            m_ml = dict(np.load(str(OUT_ML_NPZ)))
            xr_dart, _ = build_cached_depth_priors(CACHE_DEPTHART_ML, xr_reps, True, "DepthART-MNV4S")
            _eval_hbg_at_gt_points(xr_items, m_ml, {"depthart": xr_dart}, "XR-6 (N=231)")
        return

    model = load_moge2_model(MODEL_ID, device="cpu")
    if args.smoke:
        levels = [int(x.strip()) for x in args.smoke_levels.split(",") if x.strip()]
        run_smoke(model, levels)
        return

    if args.dataset in ("v3", "both"):
        v3_vis, v3_items, v3_imgs = load_v3_detected()
        v3_reps = get_scene_reps(v3_vis)
        m_v3 = extract_dataset(
            model, "v3/test", v3_reps, v3_imgs, OUT_V3_NPZ,
            resolution_level=args.res_level, resume=not args.no_resume,
        )
        v3_dav2, _ = build_cached_depth_priors(CACHE_DAV2_V3, v3_reps, False, "DAv2-Small")
        v3_dart, _ = build_cached_depth_priors(CACHE_DEPTHART_V3, v3_reps, True, "DepthART-MNV4S")
        _eval_hbg_at_gt_points(v3_items, m_v3, {"dav2": v3_dav2, "depthart": v3_dart}, "v3/test (N=91)")

    if args.dataset in ("ml", "both"):
        xr_vis, xr_items, xr_imgs = load_xr6_detected()
        xr_reps = get_scene_reps(xr_vis)
        m_ml = extract_dataset(
            model, "XR-6", xr_reps, xr_imgs, OUT_ML_NPZ,
            resolution_level=args.res_level, resume=not args.no_resume,
        )
        xr_dart, _ = build_cached_depth_priors(CACHE_DEPTHART_ML, xr_reps, True, "DepthART-MNV4S")
        _eval_hbg_at_gt_points(xr_items, m_ml, {"depthart": xr_dart}, "XR-6 (N=231)")


if __name__ == "__main__":
    main()

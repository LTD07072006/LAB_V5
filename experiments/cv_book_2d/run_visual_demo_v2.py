"""
Visual Demo of the Frozen FireGrounder-4L v2 Stack on 6 Diverse Images
======================================================================
Runs live CPU inference across:
  1. v3/test — 1 Floor sample + 1 Elevated sample (S1 prior, full 3D GT)
  2. XR-6    — 1 Floor sample + 1 Elevated sample (DepthART prior, unseen room, full 3D GT)
  3. gold93  — 1 CCTV-scale real fire + 1 close-up OOD real fire (adaptive_scale_gate demo)

Saves:
  - experiments/cv_book_2d/output/demo_v2/<idx>_<id>.png
  - experiments/cv_book_2d/output/demo_v2_gallery.png
  - experiments/cv_book_2d/output/demo_v2_results.json
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import cv2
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
    CACHE_DEPTHART_ML,
    build_cached_depth_priors,
    build_v3_s1_priors,
    get_scene_reps,
)
from benchmark_priority3_roi_dsnt import load_v3_detected, load_xr6_detected  # noqa: E402
from benchmark_v2_4l import CONFORMAL_V2_PATH  # noqa: E402
from cctv_geometry_3d import (  # noqa: E402
    CCTVDirectLiftingHead,
    CCTVGroundPlaneLocalizer,
    DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS,
)
from conformal_3d_ellipsoid import MondrianConformal3DCalibrator  # noqa: E402
from dsnt_uncertainty import DEFAULT_DSNT_PW_ONNX, DSNTUncertaintyEstimator  # noqa: E402
from stage2_roi_verifier import (  # noqa: E402
    DEFAULT_STAGE2_VERIFIER_ONNX,
    Stage2ContextROIVerifier,
)
from train_dsnt_v8_compact import _load_gold93_test  # noqa: E402

OUT_DIR = HERE / "output" / "demo_v2"
OUT_GALLERY = HERE / "output" / "demo_v2_gallery.png"
OUT_JSON = HERE / "output" / "demo_v2_results.json"


def _draw_hud(img: np.ndarray, lines: List[Tuple[str, Tuple[int, int, int]]]) -> np.ndarray:
    out = img.copy()
    H, W = out.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.42, min(0.62, W / 1150.0))
    thick = 1 if scale < 0.52 else 2
    lh = int(round(24 * (scale / 0.50)))
    pad = 10
    max_w = max(cv2.getTextSize(txt, font, scale, thick)[0][0] for txt, _ in lines)
    box_w = min(W - 8, max_w + 2 * pad)
    box_h = min(H - 8, len(lines) * lh + pad + 4)

    overlay = out.copy()
    cv2.rectangle(overlay, (6, 6), (6 + box_w, 6 + box_h), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.78, out, 0.22, 0.0, out)
    cv2.rectangle(out, (6, 6), (6 + box_w, 6 + box_h), (90, 190, 255), 1)

    y = 6 + lh - 3
    for txt, color in lines:
        cv2.putText(out, txt, (6 + pad, y), font, scale, color, thick, cv2.LINE_AA)
        y += lh
    return out


def _annotate_image(
    img_bgr: np.ndarray,
    box_xyxy: List[float],
    kx_raw: float,
    ky_raw: float,
    kx_ref: float,
    ky_ref: float,
    gt_px: Optional[List[float]],
    sigma_u: float,
    sigma_v: float,
    hud_lines: List[Tuple[str, Tuple[int, int, int]]],
) -> np.ndarray:
    vis = img_bgr.copy()
    x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
    cv2.rectangle(vis, (x1, y1), (x2, y2), (60, 230, 80), 2)

    # 2-sigma uncertainty ellipse around refined keypoint
    axes = (max(3, int(round(2.0 * sigma_u))), max(3, int(round(2.0 * sigma_v))))
    cv2.ellipse(vis, (int(round(kx_ref)), int(round(ky_ref))), axes, 0, 0, 360, (255, 190, 60), 1, cv2.LINE_AA)

    # GT 2D keypoint: cyan ring
    if gt_px is not None:
        cv2.circle(vis, (int(round(gt_px[0])), int(round(gt_px[1]))), 7, (255, 255, 0), 2, cv2.LINE_AA)

    # Raw YOLO keypoint: yellow cross
    rx, ry = int(round(kx_raw)), int(round(ky_raw))
    cv2.drawMarker(vis, (rx, ry), (0, 230, 255), cv2.MARKER_CROSS, 12, 2, cv2.LINE_AA)

    # Refined DSNT v8b keypoint: red filled circle
    cv2.circle(vis, (int(round(kx_ref)), int(round(ky_ref))), 4, (40, 50, 255), -1, cv2.LINE_AA)
    cv2.circle(vis, (int(round(kx_ref)), int(round(ky_ref))), 5, (255, 255, 255), 1, cv2.LINE_AA)

    return _draw_hud(vis, hud_lines)


def _pick_representative_3d(items: List[Dict[str, Any]], group: str) -> Dict[str, Any]:
    cand = [it for it in items if it["surface_group"] == group]
    # Pick near median distance for fair, non-cherry-picked showcase
    dists = [float(it["gt_cam"][2]) for it in cand]
    med = float(np.median(dists))
    return min(cand, key=lambda it: abs(float(it["gt_cam"][2]) - med))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Loading Frozen FireGrounder-4L v2 Stack ===", flush=True)
    verifier = Stage2ContextROIVerifier(DEFAULT_STAGE2_VERIFIER_ONNX)
    dsnt = DSNTUncertaintyEstimator(
        DEFAULT_DSNT_PW_ONNX,
        calib_scale=0.65,
        disagreement_weight=0.30,
        sigma_min_px=1.5,
        refine_blend=1.0,
        adaptive_scale_gate=True,
    )
    head = CCTVDirectLiftingHead(DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS)
    cal = MondrianConformal3DCalibrator.load_json(CONFORMAL_V2_PATH)

    print("Loading v3/test, XR-6, and gold93 samples...", flush=True)
    v3_vis, v3_items, v3_imgs = load_v3_detected()
    v3_priors, _ = build_v3_s1_priors(get_scene_reps(v3_vis))

    xr_vis, xr_items, xr_imgs = load_xr6_detected()
    xr_priors, _ = build_cached_depth_priors(CACHE_DEPTHART_ML, get_scene_reps(xr_vis), True, "DepthART-MNV4S")

    g_items, g_imgs = _load_gold93_test()

    # Pick 6 representative images
    s_v3_fl = _pick_representative_3d(v3_items, "floor")
    s_v3_el = _pick_representative_3d(v3_items, "elevated")
    s_xr_fl = _pick_representative_3d(xr_items, "floor")
    s_xr_el = _pick_representative_3d(xr_items, "elevated")

    def _max_frac(it, im):
        H, W = im.shape[:2]
        x1, y1, x2, y2 = it["box_xyxy"]
        return max(abs(x2 - x1) / W, abs(y2 - y1) / H)

    g_cctv = min(
        [it for it in g_items if 0.08 <= _max_frac(it, g_imgs[it["sample_id"]]) <= 0.22],
        key=lambda it: abs(math.hypot(it["kx"] - it["gt_px"][0], it["ky"] - it["gt_px"][1]) - 6.0),
    )
    g_ood = max(
        [it for it in g_items if _max_frac(it, g_imgs[it["sample_id"]]) >= 0.42],
        key=lambda it: (it["sample_id"] == "test_50.jpg", _max_frac(it, g_imgs[it["sample_id"]])),
    )

    jobs: List[Tuple[str, str, Dict[str, Any], np.ndarray, Optional[Any]]] = [
        ("v3_floor", "v3/test (S1) | Floor", s_v3_fl, v3_imgs[s_v3_fl["sample_id"]], v3_priors.get(s_v3_fl["scene_id"])),
        ("v3_elev", "v3/test (S1) | Elevated", s_v3_el, v3_imgs[s_v3_el["sample_id"]], v3_priors.get(s_v3_el["scene_id"])),
        ("xr6_floor", "XR-6 Unseen (DepthART) | Floor", s_xr_fl, xr_imgs[s_xr_fl["sample_id"]], xr_priors.get(s_xr_fl["scene_id"])),
        ("xr6_elev", "XR-6 Unseen (DepthART) | Elevated", s_xr_el, xr_imgs[s_xr_el["sample_id"]], xr_priors.get(s_xr_el["scene_id"])),
        ("gold_cctv", "gold93 Real | CCTV-scale", g_cctv, g_imgs[g_cctv["sample_id"]], None),
        ("gold_ood", "gold93 Real | Close-up OOD", g_ood, g_imgs[g_ood["sample_id"]], None),
    ]

    results: List[Dict[str, Any]] = []
    annotated_rgb: List[Tuple[str, np.ndarray]] = []

    for idx, (tag, title, it, im, prior) in enumerate(jobs, 1):
        sid = str(it["sample_id"])
        box = [float(v) for v in it["box_xyxy"]]
        kx0, ky0 = float(it["kx"]), float(it["ky"])
        gt_px = [float(it["gt_px"][0]), float(it["gt_px"][1])]
        H, W = im.shape[:2]

        t0 = time.perf_counter()
        p_fire = verifier.score_roi(im, box)
        dt_s2 = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        dres = dsnt.estimate(im, box, kx0, ky0)
        dt_dsnt = (time.perf_counter() - t1) * 1000.0
        assert dres is not None
        kx_r, ky_r = float(dres.refined_xy[0]), float(dres.refined_xy[1])
        bx, by = dres.effective_blend_xy
        l2_raw = math.hypot(kx0 - gt_px[0], ky0 - gt_px[1])
        l2_ref = math.hypot(kx_r - gt_px[0], ky_r - gt_px[1])

        rec: Dict[str, Any] = {
            "index": idx,
            "tag": tag,
            "title": title,
            "sample_id": sid,
            "image_size": [W, H],
            "box_max_frac": round(_max_frac(it, im), 4),
            "stage2_p_fire": round(float(p_fire), 4),
            "stage2_ms": round(dt_s2, 2),
            "dsnt_ms": round(dt_dsnt, 2),
            "l2_raw_px": round(l2_raw, 3),
            "l2_v8b_px": round(l2_ref, 3),
            "effective_blend": [round(bx, 3), round(by, 3)],
            "sigma_uv_px": [round(float(dres.sigma_u_px), 2), round(float(dres.sigma_v_px), 2)],
        }

        hud = [
            (f"{title}  [{sid}]", (255, 255, 255)),
            (f"Stage-2 p_fire={p_fire:.3f} ({dt_s2:.1f}ms) | DSNT={dt_dsnt:.1f}ms", (180, 255, 180)),
            (f"2D L2: {l2_raw:.2f} -> {l2_ref:.2f} px  (blend={bx:.2f})", (120, 230, 255)),
        ]

        if "gt_cam" in it and "K" in it:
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
                conformal_calibrator=cal,
                conformal_alpha=0.05,
            )
            t2 = time.perf_counter()
            lres = loc.localize(
                kx_r, ky_r, box_xyxy=box, image_size=(W, H),
                frame_bgr=im, cov_2d_px=dres.cov_2d_px, use_temporal_filter=False,
            )
            dt_l3 = (time.perf_counter() - t2) * 1000.0
            xyz_fl, _ = loc.intersect_floor(kx_r, ky_r)
            gt_cam = np.asarray(it["gt_cam"], dtype=np.float64)
            xyz_pred = np.asarray(lres.xyz_cam, dtype=np.float64)
            err_3d = float(np.linalg.norm(xyz_pred - gt_cam))
            err_z0 = float(np.linalg.norm(np.asarray(xyz_fl) - gt_cam)) if xyz_fl is not None else None
            ell = lres.conformal_ellipsoid
            conf_hit = bool(ell.contains(gt_cam)) if ell is not None else None
            conf_vol = float(ell.volume_m3) if ell is not None else None
            surf = "ELEV" if float(lres.z_elev_m) > 0.05 else "FLOOR"

            rec.update({
                "l3_l4_ms": round(dt_l3, 2),
                "gt_surface": it["surface_group"],
                "pred_surface": surf.lower(),
                "gt_z_elev_m": round(float(it["z_elev_gt_m"]), 3),
                "pred_z_elev_m": round(float(lres.z_elev_m), 3),
                "elev_prob": round(float(lres.elev_prob), 3),
                "gt_depth_z_m": round(float(gt_cam[2]), 3),
                "pred_depth_z_m": round(float(xyz_pred[2]), 3),
                "err_3d_m": round(err_3d, 4),
                "err_z0_m": round(err_z0, 4) if err_z0 is not None else None,
                "conformal_hit_95": conf_hit,
                "conformal_vol_m3": round(conf_vol, 4) if conf_vol is not None else None,
            })
            z0_txt = f"{err_z0:.2f}m" if err_z0 is not None else "n/a"
            hit_txt = "HIT" if conf_hit else "MISS"
            hud.append((f"3D: {surf} z={lres.z_elev_m:.2f}m (GT {it['z_elev_gt_m']:.2f}m) | Z={xyz_pred[2]:.2f}m", (255, 220, 140)))
            hud.append((f"Err 4L={err_3d:.3f}m vs Z=0:{z0_txt} | Conf95:{hit_txt} vol={conf_vol:.3f}m3", (140, 255, 220)))
        else:
            hud.append((f"Real-world 2D only (max_frac={rec['box_max_frac']:.2f}, scale gate)", (220, 220, 220)))

        vis = _annotate_image(im, box, kx0, ky0, kx_r, ky_r, gt_px, dres.sigma_u_px, dres.sigma_v_px, hud)
        out_path = OUT_DIR / f"{idx}_{tag}_{Path(sid).stem}.png"
        cv2.imwrite(str(out_path), vis)
        rec["image_out"] = str(out_path)
        results.append(rec)
        annotated_rgb.append((f"({idx}) {title}", cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)))
        print(f"  [{idx}/6] {tag:10s} {sid:18s} | p={p_fire:.3f} | L2 {l2_raw:.2f}->{l2_ref:.2f}px (b={bx:.2f}) | "
              f"err3d={rec.get('err_3d_m', 'n/a')}", flush=True)

    # Save 2x3 gallery
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2), dpi=200)
    for ax, (cap, rgb) in zip(axes.flat, annotated_rgb):
        ax.imshow(rgb)
        ax.set_title(cap, fontsize=10.5, fontweight="bold")
        ax.axis("off")
    fig.suptitle(
        "FireGrounder-4L v2 — Live Inference Showcase (49.4K Sidecars + Adaptive Scale Gate + Conformal 3D)\n"
        "Green box: Stage-2 verified  |  Yellow +: YOLO raw  |  Red dot: DSNT v8b  |  Cyan ring: GT 2D  |  Orange ellipse: 2σ_2D",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.935])
    fig.savefig(str(OUT_GALLERY), dpi=200)
    plt.close(fig)

    OUT_JSON.write_text(json.dumps({"results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SAVED: {OUT_GALLERY} & {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

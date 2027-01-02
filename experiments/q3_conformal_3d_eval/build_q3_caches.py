"""Build lightweight zero-leakage per-point geometry caches for Phase Q3 SR-AC3D evaluation.

Generates under `experiments/q3_conformal_3d_eval/`:
  1. `cache_nyuv2_n30_pts.npz`      — 30 NYUv2 rooms x 4 backends (1,200 pts) + room metadata JSON
  2. `cache_phong1_010831_trace.npz` — confirmed fire frames of phong1 010831.mp4 (MoGe-2 ViT-L & DAv2-Rel)
  3. `cache_sunrgbd_depthart.npz`   — 100 SUN RGB-D rooms x 10 pts (DepthART-MNV4-S H_bg)
  4. `cache_sunrgbd_dav2rel.npz`    — 100 SUN RGB-D rooms x 10 pts (DAv2-Rel-S H_bg)
  5. `cache_sunrgbd_pts.npz`        — merged SUN RGB-D cache (`depthart` + `dav2_rel`)

Once built, `benchmark_q3_sr_ac3d.py` runs all 3 benchmarks (LOSO, LODO+GeoCalib, Online DtACI)
in < 10 seconds on CPU with zero model re-inference.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image

ROOT = Path(r"d:\LAB\FireGrounder-V3")
OUT_DIR = ROOT / "experiments" / "q3_conformal_3d_eval"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NYU_EVAL_DIR = ROOT / "experiments" / "nyuv2_public_3d_eval"
NYU_CACHE_DIR = NYU_EVAL_DIR / "cache_n30"
SUN_EVAL_DIR = ROOT / "experiments" / "sunrgbd_public_3d_eval"
PHONG1_DIR = ROOT / "experiments" / "real_room_w5_w8" / "phong1"
PRIORS_DIR = PHONG1_DIR / "priors"

for _p in (
    str(ROOT / "models" / "Depth3D_Localizer"),
    str(ROOT / "tools"),
    str(NYU_EVAL_DIR),
    str(SUN_EVAL_DIR),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cctv_geometry_3d import CCTVGroundPlaneLocalizer, tilt_from_floor_normal
from conformal_3d_ellipsoid import MondrianConformal3DCalibrator, classify_conformal_stratum
from static_elevation_prior import StaticRoomElevationPrior

CONFORMAL_V2 = ROOT / "models" / "Depth3D_Localizer" / "weights" / "mondrian_conformal_3d_v2.json"
HF_CACHE_DAV2 = r"C:\Users\Hp\.cache\huggingface\hub"

L_TILE = 2.01 / 5.0
DARK_GROUT_SEEDS = {
    (1, 0): (804.0, 1022.0), (2, 0): (1071.0, 1018.0),
    (0, 1): (562.0, 804.0),  (1, 1): (811.0, 802.0),  (2, 1): (1055.0, 796.0), (3, 1): (1298.0, 789.0),
    (1, 2): (815.0, 615.0),  (2, 2): (1038.0, 611.0), (3, 2): (1258.0, 603.0),
}
YOLO_M3_768 = ROOT / "experiments" / "cv_book_2d" / "output" / "mixed_int8_models" / "v6_soup_a50_M3_StemAndHeadFP32.onnx"
YOLO_M3_384 = ROOT / "experiments" / "cv_book_2d" / "output" / "mixed_int8_models" / "v6_soup_a50_384_M3_StemAndHeadFP32.onnx"
STAGE2_MICRO = ROOT / "models" / "Depth3D_Localizer" / "weights" / "stage2_roi_verifier_micro_v2.onnx"
DSNT_V8B = ROOT / "models" / "Depth3D_Localizer" / "weights" / "v8_dsnt_pw_compact.onnx"
LIFTING_COMPACT = ROOT / "models" / "Depth3D_Localizer" / "weights" / "cctv_lifting_head_ctx_hetero_compact.npz"
FIRE_VIDEO = PHONG1_DIR / "phong1_20270101_010831.mp4"


def _pack_records(recs: List[Dict[str, Any]], prefix: str = "") -> Dict[str, np.ndarray]:
    p = f"{prefix}_" if prefix else ""
    return {
        f"{p}err_vec": np.asarray([r["err_vec"] for r in recs], dtype=np.float64),
        f"{p}cov_3d": np.asarray([r["cov_3d"] for r in recs], dtype=np.float64),
        f"{p}xyz_pred": np.asarray([r["xyz_pred"] for r in recs], dtype=np.float64),
        f"{p}xyz_gt": np.asarray([r["xyz_gt"] for r in recs], dtype=np.float64),
        f"{p}stratum": np.asarray([r["stratum"] for r in recs], dtype="<U32"),
        f"{p}source": np.asarray([r["source"] for r in recs], dtype="<U32"),
        f"{p}group": np.asarray([r["group"] for r in recs], dtype="<U16"),
        f"{p}sensor": np.asarray([r["sensor"] for r in recs], dtype="<U16"),
        f"{p}room_id": np.asarray([r["room_id"] for r in recs], dtype="<U32"),
        f"{p}z_elev": np.asarray([r["z_elev"] for r in recs], dtype=np.float64),
        f"{p}z_elev_gt": np.asarray([r["z_elev_gt"] for r in recs], dtype=np.float64),
        f"{p}sigma_z": np.asarray([r["sigma_z"] for r in recs], dtype=np.float64),
        f"{p}prior_conf": np.asarray([r["prior_conf"] for r in recs], dtype=np.float64),
        f"{p}pitch_deg": np.asarray([r["pitch_deg"] for r in recs], dtype=np.float64),
        f"{p}h_cam": np.asarray([r["h_cam"] for r in recs], dtype=np.float64),
    }


def _eval_prior_records(
    prior: StaticRoomElevationPrior,
    K: np.ndarray,
    h_cam: float,
    n_cam: np.ndarray,
    samples: List[Dict[str, Any]],
    room_id: str,
    sensor: str,
    pitch_deg: float,
    cal: MondrianConformal3DCalibrator,
) -> List[Dict[str, Any]]:
    loc = CCTVGroundPlaneLocalizer(
        height_m=float(h_cam),
        K=np.asarray(K, dtype=np.float64),
        n_cam=np.asarray(n_cam, dtype=np.float64),
        min_grazing_cos=1e-4,
        lifting_head=None,
        elevation_prior=prior,
        calib_cov=None,
        conformal_calibrator=cal,
        conformal_alpha=0.05,
        use_fullstack_cov=True,
    )
    cov2d = np.diag([1.0, 1.0])
    recs: List[Dict[str, Any]] = []
    for s in samples:
        u, v = float(s["u"]), float(s["v"])
        P_gt = np.asarray(s["P_gt"], dtype=np.float64).reshape(3)
        res = loc.localize(u, v, use_temporal_filter=False, cov_2d_px=cov2d)
        pq = prior.query(u, v, cov_2d_px=cov2d)
        if res is None or res.xyz_cam is None or res.cov_3d_m is None:
            continue
        P_p = np.asarray(res.xyz_cam, dtype=np.float64).reshape(3)
        cov_3d = np.asarray(res.cov_3d_m, dtype=np.float64).reshape(3, 3)
        ell = res.conformal_ellipsoid
        st = (
            str(ell.stratum)
            if ell is not None
            else classify_conformal_stratum(
                str(res.source),
                z_elev_m=float(res.z_elev_m),
                prior_confidence=float(pq.confidence),
                elev_prob=float(res.elev_prob),
            )
        )
        recs.append({
            "err_vec": (P_gt - P_p).tolist(),
            "cov_3d": cov_3d.tolist(),
            "xyz_pred": P_p.tolist(),
            "xyz_gt": P_gt.tolist(),
            "stratum": st,
            "source": str(res.source),
            "group": str(s["group"]),
            "sensor": str(sensor),
            "room_id": str(room_id),
            "z_elev": float(res.z_elev_m),
            "z_elev_gt": float(s.get("h_elev_gt", 0.0)),
            "sigma_z": float(getattr(res, "sigma_z_elev_m", None) or getattr(pq, "h_iqr_m", 0.0) or 0.0),
            "h_iqr_m": float(getattr(pq, "h_iqr_m", 0.0) or 0.0),
            "prior_conf": float(pq.confidence),
            "pitch_deg": float(pitch_deg),
            "h_cam": float(h_cam),
        })
    return recs


def build_nyuv2_cache(force: bool = False) -> None:
    out_npz = OUT_DIR / "cache_nyuv2_n30_pts.npz"
    out_meta = OUT_DIR / "cache_nyuv2_n30_rooms.json"
    if out_npz.exists() and out_meta.exists() and not force:
        print(f"[SKIP] {out_npz.name} already exists")
        return

    import benchmark_nyuv2_100rooms as bn

    t0 = time.perf_counter()
    bn.N_TARGET_ROOMS = 30
    rooms = bn.select_100_rooms()
    cal = MondrianConformal3DCalibrator.load_json(str(CONFORMAL_V2))

    # Save lightweight room GT metadata (no BGR) so benchmark_q3_sr_ac3d.py avoids 10.6s parquet load
    meta_rooms = []
    for rm in rooms:
        p_deg, r_deg = tilt_from_floor_normal(rm["n_cam"])
        meta_rooms.append({
            "index": int(rm["index"]),
            "h_cam": float(rm["h_cam"]),
            "n_cam": np.asarray(rm["n_cam"], dtype=np.float64).tolist(),
            "pitch_deg": float(p_deg),
            "roll_deg": float(r_deg),
            "samples": [
                {
                    "u": float(s["u"]),
                    "v": float(s["v"]),
                    "group": str(s["group"]),
                    "P_gt": np.asarray(s["P_gt"], dtype=np.float64).tolist(),
                    "z_depth_gt": float(s["z_depth_gt"]),
                    "h_elev_gt": float(s["h_elev_gt"]),
                }
                for s in rm["samples"]
            ],
        })
    out_meta.write_text(json.dumps({"K_NYU": bn.K_NYU.tolist(), "rooms": meta_rooms}, indent=2), encoding="utf-8")

    packed: Dict[str, np.ndarray] = {}
    for mkey, is_disp in [("dav2_rel", True), ("dav2_metric", False)]:
        recs = []
        for rm, mrm in zip(rooms, meta_rooms):
            pred = np.load(str(NYU_CACHE_DIR / f"{mkey}_{rm['index']}.npz"))["pred"]
            pr = StaticRoomElevationPrior.from_raw_depth_map(
                pred, bn.K_NYU, rm["h_cam"], rm["n_cam"], is_disparity=is_disp, backend_name=mkey
            )
            recs.extend(_eval_prior_records(
                pr, bn.K_NYU, rm["h_cam"], rm["n_cam"], rm["samples"],
                f"nyu_{rm['index']}", "nyuv2_kv1", mrm["pitch_deg"], cal,
            ))
        packed.update(_pack_records(recs, prefix=mkey))
        print(f"  NYUv2 {mkey}: {len(recs)} pts")

    for mkey in ["moge2_vits", "moge2_vitl"]:
        recs = []
        for rm, mrm in zip(rooms, meta_rooms):
            d = np.load(str(NYU_CACHE_DIR / f"{mkey}_{rm['index']}.npz"))
            pr = StaticRoomElevationPrior.from_point_map_and_normals(
                d["pts"].astype(np.float32), d["nrm"].astype(np.float32),
                bn.K_NYU, rm["h_cam"], rm["n_cam"],
                valid_mask=d["msk"].astype(bool), backend_name=mkey, align_mode="scaleshift3d",
            )
            recs.extend(_eval_prior_records(
                pr, bn.K_NYU, rm["h_cam"], rm["n_cam"], rm["samples"],
                f"nyu_{rm['index']}", "nyuv2_kv1", mrm["pitch_deg"], cal,
            ))
        packed.update(_pack_records(recs, prefix=mkey))
        print(f"  NYUv2 {mkey}: {len(recs)} pts")

    np.savez_compressed(str(out_npz), **packed)
    print(f"[OK] Saved {out_npz.name} + {out_meta.name} in {time.perf_counter() - t0:.2f}s")


def _refine_grout_dark(gray_img: np.ndarray, u0: float, v0: float, rad: int = 8):
    H, W = gray_img.shape
    x0, x1 = max(0, int(u0 - rad)), min(W, int(u0 + rad + 1))
    y0, y1 = max(0, int(v0 - rad)), min(H, int(v0 + rad + 1))
    patch = cv2.GaussianBlur(gray_img[y0:y1, x0:x1], (3, 3), 0.7)
    bg_p = cv2.GaussianBlur(patch, (13, 13), 3.5)
    sig = np.clip(bg_p - patch, 0.0, None)
    rp, cp = sig.mean(axis=1), sig.mean(axis=0)

    def smax(p):
        i = int(np.argmax(p))
        if 0 < i < len(p) - 1:
            a, b, c = float(p[i - 1]), float(p[i]), float(p[i + 1])
            d = a - 2.0 * b + c
            if abs(d) > 1e-6:
                return i + 0.5 * (a - c) / d
        return float(i)

    return float(x0 + smax(cp)), float(y0 + smax(rp))


def build_phong1_trace_cache(force: bool = False) -> None:
    out_npz = OUT_DIR / "cache_phong1_010831_trace.npz"
    if out_npz.exists() and not force:
        print(f"[SKIP] {out_npz.name} already exists")
        return

    import real_room_calib_geom as g
    from real_room_hbg_eval import compute_calibration_cov_3x3
    from cctv_4layer_pipeline import (
        AdaptiveLayer1Config,
        CameraCalibrationProfile,
        FireCCTV4LayerPipeline,
    )
    from dsnt_uncertainty import DSNTUncertaintyEstimator
    from static_bg_foreground_gate import StaticBackgroundForegroundGate
    from temporal_layer4 import Layer4Config

    t0 = time.perf_counter()
    full_json = json.loads((PHONG1_DIR / "phong1_full_models_benchmark.json").read_text(encoding="utf-8"))
    aruco = full_json["aruco_gt_markers"]

    bg_clean = cv2.imread(str(PHONG1_DIR / "phong1_bg_clean.jpg"))
    H, W = bg_clean.shape[:2]
    gray = cv2.cvtColor(bg_clean, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ref = {k: _refine_grout_dark(gray, u, v, rad=8) for k, (u, v) in DARK_GROUT_SEEDS.items()}
    markers9 = [
        {"id": f"C{i}", "uv_px": [ref[k][0], ref[k][1]], "gt_xyz_m": [k[0] * L_TILE, k[1] * L_TILE, 0.0]}
        for i, k in enumerate(sorted(DARK_GROUT_SEEDS.keys()), 1)
    ]
    K9, dist9, info9 = g.self_calibrate_from_floor_plane(markers9, (W, H), solve_k1=True)
    cov9 = compute_calibration_cov_3x3(info9, K9, markers9, sigma_click_px=1.0, dist=dist9)
    C_w = np.asarray(info9["C_w"], dtype=np.float64)
    R_wc = np.asarray(info9["R_c_from_w"], dtype=np.float64)
    t_wc = np.asarray(info9["t_c_from_w"], dtype=np.float64).reshape(3)
    n_cam = np.asarray(info9["n_cam"], dtype=np.float64)
    h_cam = float(C_w[2])
    map1, map2 = cv2.initUndistortRectifyMap(K9, dist9, None, K9, (W, H), cv2.CV_32FC1)
    pre_fire_bg_und = cv2.imread(str(PHONG1_DIR / "phong1_fire_prefire_bg.jpg"))

    cam_prof = CameraCalibrationProfile(
        K=K9, height_m=h_cam, pitch_deg=float(info9["pitch_deg"]), roll_deg=float(info9["roll_deg"]),
        n_cam=n_cam, R_world_to_camera=R_wc, camera_position=C_w, dist_coeffs=None, calib_cov=cov9,
    )

    cap = cv2.VideoCapture(str(FIRE_VIDEO))
    fps_vid = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames_und = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames_und.append(cv2.remap(fr, map1, map2, cv2.INTER_LINEAR))
    cap.release()

    P_w_stool_gt = np.asarray(aruco[0]["P_w_aruco"], dtype=np.float64)
    gt_cam = R_wc @ P_w_stool_gt + t_wc

    packed: Dict[str, np.ndarray] = {"gt_cam": gt_cam, "fps_vid": np.float64(fps_vid)}
    for key, npz_name in [
        ("moge2_vitl", "moge2_vitl_pre_fire_bg.npz"),
        ("dav2_rel", "dav2_rel_pre_fire_bg.npz"),
    ]:
        pr = StaticRoomElevationPrior.load(PRIORS_DIR / npz_name)
        pipe = FireCCTV4LayerPipeline(
            onnx_path=YOLO_M3_768,
            fast_onnx_path=YOLO_M3_384,
            fast_imgsz=384,
            imgsz=768,
            camera=cam_prof,
            lifting_weights=LIFTING_COMPACT,
            elevation_prior=pr,
            foreground_gate=StaticBackgroundForegroundGate(pre_fire_bg_und),
            roi_verifier_path=STAGE2_MICRO,
            dsnt_estimator=DSNTUncertaintyEstimator(str(DSNT_V8B), refine_blend=1.0, adaptive_scale_gate=True),
            layer4_cfg=Layer4Config(calib_cov=cov9),
            adaptive_cfg=AdaptiveLayer1Config.fast_edge_cpu(),
            conformal_calibrator_path=CONFORMAL_V2,
        )
        frame_idxs, ts_list, err_vecs, covs, strata, sources, z_elevs = [], [], [], [], [], [], []
        for idx, fr in enumerate(frames_und):
            ts = idx / fps_vid
            for o in pipe.process_frame(fr):
                if not o.alert or o.location_3d is None or o.location_3d.xyz_cam is None:
                    continue
                loc3 = o.location_3d
                P_p = np.asarray(loc3.xyz_cam, dtype=np.float64).reshape(3)
                cov_m = np.asarray(loc3.cov_3d_m, dtype=np.float64).reshape(3, 3)
                st = str(loc3.conformal_ellipsoid.stratum) if loc3.conformal_ellipsoid is not None else "elev_fused"
                frame_idxs.append(idx)
                ts_list.append(ts)
                err_vecs.append(gt_cam - P_p)
                covs.append(cov_m)
                strata.append(st)
                sources.append(str(loc3.source))
                z_elevs.append(float(loc3.z_elev_m))
                break
        packed[f"{key}_frame_idx"] = np.asarray(frame_idxs, dtype=np.int32)
        packed[f"{key}_ts_s"] = np.asarray(ts_list, dtype=np.float64)
        packed[f"{key}_err_vec"] = np.asarray(err_vecs, dtype=np.float64)
        packed[f"{key}_cov_3d"] = np.asarray(covs, dtype=np.float64)
        packed[f"{key}_stratum"] = np.asarray(strata, dtype="<U32")
        packed[f"{key}_source"] = np.asarray(sources, dtype="<U32")
        packed[f"{key}_z_elev"] = np.asarray(z_elevs, dtype=np.float64)
        print(f"  phong1 010831 {key}: {len(frame_idxs)} confirmed frames")

    np.savez_compressed(str(out_npz), **packed)
    print(f"[OK] Saved {out_npz.name} in {time.perf_counter() - t0:.2f}s")


def _load_sunrgbd_rooms() -> List[Dict[str, Any]]:
    cache_dir = SUN_EVAL_DIR / "cache_100rooms"
    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    rooms = []
    for rm in manifest["rooms"]:
        rm = dict(rm)
        rm["bgr"] = cv2.imread(str(cache_dir / rm["img_file"]))
        rm["K_np"] = np.asarray(rm["K"], dtype=np.float64)
        rm["n_cam_np"] = np.asarray(rm["n_cam"], dtype=np.float64)
        rooms.append(rm)
    return rooms


def build_sunrgbd_depthart(force: bool = False) -> None:
    out_npz = OUT_DIR / "cache_sunrgbd_depthart.npz"
    if out_npz.exists() and not force:
        print(f"[SKIP] {out_npz.name} already exists")
        return

    from depth_model import DepthBackend

    t0 = time.perf_counter()
    rooms = _load_sunrgbd_rooms()
    cal = MondrianConformal3DCalibrator.load_json(str(CONFORMAL_V2))
    da_be = DepthBackend(prefer="depthart", depthart_encoder="MNV4-S", device="cpu")
    da_be.load()

    recs = []
    for i, rm in enumerate(rooms):
        pr = StaticRoomElevationPrior.from_background_image_depthart(
            rm["bgr"], K=rm["K_np"], height_m=rm["h_cam"], n_cam=rm["n_cam_np"], depth_backend=da_be
        )
        recs.extend(_eval_prior_records(
            pr, rm["K_np"], rm["h_cam"], rm["n_cam_np"], rm["samples"],
            rm["room_id"], rm["sensor"], rm["pitch_deg"], cal,
        ))
        if (i + 1) % 25 == 0:
            print(f"  SUN RGB-D DepthART: {i+1}/100 ({time.perf_counter()-t0:.1f}s)", flush=True)
    del da_be
    gc.collect()

    np.savez_compressed(str(out_npz), **_pack_records(recs, prefix="depthart"))
    print(f"[OK] Saved {out_npz.name} ({len(recs)} pts) in {time.perf_counter() - t0:.2f}s")


def build_sunrgbd_dav2rel(force: bool = False) -> None:
    out_npz = OUT_DIR / "cache_sunrgbd_dav2rel.npz"
    if out_npz.exists() and not force:
        print(f"[SKIP] {out_npz.name} already exists")
        return

    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    t0 = time.perf_counter()
    rooms = _load_sunrgbd_rooms()
    cal = MondrianConformal3DCalibrator.load_json(str(CONFORMAL_V2))
    proc = AutoImageProcessor.from_pretrained(
        "depth-anything/Depth-Anything-V2-Small-hf", cache_dir=HF_CACHE_DAV2, local_files_only=True
    )
    mod = AutoModelForDepthEstimation.from_pretrained(
        "depth-anything/Depth-Anything-V2-Small-hf", cache_dir=HF_CACHE_DAV2, local_files_only=True
    ).to("cpu").eval()

    recs = []
    for i, rm in enumerate(rooms):
        H, W = rm["height"], rm["width"]
        pil = Image.fromarray(cv2.cvtColor(rm["bgr"], cv2.COLOR_BGR2RGB))
        inp = proc(images=pil, return_tensors="pt")
        with torch.no_grad():
            pred = torch.nn.functional.interpolate(
                mod(**inp).predicted_depth.unsqueeze(1), size=(H, W), mode="bicubic", align_corners=False
            ).squeeze().cpu().numpy().astype(np.float32)
        pr = StaticRoomElevationPrior.from_raw_depth_map(
            pred, rm["K_np"], rm["h_cam"], rm["n_cam_np"], is_disparity=True, backend_name="DAv2-Rel-S"
        )
        recs.extend(_eval_prior_records(
            pr, rm["K_np"], rm["h_cam"], rm["n_cam_np"], rm["samples"],
            rm["room_id"], rm["sensor"], rm["pitch_deg"], cal,
        ))
        if (i + 1) % 25 == 0:
            print(f"  SUN RGB-D DAv2-Rel: {i+1}/100 ({time.perf_counter()-t0:.1f}s)", flush=True)
    del mod, proc
    gc.collect()

    np.savez_compressed(str(out_npz), **_pack_records(recs, prefix="dav2_rel"))
    print(f"[OK] Saved {out_npz.name} ({len(recs)} pts) in {time.perf_counter() - t0:.2f}s")


def merge_sunrgbd_cache() -> None:
    p_da = OUT_DIR / "cache_sunrgbd_depthart.npz"
    p_d2 = OUT_DIR / "cache_sunrgbd_dav2rel.npz"
    out = OUT_DIR / "cache_sunrgbd_pts.npz"
    merged: Dict[str, np.ndarray] = {}
    for p in (p_da, p_d2):
        if p.exists():
            d = np.load(str(p))
            for k in d.files:
                merged[k] = d[k]
    if merged:
        np.savez_compressed(str(out), **merged)
        print(f"[OK] Merged {out.name} with keys={len(merged)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--only",
        choices=["all", "nyuv2", "phong1", "sunrgbd_depthart", "sunrgbd_dav2rel", "merge"],
        default="all",
    )
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.only in ("all", "nyuv2"):
        build_nyuv2_cache(force=args.force)
    if args.only in ("all", "phong1"):
        build_phong1_trace_cache(force=args.force)
    if args.only in ("all", "sunrgbd_depthart"):
        build_sunrgbd_depthart(force=args.force)
    if args.only in ("all", "sunrgbd_dav2rel"):
        build_sunrgbd_dav2rel(force=args.force)
    if args.only in ("all", "merge", "sunrgbd_depthart", "sunrgbd_dav2rel"):
        merge_sunrgbd_cache()


if __name__ == "__main__":
    main()

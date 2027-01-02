"""Verify Phase Q1 upgrade on NYU Depth v2 (first N=30 rooms, 300 Kinect GT points).

Saves raw predictions for DAv2-Rel, DAv2-Metric, MoGe-2 ViT-S, and MoGe-2 ViT-L into
`cache_n30/` so all future Q2/Q3 experiments run in <2 seconds without re-inference!
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(r"d:\LAB\FireGrounder-V3")
EVAL_DIR = ROOT / "experiments" / "nyuv2_public_3d_eval"
CACHE_DIR = EVAL_DIR / "cache_n30"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))

import benchmark_nyuv2_100rooms as bn
from cctv_geometry_3d import CCTVGroundPlaneLocalizer
from conformal_3d_ellipsoid import MondrianConformal3DCalibrator
from static_elevation_prior import StaticRoomElevationPrior

HF_CACHE_DAV2 = r"C:\Users\Hp\.cache\huggingface\hub"
HF_HOME_MOGE = r"D:\LAB\.hf_cache"
N_ROOMS = 30


def main():
    t0_all = time.perf_counter()
    prev = json.loads((EVAL_DIR / "nyuv2_100rooms_benchmark.json").read_text(encoding="utf-8"))
    prev_map = {r["method"]: r for r in prev["summary_n30_with_vitl"]}

    # Reuse exact deterministic room selection & GT sampling (take first 30 rooms)
    bn.N_TARGET_ROOMS = N_ROOMS
    rooms = bn.select_100_rooms()
    cal = MondrianConformal3DCalibrator.load_json(str(bn.CONFORMAL_V2))
    fx = bn.K_NYU[0, 0]
    fov_x_nyu = 2.0 * math.degrees(math.atan(640.0 / (2.0 * fx)))

    results: Dict[str, Dict[str, Any]] = {}

    def _eval_and_log(key: str, prev_key: str, priors: List[StaticRoomElevationPrior]):
        recs = []
        for rm, pr in zip(rooms, priors):
            recs.extend(bn.eval_prior_on_room(pr, rm, cal))
        s = bn.summarize_records(key, recs)
        old = prev_map.get(prev_key, {})
        old_mae = old.get("mae_3d_all_m")
        old_el = old.get("mae_3d_elev_m")
        old_c = old.get("conformal_95_cov_pct")
        results[key] = {"before": old, "after": s}
        print(f"  {key:24s} | All: {old_mae} -> {s['mae_3d_all_m']:.4f}m | Elev: {old_el} -> {s['mae_3d_elev_m']:.4f}m | Med={s['med_3d_all_m']:.4f}m | <=0.5m={s['pct_le_050m']:.1f}% | Conf95: {old_c} -> {s['conformal_95_cov_pct']}%")

    # 1. DAv2-Rel-S & DAv2-Metric-S
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    for mkey, repo_id, is_disp, prev_k in [
        ("dav2_rel", "depth-anything/Depth-Anything-V2-Small-hf", True, "DAv2-Rel-S H_bg"),
        ("dav2_metric", "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf", False, "DAv2-Metric-S H_bg"),
    ]:
        priors = []
        need_model = any(not (CACHE_DIR / f"{mkey}_{rm['index']}.npz").exists() for rm in rooms)
        proc = mod = None
        if need_model:
            proc = AutoImageProcessor.from_pretrained(repo_id, cache_dir=HF_CACHE_DAV2, local_files_only=True)
            mod = AutoModelForDepthEstimation.from_pretrained(repo_id, cache_dir=HF_CACHE_DAV2, local_files_only=True).to("cpu").eval()
        for rm in rooms:
            cp = CACHE_DIR / f"{mkey}_{rm['index']}.npz"
            if cp.exists():
                pred = np.load(str(cp))["pred"]
            else:
                pil = Image.fromarray(cv2.cvtColor(rm["bgr"], cv2.COLOR_BGR2RGB))
                inp = proc(images=pil, return_tensors="pt")
                with torch.no_grad():
                    pred = torch.nn.functional.interpolate(
                        mod(**inp).predicted_depth.unsqueeze(1), size=(480, 640), mode="bicubic", align_corners=False
                    ).squeeze().cpu().numpy().astype(np.float32)
                np.savez_compressed(str(cp), pred=pred)
            priors.append(StaticRoomElevationPrior.from_raw_depth_map(pred, bn.K_NYU, rm["h_cam"], rm["n_cam"], is_disparity=is_disp, backend_name=mkey))
        if mod is not None:
            del mod, proc; gc.collect()
        _eval_and_log(prev_k, prev_k, priors)

    # 2. MoGe-2 ViT-S & ViT-L
    os.environ["HF_HOME"] = HF_HOME_MOGE
    from moge.model.v2 import MoGeModel
    for mkey, repo_id, prev_k in [
        ("moge2_vits", "microsoft/moge-2-vits-normal", "MoGe-2 ViT-S H_bg"),
        ("moge2_vitl", "microsoft/moge-2-vitl-normal", "MoGe-2 ViT-L H_bg"),
    ]:
        priors = []
        need_model = any(not (CACHE_DIR / f"{mkey}_{rm['index']}.npz").exists() for rm in rooms)
        mod = None
        if need_model:
            mod = MoGeModel.from_pretrained(repo_id).to("cpu").eval()
        for i, rm in enumerate(rooms):
            cp = CACHE_DIR / f"{mkey}_{rm['index']}.npz"
            if cp.exists():
                d = np.load(str(cp))
                pts, nrm, msk = d["pts"], d["nrm"], d["msk"].astype(bool)
            else:
                img_rgb = cv2.cvtColor(rm["bgr"], cv2.COLOR_BGR2RGB)
                img_t = (torch.from_numpy(img_rgb).to(dtype=torch.float32) / 255.0).permute(2, 0, 1).contiguous()
                with torch.inference_mode():
                    out = mod.infer(img_t, fov_x=fov_x_nyu, resolution_level=5, use_fp16=False)
                pts = out["points"].cpu().numpy().astype(np.float32)
                msk = out["mask"].cpu().numpy().astype(bool) & np.isfinite(pts).all(axis=-1)
                pts = np.clip(np.where(msk[..., None], pts, 0.0), -200.0, 200.0).astype(np.float32)
                nrm = out["normal"].cpu().numpy().astype(np.float32)
                nrm = np.where(np.isfinite(nrm).all(axis=-1)[..., None], nrm, 0.0)
                nn = np.linalg.norm(nrm, axis=-1, keepdims=True)
                nrm = np.where(nn > 1e-6, nrm / np.maximum(nn, 1e-6), 0.0).astype(np.float32)
                np.savez_compressed(str(cp), pts=pts.astype(np.float16), nrm=nrm.astype(np.float16), msk=msk.astype(np.uint8))
            priors.append(StaticRoomElevationPrior.from_point_map_and_normals(pts.astype(np.float32), nrm.astype(np.float32), bn.K_NYU, rm["h_cam"], rm["n_cam"], valid_mask=msk, backend_name=mkey, align_mode="scaleshift3d"))
        if mod is not None:
            del mod; gc.collect()
        _eval_and_log(prev_k, prev_k, priors)

    out_path = EVAL_DIR / "nyuv2_n30_phase_q1_verified.json"
    out_path.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0_all, 2), "n_rooms": N_ROOMS, "comparisons": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE in {time.perf_counter() - t0_all:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()

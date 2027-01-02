"""1-Shot H_bg elevation-prior evaluation, PnP calib_cov, and 4-layer fire-frame check for W4.

STRICT lazy-import contract:
  Zero top-level imports of `torch`, `moge`, `onnxruntime`, `depth_model`,
  `cctv_4layer_pipeline`, or `dsnt_uncertainty`.
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_LOCALIZER_DIR = str(ROOT / "models" / "Depth3D_Localizer")
_TOOLS_DIR = str(ROOT / "tools")
for _p in (str(ROOT), _LOCALIZER_DIR, _TOOLS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from anisotropic_3d_filter import ensure_spd  # noqa: E402
from cctv_geometry_3d import (  # noqa: E402
    CCTVGroundPlaneLocalizer,
    calibrate_from_two_floor_points,
    tilt_from_floor_normal,
)
from conformal_3d_ellipsoid import (  # noqa: E402
    DEFAULT_CONFORMAL_FULLSTACK_PATH,
    MondrianConformal3DCalibrator,
    classify_conformal_stratum,
)
from real_room_calib_geom import (  # noqa: E402
    summarize_group_metrics,
    undistort_image,
)
from static_elevation_prior import StaticRoomElevationPrior  # noqa: E402

DEFAULT_CONFORMAL_V2_PATH = (
    ROOT / "models" / "Depth3D_Localizer" / "weights" / "mondrian_conformal_3d_v2.json"
)
_LAYER1_ONNX_CANDIDATES: Tuple[Path, ...] = (
    ROOT / "experiments" / "cv_book_2d" / "output" / "mixed_int8_models" / "v6_soup_a50_M3_StemAndHeadFP32.onnx",
    ROOT / "experiments" / "cv_book_2d" / "output" / "mixed_int8_models" / "v6_12ep_M3_StemAndHeadFP32.onnx",
    ROOT / "experiments" / "cv_book_2d" / "kaggle_v6_12ep_out" / "v6_v5init_output" / "v6_kd_best.onnx",
    ROOT / "experiments" / "cv_book_2d" / "kaggle_layer3_dataset" / "v6_kd_best_12ep.onnx",
)


def _wrap_angle_rad(diff: float) -> float:
    return math.atan2(math.sin(diff), math.cos(diff))


def _clip_diag_preserve_corr(
    cov: np.ndarray,
    lo: Sequence[float],
    hi: Sequence[float],
) -> np.ndarray:
    c = 0.5 * (np.asarray(cov, dtype=np.float64) + np.asarray(cov, dtype=np.float64).T)
    diag = np.diag(c).copy()
    scale = np.ones_like(diag)
    for i in range(diag.size):
        d = float(diag[i])
        d_safe = max(d, 1e-18)
        d_clip = float(np.clip(d, float(lo[i]), float(hi[i])))
        if d <= 0.0:
            scale[i] = 0.0
            c[i, :] = 0.0
            c[:, i] = 0.0
            c[i, i] = d_clip
        elif d_clip != d:
            scale[i] = math.sqrt(d_clip / d_safe)
    c = (scale[:, None] * c) * scale[None, :]
    for i in range(diag.size):
        c[i, i] = float(np.clip(c[i, i], float(lo[i]), float(hi[i])))
    return 0.5 * (c + c.T)


def compute_calibration_cov_3x3(
    calib: Dict[str, Any],
    K: np.ndarray,
    calib_markers: Sequence[Dict[str, Any]],
    *,
    sigma_click_px: float = 1.0,
    sigma_tape_m: float = 0.03,
    sigma_height_m: float = 0.03,
    dist: Optional[Sequence[float]] = None,
    use_empirical_scale: bool = False,
) -> np.ndarray:
    """Compute (3, 3) SPD calibration covariance in `(pitch_rad, roll_rad, height_m)` units."""
    K_mat = np.asarray(K, dtype=np.float64).reshape(3, 3)
    method = str(calib.get("method", ""))

    if method == "geocalib":
        if calib.get("calib_cov") is not None:
            cov_gc = np.asarray(calib["calib_cov"], dtype=np.float64).reshape(3, 3)
            cov_gc = _clip_diag_preserve_corr(
                cov_gc,
                lo=(1e-10, 1e-10, 1e-8),
                hi=(math.radians(8.0) ** 2, math.radians(8.0) ** 2, 0.65 ** 2),
            )
            return ensure_spd(cov_gc, min_eig=1e-10)
        from geocalib_zero_target import build_geocalib_cov_3x3

        return build_geocalib_cov_3x3(
            sigma_pitch_rad=float(calib.get("sigma_pitch_rad", math.radians(2.5))),
            sigma_roll_rad=float(calib.get("sigma_roll_rad", math.radians(1.5))),
            sigma_f_px=float(calib.get("sigma_f_px", 0.10 * float(K_mat[0, 0]))),
            f_px=float(calib.get("f_px", float(K_mat[0, 0]))),
            height_m=float(calib.get("height_m", float(np.asarray(calib.get("C_w", [0.0, 0.0, 2.0]))[2]))),
            sigma_height_m=float(calib.get("sigma_height_m", sigma_height_m)),
        )

    if method == "2pt_floor_plan":
        used_ids = [str(x) for x in calib.get("calib_markers_used", [])]
        by_id = {str(m["id"]): m for m in calib_markers}
        if len(used_ids) >= 2 and used_ids[0] in by_id and used_ids[1] in by_id:
            m1, m2 = by_id[used_ids[0]], by_id[used_ids[1]]
        else:
            m1, m2 = calib_markers[0], calib_markers[1]
        C_w = np.asarray(calib["C_w"], dtype=np.float64).reshape(3)
        P1 = np.asarray(m1["gt_xyz_m"], dtype=np.float64).reshape(3)
        P2 = np.asarray(m2["gt_xyz_m"], dtype=np.float64).reshape(3)
        d1 = math.hypot(P1[0] - C_w[0], P1[1] - C_w[1])
        d2 = math.hypot(P2[0] - C_w[0], P2[1] - C_w[1])
        d12 = math.hypot(P1[0] - P2[0], P1[1] - P2[1])
        _, _, _, _, _, cov_2pt = calibrate_from_two_floor_points(
            [float(m1["uv_px"][0]), float(m1["uv_px"][1])],
            [float(m2["uv_px"][0]), float(m2["uv_px"][1])],
            K_mat,
            height_m=float(C_w[2]),
            dist1_m=d1,
            dist2_m=d2,
            pair_dist_m=d12,
            slant_dist=False,
            solve_focal=False,
            return_cov=True,
            sigma_tape_m=float(sigma_tape_m),
            sigma_height_m=float(sigma_height_m),
            sigma_click_px=float(sigma_click_px),
        )
        cov = _clip_diag_preserve_corr(
            cov_2pt,
            lo=(1e-10, 1e-10, 1e-8),
            hi=(math.radians(5.0) ** 2, math.radians(5.0) ** 2, 0.5 ** 2),
        )
        return ensure_spd(cov, min_eig=1e-10)

    # PnP covariance via central finite-difference reprojection Jacobian + Implicit Function Theorem
    obj_pts = np.array([m["gt_xyz_m"] for m in calib_markers], dtype=np.float64).reshape(-1, 3)
    img_pts = np.array([m["uv_px"] for m in calib_markers], dtype=np.float64).reshape(-1, 2)
    n_pts = obj_pts.shape[0]
    if n_pts < 4:
        raise ValueError(f"PnP calib_cov requires >= 4 calibration markers, got {n_pts}")

    R_cw0 = np.asarray(calib["R_c_from_w"], dtype=np.float64).reshape(3, 3)
    t_cw0 = np.asarray(calib["t_c_from_w"], dtype=np.float64).reshape(3)
    rvec0, _ = cv2.Rodrigues(R_cw0)
    rv0 = rvec0.reshape(3)

    is_self = bool(calib.get("self_calib", False))
    dist_arr = np.asarray(dist, dtype=np.float64).reshape(-1) if dist is not None else np.zeros(5, dtype=np.float64)
    k1_0 = float(dist_arr[0]) if dist_arr.size >= 1 else 0.0
    use_k1 = bool(is_self and abs(k1_0) > 1e-12)

    cx = float(K_mat[0, 2])
    cy = float(K_mat[1, 2])
    f0 = float(calib.get("self_calib_f_px", K_mat[0, 0]))
    aspect = float(K_mat[1, 1]) / max(float(K_mat[0, 0]), 1e-9)

    if use_k1:
        # theta = [f, k1, rx, ry, rz, tx, ty, tz]
        theta0 = np.array([f0, k1_0, rv0[0], rv0[1], rv0[2], t_cw0[0], t_cw0[1], t_cw0[2]], dtype=np.float64)
        steps = np.array([max(1e-2, 1e-4 * abs(f0)), 1e-4, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5], dtype=np.float64)
        mode = "fk1"
    elif is_self:
        # theta = [f, rx, ry, rz, tx, ty, tz]
        theta0 = np.array([f0, rv0[0], rv0[1], rv0[2], t_cw0[0], t_cw0[1], t_cw0[2]], dtype=np.float64)
        steps = np.array([max(1e-2, 1e-4 * abs(f0)), 1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5], dtype=np.float64)
        mode = "f"
    else:
        # theta = [rx, ry, rz, tx, ty, tz]
        theta0 = np.array([rv0[0], rv0[1], rv0[2], t_cw0[0], t_cw0[1], t_cw0[2]], dtype=np.float64)
        steps = np.array([1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5], dtype=np.float64)
        mode = "pose"

    def _unpack(th: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray]:
        if mode == "fk1":
            f_v = float(th[0])
            K_p = np.array([[f_v, 0.0, cx], [0.0, f_v * aspect, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            d_p = np.array([float(th[1]), 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            return K_p, d_p, th[2:5], th[5:8]
        if mode == "f":
            f_v = float(th[0])
            K_p = np.array([[f_v, 0.0, cx], [0.0, f_v * aspect, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            return K_p, None, th[1:4], th[4:7]
        return K_mat, None, th[0:3], th[3:6]

    obj_3d = obj_pts.reshape(-1, 1, 3)

    def _proj(th: np.ndarray) -> np.ndarray:
        K_p, d_p, rv_p, tv_p = _unpack(th)
        pr, _ = cv2.projectPoints(obj_3d, rv_p.reshape(3, 1), tv_p.reshape(3, 1), K_p, d_p)
        return (pr.reshape(-1, 2) - img_pts).reshape(-1)

    def _geom(th: np.ndarray) -> np.ndarray:
        _, _, rv_p, tv_p = _unpack(th)
        R_p, _ = cv2.Rodrigues(rv_p.reshape(3, 1))
        n_p = R_p[:, 2]
        n_p = n_p / max(float(np.linalg.norm(n_p)), 1e-12)
        pitch_deg, roll_deg = tilt_from_floor_normal(n_p)
        C_w_p = -R_p.T @ tv_p.reshape(3)
        return np.array([math.radians(pitch_deg), math.radians(roll_deg), float(C_w_p[2])], dtype=np.float64)

    p = theta0.size
    m_res = 2 * n_pts
    J_r = np.zeros((m_res, p), dtype=np.float64)
    G = np.zeros((3, p), dtype=np.float64)

    for j in range(p):
        h = float(steps[j])
        tp = theta0.copy()
        tm = theta0.copy()
        tp[j] += h
        tm[j] -= h
        J_r[:, j] = (_proj(tp) - _proj(tm)) / (2.0 * h)
        gp = _geom(tp)
        gm = _geom(tm)
        G[0, j] = _wrap_angle_rad(float(gp[0] - gm[0])) / (2.0 * h)
        G[1, j] = _wrap_angle_rad(float(gp[1] - gm[1])) / (2.0 * h)
        G[2, j] = float(gp[2] - gm[2]) / (2.0 * h)

    sig2 = float(sigma_click_px) ** 2
    if use_empirical_scale:
        r0 = _proj(theta0)
        dof = max(1, m_res - p)
        s_res2 = float(np.sum(r0 * r0)) / float(dof)
        sig2 = max(sig2, s_res2)

    H_info = (J_r.T @ J_r) + 1e-8 * np.eye(p, dtype=np.float64)
    Sigma_theta = sig2 * np.linalg.inv(H_info)
    cov = G @ Sigma_theta @ G.T
    cov = _clip_diag_preserve_corr(
        cov,
        lo=(1e-10, 1e-10, 1e-8),
        hi=(math.radians(5.0) ** 2, math.radians(5.0) ** 2, 0.5 ** 2),
    )
    return ensure_spd(cov, min_eig=1e-10)


MOGE2_MODEL_ALIASES: Dict[str, Tuple[str, str]] = {
    "vits": ("microsoft/moge-2-vits-normal", "MoGe-2-ViT-S-Normal"),
    "vitb": ("microsoft/moge-2-vitb-normal", "MoGe-2-ViT-B-Normal"),
    "vitl": ("microsoft/moge-2-vitl-normal", "MoGe-2-ViT-L-Normal"),
}


def resolve_moge2_model_id(model_spec: str) -> Tuple[str, str]:
    """Resolve short alias (`vits`/`vitb`/`vitl`) or custom HF repo ID to `(hf_repo_id, backend_label)`."""
    raw = str(model_spec or "vits").strip()
    key = raw.lower()
    if key in MOGE2_MODEL_ALIASES:
        return MOGE2_MODEL_ALIASES[key]
    return raw, raw.split("/")[-1]


def build_prior_moge2(
    img_undist_bgr: np.ndarray,
    K: np.ndarray,
    h_cam: float,
    n_cam: np.ndarray,
    *,
    model_id: str = "vits",
    resolution_level: int = 5,
    device: str = "cpu",
    hf_home: str = r"D:\LAB\.hf_cache",
    save_path: Optional[str | Path] = None,
) -> Tuple[StaticRoomElevationPrior, float]:
    """Run 1-shot MoGe-2 (ViT-S/B/L) Normal inference and build a ScaleShift3D+R_nrm H_bg prior."""
    os.environ.setdefault("HF_HOME", str(hf_home))
    import torch
    from moge.model.v2 import MoGeModel

    hf_id, backend_label = resolve_moge2_model_id(model_id)
    H, W = img_undist_bgr.shape[:2]
    K_mat = np.asarray(K, dtype=np.float64).reshape(3, 3)
    fx = float(K_mat[0, 0])
    fov_x_deg = 2.0 * math.degrees(math.atan(W / (2.0 * fx)))

    model = MoGeModel.from_pretrained(hf_id).to(device)
    model.eval()

    img_rgb = cv2.cvtColor(img_undist_bgr, cv2.COLOR_BGR2RGB)
    img_t = torch.from_numpy(img_rgb).to(device=device, dtype=torch.float32) / 255.0
    img_t = img_t.permute(2, 0, 1).contiguous()

    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.infer(
            img_t,
            fov_x=fov_x_deg,
            resolution_level=int(resolution_level),
            use_fp16=(device != "cpu"),
        )
    infer_time_sec = float(time.perf_counter() - t0)

    pts = out["points"].detach().cpu().numpy().astype(np.float32)
    msk = out["mask"].detach().cpu().numpy().astype(bool)
    nrm_t = out.get("normal")
    if nrm_t is not None:
        nrm = nrm_t.detach().cpu().numpy().astype(np.float32)
    else:
        nrm = np.zeros_like(pts, dtype=np.float32)

    bad = ~np.isfinite(pts).all(axis=-1)
    msk = msk & (~bad)
    pts = np.where(msk[..., None], pts, 0.0)
    pts = np.clip(pts, -200.0, 200.0).astype(np.float32)

    nrm_bad = ~np.isfinite(nrm).all(axis=-1)
    nrm = np.where(nrm_bad[..., None], 0.0, nrm)
    nrm_norm = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = np.where(nrm_norm > 1e-6, nrm / np.maximum(nrm_norm, 1e-6), 0.0).astype(np.float32)

    prior = StaticRoomElevationPrior.from_point_map_and_normals(
        pts,
        nrm,
        K_mat,
        float(h_cam),
        np.asarray(n_cam, dtype=np.float64),
        valid_mask=msk,
        backend_name=backend_label,
        align_mode="scaleshift3d",
    )
    if save_path is not None:
        prior.save(save_path)
    return prior, infer_time_sec


def build_prior_depthart(
    img_undist_bgr: np.ndarray,
    K: np.ndarray,
    h_cam: float,
    n_cam: np.ndarray,
    *,
    encoder: str = "MNV4-S",
    device: str = "cpu",
    save_path: Optional[str | Path] = None,
) -> Tuple[StaticRoomElevationPrior, float]:
    """Run 1-shot DepthART disparity inference and build a plane-aware H_bg prior."""
    from depth_model import DepthBackend

    backend = DepthBackend(prefer="depthart", depthart_encoder=encoder, device=device)
    backend.load()

    t0 = time.perf_counter()
    disp = backend.infer_bgr(img_undist_bgr)
    infer_time_sec = float(time.perf_counter() - t0)

    prior = StaticRoomElevationPrior.from_raw_depth_map(
        disp,
        np.asarray(K, dtype=np.float64).reshape(3, 3),
        float(h_cam),
        np.asarray(n_cam, dtype=np.float64),
        is_disparity=True,
        backend_name=f"DepthART-{encoder}",
        build_plane_instances=True,
    )
    if save_path is not None:
        prior.save(save_path)
    return prior, infer_time_sec


def _resolve_conformal_path(conformal_json_path: Optional[str | Path]) -> Path:
    if conformal_json_path is not None:
        p = Path(conformal_json_path)
        if p.exists():
            return p
    if DEFAULT_CONFORMAL_V2_PATH.exists():
        return DEFAULT_CONFORMAL_V2_PATH
    return Path(DEFAULT_CONFORMAL_FULLSTACK_PATH)


def _resolve_layer1_onnx(layer1_onnx_path: Optional[str | Path]) -> Path:
    if layer1_onnx_path is not None:
        p = Path(layer1_onnx_path)
        if p.exists():
            return p
        raise FileNotFoundError(f"Layer 1 ONNX model not found: {p}")
    for cand in _LAYER1_ONNX_CANDIDATES:
        if cand.exists():
            return cand
    raise FileNotFoundError(
        "No Layer 1 FlameFoot ONNX checkpoint found. Pass `layer1_onnx_path` explicitly."
    )


def evaluate_hbg_on_markers(
    prior: StaticRoomElevationPrior,
    calib: Dict[str, Any],
    K: np.ndarray,
    primary_eval: Dict[str, Any],
    calib_markers: Sequence[Dict[str, Any]],
    *,
    infer_time_sec: float = 0.0,
    conformal_json_path: Optional[str | Path] = None,
    sigma_click_px: float = 1.0,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Evaluate standalone Branch 1A (zero z_meas!) H_bg localization and camera-frame 3D Conformal ellipsoids."""
    K_mat = np.asarray(K, dtype=np.float64).reshape(3, 3)
    C_w = np.asarray(calib["C_w"], dtype=np.float64).reshape(3)
    n_cam = np.asarray(calib["n_cam"], dtype=np.float64).reshape(3)
    R_w_from_c = np.asarray(calib["R_w_from_c"], dtype=np.float64).reshape(3, 3)
    R_c_from_w = np.asarray(calib["R_c_from_w"], dtype=np.float64).reshape(3, 3)
    t_c_from_w = np.asarray(calib["t_c_from_w"], dtype=np.float64).reshape(3)

    calib_cov = compute_calibration_cov_3x3(
        calib, K_mat, calib_markers, sigma_click_px=float(sigma_click_px)
    )
    conf_path = _resolve_conformal_path(conformal_json_path)
    cal = MondrianConformal3DCalibrator.load_json(conf_path)

    loc = CCTVGroundPlaneLocalizer(
        height_m=float(C_w[2]),
        K=K_mat,
        n_cam=n_cam,
        min_grazing_cos=1e-4,
        lifting_head=None,
        elevation_prior=prior,
        calib_cov=calib_cov,
        conformal_calibrator=cal,
        conformal_alpha=float(alpha),
        use_fullstack_cov=True,
    )
    cov_2d_click = np.diag([float(sigma_click_px) ** 2, float(sigma_click_px) ** 2])

    per_marker: List[Dict[str, Any]] = []
    h_errs_all: List[float] = []
    h_errs_fl: List[float] = []
    h_errs_el: List[float] = []
    elev_cls_correct = 0
    elev_cls_total = 0
    conf_hits_all: List[bool] = []
    conf_vols_all: List[float] = []
    conf_by_stratum: Dict[str, List[Tuple[bool, float]]] = {}

    for r in primary_eval["per_marker"]:
        u, v = float(r["uv_undist"][0]), float(r["uv_undist"][1])
        gt_w = np.asarray(r["gt_xyz_m"], dtype=np.float64).reshape(3)
        z_meas = float(r["z_meas_m"])
        surf_group = str(r["surface_group"])

        res = loc.localize(
            u,
            v,
            use_temporal_filter=False,
            cov_2d_px=cov_2d_click,
        )
        pq = prior.query(u, v, cov_2d_px=cov_2d_click)

        if res is not None and res.xyz_cam is not None:
            pred_w = C_w + R_w_from_c @ np.asarray(res.xyz_cam, dtype=np.float64).reshape(3)
            err_3d = float(np.linalg.norm(pred_w - gt_w))
            z_elev_pred = float(res.z_elev_m)
            abs_h_err = abs(z_elev_pred - z_meas)
            is_elev_pred = bool(z_elev_pred >= float(prior.elev_floor_thr_m) or res.source != "floor_geom")
            is_elev_gt = bool(surf_group == "elevated" or z_meas >= float(prior.elev_floor_thr_m))

            h_errs_all.append(abs_h_err)
            if surf_group == "elevated":
                h_errs_el.append(abs_h_err)
            else:
                h_errs_fl.append(abs_h_err)
            elev_cls_total += 1
            if is_elev_pred == is_elev_gt:
                elev_cls_correct += 1

            stratum_3bin = classify_conformal_stratum(
                res.source,
                z_elev_m=z_elev_pred,
                prior_confidence=float(pq.confidence),
                elev_prob=float(res.elev_prob),
            )
            ell = res.conformal_ellipsoid
            if ell is None and res.cov_3d_m is not None:
                ell = cal.predict_ellipsoid(res.xyz_cam, res.cov_3d_m, stratum_3bin, alpha=float(alpha))

            gt_cam = R_c_from_w @ gt_w + t_c_from_w
            if ell is not None:
                conf_hit = bool(ell.contains(gt_cam))
                conf_vol = float(ell.volume_m3)
                semi_axes = [float(a) for a in ell.semi_axes_m]
                conf_hits_all.append(conf_hit)
                conf_vols_all.append(conf_vol)
                conf_by_stratum.setdefault(stratum_3bin, []).append((conf_hit, conf_vol))
            else:
                conf_hit = None
                conf_vol = None
                semi_axes = None

            per_marker.append(
                {
                    "id": str(r["id"]),
                    "surface_group": surf_group,
                    "surface_label": str(r.get("surface_label", surf_group)),
                    "z_meas_m": z_meas,
                    "gt_xyz_m": [float(x) for x in gt_w],
                    "localized": True,
                    "pred_xyz_hbg_m": [float(x) for x in pred_w],
                    "err_3d_hbg_m": err_3d,
                    "z_elev_hbg_m": z_elev_pred,
                    "abs_h_bg_err_m": abs_h_err,
                    "h_bg_raw_m": float(pq.z_elev_m),
                    "prior_conf": float(pq.confidence),
                    "plane_id": int(pq.plane_id),
                    "horiz_cos": float(pq.horiz_cos),
                    "snapped_up_px": int(pq.snapped_up_px),
                    "source": str(res.source),
                    "is_elevated_pred": is_elev_pred,
                    "stratum_3bin": stratum_3bin,
                    "conformal_hit": conf_hit,
                    "conformal_volume_m3": conf_vol,
                    "conformal_semi_axes_m": semi_axes,
                }
            )
        else:
            per_marker.append(
                {
                    "id": str(r["id"]),
                    "surface_group": surf_group,
                    "surface_label": str(r.get("surface_label", surf_group)),
                    "z_meas_m": z_meas,
                    "gt_xyz_m": [float(x) for x in gt_w],
                    "localized": False,
                    "pred_xyz_hbg_m": None,
                    "err_3d_hbg_m": None,
                    "z_elev_hbg_m": None,
                    "abs_h_bg_err_m": None,
                    "h_bg_raw_m": float(pq.z_elev_m),
                    "prior_conf": float(pq.confidence),
                    "plane_id": int(pq.plane_id),
                    "horiz_cos": float(pq.horiz_cos),
                    "snapped_up_px": int(pq.snapped_up_px),
                    "source": "unlocalized",
                    "is_elevated_pred": False,
                    "stratum_3bin": None,
                    "conformal_hit": None,
                    "conformal_volume_m3": None,
                    "conformal_semi_axes_m": None,
                }
            )

    def _mean_or_none(vals: List[float]) -> Optional[float]:
        return float(np.mean(vals)) if vals else None

    per_stratum_summary: Dict[str, Dict[str, Any]] = {}
    for s_key, pairs in sorted(conf_by_stratum.items()):
        hits = [h for h, _ in pairs]
        vols = [v for _, v in pairs]
        per_stratum_summary[s_key] = {
            "n": len(pairs),
            "n_hit": int(sum(hits)),
            "coverage_pct": float(100.0 * sum(hits) / len(hits)),
            "mean_volume_m3": float(np.mean(vols)),
            "median_volume_m3": float(np.median(vols)),
        }

    return {
        "prior_quality": {
            "backend_name": str(prior.backend_name),
            "alignment_mode": str(prior.alignment_mode),
            "floor_inlier_ratio": float(prior.floor_inlier_ratio),
            "floor_rel_mae": float(prior.floor_rel_mae),
            "fit_scale_a": float(prior.fit_scale_a),
            "fit_shift_b": float(prior.fit_shift_b),
            "fit_power_gamma": float(prior.fit_power_gamma),
            "floor_signed_bias": float(prior.floor_signed_bias),
            "has_clean_far_floor_alignment": bool(prior.has_clean_far_floor_alignment),
            "n_plane_instances": len(prior.plane_instances),
            "infer_time_sec": float(infer_time_sec),
        },
        "calib_cov_3x3": [[float(x) for x in row] for row in calib_cov],
        "calib_std_pitch_deg": float(math.degrees(math.sqrt(max(0.0, float(calib_cov[0, 0]))))),
        "calib_std_roll_deg": float(math.degrees(math.sqrt(max(0.0, float(calib_cov[1, 1]))))),
        "calib_std_h_m": float(math.sqrt(max(0.0, float(calib_cov[2, 2])))),
        "conformal_file": str(conf_path.name),
        "per_marker": per_marker,
        "summary": summarize_group_metrics(per_marker, err_key="err_3d_hbg_m", loc_key="localized"),
        "h_bg_mae_m": {
            "all": _mean_or_none(h_errs_all),
            "floor": _mean_or_none(h_errs_fl),
            "elevated": _mean_or_none(h_errs_el),
        },
        "elev_cls_acc_pct": float(100.0 * elev_cls_correct / elev_cls_total) if elev_cls_total > 0 else None,
        "conformal_summary": {
            "alpha": float(alpha),
            "target_coverage_pct": float(100.0 * (1.0 - float(alpha))),
            "n": len(conf_hits_all),
            "n_hit": int(sum(conf_hits_all)),
            "coverage_pct": float(100.0 * sum(conf_hits_all) / len(conf_hits_all)) if conf_hits_all else None,
            "mean_volume_m3": _mean_or_none(conf_vols_all),
            "median_volume_m3": float(np.median(conf_vols_all)) if conf_vols_all else None,
            "per_stratum": per_stratum_summary,
        },
    }


def evaluate_fire_frame_4layer(
    fire_img_bgr: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    calib: Dict[str, Any],
    *,
    elevation_prior: Optional[StaticRoomElevationPrior] = None,
    calib_cov: Optional[np.ndarray] = None,
    conformal_json_path: Optional[str | Path] = None,
    fire_gt_xyz_m: Optional[Sequence[float]] = None,
    layer1_onnx_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Run the full 4-layer CCTV pipeline on a real fire frame (undistorted under K, dist)."""
    from cctv_4layer_pipeline import (
        CameraCalibrationProfile,
        FireCCTV4LayerPipeline,
        Layer4Config,
    )
    from dsnt_uncertainty import DEFAULT_DSNT_PW_ONNX, DSNTUncertaintyEstimator

    K_mat = np.asarray(K, dtype=np.float64).reshape(3, 3)
    dist_vec = np.asarray(dist, dtype=np.float64).reshape(-1)
    fire_undist = undistort_image(fire_img_bgr, K_mat, dist_vec) if float(np.linalg.norm(dist_vec)) > 1e-12 else fire_img_bgr

    C_w = np.asarray(calib["C_w"], dtype=np.float64).reshape(3)
    n_cam = np.asarray(calib["n_cam"], dtype=np.float64).reshape(3)
    R_c_from_w = np.asarray(calib["R_c_from_w"], dtype=np.float64).reshape(3, 3)
    t_c_from_w = np.asarray(calib["t_c_from_w"], dtype=np.float64).reshape(3)
    ccov = np.asarray(calib_cov, dtype=np.float64).reshape(3, 3) if calib_cov is not None else None

    cam_profile = CameraCalibrationProfile(
        K=K_mat,
        height_m=float(C_w[2]),
        pitch_deg=float(calib.get("pitch_deg", 20.0)),
        roll_deg=float(calib.get("roll_deg", 0.0)),
        n_cam=n_cam,
        R_world_to_camera=R_c_from_w,
        camera_position=C_w,
        dist_coeffs=None,
        calib_cov=ccov,
    )
    onnx_path = _resolve_layer1_onnx(layer1_onnx_path)
    conf_path = _resolve_conformal_path(conformal_json_path)
    dsnt_est = DSNTUncertaintyEstimator(DEFAULT_DSNT_PW_ONNX, refine_blend=1.0) if DEFAULT_DSNT_PW_ONNX.exists() else None
    l4_cfg = Layer4Config(
        min_hits=1,
        enable_static_filter=False,
        calib_cov=ccov,
    )

    pipe = FireCCTV4LayerPipeline(
        onnx_path=onnx_path,
        camera=cam_profile,
        elevation_prior=elevation_prior,
        foreground_gate=None,
        dsnt_estimator=dsnt_est,
        layer4_cfg=l4_cfg,
        adaptive_cfg=None,
        conformal_calibrator_path=conf_path,
    )

    t0 = time.perf_counter()
    outputs = pipe.process_frame(fire_undist)
    infer_ms = float((time.perf_counter() - t0) * 1000.0)

    gt_w = np.asarray(fire_gt_xyz_m, dtype=np.float64).reshape(3) if fire_gt_xyz_m is not None else None
    gt_cam = (R_c_from_w @ gt_w + t_c_from_w) if gt_w is not None else None
    floor_loc = CCTVGroundPlaneLocalizer(height_m=float(C_w[2]), K=K_mat, n_cam=n_cam, min_grazing_cos=1e-4)
    R_w_from_c = R_c_from_w.T

    tracks: List[Dict[str, Any]] = []
    for out in outputs:
        det = out.detection
        loc3d = out.location_3d
        xyz_w = [float(x) for x in out.xyz_world] if out.xyz_world is not None else None
        rec: Dict[str, Any] = {
            "track_id": int(out.track_id),
            "route": str(out.route),
            "alert": bool(out.alert),
            "conf": float(det.conf) if det is not None else None,
            "box_xyxy": [float(v) for v in det.box_xyxy] if det is not None else None,
            "kpt_uv": [float(det.kx), float(det.ky)] if det is not None else None,
            "xyz_world_m": xyz_w,
            "source": str(loc3d.source) if loc3d is not None else None,
            "z_elev_m": float(loc3d.z_elev_m) if loc3d is not None else None,
            "elev_prob": float(loc3d.elev_prob) if loc3d is not None else None,
            "conformal_volume_m3": (
                float(loc3d.conformal_ellipsoid.volume_m3)
                if (loc3d is not None and loc3d.conformal_ellipsoid is not None)
                else None
            ),
            "err_3d_m": None,
            "err_3d_floor_Z0_m": None,
            "conformal_hit": None,
        }
        if gt_w is not None and out.xyz_world is not None:
            rec["err_3d_m"] = float(np.linalg.norm(np.asarray(out.xyz_world, dtype=np.float64) - gt_w))
        if gt_w is not None and det is not None:
            xyz_fl, _ = floor_loc.intersect_floor(float(det.kx), float(det.ky))
            if xyz_fl is not None:
                pred_fl_w = C_w + R_w_from_c @ xyz_fl
                rec["err_3d_floor_Z0_m"] = float(np.linalg.norm(pred_fl_w - gt_w))
        if gt_cam is not None and loc3d is not None and loc3d.conformal_ellipsoid is not None:
            rec["conformal_hit"] = bool(loc3d.conformal_ellipsoid.contains(gt_cam))
        tracks.append(rec)

    return {
        "layer1_onnx": str(onnx_path.name),
        "conformal_file": str(conf_path.name),
        "has_elevation_prior": bool(elevation_prior is not None),
        "fire_gt_xyz_m": [float(x) for x in gt_w] if gt_w is not None else None,
        "infer_ms": infer_ms,
        "n_tracks": len(tracks),
        "tracks": tracks,
    }


def _parse_box_spec(box: Dict[str, Any]) -> Tuple[float, float, float, float, float]:
    """Parse flexible box dict into (xmin, xmax, ymin, ymax, height_m)."""
    h_val = float(box.get("z", box.get("height_m", box.get("z_top_m", 0.75))))
    if "corners_w" in box:
        pts = np.asarray(box["corners_w"], dtype=np.float64)
        return (
            float(np.min(pts[:, 0])),
            float(np.max(pts[:, 0])),
            float(np.min(pts[:, 1])),
            float(np.max(pts[:, 1])),
            h_val,
        )
    if "xy_center" in box:
        cx, cy = float(box["xy_center"][0]), float(box["xy_center"][1])
        sx, sy = float(box.get("size_xy", (0.8, 0.8))[0]), float(box.get("size_xy", (0.8, 0.8))[1])
        return cx - 0.5 * sx, cx + 0.5 * sx, cy - 0.5 * sy, cy + 0.5 * sy, h_val
    if "xy_bounds" in box:
        b = box["xy_bounds"]
        return float(b[0]), float(b[1]), float(b[2]), float(b[3]), h_val
    raise ValueError(f"Unsupported box spec keys: {sorted(box.keys())}")


def build_synthetic_hbg_selftest_priors(
    K: np.ndarray,
    R_cw: np.ndarray,
    t_cw: np.ndarray,
    C_w: np.ndarray,
    image_size: Tuple[int, int],
    boxes_spec: Sequence[Dict[str, Any]],
    seed: int = 20261231,
) -> Tuple[StaticRoomElevationPrior, StaticRoomElevationPrior]:
    """Pure-NumPy synthetic room generator (<0.3 s) producing MoGe-2-style and DepthART-style priors."""
    rng = np.random.default_rng(int(seed))
    W, H = int(image_size[0]), int(image_size[1])
    K_mat = np.asarray(K, dtype=np.float64).reshape(3, 3)
    R_c = np.asarray(R_cw, dtype=np.float64).reshape(3, 3)
    t_c = np.asarray(t_cw, dtype=np.float64).reshape(3)
    C_vec = np.asarray(C_w, dtype=np.float64).reshape(3)
    R_wc = R_c.T
    n_cam = R_c[:, 2] / max(float(np.linalg.norm(R_c[:, 2])), 1e-12)
    h_cam = float(C_vec[2])

    fx, fy, cx, cy = float(K_mat[0, 0]), float(K_mat[1, 1]), float(K_mat[0, 2]), float(K_mat[1, 2])
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    ray_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1)
    dir_w = np.einsum("ij,hwj->hwi", R_wc, ray_c)

    # Start with floor plane Z_w = 0
    z_far = 16.0
    dz_w = dir_w[..., 2]
    t_hit = np.where(dz_w < -1e-4, -C_vec[2] / np.where(dz_w < -1e-4, dz_w, -1.0), z_far)
    t_hit = np.clip(t_hit, 0.2, z_far)
    n_w = np.zeros((H, W, 3), dtype=np.float64)
    n_w[..., 2] = 1.0

    # Ray-cast elevated axis-aligned boxes (front-most hit wins)
    for box in boxes_spec:
        x0, x1, y0, y1, bh = _parse_box_spec(box)
        if bh <= 0.0:
            continue
        # Top face: Z_w = bh
        t_top = (bh - C_vec[2]) / np.where(np.abs(dz_w) > 1e-6, dz_w, 1e-6)
        px = C_vec[0] + t_top * dir_w[..., 0]
        py = C_vec[1] + t_top * dir_w[..., 1]
        hit_top = (dz_w < -1e-4) & (t_top > 0.2) & (t_top < t_hit) & (px >= x0) & (px <= x1) & (py >= y0) & (py <= y1)
        t_hit = np.where(hit_top, t_top, t_hit)
        n_w = np.where(hit_top[..., None], np.array([0.0, 0.0, 1.0]), n_w)

        # Side faces (vertical planes)
        for axis, bound, n_vec in (
            (0, x0, np.array([-1.0, 0.0, 0.0])),
            (0, x1, np.array([1.0, 0.0, 0.0])),
            (1, y0, np.array([0.0, -1.0, 0.0])),
            (1, y1, np.array([0.0, 1.0, 0.0])),
        ):
            d_ax = dir_w[..., axis]
            t_side = (bound - C_vec[axis]) / np.where(np.abs(d_ax) > 1e-6, d_ax, 1e-6)
            p_hit = C_vec + t_side[..., None] * dir_w
            in_z = (p_hit[..., 2] >= 0.0) & (p_hit[..., 2] <= bh)
            in_other = (
                (p_hit[..., 1] >= y0) & (p_hit[..., 1] <= y1)
                if axis == 0
                else (p_hit[..., 0] >= x0) & (p_hit[..., 0] <= x1)
            )
            hit_s = (t_side > 0.2) & (t_side < t_hit) & in_z & in_other
            t_hit = np.where(hit_s, t_side, t_hit)
            n_w = np.where(hit_s[..., None], n_vec, n_w)

    # Exact camera-frame 3D point map & unit normals
    pts_gt = t_hit[..., None] * ray_c
    nrm_gt = np.einsum("ij,hwj->hwi", R_c, n_w)
    msk = (t_hit < z_far - 0.1) & (pts_gt[..., 2] > 0.25)

    # 1) MoGe-2-style prior: ScaleShift3D + slight normal drift + Gaussian depth noise
    scale_true = 1.37
    shift_c = np.array([0.08, -0.05, 0.24], dtype=np.float64)
    tilt_ax = np.array([0.012, -0.010, 0.0], dtype=np.float64)
    R_drift, _ = cv2.Rodrigues(tilt_ax)
    pts_moge = (pts_gt / scale_true) + shift_c[None, None, :] + rng.normal(0.0, 0.008, pts_gt.shape)
    nrm_moge = np.einsum("ij,hwj->hwi", R_drift, nrm_gt) + rng.normal(0.0, 0.015, nrm_gt.shape)
    nrm_len = np.linalg.norm(nrm_moge, axis=-1, keepdims=True)
    nrm_moge = nrm_moge / np.maximum(nrm_len, 1e-8)

    prior_moge = StaticRoomElevationPrior.from_point_map_and_normals(
        pts_moge.astype(np.float32),
        nrm_moge.astype(np.float32),
        K_mat,
        h_cam,
        n_cam,
        valid_mask=msk,
        backend_name="Synth-MoGe2-ScaleShift3D",
        align_mode="scaleshift3d",
    )

    # 2) DepthART-style prior: affine-transformed noisy inverse-depth disparity
    inv_z = 1.0 / np.clip(pts_gt[..., 2], 0.25, 40.0)
    disp = 2.4 * inv_z + 0.18 + rng.normal(0.0, 0.008, inv_z.shape)
    prior_depthart = StaticRoomElevationPrior.from_raw_depth_map(
        disp.astype(np.float32),
        K_mat,
        h_cam,
        n_cam,
        is_disparity=True,
        backend_name="Synth-DepthART-Disp",
        build_plane_instances=True,
    )
    return prior_moge, prior_depthart

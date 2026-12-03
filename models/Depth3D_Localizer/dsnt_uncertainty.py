"""
Closed-Loop 2D Keypoint Uncertainty Extractor from DSNT Probability Heatmap
=========================================================================
Wraps `v6_dsnt_refiner.onnx` (1.4 MB, ~4 ms CPU, pure ONNX Runtime + NumPy) to extract
not only sub-pixel coordinates (mu_u, mu_v), but the FULL 2x2 anisotropic spatial covariance
matrix Sigma_2D in full-image pixel units:

    Sigma_2D = s_cal^2 * Cov_P(u, v) + lambda_dis * d d^T + sigma_min^2 I_2

where:
  - Cov_P(u, v) is the exact second central moment of the 32x32 softmax probability map P(i, j),
  - d = (mu_u - kx, mu_v - ky) is the Pose26 vs DSNT cross-head disagreement vector,
  - Sigma_2D propagates directly through the Layer 3 analytical 3x2 Jacobian:
        Sigma_3D = J @ Sigma_2D @ J.T
    to drive uncertainty-aware elevated-fire fusion and precision-weighted Layer 4 filtering!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort

DEFAULT_DSNT_ONNX = (
    Path(__file__).resolve().parents[2]
    / "experiments"
    / "cv_book_2d"
    / "kaggle_v6_out"
    / "v6_output"
    / "v6_dsnt_refiner.onnx"
)


@dataclass
class DSNTUncertaintyResult:
    """2D FlameFoot probability moments & heteroscedastic covariance in full-frame pixel units."""
    mu_u: float
    mu_v: float
    cov_2d_px: np.ndarray          # (2, 2) symmetric PSD covariance matrix [[var_u, cov_uv], [cov_uv, var_v]]
    sigma_u_px: float
    sigma_v_px: float
    corr_uv: float
    peak_prob: float
    entropy_norm: float            # Normalized Shannon entropy in [0, 1] (0 = Dirac peak, 1 = uniform)
    disagreement_px: float         # ||(mu_u, mu_v) - (kx, ky)||
    refined_xy: Tuple[float, float]
    refinement_applied: bool


def compute_heatmap_covariance_px(
    heatmap_hw: np.ndarray,
    roi_bounds: Tuple[int, int, int, int],
    kx: float,
    ky: float,
    calib_scale: float = 0.60,
    disagreement_weight: float = 0.25,
    sigma_min_px: float = 1.5,
    sigma_max_px: float = 45.0,
) -> Tuple[float, float, np.ndarray, float, float]:
    """
    Pure-NumPy exact 2D moment & covariance extraction from any normalized (H_m, W_m) heatmap.
    Returns (mu_u, mu_v, cov_2d_px, entropy_norm, disagreement_px).
    """
    left, top, right, bottom = roi_bounds
    rw = max(1.0, float(right - left))
    rh = max(1.0, float(bottom - top))

    P = np.asarray(heatmap_hw, dtype=np.float64)
    if P.ndim == 3:
        P = P[0]
    P = np.maximum(P, 0.0)
    s = float(P.sum())
    if s <= 1e-12:
        # Degenerate uniform fallback
        P = np.full_like(P, 1.0 / P.size)
    else:
        P = P / s

    Hm, Wm = P.shape
    # Cell centers matching DSNT normalized grid in [0, 1]
    xs = left + ((np.arange(Wm, dtype=np.float64) + 0.5) / Wm) * rw
    ys = top + ((np.arange(Hm, dtype=np.float64) + 0.5) / Hm) * rh
    xx, yy = np.meshgrid(xs, ys)

    mu_u = float(np.sum(P * xx))
    mu_v = float(np.sum(P * yy))

    du = xx - mu_u
    dv = yy - mu_v
    var_u = float(np.sum(P * du * du))
    var_v = float(np.sum(P * dv * dv))
    cov_uv = float(np.sum(P * du * dv))

    # Normalized Shannon entropy in [0, 1]
    nz = P > 1e-12
    ent = -float(np.sum(P[nz] * np.log(P[nz])))
    ent_norm = float(np.clip(ent / math.log(P.size), 0.0, 1.0))

    # Cross-head disagreement vector d = (mu - k_pose)
    dx = mu_u - float(kx)
    dy = mu_v - float(ky)
    dis_px = float(math.hypot(dx, dy))

    sc2 = float(calib_scale) ** 2
    lam = float(disagreement_weight)
    min2 = float(sigma_min_px) ** 2
    max2 = float(sigma_max_px) ** 2

    c_uu = min(max2, sc2 * var_u + lam * dx * dx + min2)
    c_vv = min(max2, sc2 * var_v + lam * dy * dy + min2)
    c_uv_raw = sc2 * cov_uv + lam * dx * dy
    # Enforce strict positive semi-definiteness (|corr| <= 0.95)
    max_cov = 0.95 * math.sqrt(c_uu * c_vv)
    c_uv = float(np.clip(c_uv_raw, -max_cov, max_cov))

    cov_2d = np.array([[c_uu, c_uv], [c_uv, c_vv]], dtype=np.float64)
    return mu_u, mu_v, cov_2d, ent_norm, dis_px


class DSNTUncertaintyEstimator:
    """
    Pure ONNX Runtime wrapper for `v6_dsnt_refiner.onnx` outputting full 2x2 pixel covariance
    Sigma_2D (for Layer 3-4 Jacobian uncertainty propagation) + optional sub-pixel refinement.
    """

    def __init__(
        self,
        onnx_path: Path | str = DEFAULT_DSNT_ONNX,
        crop_size: int = 128,
        pad_ratio: float = 0.30,
        calib_scale: float = 0.60,
        disagreement_weight: float = 0.25,
        sigma_min_px: float = 1.5,
        sigma_max_px: float = 45.0,
        refine_blend: float = 0.0,        # 0.0 = pure uncertainty sidecar (preserves exact Layer-1 coords!)
        min_peak_for_refine: float = 0.03,
        max_shift_for_refine_px: float = 35.0,
        num_threads: int = 2,
    ):
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = num_threads
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.crop_size = int(crop_size)
        self.pad_ratio = float(pad_ratio)
        self.calib_scale = float(calib_scale)
        self.disagreement_weight = float(disagreement_weight)
        self.sigma_min_px = float(sigma_min_px)
        self.sigma_max_px = float(sigma_max_px)
        self.refine_blend = float(refine_blend)
        self.min_peak_for_refine = float(min_peak_for_refine)
        self.max_shift_for_refine_px = float(max_shift_for_refine_px)

    @staticmethod
    def roi_bounds(
        width: int,
        height: int,
        box_xyxy: Sequence[float],
        pad: float = 0.30,
    ) -> Optional[Tuple[int, int, int, int]]:
        x1, y1, x2, y2 = [float(v) for v in box_xyxy]
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        side = max(max(bw, bh) * (1.0 + 2.0 * pad), 48.0)
        left = max(0, int(round(cx - 0.5 * side)))
        top = max(0, int(round(cy - 0.5 * side)))
        right = min(width, int(round(cx + 0.5 * side)))
        bottom = min(height, int(round(cy + 0.5 * side)))
        return (left, top, right, bottom) if (right > left + 4 and bottom > top + 4) else None

    def estimate(
        self,
        img_bgr: np.ndarray,
        box_xyxy: Sequence[float],
        kx: float,
        ky: float,
    ) -> Optional[DSNTUncertaintyResult]:
        if img_bgr is None or img_bgr.size == 0:
            return None
        H, W = img_bgr.shape[:2]
        bounds = self.roi_bounds(W, H, box_xyxy, pad=self.pad_ratio)
        if bounds is None:
            return None
        left, top, right, bottom = bounds
        crop = cv2.resize(img_bgr[top:bottom, left:right], (self.crop_size, self.crop_size), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        chw = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]

        coords, heatmap, peak = self.sess.run(None, {self.input_name: chw})
        peak_prob = float(peak[0])
        mu_u, mu_v, cov_2d, ent_norm, dis_px = compute_heatmap_covariance_px(
            heatmap_hw=heatmap,
            roi_bounds=bounds,
            kx=kx,
            ky=ky,
            calib_scale=self.calib_scale,
            disagreement_weight=self.disagreement_weight,
            sigma_min_px=self.sigma_min_px,
            sigma_max_px=self.sigma_max_px,
        )
        # Coordinates from DSNT head (matches mu_u, mu_v)
        rx = left + float(coords[0, 0]) * (right - left)
        ry = top + float(coords[0, 1]) * (bottom - top)

        su = float(math.sqrt(max(cov_2d[0, 0], 1e-9)))
        sv = float(math.sqrt(max(cov_2d[1, 1], 1e-9)))
        corr = float(cov_2d[0, 1] / max(su * sv, 1e-9))

        applied = False
        out_x, out_y = float(kx), float(ky)
        if (
            self.refine_blend > 0.0
            and peak_prob >= self.min_peak_for_refine
            and dis_px <= self.max_shift_for_refine_px
        ):
            b = self.refine_blend
            out_x = (1.0 - b) * float(kx) + b * rx
            out_y = (1.0 - b) * float(ky) + b * ry
            applied = True

        return DSNTUncertaintyResult(
            mu_u=mu_u,
            mu_v=mu_v,
            cov_2d_px=cov_2d,
            sigma_u_px=su,
            sigma_v_px=sv,
            corr_uv=corr,
            peak_prob=peak_prob,
            entropy_norm=ent_norm,
            disagreement_px=dis_px,
            refined_xy=(out_x, out_y),
            refinement_applied=applied,
        )

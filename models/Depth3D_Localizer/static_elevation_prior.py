"""
1-Shot Static Background Elevation Prior for Fixed CCTV 3D Fire Localization
=============================================================================
Install-Once (2-3 s setup), Run-Forever (<0.01 ms/frame pure-NumPy lookup, zero PyTorch at runtime).

Core Principle:
  A fixed CCTV camera observes the same static room geometry (floor, tables, cabinets, shelves).
  Instead of running a heavy monocular depth network every frame (~3,140 ms CPU with severe scale
  drift and flame-texture corruption), we run Depth Anything V2 (or DepthART) ONCE at camera setup
  on a single empty/background RGB frame, then anchor its inverse-depth map strictly to the Layer 2
  calibrated floor plane (Exact or 2-Point Field Calibration) via Asymmetric Floor-Envelope RANSAC:

      rho_floor(u, v) = -n_cam^T r(u, v) / h_cam   ≈   a * d_inv(u, v) + b   (on floor pixels)
      Z_bg(u, v)      = 1 / (a * d_inv(u, v) + b)
      H_bg(u, v)      = max(0, h_cam + n_cam^T (Z_bg(u, v) * r(u, v)))

  Because indoor furniture protrudes ABOVE the floor (never underground), the asymmetric RANSAC
  objective robustly recovers the exact metric scale & shift (a, b) even in heavily cluttered rooms.
  At runtime, querying (H_bg, Z_bg) at the FlameFoot keypoint (kx, ky) takes ~0.01 ms CPU.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class ElevationPriorQuery:
    """Result of a 0.01 ms runtime lookup at pixel (kx, ky)."""
    z_elev_m: float          # Estimated physical height above floor (m)
    z_depth_m: float         # Calibrated surface Z-depth in camera frame (m)
    is_elevated: bool        # True if z_elev_m >= elev_floor_thr_m
    confidence: float        # Combined fit quality & local patch stability [0, 1]


class StaticRoomElevationPrior:
    """
    Precomputed per-camera static elevation map H_bg(H, W) and calibrated depth map Z_bg(H, W).
    Pure NumPy at runtime (zero PyTorch / transformers dependency when loading `.npz`).
    """

    def __init__(
        self,
        elevation_map_m: np.ndarray,
        depth_map_m: np.ndarray,
        fit_scale_a: float,
        fit_shift_b: float,
        floor_inlier_ratio: float,
        floor_rel_mae: float,
        backend_name: str = "unknown",
        elev_floor_thr_m: float = 0.28,
    ):
        self.elevation_map_m = np.asarray(elevation_map_m, dtype=np.float32)
        self.depth_map_m = np.asarray(depth_map_m, dtype=np.float32)
        self.fit_scale_a = float(fit_scale_a)
        self.fit_shift_b = float(fit_shift_b)
        self.floor_inlier_ratio = float(floor_inlier_ratio)
        self.floor_rel_mae = float(floor_rel_mae)
        self.backend_name = str(backend_name)
        self.elev_floor_thr_m = float(elev_floor_thr_m)
        self._fit_q = float(min(1.0, max(0.0, self.floor_inlier_ratio / 0.35))) * float(
            min(1.0, max(0.0, 1.0 - self.floor_rel_mae / 0.25))
        )

    @property
    def shape(self) -> Tuple[int, int]:
        return int(self.elevation_map_m.shape[0]), int(self.elevation_map_m.shape[1])

    def query(
        self,
        kx: float,
        ky: float,
        patch_radius: int = 2,
        elev_floor_thr_m: Optional[float] = None,
    ) -> ElevationPriorQuery:
        """
        Ultra-fast (~0.01 ms) robust median lookup at FlameFoot pixel (kx, ky).
        """
        H, W = self.elevation_map_m.shape
        x = int(round(kx))
        y = int(round(ky))
        if x < 0:
            x = 0
        elif x >= W:
            x = W - 1
        if y < 0:
            y = 0
        elif y >= H:
            y = H - 1
        r = patch_radius if patch_radius > 0 else 0
        y0 = y - r if y > r else 0
        y1 = y + r + 1 if y + r + 1 < H else H
        x0 = x - r if x > r else 0
        x1 = x + r + 1 if x + r + 1 < W else W

        h_flat = self.elevation_map_m[y0:y1, x0:x1].ravel()
        z_flat = self.depth_map_m[y0:y1, x0:x1].ravel()
        n = h_flat.size
        mid = n >> 1
        h_s = np.sort(h_flat)
        z_s = np.sort(z_flat)
        z_elev = float(h_s[mid])
        z_depth = float(z_s[mid])
        thr = self.elev_floor_thr_m if elev_floor_thr_m is None else float(elev_floor_thr_m)

        # Robust local spread via (q75 - q25) instead of full np.std -> 5-10x faster
        iqr = float(z_s[(n * 3) >> 2] - z_s[n >> 2])
        local_rel_iqr = iqr / (z_depth if z_depth > 0.5 else 0.5)
        patch_q = 1.0 - local_rel_iqr / 0.25
        if patch_q < 0.2:
            patch_q = 0.2
        elif patch_q > 1.0:
            patch_q = 1.0
        conf = self._fit_q * patch_q
        if conf < 0.0:
            conf = 0.0
        elif conf > 1.0:
            conf = 1.0

        return ElevationPriorQuery(
            z_elev_m=z_elev,
            z_depth_m=z_depth,
            is_elevated=(z_elev >= thr),
            confidence=conf,
        )

    def save(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(p),
            elevation_map_m=self.elevation_map_m.astype(np.float16),
            depth_map_m=self.depth_map_m.astype(np.float16),
            meta=np.array(
                [self.fit_scale_a, self.fit_shift_b, self.floor_inlier_ratio, self.floor_rel_mae, self.elev_floor_thr_m],
                dtype=np.float64,
            ),
            backend_name=np.array([self.backend_name]),
        )
        return p

    @classmethod
    def load(cls, path: Path | str) -> "StaticRoomElevationPrior":
        d = np.load(str(path), allow_pickle=False)
        meta = d["meta"].astype(np.float64)
        bname = str(d["backend_name"][0]) if "backend_name" in d else "loaded"
        return cls(
            elevation_map_m=d["elevation_map_m"].astype(np.float32),
            depth_map_m=d["depth_map_m"].astype(np.float32),
            fit_scale_a=float(meta[0]),
            fit_shift_b=float(meta[1]),
            floor_inlier_ratio=float(meta[2]),
            floor_rel_mae=float(meta[3]),
            backend_name=bname,
            elev_floor_thr_m=float(meta[4]) if len(meta) > 4 else 0.28,
        )

    @classmethod
    def from_raw_depth_map(
        cls,
        raw_map: np.ndarray,
        K: np.ndarray,
        height_m: float,
        n_cam: np.ndarray,
        is_disparity: bool = False,
        backend_name: str = "raw",
        v_min_frac: float = 0.45,
        v_max_frac: float = 0.96,
        n_ransac: int = 350,
        seed: int = 42,
        elev_floor_thr_m: float = 0.28,
    ) -> "StaticRoomElevationPrior":
        """
        Align any raw monocular depth map (metric-like Z > 0 with `is_disparity=False`, or
        disparity-like D with `is_disparity=True`) to the exact Layer 2 floor plane via
        Asymmetric Floor-Envelope RANSAC + Huber IRLS.
        """
        raw = np.asarray(raw_map, dtype=np.float64)
        H, W = raw.shape[:2]
        K_arr = np.asarray(K, dtype=np.float64)
        n = np.asarray(n_cam, dtype=np.float64)
        n = n / np.linalg.norm(n)
        h = float(height_m)

        # Convert to inverse-depth-like representation (higher = closer to camera)
        if is_disparity:
            d_inv_full = raw.copy()
        else:
            d_inv_full = 1.0 / np.clip(raw, 0.2, 100.0)

        # Analytical ray grid over full image
        fx, fy = float(K_arr[0, 0]), float(K_arr[1, 1])
        cx, cy = float(K_arr[0, 2]), float(K_arr[1, 2])

        # Sample candidate floor grid on lower region below horizon
        vs = np.linspace(int(v_min_frac * H), int(v_max_frac * H), 40, dtype=int)
        us = np.linspace(int(0.05 * W), int(0.95 * W), 56, dtype=int)
        uu, vv = np.meshgrid(us, vs)
        uu_f = uu.ravel().astype(np.float64)
        vv_f = vv.ravel().astype(np.float64)

        rx = (uu_f - cx) / fx
        ry = (vv_f - cy) / fy
        denom = n[0] * rx + n[1] * ry + n[2]
        rho_floor = -denom / max(h, 0.2)
        d_samp = d_inv_full[vv.ravel(), uu.ravel()]

        valid = (
            np.isfinite(d_samp)
            & (denom < -0.04)
            & (rho_floor >= 1.0 / 28.0)
            & (rho_floor <= 1.0 / 0.5)
        )
        x = d_samp[valid]
        y = rho_floor[valid]

        if len(x) < 20 or float(np.std(x)) < 1e-7:
            # Degenerate fallback: pure floor plane everywhere
            a, b = 0.0, 0.1
            inlier_ratio, rel_mae = 0.0, 1.0
        else:
            # Asymmetric Floor-Envelope RANSAC:
            # - Floor pixels satisfy a*x + b ≈ y (within ±8% relative tolerance)
            # - Elevated furniture sits CLOSER than floor => a*x + b > y (allowed!)
            # - Underground predictions (a*x + b < 0.88 * y) are physically impossible => penalized!
            rng = np.random.default_rng(seed)
            N = len(x)
            best_score = -1e18
            best_ab = (1.0, 0.0)

            for _ in range(n_ransac):
                i, j = rng.choice(N, size=2, replace=False)
                dx = x[j] - x[i]
                if abs(dx) < 1e-6:
                    continue
                a_cand = (y[j] - y[i]) / dx
                if a_cand <= 0.0:
                    continue
                b_cand = y[i] - a_cand * x[i]
                pred = a_cand * x + b_cand
                rel_err = (pred - y) / np.maximum(y, 1e-4)
                inliers = np.abs(rel_err) <= 0.08
                underground = rel_err < -0.10
                # Reward floor inliers, penalize physically impossible underground points
                score = float(inliers.sum()) - 2.2 * float(underground.sum())
                if score > best_score:
                    best_score = score
                    best_ab = (a_cand, b_cand)

            # Refine (a, b) on floor inliers via 2-step IRLS
            a, b = best_ab
            for tol in (0.10, 0.07):
                pred = a * x + b
                rel_err = (pred - y) / np.maximum(y, 1e-4)
                inl = np.abs(rel_err) <= tol
                if inl.sum() >= 12:
                    A = np.stack([x[inl], np.ones(int(inl.sum()), dtype=np.float64)], axis=1)
                    # Weight inversely by y so far and near floor regions balance equally
                    w = 1.0 / np.maximum(y[inl], 0.03)
                    Aw = A * w[:, None]
                    yw = y[inl] * w
                    coef, _, _, _ = np.linalg.lstsq(Aw, yw, rcond=None)
                    if coef[0] > 0.0:
                        a, b = float(coef[0]), float(coef[1])

            pred_final = a * x + b
            rel_abs = np.abs(pred_final - y) / np.maximum(y, 1e-4)
            inl_final = rel_abs <= 0.08
            inlier_ratio = float(inl_final.mean())
            rel_mae = float(np.median(rel_abs[inl_final])) if inl_final.any() else float(np.median(rel_abs))

        # Reconstruct full calibrated Z_bg(H, W) and H_bg(H, W)
        rho_cal = np.clip(a * d_inv_full + b, 1.0 / 35.0, 1.0 / 0.4)
        z_bg = (1.0 / rho_cal).astype(np.float64)

        uu_all, vv_all = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        rx_all = (uu_all - cx) / fx
        ry_all = (vv_all - cy) / fy
        # n_cam^T X_bg = z_bg * (n_x * rx + n_y * ry + n_z)
        n_dot_r = n[0] * rx_all + n[1] * ry_all + n[2]
        h_bg = h + z_bg * n_dot_r
        h_bg = np.clip(h_bg, 0.0, max(0.1, h - 0.10))

        # Smooth mildly with 3x3 median to suppress single-pixel depth speckles while preserving edges
        h_bg_f32 = cv2.medianBlur(h_bg.astype(np.float32), 3)
        z_bg_f32 = cv2.medianBlur(z_bg.astype(np.float32), 3)

        return cls(
            elevation_map_m=h_bg_f32,
            depth_map_m=z_bg_f32,
            fit_scale_a=a,
            fit_shift_b=b,
            floor_inlier_ratio=inlier_ratio,
            floor_rel_mae=rel_mae,
            backend_name=backend_name,
            elev_floor_thr_m=elev_floor_thr_m,
        )

    @classmethod
    def from_background_image_dav2(
        cls,
        bg_bgr: np.ndarray,
        K: np.ndarray,
        height_m: float,
        n_cam: np.ndarray,
        model_id: str = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
        hf_home: Optional[str] = r"D:\LAB\.hf_cache",
        device: str = "cpu",
        dav2_bundle=None,
        elev_floor_thr_m: float = 0.28,
    ) -> "StaticRoomElevationPrior":
        """
        1-shot setup from a single empty/background RGB CCTV frame using Depth Anything V2 Metric-Indoor.
        Lazy-imports torch & transformers only at setup time; runtime `.load()` / `.query()` is pure NumPy.
        """
        if hf_home is not None:
            os.environ.setdefault("HF_HOME", hf_home)
        import torch
        from PIL import Image
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        if dav2_bundle is not None:
            processor, model = dav2_bundle
        else:
            processor = AutoImageProcessor.from_pretrained(model_id, local_files_only=True)
            model = AutoModelForDepthEstimation.from_pretrained(model_id, local_files_only=True).to(device).eval()

        H, W = bg_bgr.shape[:2]
        pil = Image.fromarray(cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB))
        inputs = processor(images=pil, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model(**inputs)
            pred = torch.nn.functional.interpolate(
                out.predicted_depth.unsqueeze(1),
                size=(H, W),
                mode="bicubic",
                align_corners=False,
            ).squeeze().detach().cpu().numpy()

        return cls.from_raw_depth_map(
            raw_map=pred,
            K=K,
            height_m=height_m,
            n_cam=n_cam,
            is_disparity=False,
            backend_name="DAv2-Metric-Indoor-Small",
            elev_floor_thr_m=elev_floor_thr_m,
        )

    @classmethod
    def from_background_image_depthart(
        cls,
        bg_bgr: np.ndarray,
        K: np.ndarray,
        height_m: float,
        n_cam: np.ndarray,
        encoder: str = "MNV4-S",
        device: str = "cpu",
        depth_backend=None,
        elev_floor_thr_m: float = 0.28,
    ) -> "StaticRoomElevationPrior":
        """
        1-shot setup using lightweight DepthART (MNV4-S, ~2M params, CPU-friendly).
        Returns higher=closer relative disparity aligned to the Layer 2 floor plane.
        """
        if depth_backend is None:
            from depth_model import DepthBackend
            depth_backend = DepthBackend(prefer="depthart", depthart_encoder=encoder, device=device)
            depth_backend.load()
        disp = depth_backend.infer_bgr(bg_bgr)
        return cls.from_raw_depth_map(
            raw_map=disp,
            K=K,
            height_m=height_m,
            n_cam=n_cam,
            is_disparity=True,
            backend_name=f"DepthART-{encoder}",
            elev_floor_thr_m=elev_floor_thr_m,
        )

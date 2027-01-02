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

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def _rodrigues_align_normals(n_src: np.ndarray, n_dst: np.ndarray) -> np.ndarray:
    """Return the minimal geodesic 3x3 rotation matrix R mapping unit vector n_src -> n_dst."""
    a = np.asarray(n_src, dtype=np.float64).reshape(3)
    b = np.asarray(n_dst, dtype=np.float64).reshape(3)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return np.eye(3, dtype=np.float64)
    a = a / na
    b = b / nb
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 1.0 - 1e-12:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-12:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        u = np.cross(a, ref)
        u = u / max(float(np.linalg.norm(u)), 1e-12)
        return 2.0 * np.outer(u, u) - np.eye(3, dtype=np.float64)
    v = np.cross(a, b)
    K = np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + K + (K @ K) * (1.0 / (1.0 + c))


@dataclass
class ElevationPriorQuery:
    """Result of a 0.01 ms runtime lookup at pixel (kx, ky)."""
    z_elev_m: float          # Estimated physical height above floor (m)
    z_depth_m: float         # Calibrated surface Z-depth in camera frame (m)
    is_elevated: bool        # True if z_elev_m >= elev_floor_thr_m
    confidence: float        # Combined fit quality & local patch stability [0, 1]
    h_iqr_m: float = 0.0     # Interquartile range of local elevation patch (m)
    plane_id: int = 0        # Support-plane instance id at (snapped) pixel: 0=wall/invalid, 1=floor, >=2 elevated
    horiz_cos: float = 1.0   # clip(N_oriented . n_cam, 0, 1) at (snapped) pixel
    snapped_up_px: int = 0   # Upward support-plane snap distance in px (0 = no snap)
    local_plane_ids: Tuple[int, ...] = ()     # Top local elevated plane ids (+ floor id 1 if present)
    local_plane_fracs: Tuple[float, ...] = ()  # Window pixel fraction of each local plane id


@dataclass
class PlaneMode:
    """Dominant horizontal support-surface plane extracted from H_bg."""
    height_m: float
    weight: float
    sigma_m: float


@dataclass
class PlaneInstance:
    """One connected, step-free horizontal elevated support surface (desk top, shelf, cabinet top)."""
    id: int
    height_m: float
    sigma_m: float
    area_m2: float
    n_pixels: int
    z_med_m: float


@dataclass
class PlaneMixturePosterior:
    """Bayesian Mixture-of-Planes elevation posterior with continuous outlier fallback."""
    z_mean_m: float
    sigma_m: float
    mode_heights_m: Tuple[float, ...]
    mode_weights: Tuple[float, ...]
    outlier_weight: float
    map_height_m: float
    p_elev_prior: Optional[float] = None
    p_elev_post: Optional[float] = None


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
        alignment_mode: str = "affine2",
        fit_power_gamma: float = 1.0,
        floor_signed_bias: float = 0.0,
        camera_height_m: Optional[float] = None,
        valid_surface_mask: Optional[np.ndarray] = None,
        plane_id_map: Optional[np.ndarray] = None,
        horiz_cos_map: Optional[np.ndarray] = None,
        plane_instances: Optional[List[PlaneInstance]] = None,
        K: Optional[np.ndarray] = None,
        n_cam: Optional[np.ndarray] = None,
    ):
        self.elevation_map_m = np.asarray(elevation_map_m, dtype=np.float32)
        self.depth_map_m = np.asarray(depth_map_m, dtype=np.float32)
        self.fit_scale_a = float(fit_scale_a)
        self.fit_shift_b = float(fit_shift_b)
        self.floor_inlier_ratio = float(floor_inlier_ratio)
        self.floor_rel_mae = float(floor_rel_mae)
        self.backend_name = str(backend_name)
        self.elev_floor_thr_m = float(elev_floor_thr_m)
        self.alignment_mode = str(alignment_mode)
        self.fit_power_gamma = float(fit_power_gamma)
        self.floor_signed_bias = float(floor_signed_bias)
        self.camera_height_m = float(camera_height_m) if camera_height_m is not None else None
        self.valid_surface_mask = (
            np.asarray(valid_surface_mask, dtype=bool)
            if valid_surface_mask is not None
            else None
        )
        if self.alignment_mode == "power2":
            lin_dev = max(0.0, 0.45 - self.fit_power_gamma, self.fit_power_gamma - 2.00)
            slope = 0.8 if self.floor_rel_mae <= 0.04 else 1.5
            lin_q = max(0.45, 1.0 - slope * lin_dev)
        else:
            lin_dev = max(0.0, 0.75 - self.fit_power_gamma, self.fit_power_gamma - 1.50)
            lin_q = max(0.20, 1.0 - 1.8 * lin_dev)
        self._fit_q = (
            float(min(1.0, max(0.0, self.floor_inlier_ratio / 0.35)))
            * float(min(1.0, max(0.0, 1.0 - self.floor_rel_mae / 0.25)))
            * float(lin_q)
        )
        self._plane_modes: Optional[List[PlaneMode]] = None
        self._plane_modes_key: Optional[tuple] = None
        self.plane_id_map = (
            np.ascontiguousarray(plane_id_map, dtype=np.uint8) if plane_id_map is not None else None
        )
        self.horiz_cos_map = (
            np.ascontiguousarray(horiz_cos_map, dtype=np.float16) if horiz_cos_map is not None else None
        )
        self.plane_instances: List[PlaneInstance] = list(plane_instances) if plane_instances is not None else []
        self._plane_by_id: Dict[int, PlaneInstance] = {int(p.id): p for p in self.plane_instances}
        self.K = np.asarray(K, dtype=np.float64).reshape(3, 3) if K is not None else None
        if n_cam is not None:
            n_arr = np.asarray(n_cam, dtype=np.float64).reshape(3)
            nn = float(np.linalg.norm(n_arr))
            self.n_cam = n_arr / nn if nn > 0.0 else n_arr
        else:
            self.n_cam = None

    @property
    def _rel_mae_max(self) -> float:
        return (
            0.12
            if self.alignment_mode in ("scaleshift3d_pointmap", "scale1_pointmap")
            else 0.08
        )

    @property
    def has_clean_far_floor_alignment(self) -> bool:
        """True when floor envelope alignment is accurate without far-depth saturation, bias, or severe nonlinearity."""
        return bool(
            self.floor_inlier_ratio >= 0.55
            and self.floor_rel_mae <= self._rel_mae_max
            and -0.05 <= self.fit_shift_b <= 0.025
            and 0.75 <= self.fit_power_gamma <= 1.50
            and abs(self.floor_signed_bias) <= 0.06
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
        cov_2d_px: Optional[np.ndarray] = None,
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
        if self.plane_id_map is not None and self.horiz_cos_map is not None:
            thr_p = self.elev_floor_thr_m if elev_floor_thr_m is None else float(elev_floor_thr_m)
            return self._query_plane_aware(x, y, patch_radius, thr_p, cov_2d_px)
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
        h_iqr = float(h_s[(n * 3) >> 2] - h_s[n >> 2])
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
            h_iqr_m=h_iqr,
        )

    def extract_plane_modes(
        self,
        max_elev_modes: int = 4,
        bin_width_m: float = 0.04,
        smooth_sigma_bins: float = 1.5,
        min_area_frac: float = 0.004,
        merge_tol_m: float = 0.14,
    ) -> List[PlaneMode]:
        """
        Extract dominant horizontal support-surface plane modes from H_bg in pure NumPy.
        Steep local elevation gradients (vertical walls/legs) are down-weighted so flat
        horizontal surfaces produce crisp peaks. Results are cached on `self._plane_modes`.
        """
        key = (
            int(max_elev_modes),
            float(bin_width_m),
            float(smooth_sigma_bins),
            float(min_area_frac),
            float(merge_tol_m),
        )
        if self._plane_modes is not None and (self._plane_modes_key is None or self._plane_modes_key == key):
            return self._plane_modes

        h = np.asarray(self.elevation_map_m, dtype=np.float64)
        if h.ndim != 2 or h.size == 0:
            self._plane_modes = []
            self._plane_modes_key = key
            return self._plane_modes

        H, W = h.shape
        grad_x = np.abs(np.gradient(h, axis=1)) if W >= 2 else np.zeros_like(h)
        grad_y = np.abs(np.gradient(h, axis=0)) if H >= 2 else np.zeros_like(h)
        weights = np.where((grad_x + grad_y) > 0.12, 0.15, 1.0)
        if self.horiz_cos_map is not None and self.horiz_cos_map.shape == h.shape:
            # Hard-zero non-horizontal (wall / leg / edge) pixels; keep legacy weights if almost nothing is horizontal
            hc_w = np.where(self.horiz_cos_map.astype(np.float32) >= 0.92, 1.0, 0.0)
            basis = np.isfinite(h) & (h >= 0.0)
            if self.valid_surface_mask is not None and self.valid_surface_mask.shape == h.shape:
                basis = basis & self.valid_surface_mask
            if float(hc_w[basis].sum()) >= 0.01 * float(max(int(basis.sum()), 1)):
                weights = hc_w

        valid = np.isfinite(h) & (h >= 0.0) & np.isfinite(grad_x) & np.isfinite(grad_y)
        # Exclude clamped ceiling / near-horizon pixels so they never form a Dirac spike mode
        if self.valid_surface_mask is not None and self.valid_surface_mask.shape == h.shape:
            valid = valid & self.valid_surface_mask
        if self.camera_height_m is not None:
            valid = valid & (h < max(0.30, self.camera_height_m - 0.12))
        elif np.any(valid):
            h_tmp = h[valid]
            h_hi = float(h_tmp.max())
            h_lo = float(h_tmp.min())
            # Heuristic ceiling-clamp guard for legacy saved priors lacking camera_height_m
            if h_lo < 0.20 and h_hi >= 1.80:
                at_cap = (h >= (h_hi - 0.02)) & ((grad_x + grad_y) <= 0.02) & valid
                if float(at_cap.sum()) / float(max(int(valid.sum()), 1)) >= 0.03:
                    valid = valid & (h < (h_hi - 0.15))
        if not np.any(valid):
            self._plane_modes = []
            self._plane_modes_key = key
            return self._plane_modes

        h_v = h[valid]
        w_v = weights[valid]
        total_w = float(w_v.sum())
        if total_w <= 0.0:
            self._plane_modes = []
            self._plane_modes_key = key
            return self._plane_modes

        thr = float(self.elev_floor_thr_m)
        floor_mask = h_v < thr
        floor_w = float(w_v[floor_mask].sum()) if np.any(floor_mask) else 0.0

        raw_modes: List[PlaneMode] = []
        if floor_w > 0.0:
            hf = h_v[floor_mask]
            wf = w_v[floor_mask]
            f_var = float(np.sum(wf * (hf * hf)) / floor_w)
            f_sig = float(min(0.25, max(0.04, math.sqrt(max(f_var, 0.0)))))
            raw_modes.append(PlaneMode(height_m=0.0, weight=floor_w, sigma_m=f_sig))

        elev_mask = ~floor_mask
        if max_elev_modes > 0 and np.any(elev_mask):
            h_e = h_v[elev_mask]
            w_e = w_v[elev_mask]
            bw = max(float(bin_width_m), 1e-3)
            h_min = float(thr)
            h_max = float(h_e.max())
            # Pad histogram edges so peaks sitting right at h_min or h_max are strict interior maxima
            pad = max(2.0 * bw, 0.08)
            lo = max(0.0, h_min - pad)
            hi = h_max + pad + bw
            edges = np.arange(lo, hi + 0.5 * bw, bw, dtype=np.float64)
            if edges.size < 4:
                edges = np.linspace(lo, lo + 4.0 * bw, 5, dtype=np.float64)

            hist_w, _ = np.histogram(h_e, bins=edges, weights=w_e)
            hist_wh, _ = np.histogram(h_e, bins=edges, weights=w_e * h_e)
            hist_wh2, _ = np.histogram(h_e, bins=edges, weights=w_e * h_e * h_e)
            centers = 0.5 * (edges[:-1] + edges[1:])

            if smooth_sigma_bins > 0.0:
                rad = max(1, int(math.ceil(3.0 * float(smooth_sigma_bins))))
                kx = np.arange(-rad, rad + 1, dtype=np.float64)
                kern = np.exp(-0.5 * (kx / float(smooth_sigma_bins)) ** 2)
                kern /= kern.sum()
                smooth = np.convolve(hist_w, kern, mode="same")
            else:
                smooth = hist_w.copy()

            peaks: List[int] = []
            n_bins = int(smooth.size)
            for i in range(1, n_bins - 1):
                if smooth[i] > 0.0 and smooth[i] >= smooth[i - 1] and smooth[i] > smooth[i + 1]:
                    peaks.append(i)
            if not peaks and float(smooth.max()) > 0.0:
                peaks.append(int(np.argmax(smooth)))

            if peaks:
                peak_c = centers[peaks]
                # Assign each non-empty bin to its nearest peak within a local capture radius
                cap_r = max(float(merge_tol_m), 2.5 * float(smooth_sigma_bins) * bw, bw)
                dists = np.abs(centers[:, None] - peak_c[None, :])
                nearest = np.argmin(dists, axis=1)
                min_d = dists[np.arange(n_bins), nearest]

                clusters: List[Tuple[float, float, float]] = []  # (mu, mass, var)
                for p_idx in range(len(peaks)):
                    b_mask = (nearest == p_idx) & (min_d <= cap_r) & (hist_w > 0.0)
                    if not np.any(b_mask):
                        continue
                    mass = float(hist_w[b_mask].sum())
                    if mass <= 0.0:
                        continue
                    mu = float(hist_wh[b_mask].sum()) / mass
                    var = max(0.0, float(hist_wh2[b_mask].sum()) / mass - mu * mu)
                    clusters.append((mu, mass, var))

                # Iteratively merge closest pair within merge_tol_m (pooled mean & variance)
                tol = float(merge_tol_m)
                while len(clusters) > 1:
                    best_i = -1
                    best_j = -1
                    best_d = tol + 1.0
                    nc = len(clusters)
                    for i in range(nc):
                        for j in range(i + 1, nc):
                            d = abs(clusters[i][0] - clusters[j][0])
                            if d < best_d:
                                best_d = d
                                best_i = i
                                best_j = j
                    if best_i < 0 or best_d > tol:
                        break
                    mu1, m1, v1 = clusters[best_i]
                    mu2, m2, v2 = clusters[best_j]
                    m_new = m1 + m2
                    mu_new = (m1 * mu1 + m2 * mu2) / m_new
                    v_new = (m1 * (v1 + (mu1 - mu_new) ** 2) + m2 * (v2 + (mu2 - mu_new) ** 2)) / m_new
                    clusters[best_i] = (mu_new, m_new, max(0.0, v_new))
                    clusters.pop(best_j)

                # Filter by min_area_frac and keep top max_elev_modes by mass
                min_mass = float(min_area_frac) * total_w
                clusters = [c for c in clusters if c[1] >= min_mass]
                clusters.sort(key=lambda c: c[1], reverse=True)
                clusters = clusters[: int(max_elev_modes)]
                for mu, mass, var in clusters:
                    sig = float(min(0.25, max(0.04, math.sqrt(max(var, 0.0)))))
                    raw_modes.append(PlaneMode(height_m=float(mu), weight=float(mass), sigma_m=sig))

        sum_w = sum(m.weight for m in raw_modes)
        if sum_w > 0.0:
            raw_modes = [
                PlaneMode(height_m=m.height_m, weight=m.weight / sum_w, sigma_m=m.sigma_m)
                for m in raw_modes
            ]
        raw_modes.sort(key=lambda m: m.height_m)
        self._plane_modes = raw_modes
        self._plane_modes_key = key
        return self._plane_modes

    def infer_elevation_posterior(
        self,
        z_pred_m: float,
        sigma_z_m: float,
        prior_q: Optional[ElevationPriorQuery] = None,
        tau_mahal: float = 2.5,
        include_floor: bool = False,
        require_clean_far: bool = True,
    ) -> PlaneMixturePosterior:
        """
        Compute exact Bayesian Mixture-of-Planes posterior over elevation `z_elev_m`
        with a continuous outlier fallback component to guard against noisy/corrupted H_bg.
        Runs in pure Python/math (~0.002-0.01 ms/call) using cached plane modes.
        """
        z_pred = float(z_pred_m)
        sig_z = max(float(sigma_z_m), 1e-3)
        var_z = sig_z * sig_z

        # Patch 3 (clean-far gate): refuse to perturb the head prior when the floor alignment is not clean
        if require_clean_far and not self.has_clean_far_floor_alignment:
            return PlaneMixturePosterior(
                z_mean_m=z_pred,
                sigma_m=sig_z,
                mode_heights_m=(),
                mode_weights=(),
                outlier_weight=1.0,
                map_height_m=z_pred,
            )

        local_active, _ = self._local_plane_modes(prior_q, include_floor=include_floor)
        if local_active:
            active = local_active
        else:
            modes = self._plane_modes if self._plane_modes is not None else self.extract_plane_modes()
            if include_floor:
                active = modes
            else:
                min_h = max(0.20, float(self.elev_floor_thr_m) * 0.7)
                active = [m for m in modes if m.height_m >= min_h]

        if not active:
            return PlaneMixturePosterior(
                z_mean_m=z_pred,
                sigma_m=sig_z,
                mode_heights_m=(),
                mode_weights=(),
                outlier_weight=1.0,
                map_height_m=z_pred,
            )

        conf = float(prior_q.confidence) if prior_q is not None else float(self._fit_q)
        if conf < 0.0:
            conf = 0.0
        elif conf > 1.0:
            conf = 1.0

        # Down-weight MoP sharpness and prior trust when floor-envelope fit is noisy, shifted, or nonlinear
        inl_rel = (self.floor_inlier_ratio - 0.30) / 0.35
        if inl_rel < 0.0:
            inl_rel = 0.0
        elif inl_rel > 1.0:
            inl_rel = 1.0
        if (
            self.fit_shift_b > 0.025
            or self.fit_shift_b < -0.05
            or not (0.75 <= self.fit_power_gamma <= 1.50)
            or self.floor_rel_mae > self._rel_mae_max
        ):
            inl_rel *= 0.40
        conf_eff = conf * inl_rel
        mode_sig_floor = 0.05 + 0.22 * (1.0 - inl_rel)

        pi_out = 1.0 - 0.85 * conf_eff
        if pi_out < 0.15:
            pi_out = 0.15
        elif pi_out > 0.90:
            pi_out = 0.90

        sum_pi = sum(max(m.weight, 1e-4) for m in active)
        inlier_mass = 1.0 - pi_out

        use_loc = (prior_q is not None) and bool(prior_q.is_elevated) and (float(prior_q.confidence) >= 0.25)
        if use_loc:
            q_conf = float(prior_q.confidence) * inl_rel
            q_z = float(prior_q.z_elev_m)
            sig_loc = max(0.08, float(prior_q.h_iqr_m), 0.15 / max(q_conf, 0.25))
            var_loc = sig_loc * sig_loc
        else:
            q_conf = 0.0
            q_z = 0.0
            var_loc = 0.0

        prec_z = 1.0 / var_z
        log_ps: List[float] = []
        mus: List[float] = []
        vars_: List[float] = []

        # Condition the normalized inlier mode prior on local q_z (without
        # double-counting H_bg in the posterior precision or against pi_out).
        n_act = len(active)
        if use_loc and n_act > 1:
            log_mw = []
            for m in active:
                sk = max(m.sigma_m, mode_sig_floor)
                var_loc_tot = var_loc + sk * sk
                dl = q_z - m.height_m
                log_mw.append(
                    math.log(max(m.weight, 1e-4))
                    + q_conf * (-0.5 * ((dl * dl) / var_loc_tot + math.log(var_loc_tot)))
                )
            max_lmw = max(log_mw)
            ew = [math.exp(v - max_lmw) for v in log_mw]
            inv_sum_ew = 1.0 / sum(ew)
        else:
            ew = [max(m.weight, 1e-4) for m in active]
            inv_sum_ew = 1.0 / sum_pi

        for m, w_loc_k in zip(active, ew):
            hk = m.height_m
            sk = max(m.sigma_m, mode_sig_floor)
            var_mk = sk * sk
            var_tot = var_z + var_mk
            dz = z_pred - hk
            pi_k = max(inlier_mass * (w_loc_k * inv_sum_ew), 1e-4)
            lp = math.log(pi_k) - 0.5 * ((dz * dz) / var_tot + math.log(var_tot))
            prec_k = 1.0 / var_mk
            var_post_k = 1.0 / (prec_z + prec_k)
            mu_post_k = var_post_k * (prec_z * z_pred + prec_k * hk)
            log_ps.append(lp)
            mus.append(mu_post_k)
            vars_.append(var_post_k)

        sig_out = max(0.35, 2.0 * sig_z)
        tau = float(tau_mahal)
        log_p_out = math.log(pi_out) - 0.5 * (tau * tau + math.log(var_z + sig_out * sig_out))
        log_ps.append(log_p_out)
        mus.append(z_pred)
        vars_.append(var_z)

        # Numerically stable log-sum-exp softmax
        max_lp = max(log_ps)
        exps = [math.exp(lp - max_lp) for lp in log_ps]
        z_norm = sum(exps)
        ws = [e / z_norm for e in exps]

        w_modes = tuple(ws[:-1])
        w_out = float(ws[-1])
        z_mean = sum(w * mu for w, mu in zip(ws, mus))
        var_post = sum(w * (v + (mu - z_mean) ** 2) for w, mu, v in zip(ws, mus, vars_))
        sig_post = math.sqrt(max(var_post, 1e-8))

        best_idx = 0
        best_w = ws[0]
        for idx in range(1, len(ws)):
            if ws[idx] > best_w:
                best_w = ws[idx]
                best_idx = idx
        map_h = active[best_idx].height_m if best_idx < len(active) else z_pred

        return PlaneMixturePosterior(
            z_mean_m=float(z_mean),
            sigma_m=float(sig_post),
            mode_heights_m=tuple(m.height_m for m in active),
            mode_weights=w_modes,
            outlier_weight=w_out,
            map_height_m=float(map_h),
        )

    def infer_joint_surface_posterior(
        self,
        elev_prob_head: float,
        z_pred_m: float,
        sigma_z_m: float,
        prior_q: Optional[ElevationPriorQuery] = None,
        max_log_odds_shift: float = 1.6,
        **kwargs,
    ) -> PlaneMixturePosterior:
        """
        Joint floor-included Bayesian surface posterior:
          1. Computes elevated Mixture-of-Planes posterior via
             `infer_elevation_posterior(..., include_floor=False)`.
          2. Applies a reliability-gated, outlier-protected log-odds update
             to `elev_prob_head` comparing floor (h=0) vs elevated room modes
             given the observed static prior height `prior_q.z_elev_m`.
        """
        post_elev = self.infer_elevation_posterior(
            z_pred_m, sigma_z_m, prior_q=prior_q, include_floor=False, **kwargs
        )
        p_head = float(elev_prob_head)

        if (
            prior_q is None
            or self.floor_inlier_ratio < 0.45
            or self.fit_shift_b > 0.025
            or self.fit_shift_b < -0.05
            or not (0.75 <= self.fit_power_gamma <= 1.50)
            or self.floor_rel_mae > self._rel_mae_max
            or abs(self.floor_signed_bias) > 0.06
            or prior_q.h_iqr_m > 0.14
            or prior_q.confidence < 0.50
            or not math.isfinite(float(prior_q.z_elev_m))
        ):
            g_rel = 0.0
        else:
            raw_g = float(prior_q.confidence) * (1.0 - float(prior_q.h_iqr_m) / 0.20)
            g_rel = 0.0 if raw_g < 0.0 else (1.0 if raw_g > 1.0 else raw_g)

        if g_rel > 0.0:
            local_modes, floor_frac = self._local_plane_modes(prior_q, include_floor=False)
            modes = self.extract_plane_modes() if not local_modes else []
            q_z = float(prior_q.z_elev_m)
            q_iqr = float(prior_q.h_iqr_m)
            q_conf = float(prior_q.confidence)
            inv_sqrt_2pi = 0.3989422804014327

            # Floor hypothesis: h_0 = 0.0
            sigma_flr = 0.08 if q_iqr < 0.08 else q_iqr
            zf = q_z / sigma_flr
            p_flr = (inv_sqrt_2pi / sigma_flr) * math.exp(-0.5 * zf * zf)
            if floor_frac > 0.0:
                p_flr *= 1.0 + floor_frac

            # Elevated hypothesis: weighted mixture over elevated modes (h_k > 0.15)
            # plus a small local elevated peak when modes are sparse.
            elev_modes = local_modes if local_modes else [m for m in modes if m.height_m > 0.15]
            p_el = 0.0
            if elev_modes:
                w_sum = sum(max(m.weight, 1e-4) for m in elev_modes)
                for m in elev_modes:
                    wk = max(m.weight, 1e-4) / w_sum
                    sig_k = 0.10
                    if m.sigma_m > sig_k:
                        sig_k = m.sigma_m
                    if q_iqr > sig_k:
                        sig_k = q_iqr
                    zk = (q_z - m.height_m) / sig_k
                    p_el += wk * (inv_sqrt_2pi / sig_k) * math.exp(-0.5 * zk * zk)
                if len(elev_modes) < 2 and not local_modes:
                    h_loc = float(z_pred_m)
                    if h_loc < 0.35:
                        h_loc = 0.35
                    sig_loc = 0.10 if q_iqr < 0.10 else q_iqr
                    zl = (q_z - h_loc) / sig_loc
                    p_loc = (inv_sqrt_2pi / sig_loc) * math.exp(-0.5 * zl * zl)
                    p_el = 0.85 * p_el + 0.15 * p_loc
            else:
                h_loc = float(z_pred_m)
                if h_loc < 0.35:
                    h_loc = 0.35
                sig_loc = 0.10 if q_iqr < 0.10 else q_iqr
                zl = (q_z - h_loc) / sig_loc
                p_el = (inv_sqrt_2pi / sig_loc) * math.exp(-0.5 * zl * zl)

            inl_scale = self.floor_inlier_ratio / 0.60
            if inl_scale > 1.0:
                inl_scale = 1.0
            # Patch 1 (clean-floor veto): flat, low-spread, reliable floor patch with clean alignment
            clean_flat_floor = bool(
                self.has_clean_far_floor_alignment
                and q_z < 0.12
                and q_iqr <= 0.06
                and g_rel >= 0.75
            )
            pi_out = 1.0 - 0.85 * q_conf * inl_scale
            pi_lo = 0.05 if clean_flat_floor else 0.15
            if pi_out < pi_lo:
                pi_out = pi_lo
            elif pi_out > 0.90:
                pi_out = 0.90

            h_max = float(getattr(self, "h_max_m", 2.5))
            if h_max < 1.5:
                h_max = 1.5
            u_out = 1.0 / h_max

            num = (1.0 - pi_out) * p_el + pi_out * u_out
            den = (1.0 - pi_out) * p_flr + pi_out * u_out
            if den < 1e-12:
                den = 1e-12
            if num < 1e-12:
                num = 1e-12
            llr = math.log(num / den)

            max_shift = float(max_log_odds_shift)
            delta = g_rel * llr
            neg_cap = 3.6 if clean_flat_floor else max_shift
            if delta > max_shift:
                delta = max_shift
            elif delta < -neg_cap:
                delta = -neg_cap

            p_head_c = 1e-4 if p_head < 1e-4 else (1.0 - 1e-4 if p_head > 1.0 - 1e-4 else p_head)
            logit = math.log(p_head_c / (1.0 - p_head_c))
            x = logit + delta
            if x >= 0.0:
                p_elev_post = 1.0 / (1.0 + math.exp(-x))
            else:
                ex = math.exp(x)
                p_elev_post = ex / (1.0 + ex)
        else:
            p_elev_post = p_head

        post_elev.p_elev_prior = p_head
        post_elev.p_elev_post = float(p_elev_post)
        return post_elev

    def save(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(
            elevation_map_m=self.elevation_map_m.astype(np.float16),
            depth_map_m=self.depth_map_m.astype(np.float16),
            meta=np.array(
                [
                    self.fit_scale_a,
                    self.fit_shift_b,
                    self.floor_inlier_ratio,
                    self.floor_rel_mae,
                    self.elev_floor_thr_m,
                    self.camera_height_m if self.camera_height_m is not None else -1.0,
                    self.floor_signed_bias,
                    self.fit_power_gamma,
                ],
                dtype=np.float64,
            ),
            backend_name=np.array([self.backend_name]),
            alignment_mode=np.array([self.alignment_mode]),
        )
        if self.valid_surface_mask is not None:
            payload["valid_surface_mask"] = self.valid_surface_mask.astype(np.uint8)
        if self.plane_id_map is not None and self.horiz_cos_map is not None:
            payload["plane_id_map"] = self.plane_id_map.astype(np.uint8)
            payload["horiz_cos_map"] = self.horiz_cos_map.astype(np.float16)
            payload["plane_instances_table"] = np.asarray(
                [
                    [p.id, p.height_m, p.sigma_m, p.area_m2, p.n_pixels, p.z_med_m]
                    for p in self.plane_instances
                ],
                dtype=np.float32,
            ).reshape(-1, 6)
        if self.K is not None:
            payload["K"] = self.K.astype(np.float64)
        if self.n_cam is not None:
            payload["n_cam"] = self.n_cam.astype(np.float64)
        np.savez_compressed(str(p), **payload)
        return p

    @classmethod
    def load(cls, path: Path | str) -> "StaticRoomElevationPrior":
        d = np.load(str(path), allow_pickle=False)
        meta = d["meta"].astype(np.float64)
        bname = str(d["backend_name"][0]) if "backend_name" in d else "loaded"
        amode = str(d["alignment_mode"][0]) if "alignment_mode" in d else "affine2"
        cam_h = float(meta[5]) if (len(meta) > 5 and float(meta[5]) > 0.0) else None
        fbias = float(meta[6]) if len(meta) > 6 else 0.0
        fgamma = float(meta[7]) if len(meta) > 7 else 1.0
        vmask = d["valid_surface_mask"].astype(bool) if "valid_surface_mask" in d else None
        pid_map = d["plane_id_map"].astype(np.uint8) if "plane_id_map" in d else None
        hc_map = d["horiz_cos_map"].astype(np.float16) if "horiz_cos_map" in d else None
        insts: Optional[List[PlaneInstance]] = None
        if "plane_instances_table" in d:
            tab = d["plane_instances_table"].astype(np.float64).reshape(-1, 6)
            insts = [
                PlaneInstance(
                    id=int(r[0]),
                    height_m=float(r[1]),
                    sigma_m=float(r[2]),
                    area_m2=float(r[3]),
                    n_pixels=int(round(r[4])),
                    z_med_m=float(r[5]),
                )
                for r in tab
            ]
        K_ld = d["K"].astype(np.float64) if "K" in d else None
        n_ld = d["n_cam"].astype(np.float64) if "n_cam" in d else None
        return cls(
            elevation_map_m=d["elevation_map_m"].astype(np.float32),
            depth_map_m=d["depth_map_m"].astype(np.float32),
            fit_scale_a=float(meta[0]),
            fit_shift_b=float(meta[1]),
            floor_inlier_ratio=float(meta[2]),
            floor_rel_mae=float(meta[3]),
            backend_name=bname,
            elev_floor_thr_m=float(meta[4]) if len(meta) > 4 else 0.28,
            alignment_mode=amode,
            fit_power_gamma=fgamma,
            floor_signed_bias=fbias,
            camera_height_m=cam_h,
            valid_surface_mask=vmask,
            plane_id_map=pid_map,
            horiz_cos_map=hc_map,
            plane_instances=insts,
            K=K_ld,
            n_cam=n_ld,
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
        build_plane_instances: bool = True,
    ) -> "StaticRoomElevationPrior":
        """
        Align any raw monocular depth map (metric-like Z > 0 with `is_disparity=False`, or
        disparity-like D with `is_disparity=True`) to the exact Layer 2 floor plane via
        Asymmetric Floor-Envelope RANSAC + IRLS (`affine2`: scale + shift).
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
        u_valid = uu_f[valid]
        v_valid = vv_f[valid]

        a_aff, b_aff = 0.0, 0.1
        inl_aff, rel_mae_aff, und_aff, bias_aff = 0.0, 1.0, 0.0, 0.0
        inl_aff_mask = np.zeros(len(x), dtype=bool)
        asym_res_aff = 1e9

        use_power2 = False
        c_pow, gamma_pow = 1.0, 1.0
        inl_pow, rel_mae_pow, und_pow, bias_pow = 0.0, 1.0, 0.0, 0.0
        asym_res_pow = 1e9
        eps_pow = 1e-6

        def _asym_floor_residual(rel_err: np.ndarray) -> float:
            # Penalize underground errors heavily, measure floor error tightly, allow elevated furniture above floor
            abs_e = np.abs(rel_err)
            loss = np.where(
                rel_err < -0.10,
                2.5 * abs_e,
                np.where(rel_err <= 0.08, abs_e, 0.08 + 0.12 * (rel_err - 0.08)),
            )
            return float(np.mean(loss))

        if len(x) >= 20 and float(np.std(x)) >= 1e-7:
            # Asymmetric Floor-Envelope RANSAC (Model 1: affine2 rho = a*d + b):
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
            a_aff, b_aff = best_ab
            for tol in (0.10, 0.07):
                pred = a_aff * x + b_aff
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
                        a_aff, b_aff = float(coef[0]), float(coef[1])

            pred_aff = a_aff * x + b_aff
            rel_err_aff = (pred_aff - y) / np.maximum(y, 1e-4)
            rel_abs_aff = np.abs(rel_err_aff)
            inl_aff_mask = rel_abs_aff <= 0.08
            inl_aff = float(inl_aff_mask.mean())
            rel_mae_aff = float(np.median(rel_abs_aff[inl_aff_mask])) if inl_aff_mask.any() else float(np.median(rel_abs_aff))
            bias_aff = float(np.median(rel_err_aff[inl_aff_mask])) if inl_aff_mask.any() else float(np.median(rel_err_aff))
            und_aff = float((rel_err_aff < -0.10).mean())
            asym_res_aff = _asym_floor_residual(rel_err_aff)

            # Model 2: 2-parameter monotone Power-Law rho = c * max(d, eps)^gamma (gamma in [0.35, 3.0])
            # Zero additive shift -> prevents far-depth saturation (b > 0.03) on nonlinear monocular disparity.
            pos_mask = x > 1e-6
            if int(pos_mask.sum()) >= 20 and float(np.std(x[pos_mask])) >= 1e-7:
                x_pos = x[pos_mask]
                eps_pow = max(1e-6, float(np.percentile(x_pos, 1.0)) * 0.05)
                x_safe = np.maximum(x, eps_pow)
                lx = np.log(x_safe)
                ly = np.log(np.maximum(y, 1e-6))

                rng_p = np.random.default_rng(seed + 137)
                best_p_score = -1e18
                best_cg = (1.0, 1.0)
                pos_idx = np.flatnonzero(pos_mask)
                n_pos = int(pos_idx.size)

                for _ in range(n_ransac):
                    ii, jj = rng_p.choice(pos_idx, size=2, replace=False)
                    dlx = lx[jj] - lx[ii]
                    if abs(dlx) < 1e-5:
                        continue
                    g_cand = (ly[jj] - ly[ii]) / dlx
                    if g_cand < 0.35 or g_cand > 3.0:
                        continue
                    lc_cand = ly[ii] - g_cand * lx[ii]
                    pred_p = np.exp(np.clip(lc_cand + g_cand * lx, -12.0, 6.0))
                    rel_e = (pred_p - y) / np.maximum(y, 1e-4)
                    inliers_p = np.abs(rel_e) <= 0.08
                    underground_p = rel_e < -0.10
                    sc_p = float(inliers_p.sum()) - 2.2 * float(underground_p.sum())
                    if sc_p > best_p_score:
                        best_p_score = sc_p
                        best_cg = (float(np.exp(lc_cand)), float(g_cand))

                # Also seed from affine2 inliers in log-log space and keep better init
                if int((inl_aff_mask & pos_mask).sum()) >= 12:
                    m_init = inl_aff_mask & pos_mask
                    A_p = np.stack([lx[m_init], np.ones(int(m_init.sum()), dtype=np.float64)], axis=1)
                    coef_p, _, _, _ = np.linalg.lstsq(A_p, ly[m_init], rcond=None)
                    g_init = float(np.clip(coef_p[0], 0.35, 3.0))
                    lc_init = float(np.median(ly[m_init] - g_init * lx[m_init]))
                    pred_pi = np.exp(np.clip(lc_init + g_init * lx, -12.0, 6.0))
                    rel_ei = (pred_pi - y) / np.maximum(y, 1e-4)
                    sc_pi = float((np.abs(rel_ei) <= 0.08).sum()) - 2.2 * float((rel_ei < -0.10).sum())
                    if sc_pi > best_p_score:
                        best_p_score = sc_pi
                        best_cg = (float(np.exp(lc_init)), g_init)

                c_pow, gamma_pow = best_cg
                lc_pow = float(np.log(max(c_pow, 1e-12)))
                for tol in (0.10, 0.07):
                    pred_p = np.exp(np.clip(lc_pow + gamma_pow * lx, -12.0, 6.0))
                    rel_e = (pred_p - y) / np.maximum(y, 1e-4)
                    inl = (np.abs(rel_e) <= tol) & pos_mask
                    if int(inl.sum()) >= 12:
                        A_p = np.stack([lx[inl], np.ones(int(inl.sum()), dtype=np.float64)], axis=1)
                        coef_p, _, _, _ = np.linalg.lstsq(A_p, ly[inl], rcond=None)
                        g_new = float(np.clip(coef_p[0], 0.35, 3.0))
                        # Recompute optimal log(c) if gamma hit bounds
                        if g_new != float(coef_p[0]):
                            lc_new = float(np.mean(ly[inl] - g_new * lx[inl]))
                        else:
                            lc_new = float(coef_p[1])
                        gamma_pow, lc_pow = g_new, lc_new
                        c_pow = float(np.exp(lc_pow))

                pred_pow = c_pow * (x_safe ** gamma_pow)
                rel_err_pow = (pred_pow - y) / np.maximum(y, 1e-4)
                rel_abs_pow = np.abs(rel_err_pow)
                inl_pow_mask = rel_abs_pow <= 0.08
                inl_pow = float(inl_pow_mask.mean())
                rel_mae_pow = float(np.median(rel_abs_pow[inl_pow_mask])) if inl_pow_mask.any() else float(np.median(rel_abs_pow))
                bias_pow = float(np.median(rel_err_pow[inl_pow_mask])) if inl_pow_mask.any() else float(np.median(rel_err_pow))
                und_pow = float((rel_err_pow < -0.10).mean())
                asym_res_pow = _asym_floor_residual(rel_err_pow)

                # Select power2 if it achieves lower asymmetric floor residual (or breaks affine2 far-depth saturation b > 0.03)
                if (asym_res_pow < asym_res_aff - 1e-3 and inl_pow >= inl_aff - 0.02) or (
                    b_aff > 0.03
                    and inl_pow >= max(0.30, inl_aff - 0.03)
                    and asym_res_pow <= asym_res_aff + 0.015
                ):
                    use_power2 = True

        if use_power2:
            rho_raw_full = c_pow * (np.maximum(d_inv_full, eps_pow) ** gamma_pow)
            a_out, b_out = c_pow, 0.0
            inlier_ratio, rel_mae, floor_bias = inl_pow, rel_mae_pow, bias_pow
            align_mode = "power2"
            gamma_out = gamma_pow
        else:
            rho_raw_full = a_aff * d_inv_full + b_aff
            a_out, b_out = a_aff, b_aff
            inlier_ratio, rel_mae, floor_bias = inl_aff, rel_mae_aff, bias_aff
            align_mode = "affine2"
            gamma_out = 1.0

        # Reconstruct full calibrated Z_bg(H, W) and H_bg(H, W)
        rho_cal = np.clip(rho_raw_full, 1.0 / 35.0, 1.0 / 0.4)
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
        valid_surface_mask = (n_dot_r < -0.02) & (h_bg_f32 < (h - 0.25))

        pid_map = hc_map = None
        insts: Optional[List[PlaneInstance]] = None
        if build_plane_instances:
            pts = np.stack([z_bg_f32 * rx_all, z_bg_f32 * ry_all, z_bg_f32.astype(np.float64)], axis=-1)
            ray_all = np.stack([rx_all, ry_all, np.ones_like(rx_all)], axis=-1)
            r_unit = ray_all / np.linalg.norm(ray_all, axis=-1, keepdims=True)
            n_hw3 = cls._compute_normals_from_points(pts, r_unit, step=2, blur_ksize=7)
            _, hc_all = cls._orient_horiz_cos(n_hw3, r_unit, n)
            hc_all = np.where(valid_surface_mask, hc_all, 0.0)
            pid_map, insts = cls._build_horizontal_plane_table(
                h_bg_f32, z_bg_f32, hc_all, valid_surface_mask, K_arr, n,
                elev_floor_thr_m=elev_floor_thr_m, horiz_cos_thr=0.92, grad_smooth_ksize=5,
            )
            hc_map = hc_all.astype(np.float16)

        return cls(
            elevation_map_m=h_bg_f32,
            depth_map_m=z_bg_f32,
            fit_scale_a=a_out,
            fit_shift_b=b_out,
            floor_inlier_ratio=inlier_ratio,
            floor_rel_mae=rel_mae,
            backend_name=backend_name,
            elev_floor_thr_m=elev_floor_thr_m,
            alignment_mode=align_mode,
            fit_power_gamma=gamma_out,
            floor_signed_bias=floor_bias,
            camera_height_m=h,
            valid_surface_mask=valid_surface_mask,
            plane_id_map=pid_map,
            horiz_cos_map=hc_map,
            plane_instances=insts,
            K=K_arr if build_plane_instances else None,
            n_cam=n if build_plane_instances else None,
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

    # ------------------------------------------------------------------
    # Plane-aware runtime helpers
    # ------------------------------------------------------------------
    def _query_plane_aware(
        self,
        x: int,
        y: int,
        patch_radius: int,
        thr: float,
        cov_2d_px: Optional[np.ndarray],
    ) -> ElevationPriorQuery:
        """Instance-aware lookup: upward support-plane snap + local plane histogram (pure NumPy)."""
        H, W = self.elevation_map_m.shape
        pid_map = self.plane_id_map
        hc_map = self.horiz_cos_map
        pid0 = int(pid_map[y, x])
        hc0 = float(hc_map[y, x])
        snapped = 0

        if (hc0 < 0.85 or pid0 == 0) and self.K is not None and self.n_cam is not None:
            Kc = self.K
            nc = self.n_cam
            fx = float(Kc[0, 0])
            fy = float(Kc[1, 1])
            rx = (x - float(Kc[0, 2])) / fx
            ry = (y - float(Kc[1, 2])) / fy
            nz = float(nc[2])
            du = fx * (float(nc[0]) - rx * nz)
            dv = fy * (float(nc[1]) - ry * nz)
            nrm = math.hypot(du, dv)
            if nrm > 1e-9:
                su = du / nrm
                sv = dv / nrm
                for step in range(3, 19, 2):
                    px = int(round(x + su * step))
                    py = int(round(y + sv * step))
                    if px < 0 or px >= W or py < 0 or py >= H:
                        break
                    if float(hc_map[py, px]) >= 0.88 and int(pid_map[py, px]) >= 2:
                        x, y = px, py
                        snapped = step
                        pid0 = int(pid_map[y, x])
                        hc0 = float(hc_map[y, x])
                        break

        if cov_2d_px is None:
            r_loc = patch_radius if patch_radius > 4 else 4
        else:
            smax = max(float(cov_2d_px[0, 0]), float(cov_2d_px[1, 1]), 0.0)
            r_loc = int(round(2.0 * math.sqrt(smax)))
            r_lo = patch_radius if patch_radius > 3 else 3
            r_loc = r_lo if r_loc < r_lo else (16 if r_loc > 16 else r_loc)
        y0 = y - r_loc if y > r_loc else 0
        y1 = y + r_loc + 1 if y + r_loc + 1 < H else H
        x0 = x - r_loc if x > r_loc else 0
        x1 = x + r_loc + 1 if x + r_loc + 1 < W else W

        pw2 = pid_map[y0:y1, x0:x1]
        n_tot = pw2.size
        counts = np.bincount(pw2.ravel())
        n_cnt = counts.size

        # Local plane histogram: top-2 elevated instances + floor
        ids: List[int] = []
        fracs: List[float] = []
        if n_cnt > 2:
            nz = np.flatnonzero(counts[2:])
            if nz.size:
                cand = sorted(((int(counts[int(o) + 2]), int(o) + 2) for o in nz), reverse=True)[:2]
                min_c = 0.03 * n_tot
                for c, pid_e in cand:
                    if c >= min_c:
                        ids.append(pid_e)
                        fracs.append(c / n_tot)
        n_floor = int(counts[1]) if n_cnt > 1 else 0
        if n_floor > 0:
            ids.append(1)
            fracs.append(n_floor / n_tot)

        # Choose the support plane driving the lookup without snapping elevated pid0==0 pixels down to floor
        h_win2 = self.elevation_map_m[y0:y1, x0:x1]
        z_win2 = self.depth_map_m[y0:y1, x0:x1]
        sel_id = pid0
        use_non_floor_only = False
        if sel_id < 1:
            if n_cnt > 2 and int(counts[2:].max()) >= 3:
                sel_id = int(np.argmax(counts[2:])) + 2
            else:
                h_ctr_med = float(
                    np.median(
                        self.elevation_map_m[
                            max(0, y - 1):min(H, y + 2),
                            max(0, x - 1):min(W, x + 2),
                        ]
                    )
                )
                if n_cnt > 1 and int(counts[1]) >= 3 and h_ctr_med < 0.14:
                    sel_id = 1
                else:
                    sel_id = 0
                    use_non_floor_only = True
        if sel_id >= 1 and sel_id < n_cnt and int(counts[sel_id]) >= 3:
            m_sel = pw2 == sel_id
            h_flat = h_win2[m_sel]
            z_flat = z_win2[m_sel]
        elif use_non_floor_only:
            m_nf = pw2 != 1
            if int(m_nf.sum()) >= 3:
                h_flat = h_win2[m_nf]
                z_flat = z_win2[m_nf]
            else:
                cy0, cy1 = max(0, y - 1), min(H, y + 2)
                cx0, cx1 = max(0, x - 1), min(W, x + 2)
                h_flat = self.elevation_map_m[cy0:cy1, cx0:cx1].ravel()
                z_flat = self.depth_map_m[cy0:cy1, cx0:cx1].ravel()
        else:
            h_flat = h_win2.ravel()
            z_flat = z_win2.ravel()

        n = h_flat.size
        mid = n >> 1
        h_s = np.sort(h_flat)
        z_s = np.sort(z_flat)
        z_elev = float(h_s[mid])
        z_depth = float(z_s[mid])
        iqr = float(z_s[(n * 3) >> 2] - z_s[n >> 2])
        h_iqr = float(h_s[(n * 3) >> 2] - h_s[n >> 2])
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
            h_iqr_m=h_iqr,
            plane_id=int(sel_id),
            horiz_cos=hc0,
            snapped_up_px=int(snapped),
            local_plane_ids=tuple(ids),
            local_plane_fracs=tuple(fracs),
        )

    def _local_plane_modes(
        self,
        prior_q: Optional[ElevationPriorQuery],
        include_floor: bool = False,
    ) -> Tuple[List[PlaneMode], float]:
        """Local instance-conditioned plane modes from `prior_q.local_plane_ids` (1-2 elevated + optional floor).

        Returns (modes with weights ∝ window fractions, floor window fraction).
        """
        if prior_q is None or not self._plane_by_id:
            return [], 0.0
        ids = prior_q.local_plane_ids
        if not ids:
            return [], 0.0
        fr = prior_q.local_plane_fracs
        out: List[PlaneMode] = []
        floor_frac = 0.0
        for i, pid in enumerate(ids):
            f = float(fr[i]) if i < len(fr) else 1.0
            if pid == 1:
                floor_frac = f
            elif pid >= 2:
                inst = self._plane_by_id.get(int(pid))
                if inst is not None:
                    out.append(PlaneMode(height_m=float(inst.height_m), weight=max(f, 1e-4), sigma_m=float(inst.sigma_m)))
        if not out:
            return [], floor_frac
        if include_floor and floor_frac > 0.0:
            out.append(PlaneMode(height_m=0.0, weight=floor_frac, sigma_m=0.05))
        tot = sum(m.weight for m in out)
        if tot > 0.0:
            out = [PlaneMode(height_m=m.height_m, weight=m.weight / tot, sigma_m=m.sigma_m) for m in out]
        out.sort(key=lambda m: m.height_m)
        return out, floor_frac

    # ------------------------------------------------------------------
    # Normals / horizontality helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _compute_normals_from_points(
        points_hw3: np.ndarray,
        r_hw3: np.ndarray,
        step: int = 1,
        blur_ksize: int = 0,
    ) -> np.ndarray:
        """Unit surface normals (camera-facing) from a point map via central differences + cross product.

        `step` widens the finite-difference baseline and `blur_ksize` box-smooths the point map first
        (use both for noisy monocular depth; defaults reproduce plain 1-px central differences).
        """
        P = np.asarray(points_hw3, dtype=np.float64)
        if blur_ksize and int(blur_ksize) > 1:
            kb = int(blur_ksize)
            P = cv2.blur(P, (kb, kb))
        H, W = P.shape[:2]
        s = max(1, int(step))
        N = np.zeros_like(P)
        if H > 2 * s and W > 2 * s:
            dP_du = (P[s:-s, 2 * s:, :] - P[s:-s, : W - 2 * s, :]) / (2.0 * s)
            dP_dv = (P[2 * s:, s:-s, :] - P[: H - 2 * s, s:-s, :]) / (2.0 * s)
            Nin = np.cross(dP_dv, dP_du)
            nrm = np.sqrt(np.sum(Nin * Nin, axis=-1, keepdims=True))
            Nin = Nin / np.maximum(nrm, 1e-8)
            N = np.pad(Nin, ((s, s), (s, s), (0, 0)), mode="edge")
        r = np.asarray(r_hw3, dtype=np.float64)
        flip = np.sum(N * r, axis=-1, keepdims=True) > 0.0
        return np.where(flip, -N, N)

    @staticmethod
    def _orient_horiz_cos(
        normals_hw3: np.ndarray,
        r_hw3: np.ndarray,
        n_cam: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Flip normals to face the camera and return (N_oriented, horiz_cos = clip(N . n_cam, 0, 1))."""
        N = np.nan_to_num(np.asarray(normals_hw3, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        nrm = np.sqrt(np.sum(N * N, axis=-1, keepdims=True))
        N = N / np.maximum(nrm, 1e-8)
        r = np.asarray(r_hw3, dtype=np.float64)
        flip = np.sum(N * r, axis=-1, keepdims=True) > 0.0
        N = np.where(flip, -N, N)
        n = np.asarray(n_cam, dtype=np.float64).reshape(3)
        n = n / max(float(np.linalg.norm(n)), 1e-12)
        hc = np.clip(np.sum(N * n, axis=-1), 0.0, 1.0)
        return N, hc

    @staticmethod
    def _build_horizontal_plane_table(
        h_bg: np.ndarray,
        z_bg: np.ndarray,
        horiz_cos_map: np.ndarray,
        valid_surface_mask: Optional[np.ndarray],
        K: np.ndarray,
        n_cam: np.ndarray,
        elev_floor_thr_m: float = 0.28,
        horiz_cos_thr: float = 0.92,
        grad_smooth_ksize: int = 0,
    ) -> Tuple[np.ndarray, List[PlaneInstance]]:
        """Per-instance step-free connected-component table of horizontal support planes.

        plane_id: 0 = wall / invalid / step edge, 1 = floor, 2..254 = elevated instance (largest first).
        """
        h = np.asarray(h_bg, dtype=np.float32)
        z = np.asarray(z_bg, dtype=np.float32)
        hc = np.asarray(horiz_cos_map, dtype=np.float32)
        H, W = h.shape
        valid = np.ones((H, W), dtype=bool) if valid_surface_mask is None else np.asarray(valid_surface_mask, dtype=bool)
        valid = valid & np.isfinite(h) & np.isfinite(z)

        horiz_mask = valid & (hc >= float(horiz_cos_thr))
        floor_mask = horiz_mask & (h < float(elev_floor_thr_m))
        elev_hmask = horiz_mask & (h >= float(elev_floor_thr_m))

        plane_id = np.zeros((H, W), dtype=np.uint8)
        plane_id[floor_mask] = 1
        instances: List[PlaneInstance] = []
        if not np.any(elev_hmask):
            return plane_id, instances

        k3 = np.ones((3, 3), dtype=np.uint8)
        hg = h
        if grad_smooth_ksize and int(grad_smooth_ksize) in (3, 5):
            hg = cv2.medianBlur(np.ascontiguousarray(h), int(grad_smooth_ksize))
        morph_grad = cv2.dilate(hg, k3) - cv2.erode(hg, k3)
        step_free = elev_hmask & (morph_grad <= 0.08)
        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(step_free.astype(np.uint8), connectivity=4)
        if n_cc <= 1:
            return plane_id, instances

        Kc = np.asarray(K, dtype=np.float64)
        fx, fy, cx, cy = float(Kc[0, 0]), float(Kc[1, 1]), float(Kc[0, 2]), float(Kc[1, 2])
        n = np.asarray(n_cam, dtype=np.float64).reshape(3)
        n = n / max(float(np.linalg.norm(n)), 1e-12)
        uu = (np.arange(W, dtype=np.float64) - cx) / fx
        vv = (np.arange(H, dtype=np.float64) - cy) / fy
        n_dot_ray = np.abs(n[0] * uu[None, :] + n[1] * vv[:, None] + n[2])
        # Foreshortening-corrected pixel footprint on a horizontal plane: Z^2 / (fx fy |n . ray|)
        area_px = (z.astype(np.float64) ** 2) / (fx * fy * np.maximum(n_dot_ray, 0.05))

        min_px = max(24, int(0.0002 * H * W))
        area_sum = np.bincount(labels.ravel(), weights=area_px.ravel(), minlength=n_cc)
        cands: List[Tuple[float, int]] = []
        for lab in range(1, n_cc):
            n_px = int(stats[lab, cv2.CC_STAT_AREA])
            if n_px < min_px:
                continue
            a_m2 = float(area_sum[lab])
            if a_m2 < 0.04:
                continue
            cands.append((a_m2, lab))
        cands.sort(key=lambda t: t[0], reverse=True)
        cands = cands[:253]

        lut = np.zeros(n_cc, dtype=np.uint8)
        for rank, (a_m2, lab) in enumerate(cands):
            pid = rank + 2
            x0 = int(stats[lab, cv2.CC_STAT_LEFT])
            y0 = int(stats[lab, cv2.CC_STAT_TOP])
            bw = int(stats[lab, cv2.CC_STAT_WIDTH])
            bh = int(stats[lab, cv2.CC_STAT_HEIGHT])
            m = labels[y0:y0 + bh, x0:x0 + bw] == lab
            hv = h[y0:y0 + bh, x0:x0 + bw][m].astype(np.float64)
            zv = z[y0:y0 + bh, x0:x0 + bw][m].astype(np.float64)
            med = float(np.median(hv))
            mad = float(np.median(np.abs(hv - med)))
            sig = float(np.clip(1.4826 * mad, 0.02, 0.25))
            instances.append(
                PlaneInstance(
                    id=pid,
                    height_m=med,
                    sigma_m=sig,
                    area_m2=float(a_m2),
                    n_pixels=int(hv.size),
                    z_med_m=float(np.median(zv)),
                )
            )
            lut[lab] = pid
        sel = lut[labels]
        plane_id[sel > 0] = sel[sel > 0]
        return plane_id, instances

    # ------------------------------------------------------------------
    # 1-shot offline point map + normals constructor
    # ------------------------------------------------------------------
    @classmethod
    def from_point_map_and_normals(
        cls,
        points_cam_hw3: np.ndarray,
        normals_cam_hw3: Optional[np.ndarray],
        K: np.ndarray,
        height_m: float,
        n_cam: np.ndarray,
        valid_mask: Optional[np.ndarray] = None,
        backend_name: str = "pointmap",
        v_min_frac: float = 0.40,
        v_max_frac: float = 0.97,
        floor_cos_thr: float = 0.90,
        horiz_cos_thr: float = 0.92,
        elev_floor_thr_m: float = 0.28,
        align_mode: str = "scaleshift3d",
    ) -> "StaticRoomElevationPrior":
        """Build the prior from an (up-to-scale) camera-frame point map (e.g. MoGe-2) and surface normals.

        Supports:
          - `align_mode="scaleshift3d"` (default): 4-DOF weighted Huber-IRLS 3D scale+shift `(s, t)` on
            verified floor correspondences with geodesic normal alignment `R_nrm` and ray-consistent `Z_bg`
            (`alignment_mode="scaleshift3d_pointmap"`).
          - `align_mode="scale1"`: legacy 1-DOF asymmetric floor-envelope scale (`alignment_mode="scale1_pointmap"`).
        """
        if align_mode not in ("scaleshift3d", "scale1"):
            raise ValueError(f"Unsupported align_mode={align_mode!r}; expected 'scaleshift3d' or 'scale1'")

        P = np.asarray(points_cam_hw3, dtype=np.float64)
        H, W = P.shape[:2]
        Ka = np.asarray(K, dtype=np.float64).reshape(3, 3)
        n = np.asarray(n_cam, dtype=np.float64).reshape(3)
        n = n / np.linalg.norm(n)
        h_cam = float(height_m)
        fx, fy, cx, cy = float(Ka[0, 0]), float(Ka[1, 1]), float(Ka[0, 2]), float(Ka[1, 2])

        uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        rx = (uu - cx) / fx
        ry = (vv - cy) / fy
        ray = np.stack([rx, ry, np.ones_like(rx)], axis=-1)
        r_unit = ray / np.linalg.norm(ray, axis=-1, keepdims=True)

        finite = np.isfinite(P).all(axis=-1) & (P[..., 2] > 1e-3)
        valid = finite if valid_mask is None else (finite & np.asarray(valid_mask, dtype=bool))
        P = np.where(finite[..., None], P, 0.0)

        if normals_cam_hw3 is None:
            N = cls._compute_normals_from_points(P, r_unit)
        else:
            N = np.asarray(normals_cam_hw3, dtype=np.float64)
        n_or, hc_raw = cls._orient_horiz_cos(N, r_unit, n)
        n_dot_r = rx * n[0] + ry * n[1] + n[2]

        def _fit_scale1() -> "StaticRoomElevationPrior":
            hc = np.where(valid, hc_raw, 0.0)
            d_plane = -(P[..., 0] * n[0] + P[..., 1] * n[1] + P[..., 2] * n[2])
            in_v = (vv >= v_min_frac * H) & (vv <= v_max_frac * H)
            base = valid & (n_dot_r < -0.04) & (d_plane > 0.05)
            cand = base & (hc >= floor_cos_thr) & in_v
            if int(cand.sum()) < 30:
                cand = base & (hc >= 0.80) & in_v
            if int(cand.sum()) < 30:
                cand = base

            s_fit = 1.0
            inl_ratio, rel_mae, bias = 0.0, 1.0, 0.0
            idx_all = np.flatnonzero(cand.ravel())
            if idx_all.size >= 8:
                d_all = d_plane.ravel()[idx_all]
                sub = idx_all.size // 16000 + 1
                d_s = d_all[::sub]
                s_i = h_cam / d_s
                qs = np.quantile(s_i, np.linspace(0.01, 0.99, 256))
                h_rel = (h_cam - qs[:, None] * d_s[None, :]) / h_cam
                score = (np.abs(h_rel) <= 0.06).sum(axis=1) - 2.5 * (h_rel < -0.06).sum(axis=1)
                s_fit = float(qs[int(np.argmax(score))])
                for tol in (0.08, 0.05):
                    hr = (h_cam - s_fit * d_all) / h_cam
                    m_in = np.abs(hr) <= tol
                    if int(m_in.sum()) >= 8:
                        s_fit = float(np.median(h_cam / d_all[m_in]))
                hr = (h_cam - s_fit * d_all) / h_cam
                m_in = np.abs(hr) <= 0.06
                inl_ratio = float(m_in.mean())
                if m_in.any():
                    rel_mae = float(np.median(np.abs(hr[m_in])))
                    bias = float(np.median(-hr[m_in]))
                else:
                    rel_mae = float(np.median(np.abs(hr)))
                    bias = float(np.median(-hr))

            P_cal = s_fit * P
            z_bg = np.clip(P_cal[..., 2], 0.4, 35.0)
            h_bg = np.clip(
                h_cam + (P_cal[..., 0] * n[0] + P_cal[..., 1] * n[1] + P_cal[..., 2] * n[2]),
                0.0,
                max(0.1, h_cam - 0.10),
            )
            h_bg32 = h_bg.astype(np.float32)
            z_bg32 = z_bg.astype(np.float32)
            valid_surface_mask = valid & (n_dot_r < -0.02) & (h_bg32 < max(0.30, h_cam - 0.12))

            pid_map, insts = cls._build_horizontal_plane_table(
                h_bg32, z_bg32, hc, valid_surface_mask, Ka, n,
                elev_floor_thr_m=elev_floor_thr_m, horiz_cos_thr=horiz_cos_thr,
                grad_smooth_ksize=5,
            )
            return cls(
                elevation_map_m=h_bg32,
                depth_map_m=z_bg32,
                fit_scale_a=s_fit,
                fit_shift_b=0.0,
                floor_inlier_ratio=inl_ratio,
                floor_rel_mae=rel_mae,
                backend_name=backend_name,
                elev_floor_thr_m=elev_floor_thr_m,
                alignment_mode="scale1_pointmap",
                fit_power_gamma=1.0,
                floor_signed_bias=bias,
                camera_height_m=h_cam,
                valid_surface_mask=valid_surface_mask,
                plane_id_map=pid_map,
                horiz_cos_map=hc.astype(np.float16),
                plane_instances=insts,
                K=Ka,
                n_cam=n,
            )

        if align_mode == "scale1":
            return _fit_scale1()

        # --- ScaleShift3D + R_nrm + Ray-Consistent Z_bg ---
        # 1. Camera-facing normals & 2-step spherical mean-shift floor normal -> R_nrm
        n_or_v = np.where(valid[..., None], n_or, 0.0)
        v_lo = max(float(v_min_frac), 0.45)
        in_u_v = (vv >= v_lo * H) & (vv <= v_max_frac * H)
        U = valid & in_u_v & (n_dot_r < -0.04) & (np.sum(n_or_v * n, axis=-1) >= 0.50)

        n_fl = n.copy()
        if int(U.sum()) >= 30:
            cand_init = np.mean(n_or_v[U], axis=0)
            nrm_init = float(np.linalg.norm(cand_init))
            if nrm_init > 1e-8:
                n_fl = cand_init / nrm_init
                for _ in range(2):
                    m_ms = U & (np.sum(n_or_v * n_fl, axis=-1) >= 0.94)
                    if int(m_ms.sum()) < 30:
                        break
                    cand_ms = np.mean(n_or_v[m_ms], axis=0)
                    nrm_ms = float(np.linalg.norm(cand_ms))
                    if nrm_ms <= 1e-8:
                        break
                    n_fl = cand_ms / nrm_ms

        # R_nrm rotates normals only so unrotated P stays aligned with calibrated pinhole rays
        R_nrm = _rodrigues_align_normals(n_fl, n)
        N_al = np.einsum("ij,hwj->hwi", R_nrm, n_or_v)
        hc_all = np.where(valid, np.clip(np.sum(N_al * n, axis=-1), 0.0, 1.0), 0.0)

        # 2. Verified floor correspondence set S_fl
        S_fl = U & (hc_all >= 0.92)
        if int(S_fl.sum()) < 30:
            S_fl = U & (hc_all >= 0.85)
        if int(S_fl.sum()) < 30:
            S_fl = U & (hc_all >= 0.75)

        if int(S_fl.sum()) < 20:
            return _fit_scale1()

        denom_fl = np.where(n_dot_r < -0.04, n_dot_r, -0.04)
        Z_fl = -h_cam / denom_fl
        P_fl = Z_fl[..., None] * ray  # ray = [(u-cx)/fx, (v-cy)/fy, 1.0], NOT unit ray

        def _fit_huber_4dof(mask_fl: np.ndarray):
            P_src = P[mask_fl]
            P_dst = P_fl[mask_fl]
            z_fl_s = Z_fl[mask_fl]
            z_ref = np.maximum(z_fl_s, 0.5)
            w0 = 1.0 / z_ref
            w = w0.copy()
            sf = 1.0
            tf = np.zeros(3, dtype=np.float64)
            for _ in range(3):
                wn = w / max(float(w.sum()), 1e-12)
                mu_s = (wn[:, None] * P_src).sum(axis=0)
                mu_d = (wn[:, None] * P_dst).sum(axis=0)
                ds = P_src - mu_s
                dd = P_dst - mu_d
                denom_s = float((wn * np.sum(ds * ds, axis=1)).sum())
                num_s = float((wn * np.sum(ds * dd, axis=1)).sum())
                sf = max(num_s / max(denom_s, 1e-12), 0.05)
                tf = mu_d - sf * mu_s
                err = np.linalg.norm(sf * P_src + tf - P_dst, axis=1) / z_ref
                w = w0 * np.minimum(1.0, 0.05 / np.maximum(err, 1e-9))
            Pc = sf * P + tf[None, None, :]
            Z_dir = np.clip(Pc[..., 2][mask_fl], 0.2, 100.0)
            inv_dir = 1.0 / Z_dir
            inv_fl = 1.0 / np.maximum(z_fl_s, 1e-6)
            re = (inv_dir - inv_fl) / inv_fl
            ar = np.abs(re)
            mi = ar <= 0.08
            ir = float(mi.mean())
            if mi.any():
                rm = float(np.median(ar[mi]))
                bi = float(np.median(re[mi]))
            else:
                rm = float(np.median(ar))
                bi = float(np.median(re))
            return sf, tf, Pc, ir, rm, bi

        # 3. Weighted Huber-IRLS 4-DOF 3D scale + translation (s, t) on S_fl (3 iters, delta=0.05)
        s_fit, t_fit, P_cal, inl_ratio, rel_mae, bias = _fit_huber_4dof(S_fl)

        # 3b. Cluttered-room Asymmetric Floor-Envelope rescue along MoGe floor normal n_fl:
        # When elevated horizontal furniture (beds, tables, counters in cluttered rooms like NYUv2)
        # contaminates S_fl (inl_ratio < 0.70), lock onto the lowest horizontal plane via
        # d_fl = -(P . n_fl). Accept the rescued fit only if the excluded pixels are predominantly
        # genuine elevated surfaces (h_raw > 0.20 m) and floor fit quality improves clearly,
        # preserving exact quality-gating on warped textureless corridors.
        if inl_ratio < 0.70:
            # Measure floor distance on shift-removed P_cal along n (invariant to MoGe-2 shift t)
            d_fl_map = -(P_cal[..., 0] * n[0] + P_cal[..., 1] * n[1] + P_cal[..., 2] * n[2])
            d_s_all = d_fl_map[S_fl]
            d_pos = d_s_all[d_s_all > 0.05]
            if d_pos.size >= 30:
                sub = d_pos.size // 16000 + 1
                d_sub = d_pos[::sub]
                qs = np.quantile(d_sub, np.linspace(0.05, 0.99, 192))
                rel_diff = (d_sub[None, :] - qs[:, None]) / np.maximum(qs[:, None], 1e-6)
                env_score = (np.abs(rel_diff) <= 0.06).sum(axis=1) - 2.5 * (rel_diff > 0.06).sum(axis=1)
                d_floor_star = float(qs[int(np.argmax(env_score))])
                S_fl_env = S_fl & (np.abs(d_fl_map - d_floor_star) <= max(0.08 * d_floor_star, 0.05))
                min_env_px = max(30, int(0.15 * int(S_fl.sum())))
                if int(S_fl_env.sum()) >= min_env_px:
                    sf_e, tf_e, Pc_e, ir_e, rm_e, bi_e = _fit_huber_4dof(S_fl_env)
                    h_raw_e = h_cam + (Pc_e[..., 0] * n[0] + Pc_e[..., 1] * n[1] + Pc_e[..., 2] * n[2])
                    excl = S_fl & (~S_fl_env)
                    excl_elev_frac = float((h_raw_e[excl] > 0.20).mean()) if excl.any() else 0.0
                    if (
                        (ir_e > inl_ratio + 0.12)
                        and (rm_e <= 0.035)
                        and (excl_elev_frac >= 0.50)
                        and (0.25 * s_fit <= sf_e <= 4.0 * s_fit)
                    ):
                        s_fit, t_fit, P_cal, inl_ratio, rel_mae, bias = sf_e, tf_e, Pc_e, ir_e, rm_e, bi_e

        # 4. Calibrated elevation map H_bg and orthogonal ray-projected Z_bg:
        #    Z_proj = argmin_Z ||Z * ray - P_cal||_2^2 = (P_cal . ray) / (ray . ray)
        #    stays ray-consistent without dividing by n_dot_r (no 1/|denom| grazing-ray blowup).
        h_raw = h_cam + (P_cal[..., 0] * n[0] + P_cal[..., 1] * n[1] + P_cal[..., 2] * n[2])
        h_bg = np.where(valid, np.clip(h_raw, 0.0, max(0.1, h_cam - 0.10)), 0.0)
        z_proj = np.sum(P_cal * ray, axis=-1) / np.sum(ray * ray, axis=-1)
        z_bg = np.clip(z_proj, 0.4, 35.0)

        h_bg32 = h_bg.astype(np.float32)
        z_bg32 = z_bg.astype(np.float32)
        valid_surface_mask = valid & (n_dot_r < -0.02) & (h_bg32 < max(0.30, h_cam - 0.12))

        # 5. Horizontal plane table using rotated hc_all
        pid_map, insts = cls._build_horizontal_plane_table(
            h_bg32, z_bg32, hc_all, valid_surface_mask, Ka, n,
            elev_floor_thr_m=elev_floor_thr_m, horiz_cos_thr=horiz_cos_thr,
            grad_smooth_ksize=5,
        )
        return cls(
            elevation_map_m=h_bg32,
            depth_map_m=z_bg32,
            fit_scale_a=s_fit,
            fit_shift_b=0.0,
            floor_inlier_ratio=inl_ratio,
            floor_rel_mae=rel_mae,
            backend_name=backend_name,
            elev_floor_thr_m=elev_floor_thr_m,
            alignment_mode="scaleshift3d_pointmap",
            fit_power_gamma=1.0,
            floor_signed_bias=bias,
            camera_height_m=h_cam,
            valid_surface_mask=valid_surface_mask,
            plane_id_map=pid_map,
            horiz_cos_map=hc_all.astype(np.float16),
            plane_instances=insts,
            K=Ka,
            n_cam=n,
        )

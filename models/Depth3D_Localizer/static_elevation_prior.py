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
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class ElevationPriorQuery:
    """Result of a 0.01 ms runtime lookup at pixel (kx, ky)."""
    z_elev_m: float          # Estimated physical height above floor (m)
    z_depth_m: float         # Calibrated surface Z-depth in camera frame (m)
    is_elevated: bool        # True if z_elev_m >= elev_floor_thr_m
    confidence: float        # Combined fit quality & local patch stability [0, 1]
    h_iqr_m: float = 0.0     # Interquartile range of local elevation patch (m)


@dataclass
class PlaneMode:
    """Dominant horizontal support-surface plane extracted from H_bg."""
    height_m: float
    weight: float
    sigma_m: float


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
    ):
        self.elevation_map_m = np.asarray(elevation_map_m, dtype=np.float32)
        self.depth_map_m = np.asarray(depth_map_m, dtype=np.float32)
        self.fit_scale_a = float(fit_scale_a)
        self.fit_shift_b = float(fit_shift_b)
        self.floor_inlier_ratio = float(floor_inlier_ratio)
        self.floor_rel_mae = float(floor_rel_mae)
        self.backend_name = str(backend_name)
        self.elev_floor_thr_m = float(elev_floor_thr_m)
        self.alignment_mode = "affine2"
        self._fit_q = float(min(1.0, max(0.0, self.floor_inlier_ratio / 0.35))) * float(
            min(1.0, max(0.0, 1.0 - self.floor_rel_mae / 0.25))
        )
        self._plane_modes: Optional[List[PlaneMode]] = None
        self._plane_modes_key: Optional[tuple] = None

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

        valid = np.isfinite(h) & (h >= 0.0) & np.isfinite(grad_x) & np.isfinite(grad_y)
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
    ) -> PlaneMixturePosterior:
        """
        Compute exact Bayesian Mixture-of-Planes posterior over elevation `z_elev_m`
        with a continuous outlier fallback component to guard against noisy/corrupted H_bg.
        Runs in pure Python/math (~0.002-0.01 ms/call) using cached plane modes.
        """
        modes = self._plane_modes if self._plane_modes is not None else self.extract_plane_modes()
        z_pred = float(z_pred_m)
        sig_z = max(float(sigma_z_m), 1e-3)
        var_z = sig_z * sig_z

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

        pi_out = 1.0 - 0.85 * conf
        if pi_out < 0.15:
            pi_out = 0.15
        elif pi_out > 0.90:
            pi_out = 0.90

        sum_pi = sum(max(m.weight, 1e-4) for m in active)
        inlier_mass = 1.0 - pi_out

        use_loc = (prior_q is not None) and bool(prior_q.is_elevated) and (float(prior_q.confidence) >= 0.25)
        if use_loc:
            q_conf = float(prior_q.confidence)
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

        for m in active:
            hk = m.height_m
            sk = max(m.sigma_m, 1e-3)
            var_mk = sk * sk
            var_tot = var_z + var_mk
            dz = z_pred - hk
            pi_k = max(inlier_mass * (max(m.weight, 1e-4) / sum_pi), 1e-4)
            lp = math.log(pi_k) - 0.5 * ((dz * dz) / var_tot + math.log(var_tot))
            if use_loc:
                var_loc_tot = var_loc + var_mk
                dl = q_z - hk
                lp += q_conf * (-0.5 * ((dl * dl) / var_loc_tot + math.log(var_loc_tot)))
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
            or prior_q.h_iqr_m > 0.14
            or prior_q.confidence < 0.50
            or not math.isfinite(float(prior_q.z_elev_m))
        ):
            g_rel = 0.0
        else:
            raw_g = float(prior_q.confidence) * (1.0 - float(prior_q.h_iqr_m) / 0.20)
            g_rel = 0.0 if raw_g < 0.0 else (1.0 if raw_g > 1.0 else raw_g)

        if g_rel > 0.0:
            modes = self.extract_plane_modes()
            q_z = float(prior_q.z_elev_m)
            q_iqr = float(prior_q.h_iqr_m)
            q_conf = float(prior_q.confidence)
            inv_sqrt_2pi = 0.3989422804014327

            # Floor hypothesis: h_0 = 0.0
            sigma_flr = 0.08 if q_iqr < 0.08 else q_iqr
            zf = q_z / sigma_flr
            p_flr = (inv_sqrt_2pi / sigma_flr) * math.exp(-0.5 * zf * zf)

            # Elevated hypothesis: weighted mixture over elevated modes (h_k > 0.15)
            # plus a small local elevated peak when modes are sparse.
            elev_modes = [m for m in modes if m.height_m > 0.15]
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
                if len(elev_modes) < 2:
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
            pi_out = 1.0 - 0.85 * q_conf * inl_scale
            if pi_out < 0.15:
                pi_out = 0.15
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
            if delta > max_shift:
                delta = max_shift
            elif delta < -max_shift:
                delta = -max_shift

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
                [self.fit_scale_a, self.fit_shift_b, self.floor_inlier_ratio, self.floor_rel_mae, self.elev_floor_thr_m],
                dtype=np.float64,
            ),
            backend_name=np.array([self.backend_name]),
        )
        np.savez_compressed(str(p), **payload)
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
        inl_aff, rel_mae_aff, und_aff = 0.0, 1.0, 0.0
        inl_aff_mask = np.zeros(len(x), dtype=bool)

        if len(x) >= 20 and float(np.std(x)) >= 1e-7:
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
            und_aff = float((rel_err_aff < -0.10).mean())

        # Full-image affine2 prediction (scale + shift)
        rho_raw_full = a_aff * d_inv_full + b_aff
        a_out, b_out = a_aff, b_aff
        inlier_ratio, rel_mae = inl_aff, rel_mae_aff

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

        return cls(
            elevation_map_m=h_bg_f32,
            depth_map_m=z_bg_f32,
            fit_scale_a=a_out,
            fit_shift_b=b_out,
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

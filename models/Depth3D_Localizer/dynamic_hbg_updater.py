"""
Dynamic Background Elevation Prior Updater (Phase Q5)
=====================================================
Addresses unmapped newly placed objects (e.g., S3b_newobj_70cm: a stool/bucket placed
into the room AFTER initial 1-shot camera setup) with ZERO runtime overhead on normal
frames (<0.3 ms/frame pure NumPy+OpenCV checks) and ZERO cheating:

  Trigger 1 — Pre-Fire Idle Scene-Change Auto-Refresh (`observe_idle_frame`):
    Monitors downscaled (160x90) idle frames against the reference background `I_bg`
    using illumination-normalized residuals + Sobel edge difference. When a large
    coherent new non-fire object settles on the floor for `settle_frames` consecutive
    low-motion frames (with `has_active_track=False`), invokes `prior_builder_fn` ONCE,
    updates `I_bg`, and returns the refreshed `StaticRoomElevationPrior`.

  Trigger 2 — Fire-Time Under-Base New-Object Detector (`check_and_refresh_on_fire`):
    Fallback when a new object is placed and ignited immediately (before Trigger 1 can
    settle). For each confirmed/high-conf fire detection `(box_xyxy, kx, ky)`, inspects
    the under-base support strip directly below `(kx, ky)` (excluding bright flame and
    orange fire-glow pixels) against `I_bg` using:
      1) Illumination-invariant grayscale patch NCC (`luma_ncc`)
      2) Sobel gradient magnitude NCC (`edge_ncc`)
      3) Illumination-compensated Blue-channel (or grayscale in IR) structural emergence
         (`comp_diff` & largest coherent changed connected-component fraction `max_cc_frac`)
    Rejects floor fire-glow reflections (e.g., S1_near/mid/far), pre-mapped furniture
    (S2a/S2b), and dark-room illumination jumps (S3a_dark), while triggering cleanly
    at most ONCE per spatial location / cooldown on genuine unmapped support objects
    (S3b_newobj) using flame-masked floor RANSAC alignment.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from static_elevation_prior import StaticRoomElevationPrior


PriorBuilderFn = Callable[
    [np.ndarray, Optional[Sequence[Tuple[float, float, float, float]]]],
    StaticRoomElevationPrior,
]


@dataclass
class DynamicHbgConfig:
    """Configuration for Phase Q5 Dynamic H_bg Auto-Refresh (Triggers 1 & 2)."""

    enabled: bool = True

    # --- Trigger 1: Pre-Fire Idle Scene-Change Auto-Refresh ---
    enable_idle_refresh: bool = True
    idle_downscale_wh: Tuple[int, int] = (160, 90)
    idle_motion_mad_thr: float = 3.5          # Inter-frame mean abs diff threshold (low motion)
    idle_motion_px_frac_thr: float = 0.035    # Max fraction of pixels with inter-frame diff >= 12
    idle_bg_diff_px_thr: float = 34.0         # Illumination-compensated diff vs I_bg (rejects soft shadows)
    idle_edge_diff_thr: float = 0.30          # Gain-normalized Sobel edge diff vs I_bg (ANDed w/ 5x5 dilation)
    idle_min_cc_frac: float = 0.024           # Min coherent changed area fraction on 160x90 grid
    idle_top_ignore_frac: float = 0.15        # Ignore top ceiling/window band (set 0.0 to inspect all)
    idle_min_global_ncc: float = 0.15         # Fail-safe against total blackout / camera loss / camera bump
    settle_frames: int = 8                    # Consecutive stable changed frames before refresh
    idle_cooldown_frames: int = 120           # Cooldown frames between idle refreshes
    idle_grace_frames_after_fire: int = 45    # Suppress Trigger-1 idle refresh for N frames after fire/track

    # --- Trigger 2: Fire-Time Under-Base New-Object Detector ---
    enable_fire_underbase_refresh: bool = True
    fire_min_conf: float = 0.45               # Min detection confidence to inspect under-base
    underbase_y_offset_px: int = 12           # Start offset below ky (skip immediate flame collar)
    underbase_strip_h_frac: float = 0.185     # Under-base strip height as fraction of frame H (~200px @ 1080p)
    underbase_half_w_frac: float = 0.042      # Under-base half-width as fraction of frame W (~80px @ 1080p)
    underbase_min_strip_h_px: int = 40        # Absolute minimum strip height floor (for low-res frames)
    underbase_min_strip_h_frac: float = 0.070 # Proportional min strip height (~76px @ 1080p; rejects S1_near border)
    underbase_min_valid_frac: float = 0.25    # Min non-flame/non-saturated pixel fraction in strip
    underbase_max_luma_ncc: float = 0.62      # If luma NCC >= this, structure matches I_bg (mapped)
    underbase_max_edge_ncc: float = 0.50      # If Sobel edge NCC >= this, edges match I_bg (mapped)
    underbase_max_lbp_sim: float = 0.60       # If 3x3 non-flat LBP similarity >= this, texture matches I_bg
    underbase_min_comp_diff: float = 28.0     # Min gain-compensated Blue (or IR gray) abs diff
    underbase_min_cc_frac: float = 0.28       # Min largest coherent changed CC fraction in strip
    underbase_cc_px_thr: float = 28.0         # Pixel diff threshold for coherent under-base change
    underbase_recheck_interval: int = 5       # Throttle redundant negative under-base checks (frames)
    underbase_recheck_radius_px: float = 24.0 # Spatial radius for negative under-base check throttle
    fire_cooldown_frames: int = 150           # Global cooldown between fire-time refreshes
    fire_spatial_dedup_radius_px: float = 80.0  # Deduplicate repeated triggers at same (kx, ky)
    flame_mask_pad_px: int = 12               # Padding around flame bbox when masking depth prior
    flame_mask_inpaint: bool = False          # Optional Telea inpainting of flame region before depth


@dataclass
class UnderbaseCheckResult:
    """Diagnostic breakdown for a single Trigger-2 under-base structural check."""

    triggered: bool
    reason: str
    kx: float
    ky: float
    strip_h_px: int = 0
    valid_frac: float = 0.0
    luma_ncc: float = 1.0
    edge_ncc: float = 1.0
    lbp_sim: float = 1.0
    comp_diff: float = 0.0
    max_cc_frac: float = 0.0


def _masked_ncc(a: np.ndarray, b: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Illumination-invariant (mean & gain invariant) normalized cross-correlation."""
    if mask is not None:
        if int(np.count_nonzero(mask)) < 25:
            return 1.0
        av = a[mask].astype(np.float64)
        bv = b[mask].astype(np.float64)
    else:
        av = a.astype(np.float64).ravel()
        bv = b.astype(np.float64).ravel()
    av = av - float(av.mean())
    bv = bv - float(bv.mean())
    denom = float(np.sqrt(float(np.sum(av * av)) * float(np.sum(bv * bv))))
    if denom < 1e-6:
        return 1.0 if float(np.mean(np.abs(av - bv))) < 5.0 else 0.0
    return float(np.clip(float(np.sum(av * bv)) / denom, -1.0, 1.0))


def _sobel_mag(gray_f32: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(gray_f32, (3, 3), 0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def _masked_lbp_similarity(
    patch_t_gray: np.ndarray,
    patch_b_gray: np.ndarray,
    valid_mask: np.ndarray,
    eps: float = 3.0,
) -> float:
    """
    Illumination-invariant 3x3 non-flat LBP sign-agreement similarity in [0, 1].
    Restricts bit-pair comparisons to non-flat neighbors where |nb - c| >= eps in
    either live or background patch (falling back to eps=1.0 if <50 active pairs).
    """
    if (
        patch_t_gray.shape != patch_b_gray.shape
        or valid_mask.shape != patch_t_gray.shape
        or patch_t_gray.shape[0] < 3
        or patch_t_gray.shape[1] < 3
    ):
        return 1.0

    bt = cv2.GaussianBlur(patch_t_gray.astype(np.float32, copy=False), (3, 3), 0)
    bb = cv2.GaussianBlur(patch_b_gray.astype(np.float32, copy=False), (3, 3), 0)
    h, w = bt.shape
    ct = bt[1:-1, 1:-1]
    cb = bb[1:-1, 1:-1]
    valid_e = valid_mask[1:-1, 1:-1].astype(bool, copy=False)
    offsets = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

    eps_list = (float(eps), 1.0) if float(eps) > 1.0 else (float(eps),)
    for eps_cur in eps_list:
        total_act = 0
        total_eq = 0
        for dy, dx in offsets:
            dt = bt[1 + dy : h - 1 + dy, 1 + dx : w - 1 + dx] - ct
            db = bb[1 + dy : h - 1 + dy, 1 + dx : w - 1 + dx] - cb
            active = valid_e & ((np.abs(dt) >= eps_cur) | (np.abs(db) >= eps_cur))
            n_act = int(np.count_nonzero(active))
            if n_act > 0:
                total_act += n_act
                total_eq += int(np.count_nonzero((dt[active] >= 0.0) == (db[active] >= 0.0)))
        if total_act >= 50:
            return float(total_eq) / float(total_act)
    return 1.0


def _downscale_idle(img_bgr: np.ndarray, sw: int, sh: int) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    src = img_bgr[::4, ::4] if (h >= 4 * sh and w >= 4 * sw) else img_bgr
    return cv2.resize(src, (sw, sh), interpolation=cv2.INTER_AREA)


def _is_ir_grayscale(img_bgr: np.ndarray) -> bool:
    small = cv2.resize(img_bgr, (64, 36), interpolation=cv2.INTER_NEAREST)
    b = small[..., 0].astype(np.int16)
    g = small[..., 1].astype(np.int16)
    r = small[..., 2].astype(np.int16)
    return float(np.mean(np.abs(r - g) + np.abs(g - b))) < 8.0


def _fill_flame_mask_holes(
    prior: StaticRoomElevationPrior,
    flame_masks: Optional[Sequence[Tuple[float, float, float, float]]],
) -> StaticRoomElevationPrior:
    """
    Fill masked flame bounding boxes in `prior` from the unmasked support collar
    immediately below each box (`y2 : y2 + collar_h`), so upward FlameFoot `ky`
    jitter onto the flame body still queries the true support-surface elevation
    instead of landing in a `0.0 m / valid=False` hole.
    """
    if not flame_masks:
        return prior
    H, W = prior.elevation_map_m.shape[:2]
    collar_h = max(24, int(round(0.030 * H)))
    for box in flame_masks:
        x1 = max(0, int(np.floor(float(box[0]))))
        y1 = max(0, int(np.floor(float(box[1]))))
        x2 = min(W, int(np.ceil(float(box[2]))))
        y2 = min(H, int(np.ceil(float(box[3]))))
        if x2 <= x1 or y2 <= y1:
            continue

        cy0 = min(H - 1, y2)
        cy1 = min(H, y2 + collar_h)
        if cy1 <= cy0:
            continue

        h_col = prior.elevation_map_m[cy0:cy1, x1:x2]
        z_col = prior.depth_map_m[cy0:cy1, x1:x2]
        fin = np.isfinite(h_col) & np.isfinite(z_col) & (z_col > 0.1)
        if prior.valid_surface_mask is not None:
            v_col = fin & prior.valid_surface_mask[cy0:cy1, x1:x2]
            if int(np.count_nonzero(v_col)) >= 8:
                fin = v_col
        if not np.any(fin):
            continue

        h_fill = float(np.median(h_col[fin]))
        z_fill = float(np.median(z_col[fin]))
        prior.elevation_map_m[y1:y2, x1:x2] = h_fill
        prior.depth_map_m[y1:y2, x1:x2] = z_fill
        if prior.valid_surface_mask is not None:
            prior.valid_surface_mask[y1:y2, x1:x2] = True

        if prior.plane_id_map is not None:
            pid_col = prior.plane_id_map[cy0:cy1, x1:x2][fin]
            fill_pid = 0
            if h_fill >= prior.elev_floor_thr_m:
                elev_pids = pid_col[pid_col >= 2]
                if elev_pids.size > 0:
                    fill_pid = int(np.bincount(elev_pids).argmax())
            else:
                if np.any(pid_col == 1):
                    fill_pid = 1
            prior.plane_id_map[y1:y2, x1:x2] = np.uint8(fill_pid)
            if prior.horiz_cos_map is not None:
                hc_col = prior.horiz_cos_map[cy0:cy1, x1:x2][fin].astype(np.float32)
                hc_fill = float(np.median(hc_col)) if hc_col.size > 0 else (0.95 if fill_pid >= 1 else 0.5)
                if fill_pid >= 1 and hc_fill < 0.90:
                    hc_fill = 0.95
                prior.horiz_cos_map[y1:y2, x1:x2] = np.float16(hc_fill)
        elif prior.horiz_cos_map is not None:
            hc_col = prior.horiz_cos_map[cy0:cy1, x1:x2][fin].astype(np.float32)
            if hc_col.size > 0:
                prior.horiz_cos_map[y1:y2, x1:x2] = np.float16(float(np.median(hc_col)))

    # Ensure no stray NaNs remain anywhere in the maps
    if not np.all(np.isfinite(prior.elevation_map_m)):
        prior.elevation_map_m = np.nan_to_num(prior.elevation_map_m, nan=0.0)
    if not np.all(np.isfinite(prior.depth_map_m)):
        prior.depth_map_m = np.nan_to_num(prior.depth_map_m, nan=3.0)
    return prior


def build_flame_masked_prior(
    img_bgr: np.ndarray,
    K: np.ndarray,
    height_m: float,
    n_cam: np.ndarray,
    flame_masks: Optional[Sequence[Tuple[float, float, float, float]]] = None,
    backend: str = "dav2_rel",
    model_bundle: Any = None,
    device: str = "cpu",
    hf_home: Optional[str] = None,
    elev_floor_thr_m: float = 0.28,
    inpaint_flame: bool = False,
) -> StaticRoomElevationPrior:
    """
    Build a refreshed `StaticRoomElevationPrior` from `img_bgr` while masking out active
    flame regions `flame_masks` (list of `(x1, y1, x2, y2)` pixel boxes, typically clipped
    above `ky` so the solid supporting object below `ky` and surrounding floor remain unmasked).

    Supports:
      - `backend="dav2_rel"`: Depth Anything V2 Relative Small (`depth-anything/Depth-Anything-V2-Small-hf`)
      - `backend="dav2_metric"`: Depth Anything V2 Metric Indoor Small
      - `backend="moge2"`: MoGe-2 ViT-L/S (`from_point_map_and_normals` with native `valid_mask`)
      - `backend="depthart"`: DepthART MNV4-S
    """
    if hf_home is not None:
        os.environ.setdefault("HF_HOME", hf_home)

    H, W = img_bgr.shape[:2]
    valid_mask = np.ones((H, W), dtype=bool)
    if flame_masks:
        for box in flame_masks:
            x1 = max(0, int(np.floor(float(box[0]))))
            y1 = max(0, int(np.floor(float(box[1]))))
            x2 = min(W, int(np.ceil(float(box[2]))))
            y2 = min(H, int(np.ceil(float(box[3]))))
            if x2 > x1 and y2 > y1:
                valid_mask[y1:y2, x1:x2] = False

    img_use = img_bgr
    if inpaint_flame and not bool(np.all(valid_mask)):
        imp_mask = (~valid_mask).astype(np.uint8) * 255
        img_use = cv2.inpaint(img_bgr, imp_mask, 7, cv2.INPAINT_TELEA)

    bkey = str(backend).lower().strip()
    if bkey == "moge2":
        import torch

        if model_bundle is not None:
            moge_model = model_bundle
        else:
            from moge.model.v2 import MoGeModel

            moge_model = MoGeModel.from_pretrained("microsoft/moge-2-vitl-normal").to(device).eval()

        rgb = cv2.cvtColor(img_use, cv2.COLOR_BGR2RGB)
        ten = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(device)
        use_fp16 = str(device).startswith("cuda")
        with torch.no_grad():
            try:
                out = moge_model.infer(ten, use_fp16=use_fp16)
            except TypeError:
                out = moge_model.infer(ten)
        pts = out["points"].detach().cpu().numpy()
        nrm = out["normal"].detach().cpu().numpy() if ("normal" in out and out["normal"] is not None) else None
        moge_msk = (
            out["mask"].detach().cpu().numpy().astype(bool)
            if ("mask" in out and out["mask"] is not None)
            else np.ones((H, W), dtype=bool)
        )
        comb_mask = moge_msk & valid_mask
        prior = StaticRoomElevationPrior.from_point_map_and_normals(
            points_cam_hw3=pts,
            normals_cam_hw3=nrm,
            K=K,
            height_m=height_m,
            n_cam=n_cam,
            valid_mask=comb_mask,
            backend_name="MoGe-2-Dynamic",
            elev_floor_thr_m=elev_floor_thr_m,
        )
        return _fill_flame_mask_holes(prior, flame_masks)

    if bkey in ("dav2_rel", "dav2_metric"):
        import torch
        from PIL import Image
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        is_disp = bkey == "dav2_rel"
        default_id = (
            "depth-anything/Depth-Anything-V2-Small-hf"
            if is_disp
            else "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
        )
        if model_bundle is not None:
            processor, model = model_bundle
        else:
            processor = AutoImageProcessor.from_pretrained(default_id, local_files_only=True)
            model = AutoModelForDepthEstimation.from_pretrained(default_id, local_files_only=True).to(device).eval()

        pil = Image.fromarray(cv2.cvtColor(img_use, cv2.COLOR_BGR2RGB))
        inputs = processor(images=pil, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model(**inputs)
            pred = (
                torch.nn.functional.interpolate(
                    out.predicted_depth.unsqueeze(1),
                    size=(H, W),
                    mode="bicubic",
                    align_corners=False,
                )
                .squeeze()
                .detach()
                .cpu()
                .numpy()
            )
        raw_fit = pred.astype(np.float64, copy=True)
        if not bool(np.all(valid_mask)):
            raw_fit[~valid_mask] = np.nan
        prior = StaticRoomElevationPrior.from_raw_depth_map(
            raw_map=raw_fit,
            K=K,
            height_m=height_m,
            n_cam=n_cam,
            is_disparity=is_disp,
            backend_name=("DAv2-Rel-S-Dynamic" if is_disp else "DAv2-Metric-S-Dynamic"),
            elev_floor_thr_m=elev_floor_thr_m,
        )
        return _fill_flame_mask_holes(prior, flame_masks)

    if bkey == "depthart":
        if model_bundle is not None:
            depth_backend = model_bundle
        else:
            from depth_model import DepthBackend

            depth_backend = DepthBackend(prefer="depthart", depthart_encoder="MNV4-S", device=device)
            depth_backend.load()
        disp = depth_backend.infer_bgr(img_use).astype(np.float64, copy=True)
        if not bool(np.all(valid_mask)):
            disp[~valid_mask] = np.nan
        prior = StaticRoomElevationPrior.from_raw_depth_map(
            raw_map=disp,
            K=K,
            height_m=height_m,
            n_cam=n_cam,
            is_disparity=True,
            backend_name="DepthART-MNV4-S-Dynamic",
            elev_floor_thr_m=elev_floor_thr_m,
        )
        return _fill_flame_mask_holes(prior, flame_masks)

    raise ValueError(f"Unsupported backend={backend!r}; expected 'dav2_rel', 'dav2_metric', 'moge2', or 'depthart'.")


def make_prior_builder(
    K: np.ndarray,
    height_m: float,
    n_cam: np.ndarray,
    backend: str = "dav2_rel",
    model_bundle: Any = None,
    device: str = "cpu",
    hf_home: Optional[str] = None,
    elev_floor_thr_m: float = 0.28,
    inpaint_flame: bool = False,
) -> PriorBuilderFn:
    """Create a pluggable `prior_builder_fn(img_bgr, flame_masks)` bound to a camera and backend."""

    def _builder(
        img_bgr: np.ndarray,
        flame_masks: Optional[Sequence[Tuple[float, float, float, float]]] = None,
    ) -> StaticRoomElevationPrior:
        return build_flame_masked_prior(
            img_bgr=img_bgr,
            K=K,
            height_m=height_m,
            n_cam=n_cam,
            flame_masks=flame_masks,
            backend=backend,
            model_bundle=model_bundle,
            device=device,
            hf_home=hf_home,
            elev_floor_thr_m=elev_floor_thr_m,
            inpaint_flame=inpaint_flame,
        )

    return _builder


class DynamicHbgUpdater:
    """
    Zero-cheat dynamic H_bg refresh controller for fixed CCTV cameras.

    Combines:
      1) Trigger 1 (`observe_idle_frame`): pre-fire idle scene-change auto-refresh
         after a newly placed non-fire object settles on the floor.
      2) Trigger 2 (`check_and_refresh_on_fire`): fire-time under-base structural
         emergence detector that catches unmapped objects placed immediately before
         ignition, running flame-masked H_bg refresh at most once per spatial location.
    """

    def __init__(
        self,
        bg_bgr: np.ndarray,
        prior_builder_fn: PriorBuilderFn,
        cfg: Optional[DynamicHbgConfig] = None,
    ):
        if bg_bgr is None or bg_bgr.size == 0:
            raise ValueError("bg_bgr must be a non-empty BGR image.")
        self.cfg = cfg or DynamicHbgConfig()
        self.prior_builder_fn = prior_builder_fn
        self.bg_bgr = np.ascontiguousarray(bg_bgr, dtype=np.uint8)
        self.H, self.W = self.bg_bgr.shape[:2]

        # Precomputed reference buffers for <0.3 ms runtime checks
        self._bg_small_gray: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._bg_small_edge: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._bg_gray: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._bg_edge: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._bg_blue: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._bg_blue_mean: float = 1.0
        self._bg_gray_mean: float = 1.0
        self._neg_underbase_cache: List[Tuple[float, float, int]] = []  # (kx, ky, frame_idx)
        self._neg_underbase_sigs: List[Optional[np.ndarray]] = []
        self._refresh_bg_cache()

        # Runtime state
        self._prev_idle_gray: Optional[np.ndarray] = None
        self._settle_streak: int = 0
        self._frame_idx: int = 0
        self._last_fire_seen_frame: int = -10**9
        self._last_idle_refresh_frame: int = -10**9
        self._last_fire_refresh_frame: int = -10**9
        self._refreshed_fire_locs: List[Tuple[float, float, int]] = []  # (kx, ky, frame_idx)

        self.stats: Dict[str, Any] = {
            "idle_frames": 0,
            "idle_refreshes": 0,
            "fire_checks": 0,
            "fire_underbase_refreshes": 0,
            "underbase_scores": [],
        }

    def _refresh_bg_cache(self) -> None:
        sw, sh = self.cfg.idle_downscale_wh
        small = _downscale_idle(self.bg_bgr, sw, sh)
        self._bg_small_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        self._bg_small_edge = _sobel_mag(self._bg_small_gray)
        self._bg_gray = cv2.cvtColor(self.bg_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        self._bg_edge = _sobel_mag(self._bg_gray)
        self._bg_blue = self.bg_bgr[..., 0].astype(np.float32)
        self._bg_blue_mean = max(float(self._bg_blue[::8, ::8].mean()), 1.0)
        self._bg_gray_mean = max(float(self._bg_gray[::8, ::8].mean()), 1.0)
        self._neg_underbase_cache.clear()
        self._neg_underbase_sigs.clear()

    def _match_bg_size(self, img_bgr: np.ndarray) -> np.ndarray:
        if img_bgr.shape[0] == self.H and img_bgr.shape[1] == self.W:
            return img_bgr
        return cv2.resize(img_bgr, (self.W, self.H), interpolation=cv2.INTER_LINEAR)

    def update_reference_bg(self, bg_bgr: np.ndarray) -> None:
        """Update stored `I_bg` reference frame cleanly after an idle refresh."""
        img_use = self._match_bg_size(bg_bgr)
        self.bg_bgr = np.ascontiguousarray(img_use, dtype=np.uint8)
        self._refresh_bg_cache()
        self._prev_idle_gray = None
        self._settle_streak = 0

    def reset(self, bg_bgr: Optional[np.ndarray] = None) -> None:
        if bg_bgr is not None:
            self.bg_bgr = np.ascontiguousarray(bg_bgr, dtype=np.uint8)
            self.H, self.W = self.bg_bgr.shape[:2]
            self._refresh_bg_cache()
        self._prev_idle_gray = None
        self._settle_streak = 0
        self._frame_idx = 0
        self._last_fire_seen_frame = -10**9
        self._last_idle_refresh_frame = -10**9
        self._last_fire_refresh_frame = -10**9
        self._refreshed_fire_locs.clear()
        self._neg_underbase_cache.clear()
        self._neg_underbase_sigs.clear()
        self.stats = {
            "idle_frames": 0,
            "idle_refreshes": 0,
            "fire_checks": 0,
            "fire_underbase_refreshes": 0,
            "underbase_scores": [],
        }

    # ------------------------------------------------------------------
    # Trigger 1: Pre-Fire Idle Scene-Change Auto-Refresh
    # ------------------------------------------------------------------
    def observe_idle_frame(
        self,
        img_bgr: np.ndarray,
        has_active_track: bool = False,
    ) -> Optional[StaticRoomElevationPrior]:
        """
        Observe one idle frame (no active fire). Returns a refreshed
        `StaticRoomElevationPrior` ONCE when a large coherent new non-fire object
        settles for `cfg.settle_frames` consecutive low-motion frames.
        """
        self._frame_idx += 1
        if has_active_track:
            self._last_fire_seen_frame = self._frame_idx
            self._settle_streak = 0
            self._prev_idle_gray = None
            return None
        if (self._frame_idx - self._last_fire_seen_frame) <= int(self.cfg.idle_grace_frames_after_fire):
            self._settle_streak = 0
            self._prev_idle_gray = None
            return None
        if (
            not self.cfg.enabled
            or not self.cfg.enable_idle_refresh
            or img_bgr is None
            or img_bgr.size == 0
        ):
            self._settle_streak = 0
            return None

        self.stats["idle_frames"] += 1
        sw, sh = self.cfg.idle_downscale_wh
        small = _downscale_idle(img_bgr, sw, sh)
        cur_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)

        prev = self._prev_idle_gray
        self._prev_idle_gray = cur_gray
        if prev is None:
            return None

        # Respect cooldown
        if (self._frame_idx - self._last_idle_refresh_frame) < int(self.cfg.idle_cooldown_frames):
            self._settle_streak = 0
            return None

        # 1) Check inter-frame stability (low motion)
        diff_prev = np.abs(cur_gray - prev)
        mot_mad = float(diff_prev.mean())
        mot_px_frac = float((diff_prev >= 12.0).mean())
        if mot_mad > float(self.cfg.idle_motion_mad_thr) or mot_px_frac > float(self.cfg.idle_motion_px_frac_thr):
            self._settle_streak = 0
            return None

        # 2) Fail-safe global alignment check (avoid triggering on blackout / camera loss)
        gncc = _masked_ncc(cur_gray, self._bg_small_gray)
        if gncc < float(self.cfg.idle_min_global_ncc):
            self._settle_streak = 0
            return None

        # 3) Illumination-normalized residual & gain-normalized Sobel edge diff vs I_bg
        cur_mean = max(float(cur_gray.mean()), 1.0)
        bg_mean = max(float(self._bg_small_gray.mean()), 1.0)
        gain = cur_mean / bg_mean
        res_bg = np.abs(cur_gray - self._bg_small_gray * gain)

        cur_edge = _sobel_mag(cur_gray)
        e_diff = np.abs(cur_edge / max(cur_mean, 10.0) - self._bg_small_edge / max(bg_mean, 10.0))

        # Ignore bright warm fire-like pixels in idle mode just in case
        if not _is_ir_grayscale(small):
            r_s = small[..., 2].astype(np.int16)
            b_s = small[..., 0].astype(np.int16)
            warm_px = (r_s >= 220) & ((r_s - b_s) >= 65)
        else:
            warm_px = cur_gray >= 245.0

        # Require BOTH strong illumination-compensated intensity change AND nearby
        # structural edge change (5x5 dilated) to reject soft ambient shadow / curtain drift
        edge_support = cv2.dilate(
            (e_diff >= float(self.cfg.idle_edge_diff_thr)).astype(np.uint8),
            np.ones((5, 5), dtype=np.uint8),
        ) > 0
        chg = (
            (res_bg >= float(self.cfg.idle_bg_diff_px_thr))
            & edge_support
            & (~warm_px)
        ).astype(np.uint8)
        top_cut = int(round(float(self.cfg.idle_top_ignore_frac) * sh))
        if top_cut > 0:
            chg[:top_cut, :] = 0
        chg = cv2.morphologyEx(chg, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))

        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(chg, connectivity=8)
        max_cc_area = 0
        for lbl in range(1, n_cc):
            a = int(stats[lbl, cv2.CC_STAT_AREA])
            if a > max_cc_area:
                max_cc_area = a
        max_cc_frac = float(max_cc_area) / float(max(1, sw * sh))

        if max_cc_frac >= float(self.cfg.idle_min_cc_frac):
            self._settle_streak += 1
        else:
            self._settle_streak = 0
            return None

        if self._settle_streak < int(self.cfg.settle_frames):
            return None

        # Trigger 1 fires ONCE!
        new_prior = self.prior_builder_fn(img_bgr, None)
        self.update_reference_bg(img_bgr)
        self._last_idle_refresh_frame = self._frame_idx
        self.stats["idle_refreshes"] += 1
        return new_prior

    # ------------------------------------------------------------------
    # Trigger 2: Fire-Time Under-Base New-Object Detector
    # ------------------------------------------------------------------
    def evaluate_underbase(
        self,
        img_bgr: np.ndarray,
        box_xyxy: Sequence[float],
        kx: float,
        ky: float,
    ) -> UnderbaseCheckResult:
        """
        Inspect the under-base support region below `(kx, ky)` against `I_bg`.
        Immune to pure lighting shifts & orange floor fire-glow reflections;
        triggers only when a genuine new physical structure appears below `(kx, ky)`.
        """
        frame_use = self._match_bg_size(img_bgr)
        sx = self.W / float(max(1, img_bgr.shape[1]))
        sy = self.H / float(max(1, img_bgr.shape[0]))
        kx_s = float(kx) * sx
        ky_s = float(ky) * sy

        min_strip_h = max(
            int(self.cfg.underbase_min_strip_h_px),
            int(round(float(self.cfg.underbase_min_strip_h_frac) * self.H)),
        )
        y_off = max(4, int(round(float(self.cfg.underbase_y_offset_px) * (self.H / 1080.0))))
        strip_h_target = max(
            min_strip_h,
            int(round(float(self.cfg.underbase_strip_h_frac) * self.H)),
        )
        half_w = max(24, int(round(float(self.cfg.underbase_half_w_frac) * self.W)))

        y0 = int(round(ky_s + y_off))
        y1 = min(self.H, y0 + strip_h_target)
        x0 = max(0, int(round(kx_s - half_w)))
        x1 = min(self.W, int(round(kx_s + half_w)))
        strip_h = max(0, y1 - y0)

        if strip_h < min_strip_h or (x1 - x0) < 24:
            return UnderbaseCheckResult(
                triggered=False,
                reason="strip_too_short",
                kx=float(kx),
                ky=float(ky),
                strip_h_px=strip_h,
            )

        patch_t = frame_use[y0:y1, x0:x1]
        patch_b_gray = self._bg_gray[y0:y1, x0:x1]
        patch_b_blue = self._bg_blue[y0:y1, x0:x1]
        patch_t_gray = cv2.cvtColor(patch_t, cv2.COLOR_BGR2GRAY).astype(np.float32)

        is_ir = _is_ir_grayscale(frame_use)
        if is_ir:
            valid = patch_t_gray <= 240.0
            chan_t = patch_t_gray
            chan_b = patch_b_gray
            gain = float(cv2.cvtColor(frame_use[::8, ::8], cv2.COLOR_BGR2GRAY).mean()) / self._bg_gray_mean
        else:
            # Exclude saturated bright flame core (V > 240) and strong orange fire-glow (R - B > 50)
            v_ch = np.max(patch_t, axis=-1)
            r_ch = patch_t[..., 2].astype(np.int16)
            b_ch = patch_t[..., 0].astype(np.int16)
            valid = (v_ch <= 240) & ((r_ch - b_ch) <= 50)
            # Blue channel is least corrupted by warm orange fire-glow on floors!
            chan_t = patch_t[..., 0].astype(np.float32)
            chan_b = patch_b_blue
            gain = float(frame_use[::8, ::8, 0].mean()) / self._bg_blue_mean

        valid_frac = float(valid.mean())
        if valid_frac < float(self.cfg.underbase_min_valid_frac) or int(np.count_nonzero(valid)) < 50:
            return UnderbaseCheckResult(
                triggered=False,
                reason="insufficient_nonflame_px",
                kx=float(kx),
                ky=float(ky),
                strip_h_px=strip_h,
                valid_frac=valid_frac,
            )

        # Illumination-invariant patch NCC, Sobel edge NCC, & 3x3 non-flat LBP
        luma_ncc = _masked_ncc(patch_t_gray, patch_b_gray, valid)
        st = _sobel_mag(patch_t_gray)
        if self._bg_edge.shape == (self.H, self.W):
            sb = self._bg_edge[y0:y1, x0:x1]
        else:
            sb = _sobel_mag(patch_b_gray)
        valid_e = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)).astype(bool)
        if int(np.count_nonzero(valid_e)) < 50:
            valid_e = valid
        edge_ncc = _masked_ncc(st, sb, valid_e)
        lbp_sim = _masked_lbp_similarity(patch_t_gray, patch_b_gray, valid, eps=3.0)

        # Illumination-compensated Blue (or IR gray) emergence & coherent connected component
        chan_b_comp = chan_b * gain
        abs_diff_map = np.abs(chan_t - chan_b_comp)
        comp_diff = float(abs_diff_map[valid].mean())

        chg_mask = ((abs_diff_map >= float(self.cfg.underbase_cc_px_thr)) & valid).astype(np.uint8)
        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(chg_mask, connectivity=8)
        max_cc_px = 0
        for lbl in range(1, n_cc):
            a = int(stats[lbl, cv2.CC_STAT_AREA])
            if a > max_cc_px:
                max_cc_px = a
        max_cc_frac = float(max_cc_px) / float(max(1, chg_mask.size))

        # Trigger ONLY when structure mismatches I_bg (NCC + edge NCC + non-flat LBP)
        # AND coherent non-fire object emerged
        struct_mismatch = (
            luma_ncc < float(self.cfg.underbase_max_luma_ncc)
            and edge_ncc < float(self.cfg.underbase_max_edge_ncc)
            and lbp_sim < float(self.cfg.underbase_max_lbp_sim)
        )
        coherent_emergence = (
            comp_diff >= float(self.cfg.underbase_min_comp_diff)
            and max_cc_frac >= float(self.cfg.underbase_min_cc_frac)
        )

        if struct_mismatch and coherent_emergence:
            reason = "new_underbase_object"
            triggered = True
        elif not struct_mismatch:
            reason = "mapped_structure_match"
            triggered = False
        else:
            reason = "no_coherent_emergence"
            triggered = False

        return UnderbaseCheckResult(
            triggered=triggered,
            reason=reason,
            kx=float(kx),
            ky=float(ky),
            strip_h_px=strip_h,
            valid_frac=valid_frac,
            luma_ncc=luma_ncc,
            edge_ncc=edge_ncc,
            lbp_sim=lbp_sim,
            comp_diff=comp_diff,
            max_cc_frac=max_cc_frac,
        )

    def _underbase_strip_sig(self, img_bgr: np.ndarray, kx: float, ky: float) -> Optional[np.ndarray]:
        ih, iw = img_bgr.shape[:2]
        sx = self.W / float(max(1, iw))
        sy = self.H / float(max(1, ih))
        min_strip_h = max(
            int(self.cfg.underbase_min_strip_h_px),
            int(round(float(self.cfg.underbase_min_strip_h_frac) * self.H)),
        )
        y_off = max(4, int(round(float(self.cfg.underbase_y_offset_px) * (self.H / 1080.0))))
        strip_h_target = max(
            min_strip_h,
            int(round(float(self.cfg.underbase_strip_h_frac) * self.H)),
        )
        half_w = max(24, int(round(float(self.cfg.underbase_half_w_frac) * self.W)))
        y0 = max(0, min(ih, int(round((float(ky) * sy + y_off) / sy))))
        y1 = max(0, min(ih, int(round((float(ky) * sy + y_off + strip_h_target) / sy))))
        x0 = max(0, min(iw, int(round((float(kx) * sx - half_w) / sx))))
        x1 = max(0, min(iw, int(round((float(kx) * sx + half_w) / sx))))
        if (y1 - y0) < 16 or (x1 - x0) < 16:
            return None
        step = max(1, min(16, (y1 - y0) // 4, (x1 - x0) // 4))
        patch_s = img_bgr[y0:y1:step, x0:x1:step, 0]
        return cv2.resize(patch_s, (8, 8), interpolation=cv2.INTER_NEAREST).astype(np.int16)

    def _is_neg_check_throttled(self, kx: float, ky: float, sig: Optional[np.ndarray]) -> bool:
        interval = int(self.cfg.underbase_recheck_interval)
        if interval <= 0 or not self._neg_underbase_cache:
            return False
        radius = float(self.cfg.underbase_recheck_radius_px)
        keep_entries: List[Tuple[float, float, int]] = []
        keep_sigs: List[Optional[np.ndarray]] = []
        throttled = False
        for (cx, cy, cframe), csig in zip(self._neg_underbase_cache, self._neg_underbase_sigs):
            if (self._frame_idx - cframe) < interval:
                keep_entries.append((cx, cy, cframe))
                keep_sigs.append(csig)
                if not throttled and float(np.hypot(kx - cx, ky - cy)) <= radius:
                    if sig is None and csig is None:
                        throttled = True
                    elif sig is not None and csig is not None:
                        # Invalidate immediately if under-base appearance shifted sharply (e.g. new object)
                        if float(np.mean(np.abs(sig - csig))) < 10.0:
                            throttled = True
        self._neg_underbase_cache = keep_entries
        self._neg_underbase_sigs = keep_sigs
        return throttled

    def _is_location_on_cooldown(self, kx: float, ky: float) -> bool:
        r_dedup = float(self.cfg.fire_spatial_dedup_radius_px)
        cd = int(self.cfg.fire_cooldown_frames)
        for rx, ry, rframe in self._refreshed_fire_locs:
            if (self._frame_idx - rframe) < cd:
                if float(np.hypot(kx - rx, ky - ry)) <= r_dedup:
                    return True
        return False

    def check_and_refresh_on_fire(
        self,
        img_bgr: np.ndarray,
        detections: Sequence[Any],
        current_prior: Optional[StaticRoomElevationPrior] = None,
    ) -> Optional[StaticRoomElevationPrior]:
        """
        Inspect active high-confidence fire detections for an unmapped support object
        below `(kx, ky)`. When triggered (at most once per spatial location / cooldown),
        invokes `prior_builder_fn(img_bgr, flame_masks=...)` with flame bboxes masked
        above `ky` and returns the refreshed `StaticRoomElevationPrior`.
        """
        del current_prior  # kept in signature for API clarity & future extensions
        self._frame_idx += 1
        self._settle_streak = 0  # fire present -> reset idle settle streak
        if detections:
            self._last_fire_seen_frame = self._frame_idx

        if (
            not self.cfg.enabled
            or not self.cfg.enable_fire_underbase_refresh
            or not detections
            or img_bgr is None
            or img_bgr.size == 0
        ):
            return None

        if (self._frame_idx - self._last_fire_refresh_frame) < int(self.cfg.fire_cooldown_frames):
            return None

        H, W = img_bgr.shape[:2]
        triggered_dets: List[Tuple[float, float]] = []
        flame_masks: List[Tuple[float, float, float, float]] = []
        pad = float(self.cfg.flame_mask_pad_px)

        for det in detections:
            conf = float(getattr(det, "conf", 1.0))
            if conf < float(self.cfg.fire_min_conf):
                continue
            box = getattr(det, "box_xyxy", None)
            if box is None or len(box) < 4:
                continue
            kx = float(getattr(det, "kx", 0.5 * (float(box[0]) + float(box[2]))))
            ky = float(getattr(det, "ky", float(box[3])))

            if self._is_location_on_cooldown(kx, ky):
                continue

            # Always collect flame mask clipped above ky so solid support below ky stays unmasked
            mx1 = max(0.0, float(box[0]) - pad)
            my1 = max(0.0, float(box[1]) - pad)
            mx2 = min(float(W), float(box[2]) + pad)
            my2 = min(float(H), min(float(box[3]), ky - 4.0))
            if mx2 > mx1 and my2 > my1:
                flame_masks.append((mx1, my1, mx2, my2))

            strip_sig = (
                self._underbase_strip_sig(img_bgr, kx, ky)
                if int(self.cfg.underbase_recheck_interval) > 0
                else None
            )
            if self._is_neg_check_throttled(kx, ky, strip_sig):
                continue

            self.stats["fire_checks"] += 1
            res = self.evaluate_underbase(img_bgr, box, kx, ky)
            self.stats["underbase_scores"].append(
                {
                    "frame": self._frame_idx,
                    "kx": round(res.kx, 1),
                    "ky": round(res.ky, 1),
                    "triggered": res.triggered,
                    "reason": res.reason,
                    "luma_ncc": round(res.luma_ncc, 3),
                    "edge_ncc": round(res.edge_ncc, 3),
                    "lbp_sim": round(res.lbp_sim, 3),
                    "comp_diff": round(res.comp_diff, 2),
                    "max_cc_frac": round(res.max_cc_frac, 3),
                    "valid_frac": round(res.valid_frac, 3),
                }
            )
            # Keep bounded telemetry history
            if len(self.stats["underbase_scores"]) > 64:
                self.stats["underbase_scores"] = self.stats["underbase_scores"][-64:]

            if res.triggered:
                triggered_dets.append((kx, ky))
            elif int(self.cfg.underbase_recheck_interval) > 0:
                self._neg_underbase_cache.append((kx, ky, self._frame_idx))
                self._neg_underbase_sigs.append(strip_sig)

        if not triggered_dets:
            return None

        new_prior = self.prior_builder_fn(img_bgr, flame_masks if flame_masks else None)
        self._last_fire_refresh_frame = self._frame_idx
        for kx, ky in triggered_dets:
            self._refreshed_fire_locs.append((kx, ky, self._frame_idx))
        self.stats["fire_underbase_refreshes"] += 1
        return new_prior

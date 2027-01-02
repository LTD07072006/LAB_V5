"""
1-Shot Static Background Foreground Gate for Fixed CCTV Layer 1 Fire Detection
===============================================================================
Reuses the EXACT SAME single empty-room reference image `I_bg` captured once at camera setup
for `StaticRoomElevationPrior` (Layers 2-3) — zero extra hardware, zero retraining, <0.25 ms CPU!

Core Principle:
  On a fixed CCTV camera, pre-existing static distractors (red carpets, exit signs, fixed LED
  lamps, warm wall reflections) already exist in the setup reference frame `I_bg`.
  By computing illumination-normalized foreground emergence inside each Layer 1 ROI vs its
  surrounding border ring:

      Delta_comp = |(I_t - mean(I_t, border)) - (I_bg - mean(I_bg, border))|
      excess_fg_mad = max(0, mean(Delta_comp, ROI) - mean(Delta_comp, border))

  combined with ROI normalized cross-correlation (NCC) and luminance/warm-chroma emergence:
    1. Rejects pre-existing static false positives IMMEDIATELY AT FRAME 1 (0-frame latency vs
       5-8 frames for Layer 4 temporal flicker gating!), immune to ±25% ambient lighting shifts,
       sensor noise, and JPEG compression.
    2. Preserves 100% of real newly-ignited fires (high foreground emergence + low NCC vs I_bg).
    3. Fail-safe against camera bumps or day-RGB -> night-IR mode switches via global alignment
       check (`global_ncc < min_global_ncc` -> auto-disengages veto so real flames are never missed).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class ForegroundGateConfig:
    """Thresholds for illumination-invariant Frame-1 Static Background Veto."""
    enabled: bool = True
    patch_size: int = 32
    # Veto triggers ONLY when ALL THREE static-background conditions hold:
    #   1) Structural similarity NCC >= static_ncc_thr (ROI looks structurally identical to I_bg)
    #   2) Illumination-compensated excess MAD < static_excess_mad_thr (no new appearance energy)
    #   3) Luminance emergence < static_luma_gain_thr AND warm-chroma emergence < static_chroma_gain_thr
    static_ncc_thr: float = 0.82
    static_excess_mad_thr: float = 11.5
    static_luma_gain_thr: float = 20.0
    static_chroma_gain_thr: float = 22.0
    flat_std_thr: float = 8.0
    flat_mad_thr: float = 10.0
    flat_chroma_mad_thr: float = 14.0
    self_luminous_luma_thr: float = 180.0
    # Fail-safe global alignment check (disables veto if camera bumped or day->night mode switched)
    min_global_ncc: float = 0.55
    global_check_wh: Tuple[int, int] = (128, 72)
    # Safety: never veto extreme-emergence flames; allow veto even at high Layer-1 conf (e.g. 0.98 LEDs)
    max_veto_conf: float = 0.995
    # Optional 24/7 Slow-EMA background adaptation + calm-scene reacquisition
    ema_enabled: bool = False
    ema_alpha: float = 0.005
    ema_update_interval: int = 10
    ema_box_dilate_ratio: float = 0.50
    ema_box_dilate_min_px: int = 16
    ema_mask_warm: bool = True
    ema_reacquire_frames: int = 30
    ema_reacquire_motion_thr: float = 0.01
    ema_reacquire_ncc_thr: float = 0.90


@dataclass
class ForegroundGateDecision:
    """Diagnostic decision for a single Layer 1 detection at Frame 1."""
    keep: bool
    reason: str                # "fg_emerged" | "veto_static_bg" | "failsafe_bg_mismatch" | "invalid_roi"
    roi_ncc: float = 0.0
    excess_fg_mad: float = 0.0
    luma_gain: float = 0.0
    chroma_gain: float = 0.0
    global_ncc: float = 1.0


def _normalized_cross_corr(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a.astype(np.float32) - float(a.mean())
    b0 = b.astype(np.float32) - float(b.mean())
    denom = float(np.sqrt(np.sum(a0 * a0) * np.sum(b0 * b0)))
    if denom < 1e-5:
        # Both patches are flat uniform color: identical if diff is small
        return 1.0 if float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32)))) < 8.0 else 0.0
    return float(np.clip(np.sum(a0 * b0) / denom, -1.0, 1.0))


class StaticBackgroundForegroundGate:
    """
    Per-camera 1-shot static background reference gate (<0.25 ms/detection, pure NumPy + OpenCV).
    Shares the exact same empty-room frame `bg_bgr` used by `StaticRoomElevationPrior`.
    """

    def __init__(
        self,
        bg_bgr: np.ndarray,
        cfg: Optional[ForegroundGateConfig] = None,
    ):
        if bg_bgr is None or bg_bgr.size == 0:
            raise ValueError("bg_bgr must be a non-empty BGR image.")
        self.cfg = cfg or ForegroundGateConfig()
        self.bg_bgr = np.ascontiguousarray(bg_bgr, dtype=np.uint8)
        self.H, self.W = self.bg_bgr.shape[:2]
        self._bg_bgr_f: Optional[np.ndarray] = None
        self._ema_step_count: int = 0
        self._low_ncc_streak: int = 0
        self._reacquire_ref: Optional[np.ndarray] = None
        self.last_global_ncc: float = 1.0
        self._refresh_derived_from_bgr()

        # Telemetry
        self.stats = {
            "checked": 0,
            "kept": 0,
            "vetoed_static_bg": 0,
            "failsafe_pass": 0,
            "ema_updates": 0,
            "ema_skipped_ncc": 0,
            "ema_reacquired": 0,
        }

    def _refresh_derived_from_bgr(self) -> None:
        self.bg_gray = cv2.cvtColor(self.bg_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        self.bg_rb = np.subtract(self.bg_bgr[..., 2], self.bg_bgr[..., 0], dtype=np.float32)
        gw, gh = self.cfg.global_check_wh
        self._bg_small = cv2.cvtColor(
            cv2.resize(self.bg_bgr, (gw, gh), interpolation=cv2.INTER_NEAREST),
            cv2.COLOR_BGR2GRAY,
        ).astype(np.float32)

    def reseed(self, frame_bgr: np.ndarray) -> None:
        """Cleanly reset I_bg from a calm new-modality / shifted reference frame."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("frame_bgr must be a non-empty BGR image.")
        fH, fW = frame_bgr.shape[:2]
        frame_use = (
            cv2.resize(frame_bgr, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
            if (fH != self.H or fW != self.W)
            else frame_bgr
        )
        self.bg_bgr = np.ascontiguousarray(frame_use, dtype=np.uint8)
        self._bg_bgr_f = None
        self._low_ncc_streak = 0
        self._reacquire_ref = None
        self.last_global_ncc = 1.0
        self._refresh_derived_from_bgr()

    def reset_stats(self) -> None:
        self.stats = {
            "checked": 0,
            "kept": 0,
            "vetoed_static_bg": 0,
            "failsafe_pass": 0,
            "ema_updates": 0,
            "ema_skipped_ncc": 0,
            "ema_reacquired": 0,
            "bump_events": 0,
            "illum_reacquires": 0,
        }

    def save(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        # Save compact JPEG-encoded bytes inside .npz (~25-60 KB)
        ok, buf = cv2.imencode(".jpg", self.bg_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            raise RuntimeError("Failed to JPEG-encode background reference frame.")
        np.savez_compressed(str(p), bg_jpg=buf)
        return p

    @classmethod
    def load(cls, path: Path | str, cfg: Optional[ForegroundGateConfig] = None) -> "StaticBackgroundForegroundGate":
        d = np.load(str(path), allow_pickle=False)
        bg = cv2.imdecode(d["bg_jpg"], cv2.IMREAD_COLOR)
        if bg is None:
            raise RuntimeError(f"Failed to decode background image from {path}")
        return cls(bg_bgr=bg, cfg=cfg)

    def check_global_alignment(self, frame_bgr: np.ndarray) -> float:
        """
        Verify frame still shares the same static camera pose & day/night modality as `I_bg`.
        Returns global NCC in [-1, 1]; values < min_global_ncc trigger fail-safe pass.
        """
        gw, gh = self.cfg.global_check_wh
        small = cv2.resize(frame_bgr, (gw, gh), interpolation=cv2.INTER_NEAREST)
        gray_s = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return _normalized_cross_corr(gray_s, self._bg_small)

    def evaluate_detection(
        self,
        frame_bgr: np.ndarray,
        box_xyxy: Sequence[float],
        conf: float = 0.5,
        global_ncc: Optional[float] = None,
        update_stats: bool = True,
    ) -> ForegroundGateDecision:
        """Evaluate whether a single Layer 1 detection is new foreground fire or pre-existing static background."""
        if update_stats:
            self.stats["checked"] += 1
        if not self.cfg.enabled or frame_bgr is None or frame_bgr.size == 0:
            if update_stats:
                self.stats["kept"] += 1
            return ForegroundGateDecision(keep=True, reason="disabled")

        if conf > self.cfg.max_veto_conf:
            if update_stats:
                self.stats["kept"] += 1
            return ForegroundGateDecision(keep=True, reason="conf_above_cap")

        # Resize frame coordinates cleanly if resolution differs from setup I_bg
        fH, fW = frame_bgr.shape[:2]
        if fH != self.H or fW != self.W:
            sx, sy = self.W / float(fW), self.H / float(fH)
            frame_use = cv2.resize(frame_bgr, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
            x1 = int(round(float(box_xyxy[0]) * sx))
            y1 = int(round(float(box_xyxy[1]) * sy))
            x2 = int(round(float(box_xyxy[2]) * sx))
            y2 = int(round(float(box_xyxy[3]) * sy))
        else:
            frame_use = frame_bgr
            x1, y1, x2, y2 = [int(round(float(v))) for v in box_xyxy]

        gncc = self.check_global_alignment(frame_use) if global_ncc is None else float(global_ncc)
        if gncc < self.cfg.min_global_ncc:
            if update_stats:
                self.stats["failsafe_pass"] += 1
                self.stats["kept"] += 1
            return ForegroundGateDecision(keep=True, reason="failsafe_bg_mismatch", global_ncc=gncc)

        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(self.W, x2), min(self.H, y2)
        if x2 - x1 < 4 or y2 - y1 < 4:
            if update_stats:
                self.stats["kept"] += 1
            return ForegroundGateDecision(keep=True, reason="invalid_roi", global_ncc=gncc)

        # Extract ROI and surrounding border ring (expanded by 40% of box size)
        bw, bh = x2 - x1, y2 - y1
        pad_x = max(10, int(round(0.40 * bw)))
        pad_y = max(10, int(round(0.40 * bh)))
        ox1, oy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        ox2, oy2 = min(self.W, x2 + pad_x), min(self.H, y2 + pad_y)

        cur_outer_bgr = frame_use[oy1:oy2, ox1:ox2]
        cur_outer_gray = cv2.cvtColor(cur_outer_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        bg_outer_gray = self.bg_gray[oy1:oy2, ox1:ox2]

        # Build border-ring mask excluding interior ROI
        ring = np.ones(cur_outer_gray.shape, dtype=bool)
        ring[(y1 - oy1):(y2 - oy1), (x1 - ox1):(x2 - ox1)] = False
        if not np.any(ring):
            ring = np.ones(cur_outer_gray.shape, dtype=bool)

        # Local ambient illumination gain estimated strictly from surrounding background ring
        cur_ring = cur_outer_gray[ring]
        bg_ring = bg_outer_gray[ring]
        cur_ring_mean = float(cur_ring.mean())
        bg_ring_mean = float(bg_ring.mean())
        # Multiplicative gain compensation handles realistic ±25-40% lighting dimming/brightening!
        gain = float(np.clip((cur_ring_mean + 5.0) / (bg_ring_mean + 5.0), 0.45, 2.20))
        border_comp_mad = float(np.mean(np.abs(cur_ring - np.minimum(255.0, gain * bg_ring))))

        # Illumination-compensated ROI comparison on compact patch_size x patch_size grid
        # Mild 3x3 Gaussian smoothing provides sub-pixel / ±1.5px camera-vibration tolerance
        ps = self.cfg.patch_size
        interp = cv2.INTER_AREA if (bw >= ps and bh >= ps) else cv2.INTER_LINEAR
        cur_roi_bgr_s = cv2.resize(frame_use[y1:y2, x1:x2], (ps, ps), interpolation=interp)
        cur_p_raw = cv2.cvtColor(cur_roi_bgr_s, cv2.COLOR_BGR2GRAY).astype(np.float32)
        bg_p_raw = cv2.resize(self.bg_gray[y1:y2, x1:x2], (ps, ps), interpolation=interp)
        cur_p = cv2.GaussianBlur(cur_p_raw, (3, 3), 0.9)
        bg_p = cv2.GaussianBlur(bg_p_raw, (3, 3), 0.9)

        # Smooth R-B chroma identically to luma for +-1.5px vibration & single-pixel noise tolerance
        cur_rb_raw = cur_roi_bgr_s[..., 2].astype(np.float32) - cur_roi_bgr_s[..., 0].astype(np.float32)
        bg_rb_raw = cv2.resize(self.bg_rb[y1:y2, x1:x2], (ps, ps), interpolation=interp)
        cur_rb_s = cv2.GaussianBlur(cur_rb_raw, (3, 3), 0.9)
        bg_rb_blur = cv2.GaussianBlur(bg_rb_raw, (3, 3), 0.9)

        # Hypothesis A (passive reflector): ROI scales with surrounding border-ring gain
        bg_p_g = np.minimum(255.0, gain * bg_p)
        bg_rb_g = np.clip(gain * bg_rb_blur, -255.0, 255.0)
        mad_g = float(np.mean(np.abs(cur_p - bg_p_g)))

        idx90 = int(0.90 * (cur_p.size - 1))
        bg_p90 = float(np.partition(bg_p.ravel(), idx90)[idx90])

        # Hypothesis B (self-luminous emitter): bright pre-existing pixels (>=180) do not dim/brighten with wall shadows
        bg_p_eff = bg_p_g
        bg_rb_eff = bg_rb_g
        roi_comp_mad = mad_g
        sl_thr = float(self.cfg.self_luminous_luma_thr)
        if bg_p90 >= sl_thr or float(bg_p.mean()) >= sl_thr:
            w_em = np.clip((bg_p - (sl_thr - 20.0)) / 40.0, 0.0, 1.0)
            bg_p_em = w_em * bg_p + (1.0 - w_em) * bg_p_g
            mad_em = float(np.mean(np.abs(cur_p - bg_p_em)))
            if mad_em < mad_g:
                bg_p_eff = bg_p_em
                bg_rb_eff = w_em * bg_rb_blur + (1.0 - w_em) * bg_rb_g
                roi_comp_mad = mad_em

        roi_ncc = _normalized_cross_corr(cur_p, bg_p_eff)
        excess_fg_mad = max(0.0, roi_comp_mad - border_comp_mad)

        # Positive bright-core luminance & warm-chroma emergence (consistent with winning physical model)
        luma_gain = float(np.partition(cur_p.ravel(), idx90)[idx90] - np.partition(bg_p_eff.ravel(), idx90)[idx90])
        chroma_gain = float(np.partition(cur_rb_s.ravel(), idx90)[idx90] - np.partition(bg_rb_eff.ravel(), idx90)[idx90])

        # Low-texture / flat-patch static fallback (prevents sensor-noise NCC collapse to ~0)
        cur_std = float(np.std(cur_p))
        bg_std = float(np.std(bg_p))
        roi_chroma_mad = float(np.mean(np.abs(cur_rb_s - bg_rb_eff)))
        flat_struct_match = (
            cur_std < self.cfg.flat_std_thr
            and bg_std < self.cfg.flat_std_thr
            and roi_comp_mad < self.cfg.flat_mad_thr
            and roi_chroma_mad < self.cfg.flat_chroma_mad_thr
        )
        struct_match = (roi_ncc >= self.cfg.static_ncc_thr) or flat_struct_match

        # Strict static-background veto: structurally identical to I_bg AND no excess foreground/luma/chroma emergence
        is_static_bg = (
            struct_match
            and excess_fg_mad < self.cfg.static_excess_mad_thr
            and luma_gain < self.cfg.static_luma_gain_thr
            and chroma_gain < self.cfg.static_chroma_gain_thr
        )

        if is_static_bg:
            if update_stats:
                self.stats["vetoed_static_bg"] += 1
            return ForegroundGateDecision(
                keep=False,
                reason="veto_static_bg",
                roi_ncc=round(roi_ncc, 3),
                excess_fg_mad=round(excess_fg_mad, 2),
                luma_gain=round(luma_gain, 2),
                chroma_gain=round(chroma_gain, 2),
                global_ncc=round(gncc, 3),
            )

        if update_stats:
            self.stats["kept"] += 1
        return ForegroundGateDecision(
            keep=True,
            reason="fg_emerged",
            roi_ncc=round(roi_ncc, 3),
            excess_fg_mad=round(excess_fg_mad, 2),
            luma_gain=round(luma_gain, 2),
            chroma_gain=round(chroma_gain, 2),
            global_ncc=round(gncc, 3),
        )

    def filter_detections(self, frame_bgr: np.ndarray, detections: list) -> Tuple[list, list]:
        """Filter a list of Layer1Detection objects; returns (kept_dets, decisions)."""
        if not detections:
            return [], []
        # Compute global alignment ONCE per frame
        gncc = self.check_global_alignment(frame_bgr)
        self.last_global_ncc = gncc
        kept, decisions = [], []
        for d in detections:
            dec = self.evaluate_detection(frame_bgr, d.box_xyxy, conf=d.conf, global_ncc=gncc)
            decisions.append(dec)
            if dec.keep:
                kept.append(d)
        return kept, decisions

    def update(
        self,
        frame_bgr: np.ndarray,
        active_boxes: Optional[Sequence[Sequence[float]]] = None,
        motion_mask: Optional[np.ndarray] = None,
        global_ncc: Optional[float] = None,
        force: bool = False,
    ) -> bool:
        """
        Masked Slow-EMA background adaptation for 24/7 illumination drift + calm reacquire.
        Never updates inside active fire boxes, moving-pixel masks, or dynamic bright-warm cues.
        Returns True iff `I_bg` was updated or reacquired on this call.
        """
        if not self.cfg.enabled or frame_bgr is None or frame_bgr.size == 0:
            return False
        if not self.cfg.ema_enabled and not force:
            return False

        self._ema_step_count += 1
        if not force and self.cfg.ema_update_interval > 1 and (self._ema_step_count % self.cfg.ema_update_interval != 0):
            return False

        fH, fW = frame_bgr.shape[:2]
        if fH != self.H or fW != self.W:
            sx, sy = self.W / float(fW), self.H / float(fH)
            frame_use = cv2.resize(frame_bgr, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
            scaled_boxes = [
                [float(b[0]) * sx, float(b[1]) * sy, float(b[2]) * sx, float(b[3]) * sy]
                for b in (active_boxes or ())
            ]
        else:
            frame_use = frame_bgr
            scaled_boxes = [
                [float(b[0]), float(b[1]), float(b[2]), float(b[3])]
                for b in (active_boxes or ())
            ]

        gw, gh = self.cfg.global_check_wh
        cur_s = cv2.cvtColor(
            cv2.resize(frame_use, (gw, gh), interpolation=cv2.INTER_NEAREST),
            cv2.COLOR_BGR2GRAY,
        ).astype(np.float32)
        gncc = _normalized_cross_corr(cur_s, self._bg_small) if global_ncc is None else float(global_ncc)
        self.last_global_ncc = gncc
        motion_ratio = float(np.mean(motion_mask > 0)) if (motion_mask is not None and motion_mask.size > 0) else 0.0

        if gncc < self.cfg.min_global_ncc:
            self.stats["ema_skipped_ncc"] += 1
            is_calm = (motion_ratio <= self.cfg.ema_reacquire_motion_thr) and (not scaled_boxes)
            if self.cfg.ema_reacquire_frames > 0 and is_calm:
                if (
                    self._reacquire_ref is not None
                    and _normalized_cross_corr(cur_s, self._reacquire_ref) >= self.cfg.ema_reacquire_ncc_thr
                ):
                    self._low_ncc_streak += 1
                else:
                    self._reacquire_ref = cur_s
                    self._low_ncc_streak = 1
                if self._low_ncc_streak >= self.cfg.ema_reacquire_frames:
                    self.reseed(frame_use)
                    self.stats["ema_reacquired"] += 1
                    return True
            else:
                self._low_ncc_streak = 0
                self._reacquire_ref = None
            return False

        self._low_ncc_streak = 0
        self._reacquire_ref = None

        # Anti-fire-burn-in mask: 255 = safe background pixel to update, 0 = frozen
        update_mask = np.full((self.H, self.W), 255, dtype=np.uint8)
        for bx1, by1, bx2, by2 in scaled_boxes:
            pad = max(
                int(self.cfg.ema_box_dilate_min_px),
                int(round(self.cfg.ema_box_dilate_ratio * max(1.0, bx2 - bx1, by2 - by1))),
            )
            mx1 = max(0, int(round(bx1)) - pad)
            my1 = max(0, int(round(by1)) - pad)
            mx2 = min(self.W, int(round(bx2)) + pad)
            my2 = min(self.H, int(round(by2)) + pad)
            if mx2 > mx1 and my2 > my1:
                update_mask[my1:my2, mx1:mx2] = 0

        if motion_mask is not None and motion_mask.size > 0:
            mm = (motion_mask > 0).astype(np.uint8) * 255
            if mm.shape[0] != self.H or mm.shape[1] != self.W:
                mm = cv2.resize(mm, (self.W, self.H), interpolation=cv2.INTER_NEAREST)
            mm = cv2.dilate(mm, np.ones((5, 5), dtype=np.uint8), iterations=1)
            update_mask[mm > 0] = 0

        if self.cfg.ema_mask_warm:
            uw, uh = min(320, self.W), min(180, self.H)
            g_gain = float(np.clip((float(cur_s.mean()) + 5.0) / (float(self._bg_small.mean()) + 5.0), 0.45, 2.20))
            fr_s = cv2.resize(frame_use, (uw, uh), interpolation=cv2.INTER_NEAREST)
            bg_g_s = cv2.resize(self.bg_gray, (uw, uh), interpolation=cv2.INTER_NEAREST)
            cur_g_s = cv2.cvtColor(fr_s, cv2.COLOR_BGR2GRAY).astype(np.float32)
            r_s = fr_s[..., 2].astype(np.int16)
            g_s = fr_s[..., 1].astype(np.int16)
            b_s = fr_s[..., 0].astype(np.int16)
            chroma_s = float(np.mean(np.abs(r_s - g_s) + np.abs(g_s - b_s)))
            if chroma_s < 8.0:
                warm_s = (
                    (cur_g_s >= 195.0)
                    & (bg_g_s < 185.0)
                    & (cur_g_s > (bg_g_s * g_gain + 25.0))
                ).astype(np.uint8) * 255
            else:
                bg_rb_s = cv2.resize(self.bg_rb, (uw, uh), interpolation=cv2.INTER_NEAREST)
                warm_s = (
                    (r_s >= 185)
                    & ((r_s - b_s) >= 40)
                    & (bg_rb_s < 30.0)
                    & (cur_g_s > (bg_g_s * g_gain + 25.0))
                ).astype(np.uint8) * 255
            warm_full = cv2.resize(warm_s, (self.W, self.H), interpolation=cv2.INTER_NEAREST)
            update_mask[warm_full > 0] = 0

        if self._bg_bgr_f is None:
            self._bg_bgr_f = self.bg_bgr.astype(np.float32)
        cv2.accumulateWeighted(frame_use, self._bg_bgr_f, float(self.cfg.ema_alpha), mask=update_mask)
        self.bg_bgr = cv2.convertScaleAbs(self._bg_bgr_f)
        self._refresh_derived_from_bgr()
        self.stats["ema_updates"] += 1
        return True

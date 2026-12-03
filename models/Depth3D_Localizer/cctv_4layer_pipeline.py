"""
Unified 4-Layer 1-Camera CCTV 3D Fire Localization Pipeline:
  Layer 1: FireBase-YOLO26n-Pose V6-KD (ONNX Runtime, FP32 or INT8, zero PyTorch needed)
  Layer 2: Fixed CCTV Calibration Profile (K, height_m, pitch_deg, roll_deg / R, C)
  Layer 3: Ground-Plane Ray-Casting + Pure-NumPy Direct Lifting Head (<0.05 ms)
  Layer 4: Multi-Target Temporal Tracker + Anti-Static-FP Flicker Gate + 3D Stabilizer (<1 ms)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from cctv_geometry_3d import (
    CCTVDirectLiftingHead,
    DEFAULT_LIFTING_WEIGHTS,
    calibrate_from_two_floor_points,
    floor_normal_from_tilt,
)
from dsnt_uncertainty import DEFAULT_DSNT_ONNX, DSNTUncertaintyEstimator
from pfire_bridge import DEFAULT_PFIRE_CORRECTOR_PATH, DualBranchFireSemantics, PFireAdaptiveCorrector
from stage2_roi_verifier import (
    DEFAULT_STAGE2_VERIFIER_ONNX,
    Stage2ContextROIVerifier,
    Stage2VerifierConfig,
)
from static_bg_foreground_gate import ForegroundGateConfig, StaticBackgroundForegroundGate
from static_elevation_prior import StaticRoomElevationPrior
from temporal_layer4 import Layer1Detection, Layer4Config, Layer4TemporalEngine, Layer4TrackOutput, TrackState


@dataclass
class CameraCalibrationProfile:
    """Layer 2 fixed CCTV camera parameters."""
    K: np.ndarray
    height_m: float
    pitch_deg: float = 20.0
    roll_deg: float = 0.0
    n_cam: Optional[np.ndarray] = None
    R_world_to_camera: Optional[np.ndarray] = None
    camera_position: Optional[np.ndarray] = None

    def floor_normal(self) -> np.ndarray:
        if self.n_cam is not None:
            n = np.asarray(self.n_cam, dtype=np.float64)
            return n / np.linalg.norm(n)
        if self.R_world_to_camera is not None:
            n = np.asarray(self.R_world_to_camera, dtype=np.float64)[:, 2]
            return n / np.linalg.norm(n)
        return floor_normal_from_tilt(self.pitch_deg, self.roll_deg)

    @classmethod
    def from_fov(
        cls,
        width: int,
        height: int,
        hfov_deg: float,
        height_m: float,
        pitch_deg: float,
        roll_deg: float = 0.0,
    ) -> "CameraCalibrationProfile":
        fx = (width / 2.0) / np.tan(np.deg2rad(hfov_deg / 2.0))
        K = np.array([[fx, 0.0, width / 2.0], [0.0, fx, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        return cls(K=K, height_m=height_m, pitch_deg=pitch_deg, roll_deg=roll_deg)

    @classmethod
    def from_two_floor_points(
        cls,
        width: int,
        height: int,
        height_m: float,
        uv1: Sequence[float],
        uv2: Sequence[float],
        dist1_m: float,
        dist2_m: float,
        pair_dist_m: Optional[float] = None,
        hfov_deg: float = 65.0,
        K_prior: Optional[np.ndarray] = None,
        slant_dist: bool = False,
        solve_focal: bool = False,
    ) -> "CameraCalibrationProfile":
        """Zero-chessboard 2-Point Field Calibration constructor for fixed CCTV cameras."""
        if K_prior is not None:
            K_init = np.asarray(K_prior, dtype=np.float64)
        else:
            fx = (width / 2.0) / np.tan(np.deg2rad(hfov_deg / 2.0))
            K_init = np.array([[fx, 0.0, width / 2.0], [0.0, fx, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        n_cam, K_out, pitch_deg, roll_deg, _ = calibrate_from_two_floor_points(
            uv1=uv1,
            uv2=uv2,
            K=K_init,
            height_m=height_m,
            dist1_m=dist1_m,
            dist2_m=dist2_m,
            pair_dist_m=pair_dist_m,
            slant_dist=slant_dist,
            solve_focal=solve_focal,
        )
        return cls(K=K_out, height_m=float(height_m), pitch_deg=pitch_deg, roll_deg=roll_deg, n_cam=n_cam)

    @classmethod
    def from_json(cls, path: Path | str) -> "CameraCalibrationProfile":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            K=np.asarray(d["K"], dtype=np.float64),
            height_m=float(d["height_m"]),
            pitch_deg=float(d.get("pitch_deg", 20.0)),
            roll_deg=float(d.get("roll_deg", 0.0)),
            n_cam=np.asarray(d["n_cam"], dtype=np.float64) if d.get("n_cam") is not None else None,
            R_world_to_camera=np.asarray(d["R_world_to_camera"], dtype=np.float64) if d.get("R_world_to_camera") is not None else None,
            camera_position=np.asarray(d["camera_position"], dtype=np.float64) if d.get("camera_position") is not None else None,
        )


def _letterbox(img_bgr: np.ndarray, new_shape: int = 768) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    H, W = img_bgr.shape[:2]
    r = min(new_shape / H, new_shape / W)
    nw, nh = int(round(W * r)), int(round(H * r))
    dw, dh = (new_shape - nw) / 2.0, (new_shape - nh) / 2.0
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
    return chw, r, (dw, dh)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45) -> List[int]:
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / (area_i + area_r - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return keep


@dataclass
class AdaptiveLayer1Config:
    """
    3-Tier Motion-Gated & Resolution-Adaptive Layer 1 Compute Cascade (A2 v2):
      - Tier 0 (~0.45 ms): 160x90 frame-diff motion + DYNAMIC flickering warm-flame cue +
                           flashover brightness-spike direct-to-Tier-2 trigger + periodic heartbeat.
      - Tier 1 (~100-185 ms): 384x384 or 512x512 M3_StemAndHeadFP32 fast full-frame scanner.
      - Tier 2 (~280-360 ms): 768x768 M3_StemAndHeadFP32 high-precision verification & FlameFoot,
                              with escalation hysteresis cooldown to preserve min_hits=2 continuity.
    """
    enabled: bool = True
    downscale_wh: Tuple[int, int] = (160, 90)
    motion_pixel_diff_thr: float = 18.0
    motion_area_ratio_thr: float = 0.004
    warm_cue_area_thr: float = 0.0010
    warm_diff_thr: float = 10.0           # Require warm pixels to actually change/flicker (ignores static yellow lamps!)
    flashover_white_thr: float = 0.004    # Sudden white-clipped pixel burst -> direct Tier 2 escalation
    heartbeat_interval: int = 5
    fast_conf_thr: float = 0.15           # Sensitive Tier-1 trigger to catch small distant flames (e.g. fire4)
    escalate_cooldown_frames: int = 2     # Keep Tier 2 warm for N frames after a Tier-1 candidate hit
    enable_small_roi_zoom: bool = False
    small_box_px: float = 72.0


class MotionGatedLayer1Gate:
    """Ultra-lightweight (~0.45 ms CPU) Tier-0 idle-frame suppressor with dynamic warm-flicker & flashover cues."""

    def __init__(self, cfg: AdaptiveLayer1Config):
        self.cfg = cfg
        self._prev_gray: Optional[np.ndarray] = None
        self.frame_count: int = 0
        self.cooldown_left: int = 0
        self.stats = {
            "total_frames": 0,
            "tier0_skip": 0,
            "tier1_fast_only": 0,
            "tier2_highres": 0,
            "tier2_roi_zoom": 0,
            "reasons": {},
        }

    def reset(self) -> None:
        self._prev_gray = None
        self.frame_count = 0
        self.cooldown_left = 0
        self.stats = {
            "total_frames": 0,
            "tier0_skip": 0,
            "tier1_fast_only": 0,
            "tier2_highres": 0,
            "tier2_roi_zoom": 0,
            "reasons": {},
        }

    def _bump_reason(self, reason: str) -> None:
        self.stats["reasons"][reason] = self.stats["reasons"].get(reason, 0) + 1

    def check(self, img_bgr: np.ndarray, has_active_track: bool = False) -> Tuple[bool, str]:
        self.frame_count += 1
        self.stats["total_frames"] += 1
        w, h = self.cfg.downscale_wh
        small = cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_NEAREST)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        prev = self._prev_gray
        self._prev_gray = gray

        if has_active_track:
            self._bump_reason("active_track")
            return True, "active_track"
        if prev is None:
            self._bump_reason("first_frame")
            return True, "first_frame"
        if self.cooldown_left > 0:
            self.cooldown_left -= 1
            self._bump_reason("cooldown_tier2")
            return True, "cooldown_tier2"

        diff = cv2.absdiff(gray, prev)

        # 1) Sudden flashover / white-clipped brightness burst -> escalate directly to Tier 2!
        white_burst = float(((gray >= 242) & (diff >= 25)).mean())
        if white_burst >= self.cfg.flashover_white_thr:
            self._bump_reason("flashover_direct")
            return True, "flashover_direct"

        if self.cfg.heartbeat_interval > 0 and (self.frame_count % self.cfg.heartbeat_interval == 0):
            self._bump_reason("heartbeat")
            return True, "heartbeat"

        # 2) Motion cue (pixel absdiff)
        motion_ratio = float((diff >= self.cfg.motion_pixel_diff_thr).mean())
        if motion_ratio >= self.cfg.motion_area_ratio_thr:
            self._bump_reason("motion")
            return True, "motion"

        # 3) Dynamic flickering warm-luminous flame cue (ignores static yellow porch/street lights!)
        b_ch = small[..., 0].astype(np.int16)
        g_ch = small[..., 1].astype(np.int16)
        r_ch = small[..., 2].astype(np.int16)
        warm_dynamic = (r_ch >= 185) & ((r_ch - b_ch) >= 40) & (r_ch >= (g_ch - 10)) & (diff >= self.cfg.warm_diff_thr)
        if float(warm_dynamic.mean()) >= self.cfg.warm_cue_area_thr:
            self._bump_reason("warm_cue")
            return True, "warm_cue"

        self._bump_reason("skip_idle")
        return False, "skip_idle"


class FireCCTV4LayerPipeline:
    """End-to-end 4-Layer CCTV 3D Fire Localization Pipeline (ONNX Runtime + Pure NumPy)."""

    def __init__(
        self,
        onnx_path: Path | str,
        camera: CameraCalibrationProfile,
        lifting_weights: Optional[Path | str] = DEFAULT_LIFTING_WEIGHTS,
        pfire_corrector_path: Optional[Path | str] = None,
        elevation_prior_path: Optional[Path | str] = None,
        elevation_prior: Optional[StaticRoomElevationPrior] = None,
        foreground_gate_path: Optional[Path | str] = None,
        foreground_gate: Optional[StaticBackgroundForegroundGate] = None,
        roi_verifier_path: Optional[Path | str] = None,
        roi_verifier: Optional[Stage2ContextROIVerifier] = None,
        roi_verifier_cfg: Optional[Stage2VerifierConfig] = None,
        dsnt_onnx_path: Optional[Path | str] = None,
        dsnt_estimator: Optional[DSNTUncertaintyEstimator] = None,
        layer4_cfg: Optional[Layer4Config] = None,
        fast_onnx_path: Optional[Path | str] = None,
        fast_imgsz: int = 512,
        adaptive_cfg: Optional[AdaptiveLayer1Config] = None,
        imgsz: int = 768,
        conf_thr: float = 0.50,
        iou_thr: float = 0.45,
        num_threads: int = 4,
    ):
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = num_threads
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.imgsz = int(imgsz)
        self.conf_thr = float(conf_thr)
        self.iou_thr = float(iou_thr)
        self.camera = camera

        # Optional Tier-1 Fast-Scan ONNX session (e.g., 512x512 M3_StemAndHeadFP32)
        if fast_onnx_path is not None and Path(fast_onnx_path).exists():
            self.fast_sess = ort.InferenceSession(str(fast_onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
            self.fast_input_name = self.fast_sess.get_inputs()[0].name
            self.fast_imgsz = int(fast_imgsz)
        else:
            self.fast_sess = None
            self.fast_input_name = None
            self.fast_imgsz = int(fast_imgsz)

        self.adaptive_cfg = adaptive_cfg
        self.adaptive_gate = MotionGatedLayer1Gate(adaptive_cfg) if (adaptive_cfg is not None and adaptive_cfg.enabled) else None

        self.lifting_head = CCTVDirectLiftingHead(lifting_weights) if lifting_weights is not None else None
        self.pfire_corrector = (
            PFireAdaptiveCorrector.load(pfire_corrector_path)
            if pfire_corrector_path is not None and Path(pfire_corrector_path).exists()
            else None
        )
        if elevation_prior is not None:
            self.elevation_prior: Optional[StaticRoomElevationPrior] = elevation_prior
        elif elevation_prior_path is not None and Path(elevation_prior_path).exists():
            self.elevation_prior = StaticRoomElevationPrior.load(elevation_prior_path)
        else:
            self.elevation_prior = None

        if foreground_gate is not None:
            self.foreground_gate: Optional[StaticBackgroundForegroundGate] = foreground_gate
        elif foreground_gate_path is not None and Path(foreground_gate_path).exists():
            self.foreground_gate = StaticBackgroundForegroundGate.load(foreground_gate_path)
        else:
            self.foreground_gate = None

        if roi_verifier is not None:
            self.roi_verifier: Optional[Stage2ContextROIVerifier] = roi_verifier
        elif roi_verifier_path is not None and Path(roi_verifier_path).exists():
            self.roi_verifier = Stage2ContextROIVerifier(roi_verifier_path, cfg=roi_verifier_cfg)
        else:
            self.roi_verifier = None

        if dsnt_estimator is not None:
            self.dsnt_estimator: Optional[DSNTUncertaintyEstimator] = dsnt_estimator
        elif dsnt_onnx_path is not None and Path(dsnt_onnx_path).exists():
            self.dsnt_estimator = DSNTUncertaintyEstimator(dsnt_onnx_path)
        else:
            self.dsnt_estimator = None

        self.layer4 = Layer4TemporalEngine(
            cfg=layer4_cfg or Layer4Config(),
            lifting_head=self.lifting_head,
            pfire_corrector=self.pfire_corrector,
            elevation_prior=self.elevation_prior,
            dsnt_estimator=self.dsnt_estimator,
            default_K=camera.K,
            default_height_m=camera.height_m,
            default_n_cam=camera.floor_normal(),
        )

    def set_static_background_reference(
        self,
        bg_bgr: np.ndarray,
        cfg: Optional[ForegroundGateConfig] = None,
        save_path: Optional[Path | str] = None,
    ) -> StaticBackgroundForegroundGate:
        """Attach 1-shot static background reference `I_bg` for Frame-1 static-FP veto (<0.25 ms/det)."""
        gate = StaticBackgroundForegroundGate(bg_bgr=bg_bgr, cfg=cfg)
        if save_path is not None:
            gate.save(save_path)
        self.foreground_gate = gate
        return gate

    def build_static_elevation_prior(
        self,
        bg_bgr: np.ndarray,
        backend: str = "dav2",
        save_path: Optional[Path | str] = None,
        attach_foreground_gate: bool = True,
        **kwargs,
    ) -> StaticRoomElevationPrior:
        """
        1-shot camera setup: build and attach a StaticRoomElevationPrior (and optionally the
        Frame-1 StaticBackgroundForegroundGate sharing the exact same `bg_bgr`!) from a single
        empty/background CCTV frame (`backend="dav2"` or `"depthart"`).
        """
        if backend == "depthart":
            prior = StaticRoomElevationPrior.from_background_image_depthart(
                bg_bgr, self.camera.K, self.camera.height_m, self.camera.floor_normal(), **kwargs
            )
        else:
            prior = StaticRoomElevationPrior.from_background_image_dav2(
                bg_bgr, self.camera.K, self.camera.height_m, self.camera.floor_normal(), **kwargs
            )
        if save_path is not None:
            prior.save(save_path)
        self.elevation_prior = prior
        self.layer4.elevation_prior = prior
        for t in self.layer4.tracks:
            if t.localizer is not None:
                t.localizer.elevation_prior = prior
        if attach_foreground_gate:
            self.foreground_gate = StaticBackgroundForegroundGate(bg_bgr=bg_bgr)
        return prior

    def reset(self) -> None:
        self.layer4.reset()
        if self.adaptive_gate is not None:
            self.adaptive_gate.reset()
        if self.foreground_gate is not None:
            self.foreground_gate.reset_stats()
        if self.roi_verifier is not None:
            self.roi_verifier.reset_stats()

    def _run_session(
        self,
        sess: ort.InferenceSession,
        input_name: str,
        imgsz: int,
        img_bgr: np.ndarray,
        conf_thr: float,
    ) -> List[Layer1Detection]:
        inp, r, (dw, dh) = _letterbox(img_bgr, imgsz)
        raw = sess.run(None, {input_name: inp})[0]
        preds = raw[0].T
        scores = preds[:, 4]
        mask = scores >= conf_thr
        if not np.any(mask):
            return []
        preds = preds[mask]
        scores = scores[mask]
        xc, yc, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        boxes = np.stack(
            [(xc - 0.5 * bw - dw) / r, (yc - 0.5 * bh - dh) / r, (xc + 0.5 * bw - dw) / r, (yc + 0.5 * bh - dh) / r],
            axis=1,
        )
        keep = _nms(boxes, scores, iou_thr=self.iou_thr)
        H, W = img_bgr.shape[:2]
        dets = []
        for idx in keep:
            b = boxes[idx]
            dets.append(
                Layer1Detection(
                    box_xyxy=[
                        float(np.clip(b[0], 0, W)), float(np.clip(b[1], 0, H)),
                        float(np.clip(b[2], 0, W)), float(np.clip(b[3], 0, H)),
                    ],
                    conf=float(scores[idx]),
                    kx=float(np.clip((preds[idx, 5] - dw) / r, 0, W - 1)),
                    ky=float(np.clip((preds[idx, 6] - dh) / r, 0, H - 1)),
                    kpt_vis=float(preds[idx, 7]),
                )
            )
        return dets

    def detect_layer1(self, img_bgr: np.ndarray, conf_thr: Optional[float] = None) -> List[Layer1Detection]:
        thr = self.conf_thr if conf_thr is None else float(conf_thr)
        return self._run_session(self.sess, self.input_name, self.imgsz, img_bgr, thr)

    def _refine_small_roi_zoom(self, img_bgr: np.ndarray, det: Layer1Detection, thr: float) -> Layer1Detection:
        """2x localized crop refinement for tiny distant fires (mapped cleanly back to full-frame coords)."""
        H, W = img_bgr.shape[:2]
        x1, y1, x2, y2 = det.box_xyxy
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        side = min(max(W, H) * 0.5, max(320.0, 5.0 * max(x2 - x1, y2 - y1)))
        rx1 = int(max(0, round(cx - 0.5 * side)))
        ry1 = int(max(0, round(cy - 0.5 * side)))
        rx2 = int(min(W, round(cx + 0.5 * side)))
        ry2 = int(min(H, round(cy + 0.5 * side)))
        if rx2 - rx1 < 64 or ry2 - ry1 < 64:
            return det
        crop = img_bgr[ry1:ry2, rx1:rx2]
        sub = self._run_session(self.sess, self.input_name, self.imgsz, crop, thr)
        if not sub:
            return det
        best = max(sub, key=lambda d: d.conf)
        if self.adaptive_gate is not None:
            self.adaptive_gate.stats["tier2_roi_zoom"] += 1
        return Layer1Detection(
            box_xyxy=[best.box_xyxy[0] + rx1, best.box_xyxy[1] + ry1, best.box_xyxy[2] + rx1, best.box_xyxy[3] + ry1],
            conf=max(det.conf, best.conf),
            kx=best.kx + rx1,
            ky=best.ky + ry1,
            kpt_vis=best.kpt_vis,
        )

    def detect_layer1_adaptive(
        self,
        img_bgr: np.ndarray,
        has_active_track: bool = False,
        conf_thr: Optional[float] = None,
    ) -> List[Layer1Detection]:
        """3-Tier Adaptive Cascade: Tier 0 Motion/Warm Gate -> Tier 1 512px Fast-Scan -> Tier 2 768px High-Res."""
        thr = self.conf_thr if conf_thr is None else float(conf_thr)
        if self.adaptive_gate is None or self.adaptive_cfg is None:
            return self.detect_layer1(img_bgr, conf_thr=thr)

        should_scan, reason = self.adaptive_gate.check(img_bgr, has_active_track=has_active_track)
        if not should_scan:
            self.adaptive_gate.stats["tier0_skip"] += 1
            return []

        # Direct Tier-2 fast-path for active tracks, flashover bursts, or active escalation cooldown
        direct_tier2 = has_active_track or reason in ("flashover_direct", "cooldown_tier2")

        # Tier 1: Fast scan (384px or 512px) when not on direct Tier-2 path
        if self.fast_sess is not None and not direct_tier2:
            fast_cands = self._run_session(
                self.fast_sess, self.fast_input_name, self.fast_imgsz, img_bgr, self.adaptive_cfg.fast_conf_thr
            )
            if not fast_cands:
                self.adaptive_gate.stats["tier1_fast_only"] += 1
                return []
            # Arm short hysteresis cooldown so consecutive frames stay at Tier 2 for min_hits=2 continuity
            self.adaptive_gate.cooldown_left = max(self.adaptive_gate.cooldown_left, self.adaptive_cfg.escalate_cooldown_frames)

        # Tier 2: Full 768px high-precision verification & exact FlameFoot keypoint
        self.adaptive_gate.stats["tier2_highres"] += 1
        dets = self._run_session(self.sess, self.input_name, self.imgsz, img_bgr, thr)
        if not dets and reason == "cooldown_tier2":
            # False alarm cleared cleanly at Tier 2 -> drop cooldown immediately
            self.adaptive_gate.cooldown_left = 0
        if self.adaptive_cfg.enable_small_roi_zoom and dets:
            refined = []
            for d in dets:
                bw = d.box_xyxy[2] - d.box_xyxy[0]
                bh = d.box_xyxy[3] - d.box_xyxy[1]
                if max(bw, bh) < self.adaptive_cfg.small_box_px:
                    refined.append(self._refine_small_roi_zoom(img_bgr, d, thr))
                else:
                    refined.append(d)
            dets = refined
        return dets

    def process_frame(
        self,
        img_bgr: np.ndarray,
        camera_override: Optional[CameraCalibrationProfile] = None,
    ) -> List[Layer4TrackOutput]:
        cam = camera_override or self.camera
        has_active = any(t.state in (TrackState.CANDIDATE, TrackState.CONFIRMED) for t in self.layer4.tracks)
        dets = self.detect_layer1_adaptive(img_bgr, has_active_track=has_active)
        if self.foreground_gate is not None and dets:
            dets, _ = self.foreground_gate.filter_detections(img_bgr, dets)
        if self.roi_verifier is not None and dets:
            dets, _ = self.roi_verifier.filter_detections(img_bgr, dets)
        return self.layer4.step(
            detections=dets,
            frame_bgr=img_bgr,
            image_size=(int(img_bgr.shape[1]), int(img_bgr.shape[0])),
            K=cam.K,
            n_cam=cam.floor_normal(),
            height_m=cam.height_m,
            R_world_to_camera=cam.R_world_to_camera,
            camera_position=cam.camera_position,
        )

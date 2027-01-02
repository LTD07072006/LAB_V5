"""
Stage-2 Context ROI Verifier (Pure ONNX Runtime + NumPy, Zero PyTorch)
======================================================================
Lightweight 4-channel MobileNetV3-Small classifier operating on a 2.5x expanded
context square (160x160) around each Layer-1 YOLO detection:

    Input tensor : (1, 4, 160, 160) float32
      - Channels 0..2: RGB normalized with ImageNet mean/std
      - Channel 3    : Binary target mask `M_box` (1.0 inside Layer-1 bbox, 0.0 in 2.5x context ring)
    Output tensor: (1,) float32 logit -> p_fire = sigmoid(logit)

Why 2.5x context + M_box?
  - Standard YOLO detection heads focus tightly on the proposal receptive field, struggling
    to distinguish small uncontrolled flames from contextual confusers (gas stove burner with
    pot/pan, red lamp in mist, ceiling spotlight, bright warm poster/reflection).
  - Lowering Layer-1 proposal threshold (e.g., 0.50 -> 0.28) lifts Recall on faint/hazy/early
    fires, while Stage-2 verifies each candidate in ~4-7 ms CPU (0 ms on empty frames!).

Author: FireGrounder-4L
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort


DEFAULT_STAGE2_VERIFIER_ONNX = Path(__file__).resolve().parent / "weights" / "stage2_roi_verifier_micro_v2.onnx"
LEGACY_STAGE2_VERIFIER_MNV3S_ONNX = Path(__file__).resolve().parent / "weights" / "stage2_roi_verifier_mnv3s.onnx"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


@dataclass
class Stage2VerifierConfig:
    """Configuration for Stage-2 Context ROI Verification."""
    crop_size: int = 160
    ctx_scale: float = 2.5
    # Decision mode:
    #   "geom_mean"  : (Recommended Unified Default) keep iff sqrt(l1_conf * p_fire) >= fused_thr
    #   "gate"       : keep iff (l1_conf >= bypass_high_conf) OR (p_fire >= ver_thr)
    #   "soft_rescue": keep iff (l1_conf >= high_conf_thr and p_fire >= high_conf_ver_floor)
    #                        OR (l1_conf <  high_conf_thr and p_fire >= ver_thr)
    mode: str = "geom_mean"
    ver_thr: float = 0.425                 # Val-calibrated F1-optimal threshold (Val AUC=0.9958)
    high_conf_thr: float = 0.50            # Boundary separating standard L1 detections from rescued low-conf proposals
    high_conf_ver_floor: float = 0.25      # Veto even high-conf L1 FPs when Stage-2 strongly rejects (p_fire < floor)
    bypass_high_conf: float = 1.01         # >=1.0 disables unconditional bypass so extreme confusers can still be checked
    fused_thr: float = 0.45                # Geometric-mean threshold sqrt(l1_conf * p_fire) >= 0.45
    max_candidates_per_frame: int = 8      # Hard CPU budget guard on cluttered frames


@dataclass
class VerifierDecision:
    keep: bool
    p_fire: float
    l1_conf: float
    fused_score: float
    reason: str


def extract_context_crop_4ch(
    img_bgr: np.ndarray,
    box_xyxy: Sequence[float],
    crop_size: int = 160,
    ctx_scale: float = 2.5,
) -> Optional[np.ndarray]:
    """
    Build the exact (1, 4, crop_size, crop_size) float32 tensor used during training:
      - 2.5x expanded square around box_xyxy, padded with (114, 114, 114) at image borders
      - RGB ImageNet-normalized in channels 0..2
      - Binary M_box mask (0.0 / 1.0) marking the exact Layer-1 bbox in channel 3
    """
    if img_bgr is None or img_bgr.size == 0:
        return None
    H, W = img_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bw, bh = max(4.0, x2 - x1), max(4.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    side = max(max(bw, bh) * float(ctx_scale), 64.0)

    sx1 = int(round(cx - 0.5 * side))
    sy1 = int(round(cy - 0.5 * side))
    sx2 = int(round(cx + 0.5 * side))
    sy2 = int(round(cy + 0.5 * side))

    pad_l = max(0, -sx1)
    pad_t = max(0, -sy1)
    pad_r = max(0, sx2 - W)
    pad_b = max(0, sy2 - H)

    cx1, cy1 = max(0, sx1), max(0, sy1)
    cx2, cy2 = min(W, sx2), min(H, sy2)
    if cx2 <= cx1 + 2 or cy2 <= cy1 + 2:
        return None

    patch = img_bgr[cy1:cy2, cx1:cx2]
    if pad_l or pad_t or pad_r or pad_b:
        patch = cv2.copyMakeBorder(
            patch, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )

    ph, pw = patch.shape[:2]
    rgb = cv2.cvtColor(
        cv2.resize(patch, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR),
        cv2.COLOR_BGR2RGB,
    )

    x_rgb = (rgb.astype(np.float32) * (1.0 / 255.0)).transpose(2, 0, 1)
    x_rgb = (x_rgb - IMAGENET_MEAN) / IMAGENET_STD

    mx1 = int(np.clip(round((x1 - sx1) / max(1, pw) * crop_size), 0, crop_size - 1))
    my1 = int(np.clip(round((y1 - sy1) / max(1, ph) * crop_size), 0, crop_size - 1))
    mx2 = int(np.clip(round((x2 - sx1) / max(1, pw) * crop_size), mx1 + 1, crop_size))
    my2 = int(np.clip(round((y2 - sy1) / max(1, ph) * crop_size), my1 + 1, crop_size))

    x_msk = np.zeros((1, crop_size, crop_size), dtype=np.float32)
    x_msk[0, my1:my2, mx1:mx2] = 1.0

    x4 = np.concatenate([x_rgb, x_msk], axis=0)[None, :, :, :]
    return np.ascontiguousarray(x4, dtype=np.float32)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = float(np.exp(-x))
        return 1.0 / (1.0 + z)
    z = float(np.exp(x))
    return z / (1.0 + z)


class Stage2ContextROIVerifier:
    """Pure-ONNX Stage-2 Context ROI Verifier (~140 KB MicroContextVerifierV2, ~1 ms/ROI on CPU)."""

    def __init__(
        self,
        onnx_path: Path | str = DEFAULT_STAGE2_VERIFIER_ONNX,
        cfg: Optional[Stage2VerifierConfig] = None,
        num_threads: int = 2,
    ):
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"Stage-2 ROI Verifier ONNX not found: {self.onnx_path}")
        self.cfg = cfg or Stage2VerifierConfig()
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = int(num_threads)
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(
            str(self.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.sess.get_inputs()[0].name
        self.output_name = self.sess.get_outputs()[0].name
        self.stats: Dict[str, int] = {"checked": 0, "kept": 0, "rejected": 0, "bypassed": 0}

    def reset_stats(self) -> None:
        self.stats = {"checked": 0, "kept": 0, "rejected": 0, "bypassed": 0}

    def score_roi(self, img_bgr: np.ndarray, box_xyxy: Sequence[float]) -> float:
        """Return calibrated fire probability p_fire in [0, 1] for a single candidate box."""
        x4 = extract_context_crop_4ch(
            img_bgr,
            box_xyxy,
            crop_size=self.cfg.crop_size,
            ctx_scale=self.cfg.ctx_scale,
        )
        if x4 is None:
            return 0.0
        out = self.sess.run([self.output_name], {self.input_name: x4})[0]
        logit = float(np.asarray(out).reshape(-1)[0])
        return _sigmoid(logit)

    def verify_detection(
        self,
        img_bgr: np.ndarray,
        box_xyxy: Sequence[float],
        l1_conf: float,
    ) -> VerifierDecision:
        """Evaluate one Layer-1 detection and decide whether to keep or reject it."""
        c = self.cfg
        if l1_conf >= c.bypass_high_conf:
            self.stats["bypassed"] += 1
            self.stats["kept"] += 1
            return VerifierDecision(True, 1.0, float(l1_conf), float(l1_conf), "bypass_high_conf")

        self.stats["checked"] += 1
        p_fire = self.score_roi(img_bgr, box_xyxy)
        fused = float(np.sqrt(max(0.0, l1_conf) * max(0.0, p_fire)))

        if c.mode == "gate":
            keep = p_fire >= c.ver_thr
            reason = "ver_pass" if keep else "ver_reject_gate"
        elif c.mode == "geom_mean":
            keep = fused >= c.fused_thr
            reason = "ver_pass_geom" if keep else "ver_reject_geom"
        else:
            # Default: "soft_rescue"
            if l1_conf >= c.high_conf_thr:
                keep = p_fire >= c.high_conf_ver_floor
                reason = "high_conf_pass" if keep else "high_conf_veto"
            else:
                keep = p_fire >= c.ver_thr
                reason = "low_conf_rescued" if keep else "low_conf_rejected"

        if keep:
            self.stats["kept"] += 1
        else:
            self.stats["rejected"] += 1
        return VerifierDecision(keep, p_fire, float(l1_conf), fused, reason)

    def filter_detections(
        self,
        img_bgr: np.ndarray,
        detections: Sequence,
    ) -> Tuple[List, List[VerifierDecision]]:
        """
        Filter a list of Layer1Detection objects.
        Returns (kept_detections, all_decisions_in_input_order).
        """
        if not detections:
            return [], []

        # Process highest-confidence Layer-1 proposals first up to CPU budget
        order = sorted(range(len(detections)), key=lambda i: float(detections[i].conf), reverse=True)
        limit = self.cfg.max_candidates_per_frame
        kept = []
        decisions: List[Optional[VerifierDecision]] = [None] * len(detections)

        for rank, idx in enumerate(order):
            d = detections[idx]
            if rank >= limit:
                decisions[idx] = VerifierDecision(False, 0.0, float(d.conf), 0.0, "budget_cap")
                continue
            dec = self.verify_detection(img_bgr, d.box_xyxy, float(d.conf))
            decisions[idx] = dec
            if dec.keep:
                kept.append(d)

        return kept, [dec for dec in decisions if dec is not None]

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
from pfire_bridge import DEFAULT_PFIRE_CORRECTOR_PATH, DualBranchFireSemantics, PFireAdaptiveCorrector
from static_elevation_prior import StaticRoomElevationPrior
from temporal_layer4 import Layer1Detection, Layer4Config, Layer4TemporalEngine, Layer4TrackOutput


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
        layer4_cfg: Optional[Layer4Config] = None,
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

        self.layer4 = Layer4TemporalEngine(
            cfg=layer4_cfg or Layer4Config(),
            lifting_head=self.lifting_head,
            pfire_corrector=self.pfire_corrector,
            elevation_prior=self.elevation_prior,
            default_K=camera.K,
            default_height_m=camera.height_m,
            default_n_cam=camera.floor_normal(),
        )

    def build_static_elevation_prior(
        self,
        bg_bgr: np.ndarray,
        backend: str = "dav2",
        save_path: Optional[Path | str] = None,
        **kwargs,
    ) -> StaticRoomElevationPrior:
        """
        1-shot camera setup: build and attach a StaticRoomElevationPrior from a single empty/background
        CCTV frame (`backend="dav2"` or `"depthart"`), optionally saving to `.npz` for zero-PyTorch runtime.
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
        return prior

    def reset(self) -> None:
        self.layer4.reset()

    def detect_layer1(self, img_bgr: np.ndarray, conf_thr: Optional[float] = None) -> List[Layer1Detection]:
        thr = self.conf_thr if conf_thr is None else float(conf_thr)
        inp, r, (dw, dh) = _letterbox(img_bgr, self.imgsz)
        raw = self.sess.run(None, {self.input_name: inp})[0]
        preds = raw[0].T
        scores = preds[:, 4]
        mask = scores >= thr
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

    def process_frame(
        self,
        img_bgr: np.ndarray,
        camera_override: Optional[CameraCalibrationProfile] = None,
    ) -> List[Layer4TrackOutput]:
        cam = camera_override or self.camera
        dets = self.detect_layer1(img_bgr)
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

# -*- coding: utf-8 -*-
"""
pipeline.py — End-to-end: FireBase-YOLO26 → Depth → FireLocalizer3D
====================================================================

Nối 3 module lại thành một luồng chạy được, dùng cho cả ảnh, video và webcam.

────────────────────────────────────────────────────────────────────────────
Ba chế độ depth
────────────────────────────────────────────────────────────────────────────
  --depth relative   DepthART relative / Depth Anything  → depth_normalized, zone
                     (nhanh, chạy được CPU, KHÔNG có xyz_metric)

  --depth metric     DepthART metric indoor/outdoor      → xyz_metric (mét)
                     (cần --intrinsics; chậm hơn nhiều trên CPU vì TinyViM)

  --depth none       Bỏ qua depth, chỉ chạy detector (nhanh nhất, hữu ích để
                     kiểm tra YOLO)

────────────────────────────────────────────────────────────────────────────
Ví dụ
────────────────────────────────────────────────────────────────────────────
  # Ảnh đơn, relative depth
  python pipeline.py --image fire.jpg --out out/

  # Video + metric depth (đã calibrate)
  python pipeline.py --source video.mp4 --depth metric \
      --intrinsics intrinsics.json --domain indoor --out out/

  # Webcam, relative depth, có hiện depth map
  python pipeline.py --source 0 --show-depth --out out/

  # Bỏ qua YOLO (dùng keypoint cho sẵn) — tách lỗi khi debug depth
  python pipeline.py --image fire.jpg --keypoints 112,150 224,160

────────────────────────────────────────────────────────────────────────────
⚠️  Về FireBase-YOLO26 weights
────────────────────────────────────────────────────────────────────────────
Mặc định tìm tại:
  models/FireBase_YOLO26/training_runs/firebase_yolo26n/weights/best.pt

Nếu không có file này (git đã .gitignore *.pt), truyền --weights <path>.
Xem README.md phần "Cài đặt YOLO weights".
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from localizer_3d import CameraIntrinsics, FireLocalizer3D, FireLocation3D  # noqa: E402

REPO_ROOT = _HERE.parent.parent

_CANDIDATE_WEIGHTS = [
    REPO_ROOT / "models" / "FireBase_YOLO26" / "best.pt",
    REPO_ROOT / "models" / "FireBase_YOLO26" / "training_runs" / "firebase_yolo26n_trained" / "weights" / "best.pt",
    REPO_ROOT / "models" / "FireBase_YOLO26" / "training_runs" / "firebase_yolo26n" / "weights" / "best.pt",
]
DEFAULT_WEIGHTS = next((p for p in _CANDIDATE_WEIGHTS if p.exists()), _CANDIDATE_WEIGHTS[0])

# Màu BGR
ZONE_COLOR = {"NEAR": (0, 0, 255), "MID": (0, 200, 255), "FAR": (0, 220, 0)}
FIRE_COLOR = (0, 140, 255)


# ─────────────────────────────────────────────────────────────────────────────
#  Detector wrapper
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Detection:
    """Một vùng lửa phát hiện được."""
    bbox: tuple[int, int, int, int]     # x1, y1, x2, y2
    conf: float
    keypoint: Optional[tuple[float, float]]  # (kx, ky) — gốc lửa
    uncertainty: Optional[dict] = None       # post-hoc 2D covariance, optional
    # ── 3 tang (soft policy) ──────────────────────────────────────────
    guard_action: str = ""        # ok | snap | ok_low_conf | ok_ir | reject | ""
    guard_conf: float = 1.0       # do tin cay cua guard (1.0 / 0.9 / 0.5 / 0.4 / 0.0)
    status: str = "spray"         # spray | tracking | dropped
    risk_flag: bool = False       # co canh bao rui ro (khong loc bo)
    track_hits: int = 0           # so frame da theo doi
    flicker: float = 0.0          # do bien thien cua vung lua (0..~1)
    # ── Saliency ranking (Huong 3) ────────────────────────────────────
    saliency: float = 0.0         # Chi so Saliency vat ly (Area * Conf * Floor_bias)
    rank: int = 1                 # Thu tu uu tien: 1 = Primary Fire
    is_primary: bool = False      # Co phai ngon lua chinh khong
    location: Optional[FireLocation3D] = None  # Toa do 3D dinh vi duoc tu depth


def compute_saliency(
    bbox: tuple[int, int, int, int],
    conf: float,
    keypoint: Optional[tuple[float, float]],
    img_h: int,
    img_w: int,
    guard_conf: float = 1.0,
) -> float:
    """
    Tính chỉ số Saliency vật lý đám cháy cho một detection.

    Quy tắc vật lý:
      - Area: đám cháy lớn nguy hiểm hơn tàn lửa nhỏ.
      - Floor bias: chân bấc nằm gần sàn (y_max) là nguồn gốc phát tán lửa (ignition origin).
      - Conf & Guard: độ tin cậy từ YOLO và bộ lọc quang phổ.

    S = conf * guard_conf * (1.0 + 0.5 * sqrt(norm_area)) * (1.0 + 0.3 * norm_y)
    """
    x1, y1, x2, y2 = bbox
    w = max(1, x2 - x1)
    h = max(1, y2 - y1)
    norm_area = float(w * h) / max(1.0, float(img_h * img_w))
    area_weight = 1.0 + 0.5 * math.sqrt(norm_area)

    ky = keypoint[1] if keypoint is not None else float(y2)
    norm_y = max(0.0, min(1.0, float(ky) / max(1.0, float(img_h))))
    floor_bias = 1.0 + 0.3 * norm_y

    return float(conf * guard_conf * area_weight * floor_bias)


def rank_detections_by_saliency(
    dets: list[Detection],
    img_h: int,
    img_w: int,
) -> list[Detection]:
    """
    Sắp xếp danh sách detections theo Saliency giảm dần (Primary Fire đứng đầu).
    Gán rank (1, 2, ...), saliency và cờ is_primary.
    """
    if not dets:
        return []
    for d in dets:
        d.saliency = compute_saliency(
            bbox=d.bbox,
            conf=d.conf,
            keypoint=d.keypoint,
            img_h=img_h,
            img_w=img_w,
            guard_conf=d.guard_conf,
        )
    ranked = sorted(dets, key=lambda d: d.saliency, reverse=True)
    for i, d in enumerate(ranked):
        d.rank = i + 1
        d.is_primary = (i == 0)
    return ranked


def select_primary_fire(
    dets: list[Detection],
    img_h: int,
    img_w: int,
) -> Optional[Detection]:
    """
    Chọn ngọn lửa chính (Primary Fire) duy nhất từ danh sách detections.
    Nếu không có detection nào, trả về None.
    """
    if not dets:
        return None
    ranked = rank_detections_by_saliency(dets, img_h, img_w)
    return ranked[0]


@dataclass
class _PendingTrack:
    """Mot detection chua du chac chan, dang duoc theo doi qua nhieu frame."""
    cx: float
    cy: float
    box: tuple[int, int, int, int]
    kpt: tuple[float, float]
    hits: int = 1
    counts: deque = field(default_factory=lambda: deque(maxlen=6))

    def update(self, box, kpt, count: float) -> None:
        self.box = box
        self.kpt = kpt
        self.cx = (box[0] + box[2]) / 2.0
        self.cy = (box[1] + box[3]) / 2.0
        self.hits += 1
        self.counts.append(count)

    def flicker(self) -> float:
        """He so bien thien (std/mean) cua dien tich vung lua qua cac frame.

        Lua nhap nhay -> cao. Tham/den dung im -> gan 0.
        """
        if len(self.counts) < 3:
            return 0.0
        arr = np.asarray(self.counts, dtype=np.float32)
        m = float(arr.mean())
        if m <= 1e-3:
            return 0.0
        return float(arr.std() / m)


class FireDetector:
    """
    Bọc FireBase-YOLO26. Import ultralytics lazily để phần depth/localizer
    vẫn chạy được khi chưa cài ultralytics.
    """

    def __init__(
        self,
        weights: str | Path = DEFAULT_WEIGHTS,
        conf: float = 0.20,
        imgsz: int = 384,
        device: Optional[str] = None,
        uncertainty_checkpoint: str | Path | None = None,
        fire_guard: bool = False,
        guard_min_conf: float = 0.5,
    ):
        self.weights = Path(weights)
        self.conf = conf
        self.imgsz = imgsz
        self.device = device or ("cuda:0" if _cuda_ok() else "cpu")
        self.fire_guard = fire_guard
        # Chi chap nhan keypoint co do tin cay >= nguong nay de chot toa do 3D.
        # ok=1.0 | snap=0.9 | ok_ir=0.5 | ok_low_conf=0.4 -> 0.4 bi loai.
        self.guard_min_conf = float(guard_min_conf)
        self._guard_fn = None
        # 3 tang: so frame toi thieu + nguong nhap nhay de nang "tracking" -> "spray"
        self.track_frames = 3
        self.flicker_min = 0.02
        self.track_gate_px = 120.0
        self._tracks: list[_PendingTrack] = []
        self._model = None
        self._pt_filter = None  # EMA filter
        self.uncertainty_checkpoint = Path(uncertainty_checkpoint) if uncertainty_checkpoint else None
        self._uncertainty = None

    # ── Load ──────────────────────────────────────────────────────────
    def load(self) -> None:
        if self._model is not None:
            return
        if not self.weights.exists():
            raise FileNotFoundError(
                f"Không tìm thấy FireBase-YOLO26 weights:\n  {self.weights}\n\n"
                f"  File này bị .gitignore (*.pt) nên không có trong repo.\n"
                f"  → Tải/copy best.pt vào đúng chỗ trên, hoặc truyền --weights.\n"
                f"  → Hoặc chạy pipeline KHÔNG cần YOLO: --keypoints x,y  (xem --help)"
            )
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError(
                "Chưa cài 'ultralytics' — cần cho FireBase-YOLO26.\n"
                "  → pip install ultralytics\n"
                "  → Hoặc bỏ qua YOLO: dùng --keypoints x,y để chạy phần depth."
            )
        self._model = YOLO(str(self.weights))
        self._ema_alpha = 0.65
        if self.uncertainty_checkpoint:
            import importlib.util
            module_path = self.weights.resolve().parents[1] / "posthoc_uncertainty.py"
            if not module_path.exists():
                module_path = Path(__file__).resolve().parents[1] / "FireBase_YOLO26" / "posthoc_uncertainty.py"
            spec = importlib.util.spec_from_file_location("firegrounder_posthoc_uncertainty", module_path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot load uncertainty module: {module_path}")
            module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
            self._uncertainty = module.PostHocKeypointUncertainty.load(self.uncertainty_checkpoint)

    def _get_guard(self):
        """Nap guard tu tools/fire_guard.py (khong bat buoc phai co)."""
        if self._guard_fn is not None:
            return self._guard_fn
        import sys

        here = Path(__file__).resolve()
        for cand in (here.parents[2] / "tools", here.parents[1] / "tools"):
            if (cand / "fire_guard.py").is_file():
                sys.path.insert(0, str(cand))
                break
        try:
            from fire_guard import guard_keypoint  # type: ignore
            self._guard_fn = guard_keypoint
        except Exception as e:  # pragma: no cover
            print(f"[warn] --fire-guard: khong nap duoc tools/fire_guard.py ({e}) -> tat guard")
            self._guard_fn = False
        return self._guard_fn

    @staticmethod
    def _fire_count(pil, box) -> float:
        """So pixel 'giong lua' trong box — dung lam tin hieu nhap nhay."""
        try:
            import sys as _sys
            for _td in (Path(__file__).resolve().parents[2] / "tools",):
                if (_td / "fire_guard.py").is_file() and str(_td) not in _sys.path:
                    _sys.path.insert(0, str(_td))
            from fire_guard import fire_mask
        except Exception:
            return 0.0
        a = np.asarray(pil.convert("RGB"))
        x0, y0, x1, y1 = [int(v) for v in box]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(a.shape[1], x1), min(a.shape[0], y1)
        if x1 <= x0 or y1 <= y0:
            return 0.0
        return float(fire_mask(a)[y0:y1, x0:x1].sum())

    def _update_track(self, det: Detection, count: float):
        """Cap nhat track cho detection chua chac chan. Tra ve (promoted, hits, flicker)."""
        cx = (det.bbox[0] + det.bbox[2]) / 2.0
        cy = (det.bbox[1] + det.bbox[3]) / 2.0
        best, bestd = None, self.track_gate_px
        for t in self._tracks:
            d = ((t.cx - cx) ** 2 + (t.cy - cy) ** 2) ** 0.5
            if d < bestd:
                best, bestd = t, d
        if best is None:
            best = _PendingTrack(cx=cx, cy=cy, box=det.bbox, kpt=det.keypoint)
            best.counts.append(count)
            self._tracks.append(best)
        else:
            best.update(det.bbox, det.keypoint, count)

        fl = best.flicker()
        promoted = best.hits >= self.track_frames and fl >= self.flicker_min
        if promoted:
            self._tracks.remove(best)
        return promoted, best.hits, fl

    def reset_track(self) -> None:
        self._pt_filter = None
        self._tracks.clear()

    # ── Detect ────────────────────────────────────────────────────────
    def detect(self, frame: np.ndarray) -> list[Detection]:
        self.load()
        H, W = frame.shape[:2]
        results = self._model.predict(
            frame, conf=self.conf, imgsz=self.imgsz,
            device=self.device, verbose=False,
        )[0]

        out: list[Detection] = []
        boxes = getattr(results, "boxes", None)
        kps = getattr(results, "keypoints", None)
        if boxes is None or len(boxes) == 0:
            self.reset_track()
            return out

        boxes_xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        kp_xy = None
        if kps is not None and len(kps.xy) > 0:
            kp_xy = kps.xy.cpu().numpy()

        guard_fn = self._get_guard() if self.fire_guard else None
        guarded_out = 0
        low_conf_out = 0

        for i, (bx, cf) in enumerate(zip(boxes_xyxy, confs)):
            kpt = None
            if kp_xy is not None and i < len(kp_xy) and len(kp_xy[i]) > 0:
                raw = (float(kp_xy[i][0][0]), float(kp_xy[i][0][1]))
                kpt = self._smooth(raw)

            bbox = (int(bx[0]), int(bx[1]), int(bx[2]), int(bx[3]))

            det = Detection(bbox=bbox, conf=float(cf), keypoint=kpt)
            count_in_box = 0.0

            if guard_fn and kpt is not None:
                try:
                    from PIL import Image as _Image
                    pil = _Image.fromarray(frame[:, :, ::-1])  # BGR -> RGB
                    res = guard_fn(pil, bbox, kpt)
                except Exception as e:
                    print(f"[warn] fire-guard loi ({e}) -> bo qua guard cho detection nay")
                    res = None

                if res is not None:
                    det.guard_action = res.action
                    det.guard_conf = float(res.confidence)

                    if res.action == "reject":
                        det.status = "dropped"
                        guarded_out += 1
                        continue                      # khong dua vao ket qua

                    if res.action in ("ok", "snap"):
                        det.status = "spray"
                        det.keypoint = res.kpt
                        if res.box is not None:
                            det.bbox = tuple(int(v) for v in res.box)

                    else:                             # ok_low_conf / ok_ir
                        det.keypoint = res.kpt
                        if res.box is not None:
                            det.bbox = tuple(int(v) for v in res.box)
                        det.risk_flag = True
                        count_in_box = self._fire_count(pil, det.bbox)
                        promoted, hits, fl = self._update_track(det, count_in_box)
                        det.status = "spray" if promoted else "tracking"
                        det.track_hits = hits
                        det.flicker = fl
                        if not promoted:
                            low_conf_out += 1

            out.append(det)
            continue

        if guarded_out or low_conf_out:
            tracking = sum(1 for d in out if d.status == "tracking")
            print(f"[guard] reject={guarded_out} | tracking={tracking} "
                  f"| spray={sum(1 for d in out if d.status == 'spray')}")
        if self._uncertainty and out:
            rows = [{"dets": [{"conf": d.conf, "area": max(1, (d.bbox[2]-d.bbox[0])*(d.bbox[3]-d.bbox[1])),
                                "pt": list(d.keypoint or (0.0, 0.0))}]} for d in out]
            sizes = [(W, H)] * len(out)
            enriched = self._uncertainty.predict_pixel(rows, sizes)
            for d, q in zip(out, enriched):
                d.uncertainty = {k: q[k] for k in ("sigma_x_px", "sigma_y_px", "rho", "covariance_px", "ellipse95_radius_px")}
        return out

    def _smooth(self, pt: tuple[float, float]) -> tuple[float, float]:
        """
        EMA theo thời gian để chống rung điểm gốc lửa.
        Ngọn lửa run rất nhiều; điểm BASE nhấp nháy sẽ làm depth nhảy loạn.
        """
        if self._pt_filter is None:
            self._pt_filter = np.array(pt, dtype=float)
        else:
            a = self._ema_alpha
            self._pt_filter = a * np.array(pt, dtype=float) + (1 - a) * self._pt_filter
        return float(self._pt_filter[0]), float(self._pt_filter[1])


def _cuda_ok() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


# ─────────────────────────────────────────────────────────────────────────────
#  Pipeline
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PipelineConfig:
    depth_mode: str = "relative"          # relative | metric | none
    prefer: str = "auto"
    domain: str = "indoor"                # metric domain
    encoder: str = "s"                    # metric encoder
    intrinsics: Optional[CameraIntrinsics] = None
    show_depth: bool = False
    near_thresh: float = 0.70
    far_thresh: float = 0.30
    extra: dict = field(default_factory=dict)


@dataclass
class FrameResult:
    """Kết quả xử lý 1 frame."""
    detections: list[Detection]
    locations: list[FireLocation3D]
    depth_map: Optional[np.ndarray]
    timings: dict           # ms cho từng giai đoạn
    annotated: Optional[np.ndarray] = None


class FirePipeline3D:
    """
    Pipeline: detect → depth → localize → annotate.

    Cố ý tách `DepthBackend` (relative) và `MetricDepthBackend` (mét) vì quy ước
    chiều depth NGƯỢC NHAU — xem docstring của metric_depth.py.
    """

    def __init__(
        self,
        cfg: PipelineConfig,
        detector: Optional[FireDetector] = None,
    ):
        self.cfg = cfg
        self.detector = detector
        self.localizer = FireLocalizer3D(
            near_thresh=cfg.near_thresh, far_thresh=cfg.far_thresh
        )
        self._depth_backend = None
        self._metric_backend = None
        self.depth_model_name = "disabled"

    # ── Lazy init ─────────────────────────────────────────────────────
    @property
    def depth_backend(self):
        if self._depth_backend is None and self.cfg.depth_mode == "relative":
            from depth_model import DepthBackend
            self._depth_backend = DepthBackend(
                prefer=self.cfg.prefer,
                depthart_encoder=self.cfg.extra.get("depthart_encoder"),
            )
            self._depth_backend.load()
            self.depth_model_name = self._depth_backend.model_name
        return self._depth_backend

    @property
    def metric_backend(self):
        if self._metric_backend is None and self.cfg.depth_mode == "metric":
            if self.cfg.intrinsics is None:
                raise ValueError(
                    "--depth metric yêu cầu --intrinsics <file.json>.\n"
                    "  → Tạo bằng: python calibrate_camera.py --images <bàn cờ> "
                    "--output intrinsics.json"
                )
            from metric_depth import MetricDepthBackend
            self._metric_backend = MetricDepthBackend(
                intrinsics=self.cfg.intrinsics,
                domain=self.cfg.domain,
                encoder=self.cfg.encoder,
            )
            self._metric_backend.load()
            self.depth_model_name = self._metric_backend.model_name
        return self._metric_backend

    def warmup(self) -> None:
        """Load model sẵn để không tính vào thời gian của frame đầu tiên."""
        if self.cfg.depth_mode == "relative":
            _ = self.depth_backend
        elif self.cfg.depth_mode == "metric":
            _ = self.metric_backend
        if self.detector is not None:
            self.detector.load()

    # ── Core ──────────────────────────────────────────────────────────
    def process(
        self,
        frame: np.ndarray,
        fixed_keypoints: Optional[list[tuple[int, int]]] = None,
    ) -> FrameResult:
        """
        Xử lý 1 frame BGR.

        Parameters
        ----------
        fixed_keypoints : nếu có, BỎ QUA detector và dùng các keypoint này.
                          Dùng để cô lập lỗi khi debug phần depth.
        """
        H, W = frame.shape[:2]
        timings: dict[str, float] = {}

        # 1) Detect
        t0 = time.perf_counter()
        if fixed_keypoints is not None:
            dets: list[Detection] = []
            for kx, ky in fixed_keypoints:
                dets.append(Detection(
                    bbox=(int(kx) - 1, int(ky) - 1, int(kx) + 1, int(ky) + 1),
                    conf=1.0, keypoint=(float(kx), float(ky)),
                ))
        elif self.detector is not None:
            dets = self.detector.detect(frame)
        else:
            dets = []
        # Xep hang detections theo Saliency (Primary Fire dung dau)
        dets = rank_detections_by_saliency(dets, H, W)
        timings["detect"] = (time.perf_counter() - t0) * 1000

        # 2) Depth
        t0 = time.perf_counter()
        depth_map = None
        is_metric = self.cfg.depth_mode == "metric"
        if self.cfg.depth_mode == "relative":
            depth_map = self.depth_backend.infer_bgr(frame)
        elif is_metric:
            depth_map = self.metric_backend.infer_bgr(frame)
        timings["depth"] = (time.perf_counter() - t0) * 1000

        # 3) Localize (Batch 3D Localization)
        t0 = time.perf_counter()
        locations: list[FireLocation3D] = []
        if depth_map is not None and dets:
            valid_dets = [d for d in dets if d.keypoint is not None]
            if valid_dets:
                keypoints = [(int(d.keypoint[0]), int(d.keypoint[1])) for d in valid_dets]
                try:
                    batch_locs = self.localizer.localize_batch(
                        depth_map,
                        keypoints=keypoints,
                        img_w=W,
                        img_h=H,
                        intrinsics=self.cfg.intrinsics,
                        model_name=self.depth_model_name,
                        metric_depth=is_metric,
                    )
                    for d, loc in zip(valid_dets, batch_locs):
                        d.location = loc
                        locations.append(loc)
                except ValueError as e:
                    # Fallback localize từng điểm nếu có điểm depth lỗi
                    print(f"  [warn] localize_batch loi ({e}) -> thu localize tung diem")
                    for d in valid_dets:
                        try:
                            loc = self.localizer.localize(
                                depth_map,
                                kx=int(d.keypoint[0]),
                                ky=int(d.keypoint[1]),
                                img_w=W,
                                img_h=H,
                                intrinsics=self.cfg.intrinsics,
                                model_name=self.depth_model_name,
                                metric_depth=is_metric,
                            )
                            d.location = loc
                            locations.append(loc)
                        except ValueError as err_item:
                            print(f"  [warn] bo qua keypoint loi: {err_item}")
        timings["localize"] = (time.perf_counter() - t0) * 1000

        # 4) Annotate
        t0 = time.perf_counter()
        annotated = self.annotate(frame, dets, locations, depth_map)
        timings["annotate"] = (time.perf_counter() - t0) * 1000

        return FrameResult(
            detections=dets, locations=locations, depth_map=depth_map,
            timings=timings, annotated=annotated,
        )

    # ── Visualization ─────────────────────────────────────────────────
    def colorize_depth(self, depth: np.ndarray) -> np.ndarray:
        """Depth → BGR để hiển thị. Sáng = gần, tối = xa."""
        if self.cfg.depth_mode == "metric":
            return self.metric_backend.colorize(depth)
        return self.depth_backend.colorize(depth)

    def annotate(
        self,
        frame: np.ndarray,
        dets: list[Detection],
        locations: list[FireLocation3D],
        depth_map: Optional[np.ndarray],
    ) -> np.ndarray:
        out = frame.copy()
        H, W = out.shape[:2]

        for i, d in enumerate(dets):
            x1, y1, x2, y2 = d.bbox
            is_pri = getattr(d, "is_primary", (i == 0))
            rank = getattr(d, "rank", i + 1)
            box_thick = 3 if is_pri else 2
            box_col = (0, 165, 255) if is_pri else FIRE_COLOR
            cv2.rectangle(out, (x1, y1), (x2, y2), box_col, box_thick)

            tag_title = f"FIRE #{rank} [PRIMARY] {d.conf * 100:.0f}%" if is_pri else f"FIRE #{rank} {d.conf * 100:.0f}%"
            cv2.putText(out, tag_title, (x1, max(18, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, box_col, 2, cv2.LINE_AA)

            loc = d.location if d.location is not None else (locations[i] if i < len(locations) else None)
            if d.keypoint is None:
                continue
            kx, ky = int(d.keypoint[0]), int(d.keypoint[1])

            # Điểm BASE
            cv2.circle(out, (kx, ky), 7, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.circle(out, (kx, ky), 5, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(out, (kx, ky), 2, (255, 255, 255), -1, cv2.LINE_AA)

            if loc is None:
                continue
            col = ZONE_COLOR.get(loc.zone, (200, 200, 200))
            pri_tag = " [PRI]" if is_pri else ""
            if loc.xyz_metric:
                label = (f"#{rank}{pri_tag} {loc.zone}  Z={loc.depth_m:.2f}m")
                detail = (f"XYZ=({loc.xyz_metric[0]:+.2f},"
                          f"{loc.xyz_metric[1]:+.2f},{loc.xyz_metric[2]:.2f})m")
            else:
                label = f"#{rank}{pri_tag} {loc.zone}  d_n={loc.depth_normalized:.2f}"
                detail = f"Z_n={loc.xyz_normalized[2]:.2f}"
            _put_tag(out, label, (kx, ky), col)
            _put_tag(out, detail, (kx, ky + 26), col)

        # Panel depth
        if self.cfg.show_depth and depth_map is not None:
            dv = self.colorize_depth(depth_map)
            dv = cv2.resize(dv, (W, H), interpolation=cv2.INTER_NEAREST)
            out = np.concatenate([out, dv], axis=1)

        # HUD
        has_fire = len(dets) > 0
        hud_col = (0, 0, 255) if has_fire else (0, 220, 0)
        status = "ALERT: FIRE DETECTED" if has_fire else "NORMAL: NO FIRE"
        mode = f"depth={self.cfg.depth_mode} {self.depth_model_name}"
        _put_hud(out, 12, 26, mode, (255, 255, 255))
        _put_hud(out, 12, 54, status, hud_col)
        return out

    def summary(self, r: FrameResult) -> dict:
        """Tóm tắt JSON-friendly cho 1 frame."""
        primary_det = next((d for d in r.detections if getattr(d, "is_primary", False)), None)

        def _det_dict(d: Detection) -> dict:
            return {
                "rank": getattr(d, "rank", 1),
                "is_primary": getattr(d, "is_primary", False),
                "saliency": round(getattr(d, "saliency", 0.0), 3),
                "bbox": list(d.bbox),
                "conf": round(d.conf, 3),
                "keypoint": (
                    [round(d.keypoint[0], 1), round(d.keypoint[1], 1)]
                    if d.keypoint else None
                ),
                "uncertainty": d.uncertainty,
                "location": d.location.to_dict() if getattr(d, "location", None) else None,
            }

        secondary_dets = [d for d in r.detections if not getattr(d, "is_primary", False)]

        return {
            "depth_model": self.depth_model_name,
            "depth_mode": self.cfg.depth_mode,
            "timings_ms": {k: round(v, 2) for k, v in r.timings.items()},
            "fire_count": len(r.detections),
            "primary_fire": _det_dict(primary_det) if primary_det else None,
            "secondary_fires": [_det_dict(d) for d in secondary_dets],
            "all_fires_3d": [_det_dict(d) for d in r.detections],
            "detections": [_det_dict(d) for d in r.detections],
            "locations": [loc.to_dict() for loc in r.locations],
        }


def _put_tag(img: np.ndarray, text: str, anchor: tuple[int, int], color) -> None:
    """Nhãn nhỏ có nền, đặt lệch khỏi điểm neo."""
    x, y = anchor
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
    tx, ty = min(max(4, x + 10), img.shape[1] - tw - 6), max(14, y - 8)
    cv2.rectangle(img, (tx - 3, ty - th - 4), (tx + tw + 3, ty + 4), (0, 0, 0), -1)
    cv2.putText(img, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)


def _put_hud(img: np.ndarray, x: int, y: int, text: str, color) -> None:
    cv2.putText(img, text, (x + 2, y + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────────────────────
#  Sources
# ─────────────────────────────────────────────────────────────────────────────

def read_image(path: str | Path) -> np.ndarray:
    """Đọc ảnh, hỗ trợ đường dẫn Unicode trên Windows."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Không tìm thấy ảnh: {p}")
    img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Không đọc được ảnh (có thể sai định dạng): {p}")
    return img


def open_source(source: str):
    """Mở nguồn video. '0'/'1' = camera index, còn lại = đường dẫn."""
    src = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được nguồn video: {source}")
    return cap


def parse_keypoints(spec: Optional[str]) -> Optional[list[tuple[int, int]]]:
    """--keypoints '112,150 224,160' → [(112,150), (224,160)]"""
    if not spec:
        return None
    pts = []
    for tok in spec.replace(";", " ").split():
        if "," not in tok:
            raise ValueError(f"Keypoint sai định dạng: {tok!r} (cần 'x,y')")
        x, y = tok.split(",", 1)
        pts.append((int(x), int(y)))
    return pts or None


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(
            sys.stdout.buffer, encoding="utf-8", errors="replace"
        )

    p = argparse.ArgumentParser(
        description="FireBase-YOLO26 + Depth + FireLocalizer3D (end-to-end)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    src = p.add_argument_group("Nguồn vào (chọn 1)")
    src.add_argument("--image", help="đường dẫn 1 ảnh")
    src.add_argument("--source", default=None,
                     help="camera index (0, 1) hoặc file video")

    d = p.add_argument_group("Detector (FireBase-YOLO26)")
    d.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    d.add_argument("--conf", type=float, default=0.20)
    d.add_argument("--imgsz", type=int, default=384)
    d.add_argument("--device", default=None, help="'cpu' / '0' (cuda). Mặc định tự chọn")
    d.add_argument("--uncertainty-checkpoint", default=None,
                   help="checkpoint post-hoc uncertainty (.pth); giữ nguyên keypoint YOLO")
    d.add_argument("--no-detector", action="store_true",
                   help="bỏ qua YOLO (dùng --keypoints)")
    d.add_argument("--track-frames", type=int, default=3,
                   help="so frame toi thieu de nang 'tracking' len 'spray' (mac dinh 3)")
    d.add_argument("--track-flicker", type=float, default=0.02,
                   help="do nhap nhay toi thieu cua vung lua (mac dinh 0.02)")
    d.add_argument("--guard-min-conf", type=float, default=0.5,
                   help="nguong do tin cay toi thieu cua guard de chot toa do 3D (mac dinh 0.5)")
    d.add_argument("--fire-guard", action="store_true",
                   help="loai detection roi vao nguon sang/nen, snap keypoint ve dom lua")
    d.add_argument("--keypoints", default=None,
                   help="keypoint cố định 'x,y x,y' — bỏ qua detector")

    dp = p.add_argument_group("Depth")
    dp.add_argument("--depth", choices=("relative", "metric", "none"),
                    default="relative")
    dp.add_argument("--prefer", default="auto",
                    choices=("auto", "depthart", "dav2", "dav1"),
                    help="backend relative (mặc định auto)")
    dp.add_argument("--domain", choices=("indoor", "outdoor"), default="indoor",
                    help="domain cho metric depth")
    dp.add_argument("--encoder", choices=("s", "b", "l"), default="s",
                    help="encoder cho metric depth")
    dp.add_argument("--intrinsics", default=None,
                    help="file JSON từ calibrate_camera.py (bắt buộc cho --depth metric)")
    dp.add_argument("--fov", type=float, default=90.0,
                    help="FOV ngang để ƯỚC LƯỢNG intrinsics nếu không có file")
    dp.add_argument("--show-depth", action="store_true", help="ghép depth map vào khung")

    o = p.add_argument_group("Xuất")
    o.add_argument("--out", default=None, help="thư mục lưu kết quả")
    o.add_argument("--save-json", action="store_true", help="lưu kết quả .json")
    o.add_argument("--max-frames", type=int, default=None,
                   help="dừng sau N frame (mặc định: toàn bộ video)")

    w = p.add_argument_group("Hiển thị")
    w.add_argument("--display", action="store_true",
                   help="mở cửa sổ xem trực tiếp (cần màn hình)")
    w.add_argument("--near-thresh", type=float, default=0.70)
    w.add_argument("--far-thresh", type=float, default=0.30)
    return p.parse_args()


def build_pipeline(args: argparse.Namespace) -> FirePipeline3D:
    intr = None
    if args.intrinsics:
        intr = CameraIntrinsics.load(args.intrinsics)
    elif args.depth == "metric":
        raise SystemExit(
            "LỖI: --depth metric cần --intrinsics <file.json>.\n"
            "  Nếu chưa calibrate, dùng ước lượng FOV bằng cách bỏ --depth metric,\n"
            "  hoặc tạo file: python calibrate_camera.py --from-fov 90 \\\n"
            "      --img-size 640 480 --output intrinsics.json"
        )

    detector = None
    if not args.no_detector and not args.keypoints:
        detector = FireDetector(
            weights=args.weights, conf=args.conf,
            imgsz=args.imgsz, device=args.device,
            uncertainty_checkpoint=args.uncertainty_checkpoint,
            fire_guard=args.fire_guard,
            guard_min_conf=args.guard_min_conf,
        )
        detector.track_frames = args.track_frames
        detector.flicker_min = args.track_flicker

    cfg = PipelineConfig(
        depth_mode=args.depth,
        prefer=args.prefer,
        domain=args.domain,
        encoder=args.encoder,
        intrinsics=intr,
        show_depth=args.show_depth,
        near_thresh=args.near_thresh,
        far_thresh=args.far_thresh,
    )
    return FirePipeline3D(cfg, detector)


def main() -> int:
    args = parse_args()

    if not args.image and not args.source:
        print("LỖI: cần --image hoặc --source")
        return 1

    out_dir = Path(args.out) if args.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    fixed_kpts = parse_keypoints(args.keypoints)
    if fixed_kpts:
        print(f"[info] Bo qua detector, dung {len(fixed_kpts)} keypoint: {fixed_kpts}")

    pipe = build_pipeline(args)

    print("[info] Đang nạp model...")
    t0 = time.perf_counter()
    try:
        pipe.warmup()
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as e:
        print(f"\nLỖI khi nạp model:\n{e}")
        return 1
    print(f"[ok] Nạp xong sau {(time.perf_counter() - t0):.1f}s")
    if pipe.depth_model_name != "disabled":
        print(f"[ok] Depth: {pipe.depth_model_name}")
    if args.depth == "metric" and pipe.cfg.intrinsics is not None:
        i = pipe.cfg.intrinsics
        warn = "" if i.is_calibrated else "  <-- UOC LUONG, chua calibrate that"
        print(f"[ok] Intrinsics: fx={i.fx:.1f} fy={i.fy:.1f} "
              f"cx={i.cx:.1f} cy={i.cy:.1f} @ {i.width}x{i.height} "
              f"({i.source}){warn}")

    all_records: list[dict] = []

    # ── Ảnh đơn ──────────────────────────────────────────────────────
    if args.image:
        frame = read_image(args.image)
        res = pipe.process(frame, fixed_keypoints=fixed_kpts)
        _print_frame_report(res, 0)

        if out_dir:
            img_out = out_dir / f"pred_{Path(args.image).stem}.jpg"
            cv2.imencode(str(img_out), res.annotated)[1].tofile(str(img_out))
            print(f"\n[out] Ảnh: {img_out}")
        if args.save_json:
            rec = pipe.summary(res)
            rec["source"] = args.image
            all_records.append(rec)
        if args.display:
            _show_forever(res.annotated)

    # ── Video / webcam ────────────────────────────────────────────────
    elif args.source:
        cap = open_source(args.source)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        is_cam = args.source.isdigit()
        print(f"[info] Nguồn: {W}x{H} @ {fps:.1f} FPS"
              + (f" | tổng {total} frame" if total else ""))

        writer = None
        if out_dir:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out_vid = out_dir / (
                "pred_cam.mp4" if is_cam
                else f"pred_{Path(args.source).stem}.mp4"
            )
            writer = cv2.VideoWriter(str(out_vid), fourcc, fps, (W, H))
            print(f"[out] Video: {out_vid}")

        n = 0
        try:
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                if args.max_frames and n >= args.max_frames:
                    break
                res = pipe.process(frame, fixed_keypoints=fixed_kpts)
                if n < 3 or n % 30 == 0:
                    _print_frame_report(res, n)
                if args.save_json:
                    all_records.append(pipe.summary(res))
                if writer is not None:
                    writer.write(res.annotated)
                if args.display:
                    cv2.imshow("FireGrounder 3D", res.annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                n += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if args.display:
                cv2.destroyAllWindows()
        print(f"\n[ok] Xử lý {n} frame")

    if args.save_json and out_dir:
        jf = out_dir / "results.json"
        jf.write_text(
            json.dumps(all_records, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[out] JSON: {jf}")

    return 0


def _print_frame_report(res: FrameResult, idx: int) -> None:
    t = res.timings
    total = sum(t.values())
    parts = " ".join(f"{k}={v:.0f}" for k, v in t.items())
    print(f"\n[frame {idx}] {parts} | total={total:.0f}ms")
    if not res.detections:
        print("  (không phát hiện lửa)")
        return
    for i, (d, loc) in enumerate(zip(res.detections, res.locations)):
        kp = d.keypoint
        if loc.xyz_metric:
            x, y, z = loc.xyz_metric
            print(f"  #{i + 1} conf={d.conf:.2f} kp=({kp[0]:.0f},{kp[1]:.0f}) "
                  f"zone={loc.zone} XYZ=({x:+.2f},{y:+.2f},{z:.2f})m")
        else:
            print(f"  #{i + 1} conf={d.conf:.2f} kp=({kp[0]:.0f},{kp[1]:.0f}) "
                  f"zone={loc.zone} d_norm={loc.depth_normalized:.3f}")


def _show_forever(img: np.ndarray) -> None:
    cv2.imshow("FireGrounder 3D", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())

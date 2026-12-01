# 🎬 Giai đoạn 3: Temporal Tracking Pipeline — Spec đầy đủ

**Mục tiêu:** Chuyển từ "Cắt cứng frame-by-frame" sang "Lọc đồng thuận thời gian" để phân biệt lửa thật (nhấp nháy) với false positive (đứng yên).

**Nguyên tắc cốt lõi:** 
- ❌ **TUYỆT ĐỐI KHÔNG** loại bỏ detection trong 1 frame đơn lẻ
- ✅ Chỉ veto detection khi có **bằng chứng thời gian** (xuất hiện đều đặn 5+ frame)

---

## 🔬 1. Hiện tượng cần xử lý

### 1.1. Đặc điểm Lửa thật vs False Positive

| Đặc điểm | Lửa thật | False Positive (thảm, đèn) |
|----------|----------|---------------------------|
| **Chuyển động** | Nhấp nháy, biến dạng bbox | Đứng yên, bbox ổn định |
| **Confidence** | Dao động (0.3-0.7) | Ổn định (~0.35) |
| **Vùng phát hiện** | Thay đổi nhẹ (±10-20px) | Gần như không đổi (<5px) |
| **Màu sắc** | HSV thay đổi (lửa chuyển động) | HSV ổn định |
| **Keypoint** | Dịch chuyển theo ngọn lửa | Cố định hoặc nhảy loạn |

**Insight quan trọng:** 
- Lửa thật có thể **biến mất 1-2 frame** (che khuất, góc camera) → không được cứng nhắc "mất 1 frame = xóa"
- FP xuất hiện **liên tục ≥ 5 frame** với bbox gần như giống hệt → đây là dấu hiệu vật thể tĩnh

### 1.2. Phân loại detection theo Fire Guard

```python
# Từ tools/fire_guard.py
class GuardVerdict:
    OK_CONF = "ok_high_conf"      # conf > 0.5, không cần check màu
    OK_GRAY = "ok_ir"              # Ảnh hồng ngoại/ban đêm
    OK_LOW = "ok_low_conf"         # 0.25 < conf < 0.5, màu pass
    VETO_WHITE = "veto_white"      # Nguồn sáng trắng (đèn)
    VETO_RATIO = "veto_low_ratio"  # Tỉ lệ pixel lửa quá thấp
```

**Quyết định xử lý:**
- `OK_CONF` → **luôn giữ** (conf cao, tin tưởng model)
- `OK_GRAY` → **luôn giữ** (ảnh IR, không có màu để check)
- `OK_LOW` → **áp temporal filter** (nghi ngờ, cần thời gian chứng minh)
- `VETO_WHITE/VETO_RATIO` → **loại ngay** (1 frame đủ, không cần temporal)

---

## 🏗️ 2. Kiến trúc Temporal Tracker

### 2.1. Luồng xử lý tổng quan

```
┌─────────────┐
│ Frame t     │
│ YOLO detect │
└──────┬──────┘
       │ [bbox, kpt, conf]
       ▼
┌─────────────────┐
│  Fire Guard     │  Verdict: OK_CONF / OK_LOW / VETO_* / OK_GRAY
└──────┬──────────┘
       │
       ├─ OK_CONF / OK_GRAY ────────────────────┐
       │                                         │
       ├─ VETO_* ───────────────────────────┐   │
       │                                     │   │
       └─ OK_LOW ──────────────────┐        │   │
                                   │        │   │
                                   ▼        ▼   ▼
                            ┌──────────────────────┐
                            │  Temporal Tracker    │
                            │  - Match với track   │
                            │  - Update state      │
                            │  - Decide show/hide  │
                            └──────┬───────────────┘
                                   │
                                   ▼
                            ┌──────────────┐
                            │ Final output │
                            │ (annotated)  │
                            └──────────────┘
```

### 2.2. Track State Machine

Mỗi track (1 đám cháy theo thời gian) có state:

```python
class TrackState(Enum):
    CANDIDATE = 0   # Mới phát hiện, đang kiểm chứng (< 3 frame)
    CONFIRMED = 1   # Đã xác nhận lửa thật (≥ 3 frame OK)
    SUSPICIOUS = 2  # ok_low_conf liên tục ≥ 5 frame → nghi FP
    LOST = 3        # Mất theo dõi > 10 frame → xóa track
```

**Chuyển trạng thái:**

```
CANDIDATE ──(3 frame OK)──> CONFIRMED
    │
    └──(1 frame veto)──> LOST

CONFIRMED ──(ok_low_conf × 5 liên tục)──> SUSPICIOUS
    │
    ├──(ok_conf/ok_gray xuất hiện)──> CONFIRMED (reset counter)
    └──(mất > 10 frame)──> LOST

SUSPICIOUS ──(ok_conf xuất hiện)──> CONFIRMED
    │
    ├──(ok_low_conf × 10 liên tục)──> LOST (chốt FP)
    └──(veto × 3)──> LOST

LOST ──(auto cleanup)──> (xóa khỏi tracker)
```

### 2.3. Matching logic (Detection ↔ Track)

**Bước 1: Tính IoU giữa detection mới và tất cả track**

```python
def compute_iou(box1: BBox, box2: BBox) -> float:
    """IoU (Intersection over Union) của 2 bbox"""
    x1 = max(box1.x1, box2.x1)
    y1 = max(box1.y1, box2.y1)
    x2 = min(box1.x2, box2.x2)
    y2 = min(box1.y2, box2.y2)
    
    if x2 < x1 or y2 < y1:
        return 0.0
    
    inter = (x2 - x1) * (y2 - y1)
    union = box1.area + box2.area - inter
    return inter / union

# Ngưỡng match
IOU_THRESHOLD = 0.4  # Bbox overlap ≥ 40% → cùng 1 đám cháy
```

**Bước 2: Hungarian matching (N detections × M tracks)**

```python
from scipy.optimize import linear_sum_assignment

cost_matrix = np.zeros((len(detections), len(tracks)))
for i, det in enumerate(detections):
    for j, track in enumerate(tracks):
        iou = compute_iou(det.bbox, track.last_bbox)
        cost_matrix[i, j] = 1.0 - iou  # Cost thấp = IoU cao

row_ind, col_ind = linear_sum_assignment(cost_matrix)

# Lọc match yếu
matches = [(r, c) for r, c in zip(row_ind, col_ind) 
           if cost_matrix[r, c] < (1.0 - IOU_THRESHOLD)]
```

**Bước 3: Xử lý unmatched**

```python
matched_det_ids = {r for r, _ in matches}
matched_track_ids = {c for _, c in matches}

# Detection không match → tạo track mới (state = CANDIDATE)
for i, det in enumerate(detections):
    if i not in matched_det_ids:
        tracks.append(Track(det, state=CANDIDATE))

# Track không match → tăng `lost_count`
for j, track in enumerate(tracks):
    if j not in matched_track_ids:
        track.lost_count += 1
        if track.lost_count > 10:
            track.state = LOST
```

---

## 📋 3. Track Data Structure

```python
from dataclasses import dataclass, field
from typing import List, Optional
from collections import deque

@dataclass
class Detection:
    """1 detection từ YOLO + Guard trong 1 frame"""
    bbox: BBox                  # (x1, y1, x2, y2)
    keypoint: tuple[float, float]  # (kx, ky)
    conf: float                 # YOLO confidence
    verdict: str                # Fire Guard verdict
    frame_id: int               # Frame number
    color_score: float = 0.0    # Tỉ lệ pixel lửa (từ Guard)

@dataclass
class Track:
    """1 đám cháy theo thời gian (multi-frame)"""
    track_id: int               # Unique ID
    state: TrackState           # CANDIDATE / CONFIRMED / SUSPICIOUS / LOST
    
    # History (buffer 15 frame gần nhất)
    detections: deque = field(default_factory=lambda: deque(maxlen=15))
    
    # Counters
    confirmed_count: int = 0    # Số frame OK liên tục
    suspicious_count: int = 0   # Số frame ok_low_conf liên tục
    lost_count: int = 0         # Số frame không detect
    
    # Latest detection
    last_bbox: Optional[BBox] = None
    last_keypoint: Optional[tuple] = None
    last_seen_frame: int = 0
    
    # Stability metrics (tính từ history)
    bbox_std: float = 0.0       # Độ ổn định bbox (std của [x1,y1,x2,y2])
    conf_std: float = 0.0       # Độ ổn định confidence
    
    def update(self, det: Detection):
        """Nhận detection mới, cập nhật state"""
        self.detections.append(det)
        self.last_bbox = det.bbox
        self.last_keypoint = det.keypoint
        self.last_seen_frame = det.frame_id
        self.lost_count = 0  # Reset lost counter
        
        # Tính stability từ 5 frame gần nhất
        if len(self.detections) >= 5:
            recent = list(self.detections)[-5:]
            bboxes = np.array([[d.bbox.x1, d.bbox.y1, 
                               d.bbox.x2, d.bbox.y2] for d in recent])
            self.bbox_std = bboxes.std()  # Bbox ổn định → std thấp
            self.conf_std = np.std([d.conf for d in recent])
        
        # State transition logic
        self._update_state(det)
    
    def _update_state(self, det: Detection):
        """Cập nhật state machine"""
        if det.verdict in ["veto_white", "veto_low_ratio"]:
            # Veto → chuyển sang LOST ngay
            if self.state == TrackState.CANDIDATE:
                self.state = TrackState.LOST
            elif self.state == TrackState.SUSPICIOUS:
                self.suspicious_count += 1
                if self.suspicious_count >= 3:  # 3 veto liên tục
                    self.state = TrackState.LOST
            return
        
        if det.verdict in ["ok_high_conf", "ok_ir"]:
            # OK chắc chắn → reset counter, về CONFIRMED
            self.confirmed_count += 1
            self.suspicious_count = 0
            if self.confirmed_count >= 3:
                self.state = TrackState.CONFIRMED
            return
        
        if det.verdict == "ok_low_conf":
            # Nghi ngờ → kiểm tra stability
            if self.state == TrackState.CONFIRMED:
                # Track đã confirm, nhưng liên tục ok_low → chuyển SUSPICIOUS
                self.suspicious_count += 1
                if self.suspicious_count >= 5 and self.bbox_std < 10.0:
                    # 5 frame ok_low + bbox ổn định → FP
                    self.state = TrackState.SUSPICIOUS
            elif self.state == TrackState.SUSPICIOUS:
                self.suspicious_count += 1
                if self.suspicious_count >= 10:
                    # 10 frame liên tục nghi ngờ → chốt FP
                    self.state = TrackState.LOST
            elif self.state == TrackState.CANDIDATE:
                # Candidate nhận ok_low → tính vào confirmed
                self.confirmed_count += 1
                if self.confirmed_count >= 3:
                    self.state = TrackState.CONFIRMED
    
    def should_display(self) -> bool:
        """Có hiển thị track này trong output không?"""
        return self.state in [TrackState.CONFIRMED, TrackState.CANDIDATE]
```

---

## 🔧 4. Implementation — Module `temporal_tracker.py`

### 4.1. Main Tracker class

```python
# models/Depth3D_Localizer/temporal_tracker.py

from typing import List, Dict
import numpy as np
from scipy.optimize import linear_sum_assignment

class FireTemporalTracker:
    """
    Temporal tracking cho fire detection.
    Lọc FP dựa trên tính nhất quán thời gian.
    """
    def __init__(
        self,
        iou_threshold: float = 0.4,
        max_lost_frames: int = 10,
        candidate_frames: int = 3,
        suspicious_frames: int = 5,
        suspicious_confirm_frames: int = 10,
        bbox_stability_threshold: float = 10.0,
    ):
        self.iou_threshold = iou_threshold
        self.max_lost_frames = max_lost_frames
        self.candidate_frames = candidate_frames
        self.suspicious_frames = suspicious_frames
        self.suspicious_confirm_frames = suspicious_confirm_frames
        self.bbox_stability_threshold = bbox_stability_threshold
        
        self.tracks: List[Track] = []
        self.next_track_id = 1
        self.frame_count = 0
    
    def update(self, detections: List[Detection]) -> List[Track]:
        """
        Nhận detections của frame mới, trả về tracks nên hiển thị.
        
        Args:
            detections: List detection từ YOLO + Guard
        
        Returns:
            tracks có should_display() == True
        """
        self.frame_count += 1
        
        # Step 1: Match detections với tracks hiện tại
        matches, unmatched_dets, unmatched_tracks = self._match(detections)
        
        # Step 2: Update matched tracks
        for det_idx, track_idx in matches:
            self.tracks[track_idx].update(detections[det_idx])
        
        # Step 3: Tạo track mới cho unmatched detections
        for det_idx in unmatched_dets:
            det = detections[det_idx]
            # Chỉ tạo track nếu không phải veto ngay
            if det.verdict not in ["veto_white", "veto_low_ratio"]:
                new_track = Track(
                    track_id=self.next_track_id,
                    state=TrackState.CANDIDATE,
                )
                new_track.update(det)
                self.tracks.append(new_track)
                self.next_track_id += 1
        
        # Step 4: Update unmatched tracks (lost)
        for track_idx in unmatched_tracks:
            track = self.tracks[track_idx]
            track.lost_count += 1
            if track.lost_count > self.max_lost_frames:
                track.state = TrackState.LOST
        
        # Step 5: Cleanup LOST tracks
        self.tracks = [t for t in self.tracks if t.state != TrackState.LOST]
        
        # Step 6: Return displayable tracks
        return [t for t in self.tracks if t.should_display()]
    
    def _match(
        self, detections: List[Detection]
    ) -> tuple[List[tuple[int, int]], List[int], List[int]]:
        """
        Match detections với tracks bằng Hungarian algorithm.
        
        Returns:
            (matches, unmatched_det_indices, unmatched_track_indices)
        """
        if len(detections) == 0:
            return [], [], list(range(len(self.tracks)))
        
        if len(self.tracks) == 0:
            return [], list(range(len(detections))), []
        
        # Cost matrix: 1.0 - IoU
        cost_matrix = np.zeros((len(detections), len(self.tracks)))
        for i, det in enumerate(detections):
            for j, track in enumerate(self.tracks):
                if track.last_bbox is None:
                    cost_matrix[i, j] = 1.0
                else:
                    iou = self._compute_iou(det.bbox, track.last_bbox)
                    cost_matrix[i, j] = 1.0 - iou
        
        # Hungarian
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        # Lọc match yếu (IoU < threshold)
        matches = [
            (r, c) for r, c in zip(row_ind, col_ind)
            if cost_matrix[r, c] < (1.0 - self.iou_threshold)
        ]
        
        matched_det = {r for r, _ in matches}
        matched_track = {c for _, c in matches}
        
        unmatched_dets = [i for i in range(len(detections)) if i not in matched_det]
        unmatched_tracks = [j for j in range(len(self.tracks)) if j not in matched_track]
        
        return matches, unmatched_dets, unmatched_tracks
    
    @staticmethod
    def _compute_iou(box1: BBox, box2: BBox) -> float:
        """Intersection over Union"""
        x1 = max(box1.x1, box2.x1)
        y1 = max(box1.y1, box2.y1)
        x2 = min(box1.x2, box2.x2)
        y2 = min(box1.y2, box2.y2)
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        inter = (x2 - x1) * (y2 - y1)
        area1 = (box1.x2 - box1.x1) * (box1.y2 - box1.y1)
        area2 = (box2.x2 - box2.x1) * (box2.y2 - box2.y1)
        union = area1 + area2 - inter
        
        return inter / max(union, 1e-6)
    
    def reset(self):
        """Reset tracker (dùng khi chuyển video mới)"""
        self.tracks.clear()
        self.next_track_id = 1
        self.frame_count = 0
```

### 4.2. Integration vào `pipeline.py`

```python
# Thêm vào models/Depth3D_Localizer/pipeline.py

from temporal_tracker import FireTemporalTracker, Detection, BBox

# Trong main loop
tracker = FireTemporalTracker(
    iou_threshold=0.4,
    max_lost_frames=10,
    candidate_frames=3,
    suspicious_frames=5,
)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # YOLO detection
    results = fire_model(frame)
    
    # Fire Guard check
    detections = []
    for r in results:
        for i in range(len(r.boxes)):
            bbox = r.boxes.xyxy[i].cpu().numpy()
            conf = r.boxes.conf[i].item()
            kpt = r.keypoints.xy[i][0].cpu().numpy()
            
            # Guard verdict
            verdict, color_score = fire_guard.check(frame, bbox, conf)
            
            detections.append(Detection(
                bbox=BBox(*bbox),
                keypoint=(kpt[0], kpt[1]),
                conf=conf,
                verdict=verdict,
                frame_id=frame_count,
                color_score=color_score,
            ))
    
    # Temporal tracking
    active_tracks = tracker.update(detections)
    
    # Annotate chỉ tracks được confirm
    for track in active_tracks:
        # Vẽ bbox + keypoint + track_id
        cv2.rectangle(frame, ...)
        cv2.circle(frame, track.last_keypoint, ...)
        cv2.putText(frame, f"ID:{track.track_id} ({track.state.name})", ...)
    
    # Output
    out.write(frame)
    frame_count += 1
```

---

## 🧪 5. Test Cases

### 5.1. Test video targets

| Video | Đặc điểm | Kỳ vọng |
|-------|----------|---------|
| `test_975.mp4` | Lửa nhấp nháy, mất 1-2 frame | Giữ track liên tục, không flicker |
| `test_418_static.mp4` | Thảm đỏ đứng yên 10s | Track → SUSPICIOUS → LOST sau 10 frame |
| `test_99_lamp.mp4` | Đèn trắng cố định | Veto ngay, không tạo track |
| `mixed_scene.mp4` | 2 đám lửa + 1 thảm đỏ | 2 tracks CONFIRMED, 1 track LOST |

### 5.2. Unit tests

```python
# tests/test_temporal_tracker.py

def test_single_fire_confirmed():
    """Lửa liên tục 5 frame → CONFIRMED"""
    tracker = FireTemporalTracker(candidate_frames=3)
    
    for i in range(5):
        dets = [Detection(
            bbox=BBox(100, 100, 200, 200),
            keypoint=(150, 150),
            conf=0.6,
            verdict="ok_high_conf",
            frame_id=i,
        )]
        tracks = tracker.update(dets)
    
    assert len(tracks) == 1
    assert tracks[0].state == TrackState.CONFIRMED

def test_static_object_rejected():
    """Vật thể ổn định 10 frame ok_low_conf → LOST"""
    tracker = FireTemporalTracker(
        suspicious_frames=5,
        suspicious_confirm_frames=10,
    )
    
    for i in range(12):
        dets = [Detection(
            bbox=BBox(100, 100, 200, 200),  # Bbox giống hệt
            keypoint=(150, 150),
            conf=0.35,
            verdict="ok_low_conf",
            frame_id=i,
        )]
        tracks = tracker.update(dets)
    
    # Frame 12 → track đã chuyển LOST
    assert len(tracks) == 0 or tracks[0].state == TrackState.LOST

def test_veto_immediate_removal():
    """veto_white → không tạo track"""
    tracker = FireTemporalTracker()
    
    dets = [Detection(
        bbox=BBox(100, 100, 200, 200),
        keypoint=(150, 150),
        conf=0.55,
        verdict="veto_white",
        frame_id=0,
    )]
    tracks = tracker.update(dets)
    
    assert len(tracks) == 0

def test_fire_flicker_persistence():
    """Lửa mất 2 frame → track vẫn giữ (lost_count < 10)"""
    tracker = FireTemporalTracker(max_lost_frames=10)
    
    # Frame 0-2: có lửa
    for i in range(3):
        dets = [Detection(
            bbox=BBox(100, 100, 200, 200),
            keypoint=(150, 150),
            conf=0.6,
            verdict="ok_high_conf",
            frame_id=i,
        )]
        tracks = tracker.update(dets)
    
    assert tracks[0].state == TrackState.CONFIRMED
    track_id = tracks[0].track_id
    
    # Frame 3-4: mất detection (lửa bị che)
    for i in range(3, 5):
        tracks = tracker.update([])  # Empty
    
    # Track vẫn còn (lost_count = 2 < 10)
    assert len(tracker.tracks) == 1
    assert tracker.tracks[0].track_id == track_id
    
    # Frame 5: lửa xuất hiện lại
    dets = [Detection(
        bbox=BBox(100, 100, 200, 200),
        keypoint=(150, 150),
        conf=0.6,
        verdict="ok_high_conf",
        frame_id=5,
    )]
    tracks = tracker.update(dets)
    
    # Match lại track cũ (không tạo mới)
    assert len(tracks) == 1
    assert tracks[0].track_id == track_id
    assert tracks[0].lost_count == 0  # Reset

def test_multi_fire_tracking():
    """2 đám lửa riêng biệt → 2 tracks"""
    tracker = FireTemporalTracker()
    
    for i in range(5):
        dets = [
            Detection(
                bbox=BBox(50, 50, 150, 150),
                keypoint=(100, 100),
                conf=0.6,
                verdict="ok_high_conf",
                frame_id=i,
            ),
            Detection(
                bbox=BBox(300, 300, 400, 400),
                keypoint=(350, 350),
                conf=0.7,
                verdict="ok_high_conf",
                frame_id=i,
            ),
        ]
        tracks = tracker.update(dets)
    
    assert len(tracks) == 2
    assert all(t.state == TrackState.CONFIRMED for t in tracks)
```

### 5.3. Integration test checklist

```bash
# Test 1: Flicker video
python pipeline.py \
    --video tests/videos/test_975_flicker.mp4 \
    --out runs/temporal/test_975_out.mp4 \
    --temporal \
    --visualize-tracks

# Kiểm tra:
# - Track ID ổn định (không nhảy số)
# - Không flicker on/off

# Test 2: Static FP
python pipeline.py \
    --video tests/videos/test_418_static_10s.mp4 \
    --out runs/temporal/test_418_out.mp4 \
    --temporal

# Kiểm tra:
# - Frame 0-9: track hiển thị (CANDIDATE/CONFIRMED)
# - Frame 10+: track biến mất (SUSPICIOUS → LOST)

# Test 3: Mixed scene
python pipeline.py \
    --video tests/videos/mixed_2fire_1carpet.mp4 \
    --out runs/temporal/mixed_out.mp4 \
    --temporal \
    --save-tracks runs/temporal/mixed_tracks.json

# Kiểm tra tracks.json:
# - 2 tracks với state=CONFIRMED (lửa thật)
# - 1 track với state=LOST (thảm đỏ)
```

---

## 📊 6. Metrics — So sánh Pipeline cũ vs mới

### 6.1. Frame-level metrics (cũ)

```python
# Trên 93 ảnh sạch
precision = TP / (TP + FP)
recall = TP / (TP + FN)
```

### 6.2. Video-level metrics (mới)

```python
# Trên video test
precision_temporal = correct_frames / total_display_frames
recall_temporal = detected_frames / total_fire_frames
false_alarm_rate = false_positive_frames / total_frames
track_stability = 1.0 - (id_switches / total_tracks)
```

**Định nghĩa:**
- `correct_frames`: frame hiển thị bbox và có lửa thật
- `total_display_frames`: tổng frame có hiển thị bbox
- `detected_frames`: frame có lửa thật và được phát hiện
- `total_fire_frames`: frame có lửa thật (GT)
- `false_positive_frames`: frame hiển thị bbox nhưng không có lửa
- `id_switches`: số lần track ID thay đổi cho cùng 1 đám lửa

### 6.3. Evaluation script

```python
# tools/eval_temporal_pipeline.py

def evaluate_video(
    video_path: str,
    gt_annotations: dict,  # Ground truth: {frame_id: [bbox, ...]}
    model_path: str,
    use_temporal: bool,
) -> dict:
    """
    Đánh giá pipeline trên 1 video.
    
    Returns:
        {
            "precision": float,
            "recall": float,
            "false_alarm_rate": float,
            "track_stability": float,
            "avg_latency_frames": float,  # Độ trễ phát hiện
        }
    """
    # ... implementation
```

---

## 🎯 7. Tuning Parameters

### 7.1. Default values (khởi điểm)

```python
DEFAULT_CONFIG = {
    "iou_threshold": 0.4,           # Match bbox overlap
    "max_lost_frames": 10,          # Mất > 10 frame → xóa track
    "candidate_frames": 3,          # 3 frame OK → CONFIRMED
    "suspicious_frames": 5,         # 5 frame ok_low → SUSPICIOUS
    "suspicious_confirm_frames": 10, # 10 frame nghi ngờ → LOST
    "bbox_stability_threshold": 10.0, # std(bbox) < 10px → ổn định
}
```

### 7.2. Tuning strategy

| Vấn đề quan sát | Param cần điều chỉnh | Hướng |
|-----------------|---------------------|-------|
| Track bị xóa khi lửa nhấp nháy | `max_lost_frames` | Tăng (10 → 15) |
| FP vẫn hiển thị lâu | `suspicious_frames` | Giảm (5 → 3) |
| Lửa thật bị reject | `bbox_stability_threshold` | Tăng (10 → 20) |
| Nhiều track cho 1 đám lửa | `iou_threshold` | Tăng (0.4 → 0.5) |
| Phát hiện chậm | `candidate_frames` | Giảm (3 → 2) |

**Quy trình tuning:**
1. Chạy eval trên 5 video test với config default
2. Visualize tracks (vẽ trajectory bbox qua thời gian)
3. Identify failure pattern (xem bảng trên)
4. Điều chỉnh 1 param, chạy lại
5. So sánh metrics → giữ nếu tốt hơn

---

## ✅ 8. Checklist hoàn thành Stage 3

### Phase 3A: Implementation (2 ngày)
- [ ] Code `temporal_tracker.py` (Track, TrackState, FireTemporalTracker)
- [ ] Unit tests: `tests/test_temporal_tracker.py` (6 test cases) → ALL PASS
- [ ] Integrate vào `pipeline.py`:
  - [ ] Flag `--temporal` để bật/tắt
  - [ ] Flag `--visualize-tracks` vẽ track ID + trajectory
  - [ ] Flag `--save-tracks <json>` export track history
- [ ] Test load: `python pipeline.py --temporal --image <ảnh>` → chạy OK

### Phase 3B: Video test preparation (1 ngày)
- [ ] Tạo 4 video test:
  - [ ] `test_975_flicker.mp4` (từ ảnh test_975, thêm flicker)
  - [ ] `test_418_static_10s.mp4` (thảm đỏ 10s đứng yên)
  - [ ] `test_99_lamp.mp4` (đèn trắng cố định)
  - [ ] `mixed_2fire_1carpet.mp4` (scene phức tạp)
- [ ] Gán nhãn GT thủ công (frame nào có lửa thật)
- [ ] Code `tools/eval_temporal_pipeline.py`

### Phase 3C: Evaluation & Tuning (1-2 ngày)
- [ ] Chạy eval với config default → có baseline metrics
- [ ] Chạy pipeline cũ (không temporal) trên cùng video → so sánh
- [ ] Visualization: vẽ track trajectory → phát hiện failure pattern
- [ ] Tuning (nếu cần): điều chỉnh params theo bảng mục 7.2
- [ ] Final eval: so pipeline mới vs cũ
  - [ ] Precision tăng ≥ 5%?
  - [ ] Recall không giảm > 2%?
  - [ ] False alarm rate giảm ≥ 50%?

### Phase 3D: Integration với imgsz 768
- [ ] Verify pipeline.py dùng đúng `imgsz=768` khi load model
- [ ] Test end-to-end: webcam → detection → temporal → display
- [ ] Đo FPS:
  - [ ] Pipeline cũ (no temporal): [X] FPS
  - [ ] Pipeline mới (temporal): [Y] FPS
  - [ ] Overhead ≤ 10%?

### Phase 3E: Documentation
- [ ] Update `AGENTS.md` changelog với:
  - [ ] Metrics so sánh (precision/recall/FAR trước vs sau)
  - [ ] Tuned params (nếu khác default)
  - [ ] Limitation đã biết
- [ ] Viết `docs/TEMPORAL_USAGE.md`:
  - [ ] Cách bật temporal filter
  - [ ] Cách tune params
  - [ ] Troubleshooting common issues
- [ ] Commit: `git commit -m "feat: temporal tracking pipeline"`

---

## 🚨 9. Known Limitations & Future Work

### 9.1. Limitations hiện tại

1. **Camera tĩnh only:** Tracker giả định camera không di chuyển. Nếu camera quay/pan → tất cả track bị lost.
   - **Workaround:** Detect camera motion (optical flow) → reset tracker khi detect chuyển động lớn

2. **Không xử lý occlusion phức tạp:** Lửa bị che hoàn toàn > 10 frame → track mất.
   - **Workaround:** Tăng `max_lost_frames` (nhưng trade-off: FP sẽ hiện lâu hơn)

3. **Multi-object không optimal:** 5+ đám lửa cùng lúc → Hungarian O(n³) chậm.
   - **Solution:** Dùng spatial hashing (grid-based matching) nếu n > 5

4. **Không học từ data:** Params (`suspicious_frames`, thresholds) cố định, không adaptive.
   - **Future:** Train classifier "lửa thật vs FP" dựa trên track features

### 9.2. Future enhancements

**Priority 1 (nếu Stage 3 thành công):**
- [ ] Camera motion compensation (optical flow)
- [ ] Adaptive thresholds (học từ history)

**Priority 2 (nếu có nhu cầu thực tế):**
- [ ] Re-identification (track bị mất → xuất hiện lại → match đúng ID cũ)
- [ ] Track merging (2 tracks cùng 1 đám lửa → merge)

**Priority 3 (research):**
- [ ] Deep SORT / ByteTrack integration (appearance features)
- [ ] Kalman filter prediction (dự đoán vị trí khi mất detection)

---

## 📞 10. Handoff Notes

**Khi agent tiếp theo nhận Stage 3:**

1. **Đọc trước:**
   - File này (STAGE3_TEMPORAL_PIPELINE_SPEC.md)
   - `tools/fire_guard.py` (hiểu verdict types)
   - `models/Depth3D_Localizer/pipeline.py` (integration point)

2. **Dependencies mới:**
   ```bash
   pip install scipy  # linear_sum_assignment (Hungarian)
   ```

3. **Test nhanh:**
   ```bash
   # Unit test (không cần model/video)
   pytest tests/test_temporal_tracker.py -v
   
   # Integration test (cần best.pt)
   python pipeline.py --image <ảnh> --temporal
   ```

4. **Nếu gặp lỗi:**
   - "scipy not found" → `pip install scipy`
   - Track ID nhảy loạn → check IOU threshold (có thể quá cao)
   - Lửa thật bị reject → giảm `suspicious_frames` hoặc tăng `bbox_stability_threshold`

5. **Khi commit:**
   - Ghi rõ metrics so sánh (before/after temporal)
   - Attach video demo (nếu có)
   - Update `AGENTS.md` changelog

---

**Ước tính thời gian Stage 3:** 4-5 ngày (1 người full-time)
- Implementation: 2 ngày
- Test prep: 1 ngày
- Eval & tuning: 1-2 ngày

**Success criteria:**
- ✅ 6/6 unit tests PASS
- ✅ Precision tăng ≥ 5% trên video test
- ✅ False alarm rate giảm ≥ 50%
- ✅ Recall không giảm > 2%
- ✅ FPS overhead ≤ 10%

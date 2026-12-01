# Roadmap cải tiến 2D và 3D theo arXiv (cập nhật 22/10/2026)

Các bài dưới đây là bản preprint arXiv miễn phí. Chúng là nguồn ý tưởng và
implementation reference; chưa nên gọi là bằng chứng peer-reviewed cho
HomeFire nếu chưa chạy cùng protocol.

## Ưu tiên 2D cho FireBase-YOLO26-Pose

### 1. Adaptive tiling / ground-projection keypoint

**A Top-Down Framework for Metric-Scale Athlete Localization from Single
Broadcast Frames**, arXiv:2609.02705 (02/09/2026):
<https://arxiv.org/abs/2609.02705>

Ý tưởng chuyển được sang lửa nhỏ: chạy detector thô trên ảnh đầy đủ, sau đó
mở rộng tile quanh bounding box và chạy lại với độ phân giải cao hơn. Tile phải
được mở rộng đủ để không cắt mất ngọn lửa và chân lửa, rồi ánh xạ keypoint về
ảnh gốc bằng một phép inverse letterbox duy nhất.

Đây là thử nghiệm rẻ nhất để cải thiện recall và PCK của lửa nhỏ, không cần
đổi head YOLO. Cần đánh giá trên `val` trước với 2x2 và 3x3 overlap, sau đó
khóa cấu hình trên `test`.

### 2. Hậu nghiệm uncertainty cho YOLO-Pose

**From Keypoints to Predictive Distributions: Post-Hoc Uncertainty for YOLO-Pose
Models**, arXiv:2607.26921 (29/07/2026):
<https://arxiv.org/abs/2607.26921>

Bài này thêm head dự đoán ma trận hiệp phương sai 2x2 quanh keypoint đã có,
sau đó calibration bằng Gaussian hoặc Student-t. Nó khớp trực tiếp với
FireBase-YOLO26-Pose và giải quyết phần hiện đang yếu của nhánh 2D: confidence
YOLO chưa phản ánh tốt sai số pixel.

Đề xuất triển khai:

1. Giữ nguyên tọa độ YOLO và freeze detector.
2. Lấy feature/box/keypoint từ train split, tạo residual so với label.
3. Train uncertainty head trên một split calibration tách khỏi `val`.
4. Chọn ngưỡng reject bằng coverage-vs-error trên `val`.
5. Báo MAE/median/P90/PCK@25 cùng coverage, NLL, calibration error và risk
   khi abstain.

### 3. UDP và decoder dưới pixel

UDP (arXiv:1911.07524), Integral Regression (arXiv:1711.08229) và DARK
(arXiv:1910.06278) vẫn là các baseline kỹ thuật phù hợp:

- UDP: sửa transform resize/letterbox và inverse mapping;
- Integral: giải mã heatmap bằng kỳ vọng liên tục;
- DARK: target Gaussian dưới pixel và decode theo phân bố cục bộ.

Integral/DARK chỉ nên thử trong một nhánh heatmap hoặc auxiliary heatmap head.
Không thể áp dụng hợp lệ vào tọa độ direct-keypoint của checkpoint hiện tại.

### 4. Hướng video, không dùng cho test ảnh đơn

**Calibration-Free Vehicle Speed Estimation: A Monocular Keypoint-Template
Approach**, arXiv:2608.16785 (17/08/2026):
<https://arxiv.org/abs/2608.16785>

Ý tưởng keypoint tracking + optical flow + temporal aggregation có thể dùng
cho webcam/video để ổn định BASE point. Nó không nên trộn vào metric test 1.300
ảnh vì test hiện tại không có trục thời gian.

## Ưu tiên 3D không mua thiết bị

### A. Ảnh đơn HomeFire: Depth Pro + back-projection

**Depth Pro: Sharp Monocular Metric Depth in Less Than a Second**, arXiv:2410.02073:
<https://arxiv.org/abs/2410.02073>
Code và weights miễn phí: <https://github.com/apple/ml-depth-pro>

Depth Pro dự đoán metric depth và focal length từ một ảnh, nên phù hợp hơn
DepthART relative khi cần thử `X,Y,Z` theo mét mà không có intrinsics camera.
Nó vẫn không tạo ra ground-truth 3D cho HomeFire: cần ghi rõ đây là metric
estimate, kiểm tra bằng scale reference hoặc scene object nếu muốn báo sai số.

Pipeline đề xuất:

```text
YOLO26 BASE keypoint
  -> Depth Pro depth + focal length
  -> median depth trong patch quanh BASE
  -> pinhole back-projection
  -> XYZ metric estimate + uncertainty
```

Nếu chạy CPU quá chậm, giữ DepthART relative làm fallback và chỉ báo
`xyz_normalized`/NEAR-MID-FAR.

### B. Có video: VGGT + keypoint track + triangulation

**VGGT: Visual Geometry Grounded Transformer**, arXiv:2503.11651:
<https://arxiv.org/abs/2503.11651>
Code và model miễn phí: <https://github.com/facebookresearch/vggt>

VGGT nhận một hoặc nhiều view, dự đoán camera, depth, point maps và point
tracks. Với một đoạn video ngắn, đây là hướng phù hợp hơn cố ép một ảnh đơn
thành 3D tuyệt đối. YOLO keypoint được track qua các frame, sau đó lấy geometry
VGGT để ổn định vị trí tương đối; một kích thước tham chiếu duy nhất đặt scale.

### C. Hướng nghiên cứu mới nhưng chưa phải lựa chọn đầu tiên

- **Map-Det3D**, arXiv:2608.12179 (12/08/2026),
  <https://arxiv.org/abs/2608.12179>: multi-view streaming và metric 3D
  reconstruction. Hợp cho video nhiều frame, nhưng nặng và không khớp test ảnh
  đơn hiện tại.
- **MEOM**, arXiv:2608.30521 (31/08/2026),
  <https://arxiv.org/abs/2608.30521>: triangulation đa view từ phân bố heatmap.
  Chỉ đáng thử sau khi có heatmap head và ít nhất hai view.
- **M3SunAgent**, arXiv:2610.07982 (06/10/2026),
  <https://arxiv.org/abs/2610.07982>: agent gọi detector/depth/grounding tools.
  Đây là orchestration layer, không phải cải tiến lõi cần thiết cho benchmark
  HomeFire.

## Ma trận thử nghiệm được khuyến nghị

| Giai đoạn | Thay đổi | Tập dùng | Kết quả cần giữ |
|---|---|---|---|
| 2D-1 | Baseline + exact UDP inverse mapping | val rồi test | MAE, PCK, recall, F1 |
| 2D-2 | Adaptive tiling 2x2/3x3 | val chọn cấu hình | tiny-fire recall, PCK@25, latency |
| 2D-3 | Uncertainty head kiểu 2607.26921 | train-cal/val | NLL, ECE, coverage-risk |
| 2D-4 | Khóa cấu hình tốt nhất | test một lần | full report |
| 3D-1 | Depth Pro single-image | val subset | depth consistency, latency, scale sanity |
| 3D-2 | VGGT nếu có video | video subset | temporal jitter, relative 3D consistency |

Kết luận thực dụng: **2D nên làm adaptive tiling + uncertainty calibration
trước**. **3D nên dùng Depth Pro cho ảnh đơn; VGGT chỉ bật khi có chuỗi video**.
Các nhánh 3D phải báo rõ normalized/metric estimate và không được gọi là sai số
3D ground-truth nếu HomeFire không có nhãn không gian.

# Ghi chú chuẩn bị báo cáo tuần · 2D và 3D

**Khoảng báo cáo dự kiến:** 19–26/11/2026  
**Mốc dữ liệu đã rà soát:** 19/11/2026  
**Phạm vi:** FireGrounder-V3 và SAM_Experiment

> Tại thời điểm rà soát, tuần báo cáo mới có artifact đến ngày 19/11. Các kết quả dưới đây là những gì đã chạy và được lưu, chưa bao gồm hoạt động từ 20–26/11.

## Tóm tắt điều hành

- **2D:** Đánh giá P0 hình học trên 1.300 ảnh validation đưa mean từ 27,65 xuống 25,27 px, số ảnh lỗi trên 100 px từ 49 xuống 45. Mở ROI xuống dưới tăng tỷ lệ GT nằm trong ROI từ 401/871 (46,0%) lên 802/871 (92,1%). Bản tinh chỉnh đáy kết hợp ứng viên crop 960 giảm số lỗi trên 100 px thêm một ảnh, từ 45 xuống 44, giữ `new100 = 0` so với P0. Chưa đạt mục tiêu 38 lỗi và chỉ cứu một ảnh trong nhóm 25 ungated.
- **3D:** Đã nối V4 với ray casting qua mesh phòng, hiệu chỉnh keypoint theo train, thử cụm tia, kiểm tra độ nhạy, median nhiều frame, snap tia sượt cột và đưa điểm tinh chỉnh đáy vào hình học 3D. Trên test mô phỏng 92 ảnh thấy lửa, pipeline cuối trả XYZ ở 92/92 ảnh, mean 0,275 m, P95 0,589 m, không còn lỗi trên 1 m.
- **Giới hạn đánh giá:** Kết quả 2D là validation đã được dùng để phát triển. Kết quả 3D cuối là benchmark mô phỏng với camera ước lượng, chưa phải đo độ chính xác trong phòng thật.

## 1. Công việc 2D

### Mốc V4 và bộ chọn P0

Tập validation có 1.300 ảnh, gồm 894 ảnh dương tính được chấm điểm, 23 ảnh dương tính thiếu điểm và 406 ảnh nền. Trên 871 điểm dự đoán có mặt, V4 640 đạt mean 27,65 px, median 6,93 px, PCK@25 721/894, PCK@50 783/894 và 49 lỗi trên 100 px. Có 36/406 ảnh nền có dự đoán.

P0 dùng đặc trưng hình học trên pool ứng viên full, flip và tile 768 đã cache cho cả cohort. Kết quả giảm mean xuống 25,27 px, tăng PCK@25 lên 725/894 và PCK@50 lên 787/894, còn 45 lỗi trên 100 px. P0 đổi 7 dự đoán và cứu `val_1094`, `val_194`, `val_337`, `val_500`. Trên phép replay này không có lỗi >100 px mới. Đây là kết quả phát triển trên validation, chưa phải benchmark độc lập hay quyết định thay detector.

P0 được chọn vì cải thiện số liệu tổng so với V4 trong phép đánh giá hiện có. Chi phí 14,8 ms median và 56,1 ms P95 trong báo cáo P0 chỉ tính trích xuất đặc trưng/chấm pool cache, không gồm inference detector, giải mã ảnh hoặc tạo ứng viên.

### ROI mở xuống dưới P1

| ROI | GT nằm trong ROI |
|---|---:|
| Box V4 gốc | 401/871 · 46,0% |
| Box V4 mở xuống thêm 25% chiều cao | 802/871 · 92,1% |
| 49 ca đuôi, box gốc | 16/49 · 32,7% |
| 49 ca đuôi, ROI mở xuống | 20/49 · 40,8% |

Đây là **độ phủ GT của vùng tìm kiếm**, không phải số dự đoán đã được sửa. Bước tiếp theo cần chấm điểm trong ROI này bằng tín hiệu ảnh hoặc ứng viên detector rồi đo lại mean/PCK/lỗi lớn.

### ROI heatmap P2

Pilot tạo 1.384 crop huấn luyện, trong đó 1.086 ROI dương tính. Tuy nhiên, phép thử ghi nhận ROI chứa GT ở **0 crop** trong các mẫu cần refinement và heatmap không đổi dự đoán trên 1.300 ảnh. Mean vẫn 27,65 px, PCK@25 721, PCK@50 783, 49 lỗi trên 100 px. Pipeline ROI/nhãn crop cần được sửa trước khi dùng số này làm đánh giá kiến trúc heatmap.

### Tinh chỉnh đáy và ứng viên crop 960

Vùng tìm điểm dùng X trong ±0,15 chiều rộng box, Y từ 0,10 chiều cao phía trên đáy box đến 0,25 chiều cao phía dưới. Mức dịch tối đa là `min(35 px, 0,25 × h)` và điểm không được đi lên quá 3 px. Ngưỡng ứng viên được chọn trên train-stop. Với lượt hiện có, dùng lại cache ứng viên và kết quả crop 960 đã lưu, không chạy lại detector crop trên toàn validation.

| Cấu hình | Mean | Median | PCK@25 | PCK@50 | >100 px | Cứu lỗi lớn | Lỗi lớn mới |
|---|---:|---:|---:|---:|---:|---:|---:|
| V4 640 | 27,65 px | 6,93 px | 721/894 | 783/894 | 49 | 0 | 0 |
| P0 hình học | 25,27 px | 6,90 px | 725/894 | 787/894 | 45 | 4 | 0 |
| P0 + pool 768 | 25,08 px | 6,37 px | 726/894 | 789/894 | 45 | 4 | 0 |
| **P0 + crop đáy 960** | **25,09 px** | **6,44 px** | **727/894** | **790/894** | **44** | **5** | **0** |

Trong nhóm 25 ảnh trước đây không bật tile, chỉ `val_262` được đưa từ 101,16 px xuống 89,10 px. Bốn ca P0 cứu từ bước trước vẫn là `val_1094`, `val_194`, `val_337`, `val_500`. Tổng số lỗi lớn giảm một ảnh so với P0, chưa xuống mục tiêu 38.

Cận hình học của dải dịch cho thấy tối đa 12/49 ca có thể vào vùng ≤100 px bằng một điểm nằm trong ràng buộc hiện tại. Con số này là cận theo vị trí khả thi, không phải số ca mà thuật toán có thể nhận biết và cứu.

### Ảnh đối chiếu 2D

Ảnh dưới so sánh V4, P0 và P0 + crop đáy 960 trên `val_262`, ca trong nhóm ungated. Dấu xanh là GT, dấu đỏ là điểm dự đoán.

![So sánh V4, P0 và crop đáy trên val_262](../output/report_week_2026_11_19/assets/2d_val262_comparison.jpg)

Các ảnh định lượng khác để chọn đưa vào slide: `val_1094`, `val_194`, `val_337`, `val_500` là bốn ca P0 cứu; `val_262` là ca được crop 960 cứu; các ca ungated còn lại nằm trong [bảng per-image 1.300 ảnh](../output/v4_bottom_contact_coordinated_final/per_image.csv).

## 2. Công việc 3D

### Triển khai hình học DL-YOLO vào phòng mô phỏng

Đã thêm pipeline V4 → điểm chân lửa 2D → hiệu chỉnh camera/distortion → giao tia với mặt phẳng sàn hoặc mesh phòng. Kết quả cho thấy mặt phẳng sàn không mô tả được lửa trên bàn/tủ: với camera ước lượng trên 28 ảnh bề mặt cao, chiếu sàn cho mean 15,50 m; giao mesh cho mean 0,344 m trên 27/28 ảnh có giao điểm. Trên toàn bộ ảnh thấy lửa, ray–mesh đạt 91/92, mean 0,391 m, P95 0,848 m. Các kết quả này là trên cảnh tổng hợp.

### Hiệu chỉnh dọc điểm V4

Từ 86 cảnh train phát hiện được lửa, residual dọc median được khóa ở +2,677 px trên validation. Trên test camera ước lượng, mean ray–mesh giảm 0,391 → 0,295 m, P95 0,848 → 0,633 m, coverage 91/92. Profile ràng buộc checkpoint, độ phân giải và ngưỡng detector để tránh áp dụng nhầm cấu hình.

### Cụm tia, độ nhạy và median thời gian

- **Cụm tia cục bộ:** thử các tia quanh keypoint khi tia chính trượt mesh. Validation cứu 5 ca, nhưng ca trượt test gần cột vẫn chưa có XYZ. Cụm vote không đủ thống nhất ở ca đó.
- **Guard độ nhạy:** dịch thử keypoint và đo XYZ/đổi bề mặt. P95 xấu đi trên validation nên cấu hình guard bị loại khỏi profile đã chọn.
- **Median nhiều frame:** chỉ dùng frame hiện tại và frame đã quan sát trước, trên cùng bề mặt đỡ. Cấu hình cửa sổ 5 và bán kính 0,6 m giảm mean test estimated 0,295 → 0,283 m, P95 0,633 → 0,609 m. Trên frame đầu không có lịch sử nên kết quả giữ nguyên.

### Điểm 2D đáy và snap tia sượt cột

Đã nối refinement đáy 2D vào ray casting. Trên `scene_00206_frame_002`, sai số XYZ giảm từ **1,308 m xuống 0,069 m**. Với `scene_00208_frame_001`, tia estimated trượt mesh; khi camera ước lượng, ngay cả GT 2D cũng không giao được mesh. Snap vào mép chiếu của đỉnh cột cách tia 1,89 px và trả XYZ với sai số **0,577 m**.

Trên 92 ảnh test mô phỏng, sau phối hợp đạt 92/92 XYZ, mean **0,275 m**, median **0,258 m**, P95 **0,589 m**, 0 ca trên 1 m, 0 false XYZ. Trước phối hợp, stability profile đạt 91/92 XYZ, mean 0,283 m, P95 0,609 m và còn 1 ca trên 1 m. Trong 91 cặp so sánh hợp lệ, một cặp được đánh dấu cải thiện >5 cm và một cặp xấu đi >5 cm; ca còn lại là ca được khôi phục mới.

Với camera gốc của mô phỏng, bước phối hợp cuối đạt mean 0,223 m, P95 0,539 m trên 92 ảnh. Kết quả này giúp tách sai số detector/hình học khỏi sai số camera ước lượng, nhưng vẫn chưa đại diện camera thật.

### Ảnh đối chiếu 3D

Ảnh gồm hai ca đuôi: `scene_00206_frame_002` dùng điểm tiếp xúc 2D đã tinh chỉnh; `scene_00208_frame_001` dùng snap mép cột. Màu xanh lá là GT 2D, đỏ là V4, xanh dương là điểm tinh chỉnh khi có.

![Hai ca ray casting 3D sau xử lý](../output/report_week_2026_11_19/assets/3d_two_tail_cases.jpg)

Demo mặt bàn dùng cùng điểm V4 để đối chiếu chiếu xuống sàn với giao mặt bàn. Chiếu sàn sai 6,67 m, giao mặt bàn sai 0,12 m. **Đây là ảnh/cảnh mô phỏng.**

![Demo ray casting mặt bàn](../../SAM_Experiment/output/ray_mesh_refinement/demo.png)

Ảnh `scene_00208_frame_001` chứng minh cơ chế có thể lấp một trường hợp trượt mesh trong benchmark. Nó không chứng minh mọi mép vật thể thật có thể snap đúng. Mesh và hiệu chuẩn phải phản ánh phòng/camera thực.

## 3. Benchmark, ảnh và artifact

| Nhánh | Tập đo | Kết quả chính | Artifact |
|---|---|---|---|
| V4 / P0 / P1 / P2 | 1.300 validation, 894 dương tính, 406 nền | P0 mean 25,27 px; P1 GT coverage ROI 92,1%; P2 chưa đổi dự đoán | [P0](../output/v4_research_rescue/summary.json), [P1](../output/v4_research_rescue/p1/summary.json), [P2](../output/v4_research_rescue/p2/summary.json) |
| Refinement đáy | 1.300 validation, replay pool cố định | P0 + crop 960: 44 lỗi >100 px, `new100=0`, cứu `val_262` trong nhóm ungated | [Tóm tắt và từng ảnh](../output/v4_bottom_contact_coordinated_final/summary.json) |
| Ray–mesh đầu tiên | 144 ảnh test tổng hợp, 92 thấy lửa, 64 mặt sàn và 28 mặt cao | Camera estimated: 91/92, mean 0,391 m, P95 0,848 m | [Benchmark](../../SAM_Experiment/output/dl_yolo_room/benchmark_test.json) |
| Pixel correction | Test tổng hợp, 92 thấy lửa | Estimated: 91/92, mean 0,295 m, P95 0,633 m | [Replay](../../SAM_Experiment/output/ray_mesh_refinement/heldout_test.json) |
| Cụm tia + guard + median | Test tổng hợp, 92 thấy lửa | Selected rescue + temporal: 91/92, mean 0,283 m, P95 0,609 m | [Replay](../../SAM_Experiment/output/mesh_stability/heldout_test.json) |
| Bottom contact + grazing snap | Test tổng hợp, 92 thấy lửa | 92/92, mean 0,275 m, P95 0,589 m, 0 lỗi >1 m | [Replay](../../SAM_Experiment/output/contact_grazing/heldout_test.json), [inference trực tiếp](../../SAM_Experiment/output/contact_grazing/test_inference.json) |

Quick test 3D đạt 37/37 assertions. Đây là test hợp đồng cục bộ về depth, intrinsics, xyz và pipeline import; không phải kiểm định độ chính xác camera thật.

## 4. Ý tưởng tiếp theo

### 2D

1. **Chấm ảnh trong ROI mở xuống 25%.** Đã chứng minh vùng chứa GT tăng lên 92,1%; cần thử bộ chấm cục bộ có giới hạn dịch và ngưỡng khóa train-stop. Báo riêng hit-rate ứng viên, mean/PCK và số >100 px.
2. **Tập trung phần còn lại của 25 ungated.** Bốn ca còn >100 nhưng P0 kéo xuống dưới 100 (`val_1094`, `val_194`, `val_337`, `val_500`) cho thấy hướng chọn vùng có ích; riêng pool 960 cứu thêm `val_262`. Phân loại phần còn lại theo GT ngoài reach, crop thiếu lửa hay selector chọn sai.
3. **Sửa bài toán tạo ROI cho heatmap.** Pilot có 0/1.384 ROI chứa GT ở các crop cần refinement; rà phép chiếu box/keypoint, tọa độ ảnh sau crop, quy ước EXIF và lưu preview trước khi huấn luyện tiếp.
4. **Tách đánh giá phát triển và xác nhận.** Chốt policy trên train-stop/OOF, dùng cảnh/clip tách rời, sau đó mới đo một split sạch. Không dùng lựa chọn theo khoảng cách GT để tuyên bố cải thiện inference.

### 3D

1. **Đo trên camera/phòng thật.** Chụp checkerboard cùng đúng camera mode, lấy (K,D), pose (R,t), đo mesh mặt sàn/bàn/cột và XYZ của các điểm lửa giả lập hoặc mốc. Hiện vật liệu nội quan điện thoại và mesh phòng không thay thế pose của CCTV.
2. **Mở rộng snap cho cạnh đứng/đỉnh khác nhau.** Thêm các ca synthetic ở biên mesh, mép cột và vật thể mảnh, rồi đo sai số snap, tỷ lệ false XYZ và ngưỡng khoảng cách trên validation.
3. **Đo temporal trên video có chuyển động thật.** Benchmark hiện có 4 frame/cảnh tổng hợp. Thử video cố định với occlusion, detector dropout và cảnh thay đổi, ghi trễ khởi động, reset theo scene/bề mặt và drift.
4. **Phân tích sai số theo (x,y,z), khoảng cách và góc tia.** Báo XYZ-axis MAE, lỗi Euclid, P95, coverage và tỷ lệ tia gần song song riêng. Điều này giúp thấy camera pose, keypoint hay mesh đang chi phối.

## 5. Câu kết có thể dùng khi báo cáo

“Trong tuần đã cải thiện bộ chọn 2D và xây dựng nhánh định vị 3D đơn mắt có hiệu chỉnh camera, giao mesh và ổn định theo thời gian. Trên validation, P0 giảm mean 2D xuống 25,27 px, còn 45 lỗi trên 100 px; refinement đáy và crop giảm thêm một lỗi lớn, không tạo lỗi lớn mới. Trên test mô phỏng, nhánh 3D cuối trả được tọa độ cho 92/92 ảnh thấy lửa, mean 0,275 m và P95 0,589 m. Việc tiếp theo là tăng độ phủ cứu các ca 2D còn lại và kiểm chứng 3D bằng camera, pose và kích thước phòng đo thật.”

## 6. Danh sách file nên mở khi chuẩn bị slide

- Số liệu 2D và ảnh từng validation: `output/v4_research_rescue/summary.json`, `output/v4_research_rescue/p1/roi_coverage.csv`, `output/v4_bottom_contact_coordinated_final/per_image.csv`.
- Ảnh 2D đối chiếu `val_262`: `output/report_week_2026_11_19/assets/2d_val262_comparison.jpg`.
- Số liệu 3D theo từng ảnh: `D:\LAB\SAM_Experiment\output\contact_grazing\heldout_test.json`.
- Ảnh 3D hai ca mục tiêu: `D:\LAB\FireGrounder-V3\output\report_week_2026_11_19\assets\3d_two_tail_cases.jpg`.
- Demo mặt bàn/sàn: `D:\LAB\SAM_Experiment\output\ray_mesh_refinement\demo.png`.
- Profile 3D đã khóa: `D:\LAB\SAM_Experiment\output\contact_grazing\final_profile.json`.

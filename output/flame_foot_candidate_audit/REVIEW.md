# Rà ứng viên flame_foot trên validation

Đối chiếu 128 ảnh lửa từ validation đã lưu. Có 126 ảnh với box V4 và hai ảnh thiếu box là `val_321` và `val_956`. V4 chọn box lớn nhất làm mốc. Crop và crop lật ngang đều xuất phát từ box đó. Chỉ giữ ứng viên crop có IoU với box V4 từ 0,30. ProbPose dùng tọa độ đã lưu trên cùng box, chưa áp dụng bộ lọc quality. Hai ảnh không có box vẫn nằm trong mẫu số PCK.

| Ứng viên được phép chọn | MAE trên 126 ảnh | PCK@25 trên 128 ảnh | PCK@50 trên 128 ảnh |
|---|---:|---:|---:|
| V4 | 15,58 px | 107 | 114 |
| V4, crop | 13,11 px | 111 | 117 |
| V4, crop lật ngang | 13,14 px | 110 | 116 |
| V4, crop và crop lật ngang | 12,23 px | 111 | 117 |
| V4, ProbPose | 13,87 px | 109 | 115 |
| Cả bốn ứng viên | **11,09 px** | **112** | **118** |

Các hàng nhiều ứng viên dùng **oracle**, tức dùng nhãn để chọn điểm gần nhất. Đây là giới hạn trên của phép chọn trong tập ứng viên đang có. P90 giảm từ **42,36 xuống 26,43 px**. Có **35/126 ảnh** giảm sai số ít nhất 5 px. Trong 12 ca V4 lệch hơn 50 px, oracle cứu được bốn ca và còn tám ca mọi ứng viên đều lệch hơn 50 px. Với 120 ảnh có IoU giữa box V4 và nhãn từ 0,50, MAE giảm từ 14,28 xuống 9,63 px và cả bốn ca vượt ngưỡng 50 px được cứu đều nằm trong nhóm này. Sáu ảnh có IoU thấp hơn không có ca nào vượt qua ngưỡng 25 hoặc 50 px nhờ đổi ứng viên.

## Rà 30 ảnh

Mẫu xem gồm 12 ảnh sai nhiều nhất, tám ảnh có cải thiện oracle lớn nhất trong phần còn lại và 10 ảnh lấy mẫu cố định (năm lửa nhỏ, năm còn lại). Mẫu cố ý có nhiều ca khó. Vòng màu xanh lục là nhãn, hồng là V4, xanh lam là crop, vàng là crop lật ngang và tím là ProbPose. Khung xanh lục là box nhãn, khung hồng là box V4.

[Bảng ảnh 1](review_1.jpg) · [Bảng ảnh 2](review_2.jpg) · [Bảng ảnh 3](review_3.jpg)

| Ảnh | Nhận xét khi xem điểm trên ảnh |
|---|---|
| val_1149 | Box V4 tập trung vào vùng lửa phía trên và trái. Nhãn nằm thấp hơn ở vùng bên phải. IoU 0,26. |
| val_223 | Nhãn nằm gần đầu nguồn của tia sáng. Các điểm dự đoán nằm xa hơn dọc theo tia, cùng lệch trên 100 px. |
| val_38 | Các điểm tập trung ở vùng sáng thấp bên phải, sát phía dưới vùng lửa. Cả bốn điểm đều lệch trên 110 px. |
| val_724 | Vùng lửa quá sáng, khó thấy ranh giới tiếp xúc. Các điểm tập trung cao hơn nhãn và đều lệch trên 100 px. |
| val_305 | Nhiều mép sáng và vị trí tiếp xúc trong cùng box. Crop tiến gần nhãn nhất nhưng vẫn lệch 66,4 px. |
| val_715 | V4 và các lượt crop chọn chân lửa phía phải. Nhãn nằm ở một phần lửa khác về phía trái. |
| val_1269 | Có vùng sáng rộng và nhiều mép. ProbPose đưa sai số từ 67,9 xuống 41,8 px. |
| val_349 | Box đã khớp vùng lửa. Crop chuyển điểm từ giữa vùng lửa về mép tiếp xúc phía trái, từ 66,0 xuống 9,9 px. |
| val_174 | Crop dịch điểm về phía nhãn ở mép trái, từ 61,9 xuống 46,7 px. |
| val_319 | Box V4 kéo dài xuống vùng bên dưới điểm chuẩn. Cả hai lượt crop thiếu ứng viên đủ IoU. |
| val_815 | Vùng lửa thấp và dàn ngang. Các điểm trải rộng dọc mép dưới, V4 vẫn gần nhãn nhất. |
| val_626 | Box khớp vùng lửa nhưng có nhiều chi tiết sáng dọc chân đống củi. Crop lật ngang giảm từ 55,2 xuống 46,6 px. |
| val_602, val_1239, val_70, val_960 | Crop tạo được điểm gần nhãn hơn. Hai ca đầu vượt ngưỡng 25 px nhờ đổi điểm. |
| val_77, val_1038, val_577, val_638 | Crop lật ngang hoặc ProbPose bổ sung điểm tốt. Với val_577 và val_638, hai lượt V4 crop đều thiếu ứng viên đủ IoU. |
| val_1234, val_913, val_757, val_883, val_1265 | Các điểm phần lớn tụ ở chân ngọn lửa. Lợi ích khi đổi điểm nhỏ vì V4 vốn lệch dưới 7 px. |
| val_73, val_1161, val_564, val_781, val_788 | Có ca crop cải thiện nhẹ nhưng cũng có ca đổi nhầm sang một chân lửa khác. Ở val_788, V4 lệch 1,4 px còn crop và crop lật ngang lệch 78,2 và 84,6 px. |

Các nhận xét hình ảnh dùng để phân loại lỗi và chọn ca duyệt lại. Chúng chưa phải quyết định sửa nhãn.

Bước kế tiếp có căn cứ là thử một bộ chọn nhẹ với V4, crop và crop lật ngang. Tập này đã đưa thêm ba ảnh qua ngưỡng 50 px trong oracle. Thêm ProbPose chỉ đưa thêm một ảnh qua ngưỡng đó nhưng hạ MAE oracle từ 12,23 xuống 11,09 px. Giữ nó làm nhánh so sánh khi đo chi phí chạy. Các ca mọi điểm đều sai, đặc biệt val_223, val_724 và val_715, cần ứng viên khác hoặc thêm ngữ cảnh về nguồn lửa.

[Dữ liệu theo từng ảnh](benchmark.json) · [Script tái lập](../../tools/benchmark_flame_foot_oracle.py)

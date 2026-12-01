# Rà lại 11 ảnh lỗi lớn

`review.json` ghi kết luận cho cả 11 ảnh, nhãn gốc, dự đoán V4 và ứng viên hỗ
trợ. Thư mục `overlays/` chứa ảnh gốc có đánh dấu: xanh lá là nhãn đã lưu, đỏ
là V4, xanh cyan là ứng viên chọn bằng ground truth để hỗ trợ xem ảnh; vàng
là nhãn nháp. Không dùng điểm cyan như đầu ra tự động hoặc báo cáo benchmark.

Hai thay đổi nằm **riêng trong bản nháp** `cohort_review_draft.json`:

- `val_362`: loại khỏi cohort chấm điểm vì box nhãn nằm trên máy giặt, không
  thấy lửa rõ trong ảnh. Đây là ca cần người duyệt xác nhận; không tự động gán
  ảnh là negative.
- `val_815`: đề xuất điểm nháp `(1040, 665)` trên đầu đốt thay cho điểm
  `(1317, 667)` ở phần lửa bị gió thổi. Tọa độ chính xác còn cần duyệt; file
  nhãn YOLO nháp nằm tại `label_drafts/val_815.txt`.

Các nhãn và dataset gốc, cùng benchmark đã đóng băng, không bị ghi đè. Bản
nháp được tạo sau khi nhìn các lỗi validation; không dùng nó như tập kiểm tra
độc lập hay dùng mức giảm MAE từ hai thay đổi này làm bằng chứng model tốt hơn.

Kết luận theo ảnh:

| Ảnh | Đã rà lại | Hành động |
|---|---|---|
| 1194 | V4 chọn hoa đỏ trên nền, lửa nằm ở đầu đốt bên phải. | Giữ nhãn; cần chọn đúng box. |
| 1003 | Có hai ngọn lửa thật; V4 chọn ngọn nhỏ ở góc, nhãn nhắm ngọn lớn trên vật cháy. | Rà điểm tiếp xúc; cần chọn đúng đám lửa. |
| 228 | V4 chọn đèn mái nhà thay cho lửa trong chậu. | Giữ nhãn; cần giảm nhầm đèn và chọn đúng box. |
| 489 | Đám cháy rộng, hai vị trí ở hai đầu cùng vùng cháy. | Cần duyệt định nghĩa một điểm đại diện. |
| 91 | V4 chọn vùng tuyết/cành cây; lửa đích ở vật bên trái. | Giữ nhãn; cần ứng viên mới. |
| 362 | Box `yolo_fallback` nằm trên máy giặt, không thấy lửa rõ. | Loại tạm khỏi cohort rà nhãn; không tự kết luận negative. |
| 815 | Nhãn ở rìa ngọn lửa bị thổi; nguồn cháy trên đầu đốt ở bên trái. | Có điểm nhãn nháp; cần duyệt. |
| 1149 | Nhãn ở chân thấp bên phải vật cháy; V4 chọn phần trên bên trái. | Rà điểm tiếp xúc; có ứng viên tile gần nhãn. |
| 38 | Lửa sát mép ảnh, phản xạ sàn và nhiều vùng tiếp xúc. | Cần duyệt nhãn; không tự đổi. |
| 724 | Điểm `yolo_fallback` là đáy box; lửa sáng gắt và bị che. | Cần duyệt nhãn bằng ảnh/video gốc. |
| 568 | Nhiều lưỡi lửa trong thùng, chân lửa bị che. | Cần duyệt quy ước; không tự đổi. |

Các điểm cyan chỉ ra vị trí có sẵn để con người xem. Hai selector đã thử trước
đó chưa chọn đúng ổn định các ca này; chưa có bản sửa model đã kiểm chứng.

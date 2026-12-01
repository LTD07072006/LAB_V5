# Thí nghiệm chọn một điểm từ nhiều ứng viên — 20 ca còn lỗi

## Thiết lập

- Giữ checkpoint V4 cố định; tạo ứng viên từ các lượt ảnh đầy đủ, flip và tile.
- Bộ chọn OOF đã huấn luyện xếp hạng ứng viên theo đặc trưng ứng viên, không dùng GT khi suy luận. Mỗi ảnh vẫn trả về đúng một điểm.
- Tính sai số Euclidean tới điểm GT; giữ nguyên MAE/mean, PCK@25 và PCK@50.
- Tập này là 20 ca tail đã chọn để rà lỗi, không đại diện cho toàn validation.

## Kết quả trên 20 ảnh

| Chỉ số | V4 640 | Bộ chọn nhiều ứng viên |
|---|---:|---:|
| Mean/MAE | 190.91 px | 189.08 px |
| Median | 141.15 px | 133.12 px |
| PCK@25 | 0/20 | 0/20 |
| PCK@50 | 0/20 | 0/20 |
| Lỗi >100 px | 20/20 | 20/20 |
| Ảnh đổi ứng viên | — | 1/20 |

Bộ chọn chỉ đổi ứng viên ở `val_1254`, giảm sai số từ 162.60 xuống 126.12 px; ảnh vẫn thuộc nhóm >100 px. Vì vậy thí nghiệm hiện tại **chưa giải quyết được nhóm 20 ca**, dù mean nhóm giảm nhẹ.

## Độ phủ ứng viên (chẩn đoán oracle)

Trong pool hiện có, ứng viên gần GT nhất nằm trong 25 px ở 9/20 ảnh, trong 50 px ở 13/20 và trong 100 px ở 20/20. Đây là phép chọn *oracle* có dùng GT để tìm gần nhất, nên chỉ đo tiềm năng của pool; không phải kết quả mô hình. Khoảng cách giữa độ phủ oracle và kết quả bộ chọn cho thấy nút thắt chính hiện tại là xếp hạng/chọn ứng viên.

## Toàn validation

Trên lượt ứng viên validation 768 px, so với mốc V4 640 px, mean ghi nhận đổi từ 27.65 xuống 24.52 px; lỗi >100 px từ 49 xuống 43; PCK@25 từ 721/894 lên 724/894; PCK@50 từ 783/894 lên 789/894. FP nền giữ ở 36/406. Đây là kết quả selector nhiều ứng viên trên toàn validation; do ứng viên được tạo ở 768 px còn mốc V4 là 640 px, đây chưa phải ablation chỉ thay bộ chọn.

Mixed replay có dùng tile 960 px riêng trên ảnh tail cho mean 24.40 px và 42 lỗi >100. Không nên xem đây là so sánh benchmark khớp hoàn toàn với V4 vì độ phân giải ứng viên khác nhau giữa ảnh.

## Kết luận và bước tiếp

Chưa nên huấn luyện detector đa-instance mới bằng nhãn hiện tại: mỗi ảnh chỉ có một điểm GT nên không có giám sát đầy đủ cho các vùng lửa còn lại. Trước tiên cần cải thiện bộ chọn bằng dự đoán OOF ở cùng cấu hình ứng viên; sau đó kiểm tra riêng những cảnh có nhiều nguồn lửa và rà tính nhất quán điểm nhãn. Nếu muốn đánh giá nhiều đám cháy thật sự, bổ sung nhiều điểm/instance GT rồi mới báo cáo metric ghép dự đoán với GT.

Danh sách từng ảnh: [multi_candidate_remaining20.csv](multi_candidate_remaining20.csv). Ảnh xem nhanh: [remaining20_gallery.html](remaining20_gallery.html).


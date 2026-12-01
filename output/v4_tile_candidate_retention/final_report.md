# Tile candidate retention: 6 ảnh mục tiêu

Giữ V4 cố định. So pool cũ 3×3 (confidence ≥0,15) với pool mở rộng 3×3 + lưới dày 4×4 (confidence ≥0,05). Bộ lưu giữ gom ứng viên theo cụm không gian, giữ đại diện theo chất lượng/đồng thuận, ứng viên có rủi ro OOF thấp và ứng viên gần biên tile. Bộ chọn vẫn trả một điểm/ảnh.

## Kết quả trên 6 ảnh đã chọn để rà lỗi

| Chỉ số | V4 640 | Pool mới + bộ chọn |
|---|---:|---:|
| Mean/MAE | 229.96 px | 143.91 px |
| PCK@25 | 0/6 | 0/6 |
| PCK@50 | 0/6 | 2/6 |
| Lỗi >100 px | 6/6 | 4/6 |

Pool cũ top‑2 có ứng viên trong 50 px ở 0/6 ảnh. Pool mới giữ được ứng viên trong 50 px ở 6/6 ảnh (trong 100 px ở 6/6). Đây là **oracle coverage** đo sau khi sinh ứng viên, có dùng GT để chấm ứng viên gần nhất; không phải chất lượng chọn điểm lúc suy luận.

Bộ chọn thực tế giảm mean của nhóm, đưa `val_356` và `val_17` xuống dưới 100 px. `val_569`, `val_243`, `val_689` và `val_1279` vẫn trên 100 px: có ảnh pool đã chứa ứng viên tốt nhưng bộ chấm xếp hạng sai; ở một số ảnh khác, quy ước điểm trong vùng lửa rộng còn mơ hồ.

## Ngưỡng thử trên train-stop

Ngưỡng remote 100 là phương án thử, chưa thay ngưỡng production local/remote 100/200. Trên train-stop, 100/100 cho mean 34,31 px, 20 lỗi >100, PCK@25 236, PCK@50 273 và FP nền 32/121; so với ngưỡng đang khóa 100/200 (mean 36,01 px; 20 lỗi >100; PCK@25 235; PCK@50 274; FP 32/121), phương án mới giảm mean và tăng PCK@25 nhưng giảm PCK@50 một ảnh, đồng thời phát sinh 1 lỗi >100 mới thay vì 0. Chưa thay cấu hình đang dùng; cần đánh giá toàn validation trên cùng pool trước.

Mình cũng đã train thử risk ranker có thêm đặc trưng sát biên tile trên OOF. Ngưỡng được chọn trên train-stop đạt 20 lỗi >100, PCK@25 236, PCK@50 275, FP 32/121; nhưng khi áp dụng vào sáu ảnh này chỉ cứu được `val_356`, còn 5/6 ảnh vẫn >100 px (mean 169,92 px). Kém hơn bộ chọn cũ với pool đa dạng, nên chưa dùng ranker mới.

Các ảnh này là nhóm validation đã chọn để debug; kết quả sáu ảnh không phải benchmark độc lập và chưa nên cập nhật checkpoint V4.

## Tệp

- `final_comparison.csv`: sai số từng ảnh và độ phủ pool.
- `six_candidates_overlay.jpg`: GT xanh lá, điểm V4 đỏ, ứng viên được giữ cyan, điểm mới chọn magenta.
- `tools/fix_v4_tile_candidate_retention.py`: sinh pool cũ và dày.
- `tools/summarize_v4_tile_candidate_retention.py`: lưu pool đa dạng và chấm bằng bộ chọn OOF.

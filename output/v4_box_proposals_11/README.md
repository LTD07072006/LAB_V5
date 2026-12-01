# Box ứng viên V4 cho 11 ảnh

`proposals.json` lưu mọi dự đoán từ ảnh toàn khung, ảnh lật và bốn ô ảnh;
không dùng ground truth khi tạo hoặc sắp thứ tự. Các box IoU ≥ 0,55 được xếp
vào cùng nhóm, nhưng **mọi điểm keypoint và nguồn dự đoán vẫn được giữ** trong
`members`. Nhóm sắp theo confidence đại diện; đó chưa phải bộ chọn lửa đúng.

- `overlays/`: mỗi nhóm có số thứ tự, confidence, box đại diện và keypoint.
- `roi_overlays/`: ROI mở rộng quanh box đại diện, đệm ít nhất 48 px mỗi phía.
- Trong JSON còn có ROI 1,2×, 1,5× và 2×. Chúng là phép mở rộng hình học;
  chưa chạy lại mô hình trong các ROI này.
- `coverage_diagnostic.json`: đối chiếu nhãn sau khi đã sinh ứng viên. Kết quả
  oracle chỉ cho biết có ứng viên gần nhãn, không phải điểm số mô hình triển khai.

| Ảnh | Nhóm | IoU box tốt nhất với nhãn | Keypoint gần nhãn nhất |
|---|---:|---:|---:|
| val_1194 | 2 | 0,88 | 16,4 px |
| val_1003 | 3 | 0,73 | 47,9 px |
| val_228 | 3 | 0,88 | 3,1 px |
| val_489 | 6 | 0,79 | 1,9 px |
| val_91 | 2 | 0,00 | 473,6 px |
| val_362 | 1 | không chấm | không chấm |
| val_815 | 4 | 0,62 | 24,4 px |
| val_1149 | 3 | 0,26 | 17,0 px |
| val_38 | 1 | 0,93 | 31,7 px |
| val_724 | 3 | 0,59 | 17,5 px |
| val_568 | 6 | 0,81 | 2,5 px |

`val_362` bị nghi nhãn lửa giả và chỉ được hiển thị để rà soát. Nhãn chân lửa
của `val_815` và một số ảnh lửa trải rộng còn mơ hồ; xem
`output/v4_exif_corrected/review_11/README.md`. Một số chân lửa có thể nằm
ngoài box lửa, nên IoU box và khoảng cách điểm là hai kiểm tra khác nhau.

Trong 10 ảnh được đối chiếu với nhãn hiện có, 8 ảnh có ít nhất một box đạt
IoU 0,5; 7 ảnh có ít nhất một điểm cách nhãn ≤25 px. Tập này được chọn vì lỗi
lớn, một số nhãn chưa chắc chắn, và ground truth được dùng để tìm ứng viên
gần nhất; đây không phải kết quả MAE/PCK độc lập. `val_91` vẫn thiếu box gần
vùng lửa đích. Chưa tích hợp selector vào pipeline.

Tạo lại bằng `D:/LAB/.venv/Scripts/python.exe tools/generate_v4_box_proposals.py`
và chấm độ phủ bằng `D:/LAB/.venv/Scripts/python.exe tools/audit_v4_box_proposals.py`.

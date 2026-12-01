# Rà lại 11 ảnh validation - V4 frozen

Chạy lại V4 trên ảnh/nhãn canonical EXIF của DDAF_Reproduction/work/data/val.json; 640 px, FP32 CPU, confidence 0,25, chọn box lớn nhất. Tọa độ và khoảng cách theo pixel ảnh gốc.

Nhận xét là quan sát thủ công trên overlay hiện tại, chưa chứng minh nguyên nhân hay chất lượng nhãn. Sai số cũ làm tròn và có thể khác protocol; không kết luận đã sửa chỉ dựa trên so sánh này.

| Ảnh | GT (x, y) px | V4 (x, y) px | Sai số mới | Sai số cũ xấp xỉ | Nhận xét hiện tại |
|---|---:|---:|---:|---:|---|
| [val_1194](val_1194.png) | (1514.0, 739.0) | (1509.7, 729.6) | 10.3 px | 1091 px | Box chọn vùng lửa nhỏ; điểm gần GT |
| [val_1003](val_1003.png) | (450.0, 379.0) | (416.1, 344.7) | 48.2 px | 722 px | Box đúng vùng lửa; điểm lệch lên/trái GT |
| [val_228](val_228.png) | (673.0, 689.0) | (670.9, 687.0) | 2.9 px | 583 px | Box chọn lửa phía dưới; điểm gần GT |
| [val_489](val_489.png) | (903.0, 542.0) | (913.7, 543.1) | 10.8 px | 500 px | Vùng cháy rộng; điểm gần GT |
| [val_91](val_91.png) | (193.0, 289.0) | (872.4, 580.4) | 739.2 px | 474 px | Box chọn vùng sáng khác xa vùng lửa được gắn nhãn |
| [val_362](val_362.png) | (391.5, 98.0) | Không trả điểm | Không trả điểm | 317 px | Không có box đạt confidence 0,25; cần duyệt nguồn và nhãn |
| [val_815](val_815.png) | (1317.0, 667.0) | (1304.8, 665.3) | 12.3 px | 252 px | Vùng lửa trải rộng; điểm gần GT |
| [val_1149](val_1149.png) | (627.0, 301.0) | (522.7, 208.5) | 139.4 px | 142 px | Box chỉ phủ phần trái vùng cháy; điểm lệch GT |
| [val_38](val_38.png) | (18.0, 594.0) | (140.7, 627.1) | 127.0 px | 114 px | Box phủ vùng cháy sát mép ảnh; điểm lệch ngang so với GT |
| [val_724](val_724.png) | (528.5, 875.0) | (561.8, 772.0) | 108.3 px | 111 px | Box/điểm cao hơn GT; có thể thiếu phần chân lửa |
| [val_568](val_568.png) | (1008.0, 820.0) | (1118.2, 833.8) | 111.0 px | 103 px | Box đúng vùng lửa trong thùng; điểm chọn khác GT |

Ảnh minh họa: xanh lá = GT; xanh dương = V4. Điểm có thể che nhau khi dự đoán gần nhãn. Xem results.json để biết box, confidence và số box đạt ngưỡng.

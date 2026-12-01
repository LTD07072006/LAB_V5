# Quy ước tọa độ EXIF cho V4

Ảnh đưa vào detector được giải mã theo hướng EXIF; box và điểm dự đoán nằm
trong hệ tọa độ ảnh sau khi xoay. Nhãn Home-Fire gốc trong các ảnh đã kiểm tra
được lưu theo hệ tọa độ ảnh thô. Trước khi so sánh hoặc tạo nhãn để train với
ảnh đã xoay, phải chuyển cả box và điểm về hệ tọa độ ảnh sau EXIF.

`tools/normalize_v4_cohort_exif.py` tạo bản cohort mới và kiểm tra nguồn nhãn
của từng ảnh xoay với file YOLO 8 cột. Nó lưu SHA-256 cohort gốc và các phép
chuyển trong `output/v4_exif_corrected/provenance.json`. Bản cũ giữ nguyên.
`tools/export_exif_upright_labels.py` tạo bản sao toàn bộ nhãn ở
`output/v4_exif_corrected/upright_labels/`: 27 ảnh train, 3 val và 3 test
được đổi tọa độ. `tools/build_upright_home_fire_dataset.py` đã ghép các nhãn
này với bản sao ảnh độc lập tại `output/v4_exif_corrected/home_fire_upright_dataset/`;
33 ảnh mang EXIF xoay được xoay vật lý và mã hóa JPEG lại với quality 95.
Dataset có `dataset.yaml` riêng, không trỏ vào ảnh và nhãn gốc.

Thứ tự tạo lại: `inventory_home_fire_exif.py`,
`normalize_v4_cohort_exif.py`, `export_exif_upright_labels.py`,
`build_upright_home_fire_dataset.py`. Builder từ chối ghi đè dataset đã có.

Điểm được chuyển theo tọa độ tâm pixel; box được chuyển theo cạnh pixel liên
tục. Ví dụ orientation 8: điểm `(x, y)` từ ảnh rộng `W` thành
`(y, W-1-x)`, còn cạnh box dùng `W-x`. Cả tám orientation được so sánh với
Pillow trên ảnh tổng hợp. `tools/benchmark_v4_inference.py` chuyển nhãn gốc
sang tọa độ ảnh detector trước khi chấm; đầu ra mặc định là một file mới.

Trên cohort validation cố định, chấm lại V4 đạt MAE 21,36 px, PCK@25 357/408,
PCK@50 378/408, so với 26,74 px, 354/408 và 375/408 trước khi căn EXIF.
MAE dùng 406 ảnh có dự đoán, hai ảnh còn lại tính trượt PCK. Đây là thay đổi
cách đo, không phải tăng chất lượng dự đoán. Cohort này chỉ có ba ảnh cần xoay;
không suy rộng con số này thành kết quả trên mọi split/checkpoint.

Selector và các thí nghiệm trong `output/v4_exif_corrected/` là nghiên cứu:
không chọn điểm theo ground truth của validation và không áp vào pipeline cho
tới khi vượt đối chứng ở MAE, PCK, P90, độ phủ và false positive trên bộ phù hợp.

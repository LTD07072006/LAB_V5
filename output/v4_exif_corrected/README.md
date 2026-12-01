# EXIF và các ca sai lớn của V4

- `home_fire_upright_dataset/dataset.yaml`: dataset Home-Fire độc lập; ảnh và
  nhãn được sao chép, 33 ảnh EXIF 8 được xoay vật lý và nhãn được chuyển.
- `dataset_exif_inventory.json`, `upright_labels/manifest.json`,
  `home_fire_upright_dataset/manifest.json`: nguồn, số lượng và cách xuất.
- `cohort.json`, `provenance.json`: bản cohort được đổi tọa độ so với nguồn.
- `selector_benchmark.json`: selector cũ, ngưỡng từng được chọn bằng validation,
  chỉ dùng để phân tích; không diễn giải là kiểm tra holdout độc lập.
- `train_stop_selector_benchmark.json`: selector chỉ chọn ngưỡng trên train-stop;
  không có ngưỡng nào vượt các điều kiện, nên giữ V4.
- `extreme_candidate_diagnostic.json`: ảnh lật/ô ảnh trên 13 ca validation
  đã biết lỗi hoặc thiếu dự đoán. Mục `oracle` dùng ground truth để chẩn đoán,
  không được dùng làm dự đoán triển khai.
- `multiview_train_fit.json`, `multiview_train_stop.json`,
  `multiview_selector_train_stop.json`: 213 ảnh fit, 53 ảnh stop. Selector
  học từ 1.526 ứng viên và chọn margin 1,0 trên stop. V4: MAE 18,49 px,
  PCK@25 45/53, PCK@50 50/53. Selector: MAE 17,87 px, PCK không đổi.
- `multiview_extreme_selector.json`: với margin đã khóa, selector không đổi
  điểm ở 11 ca lỗi lớn; hai ảnh thiếu dự đoán cũng chưa được khắc phục.
- `visual_pair_selector.json`: bộ chọn theo từng cặp dùng hình học và thống kê
  màu quanh box. Train 213 ảnh, khóa ngưỡng trên 53 ảnh train-stop. Không có
  ngưỡng đạt điều kiện MAE/P90/PCK; hệ thống giữ V4. Ở ngưỡng 0,95, MAE tăng
  từ 18,49 lên 53,80 px; có ca chọn nhầm điểm làm lỗi 1,68 → 941,43 px.
- `full_selector_train_manifest.json`: manifest cho 2.763 ảnh train có nhãn
  lửa và 1.137 ảnh nền trong dataset EXIF-upright. Nguồn nhãn điểm của nhóm
  dương: 2.570 SAM3, 94 manual, 99 YOLO fallback. Chưa tạo dự đoán V4 cho toàn
  bộ ảnh, chưa chia cảnh/clip và chưa huấn luyện selector trên manifest này.

Kết quả train-stop chưa chứng minh chất lượng trên cảnh mới: V4 đã được huấn
luyện trên các ảnh train này, chưa có dự đoán detector out-of-fold và chưa đo
false positive khi tăng số lượt dự đoán. Không tự động đưa selector vào pipeline.

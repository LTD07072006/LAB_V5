# 🚀 Hướng dẫn chạy Run 4 Hard Negatives trên Kaggle (Đã chuẩn hóa)

> **Lưu ý cập nhật:** 
> - Đã loại bỏ 15 ảnh `val` lọt vào train (xóa sạch Data Leakage). Toàn bộ 45 ảnh Hard Negatives mục tiêu (thảm đỏ, đèn LED) đều thuộc split `train`.
> - Đã sửa và khóa tọa độ chuẩn cho `test_1093.jpg` ([1107.0, 820.0]).
> - Dữ liệu benchmark chuẩn đã mở rộng lên **200 ảnh test sạch** (`gold_200_clean.json`).
> - Không cần nén và upload thủ công 1.7 GB: tận dụng dataset `pengbo00/home-fire-dataset` (6,500 ảnh) đã có sẵn trên Kaggle và gói bundle gọn nhẹ (~20 MB gồm weights + code + labels) qua Kaggle CLI.

---

## ⚡ Quy trình 1-Click tự động (Khuyến nghị)

Toàn bộ script và cấu hình đã được đóng gói sẵn trong `kaggle_push/`:
- Bundle: `kaggle_push/bundle`
- Notebook: `kaggle_push/kernel/run.ipynb`

### Bước 1: Đẩy phiên bản mới của FlameFoot Bundle lên Kaggle

```powershell
cd D:\LAB\FireGrounder-V3\kaggle_push\bundle
$env:KAGGLE_API_TOKEN = "KGAT_df55fd58454fdffac95ad2e544cc9760"
$env:KAGGLE_USERNAME = "tdl070706"
kaggle datasets version -p . -m "Run 4: Clean Hard Negatives + Gold 200 benchmark"
```

### Bước 2: Đẩy Kernel kích hoạt huấn luyện và đánh giá đối đầu

```powershell
cd D:\LAB\FireGrounder-V3\kaggle_push\kernel
$env:KAGGLE_API_TOKEN = "KGAT_df55fd58454fdffac95ad2e544cc9760"
$env:KAGGLE_USERNAME = "tdl070706"
kaggle kernels push -p .
```

### Bước 3: Theo dõi tiến độ

```powershell
kaggle kernels status tdl070706/flamefoot-train
```

Khi kernel hoàn tất (khoảng ~110-120 phút trên Tesla T4):
1. **BASELINE**: Đánh giá trên 200 ảnh test sạch.
2. **V3 (Primary)**: Đánh giá trên 200 ảnh test sạch.
3. **V4 (Targeted)**: Huấn luyện 60 epochs (lặp Hard Negatives x3) + Đánh giá trên 200 ảnh test sạch.
4. Bảng tổng hợp đối đầu 3 model sẽ hiển thị trực tiếp ở cuối output.

---

## 📊 Tiêu chí nghiệm thu V4 (Pass Criteria)

1. **Hiệu năng tổng thể:**
   - MAE trên 200 ảnh sạch $\le$ Baseline (giảm $\ge 5\%$ so với baseline).
   - Median error không tăng.
   - PCK@10 không tụt.
2. **Loại bỏ False Positives:**
   - `test_418.jpg` (thảm đỏ): confidence giảm xuống $< 0.25$ (hoặc không kích hoạt).
   - `test_888.jpg` (thảm đỏ): confidence $< 0.25$.
   - `test_99.jpg` (đèn LED): confidence $< 0.25$.
3. **Recall thực tế:**
   - Tỷ lệ phát hiện lửa thật giữ vững $\ge 80\%$ (không bị triệt tiêu lửa thật).

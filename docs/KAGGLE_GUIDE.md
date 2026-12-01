# Chạy FlameFoot trên Kaggle

> Dành cho `train_flamefoot_final.py`. Trên Kaggle **không có repo**, nên phải upload 4 file
> cần thiết. Tất cả đã đóng gói sẵn trong `kaggle_bundle.zip` (5.8 MB).

---

## 1. Chuẩn bị (làm 1 lần)

### 1.1. Upload bundle thành Kaggle Dataset

1. Vào **kaggle.com → Datasets → New Dataset**
2. Upload `kaggle_bundle.zip`, đặt tên ví dụ `flamefoot-bundle`
3. **Create** — Kaggle tự giải nén. Sau khi xong, dataset có:

```
train_flamefoot_final.py
yolo_pose_primary_labels_all6500.zip     ← nhãn primary-box mới nhất
yolo11n-pose.pt                          ← pretrained, khỏi tải lại
firebase_yolo26n_pose.yaml               ← kiến trúc P2-head của project
```

> Bundle **không** chứa ảnh (1.83 GB). Ảnh dùng dataset public của Kaggle.

### 1.2. Tạo notebook

**File → Import Notebook** → chọn `FlameFoot_Kaggle_Run.ipynb`.

---

## 2. Cấu hình notebook (cột phải)

| Mục | Chọn |
|---|---|
| **Accelerator** | `GPU T4 x2` |
| **Add Input** | `flamefoot-bundle` (dataset của bạn) |
| **Add Input** | `pengbo00/home-fire-dataset` (ảnh gốc, public) |
| **Internet** | **On** (để `pip install -U ultralytics`) |

Rồi **Run All**.

---

## 3. Notebook làm gì

| Cell | Việc |
|---|---|
| 1 | Check GPU + tự dò script / zip nhãn / thư mục ảnh trong `/kaggle/input` |
| 2 | `pip install -U ultralytics` (cần bản có module `Pose26`) |
| 3 | Chạy `train_flamefoot_final.py --device 0 --strict-arch` |
| 4 | In MAE / Median / PCK@5-10-25-50 trên 100 ảnh gold + vẽ loss curve |
| 5 | Liệt kê file zip kết quả để tải về |

Script tự làm phần còn lại: verify 6500 nhãn ↔ 3900/1300/1300 ảnh, dựng work dataset bằng
symlink (không copy 1.8 GB), train, `val(split=test)`, benchmark, đóng gói.

---

## 4. Không dùng notebook thì chạy tay

```python
# Cell 1
!pip install -q -U ultralytics

# Cell 2
!python /kaggle/input/flamefoot-bundle/train_flamefoot_final.py --device 0 --strict-arch
```

Chỉ cần vậy. Mọi đường dẫn tự dò.

---

## 5. Kết quả lấy ở đâu

`/kaggle/working/runs/flame_foot_primary_<timestamp>_weights.zip` gồm:

| File | Nội dung |
|---|---|
| `best.pt` | trọng số tốt nhất |
| `last.pt` | checkpoint cuối |
| `results.csv`, `args.yaml` | log huấn luyện |
| `val_metrics.json` | metrics `val(split=test)` |
| `gold_standard_benchmark.json` | MAE / PCK + sai số từng ảnh |
| `manifest.json` | nguồn nhãn, số liệu split, hyperparams |

Tải ở panel **Output** (cột phải) → giải nén `best.pt` vào
`models/FireBase_YOLO26/best.pt` (nhớ backup bản cũ trước).

---

## 6. Lỗi thường gặp

| Triệu chứng | Nguyên nhân | Cách xử lý |
|---|---|---|
| `Không thấy train_flamefoot_final.py` | Chưa Add Input bundle | Add Input `flamefoot-bundle` |
| `Khong tim thay dataset` | Chưa Add Input ảnh | Add Input `pengbo00/home-fire-dataset` |
| `Khong dung duoc kien truc ... Pose26` | ultralytics quá cũ | `!pip install -U --pre ultralytics`, hoặc bỏ `--strict-arch` |
| `0 anh — kiem tra lai dataset root` | Dataset ảnh chưa mount xong | Restart session rồi chạy lại |
| `... anh khong co nhan` | Nhãn và ảnh khác bộ | Kiểm tra đúng `yolo_pose_primary_labels_all6500.zip` |
| Hết RAM / OOM | `batch=16` quá lớn | `--batch 8` |
| Muốn train nhanh hơn | Chỉ dùng 1 GPU | `--device 0,1 --batch 32` |

---

## 7. Thời gian dự kiến

T4 x1, 35 epoch, 3900 ảnh, imgsz 640: **~20–30 phút** (tuỳ `mosaic` và số box/ảnh).
Cộng thêm ~3 phút cho bước dựng dataset + benchmark 100 ảnh.

---

## 8. Ghi chú về learning rate (quan trọng)

Ultralytics **bỏ qua `lr0` và `lrf` khi `optimizer='auto'`** (mặc định) — nó tự fit LR theo
dataset/epochs. Script cũ đặt `lr0=0.01` mà không khai báo optimizer, nên LR thực tế không
phải 0.01.

Script này khai báo tường minh `optimizer="AdamW"`, `lr0=0.002` (giống
`models/FireBase_YOLO26/train_firebase_yolo26.py` — cấu hình đã train ra `best.pt` hiện tại).

Muốn dùng lại SGD 0.01 kiểu Ultralytics mặc định:

```bash
!python {SCRIPT} --device 0 --optimizer SGD --lr0 0.01
```

Đừng dùng `--optimizer auto` rồi kỳ vọng `--lr0` có tác dụng — script sẽ in cảnh báo.


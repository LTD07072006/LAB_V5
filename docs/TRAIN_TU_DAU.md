# Train lại FlameFoot từ đầu

Hướng dẫn đầy đủ, từ kiểm tra dữ liệu đến cài model mới vào pipeline.

---

## 0. Bạn đang train cái gì

| Thành phần | Giá trị |
|---|---|
| Kiến trúc | `firebase_yolo26n_pose.yaml` — P2-micro head, 4 scale, module `Pose26` |
| Khởi tạo | `yolo11n-pose.pt` (transfer learning, không phải from-scratch) |
| Nhãn | `yolo_pose_primary_labels_all6500.zip` — 8 cột, primary-box, 4509 ảnh có lửa |
| Ảnh | `datasets/home-fire-dataset` — 3900 / 1300 / 1300 |
| Kết quả | `best.pt` + benchmark 100 ảnh gold |

> **"Từ đầu"** ở đây nghĩa là train lại từ checkpoint pretrained `yolo11n-pose.pt` — đúng cách
> project vẫn làm. Không nên train from-scratch (random weights): 3900 ảnh quá ít, model sẽ không hội tụ.

---

## 1. Kiểm tra dữ liệu trên máy (2 phút, không cần GPU)

```bash
cd D:\LAB\FireGrounder-V3
python train_flamefoot_final.py --dry-run
```

Phải thấy đúng như sau — nếu lệch thì **dừng lại, đừng train**:

```
train     3900   3900    2763   1137      0     0
val       1300   1300     894    406      0     0
test      1300   1300     852    448      0     0
Tong anh co lua: 4509 / 6500
```

- `thieu 0` = mọi ảnh đều có nhãn
- `thua 0` = không có nhãn mồ côi
- `4509` = đúng số ảnh có lửa của bộ primary-box

---

## 2. Chọn nơi train

| | Máy này | Kaggle |
|---|---|---|
| GPU | Intel UHD (không CUDA) | Tesla T4 16 GB |
| Thời gian 35 epoch | **> 20 giờ** (ước tính, CPU) | **~25 phút** |
| Kết luận | ❌ chỉ dùng để `--dry-run` | ✅ dùng để train |

Máy local **không có GPU NVIDIA** nên train thật phải làm trên Kaggle (miễn phí).

---

## 3. Train trên Kaggle — 4 bước

### 3.1. Upload bundle (làm 1 lần, và mỗi khi sửa script)

1. Kaggle → **Datasets → New Dataset**
2. Upload `kaggle_bundle.zip` (11 MB) → đặt tên `flamefoot-bundle` → **Create**

Bundle gồm: script, zip nhãn, `yolo11n-pose.pt`, `firebase_yolo26n_pose.yaml`,
và `baseline_best.pt` (model hiện tại, để so sánh).

### 3.2. Import notebook

Kaggle → **File → Import Notebook** → chọn `FlameFoot_Kaggle_Run.ipynb`

### 3.3. Cấu hình (cột phải)

| Mục | Chọn |
|---|---|
| Accelerator | `GPU T4 x2` |
| Add Input | `flamefoot-bundle` |
| Add Input | `pengbo00/home-fire-dataset` |
| Internet | **On** |

### 3.4. Run All

Hoặc chạy tay 2 cell:

```python
!pip install -q -U ultralytics
!python /kaggle/input/flamefoot-bundle/train_flamefoot_final.py --device 0 --strict-arch
```

Xong sẽ có `/kaggle/working/runs/flame_foot_primary_<timestamp>_weights.zip`.

---

## 4. Đọc kết quả — và so với model cũ

### 4.1. Lấy baseline của model đang chạy (làm trước hoặc song song)

```python
!python /kaggle/input/flamefoot-bundle/train_flamefoot_final.py \
    --eval-only /kaggle/input/flamefoot-bundle/baseline_best.pt
```

In ra MAE / Median / PCK@10 / PCK@25 trên **cùng 100 ảnh gold** → đây là mốc để so.

### 4.2. Đọc số của model mới

Cell 4 của notebook in sẵn:

```
Gold-100 : MAE xx.xx px | Median xx.xx px | PCK@10 xx.x% | PCK@25 xx.x%
```

| Chỉ số | Ý nghĩa | Muốn |
|---|---|---|
| **MAE** | sai số trung bình (px) | càng **thấp** |
| **Median** | sai số điển hình, ít bị ảnh xấu kéo | càng **thấp** |
| **PCK@10** | % ảnh sai ≤ 10 px | càng **cao** |

**Quy tắc quyết định:** chỉ thay model khi **MAE giảm ≥ 5%** *và* **PCK@10 không giảm**.
Chênh lệch 1–2% là nhiễu, đừng thay.

---

## 5. Cài model mới

### 5.1. Backup model cũ (bắt buộc)

```bash
cd D:\LAB\FireGrounder-V3
copy models\FireBase_YOLO26\best.pt models\FireBase_YOLO26\best_prev.pt
```

### 5.2. Giải nén và thay

Tải zip ở panel **Output** → giải nén → copy `best.pt` vào:

```
models\FireBase_YOLO26\best.pt
```

### 5.3. Test pipeline

```bash
python models\Depth3D_Localizer\pipeline.py --image <ảnh_test.jpg> --depth none --imgsz 640
```

> ⚠️ **`pipeline.py` mặc định chạy `--imgsz 384`**, còn model mới train ở **640**.
> Khi so sánh model cũ/mới, phải dùng **cùng một imgsz**. Nếu thấy keypoint kém chính xác hơn,
> thử `--imgsz 384` (khớp mặc định) rồi so lại.

---

## 6. Nếu kết quả tệ hơn — nút vặn

Sửa **một thứ một lần**, rồi train lại và so MAE.

| Triệu chứng | Nút vặn | Lệnh |
|---|---|---|
| Keypoint lệch, box ổn | Tăng trọng số keypoint | `--epochs 35` + sửa `HP["pose"]=18.0` |
| Box kém đi | Giảm `pose` về mặc định | `HP["pose"]=12.0` |
| Học không kịp trong 35 epoch | Tăng epoch | `--epochs 60` |
| Học quá nhanh, loss dao động | Giảm LR | `--lr0 0.001` |
| Lửa nhỏ bị bỏ sót | Tăng `imgsz` | `--imgsz 768` (chậm hơn ~1.5×) |
| Overfit (train giảm, val tăng) | Giảm mosaic, tăng patience | `HP["mosaic"]=0.3`, `HP["patience"]=25` |

Sửa `HP` ở đầu file `train_flamefoot_final.py`, nhớ **rebuild bundle** rồi upload lại.

---

## 7. Train lại lần 2, 3…

- Mỗi lần chạy tạo run mới `flame_foot_primary_<timestamp>` — **không ghi đè** run cũ.
- `manifest.json` trong mỗi zip ghi lại đúng thông số đã dùng → so sánh được về sau.
- Muốn đặt tên dễ nhớ: `--name pose18_mosaic03`.

---

## 8. Checklist

```
[ ] python train_flamefoot_final.py --dry-run  → 4509, thieu 0, thua 0
[ ] Sửa script? → rebuild kaggle_bundle.zip → upload lại Kaggle Dataset
[ ] Kaggle: GPU T4 x2 + 2 dataset + Internet On
[ ] Chạy --eval-only baseline_best.pt → ghi lại MAE / PCK@10
[ ] Train → ghi lại MAE / PCK@10 của model mới
[ ] MAE giảm ≥5% và PCK@10 không giảm? → mới thay
[ ] Backup best.pt → best_prev.pt
[ ] Copy best.pt mới → test pipeline.py với --imgsz 640
[ ] Cập nhật AGENTS.md (mục weights đang dùng)
```

---

## 9. Rebuild bundle sau khi sửa script

```bash
python -c "import zipfile,pathlib as P; z=zipfile.ZipFile('kaggle_bundle.zip','w',zipfile.ZIP_DEFLATED); [z.write(s,a) for s,a in [('train_flamefoot_final.py','train_flamefoot_final.py'),('yolo_pose_primary_labels_all6500.zip','yolo_pose_primary_labels_all6500.zip'),('yolo11n-pose.pt','yolo11n-pose.pt'),('models/FireBase_YOLO26/firebase_yolo26n_pose.yaml','firebase_yolo26n_pose.yaml'),('models/FireBase_YOLO26/best.pt','baseline_best.pt')]]; z.close(); print('ok')"
```

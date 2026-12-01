# 🎯 Giai đoạn 2: Targeted Hard Negatives — Spec đầy đủ

**Mục tiêu:** Diệt tận gốc 2 failure mode chính: Thảm đỏ & Nguồn sáng trắng

**Nguyên tắc:** Chỉ thay đổi **một biến** (thêm HN), giữ nguyên mọi thứ khác để so sánh công bằng.

---

## 📊 1. Phân tích Failure Mode (từ benchmark 93 ảnh sạch)

### 1.1. False Positives đã xác định

| Ảnh | Failure Mode | Guard verdict | Baseline detection | Nguyên nhân |
|-----|--------------|---------------|-------------------|-------------|
| test_418 | Thảm đỏ | ok_low_conf | conf ~0.35 | Màu đỏ + texture vằn → nhầm lửa |
| test_888 | Thảm đỏ/gỗ | ok_low_conf | conf ~0.28 | Tương tự 418, góc khác |
| test_99 | Đèn LED trắng | veto_white | conf ~0.55 | Nguồn sáng điểm, màu trắng → nhầm lửa |
| test_821 | Đèn vàng trần | ok_low_conf | conf ~0.32 | Ánh sáng khuếch tán vàng |

### 1.2. Phân bố theo loại

```
Thảm/vải đỏ:     2/93 = 2.15%  (418, 888)
Nguồn sáng trắng: 1/93 = 1.08%  (99)
Nguồn sáng vàng:  1/93 = 1.08%  (821)
───────────────────────────────
Tổng FP:          4/93 = 4.30%
```

**Quan sát quan trọng:**
- Thảm đỏ là failure mode **nghiêm trọng nhất** (2/4 = 50% FP)
- Đèn trắng có conf cao nhất (0.55) → nguy hiểm, nếu không có Guard sẽ là TP
- Cả 4 ca đều **không có trong tập train hiện tại** → model chưa học negative pattern này

---

## 🎨 2. Chiến lược Hard Negatives

### 2.1. Nguồn ảnh HN

**Tier 1: Ảnh gốc từ test (đã verify FP)**
- `test_418.jpg` — thảm đỏ góc trực diện
- `test_888.jpg` — thảm đỏ góc nghiêng
- `test_99.jpg` — đèn LED trắng

**Tier 2: Tìm thêm từ tập train/val (chưa có nhãn negative)**
- Quét `datasets/dataset_fire_pose/` tìm ảnh:
  - Thảm đỏ/vải đỏ (HSV: H=0-10, S>0.3, V>0.3)
  - Đèn vàng/trắng (grayscale hoặc S<0.05, V>0.8)
- Script: `tools/find_similar_negatives.py` (viết mới)

**Tier 3: Augmentation từ 3 ảnh gốc**
- Không tìm được đủ từ Tier 2 → tạo crops/aug từ Tier 1

### 2.2. Số lượng mục tiêu

| Loại | Mục tiêu | Nguồn | Lý do |
|------|----------|-------|-------|
| Thảm đỏ | 15-20 ảnh | 2 gốc + 13-18 tìm thêm/aug | Pattern phức tạp, cần nhiều góc |
| Đèn trắng | 8-10 ảnh | 1 gốc + 7-9 tìm thêm/aug | Pattern đơn giản hơn |
| Đèn vàng | 5-8 ảnh | 1 gốc + 4-7 tìm thêm/aug | Ít nghiêm trọng hơn |
| **Tổng** | **28-38 ảnh** | | |

**Ngưỡng tối thiểu:** 20 ảnh (nếu < 20, **không train** — quá ít để học pattern)

### 2.3. Quy trình tạo Hard Negatives

```bash
# Bước 1: Tìm ảnh tương tự từ tập hiện có
python tools/find_similar_negatives.py \
    --targets test_418.jpg test_888.jpg test_99.jpg \
    --search-in datasets/dataset_fire_pose/images/{train,val} \
    --out datasets/hard_negatives/candidates.json

# Bước 2: Review thủ công (duyệt candidates.json)
# - Chọn ảnh thực sự giống failure mode
# - Loại ảnh có lửa thật bị nhầm
# → Tạo datasets/hard_negatives/selected.txt

# Bước 3: Nếu < 20 ảnh → tạo augmentation
python tools/make_hard_negative_crops.py \
    --images test_418.jpg test_888.jpg test_99.jpg \
    --target-count 30 \
    --out datasets/hard_negatives/augmented/ \
    --strategy multi_crop,color_jitter,rotate

# Bước 4: Tạo labels (tất cả là negative — không có bbox)
python tools/create_negative_labels.py \
    --images datasets/hard_negatives/{selected,augmented}/*.jpg \
    --out datasets/hard_negatives/labels/

# Bước 5: Verify không có ảnh lửa thật lọt vào
python tools/qa_labels.py \
    --images datasets/hard_negatives/ \
    --mode negative_only \
    --fail-on-fire
```

---

## ⚙️ 3. Cấu hình Train Run 4

### 3.1. Dataset composition

```yaml
# datasets/fire_base_pose_run4.yaml
path: datasets/dataset_fire_pose_run4/

train: images/train  # = train gốc + HN
val: images/val      # KHÔNG THÊM HN vào val
test: images/test    # Giữ nguyên 93 ảnh sạch

nc: 1
names: ['fire']
kpt_shape: [1, 3]  # 1 keypoint BASE (x, y, visibility)
```

**Merge strategy:**
```bash
# Tạo dataset mới (không sửa dataset gốc)
mkdir -p datasets/dataset_fire_pose_run4/{images,labels}/{train,val,test}

# Symlink tập val/test (không đổi)
ln -s ../../dataset_fire_pose/images/val/* \
      datasets/dataset_fire_pose_run4/images/val/
ln -s ../../dataset_fire_pose/labels/val/* \
      datasets/dataset_fire_pose_run4/labels/val/
# Tương tự cho test

# Merge train = gốc + HN
cp -r datasets/dataset_fire_pose/images/train/* \
      datasets/dataset_fire_pose_run4/images/train/
cp -r datasets/hard_negatives/images/* \
      datasets/dataset_fire_pose_run4/images/train/
# Tương tự cho labels
```

### 3.2. Hyperparameters (giữ nguyên baseline)

```python
# train_flamefoot_run4.py
model_config = "firebase_yolo26n_pose.yaml"
data_config = "fire_base_pose_run4.yaml"

train_args = {
    "imgsz": 768,           # ⬆️ Tăng từ 640 (baseline dùng 640)
    "epochs": 150,          # Giữ nguyên
    "batch": 16,            # Giữ nguyên
    "patience": 30,         # Giữ nguyên
    "save_period": 10,      # Giữ nguyên
    "device": 0,            # GPU
    
    # Augmentation — TĂNG cho HN ít
    "hsv_h": 0.02,          # ⬆️ Tăng từ 0.015 (tăng 33%)
    "hsv_s": 0.8,           # ⬆️ Tăng từ 0.7
    "hsv_v": 0.5,           # ⬆️ Tăng từ 0.4
    "degrees": 15.0,        # ⬆️ Tăng từ 10.0
    "translate": 0.15,      # Giữ nguyên
    "scale": 0.6,           # Giữ nguyên
    "shear": 0.0,           # Giữ nguyên
    "flipud": 0.0,          # Giữ nguyên (lửa không lật dọc)
    "fliplr": 0.5,          # Giữ nguyên
    "mosaic": 1.0,          # Giữ nguyên
    "mixup": 0.1,           # Giữ nguyên
    
    # Optimizer
    "optimizer": "AdamW",   # Giữ nguyên
    "lr0": 0.001,           # Giữ nguyên
    "lrf": 0.01,            # Giữ nguyên
    "momentum": 0.937,      # Giữ nguyên
    "weight_decay": 0.0005, # Giữ nguyên
    
    # Loss weights — CHÚ Ý keypoint
    "box": 7.5,             # Giữ nguyên
    "cls": 0.5,             # Giữ nguyên (1 class)
    "kobj": 2.0,            # ⬆️ Tăng từ 1.0 (quan trọng!)
    "pose": 12.0,           # Giữ nguyên
    
    # Validation
    "val": True,            # Mỗi epoch
    "plots": True,          # Lưu chart
}
```

**Thay đổi so với baseline:**
1. ✅ `imgsz: 768` — tăng resolution cho keypoint nhỏ
2. ✅ Aug mạnh hơn (hsv, degrees) — tránh overfit HN
3. ✅ `kobj: 2.0` — tăng trọng số objectness cho keypoint (HN không có keypoint)

### 3.3. Checklist trước train

```bash
# ✓ 1. Verify dataset balance
python tools/audit_primary_box.py \
    --dataset datasets/dataset_fire_pose_run4/ \
    --check-balance \
    --min-negative-ratio 0.2 \
    --max-negative-ratio 0.5

# ✓ 2. Verify không có ảnh lửa trong HN
python tools/qa_labels.py \
    --images datasets/hard_negatives/ \
    --mode strict \
    --fail-on-suspicious

# ✓ 3. Test load dataset với ultralytics
python -c "
from ultralytics import YOLO
model = YOLO('firebase_yolo26n_pose.yaml')
model.val(data='fire_base_pose_run4.yaml', split='train', batch=1)
print('✓ Dataset loads OK')
"

# ✓ 4. Backup baseline weights
cp models/FireBase_YOLO26/training_runs/firebase_yolo26n/weights/best.pt \
   models/FireBase_YOLO26/training_runs/baseline_before_run4.pt

# ✓ 5. Lock git state
git add -A
git commit -m "chore: freeze state before Run 4 training

- Baseline: best.pt (commit $(git rev-parse --short HEAD))
- Benchmark: 93 clean, MAE = [ghi số baseline]
- Dataset: added $(ls datasets/hard_negatives/images | wc -l) HN"
```

---

## 📈 4. Evaluation Protocol

### 4.1. Metrics to compare

| Metric | Baseline (Run 3) | Run 4 | Delta | Pass? |
|--------|------------------|-------|-------|-------|
| **MAE trên 93 sạch** | [TBD] | [TBD] | [TBD] | Δ ≤ +0.5 px |
| **Recall@conf>0.3** | [TBD] | [TBD] | [TBD] | Không giảm > 2% |
| **FP (test_418)** | ✗ (conf 0.35) | ✓ (conf < 0.2) | | Phải fix |
| **FP (test_888)** | ✗ (conf 0.28) | ✓ (conf < 0.2) | | Phải fix |
| **FP (test_99)** | ✗ (conf 0.55) | ✓ (conf < 0.3) | | Phải fix |
| **Precision** | [TBD] | [TBD] | [TBD] | Tăng ≥ 1% |

**Pass criteria (cả 4 điều kiện):**
1. ✅ MAE không tăng quá 0.5 px (chấp nhận trade-off nhỏ)
2. ✅ Recall không giảm quá 2% (không bỏ sót lửa thật)
3. ✅ 3 FP chính (418/888/99) phải có conf < 0.25 (diệt tận gốc)
4. ✅ Precision tăng ≥ 1% (cải thiện thực sự)

### 4.2. Test suite

```bash
# Test 1: Benchmark 93 ảnh sạch
python tools/score_benchmark.py \
    --model runs/train_run4/weights/best.pt \
    --benchmark output/gold_100_clean.json \
    --out runs/train_run4/eval_clean.json

# Test 2: 4 ảnh FP đã biết
python tools/test_fp_fixes.py \
    --model runs/train_run4/weights/best.pt \
    --images test_418.jpg test_888.jpg test_99.jpg test_821.jpg \
    --baseline-model models/FireBase_YOLO26/training_runs/baseline_before_run4.pt \
    --out runs/train_run4/fp_comparison.json

# Test 3: Full test set (để phát hiện regression)
python tools/score_benchmark.py \
    --model runs/train_run4/weights/best.pt \
    --test-split test \
    --out runs/train_run4/eval_full_test.json

# Test 4: Val set (kiểm tra overfit)
python -c "
from ultralytics import YOLO
model = YOLO('runs/train_run4/weights/best.pt')
metrics = model.val(split='val')
print(f'Val mAP50: {metrics.box.map50:.4f}')
print(f'Val mAP50-95: {metrics.box.map:.4f}')
"
```

### 4.3. Visualization

```bash
# So sánh prediction Baseline vs Run 4 trên 4 FP
python tools/visualize_model_comparison.py \
    --model-a models/FireBase_YOLO26/training_runs/baseline_before_run4.pt \
    --model-b runs/train_run4/weights/best.pt \
    --images test_418.jpg test_888.jpg test_99.jpg \
    --out runs/train_run4/visual_comparison/

# Tạo confusion examples (ảnh model còn nhầm)
python tools/find_confusion_cases.py \
    --model runs/train_run4/weights/best.pt \
    --test-split test \
    --top-k 10 \
    --out runs/train_run4/confusion_cases.html
```

---

## 🚨 5. Failure Scenarios & Mitigation

### Scenario A: Run 4 fix được FP nhưng MAE tăng > 1px
**Nguyên nhân:** Model học "reject mạnh" → keypoint dịch chuyển
**Mitigation:** Tăng `pose: 12.0 → 15.0` (ưu tiên keypoint hơn), train lại

### Scenario B: Run 4 không fix được FP (conf vẫn > 0.3)
**Nguyên nhân:** HN quá ít hoặc không đủ đa dạng
**Mitigation:**
1. Kiểm tra HN có thật sự giống failure mode không (xem lại Tier 2)
2. Tăng số lượng HN lên 50-60 ảnh (tạo thêm aug)
3. Tăng `cls: 0.5 → 1.0` (penalty mạnh hơn cho FP)

### Scenario C: Recall giảm > 3% (bỏ sót lửa thật)
**Nguyên nhân:** Model học "quá cẩn thận", reject cả lửa màu đỏ thật
**Mitigation:**
1. Kiểm tra HN có ảnh lửa thật bị nhầm không (re-run QA)
2. Giảm tỉ lệ HN: chỉ giữ 15-20 HN rõ ràng nhất
3. Train với `augment=False` trên HN (không aug HN, chỉ aug positive)

### Scenario D: Overfit trên 93 ảnh test
**Nguyên nhân:** 3 FP (418/888/99) vốn từ test set → leak
**Mitigation:**
1. **Không dùng 3 ảnh gốc để đánh giá cuối cùng** — chỉ xem trend
2. Đánh giá chính thức trên bộ test độc lập thứ 2 (50 ảnh từ val)
3. Report cả 2 số: "93 sạch" (có leak) và "50 độc lập" (không leak)

---

## ✅ 6. Checklist hoàn thành Stage 2

### Phase 2A: Preparation (2-3 ngày)
- [ ] Chạy `find_similar_negatives.py` → có ≥ 20 candidates
- [ ] Review thủ công candidates → chọn đúng failure mode
- [ ] Nếu < 20 → chạy `make_hard_negative_crops.py` → đủ 28-38 ảnh
- [ ] Tạo labels negative (empty .txt)
- [ ] QA: `qa_labels.py --mode negative_only --fail-on-fire` → PASS
- [ ] Merge vào `dataset_fire_pose_run4/train/`
- [ ] `audit_primary_box.py --check-balance` → ratio 0.2-0.5 → PASS
- [ ] Backup baseline weights
- [ ] Git commit freeze state

### Phase 2B: Training (1 ngày trên Kaggle)
- [ ] Upload dataset lên Kaggle
- [ ] Chạy `train_flamefoot_run4.py` với config trên
- [ ] Monitor training: loss không diverge, val mAP không drop
- [ ] Tải weights về: `runs/train_run4/weights/best.pt`

### Phase 2C: Evaluation (1 ngày)
- [ ] Test 1: `score_benchmark.py` trên 93 sạch → có số MAE
- [ ] Test 2: `test_fp_fixes.py` trên 4 FP → conf < 0.25 cho 418/888/99
- [ ] Test 3: Full test set → không regression
- [ ] Test 4: Val metrics → không overfit
- [ ] Visualization: `visualize_model_comparison.py` → có ảnh đối chiếu
- [ ] So với Pass Criteria (mục 4.1) → QĐ chọn Baseline hay Run 4

### Phase 2D: Decision & Documentation
- [ ] Nếu Run 4 PASS → copy `best.pt` làm checkpoint mới
- [ ] Nếu Run 4 FAIL → phân tích (mục 5), quyết định train lại hay giữ Baseline
- [ ] Update `AGENTS.md` changelog với số liệu đầy đủ
- [ ] Commit kết quả: weights + metrics + visual comparison

---

## 📝 7. Scripts cần viết (chưa có trong repo)

### 7.1. `tools/find_similar_negatives.py`
```python
"""
Tìm ảnh giống failure mode từ tập train/val.
Input: --targets (3 ảnh FP), --search-in (thư mục)
Output: candidates.json với score tương đồng
"""
# Logic:
# - Extract màu HSV histogram của targets
# - So sánh cosine similarity với mọi ảnh trong search-in
# - Loại ảnh đã có nhãn lửa (đọc labels/)
# - Top 50 ảnh giống nhất → candidates.json
```

### 7.2. `tools/create_negative_labels.py`
```python
"""
Tạo file .txt rỗng (negative labels) cho HN.
Input: --images (thư mục ảnh HN)
Output: labels/*.txt (empty file)
"""
# Logic: for img in images: touch labels/{stem}.txt
```

### 7.3. `tools/test_fp_fixes.py`
```python
"""
So sánh conf của Baseline vs Run 4 trên 4 ảnh FP.
Input: --model (Run 4), --baseline-model, --images
Output: JSON + bảng conf trước/sau
"""
```

### 7.4. `tools/visualize_model_comparison.py`
```python
"""
Vẽ ảnh so sánh prediction 2 model side-by-side.
Input: --model-a, --model-b, --images
Output: HTML grid với bbox + conf + keypoint
"""
```

---

**Ước tính thời gian:** 4-5 ngày (1 người full-time)
- Prep: 2-3 ngày (tìm/tạo HN, QA, merge dataset)
- Train: 6-8h (Kaggle GPU)
- Eval: 1 ngày (4 test suite + visualization + decision)

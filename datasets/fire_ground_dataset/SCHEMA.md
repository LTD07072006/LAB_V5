# SCHEMA — `dataset_labels.json` (YOLO fire pose, 1 keypoint = gốc lửa)

> **Đọc mục 0, 2b và 4 trước khi làm bất cứ điều gì.**
> File này là đặc tả duy nhất cho `dataset_labels.json`. Nếu có mâu thuẫn với bất kỳ file `.txt` nào, **JSON là chuẩn**.
>
> Nhãn trong file **không gắn với một kiến trúc cụ thể**. Mục 0 và 2b mô tả ý nghĩa dữ liệu; mục 11
> hướng dẫn convert sang format của kiến trúc bạn chọn.

---

## 0. TL;DR cho AI agent

- `dataset_labels.json` là **nguồn chân lý duy nhất**: 6.500 record = 6.500 ảnh.
- **Nhãn trong file này độc lập với kiến trúc model.** Ba thứ cố định, không đổi dù bạn train model gì:
  1. `boxes[].bbox` = `[cx, cy, w, h]` chuẩn hoá 0..1 (tâm + kích thước)
  2. `fire_base` = `[x, y]` chuẩn hoá 0..1
  3. Mỗi **ảnh** có đúng **1** điểm gốc lửa — không phải mỗi box một điểm (mục 2b)

  Còn lại — số cột `.txt`, `kpt_shape`, bỏ/giữ box smoke, có cột visibility hay không — là **lựa chọn
  của kiến trúc**, xem **mục 11**.
- **Kiến trúc gốc đã train** (chỉ để tham chiếu, không bắt buộc): YOLO26n-pose, head `Pose26`,
  P2-Micro 4 scale, `nc = 1`, `kpt_shape = [1, 2]`, ultralytics 8.4.198. Với kiến trúc đó, mỗi dòng
  `.txt` có **7 cột**: `class cx cy w h kx ky` — chuẩn hoá 0..1, **6 chữ số thập phân**, **không** có
  cột visibility.
- Ảnh nhiều box fire → **lặp lại y nguyên cùng một keypoint cho mọi dòng**.
- Kiến trúc gốc bỏ `cls_id = 1` (smoke) **vì model chỉ có 1 class**. Model 2 class thì **giữ** box smoke —
  dữ liệu vẫn còn, xem mục 11.
- `has_fire = 0` → **file `.txt` rỗng** (mẫu âm), không phải lỗi.
- Từ JSON + ảnh gốc dựng lại **chính xác 100%** thư mục `labels/` của kiến trúc gốc (đã kiểm chứng
  6.500/6.500 file khớp **từng byte**, kể cả CRLF).

---

## 1. Ảnh gốc lấy ở đâu

- Kaggle: `pengbo00/home-fire-dataset` (bản v1, ~1,83 GB, 6.500 file `.jpg`).
- **Tải về** (chọn 1 trong 2):

```bash
# cần ~1,83 GB đĩa; --unzip giải nén luôn
kaggle datasets download -d pengbo00/home-fire-dataset --unzip -p ./home-fire-dataset
```

```bash
# không cần cài kaggle CLI (dataset công khai)
curl -sL --fail --retry 3 -o hfd.zip \
  https://www.kaggle.com/api/v1/datasets/download/pengbo00/home-fire-dataset
unzip -q hfd.zip -d home-fire-dataset
```

- Cấu trúc sau khi tải:

```
home-fire-dataset/
├── train/images/   (3.900 jpg)
├── val/images/     (1.300 jpg)
└── test/images/    (1.300 jpg)
```

- `image_path` trong JSON là đường dẫn lúc mount trên Kaggle, dạng:
  `/kaggle/input/datasets/pengbo00/home-fire-dataset/train/images/train_1.jpg`
- **Cách map sang máy local:**

```
<dataset_root>/<split>/images/<filename>
```

Ví dụ: `.../home-fire-dataset/train/images/train_1.jpg`

> Tên file trong JSON và trong bản tải Kaggle khớp **100%** (đã đối chiếu: 3.900/1.300/1.300, không thiếu, không thừa). Nếu lệch tên → bạn đang dùng sai version dataset, hãy tải đúng bản gốc.

---

## 2. Cấu trúc tổng

File là **mảng JSON** gồm 6.500 object. Mỗi object = 1 ảnh.

```json
{
  "image_path": "/kaggle/input/datasets/pengbo00/home-fire-dataset/train/images/train_1.jpg",
  "image_type": "fire",
  "boxes": [
    { "cls_id": 0, "name": "fire", "bbox": [0.607031, 0.655556, 0.05625, 0.083333] }
  ],
  "fire_base": [0.6125, 0.683333],
  "base_source": "sam3",
  "has_fire": 1,
  "p_fire": [0.6125, 0.683333]
}
```

---

## 2b. Nhãn này có nghĩa gì (đọc trước khi convert sang format khác)

### `fire_base` = gốc lửa, không phải tâm đám cháy

`fire_base` là điểm **chân lửa** — nơi ngọn lửa tiếp xúc mặt đất / vật liệu cháy. Đây là điểm người ta
cần **nhắm vào để dập**, không phải tâm hình học của đám cháy. Vì thế nó thường nằm ở **đáy** box, và
có thể nằm **ngoài** box nếu lửa bốc cao hoặc box bị cắt bởi mép ảnh.

Phân biệt với 4 nguồn trong `base_source`:

| `base_source` | Nghĩa | Độ tin cậy |
|---|---|---|
| `manual` | người đánh tay (153 ảnh) | cao nhất — dùng để đối chiếu khi nghi ngờ |
| `sam3` | model SAM3 tự suy (4.212 ảnh) | trung bình |
| `yolo_fallback` | suy từ box khi không có gì khác (144 ảnh) | thấp nhất |
| `null` | ảnh không có lửa | — |

### Một điểm cho cả ảnh, không phải một điểm cho mỗi box

`fire_base` là **thuộc tính của ảnh**, không phải của box. Lý do: lúc chạy thật chỉ cần **một** điểm
trên cả khung hình — điểm để dập, tức đám cháy to nhất / nguy hiểm nhất.

Hệ quả trực tiếp, **đừng "sửa"**:

- Ảnh có N box fire ⇒ N dòng nhãn, **tất cả lặp lại y nguyên** một cặp `fire_base`.
- Trong **263 ảnh nhiều lửa (592 dòng)**, có **380 dòng (64,2 %)** mà `fire_base` nằm **ngoài** box của
  chính dòng đó. **Đúng thiết kế**, không phải nhãn lỗi.
- Nếu bạn convert sang format đòi "mỗi box một keypoint riêng", **đừng bịa điểm thứ hai**. Chọn một
  trong hai: (a) giữ nguyên điểm chung, hoặc (b) chỉ giữ nhãn của box có diện tích lớn nhất và bỏ các
  box còn lại (khớp đúng hành vi lúc chạy).

### `p_fire` không phải nhãn đánh tay

`p_fire` là bản dự đoán cũ, **chỉ để truy vết**. Không có lửa thì `p_fire = [0.0, 0.0]` (không phải
`null`). Đừng dùng làm ground truth — luôn dùng `fire_base`.

---

## 3. Ý nghĩa từng trường

| Trường | Kiểu | Ý nghĩa |
|---|---|---|
| `image_path` | string | Đường dẫn ảnh trên Kaggle. Dùng để lấy `split` và `filename`. |
| `image_type` | string | `fire` \| `smoke_only` \| `background`. Nhãn phân loại mức ảnh. |
| `has_fire` | 0/1 | `1` = ảnh có lửa (có ít nhất 1 box `fire`). `0` = không có lửa. |
| `boxes` | array | Danh sách box. Có thể **rỗng** (135 ảnh `background`). |
| `boxes[].cls_id` | int | `0` = fire (**giữ**), `1` = smoke (**bỏ khi train**). |
| `boxes[].name` | string | `"fire"` hoặc `"smoke"` (trùng nghĩa với `cls_id`). |
| `boxes[].bbox` | float[4] | **`[cx, cy, w, h]` chuẩn hoá 0..1 theo kích thước ảnh** — tâm + kích thước, **KHÔNG phải `[x1, y1, x2, y2]`**. |
| `fire_base` | float[2] \| null | `[x, y]` chuẩn hoá 0..1 — **điểm gốc lửa** (nơi lửa tiếp xúc mặt đất). `null` khi `has_fire = 0`. |
| `p_fire` | float[2] | Với 4.509 ảnh có lửa: **bằng `fire_base` 4.509/4.509**. Với 1.991 ảnh không lửa: `fire_base = null` nhưng `p_fire = [0.0, 0.0]` (không phải null). **Không dùng để train.** |
| `base_source` | string \| null | Nguồn của keypoint: `sam3` (auto), `manual` (người đánh tay), `yolo_fallback` (suy ra từ box), `null` (không có lửa). **Chỉ để truy vết, không đưa vào train.** |

### Thống kê (dùng để verify)

| Chỉ số | Giá trị |
|---|---|
| Tổng record | 6.500 |
| `image_type`: fire / smoke_only / background | 4.509 / 1.856 / 135 |
| `has_fire`: 1 / 0 | 4.509 / 1.991 |
| Tổng box: cls 0 (fire) / cls 1 (smoke) | 4.838 / 3.140 |
| Ảnh có >1 box **(fire + smoke)** | 1.306 |
| **Ảnh có >1 box FIRE** ← chỉ nhóm này liên quan R3 | **263 ảnh / 592 dòng** |
| `base_source`: sam3 / manual / yolo_fallback / null | 4.212 / 153 / 144 / 1.991 |
| Theo split (ảnh fire / tổng) | train 2.763/3.900, val 894/1.300, test 852/1.300 |

Phân bố số box mỗi ảnh — **đừng nhầm hai cột**, cột "fire+smoke" đếm cả box smoke:

| Số box/ảnh | fire + smoke | **chỉ fire** |
|---|---|---|
| 0 | 135 | 1.991 |
| 1 | 5.059 | 4.246 |
| 2 | 1.076 | 225 |
| 3 | 179 | 16 |
| 4 | 30 | 17 |
| 5 | 17 | 4 |
| 6 | 3 | 1 |
| 7 | 1 | 0 |
| **tổng** | **6.500** | **6.500** |

---

## 4. Quy tắc dựng nhãn YOLO pose (BẮT BUỘC)

**R1.** `bbox` đã là `cx cy w h` chuẩn hoá → ghi thẳng, **không chuyển đổi** sang xyxy.

**R2.** Chỉ lấy box có `cls_id == 0`. Bỏ mọi box `cls_id == 1` (smoke).

**R3.** Mỗi box fire = **1 dòng**. Tất cả các dòng của cùng một ảnh dùng **CHUNG một cặp `fire_base`** (lặp lại y nguyên). Không chia, không nội suy, không bỏ.

> **Vì sao dùng chung (đừng "sửa"):** lúc chạy thật chỉ cần **một** điểm cho cả khung hình —
> điểm dùng để dập lửa (đám to nhất). Kiến trúc `kpt_shape [1, 2]` buộc mỗi dòng nhãn phải mang
> một keypoint, nên điểm chung được lặp lại. Trong 263 ảnh nhiều lửa (592 dòng), **380 dòng
> (64,2 %) có keypoint nằm ngoài box của chính nó** — đúng thiết kế, không phải nhãn lỗi.

**R4.** Nếu `has_fire == 0` (hoặc không còn box cls 0 sau R2) → ghi **file rỗng 0 byte**. Đây là mẫu âm hợp lệ.

**R5.** Định dạng dòng: `0 %.6f %.6f %.6f %.6f %.6f %.6f` (space phân cách, 6 chữ số thập phân, kết thúc dòng bằng **`\r\n` = CRLF** — giống bản gốc). YOLO đọc được cả LF và CRLF, nhưng dùng CRLF thì file sinh ra **giống hệt từng byte** bản gốc.

**R6.** **Không** thêm cột visibility. File phải có đúng **7 cột**, không phải 8.

**R7.** Tên file nhãn = tên ảnh đổi đuôi `.jpg` → `.txt`, đặt đúng split:
`labels/<split>/<filename>.txt`

**R8.** Không "sửa" keypoint nằm ngoài box. Chỉ **54%** keypoint nằm trong box — 46% nằm ở mép/ngoài box là **đúng thiết kế** (điểm tiếp đất thường ở đáy hoặc dưới đáy box). Tuyệt đối không clamp vào box.

---

## 5. Kết quả mong đợi (dùng để verify)

```
labels/train/  3.900 file, 2.763 file có nội dung, 1.137 file rỗng
labels/val/    1.300 file,   894 file có nội dung,   406 file rỗng
labels/test/   1.300 file,   852 file có nội dung,   448 file rỗng
---------------------------------------------------------------
Tổng:          6.500 file, 4.509 file có nội dung, 1.991 file rỗng
Tổng số dòng có nội dung: 4.838
```

Nếu 3 con số `6.500 / 4.509 / 4.838` không khớp → sai ở R2, R3 hoặc R4.

---

## 6. `data.yaml` — bản dành cho KIẾN TRÚC GỐC

> Dùng **nguyên văn** khi train đúng kiến trúc gốc (YOLO26n-pose `Pose26`, `kpt_shape [1,2]`, 1 class).
> Nếu train kiến trúc khác: giữ `train`/`val`/`test`/`path`/`names`, còn `kpt_shape` và `flip_idx`
> phải đặt lại cho khớp số cột bạn chọn — xem **mục 11**.

```yaml
path: <đường_dẫn_tuyệt_đối_tới_thư_mục_chứa_images_và_labels>
train: images/train
val: images/val
test: images/test
kpt_shape: [1, 2]
flip_idx: [0]
names:
  0: fire
```

> **`flip_idx: [0]`, KHÔNG phải `[]`.** Ultralytics (`data/augment.py`, hàm build transforms):
>
> ```python
> flip_idx = dataset.data.get("flip_idx", [])
> if len(flip_idx) == 0 and (hyp.fliplr > 0.0 or hyp.flipud > 0.0):
>     hyp.fliplr = hyp.flipud = 0.0          # ← TẮT lật, không phải "cho phép"
>     LOGGER.warning("No 'flip_idx' array defined ... disabling 'fliplr' and 'flipud'")
> ```
>
> `[]` làm **tắt** `fliplr` (và in WARNING đó mỗi lần train). `[0]` = ánh xạ đồng nhất cho
> 1 keypoint, đúng bằng `kpt_shape[0]`, nên lật ngang chạy được bình thường.
>
> ⚠️ Đổi sang `[0]` sẽ **làm đường cong train khác đi** — chỉ đổi khi bắt đầu một lần train mới,
> đừng đổi giữa chừng rồi so với kết quả cũ.

---

## 6b. Đọc `mAP(P)` cho đúng (rất dễ hiểu sai)

Vì `kpt_shape = [1, 2]` khác `[17, 3]`, ultralytics **không** dùng `OKS_SIGMA` của COCO:

```python
is_pose = self.kpt_shape == [17, 3]                       # False
self.sigma = OKS_SIGMA if is_pose else np.ones(nkpt) / nkpt   # -> [1.0]
```

Công thức `OKS = exp(-d / (4·sigma²·area·2))` với `area = w·h·0.53`. Với box trung vị 45×92 px:

| Sai số pixel | OKS |
|---|---|
| 30 px | 0.95 |
| 110 px | 0.50 |

⇒ **`mAP50(P)` gần như luôn ≈ 1,0 và KHÔNG phải thước đo pixel.** Muốn biết model đặt điểm có
chuẩn không thì đo trực tiếp sai số Euclid (px) giữa keypoint dự đoán và `fire_base`, đừng đọc mAP.

`best.pt` được chọn theo `fitness = mAP50-95(P) + mAP50-95(B)` (trọng số bằng nhau, **không** dùng
mAP50). Vì P thường ≫ B, fitness bị P chi phối ~75–80 %.

---

## 7. Code tham chiếu (Python, không phụ thuộc thư viện ngoài)

```python
import json, os

ROOT = r"<dataset_root>"          # thư mục chứa dataset_labels.json
JSON = os.path.join(ROOT, "dataset_labels.json")
OUT = os.path.join(ROOT, "labels")

data = json.load(open(JSON, encoding="utf-8"))
assert len(data) == 6500, len(data)

n_files = n_nonempty = n_lines = 0

for rec in data:
    parts = rec["image_path"].split("/")
    split, filename = parts[-3], parts[-1]          # train | val | test , train_1.jpg
    stem = filename.rsplit(".", 1)[0]

    lines = []
    if rec["has_fire"] == 1 and rec["fire_base"] is not None:
        kx, ky = rec["fire_base"]
        for b in rec["boxes"]:
            if b["cls_id"] != 0:                     # R2: bỏ smoke
                continue
            cx, cy, w, h = b["bbox"]                 # R1: đã là cxcywh chuẩn hoá
            lines.append("0 %.6f %.6f %.6f %.6f %.6f %.6f" % (cx, cy, w, h, kx, ky))  # R3, R5

    out_dir = os.path.join(OUT, split)
    os.makedirs(out_dir, exist_ok=True)
    # newline="\r\n" => Python đổi "\n" thành CRLF, khớp byte với bản gốc trên Windows.
    # Trên Linux vẫn dùng "\r\n" nếu cần giống hệt; đổi thành "\n" nếu chỉ cần nội dung đúng.
    with open(os.path.join(out_dir, stem + ".txt"), "w", encoding="utf-8", newline="\r\n") as f:
        if lines:
            f.write("\n".join(lines) + "\n")         # R4: không có dòng -> file rỗng

    n_files += 1
    n_nonempty += bool(lines)
    n_lines += len(lines)

print(n_files, n_nonempty, n_lines)
assert (n_files, n_nonempty, n_lines) == (6500, 4509, 4838)
print("OK")
```

Script này **không cần đọc ảnh** — chỉ cần JSON là dựng được nhãn. Ảnh chỉ cần khi train hoặc khi muốn kiểm tra bằng mắt.

Nếu muốn chắc chắn khớp byte với bản gốc, so MD5 từng file sau khi chạy (trên Windows):

```python
import hashlib, os
A, B = r"<thư_mục_vừa_sinh>", r"<thư_mục_labels_gốc>"
bad = 0
for s in ("train", "val", "test"):
    for fn in os.listdir(os.path.join(A, s)):
        ha = hashlib.md5(open(os.path.join(A, s, fn), "rb").read()).hexdigest()
        hb = hashlib.md5(open(os.path.join(B, s, fn), "rb").read()).hexdigest()
        bad += ha != hb
print("khac:", bad)   # phai ra 0
```

---

## 8. Kiểm tra bằng mắt (tuỳ chọn nhưng nên làm)

Vẽ thử 5–10 ảnh, ưu tiên các ảnh `base_source == "manual"` (keypoint do người đánh, đáng tin nhất):

```
train/train_1021.jpg   train/train_1081.jpg   train/train_121.jpg
train/train_1467.jpg   train/train_1481.jpg   train/train_1486.jpg
```

Cách vẽ: box = `(cx-w/2, cy-h/2)` đến `(cx+w/2, cy+h/2)` nhân với `(W, H)` ảnh; keypoint = `(kx*W, ky*H)`. Keypoint **không bắt buộc** nằm trong box.

---

## 9. Các lỗi hiểu sai thường gặp

| Hiểu sai | Thực tế |
|---|---|
| `bbox` là `xyxy` | Là `cx cy w h` chuẩn hoá |
| Mỗi box có keypoint riêng | Cả ảnh dùng chung 1 `fire_base`, lặp lại cho mỗi dòng |
| `fire_base` và `p_fire` khác nhau | Với ảnh có lửa: giống nhau; `fire_base` là chuẩn |
| File `.txt` rỗng là nhãn lỗi | Là mẫu âm (`smoke_only` / `background`), phải giữ |
| Phải thêm cột visibility | Không; đúng 7 cột |
| Keypoint ngoài box là nhãn sai | Đúng thiết kế (điểm tiếp đất) |
| Giữ box smoke với `cls_id=1` | Model 1 class; phải bỏ |
| Ảnh `fire` luôn có 1 box | Có thể **1–6** box fire |
| 1.306 ảnh có >1 box ⇒ phải xử lý nhiều keypoint | 1.306 là đếm **cả box smoke**; chỉ **263** ảnh có >1 box fire |
| `flip_idx: []` là bật lật ngang | Là **tắt** lật; dùng `[0]` |
| mAP50(P) cao ⇒ đặt điểm chính xác | `sigma=[1.0]` làm OKS rất lỏng; phải đo sai số px (mục 6b) |
| Nhãn này chỉ dùng cho kiến trúc P2-Micro | Sai. Nhãn độc lập kiến trúc; chỉ **format đích** trong mục 4–7 là của kiến trúc gốc (mục 11) |
| Model 2 class vẫn phải bỏ box smoke | Sai. Bỏ smoke **chỉ vì** kiến trúc gốc 1 class (mục 11.3) |
| 1.991 file rỗng ⇒ mất dữ liệu | Không. 1.856 trong đó là `smoke_only`, dữ liệu vẫn còn nếu model ≥ 2 class |

---

## 10. Version & tái lập

- SHA256 `dataset_labels.json`: `71697228ECC5B613E812DB92CC7D3CF0D220326C5CF1F660F1C2C5DB37727E1A` (3.270.869 B). Lệch ⇒ file đã bị sửa, dừng lại.
- `dataset_labels.json` đi kèm file này là **bản chốt**. Nếu tải lại dataset ảnh từ Kaggle, phải dùng đúng bản `pengbo00/home-fire-dataset` **v1** — tên file phải khớp danh sách trong JSON (3.900/1.300/1.300).
- Nếu tác giả Kaggle cập nhật dataset (v2+), **không** trộn ảnh mới với JSON cũ. Kiểm tra bằng script mục 7: nếu `assert` đổ hoặc tên file lệch → dừng lại.
- Nếu sau này có người đánh lại keypoint: giữ **file JSON mới riêng**, đừng sửa đè, và ghi `base_source = "manual"` cho các record đã sửa để còn truy vết.

### Môi trường

```
python   3.10 – 3.13
ultralytics >= 8.4.174      # bắt buộc: module Pose26 chỉ có từ dòng 8.4.x
torch    >= 2.1
```

> `Pose26` (head dùng trong kiến trúc) là module **có sẵn** của ultralytics — không cần copy code
> riêng. Nhưng nếu cài ultralytics cũ hơn, `YOLO('best.pt')` sẽ chết với
> `AttributeError: Can't get attribute 'Pose26'`.

---

## 11. Train kiến trúc KHÁC với file nhãn này

Mục này trả lời: "tôi có `dataset_labels.json`, tôi muốn train model của tôi (khác kiến trúc gốc) —
phải đổi gì?"

### 11.1 Cái gì cố định, cái gì phải đổi

| Thành phần | Phụ thuộc kiến trúc? | Ghi chú |
|---|---|---|
| `boxes[].bbox` → `cx cy w h` | **không** | đúng format YOLO detection sẵn, ghi thẳng |
| `fire_base` → `x y` | **không** | chuẩn hoá 0..1 theo ảnh |
| Mỗi ảnh **1** điểm gốc lửa | **không** | bản chất dữ liệu (mục 2b) |
| Số cột mỗi dòng `.txt` | **có** | 7 cột = `[1,2]`; 8 cột = `[1,3]` |
| `kpt_shape` trong `data.yaml` | **có** | phải khớp số keypoint + số chiều |
| Có/không cột visibility | **có** | `[.,3]` ⇒ thêm cột thứ 3 = `2` (visible) |
| Bỏ hay giữ box smoke | **có** | kiến trúc gốc bỏ vì 1 class |
| Điểm chung vs riêng mỗi box | **có** | kiến trúc mới cần riêng ⇒ xem 11.4 |

### 11.2 Ba biến thể format

Từ cùng một record JSON, chọn đúng biến thể cho kiến trúc của bạn:

| Kiến trúc | `kpt_shape` | Cột `.txt` | Ví dụ 1 dòng |
|---|---|---|---|
| YOLO-pose, 1 kpt không visibility (**gốc**) | `[1, 2]` | 7 | `0 0.607031 0.655556 0.056250 0.083333 0.612500 0.683333` |
| YOLO-pose, 1 kpt có visibility | `[1, 3]` | 8 | `0 0.607031 0.655556 0.056250 0.083333 0.612500 0.683333 2` |
| Detection thuần (bỏ keypoint) | — | 5 | `0 0.607031 0.655556 0.056250 0.083333` |

Trong code mục 7 có đúng **2 chỗ** cần sửa:

| Muốn | Sửa gì |
|---|---|
| 8 cột (thêm visibility) | `lines.append("0 %.6f %.6f %.6f %.6f %.6f %.6f 2" % (...))` |
| 5 cột (bỏ keypoint) | `lines.append("0 %.6f %.6f %.6f %.6f" % (cx, cy, w, h))` |
| 2 class (giữ smoke) | bỏ dòng `if b["cls_id"] != 0: continue`, đổi `"0 %.6f ..."` thành `"%d %.6f ..." % (b["cls_id"], ...)` |
| chỉ box lớn nhất (11.4b) | trước vòng lặp `for b in ...`, lọc `boxes = [max(fire_boxes, key=lambda b: b["bbox"][2] * b["bbox"][3])]` |

Với mọi biến thể, `assert (n_files, n_nonempty, n_lines) == (6500, 4509, 4838)` ở cuối code **phải
đổi theo** — xem bảng số ở 11.5.

Riêng biến thể "chỉ box lớn nhất", thay cả vòng lặp `for b in rec["boxes"]` bằng:

```python
fire = [b for b in rec["boxes"] if b["cls_id"] == 0]
if rec["has_fire"] == 1 and rec["fire_base"] is not None and fire:
    kx, ky = rec["fire_base"]
    b = max(fire, key=lambda b: b["bbox"][2] * b["bbox"][3])   # w*h lớn nhất
    cx, cy, w, h = b["bbox"]
    lines.append("0 %.6f %.6f %.6f %.6f %.6f %.6f" % (cx, cy, w, h, kx, ky))
```

> **Không dùng `kpt_shape: [17, 3]`** (COCO). Nó đòi 17 điểm thật; bịa thêm 16 điểm rác sẽ dạy model
> học nhiễu. Nếu kiến trúc mới bắt buộc 17 kpt thì nên đổi kiến trúc, không đổi nhãn.

### 11.3 Model 2 class (fire + smoke) — đọc kỹ trước khi giữ box smoke

Kiến trúc gốc bỏ `cls_id = 1` **chỉ vì nó có 1 class**. Nhưng giữ lại không đơn giản như "bỏ 1 dòng
`continue`", vì **YOLO-pose bắt mỗi dòng phải có keypoint**, mà 1.856 ảnh `smoke_only` **không có**
`fire_base`:

| Nhóm box smoke | Số box | Có `fire_base`? |
|---|---|---|
| nằm trong ảnh **có** lửa | 1.129 | có — dùng chung điểm của ảnh |
| nằm trong 1.856 ảnh `smoke_only` | 2.011 | **không** (`fire_base = null`) |
| tổng | 3.140 | |

Ba cách xử lý, chọn theo kiến trúc:

| Cách | `kpt_shape` | Dòng / file có nội dung / file rỗng |
|---|---|---|
| (a) Bỏ hết smoke — **bản gốc** | `[1,2]` | 4.838 / 4.509 / 1.991 |
| (b) Giữ smoke **chỉ ở ảnh có lửa** | `[1,2]` | 5.967 / 4.509 / 1.991 |
| (c) Giữ **hết** smoke (ảnh không lửa dùng visibility=0) | `[1,3]` | 7.978 / 6.365 / 135 |
| (d) Detection thuần, không keypoint | — | 7.978 / 6.365 / 135 |

- Cách (b): thêm `if b["cls_id"] == 1` vào nhánh xử lý — nhưng vẫn nằm trong khối
  `if rec["has_fire"] == 1`, nên 2.011 box smoke ở ảnh `smoke_only` bị loại **một cách tự nhiên**.
- Cách (c): phải đổi `kpt_shape` sang `[1,3]` và với ảnh không lửa ghi `visibility = 0`, toạ độ đặt
  đâu cũng được (thường dùng tâm box). **Không** bịa `fire_base` giả với visibility = 2.
- Cách (d): bỏ hẳn 2 cột keypoint, box smoke giữ nguyên `cls_id = 1`.

⚠️ 1.991 file rỗng ở cách (a)/(b) **không phải** mất dữ liệu: 1.856 trong đó là ảnh `smoke_only`,
135 là `background`. Nhưng nếu bạn chọn (c)/(d) thì 1.856 ảnh đó **phải có nhãn**, làm rỗng là mất
2.011 box smoke thật.

### 11.4 Nếu kiến trúc mới bắt buộc "mỗi box 1 keypoint riêng"

Không có điểm thứ hai trong dữ liệu — **đừng nội suy, đừng chia**. Chọn một:

- **(a) Giữ điểm chung** (khuyến nghị): mỗi dòng vẫn mang cùng `fire_base`. Model sẽ học "điểm này
  thuộc về ảnh", đúng hành vi lúc chạy.
- **(b) Chỉ giữ box lớn nhất**: với mỗi ảnh, bỏ hết box fire trừ box có `w*h` lớn nhất. Số dòng giảm
  từ 4.838 xuống **4.509** (= số ảnh có lửa). Khớp đúng cái lúc chạy cần: một điểm cho đám to nhất.

Cả hai đều đúng — chọn theo kiến trúc, **đừng trộn**.

### 11.5 Kiểm tra sau khi convert

Ba con số bất biến của JSON (không phụ thuộc format bạn chọn):

```python
import json
d = json.load(open("dataset_labels.json", encoding="utf-8"))
assert len(d) == 6500                                    # số ảnh
assert sum(r["has_fire"] for r in d) == 4509             # số ảnh có lửa
assert sum(1 for r in d for b in r["boxes"] if b["cls_id"] == 0) == 4838   # số box fire
```

Kiểm tra trên **file `.txt` đã sinh**:

| Biến thể | Dòng / file có nội dung / file rỗng |
|---|---|
| 7 cột, bỏ smoke (gốc) | 4.838 / 4.509 / 1.991 |
| 8 cột (`[1,3]`), bỏ smoke | 4.838 / 4.509 / 1.991 |
| 7 cột, chỉ box lớn nhất (11.4b) | 4.509 / 4.509 / 1.991 |
| 2 class, giữ smoke ở ảnh có lửa (11.3b) | 5.967 / 4.509 / 1.991 |
| 2 class, giữ hết smoke (11.3c/d) | 7.978 / 6.365 / 135 |

> Hai dòng cuối chỉ đúng khi xử lý smoke **đúng cách** đã mô tả ở 11.3. Nếu ra 5.967 mà bạn định
> làm cách (c) ⇒ đang bỏ mất 2.011 box smoke trong ảnh `smoke_only`.

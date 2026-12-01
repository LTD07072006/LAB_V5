# Fire Guard — thiết kế và giới hạn

> `tools/fire_guard.py` · tích hợp trong `pipeline.py` qua `--fire-guard`

## Vấn đề gốc (3 lỗi của bản đầu)

1. **"Màu ấm" ≠ lửa.** Thảm đỏ / gỗ vàng cũng màu ấm → `test_418`, `test_888` được chấp nhận.
2. **Chỉ tìm lửa trong box.** Nếu YOLO đặt box xuống thảm (y=865→928) thì không bao giờ thấy
   ngọn nến ở y=730. Module khi đó vô dụng đúng ở ca cần nó nhất.
3. **Chưa nối vào pipeline.** Chỉ là file rời, không ai gọi.

## Cách sửa

### (1) Pixel lửa = màu ấm **+ sáng + tương phản cục bộ + bão hoà**

```
warm      : R > 170, R > B+45, G > B+10
lum       : > 90
contrast  : sáng hơn nền quanh nó > 12   (box blur 9 ô ở 1/4 độ phân giải)
sat       : > 0.30
```

Số đo thực tế trên ảnh 1280px:

| Vùng | fire frac | lum | sat |
|---|---|---|---|
| Thảm (đoán sai) | 0.015–0.022 | 191–199 | **0.17** |
| Đống lửa trại | 0.223 | 96 | **0.40** |
| Nến nhỏ | 0.241 | 137 | **0.47** |

`sat` là thứ tách được thảm khỏi lửa; `warm` một mình thì không.

### (2) Quyết định theo 4 mức, **không** reject bằng ngưỡng thấp

| # | Điều kiện | Hành động | confidence |
|---|---|---|---|
| 1 | patch tại keypoint là lửa ≥ 10% | `ok` | 1.0 |
| 2 | lửa trong box ≥ 10% | `snap` về điểm thấp nhất của đốm lửa | 0.9 |
| 3 | keypoint là vùng trắng sáng **và** box không có lửa | `reject` | 0.0 |
| 4 | còn lại | `ok_low_conf` (giữ, gắn cờ) | 0.4 |

**Vì sao không reject ở mức 4:** đo trên 71 detection đúng, **11 ca có tỉ lệ lửa trong box < 2%
(9 ca = 0)** — lửa nhỏ/xa/ngược sáng. Ngưỡng thấp sẽ giết đúng 11 ca đó, trong khi thảm cũng
chỉ 1.5–2.2%. Hai phân bố **chồng lấn**, không có ngưỡng nào tách sạch.

## Kết quả đo (95 ảnh có dự đoán, box gold)

```
ok           48
snap         18
ok_low_conf  20
reject        9
giữ 86/95 · loại oan 5 · loại đúng 4
MAE trên ca giữ lại: 28.02px  (trước guard 36.39px)
```

Hành vi trên các ca đã kiểm tra bằng mắt:

| Ảnh | Trước | Sau |
|---|---|---|
| `test_896` (bóng đèn) | nhận | **reject** |
| `test_533` (thảm) | nhận | **reject** |
| `test_418`, `test_888` (thảm) | nhận | `ok_low_conf` — không chứng minh được là không phải lửa |
| `test_1093` (đống lửa) | nhận | `ok` |
| `test_708` (nến) | nhận | `ok` |

## Giới hạn — đọc kỹ

1. **Không giải quyết được thảm đỏ.** Nó chỉ gắn cờ `ok_low_conf`. Muốn chặn thật phải
   **train với hard-negative** (`--neg-repeat`), không phải bằng rule màu.
2. **Đã tune trên chính 95 ảnh này** → con số 86/95 là lạc quan. Cần tập test khác để kiểm chứng.
3. **Loại oan 5 ca** (5%) — chấp nhận được với vai trò veto an toàn, không dùng làm bộ lọc chính.
4. Test dùng **box gold**, không phải box YOLO thật. Trong thực tế box của model có thể tệ hơn.

## Dùng

```bash
python models/Depth3D_Localizer/pipeline.py --image fire.jpg --depth none --fire-guard
```

Trong code:

```python
from fire_guard import guard_keypoint
res = guard_keypoint(pil_image, bbox, kpt)
if not res.ok:
    continue          # không phun
kpt = res.kpt         # đã snap nếu cần
if res.confidence < 0.5:
    # cảnh báo / cần người xác nhận
```

---

## 7. Tích hợp pipeline + ngưỡng confidence (2026-11-04)

`pipeline.py` có `--fire-guard` và `--guard-min-conf` (mặc định **0.5**).

| action | confidence | pipeline |
|---|---|---|
| `ok` | 1.0 | chốt 3D |
| `snap` | 0.9 | chốt 3D (dùng điểm đã snap) |
| `ok_ir` | 0.5 | chốt 3D (ảnh hồng ngoại, không kiểm tra màu được) |
| `ok_low_conf` | 0.4 | **loại** (mặc định) |
| `reject` | 0.0 | loại |

### Đo giá phải trả (trên 84 detection của model v3)

| ngưỡng | giữ | loại oan (≤25px) | loại đúng (>25px) | MAE |
|---|---|---|---|---|
| 0.0 | 84 | 0 | 0 | 51.33 px |
| **0.5** | **61** | **13** | **10** | **38.17 px** |
| 0.9 | 61 | 13 | 10 | 38.17 px |

**Đọc kỹ:** ngưỡng 0.5 loại 13 ca **đúng** để loại 10 ca **sai** — gần 1:1.
`ok_low_conf` **không có nghĩa là "sai"**, nó có nghĩa là "không xác nhận được màu"
(cảnh tối, lửa nhỏ, ngược sáng).

### Đã thử tìm tiêu chí tốt hơn — không được

Độ sáng tại điểm dự đoán: ca tốt trung bình **152** (69–222), ca xấu **143** (74–196) —
chồng lấn hoàn toàn. Lọc thêm `lum > 170` giết 7 ca tốt mà chỉ bắt 3 ca xấu.

### Khuyến nghị

- **Mặc định 0.5** khi ưu tiên không phun nhầm.
- **0.4** khi ưu tiên không bỏ sót (chỉ chặn `reject`, giữ `ok_low_conf`) — dùng cho ban đêm
  hoặc cảnh tối, nơi guard không xác nhận được màu.
- Ngưỡng **không thay thế** được việc train với hard-negative.

---

## 8. Chính sách 3 tầng (thay cho hard reject) — 2026-11-04

Guard **không còn là bộ lọc tiêu diệt mẫu**. Nó phân tầng hành động.

| guard | confidence | `status` | Hành vi |
|---|---|---|---|
| `ok` / `snap` | 1.0 / 0.9 | `spray` | phun ngay |
| `ok_low_conf` / `ok_ir` | 0.4 / 0.5 | `tracking` | **giữ detection**, theo dõi 3–5 frame |
| `reject` | 0.0 | `dropped` | loại |

### Temporal tracking (tầng giữa)

Mỗi detection `tracking` được gắn vào một track theo khoảng cách tâm box (≤120 px).
Mỗi frame đo **số pixel lửa trong box**, tính hệ số biến thiên `std/mean`:

| Chuỗi 5 frame | flicker | Kết quả |
|---|---|---|
| `[100,140,90,160,110]` lửa nhấp nháy | 0.217 | **nâng lên spray** |
| `[200,202,199,201,200]` thảm đỏ đứng im | 0.005 | giữ tracking |
| `[120,125,118,130,122]` lửa yếu | 0.034 | **nâng lên spray** (ngưỡng 0.02) |
| `[0,0,0,0,0]` không có pixel lửa | 0.000 | giữ tracking |

Tham số: `--track-frames 3`, `--track-flicker 0.02`.

**Điểm yếu đã biết:** đèn bật/tắt (`[50,50,50,300,300]` → flicker 0.816) cũng bị nâng lên spray.
Chưa phân biệt được với lửa bằng tín hiệu thời gian đơn thuần.

### Hard-negative mining (`tools/make_hard_negative_crops.py`)

Cắt vùng gây nhầm (thảm đỏ, đèn trần) thành ảnh nền:

```bash
python tools/make_hard_negative_crops.py          # -> datasets/extra_negatives/
python train_flamefoot_final.py --extra-neg datasets/extra_negatives
```

Ba chốt an toàn trong tool:

1. Cắt quanh **điểm model dự đoán sai**, không phải quanh keypoint nhãn (đó là lửa thật).
2. Nếu crop chứa >0.2% pixel lửa → **trượt cửa sổ ra xa** ngọn lửa, thử tối đa 6 lần.
3. Không tìm được vùng sạch → **bỏ qua**, không đưa ảnh có lửa vào làm nền.

Hiện có 4 crop sạch: `test_418`, `test_888` (thảm đỏ), `test_99`, `test_1028` (đèn trần).

### Báo cáo benchmark minh bạch

`--guard-mode {off,flag,filter}`:

- `filter` — hành vi triển khai (loại)
- `flag` — **giữ hết**, chỉ đánh dấu rủi ro → dùng khi báo cáo

Output luôn in song song:

```
Recall (full)       : 89.2%  (83/93)
Risk flag (guard)   : 22 anh -> con 61 anh sach
Clean MAE / PCK@25  : 12.4 px / 92.1%
```

Guard là **cờ cảnh báo rủi ro**, không phải bộ lọc tiêu diệt mẫu.


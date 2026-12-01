# Quy ước gán "gốc lửa" (fire base)

> Chốt ngày 2026-11-04. Mọi nhãn mới và mọi lần gán lại phải theo file này.

## 1. Định nghĩa

**Gốc lửa = điểm tiếp xúc thấp nhất giữa ngọn lửa nhìn thấy được và bề mặt nó đang cháy**
(mặt bàn, mặt đất, tay ghế, đống củi…), chiếu theo phương thẳng đứng.

Không phải:
- tâm hình học của box
- đáy box (đáy box là hình chữ nhật bao, không phải bề mặt cháy)
- điểm sáng nhất của ngọn lửa

## 2. Quy tắc cho từng trường hợp

| Trường hợp | Cách gán |
|---|---|
| Lửa nhỏ, một đám | Điểm thấp nhất của ngọn lửa, nơi nó chạm vật đang cháy |
| Lửa lớn trùm nhiều vật | Điểm thấp nhất của **blob lửa lớn nhất**, không phải đáy box |
| Nhiều đám lửa rời nhau | Gán cho **đám lớn nhất** (khớp primary-box); ghi lại nếu 2 đám tương đương |
| Lửa bị che một phần | Gán theo phần nhìn thấy được, không suy đoán phần bị che |
| Chỉ có khói / tro, không có ngọn lửa | **Không gán** — đánh dấu `excluded` |
| Nến trên bàn, phía dưới là sàn | Gán tại **đế nến trên mặt bàn**, KHÔNG xuống sàn |
| Đèn / dây đèn / mặt trời | **Không gán** — không phải lửa |

## 3. Sai số chấp nhận

- Trong cùng một ảnh, hai người gán độc lập lệch nhau **≤ 25 px** (ảnh 1280 px) là đạt.
- Lệch > 80 px phải có ghi chú lý do.

## 4. Vì sao phải chốt

Trước khi chốt, cùng một ảnh có thể được gán 3 kiểu: đáy box, tâm ngọn lửa, hoặc điểm chạm
mặt bàn. Chênh nhau tới 100–200 px. Model học theo một kiểu sẽ bị chấm điểm theo kiểu khác
→ kết luận "model tệ hơn" là giả.

## 5. Công cụ hỗ trợ

```bash
# Kiểm tra nhãn có nằm trên vùng màu lửa không (bắt lỗi kiểu test_1093)
python tools/qa_labels.py --gold output/gold_100_fixed.json

# So nhãn với quy ước "điểm thấp nhất của blob lửa" -> xuất danh sách cần duyệt
python tools/rekeypoint.py --gold output/gold_100_fixed.json
```

**Cảnh báo:** `rekeypoint` dùng màu để tìm lửa nên **sai ở cảnh có vật màu ấm** (thảm đỏ,
gỗ vàng). Nó chỉ là *tham chiếu*, không phải chân lý. Danh sách cần duyệt hiện có 13 ảnh
trong `output/keypoint_review.json` — trong đó `test_418`, `test_888` bị rule kéo xuống thảm
đỏ, tức rule sai chứ không phải nhãn sai.

## 6. Việc còn phải làm

- [ ] Duyệt 13 ảnh trong `output/keypoint_review.json`
- [ ] Duyệt 16 ảnh trong `output/qa_gold100.csv` (verdict ≠ ok)
- [ ] Áp quy ước này khi gán lại toàn bộ train (hiện 66% nhãn do SAM3 sinh)

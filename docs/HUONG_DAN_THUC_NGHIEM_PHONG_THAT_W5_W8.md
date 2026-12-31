# Hướng dẫn Chi tiết Thực nghiệm Phòng thật (W5 → W8) — FireGrounder-4L

**Mục tiêu:** Kiểm chứng độ chính xác hình học 3D của phép hiệu chuẩn camera và phép chiếu tia–mặt phẳng (*ray–plane intersection*) ngoài đời thực bằng tọa độ đo thước độc lập, xuất tự động **Bảng phụ**, **JSON kiểm chứng**, **file nội tại tự khôi phục** và **ảnh đối chiếu dấu mốc** phục vụ báo cáo / bài báo khoa học.

---

## Chọn Nhanh Quy trình Thực hiện

| Chế độ | Dụng cụ cần mang | Thời gian | Khi nào nên chọn |
|---|---|---:|---|
| **Chế độ Nhanh (`--fast-tile-calib`) — KHUYẾN NGHỊ CHÍNH** | **0 bàn cờ, 0 dây dọi** — chỉ cần điện thoại/camera + thước dây (hoặc thước laser) + băng dính màu + **sàn gạch vuông** | **10–15 phút** (1 người làm gọn) | Mặc định cho hầu hết buổi đo phòng thật (phòng học, hành lang, lab có gạch nền). Tự khôi phục tiêu cự `f`, méo kính `k1` và toàn bộ vị trí/góc quay 6-DOF của camera từ **6 góc gạch sàn**! |
| **Chế độ Cổ điển (25 ảnh bàn cờ + dây dọi)** | Thêm bàn cờ `9×6` dán phẳng + dây dọi | **60–90 phút** (2 người) | Tùy chọn đối chiếu chuẩn vàng (*gold-standard cross-check*) nếu cần tách riêng mô hình méo đầy đủ 5 tham số `[k1, k2, p1, p2, k3]` hoặc so trực tiếp **2 dấu sàn vs 4 dấu PnP**. |

> **Phạm vi khoa học cần nhớ:** Buổi đo W5–W8 dùng **dấu mốc băng dính** (không cần đốt lửa thật trong phòng) để kiểm chứng **độ chính xác hình học 3D ngoài đời thực**. Không trộn lẫn kết luận *"định vị dấu mốc đã biết $z_{\text{đo}}$"* với *"tự phát hiện lửa thật ngoài trời"*.

---

## 0. Tổng quan Lộ trình W5 → W8 (Theo Chế độ Nhanh — Khuyến nghị)

| Mã | Giai đoạn | Việc cần làm (Chế độ Nhanh) | Đầu ra bắt buộc |
|---|---|---|---|
| **W5 + W6** | Dựng phòng & chụp **1 ảnh duy nhất** | Cố định camera cao `1,6–2,8 m`, đo bước gạch $L_{\text{gạch}}$, chọn **6 góc gạch sàn (`C1–C6`)** + dán **6 dấu kiểm thử (`T1–T3` sàn, `T4–T6` bàn/kệ)**, đo `T4–T6` bằng **2 cạnh thước xiên + chiều cao $z_{\text{đo}}$** (0 dây dọi), chụp `room_scene.jpg` | `room_scene.jpg` + Phiếu ghi số đo (10 dòng) |
| **W7** | Tự hiệu chuẩn & kiểm chứng 3D | Chạy `tools/verify_real_room_markers.py --interactive --fast-tile-calib --tile-size-m <L>` → tự giải `(f, k1)` + tư thế 6-DOF `C_w, R` + đối chiếu chiếu mặt đỡ $z_{\text{đo}}$ vs chiếu sàn `Z=0` | `intrinsics_self_calib.json`, `real_room_verification.json`, `real_room_supplementary_table.md`, `real_room_markers_overlay.png` |
| **W8** | Tổng hợp báo cáo / bài báo | Ghép Bảng chính (`paper_streamlined_4l.json`) + Bảng phụ phòng thật + ảnh minh họa | Mục Thực nghiệm hoàn chỉnh |

---

## 1. Dụng cụ Cần Chuẩn bị (Gọn nhẹ cho Chế độ Nhanh)

### 1.1. Bắt buộc (chỉ 4 món)
- [ ] **01 Camera cố định:** Điện thoại thông minh (khóa ống kính chính `1.0x`, tắt zoom, tắt Auto-Macro, tắt EIS) **hoặc** webcam USB / camera CCTV rời.
- [ ] **01 Laptop** cài sẵn repo `FireGrounder-V3` (`D:\LAB\.venv\Scripts\python.exe`) + dây cáp copy ảnh gốc (hoặc gửi File gốc không nén).
- [ ] **01 Thước dây (5 m)** (hoặc thước laser) để đo bước gạch $L_{\text{gạch}}$, chiều cao $z_{\text{đo}}$ và 2 khoảng cách xiên cho `T4–T6`.
- [ ] **Băng dính màu tương phản** (đỏ, xanh dương, đen trên gạch sáng) + **bút lông đen** vẽ dấu **`+`** làm tâm bấm chuột.

### 1.2. Cách Cố định Camera ở độ cao `1,60–2,80 m` (không cần tripod 2 m)
Thuật toán **không yêu cầu cố định đúng `2,00 m`** và trong Chế độ Nhanh bạn **không cần đo vị trí $C_w$ của camera** (PnP 6 góc gạch sẽ tự giải chính xác tới vài cm!). Chỉ cần camera đứng **tuyệt đối vững** ở độ cao `1,60–2,80 m`, góc chúc xuống `15°–35°`:
1. Đặt chân máy thấp (`1,0–1,3 m`) lên trên bàn hoặc tủ (`0,75–1,0 m`).
2. Đặt điện thoại lên nóc tủ hồ sơ / giá sách cao `1,7–2,2 m`, kê 1 cuốn sách mỏng dưới đít máy tạo góc chúc xuống `20°–30°`, cố định bằng băng dính giấy.
3. Kẹp giá đỡ cổ ngỗng vào khung cửa sổ, thanh rèm, giá sách cao hoặc bảng trắng.
4. Dán ốp lưng cũ lên tường bằng băng dính 2 mặt chịu lực rồi gắn điện thoại vào ốp.

### 1.3. Vật tạo độ cao cho 3 dấu kiểm thử trên cao (`T4, T5, T6`)
Tận dụng sẵn trong phòng: **01 ghế/đôn hoặc chồng hộp** (`~0,45–0,60 m`), **01 bàn học/làm việc** (`~0,70–0,78 m`), **01 kệ/tủ cao** (`~1,00–1,40 m`). Chọn 3 độ cao **khác nhau rõ rệt** để phép đối chứng với chiếu sàn `Z=0` thuyết phục nhất.

---

## 2. Chế độ Nhanh (Khuyến nghị): 0 Bàn cờ, 0 Dây dọi, 6 Góc gạch sàn (~10–15 phút)

### Bước 2.1. Chọn Hệ tọa độ Gạch sàn $(X_w, Y_w, Z_w)$ (Quy tắc bàn tay phải)
1. Đo tổng chiều dài **5 viên gạch liền nhau** dọc theo ron rồi chia 5 để lấy **bước gạch thật** $L_{\text{gạch}}$ (tính cả khe ron — ví dụ `3,010 m / 5 = 0,602 m` thay vì đoán tròn `0,600 m`!).
2. Chọn **1 giao điểm ron gạch** gần chân tường phía dưới camera làm **gốc $O = (0, 0, 0)$**:
   - **Trục $+X_w$ (chỉ số `ix`):** chạy dọc đường ron hướng **sang PHẢI** (nhìn từ camera vào phòng).
   - **Trục $+Y_w$ (chỉ số `iy`):** chạy dọc đường ron hướng **SÂU VÀO TRONG PHÒNG** (rời xa camera).
   - **Trục $+Z_w$:** hướng **THẲNG ĐỨNG LÊN TRÊN** (mặt sàn là $Z_w = 0$).

```text
         (Nhìn từ trên xuống — Lưới gạch lát nền Z_w = 0, bước gạch L)

  O (0,0) ──────────► +X_w (ix = 0, 1, 2, 3, 4, 5 ...)
     │     [Camera treo cao 1,6–2,8 m — KHÔNG cần đo C_w!]
     │
     │      C1 (gần-trái)     C2 (gần-giữa)     C3 (gần-phải)     ~2,4–3,2 m
     │           T1 (sàn)          T4 (bàn, z~0.75)
     ▼                       T2 (sàn)         T5 (kệ, z~0.95)
   +Y_w     C4 (xa-trái)      C5 (xa-giữa)      C6 (xa-phải)      ~4,5–6,0 m
 (iy = 0..N)          T3 (sàn)        T6 (tủ/hộp, z~1.25)
```

### Bước 2.2. Chọn 6 Góc gạch Hiệu chuẩn (`C1–C6`) & Dán 6 Dấu Kiểm thử (`T1–T6`)
1. **6 Góc gạch Sàn Hiệu chuẩn (`C1–C6`, $Z_w = 0$):**
   - Nên chọn thành **2 hàng × 3 cột** (hoặc 3 hàng × 2 cột) **phủ rộng gần hết khung hình**:
     - Hàng gần (`C1, C2, C3`): cách camera `~2,4–3,2 m`, phủ trái – giữa – phải (đặc biệt `C1, C3` gần hai mép ảnh để chương trình ước lượng chính xác hệ số méo kính `k1`!).
     - Hàng xa (`C4, C5, C6`): cách camera `~4,5–6,0 m`, phủ trái – giữa – phải.
   - Dán 1 mẩu băng dính nhỏ vẽ dấu `+` (hoặc bấm trực tiếp đúng giao điểm đường ron gạch nếu ron rõ nét). Chỉ cần **đếm chỉ số ô gạch `(ix, iy)`**!
   - *(Lưu ý: `≥ 6` góc gạch giúp giải đồng thời cả **8 ẩn** `[f, k1, rx, ry, rz, tx, ty, tz]`. Chỉ dùng 4–5 góc sẽ chỉ giải được tiêu cự `f` và bỏ qua `k1`.)*
2. **3 Dấu Kiểm thử trên Sàn (`T1, T2, T3`, $Z_w = 0$):**
   - Dán ngay tại **3 giao điểm ron gạch khác `C1–C6`** (1 gần, 1 trung bình, 1 xa) → chỉ cần đếm `(ix, iy)`!
3. **3 Dấu Kiểm thử trên Bàn / Kệ / Tủ (`T4, T5, T6`, $Z_w = z_{\text{đo}} > 0$) — KHÔNG cần dây dọi!**
   - Dán dấu `+` lên mặt phẳng ngang của bàn/kệ sao cho camera thấy rõ trực tiếp tâm `+`.
   - Đo đúng **3 con số bằng thước dây** cho mỗi dấu:
     1. **Chiều cao thẳng đứng $z_{\text{đo}}$** từ mặt sàn lên đúng mặt đặt dấu (ví dụ `0,745 m`).
     2. Chọn **2 góc gạch neo `A`, `B` trên sàn** nằm gần chân bàn/kệ (ví dụ dùng luôn `C1` và `C2`, hoặc 2 góc gạch `(ix, iy)` bất kỳ cách nhau `≥ 1,2 m`, nằm cùng phía gần camera so với bàn).
     3. Kéo thước thẳng từ **góc gạch `A` lên thẳng tâm dấu `+`** ghi $s_1$, rồi từ **góc gạch `B` lên thẳng tâm dấu `+`** ghi $s_2$.
   - Chương trình sẽ tự gọi hàm **giao hội 2 mốc thước xiên (`trilaterate_elevated_xy`)** để tính chính xác tọa độ ngang $(X_w, Y_w)$ mà **không cần thả dây dọi**!
   - *(Quy ước phía giao hội: chọn `A` ở bên trái, `B` ở bên phải sao cho dấu trên bàn nằm sâu hơn vào phòng so với đường nối `A→B` → nhập `side = +1`; nếu dấu nằm ngược phía về gần camera → nhập `-1`.)*

### Bước 2.3. Chụp Ảnh Phòng (`room_scene.jpg`)
1. Dọn sạch người, thước dây ra khỏi khung hình. Kiểm tra thấy rõ cả **6 góc `C1–C6`** và **6 dấu `T1–T6`**.
2. Bật **hẹn giờ 5 giây** chụp **3 ảnh liên tiếp** ở chế độ ảnh gốc (`1.0x`, tắt zoom/EIS).
3. Chép ảnh gốc (không nén) sang laptop thành `experiments/real_room_run1/room_scene.jpg`.
4. *(Khuyên làm cho bài báo):* Lấy điện thoại thứ 2 chụp thêm **1 ảnh toàn cảnh phòng** thấy cả vị trí camera + bàn/kệ để làm hình minh họa *Experimental Setup*.

### Bước 2.4. Phiếu Ghi Chép Siêu gọn (Chế độ Nhanh)

```text
Buổi đo: .....................   Ngày: .............   Camera: .....................
Bước gạch thật L_gạch = (5 viên) / 5 = ........ m    Camera C_w: TỰ GIẢI (nhấn Enter)

[6 góc gạch sàn hiệu chuẩn — chỉ ghi chỉ số ô gạch (ix, iy)]
C1 (gần-trái):  ix = ....  iy = ....     C4 (xa-trái):  ix = ....  iy = ....
C2 (gần-giữa):  ix = ....  iy = ....     C5 (xa-giữa):  ix = ....  iy = ....
C3 (gần-phải):  ix = ....  iy = ....     C6 (xa-phải):  ix = ....  iy = ....

[3 dấu kiểm thử sàn — chỉ ghi (ix, iy)]
T1 (sàn): ix = ....  iy = ....   |  T2 (sàn): ix = ....  iy = ....   |  T3 (sàn): ix = ....  iy = ....

[3 dấu bàn/kệ — giao hội thước xiên, 0 dây dọi]
T4 (Bàn): z_đo = ..... m | Neo A = ..... | Neo B = ..... | s1 = ..... m | s2 = ..... m | side = +1
T5 (Kệ):  z_đo = ..... m | Neo A = ..... | Neo B = ..... | s1 = ..... m | s2 = ..... m | side = +1
T6 (Tủ):  z_đo = ..... m | Neo A = ..... | Neo B = ..... | s1 = ..... m | s2 = ..... m | side = +1
```

---

## 3. Bước W7 — Chạy Kiểm chứng Hình học & Xuất Bảng Phụ Tự động

### Bước 3.1. Kiểm tra công cụ nội bộ (`--self-test`)
Chạy tại thư mục gốc `d:\LAB\FireGrounder-V3` để xác nhận môi trường chạy sạch cả **Chế độ Cổ điển** lẫn **Chế độ Nhanh 6 góc gạch (`k1 = -0,22`, nhiễu click `1,0 px`)**:

```powershell
D:\LAB\.venv\Scripts\python.exe tools/verify_real_room_markers.py `
  --self-test `
  --out-dir experiments/cv_book_2d/output/w4_selftest
```

Kết quả phải in: `=== W4 Real-Room Self-Test PASS ===`.

### Bước 3.2. Chạy Chế độ Nhanh Trực quan (`--interactive --fast-tile-calib`)
Không cần truyền `--intrinsics`! Chỉ cần ảnh phòng và bước gạch `--tile-size-m`:

```powershell
D:\LAB\.venv\Scripts\python.exe tools/verify_real_room_markers.py `
  --interactive `
  --fast-tile-calib `
  --tile-size-m 0.602 `
  --image experiments/real_room_run1/room_scene.jpg `
  --out-dir experiments/real_room_run1/results
```

*(Nếu phòng không có gạch vuông mà đo thẳng bằng thước theo mét, chỉ cần bỏ cờ `--tile-size-m 0.602`. Mặc định `--solve-k1` đang bật; chỉ truyền `--no-solve-k1` nếu camera không có méo ống kính hoặc bạn chỉ có 4–5 điểm sàn.)*

**Thao tác lần lượt (~3 phút):**
1. Lời nhắc `camera_world_xyz (X Y Z) [Enter = auto PnP]`: **nhấn `Enter` bỏ qua** (PnP tự giải!).
2. **Cửa sổ 1:** bấm chuột trái lần lượt vào **6 góc gạch sàn `C1 → C2 → C3 → C4 → C5 → C6`** (`u` để hoàn tác, `Enter` khi xong) → gõ chỉ số ô gạch `ix iy` cho từng góc.
   - Ngay lập tức terminal sẽ in ra kết quả tự hiệu chuẩn: `[Self-Calib] f=... px (FOV_h=...), k1=..., C_w=(..., ..., ...) m, reproj=... px` và tự lưu `intrinsics_self_calib.json`!
3. **Cửa sổ 2:** bấm chuột trái lần lượt vào **6 dấu kiểm thử `T1 → T2 → T3 → T4 → T5 → T6`** → nhấn `Enter`.
   - Với `T1–T3` (`floor`): gõ chỉ số ô gạch `ix iy`.
   - Với `T4–T6` (`elevated`): chọn mặc định **`[2] Giao hoi 2 goc gach thuoc xien (0 day doi)`**, nhập `z_đo`, mã góc neo `A` (gõ thẳng `C1` hoặc `ix iy`), mã góc neo `B`, cặp thước xiên `s1 s2` và `side` (`+1`).
4. Công cụ tự lưu phiên đo vào `real_room_session.json` và xuất đủ 4 file kết quả ngay lập tức!

### Bước 3.3. Chạy lại không cần bấm lại (`--config` — Tái lập hoàn toàn)
Nếu phát hiện gõ nhầm 1 số đo, chỉ cần mở `experiments/real_room_run1/results/real_room_session.json` sửa số đó rồi chạy lại trong 1 giây:

```powershell
D:\LAB\.venv\Scripts\python.exe tools/verify_real_room_markers.py `
  --config experiments/real_room_run1/results/real_room_session.json `
  --out-dir experiments/real_room_run1/results
```

### Bước 3.4. Kiểm tra 4 File Đầu ra & Tiêu chí Nghiệm thu (PASS)
Trong `experiments/real_room_run1/results/` sẽ có đủ:
1. **`intrinsics_self_calib.json`** — nội tại `(f, k1, cx, cy, FOV_h)` tự khôi phục từ 6 góc gạch sàn (định dạng tương thích 100% với `calibrate_camera.py`).
2. **`real_room_verification.json`** — toàn bộ thông số `C_w`, `pitch/roll`, sai số từng trục `(dx, dy, dz)` và thống kê `MAE / Median / P95 / Max`.
3. **`real_room_supplementary_table.md`** — **Bảng phụ chuẩn Markdown** sẵn sàng chép vào báo cáo / bài báo (đầy đủ Bảng 1 hiệu chuẩn, Bảng 2 từng dấu, Bảng 3 tổng hợp `N_common`, Bảng 4 có khử méo vs ảnh raw).
4. **`real_room_markers_overlay.png`** — ảnh phòng đã tự khử méo bằng `(f, k1)` kèm mặt bằng 2D `(X_w, Y_w)` đối chiếu.

**Ngưỡng nghiệm thu thực tế (PASS):**
- [ ] **`[Self-Calib]` hợp lý:** `FOV_h` nằm trong `50°–105°`, `C_w[2]` (độ cao camera tự ước lượng) khớp ước lượng mắt thường trong vòng `±10 cm`, `reproj_rmse_px < 2,0 px`.
- [ ] **Dấu sàn (`T1–T3`):** MAE 3D đạt **`0,03 – 0,15 m`** (3–15 cm).
- [ ] **Dấu bàn/kệ (`T4–T6`) dùng $z_{\text{đo}}$:** MAE 3D đạt **`0,04 – 0,18 m`** (4–18 cm), thấp hơn rõ rệt so với đối chứng chiếu sàn `Z=0` (thường lệch **`1,0 – 4,0+ m`**!).
- [ ] **Ảnh `real_room_markers_overlay.png`:** các dấu `x` chiếu lại GT nằm khít tâm dấu `+`, đường ron gạch thẳng đều sau khi khử méo.

### Bước 3.5. Bảng Chẩn đoán Nhanh Khi Sai số Bất thường (`> 0,30 m`)

| Triệu chứng gặp phải | Nguyên nhân hay gặp nhất | Cách khắc phục |
|---|---|---|
| `[Self-Calib]` ra `FOV_h` bất thường hoặc `C_w[2]` lệch lớn | 6 góc `C1–C6` đặt quá chụm ở giữa ảnh, hoặc bị nhầm thứ tự `C1..C6` khi nhập `ix iy` | Mở rộng 6 góc ra gần 4 góc khung hình (`C1, C3` sát hai bên hàng gần; `C4, C6` sát hai bên hàng xa) và kiểm tra thứ tự `uv_px` trong `real_room_session.json` |
| Sai số `T1–T6` đồng loạt lệch `> 0,5 m` theo trái–phải | Đảo ngược dấu trục `+X_w` (đếm `ix` từ phải sang trái) | Đổi dấu hoặc lấy `X_max - X` cho tất cả các điểm trong JSON rồi chạy lại `--config` |
| Chỉ 1 dấu trên bàn (`T4`/`T5`/`T6`) lệch lớn ngược chiều sâu | Nhập nhầm `side = +1` thành `-1` (hoặc ngược lại) khi giao hội thước xiên | Đổi dấu `side`, tính lại `(X_w, Y_w)` cho dấu đó trong JSON và chạy lại `--config` |
| Công cụ báo `[Loi giao hoi]` (`s1 < z` hoặc `Impossible triangle`) | Đọc nhầm thước $s_1, s_2$, quên đo đúng từ 2 góc neo `A, B`, hoặc chọn 2 góc `A, B` quá gần nhau (`< 1 m`) | Chọn 2 góc neo `A, B` cách nhau `≥ 1,2 m`, đo căng thẳng từ góc gạch lên đúng tâm `+` |
| Dấu ở mép ảnh hơi lệch dù giữa ảnh rất chuẩn | Chỉ dùng `4–5` điểm sàn (chưa giải `k1`) hoặc ống kính mắt cá méo quá mạnh | Dùng đủ **`≥ 6` góc gạch phủ sát 2 mép trái–phải**, hoặc dùng Chế độ Cổ điển (Mục 4) để hiệu chuẩn đầy đủ 5 tham số méo |

---

## 4. Phụ lục (Tùy chọn): Chế độ Cổ điển — 25 Ảnh Bàn cờ + Dây dọi (Chuẩn vàng Đối chiếu)

Chỉ cần làm thêm phần này nếu bạn muốn: **(i)** hiệu chuẩn đầy đủ 5 hệ số méo `[k1, k2, p1, p2, k3]` cho ống kính góc siêu rộng, hoặc **(ii)** đo cả `C_w` bằng dây dọi để xuất bảng so sánh song song **2 dấu sàn (`2pt_floor`) vs 4 dấu PnP (`4pt_pnp`)**.

### Bước 4.1. Hiệu chuẩn nội tại bằng bàn cờ `9×6` (`10×7` ô vuông)
1. In bàn cờ `9×6` góc trong dán phẳng lên bìa cứng (hoặc mở toàn màn hình iPad/laptop, giảm độ sáng `40–60%`), đo cạnh ô vuông thật (mm).
2. Chụp **20–25 ảnh** ở đúng ống kính/độ phân giải sẽ chụp phòng: 5 ảnh chính diện (giữa + 4 góc khung hình), 8 ảnh nghiêng `20°–40°`, 5 ảnh gần, 5 ảnh xa.
3. Chạy `calibrate_camera.py`:

```powershell
D:\LAB\.venv\Scripts\python.exe models/Depth3D_Localizer/calibrate_camera.py `
  --images experiments/real_room_run1/calib_frames `
  --pattern 9x6 `
  --square-size 25 `
  --drop-outliers `
  --preview experiments/real_room_run1/calib_preview `
  --output experiments/real_room_run1/intrinsics.json
```

Tiêu chí đạt: `≥ 15` ảnh hợp lệ, **`RMSE < 0,80 px`**, `FOV_h` trong `50°–105°`.

### Bước 4.2. Đo $C_w$ bằng dây dọi & chạy kiểm chứng song song 2-pt vs 4-pt PnP
1. Thả dây dọi từ ngay trước tâm ống kính xuống sàn → đo `(X_c, Y_c, Z_c)` làm tròn `0,005 m`. (Với dấu trên bàn/kệ `T4–T6`, vẫn có thể dùng giao hội 2 góc gạch thước xiên hoặc thả dây dọi.)
2. Chạy `verify_real_room_markers.py` với `--intrinsics` (có thể kết hợp `--tile-size-m`):

```powershell
D:\LAB\.venv\Scripts\python.exe tools/verify_real_room_markers.py `
  --interactive `
  --intrinsics experiments/real_room_run1/intrinsics.json `
  --tile-size-m 0.602 `
  --image experiments/real_room_run1/room_scene.jpg `
  --out-dir experiments/real_room_run1/results_classic
```

---

## 5. Mở rộng Tùy chọn Cho Bài báo Q1 / Hội nghị Rank A (+10 phút)

Với **Chế độ Nhanh**, việc đo thêm **Góc camera thứ 2 (Run 2)** chỉ mất đúng **~10 phút**:
- **Giữ nguyên toàn bộ 6 góc gạch `C1–C6` và 6 dấu kiểm thử `T1–T6`** (không cần đo lại bất kỳ con số nào — kể cả `C_w` của camera mới cũng tự giải!).
- Chỉ cần di chuyển camera sang góc thứ 2 (độ cao khác đi `~30–40 cm`), chụp thêm 1 tấm `room_scene_cam2.jpg`, rồi chạy lại `--interactive --fast-tile-calib` lưu vào `experiments/real_room_run2/results/`.
- Kết quả: có ngay **12 điểm kiểm thử độc lập trên 2 góc lắp đặt CCTV khác nhau**, chứng minh hình học ổn định không phụ thuộc 1 góc máy duy nhất.

---

## 6. Bước W8 — Tổng hợp Kết quả vào Báo cáo & Bài báo

Ghép 2 bảng tách bạch rõ ràng:
1. **Bảng chính (Mô phỏng — Pipeline tự chọn mặt đỡ hoàn toàn):**
   - Nguồn: [paper_streamlined_4l.json](file:///d:/LAB/FireGrounder-V3/experiments/cv_book_2d/output/paper_streamlined_4l.json) và [direction_b_main_table.json](file:///d:/LAB/FireGrounder-V3/experiments/cv_book_2d/output/direction_b_main_table.json).
   - Trả lời trực tiếp Câu hỏi (1) & (2): Hướng B tự ước lượng mặt đỡ giảm sai số bàn/kệ từ `8,171 m` (chiếu sàn) xuống `0,289–0,357 m` (toàn tập `0,156–0,177 m` trên `v3/test`, `0,626 m` trên `XR-6`), giữ nguyên độ chính xác trên sàn và đạt Conformal `94,5%`.
2. **Bảng phụ (Phòng thật — Kiểm chứng hình học bằng số đo thước độc lập):**
   - Nguồn: `experiments/real_room_run1/results/real_room_supplementary_table.md` (+ `run2` nếu có) kèm `real_room_markers_overlay.png` và ảnh toàn cảnh phòng.
   - Ghi rõ 2 câu phạm vi minh bạch: *(i) Mô phỏng đánh giá toàn bộ pipeline tự ước lượng mặt đỡ trên `v3/test` và `XR-6`; (ii) Phòng thật dùng dấu mốc đo thước độc lập để kiểm chứng hình học tự hiệu chuẩn/khử méo và phép chiếu tia–mặt phẳng 3D khi biết $z_{\text{đo}}$.*
3. **Checklist nộp bài:**
   - [ ] Lưu gọn gàng: `room_scene.jpg`, `results/intrinsics_self_calib.json`, `results/real_room_session.json`, `results/real_room_verification.json`, `results/real_room_supplementary_table.md`, `results/real_room_markers_overlay.png`.
   - [ ] Đối chiếu số liệu trích dẫn trong văn bản khớp 100% với các file JSON trên đĩa.

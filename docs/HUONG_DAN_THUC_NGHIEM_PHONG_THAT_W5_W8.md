# Hướng dẫn Chi tiết Thực nghiệm Phòng thật (W5 → W8) — FireGrounder-4L

**Mục tiêu:** Kiểm chứng độ chính xác hình học 3D của phép tự hiệu chuẩn camera, phép chiếu tia–mặt phẳng (*ray–plane intersection*), độ cao mặt đỡ tự đoán **`H_bg`** và tùy chọn pipeline **4 tầng trên ảnh lửa nhỏ**, xuất tự động **Bảng phụ**, **JSON kiểm chứng**, **file nội tại tự khôi phục** và **ảnh đối chiếu dấu mốc** phục vụ báo cáo / bài báo khoa học.

---

## Chọn Nhanh Quy trình Thực hiện

| Chế độ | Dụng cụ cần mang | Thời gian | Khi nào nên chọn |
|---|---|---:|---|
| **Siêu Tối Giản — Mode `[0]` (MẶC ĐỊNH, KHUYẾN NGHỊ)** | **0 bàn cờ, 0 dây dọi, 0 thước xiên** — điện thoại/camera + thước dây + băng dính + **sàn gạch vuông** + hộp/chân bàn đặt khít góc gạch | **5–10 phút** (1 người) | Mặc định cho phòng có gạch nền. **Chỉ đúng 4 phép đo thước dây** cho cả phòng (`1` lần đo 5 viên gạch $L_{\text{gạch}}$ + `3` lần đo cao `z_đo` của `T4–T6`). |
| **2 tờ A4 (`--two-a4-offset DX DY`)** | Điện thoại/camera + thước dây + **2 tờ A4 phẳng** (`0,210×0,297 m`) + băng dính | **10–15 phút** (1 người) | Cho phòng **sàn gỗ / thảm / bê tông** không có ron gạch vuông. Đặt song song `|Δyaw| ≤ 2°`, khuyến nghị `portrait`, khoảng cách chéo **`≥ 1,5 m`**. |
| **Dự phòng Thước xiên — Mode `[2]`** | Như Mode `[0]`, dùng thêm thước dây kéo chéo `s1, s2` | **10–15 phút** | Chỉ dùng cho bàn/kệ **cố định không thể xê dịch** để đặt khít lên giao điểm ron gạch. |
| **Cổ điển (25 ảnh bàn cờ + dây dọi)** | Thêm bàn cờ `9×6` dán phẳng + dây dọi | **60–90 phút** (2 người) | Tùy chọn chuẩn vàng để tách riêng 5 tham số méo `[k1, k2, p1, p2, k3]` hoặc so trực tiếp `2pt_floor` vs `4pt_pnp`. |

> **Phạm vi khoa học cần nhớ:** Buổi đo W5–W8 tách bạch 3 mức kiểm chứng: *(i)* **hình học 3D với `z_đo`** bằng dấu mốc băng dính, *(ii)* **`H_bg` tự đoán không cần `z_đo`** (`--eval-hbg`), và *(iii)* **tùy chọn 4 tầng trên ảnh lửa nhỏ/màn hình** (`--fire-image`). Không trộn lẫn kết luận với bài toán phát hiện lửa quy mô lớn ngoài trời.

---

## 0. Tổng quan Lộ trình W5 → W8 (Theo Chế độ Siêu Tối Giản)

| Mã | Giai đoạn | Việc cần làm | Đầu ra bắt buộc |
|---|---|---|---|
| **W5 + W6** | Dựng phòng & chụp **1 ảnh chính** | Cố định camera cao `1,6–2,8 m`. Đo đúng **4 số** (`L_gạch` + `z_đo` của `T4–T6`). Dán/đặt `C1–C6` + `T1–T6` khít góc gạch (mặt đỡ `T4–T6` nên rộng **`≥ 30×30 cm`** nếu chạy `--eval-hbg`). Chụp `room_scene.jpg` (tùy chọn chụp thêm `fire_scene.jpg`). | `room_scene.jpg`, `markers_simple.txt` + Phiếu ghi 4 phép đo |
| **W7** | Tự hiệu chuẩn, bấm kính lúp & kiểm chứng | Chạy `verify_real_room_markers.py` với `--markers-file markers_simple.txt` (kính lúp **`4×/8×`** giữ `σ_click < 0,5 px`). Bật `--eval-hbg moge2\|depthart\|both` để so `Z=0` vs **`H_bg` tự đoán** vs Oracle `z_đo` kèm `PnP calib_cov` & ellipsoid Conformal 3D 95%. | `intrinsics_self_calib.json`, `real_room_session.json`, `real_room_verification.json`, `real_room_supplementary_table.md`, `real_room_markers_overlay.png` |
| **W8** | Tổng hợp báo cáo / bài báo | Ghép Bảng chính mô phỏng (`paper_streamlined_4l.json`) + Bảng phụ phòng thật + bảng `H_bg` / Conformal 3D 95% (+ ảnh `--fire-image` nếu có). | Mục Thực nghiệm hoàn chỉnh |

---

## 1. Dụng cụ Cần Chuẩn bị

### 1.1. Bắt buộc (Siêu gọn — 4 món)
- [ ] **01 Camera cố định:** Điện thoại thông minh (khóa ống kính chính `1.0x`, tắt zoom, tắt Auto-Macro, tắt EIS) **hoặc** webcam USB / CCTV rời.
- [ ] **01 Laptop** có sẵn môi trường `D:\LAB\.venv\Scripts\python.exe` + cáp copy ảnh gốc (hoặc gửi File gốc không nén).
- [ ] **01 Thước dây (5 m)** hoặc thước laser — chỉ cần đo **4 lần** ở Mode `[0]`.
- [ ] **Băng dính màu tương phản + bút lông đen** vẽ dấu **`+`** làm tâm bấm chuột.

### 1.2. Bổ sung theo Chế độ / Tùy chọn
- [ ] **Phòng không có gạch vuông (Chế độ 2 tờ A4):** 02 tờ giấy A4 trắng/tương phản phẳng (`0,210×0,297 m`) + băng dính giữ phẳng mép.
- [ ] **Tạo độ cao `T4–T6`:** 03 vật có độ cao **khác nhau rõ rệt** (hộp/ghế/đôn/chân bàn vuông ~`0,45–0,60 m`, `0,70–0,78 m`, `1,00–1,40 m`). Nếu dự định chạy `--eval-hbg`, chọn vật có mặt phẳng đặt dấu rộng **`≥ 30×30 cm`** để bộ dự đoán độ sâu nhìn rõ cả mặt đỡ.
- [ ] **Tùy chọn kiểm chứng 4 tầng (`--fire-image`):** 01 cây nến nhỏ an toàn **hoặc** 01 điện thoại thứ hai hiển thị ảnh/video lửa ở độ sáng cao.

### 1.3. Cách Cố định Camera ở độ cao `1,60–2,80 m` (không cần tripod 2 m)
Thuật toán **tự giải `C_w` và góc quay 6-DOF** (không cần đo vị trí camera). Chỉ cần đứng vững ở độ cao `1,60–2,80 m`, góc chúc xuống `15°–35°`:
- Đặt tripod thấp (`1,0–1,3 m`) lên bàn/tủ (`0,75–1,0 m`), **hoặc** kê điện thoại trên nóc tủ hồ sơ kèm 1 cuốn sách mỏng, **hoặc** dùng kẹp cổ ngỗng bám khung cửa/thanh rèm.

---

## 2. Bước W5–W6 — Dựng Phòng & Chụp Ảnh

### 2.1. Hệ tọa độ Gạch sàn $(X_w, Y_w, Z_w)$ (Mode `[0]` — Khuyến nghị)
1. Kéo thước đo **5 viên gạch liền nhau** dọc theo đường ron rồi chia 5 để lấy bước gạch thật $L_{\text{gạch}}$ (tính cả khe ron — ví dụ `3,010 m / 5 = 0,602 m`, không đoán tròn `0,600 m`).
2. Chọn 1 giao điểm ron gạch gần chân tường phía camera làm gốc $O = (0, 0, 0)$ (quy tắc bàn tay phải):
   - **`+X_w` (`ix`):** dọc ron gạch sang **PHẢI**.
   - **`+Y_w` (`iy`):** dọc ron gạch **SÂU VÀO PHÒNG**.
   - **`+Z_w`:** **THẲNG ĐỨNG LÊN TRÊN** (sàn là $Z_w = 0$).

```text
         (Nhìn từ trên xuống — Lưới gạch sàn Z_w = 0, bước gạch L)

  O (0,0) ──────────► +X_w (ix = 0, 1, 2, 3, 4, 5 ...)
     │     [Camera cao 1,6–2,8 m — KHÔNG cần đo C_w]
     │
     │      C1 (gần-trái)     C2 (gần-giữa)     C3 (gần-phải)     ~2,4–3,2 m
     │           T1 (sàn)          T4 (hộp/bàn tại đúng góc gạch!)
     ▼                       T2 (sàn)         T5 (hộp/bàn tại đúng góc gạch!)
   +Y_w     C4 (xa-trái)      C5 (xa-giữa)      C6 (xa-phải)      ~4,5–6,0 m
 (iy = 0..N)          T3 (sàn)        T6 (hộp/tủ tại đúng góc gạch!)
```

### 2.2. Đặt 6 Góc Hiệu chuẩn (`C1–C6`) & 6 Dấu Kiểm thử (`T1–T6`)
1. **`C1–C6` (6 góc gạch sàn, $Z_w = 0$):** bố trí **2 hàng × 3 cột** phủ rộng gần hết khung hình (`C1, C3` sát hai mép hàng gần; `C4, C6` sát hai mép hàng xa) để giải đồng thời 8 ẩn `[f, k1, rx, ry, rz, tx, ty, tz]`. Chỉ cần đếm `(ix, iy)`.
2. **`T1–T3` (3 dấu sàn, $Z_w = 0$):** dán tại 3 giao điểm ron gạch khác `C1–C6` (gần – giữa – xa) → chỉ ghi `(ix, iy)`.
3. **`T4–T6` (3 dấu trên cao, $Z_w = z_{\text{đo}} > 0$) — Mode `[0]` Mặc định (0 dây dọi, 0 thước xiên):**
   - Đặt **mép góc vuông của hộp / thùng carton / chân bàn** **khít ngay đúng giao điểm ron gạch `(ix, iy)`** trên sàn.
   - Đánh dấu **`+`** ở đỉnh góc đó (hoặc dùng đúng góc mặt trên hộp/bàn chiếu thẳng đứng lên `(ix, iy)`).
   - **Chỉ đo 1 số duy nhất** cho mỗi dấu: chiều cao thẳng đứng **`z_đo`** từ mặt sàn lên đỉnh dấu `+`!
   - *(Lưu ý khi dùng `--eval-hbg`:* mặt trên đặt dấu `T4–T6` nên rộng **`≥ 30×30 cm`** để mô hình depth không bị hòa lẫn với nền sàn.)
4. **Phương án dự phòng Mode `[2]` (Thước xiên — chỉ khi bàn/kệ cố định không trùng ron gạch):**
   - Chọn 2 góc gạch neo `A` (trái), `B` (phải) cách nhau `≥ 1,2 m`. Đo chiều cao `z_đo` và 2 cạnh thước xiên thẳng từ `A, B` lên tâm `+` (`s1, s2 > z_đo`), ghi `side = +1` nếu dấu nằm sâu hơn đường nối `A→B` về phía `+Y`, ngược lại `-1`.

### 2.3. Chế độ 2 tờ A4 (Cho Phòng Sàn gỗ / Thảm / Bê tông Không có Gạch vuông)
Khi nền không có ron gạch vuông, dán **2 tờ A4 (`0,210×0,297 m`) phẳng sát sàn** thay cho `C1–C6`:
- **Khuyến nghị `--a4-orientation portrait`:** cạnh dài `0,297 m` hướng dọc theo `+Y` (sâu vào phòng) tạo đòn bẩy chiều sâu tốt hơn trên góc nhìn CCTV xiên.
- **Độ song song:** xoay hai tờ song song với nhau, giữ **`|Δyaw| ≤ 2°`**.
- **Khoảng cách:** hai tâm (hoặc hai góc gốc BL) của Tờ 1 và Tờ 2 cách nhau theo đường chéo **`≥ 1,5 m`** (`DX, DY` đo bằng mét từ góc `C1(BL)` của Tờ 1 tới góc `C5(BL)` của Tờ 2).
- **Thứ tự bấm 8 góc bắt buộc** (ngược chiều kim đồng hồ từ gốc BL — công cụ tự kiểm tra *winding* chống bấm ngược):
  - Tờ 1: **`C1(BL) → C2(BR) → C3(TR) → C4(TL)`**
  - Tờ 2: **`C5(BL) → C6(BR) → C7(TR) → C8(TL)`**

```text
     [Tờ 1 — gốc (0, 0)]                      [Tờ 2 — offset (DX, DY)]
     C4(TL) ◄──── C3(TR)                      C8(TL) ◄──── C7(TR)
       │            ▲                           │            ▲
       ▼            │  (0,297 m nếu portrait)   ▼            │
     C1(BL) ────► C2(BR)                      C5(BL) ────► C6(BR)
        (0,210 m)     └── khoảng cách chéo ≥ 1,5 m ──┘
```

### 2.4. Chụp Ảnh Phòng (`room_scene.jpg`) & Ảnh Lửa Tùy chọn (`fire_scene.jpg`)
1. Dọn sạch người và thước dây. Kiểm tra thấy rõ `C1–C6` (hoặc 8 góc 2 tờ A4) và `T1–T6`.
2. Bật **hẹn giờ 5 giây** chụp ảnh gốc (`1.0x`, tắt zoom/EIS), chép **file gốc không nén** về `experiments/real_room_run1/room_scene.jpg`.
3. *(Tùy chọn 4 tầng):* Không di chuyển camera! Đặt 1 **cây nến nhỏ** hoặc **màn hình điện thoại hiển thị lửa** tại vị trí đã biết `(X, Y, Z)` (đặt khít góc gạch + đo cao `z` là nhanh nhất), chụp thêm `experiments/real_room_run1/fire_scene.jpg`.
4. Chụp thêm 1 ảnh toàn cảnh phòng bằng điện thoại thứ 2 làm hình *Experimental Setup*.

### 2.5. Phiếu Ghi chép Siêu gọn

```text
Buổi đo: ...................   Ngày: ...........   Camera: ...................
[Nhánh A — Sàn gạch Mode [0]: CHỈ 4 PHÉP ĐO THƯỚC DÂY]
(1) Bước gạch thật L_gạch = (5 viên) / 5 = ........ m    Camera C_w: TỰ GIẢI
C1 (gần-trái):  ix=... iy=...   C2 (gần-giữa): ix=... iy=...   C3 (gần-phải): ix=... iy=...
C4 (xa-trái):   ix=... iy=...   C5 (xa-giữa):  ix=... iy=...   C6 (xa-phải):  ix=... iy=...
T1 (sàn): ix=... iy=...   |   T2 (sàn): ix=... iy=...   |   T3 (sàn): ix=... iy=...
(2) T4 (đỉnh hộp/bàn tại góc gạch ix=... iy=...):  z_đo = ........ m
(3) T5 (đỉnh hộp/bàn tại góc gạch ix=... iy=...):  z_đo = ........ m
(4) T6 (đỉnh hộp/bàn tại góc gạch ix=... iy=...):  z_đo = ........ m

[Dự phòng Mode [2] nếu bàn/kệ cố định không trùng ron gạch]
T#: z_đo=... m | A=... | B=... | s1=... m | s2=... m | side=+1/-1

[Nhánh B — 2 tờ A4 (--a4-orientation portrait)]
Offset từ C1(BL) tới C5(BL):  DX = ........ m,  DY = ........ m  (chéo ≥ 1,5 m, |Δyaw| ≤ 2°)

[Tùy chọn --fire-image (cùng vị trí camera)]
fire_scene.jpg:  GT lửa X = ..... m,  Y = ..... m,  Z = ..... m
```

---

## 3. Bước W7 — Chạy Kiểm chứng Hình học, `H_bg` & Tùy chọn 4 Tầng

### 3.1. Kiểm tra Công cụ Nội bộ (`--self-test`)
Chạy tại thư mục gốc `d:\LAB\FireGrounder-V3`:

```powershell
D:\LAB\.venv\Scripts\python.exe tools/verify_real_room_markers.py `
  --self-test `
  --out-dir experiments/cv_book_2d/output/w4_selftest
```

Kết quả phải in: `=== W4 Real-Room Self-Test PASS ===`.

### 3.2. Cách Nhanh Nhất: Tạo `markers_simple.txt` & Chạy Với Kính lúp `4×/8×`
Thay vì trả lời từng câu hỏi trên terminal, tạo file mẫu 1 dòng:

```powershell
D:\LAB\.venv\Scripts\python.exe tools/verify_real_room_markers.py `
  --template-simple experiments/real_room_run1/markers_simple.txt
```

Mở `markers_simple.txt`, điền đúng `(ix, iy)` của `C1–C6`, `T1–T3` và `(ix, iy, z_đo)` của `T4–T6` từ phiếu ghi chép (đúng **4 phép đo thước dây**), sau đó chạy:

```powershell
D:\LAB\.venv\Scripts\python.exe tools/verify_real_room_markers.py `
  --interactive `
  --fast-tile-calib `
  --tile-size-m 0.602 `
  --markers-file experiments/real_room_run1/markers_simple.txt `
  --eval-hbg both `
  --image experiments/real_room_run1/room_scene.jpg `
  --out-dir experiments/real_room_run1/results
```

**Thao tác trong cửa sổ bấm chuột (tích hợp Kính lúp `4×/8×`):**
- Di chuyển chuột tới từng điểm theo đúng thứ tự (`C1 → C6`, sau đó `T1 → T6`), click trái để chốt.
- Phím tắt:
  - **`z`**: đổi mức phóng đại kính lúp **`4x → 8x → tắt`** (dùng `8x` ở góc gạch xa và tâm `+` nhỏ để giữ **`σ_click < 0,5 px`**).
  - **`u`**: hoàn tác điểm vừa bấm.
  - **`Enter` / `Space`**: xác nhận hoàn tất cửa sổ.

### 3.3. Lệnh cho Phòng Không Gạch vuông (2 tờ A4)
Bấm đủ 8 góc theo thứ tự `C1(BL)→C2(BR)→C3(TR)→C4(TL)` rồi `C5(BL)→C6(BR)→C7(TR)→C8(TL)` (tự kiểm tra winding chống bấm ngược):

```powershell
D:\LAB\.venv\Scripts\python.exe tools/verify_real_room_markers.py `
  --interactive `
  --fast-tile-calib `
  --two-a4-offset 1.50 0.80 `
  --a4-orientation portrait `
  --eval-hbg both `
  --image experiments/real_room_run1/room_scene.jpg `
  --out-dir experiments/real_room_run1/results_a4
```

### 3.4. Hiểu Cờ `--eval-hbg moge2|depthart|both` & `--moge-model vits|vitb|vitl` (Không Cần `z_đo`)
Chỉ chạy trực tiếp trên đúng **1 tấm `room_scene.jpg`**, cờ `--eval-hbg` xuất thêm bảng so sánh **3 mốc công bằng** trên `T4–T6` (có thể thêm `--moge-model vitb` `~1 phút CPU` hoặc `--moge-model vitl` `~3–4 phút CPU` cho bản đồ `H_bg` phòng thật chính xác nhất; mặc định `vits` `~24 s CPU`):
1. **`Z=0` (chiếu sàn ngây thơ):** đường cơ sở nếu bỏ qua độ cao mặt đỡ.
2. **`H_bg` tự đoán (`moge2` / `depthart` / `both`):** ước lượng độ cao mặt đỡ **không dùng `z_đo`**.
3. **Oracle `z_đo`:** cận trên hình học khi biết chính xác chiều cao mặt đỡ.

Kết quả đi kèm **hiệp phương sai hiệu chuẩn `PnP calib_cov`** và **ellipsoid Conformal 3D 95%** (kiểm tra xem tọa độ GT có nằm trong vùng tin cậy 95% hay không). *(Nhắc lại: mặt đặt `T4–T6` nên rộng **`≥ 30×30 cm`**.)*

### 3.5. Tùy chọn Kiểm chứng Trọn bộ 4 Tầng trên Ảnh Lửa (`--fire-image`)
Khi có `fire_scene.jpg` chụp cùng đúng góc máy với `room_scene.jpg`, thêm 2 cờ:

```powershell
D:\LAB\.venv\Scripts\python.exe tools/verify_real_room_markers.py `
  --config experiments/real_room_run1/results/real_room_session.json `
  --eval-hbg both `
  --fire-image experiments/real_room_run1/fire_scene.jpg `
  --fire-gt-xyz 1.80,3.60,0.75 `
  --out-dir experiments/real_room_run1/results
```

*(Thay `1.80,3.60,0.75` bằng tọa độ thật `(X, Y, Z)` mét của nến nhỏ / màn hình điện thoại hiển thị lửa; có thể bỏ `--fire-gt-xyz` nếu chỉ muốn xuất dự đoán định tính.)*

### 3.6. Tái lập Nhanh Không Cần Bấm Lại (`--config`)
Khi cần sửa số đo hoặc chạy lại `--eval-hbg` / `--fire-image`, chỉnh `real_room_session.json` (hoặc `markers_simple.txt`) rồi chạy lại trong vài giây với `--config experiments/real_room_run1/results/real_room_session.json`.

### 3.7. Kiểm tra File Đầu ra & Tiêu chí Nghiệm thu (PASS)
Trong `experiments/real_room_run1/results/` gồm:
1. **`intrinsics_self_calib.json`** — nội tại `(f, k1, cx, cy, FOV_h)` tự khôi phục.
2. **`real_room_session.json`** — toàn bộ phiên đo (click `uv_px`, tọa độ GT, `C_w`) để tái lập bằng `--config`.
3. **`real_room_verification.json`** — sai số từng trục `(dx, dy, dz)`, `MAE / Median / P95 / Max`, kết quả `--eval-hbg`, `PnP calib_cov`, độ phủ ellipsoid Conformal 3D 95% và `--fire-image` (nếu chạy).
4. **`real_room_supplementary_table.md`** — Bảng phụ chuẩn Markdown sẵn sàng đưa vào báo cáo / bài báo.
5. **`real_room_markers_overlay.png`** — ảnh đã khử méo kèm mặt bằng 2D `(X_w, Y_w)` đối chiếu.

**Ngưỡng nghiệm thu (PASS):**
- [ ] **`[Self-Calib]`:** `FOV_h` trong `50°–105°`, `C_w[2]` khớp thực tế `±10 cm`, `reproj_rmse_px < 2,0 px` (với kính lúp `8×`, thường `< 1,0 px`).
- [ ] **Dấu sàn `T1–T3`:** MAE 3D đạt **`0,03–0,15 m`**.
- [ ] **Dấu trên cao `T4–T6` (Oracle `z_đo`):** MAE 3D đạt **`0,04–0,18 m`**, thấp hơn vượt trội so với `Z=0` (`1,0–4,0+ m`).
- [ ] **`--eval-hbg`:** `H_bg` tự đoán giảm sai số rõ rệt so với `Z=0`; kiểm tra độ phủ Conformal 3D 95% quanh GT.
- [ ] **Overlay:** dấu chiếu lại `x` nằm khít tâm `+`, ron gạch thẳng sau khử méo.

### 3.8. Bảng Chẩn đoán Nhanh Khi Sai số Bất thường

| Triệu chứng gặp phải | Nguyên nhân thường gặp | Cách khắc phục |
|---|---|---|
| `[Self-Calib]` ra `FOV_h` lạ hoặc `C_w[2]` lệch `> 20 cm` | `C1–C6` gom quá chụm giữa ảnh, hoặc lệch thứ tự click vs `markers_simple.txt` | Phủ rộng `C1–C6` sát 2 mép trái–phải, dùng kính lúp **`8×`** (`z`) và kiểm tra `uv_px` trong `real_room_session.json` |
| Cảnh báo *winding* khi dùng 2 tờ A4 | Bấm sai thứ tự góc (ngược chiều hoặc chéo hình cánh bướm) | Bấm lại đúng `C1(BL)→C2(BR)→C3(TR)→C4(TL)` và `C5(BL)→C6(BR)→C7(TR)→C8(TL)` |
| Chế độ 2 tờ A4 có `reproj_rmse_px > 2,0 px` | Hai tờ đặt không song song (`|Δyaw| > 2°`), bị cong mép hoặc cách nhau `< 1,5 m` | Dán phẳng sát sàn, căn song song `|Δyaw| ≤ 2°`, tăng khoảng cách chéo `≥ 1,5 m`, ưu tiên `portrait` |
| `T1–T6` đồng loạt lệch `> 0,5 m` theo trái–phải | Đếm ngược trục `+X_w` (`ix` từ phải sang trái) | Đổi dấu hoặc lấy `X_max - X` trong JSON/file markers rồi chạy lại `--config` |
| `--eval-hbg` dự đoán `H_bg` gần bằng `0` trên `T4–T6` | Mặt trên đặt dấu quá nhỏ (`< 30×30 cm`) hoặc nền quá gần hộp | Dùng mặt bàn/hộp rộng `≥ 30×30 cm` và có ranh giới độ sâu rõ ràng với sàn |
| Chỉ 1 dấu Mode `[2]` lệch ngược chiều sâu | Nhập nhầm `side = +1 ↔ -1` khi giao hội thước xiên | Đổi dấu `side`, cập nhật `(X_w, Y_w)` và chạy lại `--config` |
| Lỗi giao hội Mode `[2]` (`s1 < z`) | Đo sai thước hoặc 2 mốc `A, B` quá gần (`< 1 m`) | Chọn `A, B` cách nhau `≥ 1,2 m`, hoặc chuyển sang Mode `[0]` đặt khít góc gạch |
| Dấu ở mép ảnh lệch dù giữa ảnh chuẩn | Chỉ có 4–5 điểm (chưa giải `k1`) hoặc ống kính mắt cá quá cong | Dùng `≥ 6` góc gạch phủ 2 mép trái–phải, hoặc dùng Chế độ Cổ điển 25 ảnh bàn cờ |

---

## 4. Phụ lục (Tùy chọn): Chế độ Cổ điển — 25 Ảnh Bàn cờ + Dây dọi

Chỉ cần khi muốn hiệu chuẩn đầy đủ 5 tham số méo `[k1, k2, p1, p2, k3]` cho ống kính góc siêu rộng hoặc đối chiếu `2pt_floor` vs `4pt_pnp`:
1. Chụp 20–25 ảnh bàn cờ `9×6` (đủ góc chính diện, nghiêng `20°–40°`, gần, xa).
2. Chạy `calibrate_camera.py`:

```powershell
D:\LAB\.venv\Scripts\python.exe models/Depth3D_Localizer/calibrate_camera.py `
  --images experiments/real_room_run1/calib_frames `
  --pattern 9x6 `
  --square-size 25 `
  --drop-outliers `
  --preview experiments/real_room_run1/calib_preview `
  --output experiments/real_room_run1/intrinsics.json
```

Tiêu chí: `≥ 15` ảnh hợp lệ, **`RMSE < 0,80 px`**, `FOV_h` trong `50°–105°`. Sau đó đo `C_w` bằng dây dọi và chạy `verify_real_room_markers.py --interactive --intrinsics .../intrinsics.json --tile-size-m 0.602`.

---

## 5. Mở rộng Góc Camera Thứ 2 — Run 2 (~5–10 phút)

Với Mode `[0]` và `markers_simple.txt`, **giữ nguyên toàn bộ `C1–C6`, `T1–T6` và file `markers_simple.txt`** (không đo lại bất kỳ con số nào!). Chỉ cần dời camera sang góc thứ 2 (đổi độ cao `~30–40 cm`), chụp `room_scene_cam2.jpg` và chạy lại vào `experiments/real_room_run2/results/` → có ngay **12 điểm kiểm thử độc lập trên 2 góc lắp đặt CCTV**.

---

## 6. Bước W8 — Tổng hợp Báo cáo & Checklist Nộp bài

1. **Bảng chính (Mô phỏng — `v3/test`, `XR-6`):** từ [paper_streamlined_4l.json](file:///d:/LAB/FireGrounder-V3/experiments/cv_book_2d/output/paper_streamlined_4l.json) và [direction_b_main_table.json](file:///d:/LAB/FireGrounder-V3/experiments/cv_book_2d/output/direction_b_main_table.json).
2. **Bảng phụ (Phòng thật — W5–W8):** từ `real_room_supplementary_table.md` (+ `run2` nếu có), tách rõ 3 cột đối chứng **`Z=0` vs `H_bg` tự đoán (`--eval-hbg`) vs Oracle `z_đo`**, kèm `PnP calib_cov`, độ phủ ellipsoid Conformal 3D 95% và ảnh `real_room_markers_overlay.png` (+ kết quả `--fire-image` nếu có).
3. **Checklist W8 trước khi nộp:**
   - [ ] Lưu đủ: `room_scene.jpg`, `markers_simple.txt`, `results/intrinsics_self_calib.json`, `results/real_room_session.json`, `results/real_room_verification.json`, `results/real_room_supplementary_table.md`, `results/real_room_markers_overlay.png` (+ `fire_scene.jpg` nếu chạy `--fire-image`, ảnh toàn cảnh phòng).
   - [ ] Mọi con số `MAE`, `reproj_rmse_px`, `H_bg`, `Conformal 3D 95%` trích trong bài báo khớp 100% với JSON trên đĩa.
   - [ ] Ghi rõ phạm vi khoa học giữa mô phỏng, phòng thật (`z_đo` / `H_bg`) và thử nghiệm ảnh lửa nhỏ (`--fire-image`).

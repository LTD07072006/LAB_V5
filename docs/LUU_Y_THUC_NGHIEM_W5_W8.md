# Lưu ý Quan trọng Khi Thực nghiệm Phòng thật (W5 → W8) — FireGrounder-4L

Tài liệu tóm tắt nhanh các lưu ý thực địa để **đo 1 lần ăn ngay trong 10–15 phút** (Chế độ Nhanh: **0 bàn cờ, 0 dây dọi, 6 góc gạch sàn**), tránh phải dọn phòng làm lại.  
Xem hướng dẫn từng bước và câu lệnh đầy đủ tại: [HUONG_DAN_THUC_NGHIEM_PHONG_THAT_W5_W8.md](./HUONG_DAN_THUC_NGHIEM_PHONG_THAT_W5_W8.md).

---

## 1. Làm rõ Nhanh: Không cần ArUco, Không cần Bàn cờ, Không cần Dây dọi!

- **ArUco:** **KHÔNG cần.** Chỉ cần dấu băng dính vẽ `+` (hoặc giao điểm đường ron gạch rõ nét) rồi bấm chuột trong `--interactive`.
- **Bàn cờ (Checkerboard):** **KHÔNG cần** ở **Chế độ Nhanh (`--fast-tile-calib`)**. Chỉ cần bấm **6 góc gạch sàn (`C1–C6`)** phủ rộng khung hình là công cụ tự giải đồng thời tiêu cự `f`, méo kính xuyên tâm `k1` và toàn bộ tư thế 6-DOF `(C_w, R)` của camera, xuất luôn `intrinsics_self_calib.json`.
  - *(Chỉ dùng bàn cờ 25 ảnh khi bạn chủ động muốn làm bản đối chiếu chuẩn vàng 5 tham số méo `[k1, k2, p1, p2, k3]`; khi đó có thể mở bàn cờ toàn màn hình trên iPad/laptop với độ sáng `40–60%`, không cần máy in.)*
- **Dây dọi (Plumb line):** **KHÔNG cần** ở **Chế độ Nhanh**:
  - Vị trí camera `C_w` được **PnP tự giải** (nhấn `Enter` bỏ qua khi công cụ hỏi `camera_world_xyz`).
  - Tọa độ ngang `(X_w, Y_w)` của dấu trên bàn/kệ (`T4–T6`) được tính tự động bằng **giao hội 2 góc gạch + 2 đoạn thước xiên `s1, s2` + độ cao `z_đo`** ngay trong chương trình!

---

## 2. 8 Lưu ý "Sống còn" Ngoài Hiện trường

### Chụp ảnh & Thiết lập Camera

1. **Khóa cứng ống kính, độ phân giải & chép ảnh gốc *(lỗi hay gặp nhất)*:**
   - Khóa ống kính chính **`1.0x`** (không zoom), **tắt Auto-Macro / tự chuyển góc siêu rộng** và **tắt chống rung điện tử (EIS)**.
   - Chép `room_scene.jpg` sang laptop qua **dây cáp hoặc gửi dạng File gốc không nén** (tuyệt đối không gửi ảnh thường qua Zalo/Messenger vì bị resize/nén).
   - Bấm chụp bằng **hẹn giờ 5 giây** hoặc nút chụp từ xa để ảnh sắc nét, không rung.

2. **Không cần treo đúng `2,00 m`, nhưng camera phải đứng thật vững:**
   - Mọi độ cao cố định **`1,60–2,80 m`**, góc chúc xuống **`15°–35°`** đều đạt chuẩn (đặt tripod thấp lên bàn, kê điện thoại trên nóc tủ hồ sơ, hoặc dùng kẹp cổ ngỗng).
   - Nhớ chọn góc nhìn sao cho thấy rõ cả **hàng gạch gần (~2,5 m)** lẫn **hàng gạch xa (~5–6 m)** và **nhìn trực tiếp thấy tâm `+`** của 3 dấu trên bàn/kệ (không bị mép bàn che).

### Chọn 6 Góc gạch & Đo Dấu Kiểm thử

3. **Bố trí 6 góc gạch hiệu chuẩn `C1–C6` phủ rộng ra sát 2 bên khung hình *(quyết định độ chuẩn của `f` và `k1`)*:**
   - Chọn **2 hàng × 3 cột** (gần-trái/giữa/phải ở `~2,5–3,2 m` và xa-trái/giữa/phải ở `~4,5–6,0 m`).
   - **Tuyệt đối không** gom 6 góc vào giữa ảnh hoặc để 3 điểm gần thẳng hàng: phải có điểm gần **mép trái và mép phải** để ước lượng đúng méo kính `k1` (nếu chỉ có 4–5 điểm, công cụ chỉ giải được `f` mà không giải `k1`).
   - Tránh đặt quá sát rìa ảnh `< 20 px` kẻo khó bấm tâm chính xác.

4. **Đo bước gạch thật từ 5 viên gạch & giữ chặt quy tắc bàn tay phải:**
   - Đừng đoán tròn `0,600 m`! Hãy kéo thước đo **5 viên gạch liền nhau rồi chia 5** để có bước gạch thật $L_{\text{gạch}}$ (tính cả khe ron, ví dụ `0,602 m`), rồi truyền thẳng vào `--tile-size-m 0.602` → chỉ cần gõ chỉ số ô gạch `ix iy`!
   - Chốt cố định ngay từ đầu: gốc $O=(0,0)$ gần chân camera, **`+X_w` (`ix`) sang PHẢI**, **`+Y_w` (`iy`) SÂU VÀO PHÒNG**, **`+Z_w` LÊN TRÊN**.

5. **Đo đúng 2 cạnh thước xiên cho dấu bàn/kệ (`T4–T6`) để giao hội không bị lật phía:**
   - Chọn 2 góc gạch neo **`A` (bên trái)** và **`B` (bên phải)** cách nhau **`≥ 1,2 m`** (có thể gõ thẳng `C1`, `C2` trong chương trình!).
   - Đo thẳng đứng từ sàn lên mặt bàn/kệ lấy `z_đo`, rồi căng thước thẳng từ góc `A` lên tâm `+` lấy `s1`, từ góc `B` lên tâm `+` lấy `s2` (luôn phải có $s_1, s_2 > z_{\text{đo}}$).
   - Kiểm tra nhanh phía giao hội: nếu dấu trên bàn nằm **sâu hơn vào phòng (`+Y`)** so với đoạn nối `A→B` (đi từ trái sang phải) thì dùng **`side = +1`**; nằm về phía camera thì dùng **`side = -1`**.
   - *(Nếu dùng Chế độ Cổ điển có dây dọi: nhớ thả dây dọi thẳng từ tâm dấu hoặc mép bàn xuống sàn, tuyệt đối không kéo chéo thước rồi nhập thẳng làm `X_w, Y_w`!)*

### Kiểm tra Ngay Tại Phòng & Báo cáo

6. **Chạy W7 NGAY TẠI PHÒNG trước khi dọn (3 phút):**
   - Chạy ngay `verify_real_room_markers.py --interactive --fast-tile-calib --tile-size-m <L>` và kiểm tra 4 điều kiện:
     - [ ] `[Self-Calib]`: `FOV_h` nằm trong `50°–105°`, độ cao `C_w[2]` hợp lý với thực tế (`±10 cm`), `reproj_rmse_px < 2,0 px`.
     - [ ] Sai số 3D của `T1–T3` (sàn) quanh **`0,03–0,15 m`**.
     - [ ] Sai số 3D của `T4–T6` (bàn/kệ, dùng `z_đo`) quanh **`0,04–0,18 m`** (rất nhỏ so với chiếu sàn `Z=0` thường sai `1,0–4,0+ m`).
     - [ ] Mở `real_room_markers_overlay.png`: các điểm chiếu lại `x` nằm khít tâm dấu `+`, đường ron gạch thẳng đều.
   - Nếu 1 điểm bị sai `> 0,30 m`, còn giữ nguyên hiện trường để đo kiểm tra lại, sửa đúng 1 dòng trong `real_room_session.json` rồi chạy lại `--config` trong 1 giây!

7. **Thêm Góc camera thứ 2 (Run 2) chỉ mất +10 phút nhưng cực đáng giá cho bài báo:**
   - Giữ nguyên 6 góc gạch và 6 dấu kiểm thử (không phải đo lại thước gì cả!), chỉ di chuyển camera sang góc khác (đổi độ cao `~30–40 cm`), chụp `room_scene_cam2.jpg` và chạy lại `--fast-tile-calib` → có ngay **12 điểm kiểm thử độc lập trên 2 góc CCTV**.
   - Nhớ chụp thêm **1 ảnh toàn cảnh phòng** bằng điện thoại thứ 2 làm hình *Experimental Setup*.

8. **Giữ đúng ranh giới kết luận khoa học (W8):**
   - **Bảng chính (Mô phỏng — `v3/test`, `XR-6`):** chứng minh pipeline 4 tầng **tự phân loại mặt đỡ và tự ước lượng $z_{\text{elev}}$** khi phát hiện lửa.
   - **Bảng phụ (Phòng thật — W5–W8):** chứng minh **độ chính xác hình học ngoài đời thực** (tự hiệu chuẩn `(f, k1)` + PnP + chiếu tia–mặt phẳng với $z_{\text{đo}}$ bằng số đo thước độc lập). Không gộp thành tuyên bố *"đã đo lửa thật ngoài trời"*.

---

## 3. Bảng Tra cứu Nhanh Khi Gặp Lỗi Bất thường

| Dấu hiệu lỗi gặp phải | Nguyên nhân hay gặp nhất | Xử lý nhanh |
|---|---|---|
| `[Self-Calib]` ra `FOV_h` lạ hoặc `C_w[2]` sai `> 20 cm` | 6 góc `C1–C6` quá chụm ở giữa ảnh, hoặc gõ nhầm thứ tự `ix iy` so với lúc click | Chọn lại 6 góc phủ rộng 2 mép trái–phải và gần–xa; kiểm tra `uv_px` của `C1..C6` trong `real_room_session.json` (`C1–C3` gần có `v` lớn hơn `C4–C6` xa) |
| Mọi dấu `T1–T6` đều lệch `> 0,5 m` theo chiều trái–phải | Đếm trục `+X_w` (`ix`) từ phải sang trái | Đổi dấu hoặc lấy `X_max - X` cho toàn bộ điểm trong `real_room_session.json` rồi chạy lại `--config` |
| Chỉ 1 dấu bàn/kệ (`T4`/`T5`/`T6`) lệch lớn theo chiều sâu | Nhập ngược `side` (`+1` ↔ `-1`) khi giao hội thước xiên | Đổi dấu `side`, cập nhật `(X_w, Y_w)` của dấu đó trong JSON và chạy lại `--config` |
| Báo `[Loi giao hoi]` khi nhập `T4–T6` | $s_1$ hoặc $s_2$ nhỏ hơn $z_{\text{đo}}$, hoặc 2 mốc `A, B` chọn sai/quá gần nhau | Kiểm tra lại cặp mốc `A, B` (cách nhau `≥ 1,2 m`) và đo thẳng thước từ góc gạch lên đúng tâm `+` |
| Dấu giữa ảnh rất chuẩn, dấu gần rìa hơi lệch | Chỉ dùng 4–5 điểm (chưa bật `solve_k1`), hoặc ống kính góc siêu rộng méo bậc cao | Tăng lên `≥ 6` góc phủ 2 mép ảnh; nếu ống kính mắt cá, dùng Chế độ Cổ điển 25 ảnh bàn cờ (`calibrate_camera.py`) |
| *(Chế độ Cổ điển)* `2pt_floor` lệch nhưng `4pt_pnp` rất chuẩn | Đo chiều cao camera `Z_c` bằng dây dọi sai `> 5 cm` hoặc `C1–C2` quá gần nhau | Đo lại `Z_c` từ tâm ống kính và tách `C1–C2` ngang `≥ 1,5 m` |

---

## 4. Checklist 1 Phút Trước Khi Rời Phòng Thí nghiệm

- [ ] Đã lưu **ảnh gốc** `room_scene.jpg` (chưa bị app nhắn tin nén) + **1 ảnh toàn cảnh phòng**.
- [ ] Đã chạy xong W7 ra đủ 4 file: `intrinsics_self_calib.json`, `real_room_verification.json`, `real_room_supplementary_table.md`, `real_room_markers_overlay.png` với sai số đạt chuẩn (`0,03–0,18 m`).
- [ ] Đã lưu `real_room_session.json` và bản chụp phiếu ghi số đo (để tái lập bằng `--config` bất kỳ lúc nào).
- [ ] *(Nếu làm thêm Chế độ Cổ điển)* Đã lưu `calib_frames/` (20–25 ảnh) và `intrinsics.json` với `RMSE < 0,80 px`.

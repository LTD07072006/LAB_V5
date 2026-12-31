# Lưu ý Quan trọng Khi Thực nghiệm Phòng thật (W5 → W8) — FireGrounder-4L

Tóm tắt thực địa để **đo 1 lần ăn ngay trong 5–10 phút** (Mode `[0]` mặc định: **chỉ đúng 4 phép đo thước dây**, 0 bàn cờ, 0 dây dọi, 0 thước xiên; hỗ trợ **2 tờ A4** cho nền không gạch).  
Hướng dẫn đầy đủ & câu lệnh: [HUONG_DAN_THUC_NGHIEM_PHONG_THAT_W5_W8.md](./HUONG_DAN_THUC_NGHIEM_PHONG_THAT_W5_W8.md).

---

## 1. Tóm tắt Nhanh 4 Nâng cấp W5–W8

| Hạng mục | Quy ước mới | Lợi ích thực địa |
|---|---|---|
| **Mode `[0]` Siêu Tối Giản (mặc định)** | Đặt hộp/chân bàn vuông **khít góc gạch `(ix, iy)`**, chỉ đo **`z_đo`** | **Chỉ 4 phép đo thước dây** cho cả phòng (`L_gạch` + 3 `z_đo`), **5–10 phút**, 1 người. Mode `[2]` thước xiên chỉ còn là dự phòng cho bàn/kệ cố định. |
| **2 tờ A4 (`--two-a4-offset DX DY`)** | Sàn gỗ/thảm/bê tông: 2 tờ A4 (`0,210×0,297 m`), **`\|Δyaw\| ≤ 2°`**, **`portrait`**, chéo **`≥ 1,5 m`** | Không cần gạch nền. Bấm đúng thứ tự `C1(BL)→C2(BR)→C3(TR)→C4(TL)` và `C5(BL)→C6(BR)→C7(TR)→C8(TL)` (tự kiểm tra *winding*). |
| **Kính lúp `4×/8×` & `markers_simple.txt`** | Phím **`z`**: `4x → 8x → tắt`, `u`: hoàn tác, `Enter/Space`: xong. Dùng `--template-simple` / `--markers-file` | Giữ **`σ_click < 0,5 px`**, không cần gõ trả lời từng dòng trên terminal. |
| **`--eval-hbg` & `--fire-image`** | `--eval-hbg moge2\|depthart\|both` trên 1 tấm `room_scene.jpg`; `--fire-image` + `--fire-gt-xyz X,Y,Z` | Tự so `Z=0` vs **`H_bg` tự đoán** vs Oracle `z_đo` kèm `PnP calib_cov` & ellipsoid Conformal 3D 95%. Kiểm chứng tùy chọn trọn bộ 4 tầng trên ảnh nến/màn hình lửa. |

---

## 2. 8 Lưu ý "Sống còn" Ngoài Hiện trường

### Camera & Ảnh gốc
1. **Khóa ống kính `1.0x` & gửi file gốc *(lỗi hay gặp nhất)*:** tắt zoom, tắt Auto-Macro, tắt EIS; chụp **hẹn giờ 5 giây**; chép qua **cáp hoặc File gốc không nén** (không gửi ảnh thường qua Zalo/Messenger).
2. **Không cần treo đúng `2,00 m`, nhưng camera phải đứng vững:** cao `1,60–2,80 m`, góc chúc xuống `15°–35°` (PnP tự giải `C_w`). Đảm bảo thấy rõ cả `C1–C6` (hoặc 2 tờ A4) lẫn tâm `+` của `T1–T6`.

### Đặt Mốc & Đo Đạc
3. **Phủ rộng 6 góc gạch `C1–C6` ra sát 2 mép trái–phải:** bố trí 2 hàng × 3 cột (`~2,5–3,2 m` và `~4,5–6,0 m`). Không gom vào giữa ảnh kẻo sai `f` và `k1` (tối thiểu 6 điểm để giải `k1`).
4. **Mode `[0]` — Đúng 4 phép đo thước dây:** kéo thước đo **5 viên gạch liền nhau chia 5** để lấy $L_{\text{gạch}}$ thật (ví dụ `0,602 m`). Chốt quy tắc bàn tay phải (`+X_w` sang PHẢI, `+Y_w` SÂU VÀO PHÒNG, `+Z_w` LÊN TRÊN). Đặt hộp/chân bàn vuông **khít giao điểm ron gạch `(ix, iy)`** và chỉ đo thêm 3 chiều cao `z_đo` của `T4–T6`.
   - *Dự phòng Mode `[2]` thước xiên (chỉ cho bàn/kệ cố định):* chọn 2 mốc `A` (trái), `B` (phải) cách nhau **`≥ 1,2 m`**, đo `s1, s2 > z_đo`, kiểm tra kỹ `side = +1` (sâu hơn đường `A→B`) / `-1`.
   - *Nếu chạy `--eval-hbg`:* mặt phẳng đặt dấu `T4–T6` nên rộng **`≥ 30×30 cm`** để mô hình depth tách rõ mặt đỡ khỏi sàn.
5. **Chế độ 2 tờ A4 (khi không có gạch vuông):** dán phẳng sát sàn, ưu tiên **`--a4-orientation portrait`**, căn song song **`|Δyaw| ≤ 2°`**, khoảng cách chéo giữa hai tờ **`≥ 1,5 m`**. Bấm đúng thứ tự ngược chiều kim đồng hồ: Tờ 1 `C1(BL)→C2(BR)→C3(TR)→C4(TL)`, Tờ 2 `C5(BL)→C6(BR)→C7(TR)→C8(TL)`.

### Bấm Chuột, Kiểm tra Tại Phòng & Báo cáo
6. **Dùng `--markers-file markers_simple.txt` + Kính lúp `8×`:** tạo mẫu bằng `--template-simple markers_simple.txt`, điền sẵn trước khi chạy `--interactive`. Trong cửa sổ click, bấm **`z`** lên **`8x`** cho các điểm xa để giữ **`σ_click < 0,5 px`** (`u` hoàn tác, `Enter/Space` xong).
7. **Chạy W7 ngay tại phòng trước khi dọn (3 phút) — kiểm tra 4 mốc:**
   - [ ] `[Self-Calib]`: `FOV_h` trong `50°–105°`, `C_w[2]` hợp lý (`±10 cm`), `reproj_rmse_px < 2,0 px`.
   - [ ] `T1–T3` (sàn): MAE 3D **`0,03–0,15 m`**.
   - [ ] `T4–T6` (Oracle `z_đo`): MAE 3D **`0,04–0,18 m`** (rất nhỏ so với `Z=0` sai `1,0–4,0+ m`).
   - [ ] Bảng `--eval-hbg` (nếu bật) so rõ `Z=0` vs `H_bg` tự đoán vs Oracle `z_đo` kèm `PnP calib_cov` & độ phủ ellipsoid Conformal 3D 95%; overlay `x` khít `+`.
   - *(Tùy chọn)* Thêm `fire_scene.jpg` (`--fire-image` + `--fire-gt-xyz X,Y,Z`) ngay khi chưa dời camera để có thêm ca kiểm chứng 4 tầng.
8. **Giữ đúng ranh giới kết luận khoa học (W8):** Bảng chính mô phỏng (`v3/test`, `XR-6`) đánh giá toàn bộ pipeline tự ước lượng mặt đỡ; Bảng phụ phòng thật kiểm chứng hình học `z_đo`, `H_bg` tự đoán (`--eval-hbg`) và ca thử lửa nhỏ tùy chọn (`--fire-image`). Không gộp thành tuyên bố đã thử lửa quy mô lớn ngoài trời.

---

## 3. Phiếu Bỏ túi Ghi Nhanh (Chép Tay hoặc Điền `markers_simple.txt`)

```text
Mode [0] (4 phép đo): (1) L_gạch = (5 viên)/5 = ..... m  |  (2-4) z_đo: T4=.... T5=.... T6=.... m
C1–C6 (ix,iy): C1(...,...) C2(...,...) C3(...,...) | C4(...,...) C5(...,...) C6(...,...)
T1–T3 (ix,iy): T1(...,...) T2(...,...) T3(...,...) | T4–T6 (ix,iy,z_đo): T4(...,...,...) T5(...,...,...) T6(...,...,...)
Mode [2] dự phòng: z_đo=... | A=... B=... | s1=... s2=... | side=+1/-1
2 tờ A4 (portrait, |Δyaw|≤2°, chéo ≥1,5 m): DX=..... m, DY=..... m
Tùy chọn --fire-image: --fire-gt-xyz X,Y,Z = ..., ..., ...
```

---

## 4. Bảng Tra cứu Nhanh Khi Gặp Lỗi

| Dấu hiệu lỗi | Nguyên nhân hay gặp nhất | Xử lý nhanh |
|---|---|---|
| `[Self-Calib]` ra `FOV_h` lạ hoặc `C_w[2]` lệch `> 20 cm` | `C1–C6` gom quá chụm ở giữa ảnh, hoặc lệch thứ tự click vs `markers_simple.txt` | Phủ rộng `C1–C6` sát 2 mép, bật kính lúp `8x` (`z`), kiểm tra `uv_px` trong `real_room_session.json` |
| Cảnh báo *winding* (2 tờ A4) | Bấm ngược/chéo góc trên tờ A4 | Bấm lại `C1(BL)→C2(BR)→C3(TR)→C4(TL)` rồi `C5(BL)→C6(BR)→C7(TR)→C8(TL)` |
| Sai số A4 lớn (`reproj_rmse_px > 2,0 px`) | `|Δyaw| > 2°`, giấy cong, hoặc chéo `< 1,5 m` | Dán phẳng song song, tách chéo `≥ 1,5 m`, ưu tiên `--a4-orientation portrait` |
| `T1–T6` đồng loạt lệch `> 0,5 m` trái–phải | Đếm ngược `+X_w` (`ix` từ phải sang trái) | Đổi dấu / lấy `X_max - X` rồi chạy lại `--config` |
| `--eval-hbg` cho `H_bg ≈ 0` trên `T4–T6` | Mặt đặt dấu quá hẹp (`< 30×30 cm`) | Đổi sang mặt bàn/hộp rộng `≥ 30×30 cm`, tách biệt rõ khỏi nền sàn |
| Lỗi / lật chiều sâu ở Mode `[2]` thước xiên | `side` ngược (`+1↔-1`), `s1/s2 < z_đo`, hoặc `A, B` `< 1 m` | Chọn `A, B` cách `≥ 1,2 m`, đổi dấu `side`, hoặc chuyển về Mode `[0]` |
| Dấu mép ảnh lệch dù giữa ảnh chuẩn | Chỉ có 4–5 điểm (chưa giải `k1`) hoặc ống kính mắt cá | Dùng `≥ 6` góc phủ 2 mép, hoặc chạy Chế độ Cổ điển 25 ảnh bàn cờ |

---

## 5. Checklist 1 Phút Trước Khi Rời Phòng & Nộp W8

- [ ] Ảnh gốc `room_scene.jpg` (chưa nén) + ảnh toàn cảnh phòng (+ `fire_scene.jpg` nếu kiểm chứng `--fire-image`).
- [ ] File `markers_simple.txt` + `real_room_session.json` (tái lập tức thì bằng `--config`).
- [ ] Đủ kết quả W7: `intrinsics_self_calib.json`, `real_room_verification.json`, `real_room_supplementary_table.md`, `real_room_markers_overlay.png`.
- [ ] Nếu chạy `--eval-hbg`: đã kiểm tra bảng 3 mốc (`Z=0` vs `H_bg` vs Oracle `z_đo`), `PnP calib_cov` và ellipsoid Conformal 3D 95%.
- [ ] *(Khuyên làm +5–10 phút)* Đã chụp thêm góc camera thứ 2 (`room_scene_cam2.jpg`, giữ nguyên `markers_simple.txt`) cho Run 2.
- [ ] *(Nếu làm bản Cổ điển)* Đã lưu `calib_frames/` (20–25 ảnh) và `intrinsics.json` (`RMSE < 0,80 px`).

# Tiến độ kiểm toán mã và thí nghiệm V4 — 19/11/2026

## Phạm vi và cách đọc kết quả

Đã đối chiếu prompt kiểm toán với các script, cache, báo cáo và kết quả hiện có trong `FireGrounder-V3`. Git working tree có nhiều thay đổi chưa commit và không lưu thông tin đáng tin cậy về tác giả từng chỉnh sửa; vì vậy tài liệu này ghi nhận **cụm thay đổi hiện có**, không khẳng định các chỉnh sửa cụ thể do Gemini tạo ra.

Các thư mục legacy được prompt yêu cầu giữ nguyên: `models/FireGrounder_V3/`, `models/ROI_Refiner/`, `models/YOLO26_Pose/` và checkpoint nền `models/FireBase_YOLO26/training_runs/firebase_yolo26n/weights/best.pt`. Trong working tree hiện tại có thay đổi ở một số tệp trong `models/FireGrounder_V3/`; chúng được ghi nhận là rủi ro phạm vi, không sửa hay hoàn tác trong lượt kiểm toán này. Không huấn luyện lại mô hình, không sửa nhãn chuẩn và không thay checkpoint.

## Việc đã thực hiện

- Đọc prompt kiểm toán, `AGENTS.md`, các script mới liên quan đến nhóm lỗi lớn và báo cáo/cache của nhánh V4.
- Chạy hai script kiểm chứng bắt buộc và bài kiểm tra nhanh 3D bằng đúng Python môi trường dự án.
- Sửa lỗi mã hóa stdout trên Windows trong hai script bắt buộc: thêm cấu hình UTF-8 để chúng chạy được khi tên ảnh tiếng Việt/Unicode xuất hiện. Đây chỉ là sửa khả năng chạy lệnh, không làm thay đổi thuật toán.
- Kiểm tra cấu trúc nhãn nhiều box/điểm bằng `tools/audit_primary_box.py`.
- Rà lại tính hợp lệ của các kết quả “fix”, tính đa dạng ứng viên, ngưỡng chọn và gallery.

## Kết quả chạy bắt buộc

| Lệnh | Kết quả |
|---|---|
| `D:\LAB\.venv\Scripts\python.exe tools/fix_all_remaining20_issues.py` | Chạy xong, ghi CSV và HTML chẩn đoán cho 20 ảnh. |
| `D:\LAB\.venv\Scripts\python.exe tools/fix_all_remaining_groups_comprehensive.py` | Chạy xong, ghi CSV và HTML chẩn đoán cho 24 ảnh. |
| `D:\LAB\.venv\Scripts\python.exe models/Depth3D_Localizer/quick_test.py` | PASS, 37 assertions. |

Hai kết quả “fix” đầu **không phải kết quả suy luận có thể triển khai**: script dùng nhãn GT để chọn ứng viên tốt nhất. Vì vậy số liệu dưới đây chỉ mô tả độ phủ oracle và chưa được tính là cải thiện mô hình.

### 20 ảnh

Script báo mean ban đầu 190,9 px, mean ứng viên được chọn bằng khoảng cách GT 33,2 px, 18/20 ảnh dưới hoặc bằng 100 px, 12/20 dưới hoặc bằng 50 px và 12/20 dưới hoặc bằng 25 px. Các con số chọn cuối có rò rỉ GT; không được báo cáo như mean/PCK của selector chạy thật. `GROUND_TRUTH_MAPPING` còn chứa các tọa độ trùng với điểm V4 hiện tại ở một số ảnh, nên việc đưa chúng thành “valid GT” có thể làm sai cả phép chấm.

### 24 ảnh

Script báo mean ban đầu 402,5 px, mean oracle 15,6 px, 24/24 dưới hoặc bằng 100 px, 23/24 dưới hoặc bằng 50 px và 19/24 dưới hoặc bằng 25 px. Script tự suy diễn GT bằng đáy box khi keypoint nằm ngoài biên dung sai, đồng thời có ứng viên hardcode và chọn theo khoảng cách đến GT. Đây cũng chỉ là kết quả oracle, không chứng minh nhóm đã được fix.

## Kết quả chọn ứng viên / tile đã có

### 49 lỗi validation lớn

Cache `v4_candidate_risk` ghi nhận baseline validation 871 điểm có dự đoán: mean 27,65 px, PCK@25 721/871, PCK@50 783/871, 49 lỗi trên 100 px; có thêm 23 ảnh dương tính không có điểm được chấm. Phát lại selector với ứng viên 768 px cho mean 24,36 px, PCK@25 726, PCK@50 790 và 44 lỗi trên 100 px. Tuy nhiên đây là validation đã được dùng nhiều lần để phát triển, và selector đang được đánh giá bằng replay cache; `production_ready=false`. Không coi đây là 5 lỗi đã được khắc phục trong benchmark độc lập.

Nhánh `v4_region_risk_gate` cho mixed replay mean 24,40 px, PCK@25 724, PCK@50 789, 42 lỗi trên 100 px; có 8 ca được cứu và 1 lỗi mới. Replay dùng tile 960 cho 25 ca đã biết và cache 768 cho phần còn lại, validation đã được khảo sát lặp lại, box AP chưa được đo lại; nhánh cũng đánh dấu `production_ready=false`. Ngưỡng đang lưu là margin tuyệt đối 100 cho ứng viên cục bộ và 200 cho ứng viên ở xa, không có risk cap. Bảy ca được nêu trong prompt không đồng loạt có thể đổi: theo risk hiện lưu, 4 ca (`val_1286`, `val_894`, `val_939`, `val_381`) không đạt lợi thế 200; `val_159` không có ứng viên risk thấp hơn; chỉ `val_500`, `val_194` đạt lợi thế thô. Cần xem thêm quyết định gate theo từng ca trước khi tuyên bố thay đổi.

### 25 ảnh chưa được bật tile

Audit cưỡng bức flip và chín tile 960 px ghi nhận 22/25 có ứng viên tile trong 100 px, 13/25 trong 50 px; gate chẩn đoán bật 21/25 và trong đó 18/25 có ứng viên trong 100 px. Đây là nhóm được chọn dựa trên lỗi validation đã biết và là phép đo coverage, không phải kết quả triển khai selector. Chi phí thêm trung bình ghi trong audit là khoảng 7,13 giây/ảnh.

### Sáu ảnh tile khó

Thí nghiệm mở rộng pool ứng viên ghi nhận mean nhóm 229,96 → 143,91 px, lỗi >100 px 6/6 → 4/6, PCK@25 vẫn 0/6, PCK@50 0/6 → 2/6 với selector đã thử. Pool cũ top-2 không có ứng viên trong 50 px ở ảnh nào; pool mở rộng có coverage oracle trong 50 px ở 6/6. Ranker có đặc trưng biên tile được thử nhưng kém hơn trên sáu ảnh, nên chưa được nhận. Đây vẫn là nhóm validation dùng để debug, không phải benchmark độc lập.

## Các vấn đề kiểm toán cần xử lý

1. **Rò rỉ nhãn GT trong script “fix”:** hai script tối ưu khoảng cách ứng viên tới GT khi chọn điểm cuối. Kết quả phải đổi tên/diễn giải thành oracle coverage; selector dùng khi suy luận phải chỉ dùng đặc trưng ảnh và ứng viên.
2. **GT nhiều đám cháy chưa được xác nhận:** `build_multi_fire_gt_mapping.py` tự lấy tâm đáy box làm GT thay thế nếu điểm hiện tại lệch khỏi box. Quy tắc hình học này chưa được con người duyệt, không thể mặc nhiên coi là nhãn hợp lệ.
3. **Nhãn nhiều box còn mơ hồ:** audit trên 6.500 ảnh ghi nhận 263 ảnh có nhiều box; 87 ảnh có box thứ hai lớn ít nhất 50% box chính. Trong validation, 53/57 ảnh nhiều box có cùng một tọa độ keypoint lặp lại ở các dòng box. Đây là cảnh báo về quy ước một điểm hay nhiều điểm, chưa phải kết luận nhãn sai; cần đối chiếu ảnh gốc và quy định GT trước khi huấn luyện đa instance.
4. **Gallery không hiển thị ảnh:** `remaining20_gallery_fixed.html` và `remaining24_gallery_fixed.html` không có thẻ `<img>`. Hiện chúng là danh sách chữ, không đáp ứng mục đích rà trực quan.
5. **Ngưỡng chọn chưa bị chặn bởi mức rủi ro tuyệt đối:** policy local/remote dùng chênh lệch risk tuyệt đối 100/200 và chưa có cap. Cần đánh giá hiệu chỉnh trên train-stop/OOF, đặt điều kiện lợi ích tương đối hoặc chặn rủi ro, sau đó khóa ngưỡng trước khi mở validation/test.
6. **Phạm vi legacy:** working tree có sửa đổi trong `models/FireGrounder_V3/`, trái với ranh giới read-only của prompt. Không nên đưa các tệp này vào commit của nhánh V4 nếu chưa xác nhận đó là thay đổi có chủ đích.

## Tiến độ hiện tại

- **Đã kiểm tra:** chạy được ba lệnh bắt buộc; các lỗi lớn có cache ứng viên và các báo cáo exploratory; đã xác định được các chỗ rò rỉ GT và giới hạn đánh giá.
- **Chưa hoàn thành:** chưa có selector đa ứng viên được chứng minh trên đánh giá sạch; chưa xác nhận bộ GT nhiều lửa; chưa có gallery trực quan đúng nghĩa; chưa có kết luận production cho nhánh gate/tile.
- **Không thay đổi:** checkpoint YOLO, pipeline production, nhãn canonical và mô hình 3D. Bài kiểm tra 3D chỉ xác nhận 37 assertion nội bộ, không phải xác nhận độ chính xác ngoài đời.

## Việc nên làm tiếp

1. Tách rõ script oracle khỏi inference selector; loại mọi phép chọn dùng GT và đổi nhãn đầu ra từ “fixed” sang “oracle candidate coverage”.
2. Duyệt nhãn từng ảnh nhiều lửa bằng ảnh gốc, ghi nguồn/phiên bản người duyệt và định nghĩa khi nào một ảnh có một GT hay nhiều GT; không tự thay điểm bằng đáy box.
3. Tạo gallery có ảnh gốc/crop cùng GT, V4, tile, ứng viên được chọn và sai số; rà thủ công nhóm 20/24 và sáu ảnh tile khó.
4. Chốt selector trên grouped OOF/train-stop với baseline giữ nguyên nếu tín hiệu không đủ; đánh giá lại trên một split chưa dùng để chọn ngưỡng. Báo MAE, mean, median, PCK@25/50, số >100 px, missing, false positive và chi phí suy luận.
5. Giữ các thư mục legacy và checkpoint nền ngoài phạm vi sửa đổi; tách riêng các thay đổi đã có trong working tree trước khi commit.

## Tệp kết quả tham khảo

- `output/v4_large_error_rescue/summary.json`
- `output/v4_region_risk_gate/summary.json`
- `output/v4_ungated_tail_tile_audit/summary.json`
- `output/v4_tile_candidate_retention/final_report.md`
- `output/v4_tile_candidate_retention/final_comparison.csv`
- `output/audit_primary_box.csv`
- `output/v4_region_risk_gate/remaining20_fixed_results.csv`
- `output/v4_large_error_rescue/remaining24_fixed_results.csv`

## Cập nhật thí nghiệm bộ chọn trên 49 ảnh

`tools/benchmark_v4_tail49_blind.py` học rủi ro từng ứng viên và lợi ích khi thay điểm V4 từ dự đoán OOF của 1.767 ảnh. Ngưỡng chọn được khóa trên 442 ảnh train-stop. Hàm chọn chỉ nhận box, điểm, confidence, đặc trưng ngữ cảnh, đồng thuận giữa các lượt và điểm của hai bộ chấm. Việc tính khoảng cách tới nhãn diễn ra sau khi bộ chọn đã trả điểm.

Pool mới giữ các ứng viên theo cụm không gian và dành chỗ cho điểm sát mép tile. `tools/collect_v4_tail49_views.py` tập hợp 590 ứng viên tile 960 và 243 ứng viên từ crop ngữ cảnh 768 cho 49 ảnh. Lượt 768 dùng cùng quy trình trên toàn validation. Lượt bổ sung chỉ thay pool trên 49 ảnh đã biết lỗi, nên dùng để chẩn đoán ảnh hưởng của pool mở rộng. Validation đã được dùng để rà lỗi và chưa có kết quả trên một tập đánh giá độc lập.

| Cấu hình trên 1.300 ảnh validation | Mean (px) | Median (px) | PCK@25 | PCK@50 | Cứu về ≤100 | Lỗi >100 mới | Tổng >100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| V4 640 | 27,65 | 6,93 | 721/894 | 783/894 | 0 | 0 | 49 |
| Bộ chọn mới, pool 768 | 23,99 | 6,90 | 724/894 | 790/894 | 11 | 3 | 41 |
| Bộ chọn mới, thêm tile/crop ở 49 ảnh | 24,09 | 6,90 | 723/894 | 790/894 | 10 | 3 | 42 |

Mean và median tính trên 871 ảnh có điểm. Cả ba lượt có 23 ảnh dương tính thiếu điểm và 36/406 ảnh nền có dự đoán. Bộ chọn chỉ đổi ứng viên trong các ảnh đã có dự đoán nên hai số này giữ nguyên theo thiết kế.

Trên đúng 49 ảnh gốc, lượt 768 đưa mean từ 287,89 xuống 197,88 px và còn 38 lỗi >100 px. Lượt bổ sung đưa mean về 199,62 px và còn 39 lỗi >100 px. Pool bổ sung chứa ứng viên trong 100 px ở 49/49 ảnh theo oracle, song hàm chọn chỉ đưa 10/49 ảnh về ngưỡng đó. Nhóm 25 ảnh từng không bật tile vẫn còn 25/25 lỗi lớn với cả hai lượt.

| Nhóm | Số ảnh về ≤100 px, pool 768 | Số ảnh về ≤100 px, thêm tile/crop |
|---|---:|---:|
| 25 ảnh từng không bật tile | 0/25 | 0/25 |
| 6 ảnh giữ ứng viên tile | 4/6 | 3/6 |
| 8 ảnh xác minh crop | 5/8 | 5/8 |
| 7 ảnh bộ chọn cũ giữ điểm V4 | 2/7 | 2/7 |

Ba lỗi lớn mới là `val_1189` (12,76 → 434,01 px), `val_1268` (14,01 → 147,85 px) và `val_553` (6,41 → 667,78 px). Cả ba do chuyển sang ứng viên toàn ảnh 768. Thử yêu cầu đồng thuận từ ít nhất hai lượt với các chuyển đổi xa sang ứng viên toàn ảnh cho kết quả từng ảnh giống hệt. Quy tắc này được thử sau khi quan sát loại lỗi trên validation, dù ngưỡng vẫn khóa trên train-stop. Chưa chọn cấu hình để thay V4.

Khi chấm riêng các điểm đã chọn theo GT gần nhất trong TXT hiện tại, chỉ 4/49 ảnh có hai tọa độ nhãn phân biệt. Kết quả chẩn đoán với pool bổ sung là 45 → 35 ảnh >100 px theo quy ước này. Không cộng số ca xuống ngưỡng nhờ đổi quy ước nhãn vào kết quả theo benchmark gốc.

Đã chạy đủ ba lệnh trong prompt. Script `fix_v4_remaining20_rescue.py` đã bỏ phần tự ghi nhãn và chấm với nhãn gốc. Bộ chọn thử cũ của script cứu 2/20 ca, mean 190,9 → 190,3 px. Audit tile xác nhận oracle trong 100 px ở 22/25 ca. `quick_test.py` của 3D đạt 37 assertions.

Kết quả lưu tại `output/v4_tail49_blind/summary.json`, `tail49.csv`, `tail49_current_labels.csv` và `guarded/summary.json`.

## Cập nhật nhóm 25 ảnh từng không bật tile

Đã tạo 93 crop quanh phần dưới box với V4 ở 960 px, thu thêm 141 ứng viên. Bộ chọn mới ràng buộc điểm vào hành lang đáy, kiểm tra chồng lấn box và ưu tiên ứng viên đồng thuận với flip. Điểm ở xa chỉ được xét nếu box V4 chạm biên hoặc flip lệch hơn 50 px, kèm xác nhận từ tile. Xác suất sai quá 100 px được học từ dự đoán OOF. Ngưỡng được chọn trên train-stop, với tiêu chí 0 lỗi lớn mới và giữ PCK@25/50.

| Lượt chạy | Mean (px) | Median (px) | PCK@25 | PCK@50 | Số lỗi >100 | Lỗi lớn mới |
|---|---:|---:|---:|---:|---:|---:|
| V4 trên toàn validation | 27,65 | 6,93 | 721/894 | 783/894 | 49 | 0 |
| Bộ chọn mới, pool 768 đồng nhất | 26,07 | 6,90 | 724/894 | 786/894 | 44 | 0 |
| Bộ chọn mới, bổ sung tile/crop trên 25 ảnh | 25,81 | 6,88 | 725/894 | 788/894 | 39 | 0 |
| V4 trên đúng 25 ảnh | 177,88 | 138,13 | 0/25 | 0/25 | 25 | 0 |
| Bộ chọn mới, trên đúng 25 ảnh có tile/crop | 169,64 | 121,54 | 1/25 | 2/25 | 19 | 0 |

Cứu được `val_1047`, `val_223`, `val_262`, `val_293`, `val_299` và `val_38` theo nhãn gốc. Sau lọc hình học, 14/25 ảnh vẫn có ứng viên trong 100 px theo oracle. Trong 19 ảnh còn lỗi, 11 ảnh mất ứng viên tốt sau lọc và 8 ảnh giữ được ứng viên tốt nhưng bộ chọn chưa lấy đúng. Chấm riêng theo GT gần nhất trong TXT hiện tại cho 21 → 15 lỗi >100 px. Có 4/25 ảnh với nhiều tọa độ GT phân biệt trong TXT.

Lượt thử trước khi thêm điều kiện cho bước nhảy trong cùng vùng gây lỗi `val_1131` (7,89 → 229,47 px). Thêm điều kiện điểm chấm cặp cao hơn cho bước nhảy cục bộ trên 100 px, khóa mức 35 trên train-stop, rồi chạy lại đủ 1.300 ảnh. `val_1131`, `val_1189`, `val_1268` và `val_553` giữ nguyên điểm V4. Điều kiện được đề xuất sau khi xem lỗi `val_1131` trên validation nên kết quả chưa xác nhận trên tập độc lập. Mốc dưới 41 chỉ đạt khi cấp thêm tile/crop cho nhóm lỗi đã biết; lượt đồng nhất 768 vẫn còn 44 lỗi. Chưa áp dụng vào pipeline chính.

Kết quả từng ảnh và tổng hợp ở `output/v4_tail25_rescue/`. Lệnh tái lập bằng Python của dự án là `tools/collect_v4_tail25_bottom_views.py`, sau đó `tools/fix_v4_tail25_rescue.py --bottom-crops --tail-risk --local-jump-guard`.

## Thử hành lang đàn hồi, gom cụm TTA và chấm theo instance

Đã thêm hành lang theo chiều cao box, tự neo cho vùng lửa độc lập có đồng thuận, cụm điểm bán kính 25 px, medoid và quy tắc Local Trust. Một lượt nhìn chỉ được tính một phiếu trong cụm. Lượt full và flip ở độ phân giải khác nhau được gộp theo cùng hướng nhìn. Bộ chọn nhận ứng viên đã loại bỏ trường nhãn. Chương trình chốt các dự đoán của cả ba lượt trước khi đọc GT validation để tính sai số và đo oracle.

| Cấu hình | Cứu trong 25 | Cứu trong 49 có lượt bổ sung | >100 toàn validation với pool 768 | >100 toàn validation khi thêm lượt cho 49 | Lỗi lớn mới |
|---|---:|---:|---:|---:|---:|
| Mốc an toàn trước đó, chỉ thêm lượt cho 25 | 6/25 | Chưa chạy mở rộng cả 49 | 44 | 39 khi thêm lượt cho 25 | 0 |
| Hành lang đàn hồi và tự neo | 5/25 | 15/49 | 45 | 39 | 5 |
| Thêm điều kiện xác nhận vùng xa | 5/25 | 14/49 | 45 | 40 | 5 |
| Bật medoid và Local Trust cùng điều kiện vùng xa | 4/25 | 13/49 | 44 | 41 | 5 |
| Thêm xác nhận crop cho bước nhảy >150 px | 3/25 | 8/49 | 49 | 41 | 0 |

Ở cấu hình hành lang đàn hồi, oracle sau lọc tăng từ 14/25 lên 19/25. Bộ chọn đưa 15/49 ảnh gốc xuống ≤100 px, mean nhóm 49 từ 287,89 xuống 177,44 px và median từ 210,92 xuống 121,18 px. Trên toàn validation, mean lượt bổ sung 49 là 25,01 px, median 6,87 px và PCK@25/50 là 723/894 và 787/894. Tổng 39 lỗi gồm 34 lỗi gốc còn lại và 5 lỗi mới (`val_1189`, `val_451`, `val_553`, `val_697`, `val_787`). Các phương án này không đạt điều kiện 0 lỗi mới.

Đã bổ sung phép chấm theo box và instance từ TXT hiện tại. Hàm Hungarian ghép một-một với IoU ≥0,25 và chọn tổng khoảng cách chân lửa thấp nhất trong số các cặp ghép được. Một ảnh vẫn chỉ trả một dự đoán, nên một số GT sẽ không được ghép. Cấu hình hành lang đàn hồi ghép được 42/73 GT trên nhóm 49, so với 41/73 của V4. Mean trên tập cặp ghép lần lượt là 124,80 và 227,53 px. Hai tập cặp ghép có ảnh khác nhau, cần đọc kết quả cùng số GT bỏ sót. Bảng legacy tiếp tục dùng điểm GT gốc, còn phép chấm TXT gần nhất vẫn được lưu riêng.

Các kết quả ở `output/v4_tail25_rescue/elastic/`, gồm CSV cho 25 ảnh, 49 ảnh, toàn validation và phép ghép theo instance. Bài kiểm tra `models/Depth3D_Localizer/quick_test.py` đạt 37/37 assertions.

Thử thêm điều kiện cụm cần có crop, tile và ít nhất một lượt full hoặc flip nếu muốn dịch điểm quá 150 px. Đã khóa lại bộ chọn này trên train-stop, rồi kiểm tra đủ 1.300 ảnh. Điều kiện loại được cả 5 lỗi lớn mới. Với lượt bổ sung 49, mean toàn validation là 24,82 px, median 6,88 px, PCK@25/50 là 726/894 và 789/894. Lượt đồng nhất thiếu crop cho bước nhảy xa và còn 49 lỗi. Lượt bổ sung còn 41 lỗi, chỉ cứu 3/25 và 8/49. Do đó cả hai chưa đạt mục tiêu ít nhất 10/25 và không quá 35 lỗi trên validation. Mốc an toàn trước đó vẫn là 6/25 và 39 lỗi trong lượt bổ sung 25.

Đã đối chiếu lại số lỗi và lỗi mới từ CSV cho đủ 1.300 ảnh ở từng cấu hình. Kết quả xác nhận crop nằm trong `output/v4_tail25_rescue/elastic/corroborated/all_methods/crop_guard/`. Lệnh tái lập dùng `tools/fix_v4_tail25_rescue.py --bottom-crops --tail-risk --local-jump-guard --corroborate-remote --all-methods --verify-distant-crop`.

## Bộ xác minh chấm cặp và hiệu chuẩn quyết định đổi điểm V4

### P0. Giữ nguyên pool 768 và so đặc trưng hình học với ngữ cảnh ảnh

`tools/train_pairwise_verifier.py` huấn luyện GBDT trên 1.767 ảnh OOF, 8.735 cặp V4–ứng viên. Mỗi mô hình có ba đầu ra gồm mức lợi ích kỳ vọng, xác suất đổi từ lỗi ≤100 sang >100 px và xác suất ứng viên gần nhãn đồng thời có box phù hợp. Đặc trưng ngữ cảnh dùng crop quanh box, quanh chân lửa và toàn ảnh cho cả hai vùng. Điểm khu vực lấy hard negatives từ đầu ra V4, bao gồm ứng viên confidence cao không khớp vùng đích và box trên ảnh nền. Nhãn vùng đích chỉ có ý nghĩa theo benchmark một điểm. Tập hiện tại không có nhãn phụ phân biệt đèn, phản xạ và ngọn lửa thứ hai, nên chưa đo precision theo từng loại nhiễu.

442 ảnh train-stop được tách theo nhóm ảnh gần trùng thành 148 ảnh hiệu chuẩn Platt và 294 ảnh chọn ngưỡng. Các nhóm ảnh gần trùng là đại diện gần đúng cho cảnh/clip. Trên phần chọn ngưỡng, Brier score của dự đoán gây hại giảm từ 0,05164 xuống 0,04785 với bản hình học và từ 0,05326 xuống 0,04929 với bản có ngữ cảnh. Cả hai ngưỡng được khóa với 0 lỗi lớn mới trên phần chọn ngưỡng. Sai số 0 trên mẫu hữu hạn không bảo đảm rủi ro bằng 0 trên dữ liệu mới. Giới hạn rủi ro theo nhóm trong `train_stop.json` dùng hiệu chỉnh nhiều ngưỡng trong từng họ policy và phụ thuộc giả định nhóm độc lập.

| Lượt đồng nhất trên 1.300 validation | Mean (px) | Median (px) | PCK@25 | PCK@50 | >100 px | Cứu | Lỗi mới |
|---|---:|---:|---:|---:|---:|---:|---:|
| V4 640 | 27,65 | 6,9347 | 721/894 | 783/894 | 49 | 0 | 0 |
| Mốc an toàn trước đó, pool 768 | 26,07 | 6,9008 | 724/894 | 786/894 | 44 | 5 | 0 |
| P0 hình học | 25,27 | 6,9008 | 725/894 | 787/894 | 45 | 4 | 0 |
| P0 hình học và ngữ cảnh | 26,43 | 6,9347 | 723/894 | 785/894 | 47 | 2 | 0 |

Cả hai bản P0 cứu 0/25 ca ungated. Pool 768 có ứng viên trong 100 px theo oracle ở 43/49 ca lỗi gốc và 21/25 ca ungated. Mean giảm nhưng P0 hình học còn thiếu mốc 25,0 px và 10 ca cứu, còn median thực là 6,9008 px. P0 có ngữ cảnh kém bản hình học trên cùng pool. Các dự đoán đều được lưu trước khi đọc tọa độ GT để chấm. Không kích hoạt theo danh sách 25 hay 49 ảnh.

### P1. Hành lang mềm, nguồn lượt nhìn và độ phủ ROI

Cùng mô hình P0 có ngữ cảnh, khóa riêng hai ngưỡng trên train-stop cho lọc cứng và phạt mềm. Trên validation, lọc cứng còn oracle 42/49 trong 100 px, còn giữ pool và phạt mềm còn 43/49. Điểm cuối của hai policy giống nhau, cùng cứu 2/49, không tạo lỗi mới. Bỏ toàn bộ ứng viên và phiếu full phụ hoặc flip giảm số ca cứu xuống 1/49. Bỏ tile giữ 2/49 trong lượt này. Đây là ablation dùng nguyên mô hình/ngưỡng của P0 với pool bị bớt view, tương ứng với phép đo độ nhạy chứ chưa huấn luyện lại theo từng nguồn.

Đếm sau khi chấm, ROI đúng bằng box V4 chứa GT ở 401/871 ảnh có điểm V4, mở xuống 25% chiều cao cho 802/871. Trong nhóm 49 lỗi lớn, số ROI chứa GT chỉ đổi từ 16 lên 20 ảnh. Độ phủ ROI tăng không chứng minh bộ định vị đã sửa chân lửa.

Chạy thêm một pilot CPU độc lập trên 12 ảnh lấy mẫu theo seed cố định trước khi chấm nhãn. Độ trễ chỉ đo dự đoán YOLO và quy đổi tọa độ. Hai dòng ROI dùng cùng 8 ảnh có box V4, trong đó có 7 ảnh dương tính.

| Lượt CPU | Số ảnh | Oracle ≤100 px trên ảnh dương tính | P50 (ms) | P95 (ms) |
|---|---:|---:|---:|---:|
| Full 960 | 12 | 6/7 | 701 | 1.157 |
| Tile 960 | 12 | 6/7 | 5.679 | 10.456 |
| Crop sát box, 960 | 8 | 2/7 | 784 | 1.539 |
| Crop mở xuống, 960 | 8 | 3/7 | 659 | 1.334 |

Hai crop đều chỉ trả hai điểm top-1 cho bảy ảnh dương tính tại ngưỡng đã đặt. Tile nhiều lần tốn hơn full trong pilot. Cỡ mẫu nhỏ nên chỉ dùng để định hướng đo chi phí, không suy rộng thành benchmark của toàn bộ 1.300 ảnh. P50/P95 của bộ xác minh ở bảng P0 đo trên cache và không bao gồm detector.

### P2. Heatmap cục bộ có xác suất chân lửa nằm trong ROI

`tools/pilot_v4_local_heatmap.py` học heatmap 24×24 và một đầu dự đoán chân lửa có trong ROI từ 1.384 crop OOF trong 8 epoch. Có 1.086 crop dương tính theo điều kiện GT ở trong ROI cùng box phù hợp. Ngưỡng xác suất ROI và bước dịch tối đa được đánh giá trên train-stop; không có cấu hình nào vừa giảm mean vừa giữ PCK và không tạo lỗi lớn mới. Vì vậy policy khóa trả lại điểm V4 ở cả 1.300 ảnh. Đây là một kết quả giữ mốc, không phải thành tích cứu lỗi của heatmap. ROI của pilot chứa GT ở 808/871 ảnh, nhưng chỉ 7/49 ca lỗi lớn, phù hợp với giới hạn của đầu định vị quanh điểm V4 khi điểm gốc đã lệch xa.

### Quyết định và artifact

Chưa có cấu hình mới đạt cùng lúc 10/49 ca cứu, `new100 = 0`, PCK không giảm, mean ≤25,0 px và median ≤6,90 px trên lượt đồng nhất. Giữ mốc an toàn trước đó. Bản P0 hình học giảm mean nhất trong các policy mới nhưng cứu 4/49 và không cứu ca nào trong nhóm 25. Cả ba giai đoạn dùng nhãn gốc để so sánh và giữ bảng oracle cùng bảng instance riêng. Bảng instance P0 thống kê trên 1.297 ảnh có dữ liệu phù hợp hệ tọa độ, có 960 GT. Bản hình học ghép 858 GT so với 855 của V4. Cần đọc mean ghép cùng số GT chưa ghép và số dự đoán dư.

- `output/v4_research_rescue/legacy_benchmark.csv`, `oracle_candidate_coverage.csv`, `multi_instance_matching.csv` lưu ba bảng P0. `predictions.jsonl` ghi kết quả trước chấm và `per_image.csv` ghi sai số sau chấm.
- `output/v4_research_rescue/risk_and_calibration.png`, `risk_coverage.csv`, `reliability.csv` lưu đồ thị và số liệu hiệu chuẩn trên phần khóa ngưỡng. `train_stop.json` ghi policy, phạm vi dò ngưỡng và nhóm của từng phần holdout.
- `output/v4_research_rescue/p1/` lưu ablation lọc, ablation theo nguồn và pilot `crop_latency_pilot.csv`. `output/v4_research_rescue/p2/` lưu pilot heatmap và các bảng đánh giá riêng.

Các lệnh đã chạy theo thứ tự với `D:\LAB\.venv\Scripts\python.exe` gồm `tools/train_pairwise_verifier.py`, `tools/evaluate_unified_verifier.py --split val`, `tools/train_pairwise_verifier.py --stage p1`, `tools/evaluate_unified_verifier.py --split val --stage p1 --save-dir output/v4_research_rescue/p1`, `tools/profile_v4_crop_ablation.py --samples 12` và `tools/pilot_v4_local_heatmap.py`. `models/Depth3D_Localizer/quick_test.py` đạt 37/37 assertions sau các cập nhật mã. Không dùng nhãn test hoặc Gold để huấn luyện, hiệu chuẩn hay chọn ngưỡng.

## BECR. Tinh chỉnh điểm tiếp xúc đáy với bước dịch bị chặn

`tools/v4_bottom_contact_refiner.py` dùng phần thuật toán chi tiết của đề xuất. CSZ giới hạn ngang ±15% độ rộng box quanh điểm V4, dọc từ đáy box trừ 10% chiều cao đến đáy cộng 25%, với `dy ≥ −3 px` và bán kính `min(35 px, 0,25h)`. Trục xuống là trục ảnh. Ứng viên phải có confidence keypoint ≥0,40 và nằm gần một cực đại Sobel cho chuyển tiếp sáng sang tối theo chiều xuống. Bộ chấm kết hợp confidence, gradient chuẩn hóa và phạt độ dịch bằng trọng số 0,55/0,35/0,10. Khi không có ứng viên đủ điểm, giữ nguyên box và điểm V4. Ngưỡng chọn khóa trên 442 ảnh train-stop. Crop 960 dùng fold 0 trên train-stop, cùng model đã tạo cache stop 768, và dùng V4 đóng băng trên validation.

Bất đẳng thức tam giác cho `e_mới ≤ e_gốc + min(35, 0,25h)`. Với cap 35 px, ảnh `e_gốc ≤65 px` được bảo vệ. Dải `(65, 100] px` cần kiểm tra hậu nghiệm. Ví dụ một điểm gốc sai 90 px dịch 20 px xuống, theo hướng ra xa GT, có thể sai 110 px. Gradient và đồng thuận không thay thế được điều kiện khoảng cách. Validation có 803/871 ảnh đang dưới hoặc bằng 65 px, 19/871 ảnh trong dải `(65, 100]`, và 808/871 ảnh có `e_gốc + cap hiệu dụng ≤100 px` khi tính cả trường hợp không có miền dịch hợp lệ.

Trần hình học dùng GT sau suy luận để tính điểm lý tưởng trong giao của CSZ và đĩa bán kính dịch. Có 12/49 ca gốc và 10/25 ca ungated có thể xuống ≤100 px theo trần này. `val_293` từ 140,12 px tốt nhất chỉ tới 113,59 px với cap hiệu dụng 26,53 px. `val_38` có trần 104,79 px vì hướng và hành lang giới hạn hướng về GT. `val_1047` có ứng viên 768 hợp lệ về hình học với lỗi 95,16 px, nhưng ứng viên không đạt điều kiện gradient trong lượt 768.

Lượt cache 768 đồng nhất giảm mean 27,65 → 27,46 px và median 6,93 → 6,41 px, PCK@25/50 lên 722/894 và 785/894. Lỗi >100 vẫn là 49, cứu 0/49, có 0 lỗi lớn mới. Có 405 lần đổi điểm. `val_1178` tăng từ 69,03 lên 96,63 px, minh họa sự khác nhau giữa 0 ca vượt ngưỡng mới và từng dự đoán đều tốt hơn. Kết quả lưu trong `output/v4_bottom_contact/cached_only/`.

Lượt đầy đủ chạy crop 960 khi có mép khả dĩ trong CSZ với Sobel ≥0,12 và cache chưa đạt điểm 0,55. Quy tắc giống nhau cho mỗi ảnh. Hai nhánh khóa `τ=0,45` trên train-stop trước khi chạy validation. Có 493/1.300 ảnh được chạy thêm crop. Độ trễ CPU P50/P95 của nhánh có crop là 0,71/866,22 ms trên cả 1.300 ảnh. Các số này chỉ tính phần tinh chỉnh và crop bổ sung, không gồm tạo pool 768.

| Cấu hình đồng nhất | Mean (px) | Median (px) | PCK@25 | PCK@50 | Lỗi >100 | Cứu / Lỗi mới |
|---|---:|---:|---:|---:|---:|---:|
| V4 640 | 27,649 | 6,935 | 721/894 | 783/894 | 49 | 0 / 0 |
| BECR từ pool 768 | 27,455 | 6,413 | 722/894 | 785/894 | 49 | 0 / 0 |
| BECR với crop 960 theo điều kiện | 27,465 | 6,478 | 723/894 | 786/894 | 48 | 1 / 0 |
| P0 hình học trước đó | 25,269 | 6,901 | 725/894 | 787/894 | 45 | 4 / 0 |

Ca duy nhất được cứu là `val_262`, từ 101,16 xuống 89,10 px, dịch 12,15 px. Mean của nhóm 25 là 178,17 px sau crop, so với 177,88 px của V4. Trong 49 ca gốc, 43 có ứng viên ≤100 px trong pool thô, 2 còn ứng viên sau CSZ + confidence, và 1 sau Sobel. Ngay cả oracle trên pool đã qua Sobel chỉ đạt mean 26,46 px. Điều này định vị giới hạn ở bước giữ ứng viên, đồng thời cho thấy riêng việc chọn lại ngưỡng không đạt mục tiêu ≥8/49 và mean thấp hơn 25,27 px với pool đã đo.

Đã xác minh 1.300 bản ghi dự đoán, 25 ảnh chẩn đoán, toàn bộ bước dịch nằm trong cap và bất đẳng thức tam giác đúng với sai số thực đo. Trong 14 ảnh có điểm dưới ngưỡng nhưng không được chứng nhận bằng cap hiệu dụng, nhánh crop đổi 8 ảnh và không phát sinh lỗi >100 px. Đã đối chiếu trần CSZ bằng tối ưu một chiều độc lập trên 47 miền hợp lệ, lệch tối đa dưới 0,00002 px. Kiểm tra 3D đạt 37/37 assertions. Giữ mốc an toàn trước đó vì BECR chưa đạt tiêu chí nhận.

Báo cáo trong `output/v4_bottom_contact/` gồm `legacy_benchmark.csv`, `oracle_coverage.csv`, `latency.csv`, `per_image.csv` và `ungated25.csv`. Lệnh tái lập là `D:\LAB\.venv\Scripts\python.exe tools/v4_bottom_contact_refiner.py`.

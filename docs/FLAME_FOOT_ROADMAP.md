# Roadmap cải tiến flame_foot

Cập nhật 05/11/2026. Phạm vi là điểm gốc lửa 2D `flame_foot` (`BASE`) trên FireGrounder-V3. Mục tiêu là giảm sai số tọa độ trên cùng ảnh, giữ khả năng phát hiện lửa nhỏ và kiểm soát báo nhầm khi bật dò ô ảnh.

## Mốc để so sánh

Các hàng Gold-200 dưới đây dùng sai số Euclid theo pixel trên ảnh gốc. MAE và P90 tính trên ảnh có điểm. PCK@25 và PCK@50 tính trên đủ 200 ảnh, ảnh bỏ sót tính là trượt. Các hàng thuộc những cấu hình khác nhau nên mỗi mốc phải đi kèm độ phủ.

| Cấu hình Gold-200 | Có điểm | MAE ↓ | P90 ↓ | PCK@25 ↑ | PCK@50 ↑ |
|---|---:|---:|---:|---:|---:|
| V4, box lớn nhất | 196 | 28,30 px | 65,08 px | 156/200 | 174/200 |
| V4, chọn box theo confidence | 196 | 18,56 px | 43,78 px | 161/200 | 178/200 |
| V4, confidence + dò ô ảnh | 200 | **21,06 px** | 45,29 px | 164/200 | 181/200 |
| V4, confidence + dò ô ảnh + ProbPose có điều kiện | 200 | 21,13 px | **41,07 px** | 164/200 | **182/200** |
| V4, confidence + dò ô ảnh có xác minh | 197 | **18,49 px** | 43,50 px | 162/200 | 179/200 |

Dùng **V4 chọn box lớn nhất** làm đối chứng gốc và **V4 confidence + dò ô ảnh** làm đối chứng cho mục tiêu giảm MAE ở độ phủ 200/200. Dùng ProbPose có điều kiện làm đối chứng riêng cho P90. Trong nhóm 197 ảnh được giữ sau xác minh ô ảnh, tọa độ trùng với cấu hình dò ô ảnh trước xác minh. Vì vậy 18,49 px là mốc sàng lọc ở độ phủ 197 ảnh. MAE hiệu chỉnh 19,15 px của báo cáo Kaggle dùng quy tắc giảm mức phạt và được lưu riêng với MAE gốc.

- [Đối chiếu 11 checkpoint](../output/flamefoot_checkpoint_benchmark.json) và [ablation V4](../output/v4_inference_ablation.json)
- [Xác minh ô ảnh](../output/v4_consensus_benchmark.json) và [ProbPose](../output/v4_probpose/benchmark.json)
- [Bản chấm hiệu chỉnh Kaggle](../output/benchmark_scored.json)

## Thứ tự thực hiện

| Bước | Việc cần làm | Đầu ra và điều kiện đi tiếp |
|---|---|---|
| **0. Chốt cách đo** | Đóng băng Gold-200 và các dự đoán đối chứng. Ghi cấu hình chọn box, ngưỡng confidence, kích thước ảnh, checkpoint và danh sách ảnh. Dùng validation để chọn ngưỡng. Chia theo clip, cảnh hoặc camera nếu có metadata. Rà ảnh trùng hoặc gần trùng giữa các tập. Tách tập nền và đếm số ảnh có ít nhất một báo lửa nhầm. | Một bảng có MAE/P90 trên cùng nhóm ảnh, PCK trên toàn bộ ảnh, độ phủ, báo nhầm và độ trễ. Gold-200 đã được xem qua nhiều vòng, nên dùng nó để theo dõi lịch sử và xác nhận quyết định cuối trên một tập còn nguyên, có thể lấy từ dữ liệu nội bộ chưa dùng để tinh chỉnh nếu có. |
| **1. Rà lỗi và đo oracle** | Xem khoảng 30 ca validation. Chia theo box sai, box đúng nhưng chọn nhầm chân lửa, chân lửa bị che hoặc nằm ngoài crop, và nhãn mơ hồ. Rà lại ca lò sưởi, que diêm, phản xạ và các vật sáng theo cùng quy ước BASE. Trên validation, lưu các điểm V4, crop, crop lật ngang và ProbPose cùng box và metadata. Tính oracle bằng cách lấy điểm gần nhãn nhất trên từng ảnh. | Bảng số ca mỗi loại, số ảnh mà tập ứng viên có một điểm đạt 25/50 px và dư địa MAE trên cùng ảnh. Nếu oracle trên validation chỉ cải thiện rất ít, ưu tiên tạo ứng viên tốt hơn ở bước 3. Nếu có dư địa rõ, làm bước 2 trước. |
| **2. Học khi nào nên đổi điểm** | Huấn luyện bộ xếp hạng nhẹ bằng ứng viên từ train và nhãn so sánh sai số. Dùng confidence, độ dịch so với V4 theo chiều dài box, mức đồng thuận của hai lượt crop, vị trí trong box và điểm quality của ProbPose. Giữ V4 trong danh sách ứng viên. Có thể bắt đầu bằng logistic regression hoặc cây nông dự đoán khả năng một ứng viên tốt hơn V4 ít nhất 5 px. Mỗi ảnh chỉ được thay một điểm. | Chọn ngưỡng trên validation. Thử với ngân sách crop cố định và đối chiếu với confidence box ở cùng ngân sách. Đi tiếp nếu MAE giảm trên cùng ảnh mà PCK@25, PCK@50 và độ phủ không giảm. Báo số ca sửa đúng, số ca làm xấu và số crop bổ sung. |
| **3. Thử đầu định vị theo không gian nếu còn thiếu ứng viên** | Nếu oracle thấp hoặc thường xuyên không có ứng viên đúng, thử head tạo 2–3 điểm từ lưới trong crop, theo hướng Spatial-Aware Regression. Một thử nghiệm khác là đầu dự đoán độ lệch quanh điểm V4, có thể học cùng nhãn vị trí tiếp xúc hoặc mask nếu có. Train bằng box chuẩn lẫn box V4, ưu tiên ca có nhiều chân lửa và tách theo cảnh. | So từng thay đổi với bước 2 trên cùng box. Dùng box chuẩn làm chẩn đoán khả năng định vị. Chỉ so mô hình trên box V4 để quyết định hiệu quả thực tế. Lượt RTMPose-t và ProbPose thay mọi điểm đã cho MAE cao hơn V4, nên ưu tiên học nhiều ứng viên hoặc học độ lệch có điều kiện. |
| **4. Kiểm soát nhánh dò ô ảnh** | Tách bài toán xác minh vùng lửa khỏi bài toán chọn tọa độ. Dùng crop có ngữ cảnh xung quanh để phân biệt lửa với phản xạ, đèn và vật màu ấm. Dùng các báo nhầm của V4 từ tập train làm ví dụ khó. Chốt ngưỡng trên validation có ảnh nền và ảnh lửa nhỏ. | Mốc trên mẫu 64 ảnh nền validation là 9/64 cho ảnh đầy đủ, 20/64 khi dò ô thô và 12/64 sau xác minh. Lượt xác minh giữ được 1/3 ca lửa nhỏ cứu đúng trên Gold-200. Mục tiêu là giảm báo nhầm về gần mức 9/64 đồng thời giữ recall lửa nhỏ. Xác nhận lại trên tập nền lớn hơn và so tại cùng mức recall trước khi chọn cấu hình chạy. |

## Việc bắt đầu ngay

1. Rà nhóm **box đúng nhưng điểm sai** trước. Bắt đầu với [ảnh đối chiếu ba ca](../output/v4_keypoint_audit.png). Ở `test_193` và `test_472`, crop và crop lật ngang từng cho sai số dưới 12 px. Ở `test_1152`, cả hai lượt vẫn lệch hơn 220 px. Hai loại lỗi này cần được đếm riêng vì một loại có điểm tốt để chọn, loại kia cần ứng viên mới hoặc duyệt lại nhãn.
2. Tạo bảng oracle trên validation từ bốn nguồn ứng viên và khóa danh sách ảnh trước khi thử bộ chọn. Số đã tính từ file ProbPose hiện có cho **hai** ứng viên V4 và ProbPose trên validation là **15,58 → 13,87 px**, PCK@25 **107 → 109/128** và PCK@50 **114 → 115/128**. Trên nhánh đủ 200 ảnh Gold-200, oracle hai ứng viên là **16,29 px**, **179/200** trong 25 px và **186/200** trong 50 px. Oracle dùng nhãn để chọn điểm và chỉ đo dư địa, còn quyết định mô hình dựa vào validation.
3. Đặt mốc cho lượt ứng viên tiếp theo là **MAE ≤20 px** trên nhóm có dự đoán tương đương đối chứng, giữ **PCK@25 ≥164/200**, **PCK@50 ≥181/200** và độ phủ của nhánh đủ ảnh. Theo dõi riêng mốc **P90 41,07 px** của ProbPose có điều kiện. Đây là các mốc thử nghiệm, còn việc chốt cấu hình cần xem kết quả trên tập xác nhận theo cảnh. Nếu tăng chỉ 1–2 ảnh trên Gold-200, ghi số ca được và mất ở từng ngưỡng trước khi quyết định.

Các nguồn để bắt đầu là [quy ước gán nhãn BASE](KEYPOINT_CONVENTION.md), [script đối chiếu crop và ô ảnh](../tools/benchmark_v4_consensus.py), [script ProbPose](../tools/benchmark_v4_probpose.py) và [script uncertainty](../tools/benchmark_v4_uncertainty.py). Uncertainty hiện có có thể dùng như một đặc trưng của bộ chọn, nhưng trên Gold-200 nó đưa đúng số ca sai trên 50 px vào hàng chờ crop như confidence box, cùng 9/22 ca với ngân sách 49 ảnh.

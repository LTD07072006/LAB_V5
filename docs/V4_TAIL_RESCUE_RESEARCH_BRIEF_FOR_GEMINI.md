# Nghiên cứu để Gemini soạn system prompt cứu lỗi V4

**Dự án:** FireGrounder-V3 · **Phạm vi:** định vị chân lửa 2D · **Rà nguồn:** 19/11/2026

Ưu tiên dùng tài liệu này để thiết kế **bộ xác minh vùng lửa và quyết định có nên đổi điểm V4**. Thí nghiệm nội bộ đã tìm được nhiều ứng viên tốt. Việc nhiều lượt nhìn cùng dự đoán một điểm sai cho thấy chỉ tăng số tile hoặc tăng ngưỡng đồng thuận khó giải quyết vấn đề chính.

## 1. Mốc kết quả cần giữ nguyên khi so sánh

| Lượt đánh giá trên nhãn gốc | Cứu trong 25 ảnh | Lỗi >100 px trên 1.300 ảnh | Lỗi >100 px mới |
|---|---:|---:|---:|
| V4 640 | 0/25 | 49 | 0 |
| Bộ chọn an toàn trước đó, pool 768 đồng nhất | 1/25 | 44 | 0 |
| Cùng bộ chọn, bổ sung tile/crop riêng cho 25 ảnh đã biết lỗi | 6/25 | 39 | 0 |
| Hành lang đàn hồi và tự neo, bổ sung lượt nhìn cho 49 ảnh đã biết lỗi | 5/25 | 39 | 5 |
| Medoid, Local Trust và xác nhận crop cho bước nhảy xa, bổ sung lượt nhìn cho 49 ảnh | 3/25 | 41 | 0 |

- Trên 25 ảnh, mốc an toàn giảm mean từ **177,88 xuống 169,64 px** và median từ **138,13 xuống 121,54 px**. Trong 19 ảnh còn lỗi, 11 ảnh mất ứng viên tốt sau lọc hình học và 8 ảnh vẫn có ứng viên tốt nhưng bộ chọn chưa lấy được.
- Hành lang đàn hồi nâng độ phủ oracle sau lọc từ **14/25 lên 19/25**. Lượt này cứu được **15/49 lỗi gốc**, nhưng tạo thêm 5 lỗi ở `val_1189`, `val_451`, `val_553`, `val_697`, `val_787`. Các mã ảnh dùng để rà lỗi và so sánh, không dùng để điều khiển suy luận.
- Mốc **39 lỗi, 0 mới** đến từ lượt bổ sung ứng viên cho nhóm lỗi đã biết. Mốc so công bằng cho một quy tắc áp dụng đồng nhất trên validation là **44 lỗi, 0 mới**. Mean và median toàn validation tính trên **871** ảnh có điểm. PCK dùng mẫu số **894** ảnh dương tính, gồm **23** ảnh thiếu dự đoán.
- Có **4/25** ảnh với nhiều tọa độ GT phân biệt trong TXT hiện tại. Khi dùng GT gần nhất hay ghép theo instance, báo cáo riêng cạnh kết quả nhãn gốc. Chất lượng điểm và việc chọn đúng nguồn lửa là hai vấn đề khác nhau.

Nguồn nội bộ: [Nhật ký kiểm toán](CODE_AUDIT_PROGRESS_2026-11-19.md) · [Mốc an toàn](../output/v4_tail25_rescue/summary.json) · [Hành lang đàn hồi](../output/v4_tail25_rescue/elastic/summary.json) · [Lượt xác nhận crop](../output/v4_tail25_rescue/elastic/corroborated/all_methods/crop_guard/summary.json)

## 2. Bài báo theo từng nút thắt

### A. Nhiều lượt nhìn cùng chọn nhầm vùng sáng hoặc nguồn lửa khác

**Cheng và cộng sự, *Revisiting RCNN: On Awakening the Classification Power of Faster RCNN*, ECCV 2018.** Decoupled Classification Refinement (DCR) học bộ xác minh riêng từ các false positive khó của detector. Đây là cơ sở cho thí nghiệm giữ V4 làm bộ sinh ứng viên rồi chấm lại crop của **cả vùng V4 và vùng thay thế**, kèm ngữ cảnh toàn ảnh. Dữ liệu huấn luyện nên có phản xạ, đèn, vùng cháy khác và điểm sai trong cùng vùng cháy. Các vùng lửa thật có nhãn đích mơ hồ cần tách khi gán nhãn, tránh đưa tất cả vào lớp nền. DCR đánh giá object detection, chưa đo chân lửa. [Bài ECCV](https://openaccess.thecvf.com/content_ECCV_2018/html/Bowen_Cheng_Revisiting_RCNN_On_ECCV_2018_paper.html)

**Shanmugam và cộng sự, *Better Aggregation in Test-Time Augmentation*, ICCV 2021.** Tác giả phân tích cả hai chiều TTA đổi dự đoán từ sai sang đúng và từ đúng sang sai trên phân loại ảnh. Với V4, đồng thuận giữa tile chồng lấn là một đặc trưng để chấm. Có thể nhóm phiếu theo loại lượt nhìn và nguồn crop, rồi đo lợi ích khi bỏ riêng từng nhóm phiếu. Bài báo không kiểm chứng DBSCAN, medoid 25 px hay giả định các lượt nhìn độc lập trên keypoint. [Bài ICCV](https://openaccess.thecvf.com/content/ICCV2021/html/Shanmugam_Better_Aggregation_in_Test-Time_Augmentation_ICCV_2021_paper.html)

***Detecting Wildfire Smoke Onset from Fixed View Camera Networks*, Sensors 2026.** Bài dùng tập cảnh nền dễ nhầm và đánh giá riêng báo động sai. Có thể lấy cách xây tập hard negatives theo camera/cảnh để rà verifier. Kết quả bài gồm **1,52 phút sau khi cháy bắt đầu** và **0,21 báo động sai mỗi camera mỗi ngày** trên FIgLib. Đây là bài nhận diện khói theo chuỗi ảnh từ camera cố định. Chỉ thử tín hiệu thời gian nếu FireGrounder có video phù hợp. [Bản tạp chí](https://www.mdpi.com/1424-8220/26/19/6020)

### B. Confidence cao nhưng điểm sai, hoặc bộ chọn quá ngại đổi điểm

**Gu và cộng sự, *On the Calibration of Human Pose Estimation*, ICML 2024.** CCNet học hiệu chuẩn confidence keypoint từ đặc trưng của mô hình pose. Áp dụng ý tưởng bằng một đầu nhẹ ước lượng `P(sai số ứng viên ≤ 100 px)`, sau đó đo calibration riêng cho full, flip, tile và crop. Confidence box, confidence keypoint và độ chắc chắn của quyết định đổi ứng viên cần được coi là các đại lượng khác nhau. Bài dùng human pose. [Bài ICML](https://proceedings.mlr.press/v235/gu24a.html)

**Kuzucu và cộng sự, *On Calibration of Object Detectors: Pitfalls, Evaluation and Baselines*, ECCV 2024.** Bài kiểm tra các lỗi thường gặp khi đo calibration và đưa ra baseline Platt scaling, isotonic regression. Thử hiệu chuẩn đầu ra GBDT đang có bằng Platt trước, đo Brier score và reliability plot trên tập hiệu chuẩn tách theo cảnh. Isotonic chỉ nên so khi có đủ mẫu hiệu chuẩn. Kết quả gốc đo detector trên COCO, nên phải kiểm tra lại quan hệ giữa xác suất và lỗi tọa độ trên V4. [Bài ECCV](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/3148_ECCV_2024_paper.php)

**Angelopoulos và cộng sự, *Learn Then Test: Calibrating Predictive Algorithms to Achieve Risk Control*, Annals of Applied Statistics 2025.** Bài đưa ra khung hiệu chuẩn và kiểm tra rủi ro hữu hạn mẫu. Với V4, thử học riêng xác suất **làm hỏng một dự đoán đang đúng**, sau đó lập đường cong tỷ lệ đổi điểm so với số lỗi mới theo ngưỡng. Định nghĩa biến cố cần kiểm soát là `e_v4 ≤ 100` và `e_alt > 100` khi chính sách thực sự đổi điểm. Mốc `new100 = 0` quan sát được trên một split chỉ là tiêu chí nghiệm thu của split đó. Muốn công bố bảo đảm thống kê phải nêu giả định lấy mẫu, mức rủi ro chấp nhận, cỡ mẫu và cách hiệu chỉnh khi thử nhiều policy. [Bài công bố](https://doi.org/10.1214/24-AOAS1998) · [Bản mở](https://arxiv.org/abs/2110.01052)

### C. Mất ứng viên đúng khi lọc hình học, crop thiếu chân lửa hoặc tile chạm biên

**Becker và cộng sự, *When Does Sliced Inference Pay Off? Resolution, Tiling and Dense Fusion for Small Object Detection*, arXiv 11/2026, preprint v4.** Trên VisDrone, full frame phân giải cao thắng tiling ghép box trong thiết lập so sánh của bài. Trên DOTA, SCAHI vượt lượt full tốt nhất **4,3–5,6 điểm mAP50** ở thiết lập 2048 px. SCAHI gộp **đầu ra dense** và dùng trọng số che phủ/mép tile. Nếu V4 chỉ có box và keypoint đã giải mã, có thể thử giữ ứng viên gần biên hoặc đưa khoảng cách tới mép vào verifier. Cần gọi đây là biến thể lấy cảm hứng từ SCAHI. Tách ablation full 960 và tile 960, báo cả chi phí. [Preprint v4](https://arxiv.org/abs/2611.12657v4)

**Akyon và cộng sự, *Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection*, ICIP 2022** và **Yang và cộng sự, *QueryDet*, CVPR 2022.** SAHI cho cách tạo tile chồng lấn và quy đổi về tọa độ ảnh gốc. QueryDet cho nguyên tắc cấp tính toán độ phân giải cao ở nơi có dấu hiệu vật thể nhỏ. Trên V4, dùng chúng cho thí nghiệm giới hạn ngân sách tile và chọn ROI bằng tín hiệu suy luận. Với lửa lớn hoặc nhiều nguồn, giữ đại diện các vùng khác nhau trước khi chấm. Giảm điểm khi vi phạm hành lang đáy để thử thay cho việc loại cứng toàn cụm. Hai bài đánh giá box vật thể nhỏ, chưa kiểm chứng hành lang chân lửa. [SAHI](https://arxiv.org/abs/2202.06934) · [QueryDet](https://openaccess.thecvf.com/content/CVPR2022/html/Yang_QueryDet_Cascaded_Sparse_Query_for_Accelerating_High-Resolution_Small_Object_Detection_CVPR_2022_paper.html)

**Purkrabek và Matas, *ProbPose: A Probabilistic Approach to 2D Human Pose Estimation*, CVPR 2025.** ProbPose tách xác suất keypoint nằm trong crop, phân bố tọa độ và khả năng nhìn thấy. Thử dùng tín hiệu `P(chân lửa nằm trong ROI)` để mở crop xuống hoặc chuyển ROI khi box cắt chân lửa. Chỉ thử đầu dự đoán heatmap cục bộ sau khi xác nhận detector đã chọn đúng vùng. ProbPose đánh giá COCO, CropCOCO và OCHuman. [Bài và mã từ tác giả](https://mirapurkrabek.github.io/ProbPose/)

### D. Nhiều nguồn lửa và đối chứng sát đề tài

**Carion và cộng sự, *End-to-End Object Detection with Transformers*, ECCV 2020.** DETR dùng bipartite matching để mỗi dự đoán ghép một đối tượng khi học. Có thể vận dụng phép ghép một-một khi chấm đa nguồn lửa, với chi phí và điều kiện hợp lệ công bố trước. Báo số GT ghép được, GT bỏ sót, dự đoán dư và sai số trên cặp ghép. Với đầu ra một điểm/ảnh, báo riêng bài toán chọn nguồn chính và giữ benchmark điểm gốc. Đây là giao thức đánh giá đề xuất cho dự án. [Bài ECCV](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/832_ECCV_2020_paper.php)

**Tao và cộng sự, DDAF, *A deep learning-based dynamic deformable adaptive framework for locating the root region of the dynamic flames*, PLOS ONE 2024.** Đối chứng trực tiếp nhất về ý nghĩa vùng gốc lửa. DDAF suy ra vùng gốc từ box bằng hình học. Bài gốc không có benchmark PCK@25/50 FlameFoot hoặc giao thức *Nearest Valid Fire Base*. Trên test **Home-Fire** nội bộ, bản DDAF tái hiện epoch 60 đạt mAP50 box **84,22%** so với **83,39%** của V4, nhưng mean chân lửa theo Eq. 9 là **95,99 so với 37,64 px**. PCK@25 lần lượt **345/852 và 624/852**. Chú thích rõ đây là hai checkpoint trên cùng Home-Fire. [Bài PLOS](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0301839) · [Benchmark tái hiện](../DDAF_Reproduction/results/kaggle_60ep/ddaf_comparison/benchmark_test/benchmark.json)

**Dai và cộng sự, *FireDet: A framework for precise detection and localization of small-scale fire*, Fire Safety Journal 2026.** Bài gần đề tài ở lửa nhỏ và định vị, gồm detector FSDNet, bộ dữ liệu và định vị stereo có calibration. Dùng làm đối chứng phạm vi 3D và nguồn ca lửa nhỏ nếu phù hợp dữ liệu. Bài dùng hai camera nên chỉ số stereo không so trực tiếp với lỗi pixel từ một ảnh V4. [DOI](https://doi.org/10.1016/j.firesaf.2026.104737) · [Trang nhóm tác giả](https://smoke.ustc.edu.cn/publications/12/)

## 3. Thứ tự thí nghiệm để đưa vào system prompt

| Ưu tiên | Thử nghiệm | Điều cần đo |
|---|---|---|
| P0 | **Verifier chấm cặp V4 và ứng viên.** Giữ checkpoint và pool cố định. So GBDT hiện có với GBDT thêm đặc trưng hai crop có ngữ cảnh, sau đó mới thử head CNN nhỏ dùng trọng số chung. Huấn luyện trên dự đoán OOF, gồm hard negatives và các ca đổi sai trong cùng ảnh. | Trên cùng pool, bộ chọn tìm đúng vùng nhiều hơn bao nhiêu. Báo tỷ lệ đổi, số cứu, `new100`, sai số tăng mạnh nhất và nhầm phản xạ/vùng sáng. |
| P0 | **Hiệu chuẩn quyết định đổi điểm.** Dùng hai score riêng cho lợi ích dự kiến và nguy cơ làm hỏng điểm gốc. Giữ V4 khi bằng chứng yếu. Huấn luyện và chọn ngưỡng theo các cảnh tách nhau, với loại view và số lượng ứng viên tương ứng với lúc đánh giá. | Đường cong tỷ lệ đổi–rủi ro, `new100`, mean, median, PCK@25/50, số >100, ảnh thiếu điểm và FP nền. Giá trị Brier/calibration dùng để kiểm tra chất lượng xác suất. |
| P1 | **Giữ ứng viên theo vùng, làm mềm hành lang đáy.** So lọc cứng, giữ ứng viên theo vùng có phạt hình học, và crop mở xuống trên cùng box. Tách full 960 khỏi tile 960 và dùng cùng ngân sách khi so bộ lọc. | Độ phủ oracle trước/sau lọc, tỷ lệ GT nằm trong ROI, số ứng viên, số crop, độ trễ P50/P95, số ca cứu thật. Giữ bảng riêng cho 11 ca mất ứng viên và 8 ca xếp hạng sai. |
| P1 | **Gộp theo nhóm lượt nhìn.** So confidence, phiếu theo loại view, và verifier dùng view + hình ảnh. Giữ các cụm khác vùng độc lập, đo ảnh hưởng khi bỏ từng loại view. | Đếm bao nhiêu ca nhiều view đồng thuận vào điểm sai. Theo dõi từ bước gộp cụm đến điểm cuối. |
| P2 | **Đầu định vị cục bộ và đánh giá đa nguồn.** Chỉ thử head heatmap/xác suất trong ROI sau phép đo mức độ GT nằm trong crop. Rà nhãn đa nguồn theo ảnh gốc rồi thử phép ghép một-một ở bảng phụ. | Sai số trong cùng vùng lửa, tỷ lệ ra ngoài ROI, mẫu số GT hợp lệ, recall instance, dự đoán dư và GT bỏ sót. |

**Cách diễn giải.** Tiêu chí chính vẫn là cứu nhiều ca >100 px, giảm mean và giữ PCK@25/50 với `new100 = 0` trên lượt kiểm chứng. Các đích `≥10/25` và `≤35/1.300` là mục tiêu thí nghiệm. Nếu không đạt, báo số liệu và giữ mốc an toàn trước đó. Dùng validation cũ để phân tích ca, sau đó chốt bằng tập độc lập theo cảnh/clip khi có. Chạy riêng lượt bổ sung ứng viên theo danh sách lỗi để đo tiềm năng. Mọi kết luận triển khai dựa trên lượt chạy cùng quy tắc sinh ứng viên cho cả tập.

## 4. Đoạn yêu cầu gửi kèm file cho Gemini

> Dùng file này làm nguồn để viết một system prompt cho agent triển khai nghiên cứu cứu lỗi đuôi V4. Trả về system prompt tiếng Việt có phạm vi, giả thuyết, thay đổi được phép, thứ tự thí nghiệm, tiêu chí chấp nhận và artifact cần xuất. Ưu tiên verifier chấm cặp và hiệu chuẩn nguy cơ đổi điểm trước khi thay detector. Ghi từng số liệu kèm dataset và nguồn paper hoặc file kết quả nội bộ. Đánh dấu preprint và các suy luận chuyển sang FlameFoot. Giữ nguyên checkpoint gốc, thư mục legacy và nhãn benchmark. Trong suy luận, cấm đọc GT, tên/mã ảnh làm tín hiệu chọn, hoặc dùng danh sách ảnh lỗi để kích hoạt chế độ được báo là triển khai. Học từ OOF, khóa ngưỡng trên train-stop theo cảnh, xuất dự đoán trước khi chấm GT. Báo đồng thời số ca cứu, lỗi lớn mới, mean, median, PCK@25/50, số thiếu điểm, FP nền và độ trễ. Để bảng legacy, độ phủ oracle và bảng đa instance tách nhau. Yêu cầu có hành vi giữ điểm V4 khi không đủ bằng chứng. Nếu nhắc DDAF, tách bài gốc khỏi bản tái hiện Home-Fire. Dùng `D:\LAB\.venv\Scripts\python.exe` và yêu cầu kiểm tra 3D 37/37 assertions sau khi thực hiện thay đổi.

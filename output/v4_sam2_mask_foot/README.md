# Thử nghiệm SAM2 mask hỗ trợ flame_foot trên V4

## Phạm vi

- Giữ nguyên V4 detector/keypoint checkpoint; dùng box V4 làm prompt box cho SAM2. Không sửa trọng số V4.
- Dùng SAM2.1 Hiera Tiny (`facebook/sam2.1-hiera-tiny`, Apache-2.0) chỉ để tạo mask.
- Cache train hiện có 242 box V4 có nhãn điểm; 240 mẫu có keypoint V4 dự đoán để train residual head. Chia train 192 fit / 48 stop.
- Validation có 871/894 ảnh có điểm V4 đầu ra. So sánh trên cùng 871 ảnh. Test split không được mở.
- Head nhận RGB + mask + heatmap điểm V4, dự đoán residual từ V4 tới GT. Hệ số blend được chọn chỉ trên 48 train-stop ảnh.

## Benchmark validation

| Phương pháp | MAE (px) | Median (px) | P90 (px) | PCK@5 | PCK@25 | PCK@50 |
|---|---:|---:|---:|---:|---:|---:|
| V4 cố định | 27.65 | 6.93 | 50.61 | 343/871 | 721/871 | 783/871 |
| Điểm đáy mask, tail 3% | 30.04 | 8.25 | 53.15 | 283/871 | 689/871 | 774/871 |
| Head RGB+mask dự đoán điểm trực tiếp | 42.51 | 19.96 | 83.73 | 98/871 | 508/871 | 691/871 |
| Head residual RGB+mask, không blend | 28.98 | 8.39 | 51.10 | 277/871 | 705/871 | 781/871 |
| V4 + residual head, alpha chọn từ train-stop | 27.66 | 7.23 | 48.89 | 331/871 | 724/871 | 784/871 |

Kết luận: thử nghiệm hiện tại chưa chứng minh mask giúp giảm lỗi tổng thể. Fusion có PCK@25 tăng 3 ảnh và PCK@50 tăng 1 ảnh, nhưng MAE xấu hơn 0.01 px, median xấu hơn 0.29 px, PCK@5 giảm 12 ảnh. Chưa nên thay V4 bằng head này. Mask-bottom và head trực tiếp đều kém V4 rõ hơn.

## Output

- `benchmark.json`: heuristic đáy mask và head trực tiếp.
- `residual_benchmark.json`: head residual, blend chọn trên train-stop, paired rescue/harm counts.
- `fusion_sweep_validation.json`: quét alpha trên validation để phân tích độ nhạy; kết quả này đã dùng validation để chọn alpha và chỉ mang tính khám phá.
- `per_image.csv`, `residual_per_image.csv`: sai số theo ảnh.
- `review_worst24.png`: overlay mask/điểm của 24 ca head trực tiếp sai nhất. Mask xanh, GT đỏ, V4 xanh dương, head vàng.
- `mask_foot_head.pt`, `mask_residual_head.pt`: checkpoint head phụ; không ghi đè checkpoint V4.
- `cache/train`, `cache/val`: crop RGB-mask và metadata để chạy lại head mà không gọi SAM2 lại.

## Chạy lại

```powershell
D:\LAB\.venv\Scripts\python.exe D:\LAB\FireGrounder-V3\output\v4_sam2_mask_foot\mask_guided_foot.py --cache both --train-eval
D:\LAB\.venv\Scripts\python.exe D:\LAB\FireGrounder-V3\output\v4_sam2_mask_foot\mask_guided_foot.py --attach-train-v4
D:\LAB\.venv\Scripts\python.exe D:\LAB\FireGrounder-V3\output\v4_sam2_mask_foot\mask_guided_foot.py --residual-eval
```

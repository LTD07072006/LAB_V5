import os
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, Image, HRFlowable
)
from reportlab.graphics.shapes import Drawing, Rect, String, Line
from PIL import Image as PILImage

ROOT = r'D:\LAB\FireGrounder-V3'
OUT = os.path.join(ROOT, 'output', 'pdf', 'FireGrounder-V3_Bao-cao-tuan_2026-11-20_den-27.pdf')
os.makedirs(os.path.dirname(OUT), exist_ok=True)

IMG_AUTO_VAL1 = os.path.join(ROOT, 'output', 'auto_annotate_benchmark', 'vis', 'auto_val_1.jpg')
IMG_V4_BATCH = os.path.join(ROOT, 'output', 'kaggle_run4_v7_results', 'runs', 'v4_targeted', 'val_batch0_pred.jpg')
IMG_V4_CURVES = os.path.join(ROOT, 'output', 'kaggle_run4_v7_results', 'runs', 'v4_targeted', 'results.png')
IMG_MESH_DEMO = r'D:\LAB\SAM_Experiment\output\ray_mesh_refinement\demo.png'
IMG_REAL_3D_1 = os.path.join(ROOT, 'output', 'verify_real_3d', 'pred_val_96.jpg')
IMG_REAL_3D_2 = os.path.join(ROOT, 'output', 'test_step2_cli', 'pred_val_1.jpg')

pdfmetrics.registerFont(TTFont('Arial', r'C:\Windows\Fonts\arial.ttf'))
pdfmetrics.registerFont(TTFont('Arial-Bold', r'C:\Windows\Fonts\arialbd.ttf'))
pdfmetrics.registerFont(TTFont('Arial-Italic', r'C:\Windows\Fonts\ariali.ttf'))
pdfmetrics.registerFontFamily('Arial', normal='Arial', bold='Arial-Bold', italic='Arial-Italic', boldItalic='Arial-Bold')

NAVY = colors.HexColor('#14263D')
BLUE = colors.HexColor('#1769AA')
CYAN = colors.HexColor('#DCEFFA')
PALE = colors.HexColor('#F2F6FA')
GRID = colors.HexColor('#D6DEE7')
INK = colors.HexColor('#263445')
MUTED = colors.HexColor('#5C6B7A')
GREEN = colors.HexColor('#1F7A5A')
AMBER = colors.HexColor('#C27803')
RED = colors.HexColor('#A63838')
WHITE = colors.white

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='TitleX', fontName='Arial-Bold', fontSize=22, leading=26, textColor=NAVY, spaceAfter=4))
styles.add(ParagraphStyle(name='SubX', fontName='Arial', fontSize=10.0, leading=13.5, textColor=MUTED, spaceAfter=6))
styles.add(ParagraphStyle(name='H1X', fontName='Arial-Bold', fontSize=14.8, leading=17.5, textColor=NAVY, spaceBefore=0, spaceAfter=6))
styles.add(ParagraphStyle(name='H2X', fontName='Arial-Bold', fontSize=10.0, leading=12.5, textColor=BLUE, spaceBefore=4, spaceAfter=3))
styles.add(ParagraphStyle(name='BodyX', fontName='Arial', fontSize=8.3, leading=11.2, textColor=INK, spaceAfter=4))
styles.add(ParagraphStyle(name='SmallX', fontName='Arial', fontSize=7.1, leading=9.1, textColor=INK, spaceAfter=2))
styles.add(ParagraphStyle(name='TinyX', fontName='Arial', fontSize=6.35, leading=8.0, textColor=INK))
styles.add(ParagraphStyle(name='CellHead', fontName='Arial-Bold', fontSize=7.1, leading=8.8, textColor=WHITE))
styles.add(ParagraphStyle(name='CaptionX', fontName='Arial-Italic', fontSize=7.1, leading=9.0, textColor=MUTED, alignment=TA_CENTER, spaceBefore=2, spaceAfter=2))
styles.add(ParagraphStyle(name='CallX', fontName='Arial-Bold', fontSize=8.8, leading=11.8, textColor=NAVY))
styles.add(ParagraphStyle(name='FootX', fontName='Arial', fontSize=6.2, leading=7.5, textColor=MUTED))


def P(text, style='BodyX'):
    return Paragraph(text, styles[style])


def cell(text, style='SmallX'):
    return Paragraph(text, styles[style])


def table(data, widths, header=True, padd=4):
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0, hAlign='LEFT')
    cmds = [
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('LEFTPADDING', (0, 0), (-1, -1), padd),
        ('RIGHTPADDING', (0, 0), (-1, -1), padd),
        ('TOPPADDING', (0, 0), (-1, -1), padd),
        ('BOTTOMPADDING', (0, 0), (-1, -1), padd),
        ('GRID', (0, 0), (-1, -1), 0.35, GRID),
        ('TEXTCOLOR', (0, 0), (-1, -1), INK),
    ]
    if header:
        cmds += [('BACKGROUND', (0, 0), (-1, 0), NAVY), ('TEXTCOLOR', (0, 0), (-1, 0), WHITE)]
        for r in range(1, len(data)):
            if r % 2 == 0:
                cmds.append(('BACKGROUND', (0, r), (-1, r), PALE))
    t.setStyle(TableStyle(cmds))
    return t


def callout(text):
    t = Table([[Paragraph(text, styles['CallX'])]], colWidths=[268 * mm], hAlign='LEFT')
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), CYAN),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('BOX', (0, 0), (-1, -1), 0.6, BLUE),
    ]))
    return t


def fit_image(path, maxw, maxh):
    im = PILImage.open(path)
    w, h = im.size
    ratio = min(maxw / w, maxh / h)
    return Image(path, width=w * ratio, height=h * ratio)


def hbar_chart(title, items, max_val, unit, width_mm=265, height_mm=44):
    """Draw a clean horizontal bar chart in ReportLab."""
    w = width_mm * mm
    h = height_mm * mm
    d = Drawing(w, h)
    d.add(Rect(0, 0, w, h, fillColor=PALE, strokeColor=GRID, strokeWidth=0.5))
    d.add(String(8, h - 13, title, fontName='Arial-Bold', fontSize=8.2, fillColor=NAVY))

    n = len(items)
    top_y = h - 22
    bot_y = 6
    row_h = (top_y - bot_y) / max(n, 1)
    label_w = 68 * mm
    val_w = 28 * mm
    bar_max_w = w - label_w - val_w - 10

    for i, (label, val, col, note) in enumerate(items):
        cy = top_y - i * row_h - row_h * 0.72
        bh = min(row_h * 0.56, 11)
        d.add(String(8, cy + 2, label, fontName='Arial', fontSize=7.0, fillColor=INK))
        bw = max(2.0, (val / max_val) * bar_max_w)
        d.add(Rect(label_w, cy, bw, bh, fillColor=col, strokeWidth=0))
        d.add(String(label_w + bw + 4, cy + 2, f'{val:.2f} {unit} {note}', fontName='Arial-Bold', fontSize=6.8, fillColor=NAVY))
    return d


def header_footer(canvas, doc):
    canvas.saveState()
    W, H = landscape(A4)
    canvas.setFillColor(NAVY)
    canvas.rect(0, H - 8 * mm, W, 8 * mm, stroke=0, fill=1)
    canvas.setFont('Arial-Bold', 7.4)
    canvas.setFillColor(WHITE)
    canvas.drawString(14 * mm, H - 5.5 * mm, 'FireGrounder-V3 | Flame-foot & 3D Localization')
    canvas.setFont('Arial', 7.0)
    canvas.drawRightString(W - 14 * mm, H - 5.5 * mm, 'BÁO CÁO TUẦN 20–27/11/2026 · 2D, 3D, Benchmark & Đối chiếu bài báo')
    canvas.setStrokeColor(GRID)
    canvas.line(14 * mm, 10 * mm, W - 14 * mm, 10 * mm)
    canvas.setFillColor(MUTED)
    canvas.setFont('Arial', 6.7)
    canvas.drawString(14 * mm, 6.3 * mm, 'FireGrounder-V3 + SAM_Experiment | Nội bộ - tổng hợp kết quả thực nghiệm')
    canvas.drawRightString(W - 14 * mm, 6.3 * mm, f'{doc.page}')
    canvas.restoreState()


doc = SimpleDocTemplate(
    OUT,
    pagesize=landscape(A4),
    rightMargin=14 * mm,
    leftMargin=14 * mm,
    topMargin=13 * mm,
    bottomMargin=13 * mm,
    title='Báo cáo tuần FireGrounder-V3 2D và 3D - 20 đến 27/11/2026',
    author='FireGrounder-V3'
)
story = []

# ==============================================================================
# PAGE 1 - EXECUTIVE SUMMARY & TIMELINE
# ==============================================================================
story += [
    Spacer(1, 2 * mm),
    P('FireGrounder-V3 | Flame-foot & Monocular 3D', 'SubX'),
    P('Báo cáo tuần 20–27/11/2026: Bài toán 2D, 3D, Benchmark & Đối chiếu bài báo', 'TitleX'),
    P('Phạm vi tổng hợp: 2D (Validation 1.300 ảnh, Gold-200, Auto-Annotate 894 ảnh) &amp; 3D (Room Mesh 92 frame + CCTV không Mesh 92 frame)', 'SubX'),
    HRFlowable(width='100%', thickness=1.2, color=BLUE, spaceBefore=1, spaceAfter=7),
    P('Kết luận điều hành', 'H1X'),
]

summary = [
    [cell('NHÁNH / BÀI TOÁN', 'CellHead'), cell('KẾT QUẢ CHÍNH TRONG TUẦN (20–27/11)', 'CellHead'), cell('Ý NGHĨA &amp; GIỚI HẠN', 'CellHead')],
    [cell('<b>2D · Dual-View P0 + BECR</b>'),
     cell('Validation 1.300 ảnh (894 dương tính): mean giảm <b>27,65 → 24,20 px</b>; median <b>6,93 → 6,20 px</b>; PCK@25 <b>721 → 731/894</b>; lỗi &gt;100 px <b>49 → 44</b> (cứu 5 ca, new100=0).'),
     cell('Cải thiện rõ ở đuôi lỗi nhờ kết hợp ảnh gốc + lật ngang (full+flip 768) và tinh chỉnh BECR; vẫn là đánh giá trên validation.')],
    [cell('<b>2D · Run 4 v7 (v4_targeted)</b>'),
     cell('Train 768px + 350 hard negatives FASDD_CV: Pose mAP50 <b>0,913</b>. Trên Gold-200 đạt Recall cao nhất <b>94,5% (189/200)</b> (V3 92,0%, Baseline 90,5%); V3 Dual-View đạt <b>100% (200/200)</b>.'),
     cell('V4 mạnh về phát hiện (recall), nhưng MAE Gold-200 là 27,85 px so với V3 là 23,23 px (CleanMAE 26,09 vs 16,47 px).')],
    [cell('<b>3D · Có Room Mesh (SAM)</b>'),
     cell('Trên 92 frame test thấy lửa: Adaptive Pixel + Temporal + CAD Contour Pose đưa sai số <code>camera_estimated</code> từ <b>0,275 m → 0,181 m</b> (P95 0,402 m, <b>95,7% ≤ 50 cm</b>). Bản V4-768 tích hợp đạt <b>0,220 m</b>, 0 lỗi &gt;1 m.'),
     cell('Độ chính xác cao khi có CAD/mesh phòng; nhưng thực tế nhiều CCTV không có sẵn mesh 3D chi tiết.')],
    [cell('<b>3D · CCTV không Mesh (Mới)</b>'),
     cell('<b>Pure Geometry + Lifting Head</b>: mean <b>0,343 m</b>, median <b>0,276 m</b>, P95 <b>0,725 m</b>, <b>100% ≤ 1 m</b> (sàn 0,306 m, vật cao 0,426 m), độ trễ <b>0,29 ms</b> CPU — vượt xa zero-shot DAv2-Metric (7,493 m).'),
     cell('Mở khóa định vị 3D không cần room mesh; hiện cần biết trước pitch/height camera (auto-tilt thử nghiệm còn lệch 1,48° / 1,63 m).')],
]
story += [table(summary, [38 * mm, 128 * mm, 102 * mm], padd=4.5), Spacer(1, 5)]
story += [callout('Thông điệp trọng tâm: Tuần 20–27/11 đã khép lại bài toán 2D Dual-View/Run 4 v7, đẩy 3D Room-Mesh xuống 0,181 m, và mở ra nhánh CCTV 3D không cần Mesh đạt 0,343 m (100% ≤ 1 m) với độ trễ &lt;0,3 ms.'), Spacer(1, 5)]

story += [P('Nhịp công việc theo ngày (20–27/11/2026)', 'H2X')]
timeline = [
    [cell('Ngày', 'CellHead'), cell('Hoạt động và artifact đã lưu', 'CellHead')],
    [cell('<b>20/11</b>'), cell('Xuất 2 PDF báo cáo tuần kỳ trước; chạy 3D <code>adaptive_pixel</code> (0,275→0,239 m), <code>temporal_fusion</code> (→0,230 m), <code>reprojection_2d</code> (7,58 px) &amp; <code>reprojection_jump</code>.')],
    [cell('<b>21/11</b>'), cell('Chạy <code>cad_contour_pose</code> (giảm mean 3D xuống <b>0,181 m</b>, 95,7% ≤ 50 cm) và <code>temporal_box_verification</code> trong <code>SAM_Experiment</code>.')],
    [cell('<b>22/11</b>'), cell('Thử nghiệm 46 script 2D (Dual-View consensus, BECR, 1D gradient snapping, saliency priors) → <code>p0_dual_view_becr</code> đạt 24,20 px; cập nhật <code>pipeline.py</code> &amp; <code>quick_test.py</code>.')],
    [cell('<b>23/11</b>'), cell('Chạy benchmark tự động gán nhãn chân lửa <code>auto_annotate_fire_base.py</code> trên 894 ảnh (M2 đạt 27,53 px so với M0 naive 31,39 px).')],
    [cell('<b>25/11</b>'), cell('Tổng hợp Kaggle Run 4 v7 (<code>v4_targeted</code>), benchmark Gold-200, tích hợp V4-768 vào 3D (0,220 m); thử zero-shot <code>DAv2-Metric</code> (7,49 m) &amp; <code>cctv_height_only</code> (5,14 m).')],
    [cell('<b>26/11</b>'), cell('Xây dựng <code>cctv_geometry_3d.py</code> + huấn luyện <code>cctv_lifting_head.npz</code> đạt <b>0,343 m (100% ≤ 1 m)</b>; thử nghiệm <code>auto_tilt</code>, <code>GeoCalib</code> và <code>horizon_vp</code>.')],
]
story += [table(timeline, [22 * mm, 246 * mm], padd=3.2), PageBreak()]

# ==============================================================================
# PAGE 2 - 2D BENCHMARKS
# ==============================================================================
story += [
    P('1. Bài toán 2D | Dual-View, Run 4 v7, Auto-Annotate &amp; Gold-200', 'H1X'),
    P('Đánh giá trên 3 bộ: (1) Validation 1.300 ảnh (894 dương tính), (2) Gold-200 (200 ảnh chuẩn hóa), và (3) Auto-Annotate 894 ảnh (897 instances).', 'BodyX'),
    P('A. Validation 1.300 ảnh — Cải thiện bằng Dual-View P0 &amp; BECR (22/11)', 'H2X'),
]
t2d_val = [
    [cell('Cấu hình', 'CellHead'), cell('Scored / Pos', 'CellHead'), cell('Mean px', 'CellHead'), cell('Median px', 'CellHead'), cell('PCK@25', 'CellHead'), cell('PCK@50', 'CellHead'), cell('&gt;100 px (Cứu / Mới)', 'CellHead')],
    [cell('Baseline V4'), cell('871 / 894'), cell('27,65'), cell('6,93'), cell('721 / 894'), cell('783 / 894'), cell('49 (0 / 0)')],
    [cell('P0 Dual-View (full+flip 768)'), cell('875 / 894'), cell('24,42'), cell('6,79'), cell('730 / 894'), cell('792 / 894'), cell('44 (5 / 0)')],
    [cell('<b>P0 Dual-View + BECR</b>'), cell('<b>875 / 894</b>'), cell('<b>24,20</b>'), cell('<b>6,20</b>'), cell('<b>731 / 894</b>'), cell('<b>794 / 894</b>'), cell('<b>44 (5 / 0)</b>')],
]
story += [table(t2d_val, [56 * mm, 25 * mm, 24 * mm, 24 * mm, 28 * mm, 28 * mm, 83 * mm], padd=3.5), Spacer(1, 4)]

story += [P('B. Gold-200 — So sánh Baseline, V3, Run 4 v7 (V4 Targeted) &amp; Dual-View (25/11)', 'H2X')]
t2d_gold = [
    [cell('Mô hình / Cấu hình', 'CellHead'), cell('Recall (Det/200)', 'CellHead'), cell('MAE px', 'CellHead'), cell('Median px', 'CellHead'), cell('PCK@10', 'CellHead'), cell('PCK@25', 'CellHead'), cell('PCK@50', 'CellHead'), cell('Ghi chú', 'CellHead')],
    [cell('1. Baseline'), cell('90,5% (181)'), cell('38,12'), cell('11,61'), cell('44,8%'), cell('72,9%'), cell('83,4%'), cell('CleanMAE 35,58 px')],
    [cell('2. V3 (Primary 768)'), cell('92,0% (184)'), cell('23,23'), cell('<b>5,47</b>'), cell('65,8%'), cell('83,2%'), cell('90,2%'), cell('CleanMAE <b>16,47 px</b> (tốt nhất về độ lệch)')],
    [cell('3. V4 Targeted (Run 4 v7)'), cell('<b>94,5% (189)</b>'), cell('27,85'), cell('6,76'), cell('64,0%'), cell('80,4%'), cell('87,3%'), cell('+350 FASDD_CV; Val Pose mAP50 0,913')],
    [cell('4. V3 Dual-View (full+flip 768)'), cell('<b>100,0% (200)</b>'), cell('21,39'), cell('6,22'), cell('<b>68,5%</b>'), cell('<b>86,0%</b>'), cell('<b>91,0%</b>'), cell('12 ca &gt;100 px; không bỏ sót ảnh nào')],
    [cell('5. V4 Dual-View (full+flip 768)'), cell('99,0% (198)'), cell('<b>20,76</b>'), cell('6,37'), cell('66,2%'), cell('84,8%'), cell('89,4%'), cell('12 ca &gt;100 px; MAE thấp nhất Gold-200')],
]
story += [table(t2d_gold, [54 * mm, 28 * mm, 20 * mm, 22 * mm, 19 * mm, 19 * mm, 19 * mm, 87 * mm], padd=3.2), Spacer(1, 4)]

chart_2d = hbar_chart(
    'So sánh MAE 2D (px - thấp hơn là tốt hơn) trên Gold-200 & Auto-Annotate',
    [
        ('Auto-Annotate M0 (Naive Box Bottom)', 31.39, MUTED, '(897 inst)'),
        ('Auto-Annotate M2 (Adaptive Mask+Prior)', 27.53, BLUE, '(897 inst)'),
        ('Gold-200 · Baseline', 38.12, RED, '(Recall 90.5%)'),
        ('Gold-200 · V4 Targeted (Run 4 v7)', 27.85, AMBER, '(Recall 94.5%)'),
        ('Gold-200 · V3 (Primary)', 23.23, BLUE, '(Recall 92.0%)'),
        ('Gold-200 · V4 Dual-View (full+flip)', 20.76, GREEN, '(Recall 99.0%)'),
    ],
    max_val=42.0,
    unit='px',
    width_mm=268,
    height_mm=43
)
story += [chart_2d, PageBreak()]

# ==============================================================================
# PAGE 3 - 2D DEMO IMAGES
# ==============================================================================
story += [
    P('2. Demo ảnh 2D | Auto-Annotate, Validation Prediction &amp; Run 4 v7 Curves', 'H1X'),
    P('Minh họa trực quan đầu ra 2D từ các script chạy trong tuần: gán nhãn tự động chân lửa (23/11) và dự đoán + đường cong huấn luyện Run 4 v7 (25/11).', 'BodyX'),
]

demo_2d_row = [[
    fit_image(IMG_AUTO_VAL1, 130 * mm, 66 * mm),
    fit_image(IMG_V4_BATCH, 130 * mm, 66 * mm),
]]
t_img2d = Table(demo_2d_row, colWidths=[134 * mm, 134 * mm], hAlign='LEFT')
t_img2d.setStyle(TableStyle([
    ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
    ('LEFTPADDING', (0, 0), (-1, -1), 2),
    ('RIGHTPADDING', (0, 0), (-1, -1), 2),
]))
story += [
    t_img2d,
    Table([[
        P('Trái: Auto-Annotate (auto_val_1.jpg) — so sánh M0/M1/M2 ước lượng chân lửa không cần nhãn tay.', 'CaptionX'),
        P('Phải: Run 4 v7 val_batch0_pred.jpg — dự đoán box + keypoint BASE trên tập validation 768 px.', 'CaptionX'),
    ]], colWidths=[134 * mm, 134 * mm]),
    Spacer(1, 4),
    fit_image(IMG_V4_CURVES, 266 * mm, 55 * mm),
    P('Đường cong huấn luyện Run 4 v7 (v4_targeted, 768 px + 350 hard negatives FASDD_CV): Box mAP50 = 0,859, Pose mAP50 = 0,913, Pose mAP50-95 = 0,891.', 'CaptionX'),
    PageBreak(),
]

# ==============================================================================
# PAGE 4 - LITERATURE COMPARISON & APPLICATION
# ==============================================================================
story += [
    P('3. Đối chiếu các bài báo &amp; Cách áp dụng vào FireGrounder-V3', 'H1X'),
    P('Tổng hợp các bài báo 2D và 3D liên quan trực tiếp đến các module đã đối chứng và tích hợp vào dự án (tính đến 27/11/2026).', 'BodyX'),
]

lit = [
    [cell('Bài báo / Nguồn', 'CellHead'), cell('Bài toán &amp; Số liệu công bố', 'CellHead'), cell('Áp dụng vào FireGrounder-V3 như thế nào', 'CellHead'), cell('Kết quả đối chiếu / Thực nghiệm', 'CellHead')],
    [cell('<b>DDAF</b><br/>PLOS ONE 2024'),
     cell('YOLOv5s + DCNv2 + Dynamic Head định vị flame-root; AP50 82,6%, P/R 80,4/76,4%.'),
     cell('Dùng làm <b>đối chứng trực tiếp gần nhất</b> cho bài toán gốc lửa (tái hiện trên cùng split Home-Fire).'),
     cell('V4 vượt DDAF reproduction về point accuracy (mean 37,64 vs 95,99 px; PCK25 73,2% vs 40,5%).')],
    [cell('<b>AEGG-FD</b><br/>Applied Sci 2024'),
     cell('Ghost + SECSP attention định vị flame-centre; mAP50 84,7%, 60,2 FPS.'),
     cell('Thử nghiệm transfer quy tắc tâm/độ sáng (<code>center transfer</code>) trên box V4 để kiểm chứng khác biệt centre vs foot.'),
     cell('Centre transfer đạt mean 105,63 px (PCK25 23,9%) → khẳng định cần học riêng keypoint chân lửa.')],
    [cell('<b>ProFSAM</b><br/>ICIGP 2026'),
     cell('YOLOv11 box + SAM2/MobileSAM prompt cho flame segmentation; mIoU 0,64, Dice 0,75.'),
     cell('Lấy ý tưởng <b>box-guided mask</b> để trích mask ngọn lửa phục vụ <code>Auto-Annotate M1/M2</code> (23/11).'),
     cell('Auto-Annotate M2 (Mask + Box Prior) giảm lỗi từ 31,39 px xuống 27,53 px trên 897 instances.')],
    [cell('<b>Adaptive Tiling</b><br/>arXiv:2609.02705'),
     cell('Chạy detector thô, mở rộng tile quanh box ở độ phân giải cao, ánh xạ ngược về ảnh gốc.'),
     cell('Áp dụng trực tiếp thành <b>Dual-View (full+flip 768) + ROI crop 960 + P0 scorer</b>.'),
     cell('Validation 1.300: giảm mean 27,65 → 24,20 px; Gold-200 V3 Dual-View đạt <b>100% Recall</b>.')],
    [cell('<b>Post-Hoc Uncertainty</b><br/>arXiv:2607.26921'),
     cell('Dự đoán hiệp phương sai 2x2 quanh keypoint YOLO-Pose đã freeze để calibrate rủi ro.'),
     cell('Cơ sở cho nhánh <code>posthoc_uncertainty.py</code> &amp; chọn ngưỡng reject/lọc ứng viên P0.'),
     cell('Giúp tách điểm tin cậy cao khỏi ca đuôi lỗi (&gt;100 px giảm từ 49 xuống 44 ca).')],
    [cell('<b>DL-YOLO</b><br/>Underground Space 2026'),
     cell('Monocular RGB + hình học hầm đường bộ; flame MAE 1,00 m (dọc), 0,12 m (ngang).'),
     cell('Nền tảng cho nhánh <b>SAM_Experiment Ray-Mesh</b> &amp; <b>CCTV Pure Geometry</b> (camera đơn + mặt sàn).'),
     cell('Ray-Mesh đạt <b>0,181–0,220 m</b>; CCTV Pure Geometry trên sàn đạt <b>0,306 m</b> (0,029 ms).')],
    [cell('<b>Depth Anything V2 Metric</b><br/>(NeurIPS 2024)'),
     cell('Ước lượng depth đơn mắt theo đơn vị mét (zero-shot indoor model).'),
     cell('Thử nghiệm thay thế mesh bằng zero-shot metric depth + RANSAC mặt sàn (25/11).'),
     cell('Thất bại trên CCTV góc cao: lệch scale nặng (mean <b>7,493 m</b>, 0% ≤ 1 m, 3142 ms CPU).')],
    [cell('<b>GeoCalib</b><br/>ECCV 2024'),
     cell('Ước lượng góc nghiêng (pitch/roll) và tiêu cự <i>K</i> từ ảnh đơn bằng hình học phối cảnh.'),
     cell('Thử nghiệm tự động tìm góc camera CCTV khi không có bảng checkerboard (26/11).'),
     cell('Pitch MAE còn lớn (4,03°–5,16°), kéo sai số 3D lên 8,25–9,40 m → chưa thay được calib thật.')],
    [cell('<b>Mono3D / Lifting Head</b><br/>(Height-above-floor)'),
     cell('Dự đoán độ cao Δz so với mặt đất từ đặc trưng 2D box + hình học chiếu phối cảnh.'),
     cell('Xây dựng <b>cctv_lifting_head.npz</b> (26/11) giải quyết vật cháy trên bàn/tủ không cần room mesh.'),
     cell('Đột phá tuần: giảm sai số vật cao từ 7,835 m → <b>0,426 m</b>; toàn tập đạt <b>0,343 m (100% ≤ 1 m)</b>.')],
]
story += [table(lit, [40 * mm, 66 * mm, 82 * mm, 80 * mm], padd=2.8), PageBreak()]

# ==============================================================================
# PAGE 5 - 3D ROOM MESH (SAM_Experiment)
# ==============================================================================
story += [
    P('4. Bài toán 3D (Nhánh 1) | Ray-Casting với Room Mesh (SAM_Experiment)', 'H1X'),
    P('Đánh giá trên tập test tổng hợp 144 frame (92 frame thấy lửa: 64 trên sàn, 28 trên bàn/tủ). So sánh trên cả <b>camera ước lượng</b> (estimated) và <b>camera gốc</b>.', 'BodyX'),
]

t3d_mesh = [
    [cell('Giai đoạn / Cấu hình (20–25/11)', 'CellHead'), cell('Valid', 'CellHead'), cell('Estimated Mean / P95', 'CellHead'), cell('Orig Cam Mean / P95', 'CellHead'), cell('≤ 50 cm / &gt;1 m', 'CellHead'), cell('Thay đổi chính', 'CellHead')],
    [cell('Baseline (19/11 · contact_grazing)'), cell('92/92'), cell('0,275 / 0,589 m'), cell('0,213 / 0,480 m'), cell('87,0% / 0'), cell('Bottom-contact + grazing snap')],
    [cell('Adaptive Pixel (20/11)'), cell('92/92'), cell('0,239 / 0,537 m'), cell('0,141 / 0,359 m'), cell('94,6% / 0'), cell('Hiệu chỉnh pixel thích nghi theo vị trí box')],
    [cell('Temporal Fusion (20/11)'), cell('92/92'), cell('0,230 / 0,537 m'), cell('0,136 / 0,359 m'), cell('93,5% / 0'), cell('Lọc theo thời gian (r=0,6 m, w=0,2)')],
    [cell('<b>CAD Contour Pose (21/11)</b>'), cell('91/92'), cell('<b>0,181 / 0,402 m</b>'), cell('—'), cell('<b>95,7%</b> / 0'), cell('Căn chỉnh pose camera theo đường biên CAD')],
    [cell('<b>V4-768 Integrated (25/11)</b>'), cell('<b>92/92</b>'), cell('<b>0,220 / 0,532 m</b>'), cell('<b>0,124 / 0,271 m</b>'), cell('— / <b>0</b>'), cell('Dùng detector V4-768 + stability + temporal')],
]
story += [table(t3d_mesh, [58 * mm, 18 * mm, 42 * mm, 42 * mm, 30 * mm, 78 * mm], padd=3.2), Spacer(1, 5)]

mesh_row = [[
    fit_image(IMG_MESH_DEMO, 102 * mm, 76 * mm),
    table([
        [cell('Thử nghiệm bổ trợ (20–22/11)', 'CellHead'), cell('Kết quả ghi nhận', 'CellHead')],
        [cell('<b>Reprojection 2D</b>'), cell('Mean <b>7,58 px</b>, median <b>6,79 px</b>, P95 15,39 px trên 92 frame.'),],
        [cell('<b>Reprojection Jump Guard</b>'), cell('Policy <code>jump=80px, conf=0.35</code>: giữ nguyên 230 frame sạch (7,55 px), cứu 17 clip nhiễu.'),],
        [cell('<b>Ground Plane vs Mesh</b>'), cell('Chiếu sàn phẳng sai <b>5,09–9,02 m</b> với lửa trên bàn/tủ; giao mesh chỉ sai <b>0,12–0,33 m</b>.'),],
        [cell('<b>Hạn chế nhánh này</b>'), cell('Phụ thuộc vào việc có sẵn mô hình 3D (mesh/CAD) chính xác của từng căn phòng.'),],
    ], [48 * mm, 114 * mm], padd=4)
]]
t_mesh_wrap = Table(mesh_row, colWidths=[106 * mm, 162 * mm], hAlign='LEFT')
t_mesh_wrap.setStyle(TableStyle([('VALIGN', (0, 0), (-1, -1), 'TOP'), ('LEFTPADDING', (0, 0), (-1, -1), 0), ('RIGHTPADDING', (0, 0), (-1, -1), 0)]))
story += [
    t_mesh_wrap,
    P('Demo bên trái (ray_mesh_refinement/demo.png): cùng 1 điểm ảnh, chiếu xuống mặt sàn sai ~6,67 m, giao với mặt bàn trong mesh sai ~0,12 m.', 'CaptionX'),
    PageBreak(),
]

# ==============================================================================
# PAGE 6 - 3D CCTV WITHOUT MESH (FireGrounder-V3)
# ==============================================================================
story += [
    P('5. Bài toán 3D (Nhánh 2) | CCTV 3D không cần Room Mesh (25–26/11)', 'H1X'),
    P('Để triển khai thực tế mà không cần dựng CAD/mesh cho từng phòng, tuần này đã thử nghiệm 4 hướng trên cùng 92 ảnh test (64 sàn + 28 vật cao):', 'BodyX'),
]

t3d_cctv = [
    [cell('Phương pháp (không Mesh)', 'CellHead'), cell('All Mean / Med', 'CellHead'), cell('P95 m', 'CellHead'), cell('≤ 50 cm', 'CellHead'), cell('≤ 1 m', 'CellHead'), cell('Floor / Elev Mean', 'CellHead'), cell('Độ trễ CPU', 'CellHead')],
    [cell('DAv2-Metric-Indoor-Small (Zero-shot)'), cell('7,493 / 6,750 m'), cell('10,127'), cell('0,0%'), cell('0,0%'), cell('—'), cell('3142,5 ms')],
    [cell('Height-Only (RANSAC Floor + Depth)'), cell('5,138 / 5,147 m'), cell('8,158'), cell('1,1%'), cell('1,1%'), cell('5,026 / 5,395 m'), cell('~3140 ms')],
    [cell('CCTV Pure Geometry (K_est filtered)'), cell('2,359 / 0,370 m'), cell('8,817'), cell('61,4%'), cell('72,7%'), cell('<b>0,306</b> / 7,835 m'), cell('<b>0,029 ms</b>')],
    [cell('<b>CCTV Geometry + Lifting Head</b>'), cell('<b>0,343 / 0,276 m</b>'), cell('<b>0,725</b>'), cell('<b>71,7%</b>'), cell('<b>100,0%</b>'), cell('<b>0,306 / 0,426 m</b>'), cell('<b>0,257 ms</b>')],
]
story += [table(t3d_cctv, [66 * mm, 36 * mm, 22 * mm, 22 * mm, 22 * mm, 44 * mm, 56 * mm], padd=3.8), Spacer(1, 6)]

chart_3d = hbar_chart(
    'So sánh sai số trung bình 3D (m - thấp hơn là tốt hơn) khi KHÔNG dùng Room Mesh (n=92)',
    [
        ('DAv2-Metric Zero-shot (Indoor-Small)', 7.493, RED, '(0.0% <= 1m)'),
        ('CCTV Height-Only (RANSAC + Depth)', 5.138, RED, '(1.1% <= 1m)'),
        ('CCTV Pure Geometry (Floor OK, Elev 7.84m)', 2.359, AMBER, '(72.7% <= 1m)'),
        ('CCTV Geometry + Lifting Head (K_est)', 0.343, GREEN, '(100.0% <= 1m | 0.26 ms)'),
        ('Đối chứng: Room Mesh + CAD Pose (SAM)', 0.181, BLUE, '(Cần sẵn CAD/Mesh)'),
    ],
    max_val=8.2,
    unit='m',
    width_mm=268,
    height_mm=44
)
story += [chart_3d, Spacer(1, 5)]
story += [callout('Phát hiện quan trọng (26/11): Pure Geometry giải quyết hoàn hảo lửa trên sàn (0,306 m) nhưng sai 7,835 m ở bàn/tủ. Bổ sung Lifting Head (0,257 ms) kéo sai số vật cao xuống 0,426 m, đạt 100% ≤ 1 m mà hoàn toàn không cần Room Mesh.'), PageBreak()]

# ==============================================================================
# PAGE 7 - 3D DEMO IMAGES & AUTO-TILT / GEOCALIB
# ==============================================================================
story += [
    P('6. Demo ảnh 3D thực tế &amp; Thử nghiệm tự ước lượng góc Camera', 'H1X'),
    P('Minh họa chạy pipeline Depth3D_Localizer trên ảnh thực (22/11) và kết quả thử nghiệm loại bỏ giả định biết trước góc nghiêng camera (26/11).', 'BodyX'),
]

demo_3d_row = [[
    fit_image(IMG_REAL_3D_1, 130 * mm, 66 * mm),
    fit_image(IMG_REAL_3D_2, 130 * mm, 66 * mm),
]]
t_img3d = Table(demo_3d_row, colWidths=[134 * mm, 134 * mm], hAlign='LEFT')
t_img3d.setStyle(TableStyle([
    ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
    ('LEFTPADDING', (0, 0), (-1, -1), 2),
    ('RIGHTPADDING', (0, 0), (-1, -1), 2),
]))
story += [
    t_img3d,
    Table([[
        P('verify_real_3d/pred_val_96.jpg — DepthART-MNV4-S (224px CPU) + 2D BASE detection.', 'CaptionX'),
        P('test_step2_cli/pred_val_1.jpg — Kiểm thử CLI pipeline tích hợp Step 2 (22/11).', 'CaptionX'),
    ]], colWidths=[134 * mm, 134 * mm]),
    Spacer(1, 5),
    P('Thử nghiệm ước lượng góc camera tự động (26/11 — không truyền sẵn pitch/roll thật)', 'H2X'),
]

t_tilt = [
    [cell('Phương pháp ước lượng camera', 'CellHead'), cell('Pitch / Roll MAE', 'CellHead'), cell('3D Mean m', 'CellHead'), cell('3D Med m', 'CellHead'), cell('≤ 1 m', 'CellHead'), cell('Đánh giá', 'CellHead')],
    [cell('Known Pitch/Height + Lifting Head'), cell('0° (đã calib)'), cell('<b>0,343</b>'), cell('<b>0,276</b>'), cell('<b>100,0%</b>'), cell('Chuẩn mực khi camera CCTV được đo/calib lúc lắp đặt.')],
    [cell('Auto-Tilt (debiased, h_exact)'), cell('1,48° / 0,05°'), cell('1,948'), cell('1,011'), cell('47,8%'), cell('Chênh 1,48° đủ làm tia chiếu lệch đáng kể ở khoảng cách xa.')],
    [cell('Auto-Tilt (debiased, h_range 2,8m)'), cell('1,48° / 0,05°'), cell('1,634'), cell('1,157'), cell('43,5%'), cell('Startup ~6,4 s; tạm ổn cho ước lượng thô nhưng chưa đạt ngưỡng &lt;0,5 m.')],
    [cell('GeoCalib (free / priorK)'), cell('4,03°–5,16° / 0,44°'), cell('8,250–9,404'), cell('5,646'), cell('4,3–20,7%'), cell('Sai số tiêu cự (fx MAE 488 px) và pitch quá lớn trên góc CCTV.')],
]
story += [table(t_tilt, [56 * mm, 34 * mm, 24 * mm, 24 * mm, 22 * mm, 108 * mm], padd=3.5), PageBreak()]

# ==============================================================================
# PAGE 8 - LIMITATIONS & NEXT STEPS
# ==============================================================================
story += [
    P('7. Hạn chế, Bài học &amp; Kế hoạch tuần tới (28/11 – 04/12)', 'H1X'),
    P('Hạn chế cần lưu ý từ số liệu tuần 20–27/11', 'H2X'),
    P('• <b>2D (V4 vs V3):</b> Run 4 v7 (<code>v4_targeted</code>) tăng Recall Gold-200 lên 94,5% nhưng MAE (27,85 px) lại kém V3 (23,23 px); cần tận dụng Dual-View hoặc ensemble để giữ cả hai.<br/>'
      '• <b>3D (Synthetic vs Real):</b> Các con số 0,181 m (Room Mesh) và 0,343 m (CCTV Lifting Head) đều đo trên tập tổng hợp 92 frame; chưa có benchmark đo đạc vật lý trên phòng/CCTV thật.<br/>'
      '• <b>Auto-Calibration:</b> <code>auto_tilt</code> (1,48°) và <code>GeoCalib</code> (4–5°) chưa đủ chính xác cho CCTV đơn lẻ; sai lệch góc nhỏ ở trần cao tạo sai số mét lớn.', 'BodyX'),
    Spacer(1, 4),
    P('Kế hoạch hành động tuần tới', 'H2X'),
]

plan = [
    [cell('Ưu tiên', 'CellHead'), cell('Hạng mục thực hiện', 'CellHead'), cell('Tiêu chí nghiệm thu (Acceptance Gate)', 'CellHead')],
    [cell('<b>1. Khóa mô hình 2D</b>'),
     cell('Chốt cấu hình kết hợp ưu điểm Recall của V4 (94,5%) và độ chính xác keypoint của V3 (23,23 px) / Dual-View; xử lý nốt nhóm 44 ca &gt;100 px.'),
     cell('Giữ Recall ≥ 94% trên Gold-200 đồng thời đưa MAE ≤ 22 px và không tăng FP ảnh nền.')],
    [cell('<b>2. Hoàn thiện Horizon/VP</b>'),
     cell('Đánh giá <code>test_horizon_vp_val.py</code> (khởi tạo cuối ngày 26/11) để giảm sai số ước lượng góc nghiêng xuống &lt;0,5° hoặc kết hợp calib 1 lần lúc lắp CCTV.'),
     cell('Pitch MAE &lt; 0,5° trên validation hoặc chốt quy trình calib 1 lần (Checkerboard/ArUco) cho CCTV cố định.')],
    [cell('<b>3. Tích hợp Lifting Head</b>'),
     cell('Nối <code>cctv_geometry_3d.py</code> + <code>cctv_lifting_head.npz</code> vào luồng <code>pipeline.py</code> chính thức cùng bộ test đơn vị.'),
     cell('<code>quick_test.py</code> pass 100%, latency end-to-end giữ mức real-time, có fallback an toàn khi thiếu calib.')],
    [cell('<b>4. Đo kiểm CCTV thật</b>'),
     cell('Thu thập ít nhất 1 phòng/camera CCTV thật có calib <i>K</i>, chiều cao lắp đặt, góc nghiêng và mốc tọa độ XYZ đo tay để kiểm chứng chéo.'),
     cell('Báo cáo sai số XYZ (mean/median/P95) trên dữ liệu thật tách biệt hoàn toàn với tập tổng hợp.')],
]
story += [table(plan, [38 * mm, 125 * mm, 105 * mm], padd=4.5), Spacer(1, 6)]
story += [callout('Câu kết báo cáo tuần: Trong tuần 20–27/11, nhánh 2D giảm mean validation xuống 24,20 px (Dual-View+BECR) và đạt 94,5–100% Recall trên Gold-200; nhánh 3D Room-Mesh đạt 0,181 m, đồng thời nhánh CCTV không cần Mesh mới đạt 0,343 m (100% ≤ 1 m, 0,26 ms CPU). Tuần tới tập trung chốt mô hình 2D và kiểm chứng CCTV 3D trên phòng đo thật.')]
story += [Spacer(1, 5), P('Nguồn artifact nội bộ: FireGrounder-V3/output/{v4_dual_view_pipeline, auto_annotate_benchmark, kaggle_run4_v7_results, v4_dualview_gold200, zeroshot_metric_3d_test, cctv_height_only_test, cctv_geometry_3d_test, verify_real_3d}; SAM_Experiment/output/{adaptive_pixel, temporal_fusion, cad_contour_pose, reprojection_2d, reprojection_jump, temp_v4_768_test}.', 'FootX')]

doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
print("Generated:", OUT)

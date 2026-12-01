from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak,
                                Image, KeepTogether, HRFlowable)
from reportlab.lib.utils import ImageReader
from PIL import Image as PILImage
import os

OUT = r'D:\LAB\FireGrounder-V3\output\pdf\FireGrounder-V3_Bao-cao-tuan_2026-11-14_den-20.pdf'
ROOT = r'D:\LAB\FireGrounder-V3'
ASSETS = os.path.join(ROOT, 'output', 'report_week_2026_11_19', 'assets')
IMG_2D = os.path.join(ASSETS, '2d_val262_comparison_wide.jpg')
IMG_3D = os.path.join(ASSETS, '3d_two_tail_cases_wide.jpg')
IMG_MESH = r'D:\LAB\SAM_Experiment\output\ray_mesh_refinement\demo.png'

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
AMBER = colors.HexColor('#A86400')
RED = colors.HexColor('#A63838')
WHITE = colors.white

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='TitleX', fontName='Arial-Bold', fontSize=23, leading=27, textColor=NAVY, spaceAfter=4))
styles.add(ParagraphStyle(name='SubX', fontName='Arial', fontSize=10.3, leading=14, textColor=MUTED, spaceAfter=8))
styles.add(ParagraphStyle(name='H1X', fontName='Arial-Bold', fontSize=15.2, leading=18, textColor=NAVY, spaceBefore=0, spaceAfter=7))
styles.add(ParagraphStyle(name='H2X', fontName='Arial-Bold', fontSize=10.2, leading=13, textColor=BLUE, spaceBefore=5, spaceAfter=4))
styles.add(ParagraphStyle(name='BodyX', fontName='Arial', fontSize=8.45, leading=11.5, textColor=INK, spaceAfter=5))
styles.add(ParagraphStyle(name='SmallX', fontName='Arial', fontSize=7.15, leading=9.2, textColor=INK, spaceAfter=2))
styles.add(ParagraphStyle(name='TinyX', fontName='Arial', fontSize=6.35, leading=8, textColor=INK))
styles.add(ParagraphStyle(name='CellHead', fontName='Arial-Bold', fontSize=7.15, leading=8.8, textColor=WHITE))
styles.add(ParagraphStyle(name='CaptionX', fontName='Arial-Italic', fontSize=7.25, leading=9.1, textColor=MUTED, alignment=TA_CENTER, spaceBefore=3, spaceAfter=3))
styles.add(ParagraphStyle(name='CallX', fontName='Arial-Bold', fontSize=9.1, leading=12.2, textColor=NAVY))
styles.add(ParagraphStyle(name='FootX', fontName='Arial', fontSize=6.2, leading=7.4, textColor=MUTED))

def P(text, style='BodyX'):
    return Paragraph(text, styles[style])
def cell(text, style='SmallX'):
    return Paragraph(text, styles[style])
def table(data, widths, header=True, font=7.15, padd=4):
    t=Table(data, colWidths=widths, repeatRows=1 if header else 0, hAlign='LEFT')
    cmds=[('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),padd),('RIGHTPADDING',(0,0),(-1,-1),padd),('TOPPADDING',(0,0),(-1,-1),padd),('BOTTOMPADDING',(0,0),(-1,-1),padd),('GRID',(0,0),(-1,-1),0.35,GRID),('TEXTCOLOR',(0,0),(-1,-1),INK)]
    if header:
        cmds += [('BACKGROUND',(0,0),(-1,0),NAVY),('TEXTCOLOR',(0,0),(-1,0),WHITE)]
        for r in range(1,len(data)):
            if r%2==0: cmds.append(('BACKGROUND',(0,r),(-1,r),PALE))
    t.setStyle(TableStyle(cmds))
    return t

def fit_image(path, maxw, maxh):
    im=PILImage.open(path)
    w,h=im.size
    ratio=min(maxw/w,maxh/h)
    return Image(path,width=w*ratio,height=h*ratio)

def header_footer(canvas, doc):
    canvas.saveState()
    W,H=landscape(A4)
    canvas.setFillColor(NAVY)
    canvas.rect(0,H-8*mm,W,8*mm,stroke=0,fill=1)
    canvas.setFont('Arial-Bold',7.4)
    canvas.setFillColor(WHITE)
    canvas.drawString(14*mm,H-5.5*mm,'FireGrounder-V3 | Flame-foot')
    canvas.setFont('Arial',7)
    canvas.drawRightString(W-14*mm,H-5.5*mm,'BÁO CÁO TUẦN 14-20/11/2026')
    canvas.setStrokeColor(GRID)
    canvas.line(14*mm,10*mm,W-14*mm,10*mm)
    canvas.setFillColor(MUTED)
    canvas.setFont('Arial',6.7)
    canvas.drawString(14*mm,6.3*mm,'FireGrounder-V3 + SAM_Experiment | Nội bộ - kết quả nghiên cứu')
    canvas.drawRightString(W-14*mm,6.3*mm,f'{doc.page}')
    canvas.restoreState()

W,H=landscape(A4)
doc=SimpleDocTemplate(OUT,pagesize=landscape(A4),rightMargin=14*mm,leftMargin=14*mm,topMargin=14*mm,bottomMargin=14*mm,title='Báo cáo tuần FireGrounder-V3 2D và 3D - 14 đến 20/11/2026',author='FireGrounder-V3')
story=[]

# PAGE 1 - summary
story += [Spacer(1,5*mm),P('Flame-foot | Báo cáo tuần','SubX'),P('Kết quả 2D, benchmark bài báo và ray-casting 3D','TitleX'),P('Kỳ báo cáo 14-20/11/2026 | Rà soát artifact lưu đến hết 19/11; lập báo cáo ngày 20/11','SubX'),HRFlowable(width='100%',thickness=1.2,color=BLUE,spaceBefore=2,spaceAfter=9)]
story += [P('Kết luận điều hành','H1X')]
summary=[
 [cell('NHÁNH','CellHead'),cell('KẾT QUẢ ĐÃ GHI NHẬN','CellHead'),cell('CÁCH DIỄN GIẢI','CellHead')],
 [cell('<b>2D - định vị chân lửa</b>'),cell('P0 hình học: mean <b>27,65 -> 25,27 px</b>; PCK@25 <b>721 -> 725 / 894</b>; PCK@50 <b>783 -> 787 / 894</b>; lỗi &gt;100 px <b>49 -> 45</b>; nền có 36/406 ảnh FP.'),cell('Phát triển trên validation; cải thiện rõ hơn ở đuôi lỗi nhưng chưa phải test độc lập.')],
 [cell('<b>2D - ROI/tail</b>'),cell('ROI mở xuống 25%: GT coverage <b>46,0% -> 92,1%</b>. Refinement đáy + pool crop 960: <b>44</b> lỗi &gt;100 px, không tạo lỗi lớn mới so P0.'),cell('Coverage không đồng nghĩa dự đoán đúng; chỉ 1/25 ca ungated được cứu bởi crop 960.')],
 [cell('<b>3D - ray-mesh</b>'),cell('Benchmark tổng hợp 92 frame thấy lửa: <b>92/92 XYZ</b>, mean <b>0,275 m</b>, P95 <b>0,589 m</b>, <b>0</b> lỗi &gt;1 m.'),cell('Synthetic camera/scene; chưa chứng minh độ chính xác trên camera và phòng thật.')],
 [cell('<b>So với công trình</b>'),cell('DDAF reproduction có benchmark cùng test Home-Fire ở báo cáo trước; DL-YOLO gần bài toán đơn camera + hình học phòng.'),cell('Không so trực tiếp pixel-foot với mask, flame-center, stereo hoặc metric trên dataset/thiết bị khác.')],
]
story += [table(summary,[30*mm,116*mm,110*mm],font=7.2,padd=5),Spacer(1,6),P('<b>Thông điệp:</b> tuần này tạo được bước tiến đo được ở 2D và khép 1 ca rớt mesh ở 3D. Hạn chế chính vẫn là 44 ca 2D trên 100 px và thiếu đánh giá 3D trên thiết lập vật lý thật.','CallX'),Spacer(1,5),P('Phạm vi: 2D dùng validation 1.300 ảnh (894 ảnh dương tính, 406 nền); 3D dùng test tổng hợp 144 frame (92 thấy lửa). Artifact benchmark mới trong kỳ được lưu 17-19/11; chưa thấy run định lượng mới ngày 14-16 hoặc 20/11.','SmallX'),Spacer(1,5),P('Nhịp công việc trong kỳ','H2X'),table([[cell('Ngày','CellHead'),cell('Hoạt động có artifact','CellHead')],[cell('14-16/11'),cell('Không tìm thấy artifact benchmark mới trong hai repo ở snapshot đã rà.')],[cell('17/11'),cell('Tạo benchmark nối flame-foot V4 với định vị 3D; lưu kết quả mapping 2D sang 3D.')],[cell('18/11'),cell('Thử ROI mở xuống dưới; phân tích lỗi lớn; so full-960 với tile/hybrid và pair-ranker OOF.')],[cell('19/11'),cell('Đánh giá P0/P1/P2, bottom-contact + crop 960; tích hợp pixel correction, temporal median và grazing snap 3D.')],[cell('20/11'),cell('Tổng hợp báo cáo; chưa thấy benchmark model mới được chạy ngày này.')]], [30*mm,226*mm],padd=3)]
story += [PageBreak()]

# PAGE 2 2d benchmark
story += [P('1. 2D | Các phép thử và số liệu','H1X'),P('Giữ checkpoint V4 và so các thay đổi ở tầng chọn/refine. PCK tính trên 894 nhãn dương tính (871 có điểm trả về, 23 thiếu điểm và tính là không đạt); MAE/median chỉ tính trên điểm dự đoán trả về.','BodyX')]
rows=[[cell(x,'CellHead') for x in ['Cấu hình','Mean px','Median px','PCK@25','PCK@50','>100 px','Ghi chú']]]
vals=[
 ('V4 640','27,65','6,93','721/894','783/894','49','Baseline validation'),
 ('P0 hình học','25,27','6,90','725/894','787/894','45','Cứu 4 lỗi lớn; new100=0'),
 ('P0 + pool 768','25,08','6,37','726/894','789/894','45','Replay cache ứng viên'),
 ('P0 + crop đáy 960','25,09','6,44','727/894','790/894','44','Cứu thêm val_262; new100=0'),
]
for r in vals: rows.append([cell(x) for x in r])
story += [table(rows,[38*mm,24*mm,25*mm,25*mm,25*mm,21*mm,98*mm],padd=4),Spacer(1,7),P('ROI mở xuống dưới (P1)','H2X')]
roi=[[cell('Đo lường','CellHead'),cell('ROI V4 gốc','CellHead'),cell('ROI mở xuống 25%','CellHead'),cell('Ý nghĩa','CellHead')],
 [cell('GT nằm trong ROI'),cell('401/871 (46,0%)'),cell('<b>802/871 (92,1%)</b>'),cell('Tăng cơ hội tìm đúng vị trí; chưa phải metric đầu ra.' )],
 [cell('Trong 49 lỗi lớn'),cell('16/49 (32,7%)'),cell('20/49 (40,8%)'),cell('Chỉ tăng 4 ca có GT trong vùng tìm kiếm.')]]
story += [table(roi,[45*mm,43*mm,50*mm,118*mm],padd=4),Spacer(1,7)]
story += [P('Ablation độ phân giải và bộ chấm OOF','H2X')]
alt=[[cell('Pipeline (protocol riêng)','CellHead'),cell('Mean px','CellHead'),cell('PCK25 / PCK50','CellHead'),cell('>100 px','CellHead'),cell('Đọc kết quả','CellHead')],
 [cell('V4 toàn ảnh 960'),cell('30,34'),cell('703 / 782'),cell('51'),cell('Tăng độ phân giải không tự kéo lỗi điểm xuống; FP nền 44/406.')],
 [cell('V4 640 + hybrid tile 960'),cell('27,13'),cell('720 / 782'),cell('49 (3 cứu, 3 mới)'),cell('Mean giảm nhẹ; PCK50 giảm 1, không giảm số lỗi lớn. CPU median khoảng 420 ms/frame.')],
 [cell('OOF pair-ranker, replay 768'),cell('26,07'),cell('724 / 786'),cell('46 (3 cứu, 0 mới)'),cell('Có tín hiệu trên validation replay; chưa production-ready. Trên 25 ca mục tiêu với 960 không cứu được ca nào.')]]
story += [table(alt,[48*mm,23*mm,32*mm,35*mm,118*mm],padd=3),Spacer(1,5),P('P2 heatmap: 1.384 crop train (1.086 positive), nhưng audit ghi nhận 0 ROI trong cohort refinement chứa GT; dự đoán không đổi so với V4. Cần sửa coordinate mapping trước khi dùng. Audit crop DSNT riêng ghi nhận 853/871 -> 856/871 crop chứa GT; direct-crop mean 42,55 -> 41,32 px, vẫn kém V4 27,65 px. Đây là protocol khác, không gộp thành một số ROI.','SmallX')]
story += [P('Chi phí chọn P0: median 14,8 ms, P95 56,1 ms cho trích xuất đặc trưng/chấm pool cache; chưa gồm inference detector, decode ảnh và sinh ứng viên.','SmallX'),PageBreak()]

# PAGE 3 tail
story += [P('2. 2D | Lỗi đuôi và ảnh đối chiếu','H1X'),P('Mục tiêu của nhánh này là giảm các lỗi cực lớn vốn kéo mean lên. Pool nhiều góc nhìn chỉ có ích khi sinh ra ứng viên phủ đúng nguồn lửa; confidence cao đơn lẻ chưa đủ.','BodyX')]
story += [fit_image(IMG_2D,260*mm,80*mm),P('val_262: V4 và P0 sai khoảng 101,2 px; refinement đáy với crop 960 đưa về 89,1 px. Dấu xanh là GT, dấu đỏ là dự đoán. Trường hợp minh họa được cứu qua ngưỡng 100 px, nhưng sai số vẫn còn đáng kể.','CaptionX'),Spacer(1,3)]
tail=[[cell('Nhóm/ca','CellHead'),cell('Tình trạng sau lượt hiện có','CellHead'),cell('Kết luận','CellHead')],
 [cell('49 lỗi &gt;100 px ban đầu'),cell('45 sau P0; 44 sau P0 + crop 960'),cell('Giảm 5 ca so V4; mục tiêu cũ là <=38, chưa đạt.')],
 [cell('25 ảnh ungated'),cell('1 ca được crop 960 cứu: val_262 (101,16 -> 89,10 px)'),cell('24 ca còn lại chưa được giải quyết bởi phép thử này.')],
 [cell('Giới hạn dải dịch'),cell('Tối đa 12/49 ca có thể vào <=100 px theo ràng buộc hình học'),cell('Đây là upper bound hình học, không phải số ca mô hình thực sự nhận ra.')],
 [cell('P0 cứu'),cell('val_1094, val_194, val_337, val_500'),cell('Bộ chọn hình học giúp 4 ca xuống dưới 100 px; replay ghi nhận new100=0.')],]
story += [table(tail,[45*mm,91*mm,120*mm],padd=4),Spacer(1,5),P('<b>Hướng đọc ảnh:</b> nếu GT nằm ngoài ROI thì cần cải thiện sinh vùng/box; nếu GT nằm trong ROI nhưng dự đoán lệch thì cần bộ chấm/refiner; nếu nhãn chân lửa mơ hồ thì cần audit quy ước trước khi xem đó là lỗi mô hình.','SmallX'),PageBreak()]

# PAGE 4 literature inventory
story += [P('3. Bài báo liên quan và benchmark công bố','H1X'),P('Bảng ghi rõ paper, đầu ra và benchmark gốc. mAP, mIoU, pixel error và khoảng cách 3D không cùng thang đo; chỉ các phép chạy chung Home-Fire mới dùng để so trực tiếp V4 với reproduction.','BodyX')]
papers=[[cell('Bài báo / nguồn','CellHead'),cell('Phương pháp / đầu ra','CellHead'),cell('Benchmark công bố','CellHead'),cell('Liên hệ với FireGrounder','CellHead')],
 [cell('<link href="https://doi.org/10.1371/journal.pone.0301839" color="#1769AA"><b>DDAF</b></link><br/>A deep learning-based dynamic deformable adaptive framework for locating the root region of the dynamic flames<br/>PLOS ONE 2024','TinyX'),cell('YOLOv5s, DCNv2, context augmentation, Dynamic Head, temporal consistency, pruning; flame-root region.','TinyX'),cell('AP50 82,6%; AP50:95 49,5%; P/R 80,4/76,4% (paper result quoted in prior benchmark review).','TinyX'),cell('Gần nhất với “gốc lửa”; paper không báo pixel MAE/PCK theo nhãn flame-foot dự án.','TinyX')],
 [cell('<link href="https://doi.org/10.3390/app14030989" color="#1769AA"><b>AEGG-FD</b></link><br/>Fire Detection and Flame-Centre Localisation Algorithm Based on Attention-Enhanced Ghost Mode and Mixed Convolution<br/>Applied Sciences 2024','TinyX'),cell('Ghost backbone, SECSP attention, GSCneck, flame-centre detection.','TinyX'),cell('mAP50 84,7%; mAP95 53,5%; P/R 79,3/76,1%; 5,24M params; 60,2 FPS.','TinyX'),cell('Centre khác foot; paper benchmark không thể chuyển thẳng thành pixel-foot score.','TinyX')],
 [cell('<link href="https://doi.org/10.1016/j.undsp.2026.08.004" color="#1769AA"><b>DL-YOLO</b></link><br/>A monocular vision-based method using DL-YOLO for fire detection and localization in road tunnels<br/>Underground Space 2026','TinyX'),cell('YOLOv8n + small-target P2 head, attention, Ghost; hình học tunnel và camera đơn.','TinyX'),cell('AP50 96,9%, recall 93,6%; flame longitudinal MAE 1,00 m, lateral 0,12 m; smoke-front MAE 0,51 m.','TinyX'),cell('Đối chiếu 3D gần nhất về camera đơn + scene prior; dữ liệu hầm thực khác synthetic room.','TinyX')],
 [cell('<link href="https://doi.org/10.1016/j.firesaf.2026.104737" color="#1769AA"><b>FireDet / FSDNet</b></link><br/>A framework for precise detection and localization of small-scale fire<br/>Fire Safety Journal 2026','TinyX'),cell('P2/CBAM small-fire detector, binocular calibration, OTSU + CREStereo.','TinyX'),cell('+2,5 điểm % mAP50; +3,0 điểm % small-fire; localization trung bình &lt;2 m trong 0-120 m.','TinyX'),cell('Stereo hai camera; khác single-camera ray-mesh và pixel metric.','TinyX')],
 [cell('<link href="https://doi.org/10.1109/ACCESS.2026.3706370" color="#1769AA"><b>WFSDet</b></link><br/>Wildfire Fire-Smoke Detection in UAV Imagery via Scale-Guided Feature Routing and Uncertainty-Aware Localization<br/>IEEE Access 2026','TinyX'),cell('YOLO11; scale-guided feature routing, scale-discrepancy regression, uncertainty.','TinyX'),cell('mAP50 DFS 64,2%; M4SFWD 94,3%; YUXI 77,5%; 3,37M params, 7,6 GFLOPs.','TinyX'),cell('Gợi ý routing theo scale cho small fire; UAV box metric, không phải foot point.','TinyX')],
 [cell('<link href="https://doi.org/10.1155/int/7387105" color="#1769AA"><b>RNFD / RNAFNet</b></link><br/>An Adaptive RGB-NIR Heterogeneous Fusion System for Robust Fire Detection and Precise Localization<br/>IJIS 2026','TinyX'),cell('RGB-NIR fusion, adaptive features, binocular depth, optimized calibration.','TinyX'),cell('mAP 0,9625; relative localization error ~6,86% ở 20-60 m; error 13,95 m ở 70 m, 19,98 m ở 80 m.','TinyX'),cell('Multispectral stereo, không cùng camera/input; thể hiện error tăng theo range.','TinyX')],
 [cell('<link href="https://openaccess.thecvf.com/content/WACV2025/html/Pesonen_Detecting_Wildfires_on_UAVs_with_Real-Time_Segmentation_Trained_by_Larger_WACV_2025_paper.html" color="#1769AA"><b>Detecting Wildfires on UAVs with Real-Time Segmentation Trained by Larger Teacher Models</b><br/>WACV 2025</link>','TinyX'),cell('Box-guided pseudo-label teacher -> PIDNet segmentation cho UAV smoke.','TinyX'),cell('63,3% mIoU; khoảng 25 FPS trên Jetson Orin NX.','TinyX'),cell('Segmentation smoke/UAV; gợi ý proposal/mask, không so PCK.','TinyX')],
 [cell('<link href="https://doi.org/10.3390/electronics12183778" color="#1769AA"><b>Flame and Smoke Semantic Dataset: Indoor Fire Detection with Deep Semantic Segmentation Model</b><br/>Electronics 2023</link>','TinyX'),cell('DeepLabv3+ flame/smoke segmentation trên FSSD.','TinyX'),cell('aAcc 91,53%; mAcc 89,67%; mIoU 0,8018.','TinyX'),cell('Indoor mask không tương đương một flame-foot keypoint.','TinyX')],
 [cell('<link href="https://doi.org/10.3390/app131911088" color="#1769AA"><b>Multi-Scale Flame Situation Detection Based on Pixel-Level Segmentation of Visual Images</b><br/>Applied Sciences 2023</link>','TinyX'),cell('Pixel-level segmentation, multi-scale fusion, ước lượng tình huống cháy.','TinyX'),cell('Segmentation/tình huống trên bộ dữ liệu riêng; không có pixel-foot benchmark chung.','TinyX'),cell('Gợi ý mask hình dạng lửa; không xếp hạng bằng MAE/PCK.','TinyX')],
 [cell('<link href="https://doi.org/10.5281/zenodo.17340313" color="#1769AA"><b>ProFSAM</b><br/>Promptable Fire Segmentation: Unleashing SAM2’s Potential for Real-Time Mobile Deployment with Strategic Bounding Box Guidance<br/>ICIGP 2026</link>','TinyX'),cell('YOLOv11 box + SAM2/MobileSAM/TinySAM prompt; flame segmentation.','TinyX'),cell('Khan dataset: box+MP mIoU 0,64; Dice 0,75.','TinyX'),cell('Mask/proposal pipeline, không phải foot detector.','TinyX')],
 [cell('<link href="https://doi.org/10.1016/j.pce.2026.104325" color="#1769AA"><b>FFDNet</b><br/>An end-to-end lightweight real-time fire detection model for forest fire environments<br/>PCE 2026</link>','TinyX'),cell('Lightweight multi-scale context detector, edge deployment.','TinyX'),cell('68,7% mAP50; 92,6 FPS sau INT8 trên RK3588S NPU.','TinyX'),cell('Forest-fire detection/edge speed; không có foot hoặc XYZ metric.','TinyX')]]
story += [table(papers,[59*mm,70*mm,66*mm,73*mm],padd=2),Spacer(1,4),P('Bốn bài keypoint/decoder được rà: Integral Human Pose Regression (arXiv:1711.08229), DARK (1910.06278), UDP (1911.07524), On Calibration of Human Pose Estimation (2311.17105). Đây là nền phương pháp, không phải fire benchmark.','TinyX'),PageBreak()]

# PAGE 5 direct benchmark comparison
story += [P('4. So sánh benchmark trực tiếp và giới hạn','H1X'),P('DDAF gần nhất với định vị gốc lửa; DL-YOLO gần nhất với nhánh 3D camera đơn. Các cột tách kết quả paper, reproduction cùng Home-Fire và validation tuần này.','BodyX'),P('DDAF: paper gốc vs reproduction Home-Fire vs V4','H2X')]
ddaf=[[cell('Hạng mục','CellHead'),cell('DDAF paper','CellHead'),cell('DDAF-style reproduction','CellHead'),cell('V4 cùng test Home-Fire','CellHead'),cell('Tuần này: V4 val -> P0 + crop 960','CellHead')],
 [cell('AP50 / AP50:95'),cell('82,6 / 49,5%'),cell('84,22 / 50,23%'),cell('83,39 / 45,65%'),cell('Không chạy DDAF trong validation tuần này.')],
 [cell('Precision / Recall'),cell('80,4 / 76,4%'),cell('58,18 / 86,06%'),cell('74,19 / 84,28%'),cell('FP nền V4 36/406; detector không đổi ở P0 + 960.')],
 [cell('Flame-foot mean / median'),cell('Không báo pixel-foot tương thích'),cell('95,99 / 29,95 px'),cell('37,64 / 8,71 px'),cell('27,65 -> 25,09 px; median 6,93 -> 6,44 px.')],
 [cell('PCK@25 / PCK@50'),cell('Không báo'),cell('40,5 / 62,1%'),cell('73,2 / 84,0%'),cell('721/894 -> 727/894; 783/894 -> 790/894.')],
 [cell('Params / speed'),cell('5,24M / 89,6 FPS paper protocol'),cell('13,71M / 14,6 FPS'),cell('2,86M / 50,7 FPS'),cell('P0 scorer CPU only: p50 14,8 ms, p95 56,1 ms; không phải FPS detector.')]]
story += [table(ddaf,[42*mm,48*mm,54*mm,50*mm,74*mm],padd=3),Spacer(1,4),P('Đọc kết quả: V4 có point error/PCK tốt hơn DDAF-style reproduction trên test chung. Chưa thể tuyên bố V4 vượt DDAF paper gốc: output/label và protocol khác; reproduction dùng Eq.9 proxy, không có head foot độc lập. Test chung trước đó có 852 nhãn; tuần này là validation có 894 nhãn và đã được dùng trong phát triển, không gộp hai con số.','SmallX'),P('3D: đối chiếu với paper gần hướng','H2X')]
three=[[cell('Paper / setup','CellHead'),cell('Benchmark paper','CellHead'),cell('FireGrounder tuần này','CellHead'),cell('Kết luận đối chiếu','CellHead')],
 [cell('DL-YOLO 2026<br/>monocular RGB + tunnel prior'),cell('AP50 96,9%, recall 93,6%; flame 1,00 m longitudinal / 0,12 m lateral; smoke-front MAE 0,51 m.'),cell('Synthetic room, estimated camera: 92/92 valid; mean 0,275 m, P95 0,589 m.'),cell('Không kết luận 0,275 m tốt hơn: paper field tunnel; project synthetic room; paper trục tách riêng, project Euclidean.')],
 [cell('FireDet 2026<br/>binocular RGB'),cell('FSDNet +2,5 điểm % mAP50, +3 điểm % small fire; localization mean &lt;2 m trong 0-120 m.'),cell('Không dùng stereo; pipeline hiện tại monocular ray-mesh.'),cell('Khác sensing, range và test protocol.')],
 [cell('RNFD 2026<br/>RGB-NIR binocular'),cell('mAP 0,9625; relative error ~6,86% ở 20-60 m; 13,95/19,98m ở 70/80m.'),cell('Không có NIR/stereo; benchmark project là synthetic.'),cell('Tham khảo định tính calibration/error theo range; không xếp hạng metric.')]]
story += [table(three,[49*mm,78*mm,66*mm,75*mm],padd=3),Spacer(1,4),P('Box/mask papers như AEGG-FD, WFSDet, FSSD, ProFSAM và WACV wildfire segmentation được dùng để rút hướng scale-aware detection, mask và small-fire handling; không quy đổi mAP/mIoU thành pixel-foot MAE/PCK.','TinyX'),PageBreak()]

# PAGE 5 3d pipeline and image
story += [P('5. 3D | Từ flame-foot 2D đến tọa độ XYZ','H1X'),P('Pipeline hiện tại: V4 cho điểm 2D -> hiệu chỉnh distortion -> đổi pixel thành camera ray bằng K -> đổi ray sang world bằng R,t -> ray-mesh intersection với bề mặt phòng -> XYZ. Sàn phẳng chỉ là baseline; vật cháy trên bàn/tủ cần bề mặt đỡ tương ứng trong mesh.','BodyX')]
story += [fit_image(IMG_MESH,235*mm,113*mm),P('Cùng một điểm ảnh, chiếu xuống sàn có thể cách GT nhiều mét; giao với mặt bàn trong mesh mô phỏng gần hơn. Minh họa hình học tổng hợp, không phải ảnh camera thật.','CaptionX')]
meshrows=[[cell('Phép chiếu','CellHead'),cell('Quan sát trên demo','CellHead'),cell('Bài học','CellHead')],
 [cell('Tia -> mặt phẳng sàn'),cell('Sai số khoảng 6,67 m trong ví dụ mặt bàn'),cell('Giả định mọi chân lửa nằm trên sàn gây sai bề mặt.')],
 [cell('Tia -> mesh / support surface'),cell('Sai số khoảng 0,12 m trong ví dụ'),cell('Chọn đúng mặt hình học quan trọng; mesh đúng vẫn chưa xác nhận calibration vật lý.')]]
story += [table(meshrows,[50*mm,74*mm,145*mm],padd=4),Spacer(1,5),P('<b>Liên hệ DL-YOLO:</b> cùng sử dụng một camera và ràng buộc hình học scene để chuyển detector output thành vị trí. Phần đang thiếu để biến proof-of-concept thành phép đo thực là pose camera được đo, mesh có đúng scale và GT XYZ độc lập.','SmallX'),PageBreak()]

# PAGE 6 results
story += [P('6. 3D | Benchmark ray-casting theo từng bước','H1X'),P('Tập test tổng hợp gồm 144 frame: 92 frame thấy lửa (64 mặt sàn, 28 bề mặt cao) và 52 frame không thấy lửa/occluded. Bảng dưới là kết quả trên 92 frame thấy lửa; “camera estimated” dùng pose ước lượng trong mô phỏng.','BodyX')]
rr=[[cell('Bước','CellHead'),cell('Valid','CellHead'),cell('Mean m','CellHead'),cell('P95 m','CellHead'),cell('>1m','CellHead'),cell('Thay đổi chính','CellHead')],
 [cell('Ray-mesh ban đầu'),cell('91/92'),cell('0,391'),cell('0,848'),cell('chưa chốt'),cell('Baseline với camera estimated.')],
 [cell('Pixel correction +2,677 px'),cell('91/92'),cell('0,295'),cell('0,633'),cell('-'),cell('Offset dọc fit 86 train scenes, khóa trên validation.')],
 [cell('Rescue + temporal median'),cell('91/92'),cell('0,283'),cell('0,609'),cell('1'),cell('Cụm tia/median thời gian; cửa sổ 5, bán kính 0,6m.')],
 [cell('<b>Bottom-contact + grazing snap</b>'),cell('<b>92/92</b>'),cell('<b>0,275</b>'),cell('<b>0,589</b>'),cell('<b>0</b>'),cell('Thêm refiner chân lửa và snap tia sượt cạnh cột.')],]
story += [table(rr,[47*mm,23*mm,23*mm,23*mm,18*mm,135*mm],padd=4),P('Ở bước cuối: 0 false XYZ; 80/92 frame nằm trong 0,5 m. Các số này vẫn thuộc test tổng hợp.', 'SmallX'),Spacer(1,6),fit_image(IMG_3D,260*mm,108*mm),P('Hai ca mục tiêu: scene_00206_frame_002 giảm lỗi XYZ 1,308 m -> 0,069 m nhờ điểm tiếp xúc đáy; scene_00208_frame_001 được grazing snap sau khi tia estimated trượt mép cột, sai số 0,577 m.','CaptionX'),P('Với camera mô phỏng gốc, bước cuối mean 0,223 m và P95 0,539 m. Không dùng con số này thay cho estimated-camera metric; hai điều kiện tách riêng mức ảnh hưởng của pose camera.','SmallX'),PageBreak()]

# PAGE 7 calibration
story += [P('7. Calibration và cách đọc kết quả 3D','H1X'),P('Intrinsics K chuyển pixel thành tia camera; extrinsics R,t đưa tia sang world. Distortion được xử lý riêng trước phép chiếu. EXIF orientation, crop hoặc resize phải đi cùng phép biến đổi tọa độ và K tương ứng.','BodyX')]
math=[
 [cell('Camera intrinsic K','CellHead'),cell('Pixel -> camera ray','CellHead'),cell('World ray','CellHead')],
 [cell('K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]<br/>fx, fy: tiêu cự pixel; cx, cy: tâm ảnh.'),cell('p=[u,v,1]^T<br/>rc = normalize(K^-1 p_undistorted)'),cell('Quy ước code: Xc=R Xw+t<br/>Cw=-R^T t<br/>dw=normalize(R^T rc)<br/>Xw(lambda)=Cw+lambda dw')]]
story += [table(math,[80*mm,82*mm,107*mm],padd=5),Spacer(1,6),P('Ma trận nội quan checkerboard Set B đã lưu','H2X'),table([[cell('K - ảnh 2048 x 1536','CellHead'),cell('Distortion 5 hệ số','CellHead'),cell('Chất lượng fit','CellHead')],[cell('[[1609.629, 0, 1061.805],<br/> [0, 1605.754, 757.829],<br/> [0, 0, 1]]'),cell('[0.190808, -0.738520,<br/> -0.005179, 0.009941,<br/> 1.141373]'),cell('RMS 0,761 px; mean 0,560 px;<br/>median 0,482 px; P95 1,636 px.')]], [93*mm,83*mm,93*mm],padd=4),P('Đây là K của điện thoại Set B, không phải camera CCTV và không phải K dùng để thay camera của synthetic ray-mesh benchmark. Dùng đúng K theo camera mode, độ phân giải/crop; distortion xử lý trước phép chiếu.','SmallX'),Spacer(1,6),P('Các điểm kiểm tra tính hợp lệ','H2X')]
valid=[[cell('Thành phần','CellHead'),cell('Trạng thái trong benchmark','CellHead'),cell('Rủi ro nếu thiếu/sai','CellHead')],
 [cell('Intrinsics K + distortion'),cell('Có cấu hình camera trong môi trường synthetic; dữ liệu intrinsics điện thoại riêng chưa ghép vào benchmark này.'),cell('Sai tiêu cự/tâm ảnh làm hướng ray lệch; resize/crop không cập nhật K tạo bias.')],
 [cell('Extrinsics R,t'),cell('Pose estimated/original được đánh giá riêng trên camera mô phỏng.'),cell('Pose thật của CCTV chưa đo cùng frame; không dùng identity để thay.')],
 [cell('Mesh + scale'),cell('Mesh/phòng synthetic có bề mặt sàn, tường và support surfaces trong ray-mesh benchmark.'),cell('Thiếu mặt bàn/cột hoặc sai scale/origin sẽ cho giao điểm sai dù ray hợp lệ.')],
 [cell('Ground truth XYZ'),cell('Có đồng bộ nhãn XYZ trong test tổng hợp.'),cell('Chưa có đo độc lập tại phòng/camera thật; hiện không thể tuyên bố độ chính xác ngoài đời.')]]
story += [table(valid,[42*mm,111*mm,116*mm],padd=4),Spacer(1,6),P('<b>Quick test:</b> Depth3D quick_test.py đạt 37/37 assertions. Đây là kiểm thử hợp đồng cục bộ cho depth, intrinsics, XYZ và pipeline; không phải đánh giá ngoại nghiệp của calibration.','BodyX'),P('Phân biệt bộ 144 frame tổng hợp ray-mesh với dữ liệu thực_fire_inference: bộ ảnh thực trước đó chỉ có 60 ảnh, detector thấy lửa ở 15 ảnh; chưa có K/R/t, mesh và XYZ GT đồng bộ để tính sai số metric.','SmallX'),PageBreak()]

# PAGE 8 next steps
story += [P('8. Hạn chế, kết luận và kế hoạch tiếp theo','H1X'),P('Kết quả có ý nghĩa nhất','H2X')]
story += [P('2D: P0 giảm mean 2,38 px và giảm bốn lỗi trên 100 px so với V4 trên validation; mở ROI tăng độ phủ GT nhưng chưa tự sửa keypoint. Refinement đáy + crop 960 giảm thêm một lỗi lớn, giữ new100=0 trong replay. 3D: phối hợp bottom-contact và grazing snap đưa coverage từ 91/92 lên 92/92, đồng thời giảm mean 0,283 -> 0,275 m trong mô phỏng.','BodyX')]
plan=[[cell('Ưu tiên tuần tới','CellHead'),cell('Cách thực hiện','CellHead'),cell('Cổng chấp nhận','CellHead')],
 [cell('<b>1. Giảm tail 2D còn lại</b>'),cell('Phân nhóm 44 ca >100 theo GT ngoài ROI, candidate miss, selector sai, box cắt chân và nhãn mơ hồ. Rà contact sheet với ảnh gốc/GT/pred.'),cell('Báo cứu được, ca regression, mean, PCK25/50, FP và >100 trên scene-grouped holdout.')],
 [cell('<b>2. Làm ROI scorer đáng tin</b>'),cell('Sửa crop-to-image mapping của P2; ghi preview tự động. Dùng OOF/grouped scenes và hard negatives; giữ V4 nếu ứng viên mới không đủ chắc.'),cell('ROI GT coverage + candidate hit-rate tăng; giảm >100 mà PCK/FP không xấu đi; ngưỡng chốt từ train-stop.')],
 [cell('<b>3. Kiểm định ray-mesh thật</b>'),cell('Một phòng/camera cố định: checkerboard để lấy K/distortion; điểm 3D đo được + solvePnP để lấy R,t; đo mesh mét và bề mặt đỡ; đồng bộ GT chân lửa.'),cell('Báo coverage, XYZ mean/median/P95, lỗi theo mặt phẳng/khoảng cách/góc tia; giữ camera/scene ngoài train.')],
 [cell('<b>4. Kiểm tra ổn định video</b>'),cell('Chạy temporal median trên video thật có dropout/occlusion; log frame đầu, latency, reset scene và drift.'),cell('Không cải thiện accuracy bằng nhìn trước frame; không trộn dữ liệu tổng hợp với thực trong cùng một kết luận.')],]
story += [table(plan,[45*mm,139*mm,85*mm],padd=4),Spacer(1,7),P('Kết luận dùng khi báo cáo','H2X'),P('“Đến ngày 19/11, nhánh 2D giảm mean validation từ 27,65 xuống 25,09 px và số lỗi trên 100 px từ 49 xuống 44; nhánh 3D synthetic đạt 92/92 XYZ, mean 0,275 m, P95 0,589 m. Đây là kết quả phát triển và mô phỏng; bước kế tiếp là giảm tail trên split theo cảnh và xác nhận ray-casting với calibration, mesh, ground truth đo thật.”','CallX'),Spacer(1,6),P('Nguồn nội bộ: FireGrounder-V3 output/v4_research_rescue, v4_bottom_contact_coordinated_final, report_week_2026_11_19; SAM_Experiment output/dl_yolo_room, ray_mesh_refinement, mesh_stability, contact_grazing. Mẫu bố cục và danh mục bài báo tham khảo: FireGrounder-FlameFoot-2026-11-13-literature-3d-detailed-v2.pdf.','FootX')]

doc.build(story,onFirstPage=header_footer,onLaterPages=header_footer)
print(OUT)




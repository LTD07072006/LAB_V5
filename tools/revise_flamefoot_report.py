"""Create the shorter, case-focused revision of the November FlameFoot report."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageOps
from reportlab.lib import colors

from build_flamefoot_weekly_report import (
    Book, DATA, HEADERS, H, INNER, M, MUTED, NAVY, OUT, ROOT, SOURCES, STEM, W, WIDTHS,
    assemble, fmt, font, metric_rows, read,
)

COLORS = {"G": "#41f4a8", "V4": "#62c8ff", "S": "#e2b5ff", "H": "#ff9a57", "R": "#ff9a57"}


class Revision(Book):
    def page(self, title, kicker=None):
        if self.number:
            self.c.showPage()
        self.number += 1
        self.text(title, M, H-54, 24, NAVY, True)
        self.c.setStrokeColor(colors.HexColor("#ccd5dd"))
        self.c.line(M, 40, W-M, 40)
        self.text("FireGrounder-V3  |  30/10 - 05/11/2026", M, 24, 8.8, MUTED)
        self.text(str(self.number), W-M-12, 24, 9, MUTED)
        self.y = H-76


def open_rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def dashed(draw, rect, color, width=3):
    x0, y0, x1, y1 = rect
    for start, end, axis in ((x0, x1, y0), (x0, x1, y1)):
        for x in range(math.floor(start), math.ceil(end), 15):
            draw.line((x, axis, min(end, x+9), axis), fill=color, width=width)
    for start, end, axis in ((y0, y1, x0), (y0, y1, x1)):
        for y in range(math.floor(start), math.ceil(end), 15):
            draw.line((axis, y, axis, min(end, y+9)), fill=color, width=width)


def focus_rect(size, points, padding):
    width, height = size
    x, y = zip(*points)
    dx, dy = padding
    return (max(0, math.floor(min(x)-dx)), max(0, math.floor(min(y)-dy)),
            min(width, math.ceil(max(x)+dx)), min(height, math.ceil(max(y)+dy)))


def symbol(draw, x, y, tag, color, size):
    r = size
    if tag == "G":
        draw.line((x-r,y,x+r,y), fill="#142334", width=5)
        draw.line((x,y-r,x,y+r), fill="#142334", width=5)
        draw.line((x-r,y,x+r,y), fill=color, width=3)
        draw.line((x,y-r,x,y+r), fill=color, width=3)
    elif tag == "V4":
        draw.ellipse((x-r,y-r,x+r,y+r), outline="#142334", width=5)
        draw.ellipse((x-r,y-r,x+r,y+r), outline=color, width=3)
    elif tag == "S":
        points = [(x,y-r),(x+r,y),(x,y+r),(x-r,y),(x,y-r)]
        draw.line(points, fill="#142334", width=6)
        draw.line(points, fill=color, width=3)
    else:
        draw.rectangle((x-r,y-r,x+r,y+r), outline="#142334", width=5)
        draw.rectangle((x-r,y-r,x+r,y+r), outline=color, width=3)


OFFSETS = {"G": (-37, 28), "V4": (18, -40), "S": (22, 24),
           "H1": (-58, -42), "H2": (19, 31), "H3": (20, -47)}


def panel(canvas, source, region, origin, size, boxes, points, annotate):
    x0, y0, x1, y1 = region
    w, h = size
    scale = min(w/(x1-x0), h/(y1-y0))
    rw, rh = max(1, round((x1-x0)*scale)), max(1, round((y1-y0)*scale))
    image = source.crop(region).resize((rw,rh), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)

    def xy(p):
        return (p[0]-x0)*rw/(x1-x0), (p[1]-y0)*rh/(y1-y0)

    for tag, b in boxes:
        rectangle = (*xy(b[:2]), *xy(b[2:]))
        if tag == "V4":
            dashed(draw, rectangle, COLORS[tag])
        else:
            draw.rectangle(rectangle, outline=COLORS[tag], width=3)
    for tag, point in points:
        x, y = xy(point)
        if not (0 <= x < rw and 0 <= y < rh):
            continue
        color = COLORS.get(tag, COLORS["H"])
        symbol(draw, x, y, tag, color, 8 if annotate else 5)
        if annotate:
            dx, dy = OFFSETS[tag]
            fx, fy = min(max(4, x+dx), rw-43), min(max(4, y+dy), rh-25)
            draw.line((x, y, fx+12, fy+10), fill=color, width=1)
            draw.rounded_rectangle((fx,fy,fx+35,fy+20), radius=3, fill="#172536")
            draw.text((fx+4,fy), tag, font=font(16, True), fill=color)
    px, py = origin
    canvas.paste(image, (px+(w-rw)//2, py+(h-rh)//2))


def case_figure(path, output, boxes, points, focus, pad=(55, 72)):
    image = open_rgb(path)
    canvas = Image.new("RGB", (1020, 555), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 4), "Toàn ảnh", font=font(24, True), fill="#22364a")
    draw.text((386, 4), "Vùng phóng to", font=font(24, True), fill="#22364a")
    panel(canvas, image, (0,0,image.width,image.height), (8,43), (350,498), boxes, points, False)
    panel(canvas, image, focus_rect(image.size, focus, pad), (382,43), (630,498), boxes, points, True)
    canvas.save(output, quality=94, optimize=True)


def gold_figure(row, output, tags, pad):
    names = {"G": "GT", "S": "SELECT"}
    points = [(tag, row["point_px"][names.get(tag, tag)]) for tag in tags]
    case_figure(DATA/"test/images"/row["image"], output, [("G",row["gt_box"]),("V4",row["v4_box"])],
                points, [point for _, point in points], pad)


def contact_figure(output, sample, annotation):
    image = open_rgb(DATA/"val/images"/sample["image"]).crop(sample["crop_bounds"]).resize(
        (440, 360), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    x0,y0,x1,y1 = annotation[1]
    rect = (x0*4.4, y0*3.6, x1*4.4, y1*3.6)
    draw.rectangle(rect, outline=COLORS["R"], width=4)
    draw.text((rect[0],rect[1]-24), "R", font=font(21, True), fill=COLORS["R"], stroke_width=2, stroke_fill="#101820")
    image.save(output, quality=94)


def read_outputs(stage):
    with ZipFile(OUT/f"{STEM}-images.zip") as archive:
        manifest = json.loads(archive.read("image_manifest.json"))
    gold = {r["image"]: r for r in manifest["gold200"]}
    for name, tags, pad in (
        ("test_1097.jpg", ("G","V4","S"), (45,62)),
        ("test_95.jpg", ("G","V4","S","H1"), (47,62)),
        ("test_451.jpg", ("G","V4"), (80,105)),
        ("test_594.jpg", ("G","V4","H1","H2","H3"), (48,48)),
    ):
        gold_figure(gold[name], stage/name, tags, pad)
    row = next(r for r in manifest["tile_background"] if r["image"] == "test_100.jpg")
    tile = row["tile"]
    case_figure(DATA/"test/images"/row["image"], stage/row["image"], [("V4",tile["box"])],
                [("V4",tile["point"])], [tile["box"][:2],tile["box"][2:]], (26,26))
    data = read(SOURCES["box_candidates"])
    row = next(r for r in data["splits"]["multi_test"] if r["image"] == "test_492.jpg")
    first, second = row["candidates"][:2]
    case_figure(DATA/"test/images"/row["image"], stage/row["image"],
                [("G",row["gt_box"]),("V4",first["box"]),("S",second["box"])],
                [("G",row["gt_px"]),("V4",first["point"]),("S",second["point"])],
                [row["gt_px"],first["point"],second["point"]], (95,160))
    contact = next(r for r in read("output/v4_visual/contact_sample.json") if r["image"]=="val_1213.jpg")
    annotation = read(SOURCES["contacts"])["annotations"][contact["image"]]
    contact_figure(stage/"val_1213_contact.jpg", contact, annotation)
    return gold


def caption_pair(book, left, right):
    width = (INNER-18)/2
    y = book.y
    book.paragraph(left, size=10.5, width=width)
    end = book.y
    book.y = y
    book.paragraph(right, size=10.5, width=width, x=M+width+18)
    book.y = min(end, book.y)


def make_report(output, stage, d, tables):
    book = Revision(output)
    book.page("FireGrounder-V3 · Định vị chân lửa 2D")
    book.paragraph("Báo cáo tuần 30/10 - 05/11/2026", 12, after=15, color=MUTED)
    book.paragraph("V4 Targeted được huấn luyện trên Kaggle trong 60 epoch, với đầu vào 768 px. "
                   "Dữ liệu gốc là Home Fire Dataset. Tập train của V4 có 5.412 mẫu sau khi thêm ảnh nền. "
                   "Gold-200 gồm 93 ảnh đã rà từ bộ cũ và 107 ảnh bổ sung. Mỗi ảnh có một box nhãn chính. "
                   "Dò ô còn được kiểm tra riêng trên 448 ảnh có nhãn nền.")
    selected = [tables["automatic"][i] for i in (0,1,3,4,7,9)]
    book.table(HEADERS, metric_rows(selected), WIDTHS, highlight=(5,))
    book.paragraph("Bộ chọn crop hai ngưỡng giữ đủ 200 dự đoán. So với V4 + dò ô 0,25, median giảm "
                   "<b>6,99 xuống 6,79 px</b>. Hai mốc 25 và 50 px đều có thêm một ảnh đạt. "
                   "ProbPose có điều kiện cũng đạt 182/200 ở 50 px, với P90 thấp hơn (41,07 px) và median cao hơn (7,90 px).")
    book.paragraph("Sai số là khoảng cách Euclid từ điểm dự đoán đến điểm nhãn trên ảnh gốc. Median, MAE và P90 "
                   "chỉ tính trên ảnh có điểm; PCK tính trên toàn tập và tính ảnh bỏ sót là trượt. "
                   "PCK@25 và PCK@50 lần lượt đếm số ảnh có sai số không quá 25 và 50 px.", 10, color=MUTED)

    book.page("Quy ước gán nhãn")
    book.paragraph("Điểm chân lửa là vị trí tiếp xúc thấp nhất còn nhìn thấy giữa lửa và vật cháy. "
                   "Khi có nhiều đám rời nhau, gán một điểm cho đám lớn nhất. Khi bị che một phần, gán theo phần còn thấy. "
                   "Tọa độ tính từ góc trái trên, trục x sang phải và trục y hướng xuống.")
    label = (DATA/"test/labels/test_95.txt").read_text(encoding="utf-8").strip()
    book.table(("Trường trong nhãn YOLO pose", "Ý nghĩa"),
               [("class", "0 là lớp lửa."),
                ("cx, cy, w, h", "Tâm, chiều rộng và chiều cao của box, chuẩn hóa theo kích thước ảnh."),
                ("kx, ky", "Tọa độ chân lửa chuẩn hóa. Đổi về pixel bằng (kx × W, ky × H)."),
                ("v", "Cờ visibility. Bản xuất YOLO của tập này ghi 1 cho điểm đã gán. Ảnh nền có tệp nhãn rỗng.")],
               [250, INNER-250], size=10)
    book.paragraph(f"<b>Dòng nhãn của test_95.jpg (1920 × 1080)</b><br/><font name='Courier'>{label}</font><br/>"
                   "Hai cột tọa độ chân lửa cho điểm G xấp xỉ <b>(1076, 591) px</b>.", size=10.3, after=9)
    y = book.y
    book.image(stage/"val_1213_contact.jpg", width=249, height=180)
    bottom = book.y
    book.y = y-10
    book.paragraph("<b>Nhãn phụ trên crop val_1213</b><br/>"
                   "Khung cam R bao vùng lửa tiếp xúc với mép trên của vật cháy. "
                   "Nhãn <font name='Courier'>[32, 72, 68, 83]</font> là hai góc (x trái, y trên, x phải, y dưới) "
                   "theo lưới 0-100 của crop.<br/><br/>"
                   "<b>visible</b> có vùng tiếp xúc nhìn thấy; <b>occluded</b> là vùng bị che; "
                   "<b>ambiguous</b> là ảnh chưa xác định rõ. Lượt thử có 20, 6 và 10 crop tương ứng.",
                   size=10.5, width=INNER-275, x=M+275)
    book.y = min(book.y,bottom)

    book.page("So sánh checkpoint và các head")
    book.paragraph("11 checkpoint được chạy lại trên cùng Gold-200, với imgsz 768, confidence 0,15, NMS IoU 0,70 "
                   "và chọn box lớn nhất. Gộp các cặp best/last khi bảng số liệu trùng nhau.")
    ck = dict(tables["checkpoints"])
    rows = [("V4 best / last",ck["V4 best"]),("V3 best",ck["V3 best"]),("V3 last",ck["V3 last"]),
            ("Baseline best",ck["Baseline best"]),("Baseline last",ck["Baseline last"]),
            ("Primary run 1 best / last",ck["Primary run 1 best"]),
            ("Primary run 2 best",ck["Primary run 2 best"]),("Primary run 2 last",ck["Primary run 2 last"]),
            ("Kaggle older best",ck["Kaggle older best"])]
    book.table(HEADERS,metric_rows(rows),WIDTHS,highlight=(0,),size=9.4)
    book.paragraph("V3 best có median 5,86 px và P90 121,60 px. Với cùng quy tắc chọn box, "
                   "V4 best có median 7,28 px và P90 65,08 px. Chọn V4 theo confidence đưa PCK@50 "
                   "từ 174 lên 178/200 trên cùng 196 ảnh có điểm.",size=10.3)
    book.paragraph("<b>Thử trên box V4.</b> RTMPose-t/SimCC lấy điểm trực tiếp đạt 169/200 ở 50 px trên nhánh đủ 200 ảnh. "
                   "Residual giảm median 7,28 xuống 7,12 px trên 196 box nhưng PCK@50 giữ 174/200. "
                   "ExtraTrees đạt 164/200 và 181/200 ở hai mốc. Head uncertainty và cách xếp theo confidence đều đưa được 9/22 ca lệch trên 50 px vào nhóm 49 ảnh ưu tiên crop.",
                   size=10)

    book.page("Hai ca bộ chọn sửa được")
    book.paragraph("<b>G</b> dấu cộng xanh lá là điểm nhãn. <b>V4</b> vòng xanh lam là điểm V4. "
                   "<b>S</b> hình thoi tím là điểm bộ chọn. <b>H1-H3</b> ô vuông cam là các ứng viên từ head hai bước. "
                   "Khung xanh lá liền là box nhãn, khung xanh lam đứt là box V4. Khung tím ở ảnh nhiều box đánh dấu box được chọn lại.", size=10.6)
    book.pair(stage/"test_1097.jpg",stage/"test_95.jpg",270)
    caption_pair(book,
        "<b>test_1097.jpg · 26,00 → 23,48 px</b><br/>"
        "Điểm trộn S dịch về phía G đủ để qua mốc 25 px. "
        "G nằm thấp hơn mép dưới box nhãn khoảng 13 px; box bao phần lửa nhìn thấy, "
        "còn điểm G đánh dấu chỗ lửa gặp vật cháy.",
        "<b>test_95.jpg · 52,99 → 44,99 px</b><br/>"
        "Điểm từ crop lật ngang kéo sai số qua mốc 50 px. H1 gần G hơn, lệch 10,92 px, "
        "nhưng điểm bộ chọn xuất ra là S. Ca này cho thấy dư địa của tập ứng viên.")
    book.paragraph("Bộ chọn đổi điểm trên 66 ảnh Gold. Có 42 ảnh gần nhãn hơn và 24 ảnh xa hơn. "
                   "Hai ca trên lần lượt đi từ trượt sang đạt ở mốc 25 và 50 px.", size=10.2)

    book.page("Dò ô ảnh và báo lửa trên nền")
    holdout = {r["name"]:r for r in d["threshold"]["holdout"]}
    order = [("full","V4 toàn ảnh"),("raw_tile","Dò ô thô 0,15"),("tile_0.25","Dò ô 0,25"),
             ("tile_0.35","Dò ô 0,35"),("tile_0.50","Dò ô 0,50"),("verified_tile","Xác minh bằng lưới thứ hai")]
    rows = []
    for key, label in order:
        r = holdout[key]
        bg, gold = r["background_test"], r["gold200"]
        rows.append((label, f"{bg['total_fp']}/448 ({fmt(100*bg['total_fp']/448,1)}%)",
                     f"+{bg['tile_added_fp']}", f"{gold['detected']}/200", f"{gold['within50']}/200"))
    book.table(("Cấu hình", "Ảnh nền báo lửa", "Thêm do ô", "Gold có điểm", "PCK@50 Gold"),
               rows,[266,160,100,110,INNER-636],highlight=(2,),size=9.4)
    book.pair(stage/"test_451.jpg",stage/"test_100.jpg",191)
    caption_pair(book,
        "<b>test_451.jpg · box dò ô lệch vùng lửa</b><br/>"
        "Box xanh lam nằm phía trên box nhãn. Điểm lệch 562,74 px. "
        "Ngưỡng 0,35 loại dự đoán này và làm độ phủ Gold giảm xuống 199 ảnh.",
        "<b>test_100.jpg · báo lửa trên ảnh nhãn nền</b><br/>"
        "Box từ ô ảnh bao một vùng mây/khói sáng, confidence 0,919. "
        "Dự đoán qua bước xác minh bằng lưới thứ hai.")
    book.paragraph("Ngưỡng 0,25 được chọn trên 406 ảnh nền và 415 ảnh lửa nhỏ validation. "
                   "Nó giữ 5/5 ca cứu đúng trong 50 px và giảm số báo thêm từ 70 xuống 39 trên validation.",size=9.9)

    book.page("Chọn box và sinh điểm mới")
    book.pair(stage/"test_492.jpg",stage/"test_594.jpg",266)
    caption_pair(book,
        "<b>test_492.jpg · sai vùng lửa</b><br/>"
        "V4 hạng 1 chọn đám lửa bên phải. Bộ chọn ngữ cảnh đổi sang box thứ hai ở bên trái, "
        "đạt IoU 0,93 với box nhãn và giảm sai số <b>688,61 xuống 45,86 px</b>.",
        "<b>test_594.jpg · đúng vùng, sai chân lửa</b><br/>"
        "V4 giữ đúng vùng lò sưởi nhưng điểm lệch <b>102,83 px</b>. "
        "H1 lệch 121,32 px, trong khi H2 chỉ lệch <b>9,81 px</b> ở phía trái của chân lửa. "
        "Để cứu ca này, bộ chọn phải chọn được H2.")
    result = d["box"]["results"]
    rows = []
    for split,title in (("validation","Validation lọc ảnh gần trùng"),("gold","Gold-200"),
                        ("multi_test","Test nhiều box nhãn")):
        group = result[split]["all"]
        n = group["v4"]["metrics"]["n"]
        rows.append((title,*(f"{group[k]['metrics']['within50']}/{n}" for k in ("v4","locked","oracle_top3"))))
    book.table(("Tập", "V4 hạng 1 · PCK@50", "Bộ chọn · PCK@50", "Oracle top 3"),
               rows,[265,171,171,INNER-607],highlight=(2,),size=9.4)
    book.paragraph("Ở nhóm 25 ảnh nhiều box, top 3 có ứng viên cứu được 7 ca khi dùng nhãn để chọn. "
                   "Bộ chọn tự động cứu 1 ca. Nhóm này dùng nhãn test sẵn có, với mức rà khác Gold-200.",size=10)

    book.page("Ứng viên bổ sung và kết quả validation")
    book.paragraph("Các dòng oracle dưới đây dùng điểm nhãn để chọn ứng viên gần nhất cho từng ảnh. "
                   "Chúng đo chất lượng của tập ứng viên khi đã biết đáp án.")
    book.table(HEADERS,metric_rows(tables["oracles"]),WIDTHS,highlight=(1,2),size=9.4)
    book.paragraph("Thêm ứng viên từ head hai bước học bằng nhãn điểm giúp oracle có thêm 10 ảnh trong 25 px và 6 ảnh trong 50 px. "
                   "Khi dùng H1 trực tiếp cho mọi ảnh, median là <b>10,46 px</b> và PCK@50 là <b>172/200</b>. "
                   "Mốc 3,41 px thuộc dòng oracle có nhãn phụ.")
    book.paragraph("<b>DINOv3.</b> Xếp hạng theo cặp trên các ứng viên cũ đạt 5,87 px, 166/200 ở 25 px và 182/200 ở 50 px "
                   "trên Gold. Trên validation, PCK@25 giảm từ 353 xuống 350/403 và P90 tăng từ 29,66 lên 31,17 px. "
                   "Kết quả tự động đã qua validation giữ mốc 6,79 px.",size=10.4)
    book.paragraph("<b>Rà nhãn và che khuất.</b> Rà 32 ảnh train/validation và đánh dấu 14 ca cần loại trong bản thử nghiệm. "
                   "Cân bằng theo cảnh và nhóm lỗi giảm median validation từ 5,43 xuống 5,28 px, "
                   "nhưng Gold đạt 7,02 px. Với chỉ 3 ca che khuất trong train, head nhãn phụ gọi cả 10 crop validation rõ trạng thái là nhìn thấy, "
                   "gồm 3 ca bị che.",size=10.4)

    book.page("Đầu ra huấn luyện và nguồn số liệu")
    run = ROOT/"kaggle_outputs/flamefoot-train/runs/v4_targeted"
    book.pair(run/"results.png",run/"val_batch0_pred.jpg",258)
    caption_pair(book,
        "<b>Đường cong của 60 epoch.</b> Trên validation của lượt train, mAP50 tăng từ 38,4% lên 89,7% cho box "
        "và từ 57,4% lên 91,3% cho pose (epoch 1 và 60 trong results.csv).",
        "<b>Batch validation do Kaggle xuất.</b> Box và điểm trên ảnh là dự đoán từ lượt train. "
        "Benchmark Gold-200 đo khoảng cách điểm bằng pixel ảnh gốc.")
    book.table(("Phần", "Tệp đối chiếu trong dự án"),[
        ("Nhãn và checkpoint", "docs/KEYPOINT_CONVENTION.md · output/gold_200_clean.json · output/flamefoot_checkpoint_benchmark.json"),
        ("Dò ô và chọn điểm/box", "output/v4_tile_threshold.json · output/v4_crop_selector/benchmark.json · output/v4_box_context/benchmark.json"),
        ("Ứng viên và nhãn vùng tiếp xúc", "kaggle_outputs/flamefoot-visual-ranking-spatial/v4_visual/benchmark.json · output/v4_visual/contact_annotations.json"),
    ],[222,INNER-222],size=9.2)
    book.paragraph("Gold-200 đã được xem qua nhiều lượt thử. Chia cảnh hiện dựa một phần vào ảnh gần trùng "
                   "vì dữ liệu thiếu mã clip đầy đủ.",size=9.6,color=MUTED)

    book.page("Vấn đề còn gặp và kế hoạch tuần sau")
    book.paragraph("06/11 - 12/11/2026", size=10, after=15, color=MUTED)
    book.paragraph("<b>1. Chọn nhầm điểm trong cùng box</b><br/>"
                   "Ở test_594, H2 lệch 9,81 px trong khi điểm V4 lệch 102,83 px. "
                   "Lượt xếp hạng bằng DINOv3 trước đó làm PCK@25 giảm trên validation. "
                   "Tuần sau, giữ nguyên box, thêm H1-H3 vào bộ chọn nhẹ và chỉ đổi điểm khi chênh lệch điểm xếp hạng đủ lớn. "
                   "Trên validation, đếm riêng số ảnh được cứu và số ảnh từ đạt thành trượt ở 25 và 50 px.", after=14)
    book.paragraph("<b>2. Dò ô còn báo nhầm trên ảnh nền</b><br/>"
                   "Dò ô ở ngưỡng 0,25 tăng số ảnh nền báo lửa từ 92 lên 170/448. Ca test_100 vẫn qua hai lưới. "
                   "Thử lọc ứng viên dò ô bằng cả crop và vùng xung quanh trên validation, tập trung vào mây sáng, đèn và phản xạ. "
                   "Mục tiêu khi chấm lại là giảm báo nhầm về tối đa 153/448 (mức của ngưỡng 0,35), "
                   "đồng thời giữ đủ 200 điểm và ít nhất 181/200 ảnh trong 50 px với nhánh dò ô.", after=14)
    book.paragraph("<b>3. Thiếu mẫu chân lửa bị che và cảnh nhiều đám lửa</b><br/>"
                   "Head nhãn phụ bỏ sót cả 3 ca che khuất trong validation. Trên 25 ảnh nhiều box, bộ chọn đạt 17/25 "
                   "ở 50 px, trong khi dùng nhãn để chọn trong top 3 đạt 23/25. Rà thêm các cảnh độc lập, ưu tiên chân lửa bị che "
                   "và các đám lửa có kích thước tương đương. Ghi box chính, điểm G và trạng thái nhìn thấy trước khi thử lại hai head. "
                   "Báo riêng số ca che được nhận ra và PCK@50 của nhóm nhiều box.", after=14)
    book.paragraph("<b>Chốt lượt thử.</b> Chia theo clip khi có mã, gom ảnh gần trùng theo cảnh và giữ riêng một nhóm để kiểm tra. "
                   "Chốt ngưỡng trên validation trước khi chấm Gold-200. Với bộ chọn mới, mục tiêu trên Gold là "
                   "median dưới 6,79 px, giữ 200 dự đoán và đạt ít nhất 165/200 trong 25 px, 182/200 trong 50 px. "
                   "So thêm MAE và P90 trên cùng tập ảnh có điểm để kiểm tra các ca lệch lớn.", size=10.4)
    book.c.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT/f"{STEM}-ban-sua.pdf")
    args = parser.parse_args()
    stage = ROOT/"tmp/pdfs/flamefoot_revision"
    stage.mkdir(parents=True,exist_ok=True)
    read_outputs(stage)
    d = {key:read(value) for key,value in SOURCES.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    make_report(args.output,stage,d,assemble(d))
    print(args.output)


if __name__ == "__main__":
    main()

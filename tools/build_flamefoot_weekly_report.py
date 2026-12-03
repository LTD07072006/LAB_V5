"""Build the 30 October to 5 November 2026 FireGrounder report from saved runs."""
from __future__ import annotations

import argparse
import html
import json
import math
import shutil
import statistics
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/pdf"
STEM = "FireGrounder-FlameFoot-2026-11-05"
DATA = ROOT / "datasets/home-fire-dataset"
FONT_DIR = Path("C:/Windows/Fonts")
SOURCES = {
    "labels": "output/gold_200_clean.json",
    "train": "kaggle_outputs/flamefoot-train/runs/v4_targeted/manifest.json",
    "legacy": "output/benchmark_scored.json",
    "checkpoints": "output/flamefoot_checkpoint_benchmark.json",
    "inference": "output/v4_inference_ablation.json",
    "consensus": "output/v4_consensus_benchmark.json",
    "rtmpose": "output/rtmpose_v4/benchmark.json",
    "uncertainty": "output/v4_uncertainty/benchmark.json",
    "probpose": "output/v4_probpose/benchmark.json",
    "audit": "output/flame_foot_candidate_audit/benchmark.json",
    "selector1": "kaggle_outputs/flamefoot-candidate-selector-v1/flamefoot_selector_output/benchmark.json",
    "residual": "kaggle_outputs/flamefoot-residual-head-v1/flamefoot_residual_output/benchmark.json",
    "background": "kaggle_outputs/flamefoot-tile-background/v4_tile_background.json",
    "threshold": "output/v4_tile_threshold.json",
    "selector2": "output/v4_crop_selector/benchmark.json",
    "box": "output/v4_box_context/benchmark.json",
    "box_candidates": "kaggle_outputs/flamefoot-box-context/v4_box_candidates.json",
    "review": "output/v4_label_balance/review_decisions.json",
    "balance": "output/v4_label_balance/benchmark.json",
    "visual": "kaggle_outputs/flamefoot-visual-ranking-spatial/v4_visual/benchmark.json",
    "cohort": "output/v4_visual/cohort.json",
    "contacts": "output/v4_visual/contact_annotations.json",
    "hardneg": "output/hard_negatives.json",
}


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def fmt(value, places=2):
    return "-" if value is None else f"{value:.{places}f}".replace(".", ",")


def metrics(obj, errors=None):
    def first(*names):
        return next((obj[k] for k in names if k in obj), None)
    median = first("median_px", "median")
    if median is None and errors:
        median = statistics.median(errors)
    mean = first("mae_px", "mae")
    if mean is None and errors:
        mean = statistics.mean(errors)
    return {"n": first("detected", "with_prediction", "n"), "median": median,
            "mae": mean, "p90": first("p90_px", "p90"),
            "p10": first("within10", "within_10px"),
            "p25": first("within25", "within_25px"), "p50": first("within50", "within_50px")}


def errors(rows, key):
    return [r[key] for r in rows if r.get(key) is not None]


def assemble(d):
    checkpoints = [(name, metrics(value)) for name, value in d["checkpoints"]["results"].items()]
    inf = d["inference"]["gold_ranking_repeat"]["results"]
    cons = d["consensus"]["splits"]["gold"]["confidence"]
    p = d["probpose"]["gold"]["confidence+tile"]
    rtm = d["rtmpose"]["gold"]["confidence+tile"]["rtmpose"]["metrics"]
    sel1 = d["selector1"]
    old_errors = [r["errors_px"][r["source"]] for r in sel1["per_image"]]
    sel2 = d["selector2"]["gold200"]
    bal = d["balance"]["gold200"]
    visual = d["visual"]
    ranker = visual["rankers"]["pair_dino"]
    box = d["box"]["results"]["gold"]["all"]["locked"]
    automatic = [
        ("V4 · box lớn nhất", metrics(inf["area"]["metrics"])),
        ("V4 · confidence toàn ảnh", metrics(inf["confidence"]["metrics"])),
        ("V4 · joint toàn ảnh", metrics(inf["joint"]["metrics"])),
        ("V4 · confidence + dò ô 0,25", metrics(inf["confidence+tile"]["metrics"])),
        ("V4 · dò ô có xác minh", metrics(cons["verified_tile"]["metrics"])),
        ("V4 · confidence + RTMPose-t", metrics(rtm)),
        ("V4 · ProbPose thay mọi điểm", metrics(p["probpose"], errors(p["per_image"], "probpose_error_px"))),
        ("V4 · ProbPose có điều kiện", metrics(p["gated"], errors(p["per_image"], "gated_error_px"))),
        ("Bộ chọn ứng viên ExtraTrees", metrics(sel1["gold200"]["selector"], old_errors)),
        ("Bộ chọn crop hai ngưỡng", metrics(sel2["selector"]["metrics"])),
        ("Chọn lại box bằng ngữ cảnh", metrics(box["metrics"], errors(box["per_image"], "error_px"))),
        ("Bộ chọn sau rà nhãn", metrics(bal["review_only"]["metrics"])),
        ("Rà nhãn + cân bằng cảnh/lỗi", metrics(bal["review_balanced"]["metrics"])),
    ]
    diagnostics = [
        ("V4 · area + ô ảnh + crop", metrics(d["inference"]["gold"]["results"]["area+tile+crop"]["metrics"])),
        ("Trộn crop 25% · trượt điều kiện validation", metrics(sel2["fusion_diagnostic"]["metrics"])),
        ("DINOv3 xếp hạng · trượt điều kiện validation", metrics(ranker["gold_diagnostic"]["metrics"])),
        ("Head hai bước · lấy điểm đứng đầu", metrics(visual["spatial"]["point_only"]["gold200"]["top1"]["metrics"])),
        ("Head có nhãn phụ · lấy điểm đứng đầu", metrics(visual["spatial"]["point_contact_visibility"]["gold200"]["top1"]["metrics"])),
    ]
    oracle = [
        ("Ứng viên V4/crop/lật/trộn", metrics(visual["gold200"]["oracle_existing"]["metrics"])),
        ("Ứng viên cũ + head hai bước", metrics(visual["spatial"]["point_only"]["gold200"]["oracle_union"]["metrics"])),
        ("Ứng viên cũ + head có nhãn phụ", metrics(visual["spatial"]["point_contact_visibility"]["gold200"]["oracle_union"]["metrics"])),
        ("V4/crop/lật/ProbPose · selector v1",
         metrics(sel1["gold200"]["oracle_candidate_ceiling"],
                 [min(r["errors_px"].values()) for r in sel1["per_image"]])),
    ]
    residual = [(tag, metrics(d["residual"]["gold200"][key], errors(d["residual"]["per_image"], field)))
                for tag, key, field in (
                    ("V4 box lớn nhất", "baseline_fixed_box", "v4_error_px"),
                    ("V4 + residual head", "residual_head_fixed_box", "residual_error_px"))]
    return {"checkpoints": checkpoints, "automatic": automatic, "diagnostics": diagnostics,
            "oracles": oracle, "residual": residual}


def font(size, bold=False):
    return ImageFont.truetype(str(FONT_DIR / ("arialbd.ttf" if bold else "arial.ttf")), size)


TINT = {"GT": "#42fcb2", "V4": "#55c7ff", "SELECT": "#c899ff",
        "DINO": "#ffdc68", "H1": "#ff7b84", "H2": "#ff7b84", "H3": "#ff7b84"}


def fit_view(image, rect, size):
    source = image.crop(rect)
    scale = min(size[0]/source.width, size[1]/source.height)
    source = source.resize((max(1, round(source.width*scale)), max(1, round(source.height*scale))),
                           Image.Resampling.LANCZOS)
    return source, (source.width/(rect[2]-rect[0]), source.height/(rect[3]-rect[1]))


def zoom_bounds(image, points, box):
    xs, ys = zip(*points)
    if box:
        xs = (*xs, box[0], box[2])
        ys = (*ys, box[1], box[3])
    dx, dy = max(55, .18*(max(xs)-min(xs))), max(55, .18*(max(ys)-min(ys)))
    return (max(0, math.floor(min(xs)-dx)), max(0, math.floor(min(ys)-dy)),
            min(image.width, math.ceil(max(xs)+dx)), min(image.height, math.ceil(max(ys)+dy)))


def overlay(panel, image, offset, rect, size, points, boxes):
    thumb, (sx, sy) = fit_view(image, rect, size)
    px, py = offset
    panel.paste(thumb, (px, py))
    draw = ImageDraw.Draw(panel)

    def xy(point):
        return (px+(point[0]-rect[0])*sx, py+(point[1]-rect[1])*sy)

    for tag, box in boxes:
        if box:
            draw.rectangle((*xy(box[:2]), *xy(box[2:])), outline=TINT[tag], width=3)
    for i, (tag, point) in enumerate(points):
        if not (rect[0] <= point[0] < rect[2] and rect[1] <= point[1] < rect[3]):
            continue
        x, y = xy(point)
        radius = {"GT": 11, "V4": 8, "SELECT": 6, "DINO": 4}.get(tag, 5)
        ink = TINT[tag]
        draw.ellipse((x-radius-2, y-radius-2, x+radius+2, y+radius+2), outline="#122337", width=2)
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), outline=ink, width=2)
        if tag.startswith("H"):
            draw.text((x+7, y+5+i%2*12), tag, font=font(13, True), fill=ink, stroke_width=2, stroke_fill="#122337")


def gold_cards(d, root):
    directory = root / "gold200"
    directory.mkdir(parents=True, exist_ok=True)
    meta = {r["filename"]: r for r in d["labels"]["records"]}
    visual = d["visual"]
    reference = {r["image"]: r for r in visual["gold200"]["reference"]["per_image"]}
    dino = {r["image"]: r for r in visual["rankers"]["pair_dino"]["gold_diagnostic"]["per_image"]}
    heads = visual["spatial"]["point_only"]["gold200"]["candidates"]
    aux_heads = visual["spatial"]["point_contact_visibility"]["gold200"]["candidates"]
    assert set(meta) == set(reference) == set(dino) == set(heads) == set(aux_heads)
    gallery = []
    for row in d["cohort"]["gold"]:
        name, gt = row["image"], row["gt_px"]
        source = row["selected"]
        best = reference[name]
        alternative = dino[name]
        points = [("GT", gt), ("V4", source["point"]), ("SELECT", best["point"]), ("DINO", alternative["point"])]
        points += [(f"H{i}", point) for i, point in enumerate(heads[name], 1)]
        panel = Image.new("RGB", (1500, 850), "#101e2c")
        draw = ImageDraw.Draw(panel)
        with Image.open(DATA / "test/images" / name) as full:
            image = ImageOps.exif_transpose(full).convert("RGB")
        boxes = [("GT", meta[name]["primary_box_xyxy"]), ("V4", source["box"])]
        focus = zoom_bounds(image, [p for _, p in points], source["box"])
        overlay(panel, image, (28, 111), (0, 0, image.width, image.height), (700, 540), points, boxes)
        overlay(panel, image, (772, 111), focus, (700, 540), points, boxes)
        draw.text((28, 18), f"{name}   •   {image.width} × {image.height}   •   Gold-200",
                  font=font(31, True), fill="white")
        draw.text((28, 74), "TOÀN ẢNH", font=font(18, True), fill="#a2b9cb")
        draw.text((772, 74), "VÙNG SO SÁNH ĐIỂM", font=font(18, True), fill="#a2b9cb")
        draw.line((28, 671, 1472, 671), fill="#446075", width=1)
        values = {tag: math.dist(gt, point) for tag, point in points}
        for i, (tag, label) in enumerate((("GT", "Nhãn chuẩn"), ("V4", "V4 + ô 0,25"),
                                          ("SELECT", "Bộ chọn tự động"), ("DINO", "DINOv3 đối chiếu"))):
            x = 28+i*360
            draw.text((x, 688), label, font=font(19, True), fill=TINT[tag])
            caption = f"x={gt[0]:.1f}, y={gt[1]:.1f}" if tag == "GT" else f"Sai số {fmt(values[tag])} px"
            draw.text((x, 720), caption, font=font(19), fill="white")
        h_values = "  •  ".join(f"{tag}: {fmt(values[tag])} px" for tag, _ in points if tag.startswith("H"))
        draw.text((28, 774), f"Head hai bước | {h_values}", font=font(18, True), fill=TINT["H1"])
        draw.text((28, 808), "H1–H3 là các ứng viên; mỗi giá trị px được đo theo nhãn chuẩn.", font=font(17), fill="#a2b9cb")
        panel.save(directory / name, quality=90, optimize=True)
        gallery.append({"image": name, "path": f"gold200/{name}", "gt_px": gt, "gt_box": boxes[0][1],
                        "v4_box": source["box"], "v4_box_source": source["source"], "errors_px": values,
                        "selected_source": best["source"], "point_px": dict(points),
                        "old_candidates": {tag: c["point"] for tag, c in row["options"].items()},
                        "aux_head_candidates": aux_heads[name]})
    assert len(gallery) == 200 and len({r["image"] for r in gallery}) == 200
    return gallery


def multi_cards(d, root):
    directory = root / "multi_box"
    directory.mkdir(parents=True, exist_ok=True)
    choices = {r["image"]: r for r in d["box"]["results"]["multi_test"]["all"]["locked"]["per_image"]}
    rows = []
    for r in d["box_candidates"]["splits"]["multi_test"]:
        name = r["image"]
        gt, options = r["gt_px"], r["candidates"]
        choice = choices[name]
        chosen = options[choice["rank"]-1]
        panel = Image.new("RGB", (1200, 800), "#101e2c")
        draw = ImageDraw.Draw(panel)
        with Image.open(DATA / "test/images" / name) as f:
            image = ImageOps.exif_transpose(f).convert("RGB")
        points = [("GT", gt), ("V4", options[0]["point"]), ("SELECT", chosen["point"])]
        points += [(f"H{i}", c["point"]) for i, c in enumerate(options[1:], 2)]
        boxes = [("GT", r["gt_box"]), ("V4", options[0]["box"]), ("SELECT", chosen["box"])]
        overlay(panel, image, (30, 83), (0, 0, image.width, image.height), (1140, 583), points, boxes)
        draw.text((30, 18), f"{name}   •   test có nhiều box lửa", font=font(29, True), fill="white")
        for x, tag, label in ((30, "GT", "Nhãn vùng chính"), (390, "V4", "Box hạng 1"), (770, "SELECT", "Bộ chọn box")):
            draw.text((x, 689), label, font=font(21, True), fill=TINT[tag])
        draw.text((390, 724), f"{fmt(choice['v4_error_px'])} px", font=font(22), fill="white")
        draw.text((770, 724), f"Hạng {choice['rank']}  •  {fmt(choice['error_px'])} px", font=font(22), fill="white")
        panel.save(directory / name, quality=89, optimize=True)
        rows.append({"image": name, "path": f"multi_box/{name}", **choice})
    return rows


def background_cards(d, root):
    directory = root / "tile_background"
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in d["background"]["test_background"]["per_image"]:
        tile = r["tile"]
        if tile is None:
            continue
        name = r["image"]
        panel = Image.new("RGB", (1100, 690), "#101e2c")
        draw = ImageDraw.Draw(panel)
        with Image.open(DATA / "test/images" / name) as f:
            image = ImageOps.exif_transpose(f).convert("RGB")
        points = [("V4", tile["point"])]
        boxes = [("V4", tile["box"])]
        overlay(panel, image, (24, 88), (0, 0, image.width, image.height), (680, 500), points, boxes)
        overlay(panel, image, (722, 88), zoom_bounds(image, [tile["point"]], tile["box"]), (353, 500), points, boxes)
        draw.text((24, 18), f"{name}  •  ảnh có nhãn nền, tín hiệu thêm từ ô ảnh",
                  font=font(26, True), fill="white")
        rule = "Qua xác minh" if r["tile_verified"] else "Bị loại khi xác minh"
        draw.text((24, 616), f"Confidence {fmt(tile['conf'], 3)}  •  {rule}",
                  font=font(24, True), fill=TINT["V4"])
        panel.save(directory / name, quality=88, optimize=True)
        rows.append({"image": name, "path": f"tile_background/{name}", "confidence": tile["conf"],
                     "tile_verified": r["tile_verified"], "tile": tile})
    assert len(rows) == 111
    return rows


def audit_assets(root):
    directory = root / "audit"
    directory.mkdir(parents=True, exist_ok=True)
    sources = [
        (ROOT / "output/v4_keypoint_audit.png", "keypoint_cases.png"),
        (ROOT / "output/review/hard_negatives.jpg", "hard_negatives.jpg"),
        (ROOT / "kaggle_outputs/flamefoot-tile-background/review_confirmed_tiles_top12.jpg", "tile_top12.jpg"),
    ]
    for folder, pattern, prefix in (
        ("flame_foot_candidate_audit", "review_*.jpg", "oracle"),
        ("v4_label_balance", "review_*.jpg", "label"),
        ("v4_visual", "contact_review_*.jpg", "contact"),
    ):
        sources.extend((p, f"{prefix}_{p.stem.split('_')[-1]}.jpg")
                       for p in sorted((ROOT / "output" / folder).glob(pattern)))
    for path, name in sources:
        shutil.copyfile(path, directory / name)
    return [{"image": name, "path": f"audit/{name}"} for _, name in sources]


def training_assets(root):
    source = ROOT / "kaggle_outputs/flamefoot-train/runs/v4_targeted"
    directory = root / "v4_training"
    directory.mkdir(parents=True, exist_ok=True)
    files = [source / name for name in ("results.png", "labels.jpg", "confusion_matrix.png",
                                       "confusion_matrix_normalized.png")]
    for pattern in ("*curve.png", "train_batch*.jpg", "val_batch*.jpg"):
        files.extend(sorted(source.glob(pattern)))
    for path in files:
        shutil.copyfile(path, directory / path.name)
    return [{"image": f.name, "path": f"v4_training/{f.name}"} for f in files]


def write_gallery(root, groups, summaries):
    gallery = {key: data for key, _, data in groups}
    (root / "image_manifest.json").write_text(json.dumps(gallery, ensure_ascii=False, indent=2), encoding="utf-8")
    (root / "benchmark_summary.json").write_text(json.dumps({"metrics": summaries, "sources": SOURCES},
                                                            ensure_ascii=False, indent=2), encoding="utf-8")
    sections = []
    for key, title, data in groups:
        cards = []
        for row in data:
            caption = ""
            if key == "gold200":
                err = row["errors_px"]
                caption = f"V4 {fmt(err['V4'])} px · bộ chọn {fmt(err['SELECT'])} px"
            elif key == "multi_box":
                caption = f"{fmt(row['v4_error_px'])} → {fmt(row['error_px'])} px"
            elif key == "tile_background":
                caption = f"Conf {fmt(row['confidence'],3)} · " + ("qua xác minh" if row["tile_verified"] else "bị loại")
            name, path = html.escape(row["image"]), html.escape(row["path"], quote=True)
            cards.append(f'<figure data-name="{name}"><a href="{path}"><img loading="lazy" src="{path}" alt="{name}"></a>'
                         f'<figcaption><strong>{name}</strong><br>{html.escape(caption)}</figcaption></figure>')
        sections.append(f'<section id="{key}"><h2>{title} <small>{len(data)} ảnh</small></h2>'
                        f'<div class="grid">{"".join(cards)}</div></section>')
    nav = " · ".join(f'<a href="#{key}">{title}</a>' for key, title, _ in groups)
    page = """<!doctype html>
<html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FireGrounder · thư viện ảnh tuần</title>
<style>
body{margin:0;background:#f1f5f8;color:#14283b;font:16px system-ui,sans-serif}
header{padding:2rem max(3vw,1rem);background:#12283c;color:#fff}main{padding:1rem max(3vw,1rem)}
h1{margin:.3rem 0}h2 small{color:#63758a;font-size:.65em;margin-left:.6em}a{color:#087b74}
header a{color:#91ffda}input{padding:.65rem;border:1px solid #aabccb;border-radius:.4rem;font:inherit}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:1rem}
figure{margin:0;background:#fff;border:1px solid #d7e0e9;border-radius:.5rem;overflow:hidden}
img{width:100%;height:auto;display:block}figcaption{padding:.6rem .8rem;color:#3a5468}
</style>
<header><p>FIREGROUNDER-V3 / FLAME_FOOT</p><h1>Thư viện ảnh đầu ra</h1>
<p>30/10 đến 05/11/2026 · Mở từng ảnh để xem toàn cảnh, crop và sai số.</p>
<nav>__NAV__</nav></header>
<main><p><label for="q">Tìm mã ảnh </label><input id="q" placeholder="Ví dụ test_95"></p>
<p><a href="image_manifest.json">Tọa độ và sai số từng ảnh</a> · <a href="benchmark_summary.json">Bảng benchmark dạng JSON</a></p>
__SECTIONS__</main>
<script>
document.querySelector('#q').addEventListener('input', e => {
  const q = e.target.value.trim().toLowerCase();
  for (const card of document.querySelectorAll('figure')) card.hidden = !card.dataset.name.toLowerCase().includes(q);
});
</script></html>"""
    (root / "index.html").write_text(page.replace("__NAV__", nav).replace("__SECTIONS__", "".join(sections)),
                                     encoding="utf-8")


NAVY = "#132a3e"
INK = "#203d53"
MUTED = "#526c80"
GREEN = "#0c7668"
LIGHT = "#edf7f4"
RULE = "#d9e2ea"
ORANGE = "#ad5c17"
W, H = landscape(A4)
M = 38
INNER = W - 2*M


class Book:
    def __init__(self, path):
        pdfmetrics.registerFont(TTFont("ArialVN", str(FONT_DIR / "arial.ttf")))
        pdfmetrics.registerFont(TTFont("ArialVN-Bold", str(FONT_DIR / "arialbd.ttf")))
        pdfmetrics.registerFontFamily("ArialVN", normal="ArialVN", bold="ArialVN-Bold")
        self.c = canvas.Canvas(str(path), pagesize=(W, H))
        self.c.setTitle("FireGrounder-V3 · Báo cáo tuần 30/10–05/11/2026")
        self.c.setAuthor("FireGrounder-V3")
        self.number = 0
        self.y = 0

    def text(self, value, x, y, size=10, color=INK, bold=False):
        self.c.setFillColor(colors.HexColor(color))
        self.c.setFont("ArialVN-Bold" if bold else "ArialVN", size)
        self.c.drawString(x, y, value.replace("–", "-"))

    def page(self, title, kicker):
        if self.number:
            self.c.showPage()
        self.number += 1
        self.c.setFillColor(colors.HexColor(NAVY))
        self.c.rect(0, H-6, W, 6, fill=1, stroke=0)
        self.text(f"FIREGROUNDER-V3  /  {kicker.upper()}", M, H-35, 9, GREEN, True)
        self.text(title, M, H-71, 26, NAVY, True)
        self.c.setStrokeColor(colors.HexColor(RULE))
        self.c.line(M, 40, W-M, 40)
        self.text("30/10 - 05/11/2026  •  Giờ Việt Nam  •  FlameFoot 2D", M, 24, 8.5, MUTED)
        self.text(f"{self.number:02d}", W-M-15, 24, 9, MUTED, True)
        self.y = H-92

    def paragraph(self, value, size=11, after=11, color=INK, width=INNER, x=M):
        style = ParagraphStyle("body", fontName="ArialVN", fontSize=size, leading=size*1.34,
                               textColor=colors.HexColor(color))
        p = Paragraph(value.replace("–", "-"), style)
        _, h = p.wrap(width, 1000)
        self.y -= h
        if self.y < 47:
            raise ValueError(f"Page {self.number}: text below footer")
        p.drawOn(self.c, x, self.y)
        self.y -= after

    def sub(self, value):
        self.y -= 15
        self.text(value, M, self.y, 13, NAVY, True)
        self.y -= 9

    def table(self, headers, rows, widths, highlight=(), size=9.3):
        styles = [
            ParagraphStyle("left", fontName="ArialVN", fontSize=size, leading=size*1.24,
                           textColor=colors.HexColor(INK), alignment=TA_LEFT),
            ParagraphStyle("center", fontName="ArialVN", fontSize=size, leading=size*1.24,
                           textColor=colors.HexColor(INK), alignment=TA_CENTER),
        ]
        header = ParagraphStyle("head", parent=styles[0], fontName="ArialVN-Bold",
                                textColor=colors.white)
        values = [[Paragraph(html.escape(str(v).replace("–", "-")), header) for v in headers]]
        for row in rows:
            values.append([Paragraph(html.escape(str(v).replace("–", "-")), styles[int(i > 0 and len(row) > 3)])
                           for i, v in enumerate(row)])
        t = Table(values, colWidths=widths)
        style = [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f6f8fb"), colors.white]),
            ("LINEBELOW", (0, -1), (-1, -1), .5, colors.HexColor(RULE)),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]
        style += [("BACKGROUND", (0, i+1), (-1, i+1), colors.HexColor(LIGHT)) for i in highlight]
        t.setStyle(TableStyle(style))
        _, height = t.wrap(INNER, 1000)
        self.y -= height
        if self.y < 47:
            raise ValueError(f"Page {self.number}: table below footer")
        t.drawOn(self.c, M, self.y)
        self.y -= 12

    def image(self, path, width=INNER, height=300, x=M):
        with Image.open(path) as file:
            photo = file.convert("RGB")
        s = min(width/photo.width, height/photo.height)
        dw, dh = photo.width*s, photo.height*s
        self.y -= dh
        if self.y < 47:
            raise ValueError(f"Page {self.number}: image below footer")
        self.c.drawImage(str(path), x+(width-dw)/2, self.y, dw, dh, mask="auto")
        self.y -= 12

    def pair(self, left, right, height=275):
        y = self.y
        self.image(left, (INNER-16)/2, height)
        end = self.y
        self.y = y
        self.image(right, (INNER-16)/2, height, M+(INNER+16)/2)
        self.y = min(end, self.y)

    def badges(self, entries):
        width = (INNER-26)/3
        for i, (value, label) in enumerate(entries):
            x = M+i*(width+13)
            self.c.setFillColor(colors.HexColor(LIGHT))
            self.c.roundRect(x, self.y-66, width, 66, 8, fill=1, stroke=0)
            self.text(value, x+14, self.y-32, 23, GREEN, True)
            self.text(label, x+14, self.y-51, 9.5, INK)
        self.y -= 80


HEADERS = ("Cấu hình", "Có điểm", "Median px", "MAE px", "P90 px", "PCK@25", "PCK@50")
WIDTHS = (270, 70, 84, 84, 84, 84, INNER-676)


def metric_rows(rows, total=200):
    return [(label, f"{m['n']}/{total}", fmt(m["median"]), fmt(m["mae"]), fmt(m["p90"]),
             f"{m['p25']}/{total}", f"{m['p50']}/{total}") for label, m in rows]


def generate_images(d, summaries, gallery, reuse=False):
    previous = json.loads((gallery / "image_manifest.json").read_text(encoding="utf-8")) if reuse else None
    groups = [
        ("gold200", "Gold-200", previous["gold200"] if reuse else gold_cards(d, gallery)),
        ("multi_box", "Test nhiều box lửa", previous["multi_box"] if reuse else multi_cards(d, gallery)),
        ("tile_background", "Ảnh nhãn nền báo thêm từ dò ô", previous["tile_background"] if reuse else background_cards(d, gallery)),
        ("audit", "Bảng ảnh rà nhãn và lỗi", audit_assets(gallery)),
        ("v4_training", "Ảnh và biểu đồ lượt train V4", training_assets(gallery)),
    ]
    write_gallery(gallery, groups, summaries)
    print("Images:", {key: len(data) for key, _, data in groups}, flush=True)


def make_pdf(d, tables, gallery, path):
    book = Book(path)
    book.page("Báo cáo tuần · FireGrounder-V3", "30/10 đến 05/11/2026")
    book.paragraph("Tổng hợp công việc và ảnh đầu ra cho bài toán định vị chân lửa <b>flame_foot</b>. "
                   "Phạm vi là các lượt chạy, kiểm tra dữ liệu và benchmark có artifact trong workspace. "
                   "Phần việc của tuần tập trung vào 04–05/11.", size=13, after=15)
    book.badges([("6,79 px", "Median · bộ chọn tự động đã qua validation"),
                 ("165 / 200", "PCK@25 · bộ chọn tự động"),
                 ("182 / 200", "PCK@50 · bộ chọn tự động")])
    book.paragraph("<b>V4 + dò ô 0,25</b> đạt 6,99 px, 164/200 và 181/200. Bộ chọn crop hai ngưỡng "
                   "giảm median 0,20 px và thêm một ảnh ở mỗi mốc. Cả hai cấu hình có dự đoán trên đủ 200 ảnh.", after=11)
    book.paragraph("<b>3,41 px là median oracle.</b> Phép đo gộp điểm V4/crop với head có nhãn phụ, "
                   "rồi dùng nhãn chuẩn để chọn điểm gần nhất trên từng ảnh. Head chỉ học nhãn điểm tạo thêm "
                   "6 ứng viên đạt 50 px ở các ảnh mà tập điểm cũ trượt, nâng oracle từ 188 lên 194/200.", after=13)
    book.sub("Nội dung báo cáo")
    book.table(("Phần", "Nội dung"), [
        ("02–03", "Nhật ký công việc, dữ liệu V4 và đối chiếu đủ 11 checkpoint."),
        ("04–07", "Suy luận tự động, bộ chọn, ngưỡng dò ô, nhóm nhiều box và giới hạn oracle."),
        ("08–12", "Ảnh toàn cảnh, crop, ca vượt ngưỡng, ảnh nền, nhãn phụ và ảnh lượt train V4."),
        ("13", "Quy ước chấm, nguồn số liệu và cách đọc thư viện ảnh."),
    ], [92, INNER-92], size=10)

    book.page("Nhật ký công việc trong tuần", "công việc hoàn thành")
    book.table(("Ngày", "Hạng mục", "Đầu ra đã lưu"), [
        ("04/11", "Rà dữ liệu và chốt nhãn", "Chốt quy ước BASE. Rà nhãn và lỗi ảnh test. Gold-200 Clean gồm 93 ảnh cũ đã rà và 107 ảnh single-box bổ sung."),
        ("04/11", "Huấn luyện V4 Targeted trên Kaggle", "60 epoch, ảnh 768 px, batch 8, 138,2 phút. Train 5.412 mẫu sau khi tăng mẫu ảnh nền từ danh sách 504 hard negatives. Tải best.pt, last.pt, manifest và đường cong train."),
        ("04/11", "Đối chiếu checkpoint và cách suy luận", "Chấm lại 11 checkpoint trên cùng Gold-200. So box lớn nhất, confidence, joint, crop, dò ô và xác minh bằng lưới thứ hai."),
        ("04/11", "Fire Guard và nhánh video/3D", "Bổ sung tùy chọn Fire Guard, uncertainty và trạng thái tracking trong pipeline; viết đặc tả hard negatives và tracking. Benchmark chính chấm định vị 2D."),
        ("04/11", "Thử RTMPose-t / SimCC", "Đóng băng CSPNeXt-t, train head một điểm trên 3.176 view. Validation chọn hệ số trộn 0."),
        ("05/11", "Uncertainty và ProbPose", "Train hai head ước lượng rủi ro và so ở cùng ngân sách crop. Thử bản đồ vị trí ProbPose cùng xác suất hiện diện và chất lượng có điều kiện."),
        ("05/11", "Rà ứng viên và train các head nhỏ", "Rà 30 ảnh validation; đo oracle từ bốn nguồn điểm. Train bộ chọn ExtraTrees và residual head trên Kaggle T4."),
        ("05/11", "Đo ảnh nền và chọn ngưỡng dò ô", "Chạy 448 ảnh nền test và phát lại mẫu 64 ảnh. Quét ngưỡng trên 406 ảnh nền và 415 ảnh lửa nhỏ validation, chốt ngưỡng ô 0,25."),
        ("05/11", "Trộn crop, chọn điểm và chọn box", "Thử crop/lật ngang, bộ chọn theo xác suất đạt 25/50 px, top 3 box và bộ chọn ngữ cảnh. Chấm thêm 25 ảnh nhiều box nhãn."),
        ("05/11", "Rà nhãn train/validation", "Rà 32 ca, đánh dấu loại 14 ca trong bản thử nghiệm. So đối chứng, rà nhãn và cân bằng nhóm lỗi theo cảnh."),
        ("05/11", "DINOv3, head hai bước và nhãn phụ", "Train xếp hạng trên 960 cặp, sinh tối đa 3 đỉnh/crop, gán 36 crop vùng tiếp xúc và mức che. Sửa cách đọc EXIF, chạy lại đủ tập và tải checkpoint."),
    ], [68, 224, INNER-292], size=9.0)
    stats = d["train"]["val_metrics"]
    book.paragraph("Manifest V4 ghi validation box mAP50 <b>" + fmt(100*stats["metrics/mAP50(B)"], 1) +
                   "%</b> và pose mAP50 <b>" + fmt(100*stats["metrics/mAP50(P)"], 1) +
                   "%</b>. Đây là chỉ số validation của lượt train, dùng quy ước khác PCK tính theo pixel trên Gold-200.",
                   size=9.5, color=MUTED)

    book.page("So sánh 11 checkpoint", "gold-200 · cùng giao thức")
    book.paragraph("Tất cả checkpoint dùng cùng Gold-200 Clean, imgsz 768, confidence 0,15, IoU NMS 0,70, "
                   "chọn box lớn nhất và tắt fire guard. PCK tính trên đủ 200 ảnh.", after=10)
    book.table(HEADERS, metric_rows(tables["checkpoints"]), WIDTHS, highlight=(0, 2, 3))
    book.paragraph("V4 best có MAE <b>28,30 px</b>, thấp hơn V3 best <b>48,62 px</b> và Baseline best <b>54,06 px</b>. "
                   "V3 last đạt <b>177/200</b> ở 50 px so với <b>174/200</b> của V4 best trong đúng phép chọn box này. "
                   "Median, MAE và P90 dùng tập ảnh có dự đoán, nên xem cùng cột độ phủ.", size=10.1)

    book.page("Suy luận tự động trên Gold-200", "so sánh thực nghiệm")
    book.paragraph("Các dòng bên dưới chạy bằng điểm dự đoán thực tế. Các thay đổi box hoặc độ phủ được ghi ở từng cấu hình.", after=10)
    book.table(HEADERS, metric_rows(tables["automatic"]), WIDTHS, highlight=(3, 7, 9), size=9.0)
    book.paragraph("Bộ chọn crop hai ngưỡng là mốc giữ được cả median, PCK@25 và PCK@50 trên đủ 200 ảnh. "
                   "ProbPose có điều kiện đạt P90 <b>41,07 px</b> và PCK@50 <b>182/200</b>, với median và MAE cao hơn bộ chọn crop.", size=10.1)

    book.page("Các phép thử trên box cố định", "validation và giới hạn")
    book.sub("Residual head · cùng 196 box V4 chọn theo diện tích")
    book.table(HEADERS, metric_rows(tables["residual"]), WIDTHS, highlight=(1,))
    book.paragraph("Hệ số residual 0,25 chọn trên validation. Trên Gold, median giảm 0,16 px, MAE giảm 0,45 px "
                   "và PCK@25 thêm 3 ảnh. P90 tăng từ 65,08 lên 65,57 px. 4 ảnh thiếu box vẫn tính trượt ở PCK.", size=10)
    book.sub("Kết quả đối chiếu và lựa chọn mô hình")
    book.table(HEADERS, metric_rows(tables["diagnostics"]), WIDTHS, highlight=(2,), size=9.0)
    book.paragraph("<b>DINOv3</b> đạt median 5,87 px trên Gold nhưng PCK@25 validation giảm 353 → 350/403 và "
                   "P90 tăng 29,66 → 31,17 px. Quy tắc đã đặt giữ bộ chọn cũ. Trộn crop 25% cũng trượt điều kiện P90 validation "
                   "(32,72 → 34,34 px).", size=9.8)
    book.paragraph("Uncertainty chỉ dùng để xếp hàng chờ crop. Trên Gold, confidence box và neck+geometry cùng đưa "
                   "<b>9/22</b> ca lệch trên 50 px vào ngân sách 49 ảnh; cả hai quy tắc crop đều không qua validation.", size=9.8)

    book.page("Dò ô ảnh, báo nền và chọn lại box", "trade-off theo tập")
    holdout = d["threshold"]["holdout"]
    by_name = {r["name"]: r for r in holdout}
    methods = [
        ("full", "V4 toàn ảnh"), ("raw_tile", "Dò ô thô 0,15"),
        ("tile_0.25", "Dò ô 0,25 · chọn trên validation"), ("tile_0.35", "Dò ô 0,35 · đối chiếu"),
        ("tile_0.50", "Dò ô 0,50 · đối chiếu"), ("verified_tile", "Xác minh bằng lưới thứ hai"),
    ]
    rows = []
    for key, title in methods:
        r = by_name[key]
        bg, gold = r["background_test"], r["gold200"]
        rows.append((title, f"{bg['total_fp']}/448 ({fmt(100*bg['total_fp']/448,1)}%)",
                     f"+{bg['tile_added_fp']}", f"{gold['detected']}/200",
                     f"{gold['within25']}/200", f"{gold['within50']}/200"))
    book.table(("Cấu hình", "Ảnh nền báo lửa", "Thêm do ô", "Gold có điểm", "Gold @25", "Gold @50"),
               rows, [243, 133, 91, 99, 100, INNER-666], highlight=(2,), size=9.1)
    book.paragraph("Validation mở rộng: 406 ảnh nền và 415 ảnh lửa nhỏ. Ngưỡng 0,25 giữ đủ <b>5/5</b> ca cứu đúng trong 50 px "
                   "và giảm báo thêm do ô <b>70 → 39</b>. Trên test, loại được 33/111 báo thêm. "
                   "Ngưỡng 0,35 mất một ca validation dù chấm Gold thuận lợi hơn.", size=10.3)
    book.sub("Top 3 box · số ảnh có điểm trong 50 px")
    box_rows = []
    for split, label in (("validation", "Validation đã lọc ảnh gần trùng"),
                         ("gold", "Gold-200 · mỗi ảnh một box nhãn"), ("multi_test", "Test nhiều box nhãn")):
        group = d["box"]["results"][split]["all"]
        n = group["v4"]["metrics"]["n"]
        box_rows.append((label, *(f"{group[key]['metrics']['within50']}/{n}"
                                  for key in ("v4", "locked", "oracle_top2", "oracle_top3"))))
    book.table(("Tập", "V4 hạng 1", "Bộ chọn", "Oracle top 2", "Oracle top 3"),
               box_rows, [288, 118, 118, 118, INNER-642], highlight=(2,), size=9.6)
    book.paragraph("Test nhiều box dùng nhãn có sẵn, chưa qua duyệt Gold. Bộ chọn cứu test_492 từ 688,61 xuống 45,86 px. "
                   "Trên 448 ảnh nhãn nền, nhiều frame cùng cảnh có thể cùng báo lửa; đây là tỷ lệ theo ảnh.", size=9.7)

    book.page("Oracle, bộ chọn và nhãn phụ", "dư địa theo từng tầng")
    book.paragraph("Oracle dùng tọa độ nhãn chuẩn để chọn ứng viên gần nhất trên từng ảnh. Các dòng sau đo trần của tập ứng viên.", after=9)
    book.table(HEADERS, metric_rows(tables["oracles"]), WIDTHS, highlight=(1, 2))
    book.paragraph("Head chỉ học điểm bổ sung <b>10 ảnh ở 25 px và 6 ảnh ở 50 px</b> so với oracle ứng viên cũ. "
                   "Lấy đỉnh đầu của head cho 151/200 và 172/200. Vì vậy phần cải thiện của oracle phụ thuộc vào việc nhận ra đỉnh đúng.",
                   size=10.4)
    book.paragraph("Oracle selector v1 dùng thêm ProbPose. Median 3,33 px được tính lại từ sai số từng ảnh trong lượt đó, "
                   "với PCK@50 191/200.", size=9.8)
    book.sub("Các lượt đã hoàn thành trên validation")
    book.table(("Lượt thử", "Mẫu và phát hiện"), [
        ("Audit 30 ảnh ứng viên", "128 ảnh lửa, 126 có box V4. Oracle bốn nguồn giảm MAE 15,58 → 11,09 px và PCK@50 tăng 114 → 118/128."),
        ("Rà nhãn và cân bằng cảnh", "32 ảnh được rà, 14 đánh dấu loại khỏi thử nghiệm (9 train, 5 val). Trọng số nhóm dễ 68% → 47%; median val 5,43 → 5,28 px, Gold 7,02 px."),
        ("Nhãn phụ tiếp xúc và che khuất", "36 crop: 20 thấy rõ, 6 bị che, 10 mơ hồ. Train có 13 thấy rõ và 3 bị che. Head gọi cả 10 crop val rõ trạng thái là thấy được, gồm 3 ca che."),
    ], [232, INNER-232], size=9.5)
    book.paragraph("Ảnh gần trùng được lọc bằng so sánh ảnh và các cảnh nhận ra khi rà. Dữ liệu không có ID clip đầy đủ. "
                   "Gold-200 đã được sử dụng qua nhiều vòng, nên dùng làm mốc hồi quy.", size=9.5, color=MUTED)

    book.page("Ảnh đầu ra · hai ca vượt ngưỡng", "gold-200 · bộ chọn tự động")
    book.paragraph("Mỗi ảnh có toàn cảnh và crop, với khung/điểm nhãn chuẩn màu xanh lục, V4 xanh lam, bộ chọn tím, "
                   "DINOv3 đối chiếu vàng và ba ứng viên head hai bước đỏ. Các số px ở chân ảnh đo theo nhãn chuẩn.", size=11)
    book.pair(gallery/"gold200/test_1097.jpg", gallery/"gold200/test_95.jpg", 310)
    book.table(("Ảnh", "Thay đổi từ V4 + dò ô sang bộ chọn crop"), [
        ("test_1097.jpg", "26,00 → 23,48 px nhờ trộn điểm, vượt ngưỡng 25 px."),
        ("test_95.jpg", "52,99 → 44,99 px nhờ crop lật ngang, vượt ngưỡng 50 px."),
    ], [175, INNER-175], size=10.3)
    book.paragraph("Trong 66 ảnh đổi điểm, 42 gần nhãn hơn và 24 xa hơn. Hai ảnh trên vượt ngưỡng tương ứng "
                   "mà không làm mất ca đạt ở 25 hoặc 50 px trong lượt đánh giá này.", size=10.2)

    book.page("Ảnh đầu ra · dò ô và ứng viên mới", "gold-200 · phân tích ca khó")
    book.pair(gallery/"gold200/test_451.jpg", gallery/"gold200/test_594.jpg", 315)
    book.table(("Ảnh", "Diễn giải"), [
        ("test_451.jpg", "Dò ô thêm một điểm lệch khoảng 563 px. Ngưỡng 0,35 loại điểm này, khiến MAE trên tập còn 199 ảnh giảm. Việc giữ đủ ảnh cần xem cùng PCK."),
        ("test_594.jpg", "Một trong 6 ảnh có ứng viên head mới trong 50 px khi mọi điểm cũ đều lệch hơn 50 px. So các điểm H1–H3 trong crop để thấy dư địa của bộ chọn."),
    ], [166, INNER-166], size=10.5)
    book.paragraph("Manifest thư viện lưu tọa độ các điểm crop, lật ngang, điểm trộn và ứng viên từ head có nhãn phụ. "
                   "Tọa độ ProbPose nằm trong benchmark gốc của lượt đó.", size=9.8)

    book.page("Ảnh nền và ảnh nhiều box", "ví dụ ngoài gold-200")
    book.pair(gallery/"tile_background/test_100.jpg", gallery/"multi_box/test_492.jpg", 290)
    book.table(("Ảnh", "Điều thấy trong kết quả"), [
        ("test_100.jpg", "Một ảnh nhãn nền có tín hiệu ô ảnh confidence cao và vượt xác minh. Thư viện lưu 111 ảnh báo thêm do dò ô, trong đó 64 qua xác minh."),
        ("test_492.jpg", "Bộ chọn ngữ cảnh dùng box hạng 2. Chân lửa về gần vùng nhãn và sai số giảm 688,61 → 45,86 px."),
    ], [175, INNER-175], size=10.2)
    book.paragraph("Trong 12 ca báo thêm qua xác minh có confidence cao nhất, 8 ảnh lặp cảnh vùng màu cam sau cửa kính. "
                   "Bảng ảnh top 12 và toàn bộ ảnh báo thêm nằm trong ZIP.", size=10)

    book.page("Ảnh rà nhãn và vùng tiếp xúc", "dữ liệu hỗ trợ")
    book.pair(gallery/"audit/label_01.jpg", gallery/"audit/contact_01.jpg", 285)
    book.table(("Bên trái", "Bên phải"), [
        ("Ảnh rà nhãn điểm. Vòng xanh đánh dấu điểm nhãn để kiểm tra vị trí tiếp xúc.", "Crop gán vùng tiếp xúc. Lưới 0–100 dùng để nhập hình chữ nhật; ảnh mơ hồ giữ trạng thái riêng."),
        ("6 bảng ảnh cho 32 ca train/validation, thêm 3 bảng oracle cho 30 ảnh validation.", "6 bảng ảnh cho 36 crop. JSON có 20 vùng tiếp xúc nhìn thấy, 6 bị che và 10 mơ hồ."),
    ], [INNER/2, INNER/2], size=10)
    book.paragraph("Quy ước BASE là điểm tiếp xúc thấp nhất nhìn thấy giữa lửa và vật cháy. Vùng bị cắt, che, "
                   "phản xạ hoặc có nhiều đám lửa được ghi lý do rà. Mẫu ưu tiên ca khó, nên tỷ lệ loại chỉ mô tả mẫu đã xem.",
                   size=10)

    book.page("Ảnh và biểu đồ gốc từ lượt train V4", "artifact kaggle")
    book.paragraph("Bên trái là đường cong train/validation qua 60 epoch. Bên phải là một batch validation có box và điểm dự đoán "
                   "do Kaggle xuất. Thư viện ZIP có đủ biểu đồ precision/recall, F1, confusion matrix, các batch train và ba cặp nhãn/dự đoán validation.", size=10.5)
    book.pair(gallery/"v4_training/results.png", gallery/"v4_training/val_batch0_pred.jpg", 280)
    book.sub("Dữ liệu theo manifest")
    for key, title in (("train", "Train"), ("val", "Validation"), ("test", "Test")):
        row = d["train"]["stats"][key]
        book.paragraph(f"<b>{title}</b> · {row['images']:,} mẫu, {row['fire_images']:,} ảnh lửa, {row['background']:,} ảnh nền.".replace(",", "."),
                       size=10, after=4)

    book.page("Nguồn số liệu và cách dùng ảnh", "tái lập")
    book.paragraph("Sai số là khoảng cách Euclid tới nhãn tính bằng pixel ảnh gốc. Median, MAE và P90 dùng ảnh có điểm. "
                   "PCK@25/@50 đếm ảnh trong ngưỡng trên toàn tập, gồm ảnh bỏ sót là trượt. Benchmark ảnh nền đếm ảnh có ít nhất một báo lửa.", size=10.5)
    book.table(("Hạng mục", "Tệp nguồn trong workspace"), [
        ("Gold-200, manifest V4, 11 checkpoint", "output/gold_200_clean.json · kaggle_outputs/flamefoot-train/runs/v4_targeted/manifest.json · output/flamefoot_checkpoint_benchmark.json"),
        ("V4, crop, tile và ngưỡng", "output/v4_inference_ablation.json · output/v4_consensus_benchmark.json · output/v4_tile_threshold.json · v4_tile_background.json"),
        ("Head và bộ chọn", "output/rtmpose_v4/benchmark.json · output/v4_probpose/benchmark.json · output/v4_uncertainty/benchmark.json · các benchmark của selector/residual trong kaggle_outputs"),
        ("Chọn điểm, chọn box, cân bằng nhãn", "output/v4_crop_selector/benchmark.json · output/v4_box_context/benchmark.json · output/v4_label_balance/benchmark.json"),
        ("DINOv3 và head không gian", "kaggle_outputs/flamefoot-visual-ranking-spatial/v4_visual/benchmark.json · output/v4_visual/contact_annotations.json"),
    ], [206, INNER-206], size=8.8)
    book.paragraph("Bản chấm Kaggle cũ dùng phép giảm mức phạt riêng. Các số dưới đây được giữ để đối chiếu lịch sử.", size=9.8)
    book.table(("Bản chấm cũ", "Có điểm", "MAE gốc", "MAE hiệu chỉnh"), [
        (label, f"{row['evaluated']}/200", fmt(row["mae_raw"]), fmt(row["mae_adjusted"]))
        for label, row in zip(("Baseline", "V3", "V4 Targeted"), d["legacy"])
    ], [275, 140, 158, INNER-573], size=8.7)
    book.paragraph("Giải nén ZIP và mở <b>index.html</b>. Thư viện gồm <b>200 ảnh Gold, 25 ảnh test nhiều box, "
                   "111 ảnh nền báo thêm, 18 bảng ảnh rà và 24 ảnh/biểu đồ train V4</b>. Tìm theo mã ảnh; bấm ảnh để xem bản lớn. "
                   "image_manifest.json chứa tọa độ/sai số và benchmark_summary.json chứa bảng số liệu cùng đường dẫn nguồn.", size=10.2)
    book.c.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-images", action="store_true")
    parser.add_argument("--images-only", action="store_true")
    args = parser.parse_args()
    d = {key: read(source) for key, source in SOURCES.items()}
    tables = assemble(d)
    gallery = ROOT / "tmp/pdfs" / STEM
    gallery.mkdir(parents=True, exist_ok=True)
    generate_images(d, tables, gallery, args.reuse_images)
    if args.images_only:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    pdf = OUT / f"{STEM}.pdf"
    make_pdf(d, tables, gallery, pdf)
    archive = OUT / f"{STEM}-images.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as target:
        for file in sorted(gallery.rglob("*")):
            if file.is_file():
                target.write(file, file.relative_to(gallery).as_posix())
    print("PDF:", pdf, "ZIP:", archive, flush=True)


if __name__ == "__main__":
    main()

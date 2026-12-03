"""Build FlameFoot review grids from files, folders, or all Gold-200 images."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from PIL import Image, ImageDraw, UnidentifiedImageError

from revise_flamefoot_report import DATA, ROOT, focus_rect, font, open_rgb, panel


TEST_IMAGES = DATA / "test/images"
GOLD_LABELS = ROOT / "output/gold_200_clean.json"
SCORES = ROOT / "output/v4_crop_selector/benchmark.json"
COHORT = ROOT / "kaggle_crop_selector_kernel/cohort.json"
EXAMPLES = ("test_95.jpg", "test_1097.jpg", "test_1067.jpg",
            "test_1070.jpg", "test_594.jpg", "test_451.jpg")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SOURCE_NAMES = {"v4": "V4", "crop": "crop", "flip": "crop lật",
                "midpoint": "trung điểm", "blend": "điểm trộn"}
INK = "#162d41"
MUTED = "#42566b"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cached_predictions(paths):
    scores = read_json(SCORES)["gold200"]
    base = {row["image"]: row for row in scores["v4"]["per_image"]}
    selector = {row["image"]: row for row in scores["selector"]["per_image"]}
    cohort = {row["image"]: row["selected"] for row in read_json(COHORT)["gold"]}
    for path in paths:
        v4, chosen, candidate = base[path.name], selector[path.name], cohort[path.name]
        yield (candidate["box"] if candidate else None, v4["point"], chosen["point"],
               v4["error_px"], chosen["error_px"], SOURCE_NAMES.get(chosen["source"], ""))


def live_predictions(paths, labels):
    from benchmark_v4_inference import BATCH, WEIGHTS, YOLO, candidates, choose, predict, torch

    torch.set_num_threads(4)
    model = YOLO(str(WEIGHTS))
    for start in range(0, len(paths), BATCH):
        batch = paths[start:start + BATCH]
        results = predict(model, [open_rgb(path) for path in batch])
        for path, result in zip(batch, results, strict=True):
            item = choose(candidates(result, "full"), "confidence")
            label = labels.get(path)
            error = None
            if item and label:
                target = label["fire_base_norm"]
                error = math.dist(item.point, (target[0] * label["width"], target[1] * label["height"]))
            yield (item.box if item else None, item.point if item else None,
                   None, error, None, "")


def number(value):
    return f"{value:.2f}".replace(".", ",")


def summarize(name, errors):
    valid = [error for error in errors if error is not None]
    if not valid:
        return f"{name}  ·  0/{len(errors)} ảnh có điểm"
    pck25, pck50 = (sum(error <= limit for error in valid) for limit in (25, 50))
    return (f"{name}  ·  Median {number(median(valid))} px  ·  MAE {number(mean(valid))} px"
            f"  ·  PCK@25 {pck25}/{len(errors)}  ·  PCK@50 {pck50}/{len(errors)}")


def draw_card(canvas, path, label, prediction, origin, live):
    box, v4, selected, v4_error, selector_error, source = prediction
    draw = ImageDraw.Draw(canvas)
    x, y = origin
    draw.rounded_rectangle((x, y, x + 613, y + 349), radius=14, fill="white", outline="#cedbe5", width=2)
    title = path.name if len(path.name) <= 38 else path.name[:32] + "…" + path.suffix
    draw.text((x + 14, y + 9), title, font=font(24, True), fill=INK)
    points = [("G", label["fire_base_px"])] if label else []
    boxes = [("G", label["primary_box_xyxy"])] if label and label["primary_box_xyxy"] else []
    points.extend((tag, point) for tag, point in (("V4", v4), ("S", selected)) if point is not None)
    if box:
        boxes.append(("V4", box))
    image = open_rgb(path)
    region = (0, 0, image.width, image.height)
    if points:
        draw.text((x + 14, y + 43), "Toàn ảnh", font=font(15, True), fill=MUTED)
        draw.text((x + 228, y + 43), "Vùng chân lửa", font=font(15, True), fill=MUTED)
        panel(canvas, image, region, (x + 14, y + 64), (200, 236), boxes, points, False)
        focus = focus_rect(image.size, [point for _, point in points], (76, 61))
        panel(canvas, image, focus, (x + 228, y + 64), (370, 236), boxes, points, True)
    else:
        panel(canvas, image, region, (x + 14, y + 48), (584, 252), [], [], False)

    if live and v4 is None:
        caption = "V4 không xuất điểm"
    elif live and v4_error is None:
        caption = f"V4  ({number(v4[0])}, {number(v4[1])}) px  ·  Chưa có nhãn"
    else:
        baseline = f"V4  {number(v4_error)} px" if v4_error is not None else "V4  —"
        after = f"S  {number(selector_error)} px  ({source})" if selector_error is not None else "S  —"
        caption = baseline if live else f"{baseline}    →    {after}"
    draw.text((x + 14, y + 315), caption, font=font(20, True), fill=INK)


def report_lines(paths, labels, predictions, live):
    scored = [prediction for path, prediction in zip(paths, predictions, strict=True) if path in labels]
    detected = sum(prediction[1] is not None for prediction in predictions)
    lines = [f"Tổng {len(paths)} ảnh  ·  {detected} ảnh có điểm V4  ·  {len(scored)} ảnh có nhãn Gold-200"]
    if scored:
        lines.append(summarize("V4", [row[3] for row in scored]))
        if not live:
            lines.append(summarize("Bộ chọn", [row[4] for row in scored]))
    return lines


def render(paths, labels, predictions, live, columns, output, title, lines):
    columns = min(columns, len(paths))
    width = max(930, 32 + columns * 630)
    header = 97 + 25 * len(lines)
    rows = math.ceil(len(paths) / columns)
    canvas = Image.new("RGB", (width, header + rows * 367 + 16), "#ecf2f6")
    draw = ImageDraw.Draw(canvas)
    draw.text((20, 14), title, font=font(31, True), fill=INK)
    for i, line in enumerate(lines):
        draw.text((20, 54 + 25 * i), line, font=font(20), fill=INK)
    legend = "G  Nhãn chuẩn (+, khung liền)   ·   V4  Dự đoán (vòng tròn, khung đứt)"
    if not live:
        legend += "   ·   S  Bộ chọn crop (hình thoi)"
    draw.text((20, header - 32), legend, font=font(18), fill=MUTED)
    for index, (path, prediction) in enumerate(zip(paths, predictions, strict=True)):
        position = (16 + index % columns * 630, header + index // columns * 367)
        draw_card(canvas, path, labels.get(path), prediction, position, live)

    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, format="PNG")


def input_paths(images):
    for image in images:
        path = Path(image)
        if path.is_dir():
            matches = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
            if not matches:
                raise FileNotFoundError(f"Thư mục không có ảnh {path}")
            yield from matches
            continue
        if path.name == image and not path.is_file():
            path = TEST_IMAGES / path
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy ảnh {image}")
        yield path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="*", help="Gold-200 filenames, image paths or folders.")
    parser.add_argument("--all-gold", action="store_true", help="Use all images in Gold-200.")
    parser.add_argument("--live", action="store_true", help="Run V4 directly on the supplied images.")
    parser.add_argument("--cols", type=int, choices=range(1, 7), default=3, help="Images per row.")
    parser.add_argument("--limit", type=int, help="Use the first N images.")
    parser.add_argument("--per-page", type=int, default=24, help="Images per PNG (default 24, 0 for a single PNG).")
    parser.add_argument("--output", type=Path, help="Output PNG path.")
    args = parser.parse_args()
    if args.all_gold and args.images:
        parser.error("--all-gold cannot be combined with filenames or folders")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.per_page < 0:
        parser.error("--per-page must be 0 or greater")
    mode = "v4" if args.live else "gold"
    suffix = "-200" if args.all_gold else ""
    output = args.output or ROOT / f"output/demo_flamefoot/bang-anh-{mode}{suffix}.png"
    if output.suffix.lower() != ".png":
        parser.error("--output must end in .png")
    labels = {(TEST_IMAGES / row["filename"]).resolve(): row for row in read_json(GOLD_LABELS)["records"]}
    try:
        paths = list(labels) if args.all_gold else [path.resolve() for path in input_paths(args.images or EXAMPLES)]
        paths = paths[:args.limit]
        if len(paths) != len(set(paths)):
            parser.error("Danh sách có ảnh bị lặp")
        for path in paths:
            if not args.live and path not in labels:
                parser.error(f"Ảnh {path.name} nằm ngoài Gold-200. Thêm --live để chạy V4.")
        per_page = args.per_page or len(paths)
        page_count = math.ceil(len(paths) / per_page)
        outputs = [output] if page_count == 1 else [
            output.with_stem(f"{output.stem}-{page:02d}") for page in range(1, page_count + 1)
        ]
        if set(paths).intersection(path.resolve() for path in outputs):
            parser.error("--output trùng với một ảnh đầu vào")

        predictions = live_predictions(paths, labels) if args.live else cached_predictions(paths)
        predictions = list(predictions)
        gold_scope = "Gold-200" if len(paths) == len(labels) else "Mẫu Gold-200"
        title = ("V4 Targeted · inference toàn ảnh" if args.live
                 else f"{gold_scope} · V4 + dò ô 0,25 và bộ chọn crop")
        lines = report_lines(paths, labels, predictions, args.live)
        print(title)
        print("\n".join(lines))
        for i, destination in enumerate(outputs):
            start = i * per_page
            end = min(start + per_page, len(paths))
            page_lines = lines
            if page_count > 1:
                page_lines = [f"Trang {i + 1}/{page_count}  ·  Ảnh {start + 1}-{end}/{len(paths)}", *lines]
            render(paths[start:end], labels, predictions[start:end], args.live, args.cols, destination, title, page_lines)
            print(destination.resolve())
    except (UnidentifiedImageError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

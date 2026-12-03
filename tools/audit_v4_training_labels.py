"""Sample V4 train/validation errors and render label-only panels for manual review."""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from benchmark_v4_crop_selector import signature
from collect_v4_crop_views import ROOT, SPLITS, read

VIEW_PATH = ROOT / "kaggle_outputs/flamefoot-crop-selector/v4_crop_views.json"
PRIOR_REPORT = ROOT / "output/v4_crop_selector/benchmark.json"
DATA = ROOT / "datasets/home-fire-dataset"
OUT = ROOT / "output/v4_label_balance"
STRATA = ("easy", "near25", "near50", "large")


def stratum(error):
    if error <= 15:
        return "easy"
    if error <= 35:
        return "near25"
    if error <= 65:
        return "near50"
    return "large"


def load():
    splits = read(VIEW_PATH)["splits"]
    removed = read(PRIOR_REPORT)["near_duplicates_removed"]
    for name, ignored in removed.items():
        splits[name] = [row for row in splits[name] if row["image"] not in ignored]
    return splits


def near(a, b):
    return (a[0] ^ b[0]).bit_count() <= 16 and np.abs(a[1] - b[1]).mean() <= 8


def sample(splits, data):
    picked, used = [], []
    rng = random.Random(501)
    for name in ("train", "validation"):
        candidates = {tag: [] for tag in STRATA}
        for row in splits[name]:
            if not row["selected"]:
                continue
            error = math.dist(row["gt_px"], row["selected"]["point"])
            candidates[stratum(error)].append((error, row))
        for tag, count in zip(STRATA, (2, 3, 3, 8)):
            group = candidates[tag]
            if tag == "large":
                group.sort(key=lambda pair: pair[0], reverse=True)
            else:
                rng.shuffle(group)
            n = 0
            for error, row in group:
                path = data / SPLITS[name] / "images" / row["image"]
                stamp = signature(path)
                if any(near(stamp, previous) for previous in used):
                    continue
                used.append(stamp)
                picked.append({"split": name, "image": row["image"], "gt_px": row["gt_px"],
                               "box": row["selected"]["box"], "error_px": error, "stratum": tag})
                n += 1
                if n == count:
                    break
    return picked


def marker(draw, xy):
    x, y = xy
    draw.ellipse((x-6, y-6, x+6, y+6), outline="#30ffe3", width=2)
    draw.line((x-8, y, x+8, y), fill="#30ffe3", width=1)
    draw.line((x, y-8, x, y+8), fill="#30ffe3", width=1)


def render(rows, data, out):
    for start in range(0, len(rows), 6):
        panel = Image.new("RGB", (1200, 990), "#151a22")
        draw = ImageDraw.Draw(panel)
        for offset, row in enumerate(rows[start:start+6]):
            top = 330 * (offset // 2)
            left = 600 * (offset % 2)
            filename = row["image"]
            with Image.open(data / SPLITS[row["split"]] / "images" / filename) as source:
                full = source.convert("RGB")
            x, y = row["gt_px"]
            x1, y1, x2, y2 = row["box"]
            radius = min(400, max(64, .8 * max(x2-x1, y2-y1)))
            bounds = (max(0, int(x-radius)), max(0, int(y-radius)),
                      min(full.width, math.ceil(x+radius)), min(full.height, math.ceil(y+radius)))
            zoom = ImageOps.contain(full.crop(bounds), (304, 288))
            thumb = ImageOps.contain(full, (282, 288))
            scale_x, scale_y = zoom.width/(bounds[2]-bounds[0]), zoom.height/(bounds[3]-bounds[1])
            marker(ImageDraw.Draw(zoom), ((x-bounds[0])*scale_x, (y-bounds[1])*scale_y))
            marker(ImageDraw.Draw(thumb), (x*thumb.width/full.width, y*thumb.height/full.height))
            panel.paste(thumb, (left+3, top+28))
            panel.paste(zoom, (left+290, top+28))
            draw.text((left+3, top+6), f"{start+offset+1:02d} {filename} | {row['stratum']} | GT {x:.1f}, {y:.1f}",
                      fill="white")
        panel.save(out / f"review_{start//6+1:02d}.jpg", quality=93)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = sample(load(), args.data)
    render(rows, args.data, args.output)
    (args.output / "audit_sample.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Prepared {len(rows)} train/validation label panels")


if __name__ == "__main__":
    main()

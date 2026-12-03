"""Freeze the visual experiment cohort and render crop coordinates for annotation."""
from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from audit_v4_training_labels import DATA, load
from benchmark_v4_crop_selector import choose, enrich, probabilities
from collect_v4_crop_views import ROOT, SPLITS, read, write

OUT = ROOT / "output/v4_visual"
AUDIT = ROOT / "output/v4_label_balance/review_decisions.json"


def bounds(box, size):
    x1, y1, x2, y2 = box
    width, height = size
    padx, pady = max(24, .45*(x2-x1)), max(24, .45*(y2-y1))
    return (max(0, math.floor(x1-padx)), max(0, math.floor(y1-pady)),
            min(width, math.ceil(x2+padx)), min(height, math.ceil(y2+pady)))


def normalized(point, crop):
    x0, y0, x1, y1 = crop
    return [(point[0]-x0)/(x1-x0), (point[1]-y0)/(y1-y0)]


def choose_review(rows, seed, n):
    rng = random.Random(seed)
    groups = {"regular": [], "difficult": []}
    for row in rows:
        if row["crop_bounds"] is None or not all(.03 < v < .97 for v in normalized(row["gt_px"], row["crop_bounds"])):
            continue
        err = math.dist(row["gt_px"], row["selected"]["point"])
        groups["regular" if err <= 15 else "difficult"].append(row)
    return [*rng.sample(groups["regular"], n//2), *rng.sample(groups["difficult"], n-n//2)]


def render(rows, out):
    for start in range(0, len(rows), 6):
        panel = Image.new("RGB", (1068, 864), "#16191e")
        draw = ImageDraw.Draw(panel)
        for j, row in enumerate(rows[start:start+6]):
            x, y = 356*(j%3), 432*(j//3)
            with Image.open(DATA / SPLITS[row["split"]] / "images" / row["image"]) as img:
                rgb = ImageOps.exif_transpose(img).convert("RGB")
                thumb = ImageOps.contain(rgb, (340, 76))
                view = rgb.crop(row["crop_bounds"]).resize((300, 300), Image.Resampling.BILINEAR)
            panel.paste(thumb, (x+20, y+25))
            panel.paste(view, (x+28, y+111))
            draw.text((x+12, y+6), f"{start+j+1:02d} {row['image']}  ({row['split']})", fill="white")
            for tick in range(0, 101, 10):
                xx, yy = x+28+3*tick, y+111+3*tick
                draw.text((xx-4, y+100), str(tick), fill="#79efdb")
                draw.text((x+4, yy-5), str(tick), fill="#79efdb")
                if tick % 20 == 0:
                    for u in range(0, 301, 10):
                        draw.point((xx, y+111+u), fill="#79efdb")
                        draw.point((x+28+u, yy), fill="#79efdb")
        panel.save(out / f"contact_review_{start//6+1:02d}.jpg", quality=94)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    audit = read(AUDIT)
    excluded = {k for k, v in audit["decisions"].items() if v[0] == "exclude"}
    mixed_scenes = {name for names in audit["manual_scene_groups"].values()
                    if any(s.startswith("val_") for s in names)
                    for name in names if name.startswith("train_")}
    splits = load()
    splits["train"] = [r for r in splits["train"] if r["image"] not in mixed_scenes]
    import joblib
    reference = joblib.load(ROOT / "output/v4_crop_selector/selector.joblib")
    for name, rows in splits.items():
        enrich(rows)
        probabilities(rows, reference["models"])
        for row in rows:
            row["split"] = name
            row["point_supervision"] = row["image"] not in excluded
            row["crop_bounds"] = None
            if row["selected"]:
                row["reference_name"] = choose(row, reference["margin"])
                path = DATA / SPLITS[name] / "images" / row["image"]
                with Image.open(path) as im:
                    row["crop_bounds"] = bounds(row["selected"]["box"], ImageOps.exif_transpose(im).size)
                x0, y0, x1, y1 = row["crop_bounds"]
                if x1 <= x0 or y1 <= y0:
                    raise ValueError(f"Invalid crop for {row['image']}: {row['crop_bounds']}")
            row.pop("probability", None)
    sample_path = out / "contact_sample.json"
    if sample_path.exists():
        by_name = {r["image"]: r for rows in splits.values() for r in rows}
        review = [by_name[item["image"]] for item in read(sample_path)]
        if any(r["crop_bounds"] != tuple(previous["crop_bounds"])
               for r, previous in zip(review, read(sample_path))):
            raise ValueError("An annotated crop moved; review it before reusing coordinates.")
    else:
        review = [*choose_review(splits["train"], 917, 24), *choose_review(splits["validation"], 918, 12)]
    render(review, out)
    write(sample_path, [
        {key: r[key] for key in ("image", "split", "crop_bounds")} for r in review])
    write(out / "cohort.json", splits)
    print("Cohort", {name: (len(rows), sum(r["point_supervision"] for r in rows)) for name, rows in splits.items()})
    print(f"Prepared {len(review)} manual contact annotation panels")


if __name__ == "__main__":
    main()

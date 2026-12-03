"""Collect V4 crop and horizontal flip predictions around fixed benchmark boxes."""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_SHA256 = "840e7ace94fc43118638e7c7f1e589552af88d2f60cb5e4c44cf1bb21b268a8f"
TILE_THRESHOLD = .25
SPLITS = {"train": "train", "validation": "val", "gold": "test"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, allow_nan=False, separators=(",", ":")), encoding="utf-8", newline="\n")


def fixed_row(image, gt, selected, small):
    if selected:
        selected = {**{k: selected[k] for k in ("box", "point", "conf", "kp_conf")},
                    "source": selected.get("source", "full")}
    return {"image": image, "gt_px": gt, "selected": selected, "small": small}


def fallback(full, tile):
    return full or (tile if tile and tile["conf"] >= TILE_THRESHOLD else None)


def prepare(output):
    retained = read(ROOT / "output/v4_uncertainty/retained_candidates.json")
    ablation = read(ROOT / "output/v4_inference_ablation.json")
    small_cache = read(ROOT / "kaggle_outputs/flamefoot-tile-threshold/validation_tile_candidates.json")
    if small_cache["weights_sha256"] != WEIGHTS_SHA256:
        raise ValueError("Validation predictions use a different checkpoint")
    train = [fixed_row(r["image"], r["gt"], r["det"], r["gt_area"] < .01)
             for name in ("fit", "stop") for r in retained[name] if r["det"]]
    validation = [fixed_row(r["image"], r["gt_px"], fallback(r["full"], r["tile"]), True)
                  for r in small_cache["per_image"] if r["gt_px"] is not None]
    for split, dest in (("validation", validation), ("gold_ranking_repeat", [])):
        rows = ablation[split]["results"]["confidence+tile"]["per_image"]
        for r in rows:
            if r["gt_px"] is None or (split == "validation" and r["small"]):
                continue
            selected = r["selected"]
            if selected and selected["source"] == "tile":
                selected = fallback(None, selected)
            dest.append(fixed_row(r["image"], r["gt_px"], selected, r["small"]))
        if split == "gold_ranking_repeat":
            gold = dest
    cohorts = {"train": train, "validation": validation, "gold": gold}
    for name, rows in cohorts.items():
        if len({r["image"] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate image names in {name}")
    if len(gold) != 200 or len(validation) != 479 or len(train) < 300:
        raise ValueError(f"Unexpected cohort sizes: { {name: len(rows) for name, rows in cohorts.items()} }")
    write(output, cohorts)
    print({name: (len(rows), sum(bool(r["selected"]) for r in rows)) for name, rows in cohorts.items()})


def collect(args):
    from benchmark_v4_inference import BATCH, YOLO, torch
    import benchmark_v4_consensus as consensus

    if hashlib.sha256(args.weights.read_bytes()).hexdigest() != WEIGHTS_SHA256:
        raise ValueError("Checkpoint differs from the V4 benchmark")
    torch.set_num_threads(4)
    model = YOLO(str(args.weights))

    def predict(model, images):
        return model.predict(images, imgsz=768, conf=.15, iou=.7, batch=BATCH,
                             rect=False, device=args.device, verbose=False)

    consensus.predict = predict
    data = read(args.cohort)
    for name, directory in SPLITS.items():
        rows = data[name]
        views = consensus.crop_evidence(model, args.data / directory / "images", {"fixed": rows}, name)
        for row in rows:
            base = consensus.candidate(row)
            crop, flip = views.get((row["image"], base), (None, None))
            row["crop"] = asdict(crop) if crop else None
            row["flip"] = asdict(flip) if flip else None
    write(args.output, {"weights_sha256": WEIGHTS_SHA256,
                        "cohort_sha256": hashlib.sha256(args.cohort.read_bytes()).hexdigest(),
                        "splits": data})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "collect"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.output)
    else:
        collect(args)


if __name__ == "__main__":
    main()

"""Utility script to convert dataset_labels.json to YOLO pose .txt files based on SCHEMA.md.

Supports:
- variant='7col' (default, kpt_shape=[1, 2], 7 columns: class cx cy w h kx ky)
- variant='8col' (kpt_shape=[1, 3], 8 columns: class cx cy w h kx ky 1)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def generate_labels(json_path: Path, output_dir: Path, variant: str = "7col"):
    print(f"Loading {json_path} ...")
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    assert len(data) == 6500, f"Expected 6500 records, got {len(data)}"

    n_files = 0
    n_nonempty = 0
    n_lines = 0

    for rec in data:
        parts = rec["image_path"].split("/")
        split, filename = parts[-3], parts[-1]
        stem = filename.rsplit(".", 1)[0]

        lines = []
        if rec["has_fire"] == 1 and rec["fire_base"] is not None:
            kx, ky = rec["fire_base"]
            fire_boxes = [b for b in rec["boxes"] if b["cls_id"] == 0]

            if variant in ("primary_box", "primary_box_8col"):
                # Section 11.4b: Only keep the primary (largest area) fire box (8 columns: cls cx cy w h kx ky 1)
                if fire_boxes:
                    b = max(fire_boxes, key=lambda x: x["bbox"][2] * x["bbox"][3])
                    cx, cy, w, h = b["bbox"]
                    lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {kx:.6f} {ky:.6f} 1")
            elif variant == "primary_box_7col":
                if fire_boxes:
                    b = max(fire_boxes, key=lambda x: x["bbox"][2] * x["bbox"][3])
                    cx, cy, w, h = b["bbox"]
                    lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {kx:.6f} {ky:.6f}")
            else:
                for b in fire_boxes:
                    cx, cy, w, h = b["bbox"]  # R1: normalized cx cy w h
                    if variant == "7col":
                        lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {kx:.6f} {ky:.6f}")
                    elif variant == "8col":
                        lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {kx:.6f} {ky:.6f} 1")
                    else:
                        raise ValueError(f"Unknown variant: {variant}")

        out_split_dir = output_dir / split
        out_split_dir.mkdir(parents=True, exist_ok=True)

        txt_file = out_split_dir / f"{stem}.txt"
        with open(txt_file, "w", encoding="utf-8", newline="\r\n") as f:
            if lines:
                f.write("\n".join(lines) + "\n")

        n_files += 1
        n_nonempty += bool(lines)
        n_lines += len(lines)

    print(f"Done! Generated to: {output_dir}")
    print(f"Total files: {n_files} (Non-empty: {n_nonempty}, Empty: {n_files - n_nonempty})")
    print(f"Total lines: {n_lines}")
    expected_lines = 4509 if variant in ("primary_box", "primary_box_8col", "primary_box_7col") else 4838
    assert (n_files, n_nonempty, n_lines) == (6500, 4509, expected_lines), f"Invariant check failed: got {(n_files, n_nonempty, n_lines)}"
    print(f"Verification OK (6500 / 4509 / {expected_lines} matched exactly).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path, default=Path("D:/LAB/FireGrounder-V3/datasets/fire_ground_dataset/dataset_labels.json"))
    parser.add_argument("--out", type=Path, default=Path("D:/LAB/FireGrounder-V3/datasets/home-fire-dataset/labels_primary_box"))
    parser.add_argument("--variant", type=str, choices=["7col", "8col", "primary_box", "primary_box_8col", "primary_box_7col"], default="primary_box")
    args = parser.parse_args()
    generate_labels(args.json, args.out, args.variant)

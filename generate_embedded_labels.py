#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Script sinh nhãn primary-box 8 cột từ dataset_labels.json,
nén gzip, encode base64, và nhúng vào train_flamefoot_kaggle_embedded.py.

Chạy:
    python generate_embedded_labels.py

Output: train_flamefoot_kaggle_embedded.py (đã có nhãn nhúng)
"""

import base64
import gzip
import json
from pathlib import Path

# ═══════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════

JSON_PATH = Path("datasets/fire_ground_dataset/dataset_labels.json")
TEMPLATE_PATH = Path("train_flamefoot_kaggle_embedded.py")
OUTPUT_PATH = Path("train_flamefoot_kaggle_embedded.py")

# ═══════════════════════════════════════════════════════════════════════════

def generate_labels_jsonl(json_path):
    """Sinh nhãn primary-box 8 cột theo format JSONL."""
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    assert len(data) == 6500, f"Expected 6500 records, got {len(data)}"

    lines = []
    n_nonempty = 0

    for rec in data:
        parts = rec["image_path"].replace("\\", "/").split("/")
        split, filename = parts[-3], parts[-1]
        stem = filename.rsplit(".", 1)[0]

        label_line = ""
        if rec.get("has_fire") == 1 and rec.get("fire_base"):
            kx, ky = rec["fire_base"]
            fire_boxes = [b for b in rec.get("boxes", []) if b.get("cls_id") == 0]
            if fire_boxes:
                # Chỉ lấy box lớn nhất (Primary Box)
                b = max(fire_boxes, key=lambda x: x["bbox"][2] * x["bbox"][3])
                cx, cy, w, h = b["bbox"]
                label_line = f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {kx:.6f} {ky:.6f} 1"
                n_nonempty += 1

        # JSONL: mỗi dòng = 1 record JSON
        lines.append(json.dumps({"split": split, "stem": stem, "label": label_line}, ensure_ascii=False))

    jsonl = "\n".join(lines)

    print(f"Sinh nhãn: {len(data)} file, {n_nonempty} có nội dung")
    assert n_nonempty == 4509, f"Expected 4509 fire images, got {n_nonempty}"

    return jsonl

def compress_and_encode(jsonl):
    """Nén gzip và encode base64."""
    compressed = gzip.compress(jsonl.encode("utf-8"), compresslevel=9)
    encoded = base64.b64encode(compressed).decode("ascii")
    print(f"Kích thước: {len(jsonl)} bytes → {len(compressed)} bytes (gzip) → {len(encoded)} chars (base64)")
    return encoded

def embed_into_script(template_path, encoded, output_path):
    """Nhúng encoded string vào script."""
    template = template_path.read_text(encoding="utf-8")

    # Tìm dòng LABELS_EMBEDDED = ""
    if 'LABELS_EMBEDDED = ""' not in template:
        raise ValueError("Không tìm thấy placeholder LABELS_EMBEDDED trong template")

    # Chia base64 string thành nhiều dòng để dễ đọc (mỗi dòng 80 ký tự)
    lines = []
    for i in range(0, len(encoded), 80):
        lines.append(f'    "{encoded[i:i+80]}"')

    embedded_str = "(\n" + "\n".join(lines) + "\n)"

    # Thay thế
    modified = template.replace('LABELS_EMBEDDED = ""', f'LABELS_EMBEDDED = {embedded_str}')

    output_path.write_text(modified, encoding="utf-8")
    print(f"Đã ghi: {output_path}")

def main():
    print("═" * 80)
    print("SINH NHÃN NHÚNG CHO KAGGLE PIPELINE")
    print("═" * 80)

    if not JSON_PATH.is_file():
        raise FileNotFoundError(f"Không tìm thấy: {JSON_PATH}")

    if not TEMPLATE_PATH.is_file():
        raise FileNotFoundError(f"Không tìm thấy: {TEMPLATE_PATH}")

    print(f"\n1. Đọc JSON: {JSON_PATH}")
    jsonl = generate_labels_jsonl(JSON_PATH)

    print(f"\n2. Nén và encode...")
    encoded = compress_and_encode(jsonl)

    print(f"\n3. Nhúng vào script...")
    embed_into_script(TEMPLATE_PATH, encoded, OUTPUT_PATH)

    print(f"\n✓ Hoàn tất!")
    print(f"\nBây giờ có thể upload {OUTPUT_PATH.name} lên Kaggle và chạy:")
    print(f"  !python {OUTPUT_PATH.name} --device 0")

if __name__ == "__main__":
    main()

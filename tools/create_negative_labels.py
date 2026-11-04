#!/usr/bin/env python3
"""
Tạo file .txt rỗng (negative labels) cho Hard Negatives.

Usage:
    python tools/create_negative_labels.py \
        --images datasets/hard_negatives/images \
        --out datasets/hard_negatives/labels
"""

import argparse
from pathlib import Path
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser(description="Create empty label files for negative samples")
    parser.add_argument("--images", type=Path, required=True,
                       help="Directory containing HN images")
    parser.add_argument("--out", type=Path, required=True,
                       help="Output directory for labels")

    args = parser.parse_args()

    if not args.images.exists():
        print(f"❌ Images directory not found: {args.images}")
        return 1

    # Create output directory
    args.out.mkdir(parents=True, exist_ok=True)

    # Find all images
    image_files = []
    for ext in ["*.jpg", "*.jpeg", "*.png"]:
        image_files.extend(args.images.glob(ext))

    if not image_files:
        print(f"ERROR: No images found in {args.images}")
        return 1

    print(f"Creating empty labels for {len(image_files)} images...")

    created = 0
    for img_path in tqdm(image_files):
        label_path = args.out / f"{img_path.stem}.txt"

        # Create empty file
        label_path.touch()
        created += 1

    print(f"\nOK: Created {created} empty label files in {args.out}")

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())

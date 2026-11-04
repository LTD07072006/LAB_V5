#!/usr/bin/env python3
"""
Tạo crops và augmentation từ ảnh Hard Negative.

Usage:
    python tools/make_hard_negative_crops.py \
        --images test_418.jpg test_888.jpg test_99.jpg \
        --target-count 30 \
        --out datasets/hard_negatives/augmented/ \
        --strategy multi_crop,color_jitter,rotate
"""

import argparse
import random
from pathlib import Path
from typing import List
import cv2
import numpy as np
from tqdm import tqdm


def multi_crop(img: np.ndarray, n_crops: int = 3) -> List[np.ndarray]:
    """Generate multiple random crops from image."""
    h, w = img.shape[:2]
    crops = []

    for _ in range(n_crops):
        # Random crop size (70%-95% of original)
        crop_ratio = random.uniform(0.7, 0.95)
        crop_h = int(h * crop_ratio)
        crop_w = int(w * crop_ratio)

        # Random position
        y1 = random.randint(0, h - crop_h)
        x1 = random.randint(0, w - crop_w)

        crop = img[y1:y1+crop_h, x1:x1+crop_w]
        # Resize back to original size
        crop = cv2.resize(crop, (w, h))
        crops.append(crop)

    return crops


def color_jitter(img: np.ndarray, n_variations: int = 3) -> List[np.ndarray]:
    """Apply color jittering."""
    variations = []

    for _ in range(n_variations):
        result = img.copy()

        # HSV adjustments
        hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV).astype(np.float32)

        # Hue shift (-10 to +10)
        hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-10, 10)) % 180

        # Saturation scale (0.8 to 1.2)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.8, 1.2), 0, 255)

        # Value scale (0.8 to 1.2)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * random.uniform(0.8, 1.2), 0, 255)

        result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        variations.append(result)

    return variations


def rotate_image(img: np.ndarray, n_rotations: int = 3) -> List[np.ndarray]:
    """Rotate image by random angles."""
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    rotations = []

    for _ in range(n_rotations):
        angle = random.uniform(-15, 15)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        rotations.append(rotated)

    return rotations


def main():
    parser = argparse.ArgumentParser(description="Create augmented hard negatives")
    parser.add_argument("--images", nargs="+", required=True,
                       help="Source images to augment")
    parser.add_argument("--target-count", type=int, default=30,
                       help="Target total number of augmented images")
    parser.add_argument("--out", type=Path, required=True,
                       help="Output directory")
    parser.add_argument("--strategy", type=str, default="multi_crop,color_jitter,rotate",
                       help="Augmentation strategies (comma-separated)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    # Parse strategies
    strategies = [s.strip() for s in args.strategy.split(',')]

    # Load images
    print(f"[1/3] Loading {len(args.images)} source images...")
    source_images = []
    for img_path_str in args.images:
        img_path = Path(img_path_str)
        if not img_path.exists():
            print(f"  WARNING: Not found: {img_path}")
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  WARNING: Failed to read: {img_path}")
            continue

        source_images.append({
            "path": img_path,
            "name": img_path.stem,
            "image": img,
        })
        print(f"  OK: {img_path.name}")

    if not source_images:
        print("ERROR: No valid source images")
        return 1

    # Calculate augmentations per image
    n_per_image = args.target_count // len(source_images)
    print(f"\n[2/3] Generating {n_per_image} augmentations per source image...")

    # Create output directory
    args.out.mkdir(parents=True, exist_ok=True)

    # Generate augmentations
    generated = 0
    for src in tqdm(source_images, desc="Augmenting"):
        img = src['image']
        base_name = src['name']

        augmented = []

        # Apply strategies
        if 'multi_crop' in strategies:
            augmented.extend(multi_crop(img, n_crops=n_per_image // len(strategies)))

        if 'color_jitter' in strategies:
            augmented.extend(color_jitter(img, n_variations=n_per_image // len(strategies)))

        if 'rotate' in strategies:
            augmented.extend(rotate_image(img, n_rotations=n_per_image // len(strategies)))

        # Save augmented images
        for i, aug_img in enumerate(augmented[:n_per_image]):
            out_name = f"{base_name}_aug{i:03d}.jpg"
            out_path = args.out / out_name
            cv2.imwrite(str(out_path), aug_img)
            generated += 1

    print(f"\n[3/3] Generated {generated} augmented images in {args.out}")

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())

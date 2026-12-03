#!/usr/bin/env python3
"""
Tìm ảnh giống failure mode từ tập train/val.

Usage:
    python tools/find_similar_negatives.py \
        --targets datasets/dataset_fire_pose/images/test/test_418.jpg \
                  datasets/dataset_fire_pose/images/test/test_888.jpg \
                  datasets/dataset_fire_pose/images/test/test_99.jpg \
        --search-in datasets/dataset_fire_pose/images/train \
                    datasets/dataset_fire_pose/images/val \
        --out datasets/hard_negatives/candidates.json
"""

import argparse
import json
from pathlib import Path
from typing import List, Dict
import numpy as np
import cv2
from tqdm import tqdm


def extract_hsv_histogram(image_path: Path, bins: int = 50) -> np.ndarray:
    """Extract normalized HSV histogram from image."""
    img = cv2.imread(str(image_path))
    if img is None:
        return None

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Calculate histogram for each channel
    hist_h = cv2.calcHist([hsv], [0], None, [bins], [0, 180])
    hist_s = cv2.calcHist([hsv], [1], None, [bins], [0, 256])
    hist_v = cv2.calcHist([hsv], [2], None, [bins], [0, 256])

    # Normalize
    hist_h = cv2.normalize(hist_h, hist_h).flatten()
    hist_s = cv2.normalize(hist_s, hist_s).flatten()
    hist_v = cv2.normalize(hist_v, hist_v).flatten()

    # Concatenate
    return np.concatenate([hist_h, hist_s, hist_v])


def cosine_similarity(hist1: np.ndarray, hist2: np.ndarray) -> float:
    """Compute cosine similarity between two histograms."""
    dot = np.dot(hist1, hist2)
    norm1 = np.linalg.norm(hist1)
    norm2 = np.linalg.norm(hist2)
    return dot / (norm1 * norm2 + 1e-8)


def has_fire_label(image_path: Path) -> bool:
    """Check if image has fire labels (non-empty label file)."""
    # Try various standard YOLO label folder layouts:
    # Case 1: <root>/<split>/images/<name>.jpg -> <root>/<split>/labels/<name>.txt
    # Case 2: <root>/images/<split>/<name>.jpg -> <root>/labels/<split>/<name>.txt
    # Case 3: datasets/dataset_fire_pose/labels/<split>/<name>.txt
    candidates = [
        image_path.parent.parent / "labels" / f"{image_path.stem}.txt",
        image_path.parent.parent / "labels" / image_path.parent.name / f"{image_path.stem}.txt",
        image_path.parents[3] / "dataset_fire_pose" / "labels" / image_path.parent.parent.name / f"{image_path.stem}.txt" if len(image_path.parents) > 3 else None,
    ]

    for label_path in candidates:
        if label_path and label_path.exists():
            with open(label_path, 'r', encoding='utf-8', errors='ignore') as f:
                lines = [line.strip() for line in f if line.strip()]
            return len(lines) > 0

    return False


def main():
    parser = argparse.ArgumentParser(description="Find images similar to target failure modes")
    parser.add_argument("--targets", nargs="+", required=True,
                       help="Target failure mode images (test_418.jpg, test_888.jpg, test_99.jpg)")
    parser.add_argument("--search-in", nargs="+", required=True,
                       help="Directories to search in (train, val)")
    parser.add_argument("--out", type=Path, required=True,
                       help="Output JSON file")
    parser.add_argument("--top-k", type=int, default=50,
                       help="Number of top similar images per target")
    parser.add_argument("--min-similarity", type=float, default=0.7,
                       help="Minimum cosine similarity threshold")

    args = parser.parse_args()

    # Extract histograms from targets
    print("[1/4] Extracting histograms from target images...")
    targets = []
    for target_path in args.targets:
        target_path = Path(target_path)
        if not target_path.exists():
            print(f"  WARNING: Target not found: {target_path}")
            continue

        hist = extract_hsv_histogram(target_path)
        if hist is None:
            print(f"  WARNING: Failed to read: {target_path}")
            continue

        targets.append({
            "path": str(target_path),
            "name": target_path.name,
            "histogram": hist,
        })
        print(f"  OK: {target_path.name}")

    if not targets:
        print("ERROR: No valid target images")
        return 1

    # Collect all images to search
    print(f"\n[2/4] Scanning {len(args.search_in)} directories...")
    search_images = []
    for search_dir in args.search_in:
        search_dir = Path(search_dir)
        if not search_dir.exists():
            print(f"  WARNING: Directory not found: {search_dir}")
            continue

        for ext in ["*.jpg", "*.jpeg", "*.png"]:
            search_images.extend(search_dir.glob(ext))

    print(f"  Found {len(search_images)} images")

    # Filter out images with fire labels
    print("\n[3/4] Filtering out images with fire labels...")
    negative_images = []
    for img_path in tqdm(search_images, desc="Checking labels"):
        if not has_fire_label(img_path):
            negative_images.append(img_path)

    print(f"  {len(negative_images)} images without fire labels")

    # Compute similarities
    print("\n[4/4] Computing similarities...")
    results = []

    for target in targets:
        print(f"\n   Target: {target['name']}")
        similarities = []

        for img_path in tqdm(negative_images, desc="   Comparing", leave=False):
            hist = extract_hsv_histogram(img_path)
            if hist is None:
                continue

            sim = cosine_similarity(target['histogram'], hist)
            if sim >= args.min_similarity:
                similarities.append({
                    "path": str(img_path),
                    "name": img_path.name,
                    "similarity": float(sim),
                })

        # Sort by similarity
        similarities.sort(key=lambda x: x['similarity'], reverse=True)
        top_k = similarities[:args.top_k]

        results.append({
            "target": target['name'],
            "target_path": target['path'],
            "candidates": top_k,
            "count": len(top_k),
        })

        print(f"  Found {len(top_k)} candidates (sim >= {args.min_similarity})")
        if top_k:
            print(f"  Top similarity: {top_k[0]['similarity']:.3f} - {top_k[0]['name']}")

    # Save results
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nOK: Results saved to {args.out}")

    # Summary
    total_candidates = sum(r['count'] for r in results)
    print(f"\nSummary:")
    print(f"  Total candidates: {total_candidates}")
    for r in results:
        print(f"  - {r['target']}: {r['count']} candidates")

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())

#!/usr/bin/env python3
"""
Train FlameFoot Run 4: Targeted Hard Negatives
Stage 2 - Adding 45 Hard Negative images targeting red carpet and white lamp failure modes

Usage (Kaggle):
    python train_flamefoot_run4.py

Dataset: fire_base_pose_run4.yaml
- Train: 3915 images (2740 positive + 1175 negative including 45 HN)
- Val: 1300 images
- Test: 1300 images (93 clean benchmark)

Changes vs Baseline:
1. imgsz: 768 (↑ from 640) - better for small keypoints
2. Stronger augmentation (hsv, degrees) - prevent HN overfit
3. kobj: 2.0 (↑ from 1.0) - emphasize keypoint objectness
"""

import sys
from pathlib import Path

# Ensure ultralytics is available
try:
    from ultralytics import YOLO
except ImportError:
    print("ERROR: ultralytics not installed")
    print("Run: pip install ultralytics>=8.3.0")
    sys.exit(1)


def main():
    print("=" * 70)
    print("FlameFoot Run 4 Training - Hard Negatives")
    print("=" * 70)

    # Paths
    model_config = "firebase_yolo26n_pose.yaml"
    data_config = "fire_base_pose_run4.yaml"

    # Verify files exist
    if not Path(model_config).exists():
        print(f"ERROR: Model config not found: {model_config}")
        sys.exit(1)

    if not Path(data_config).exists():
        print(f"ERROR: Data config not found: {data_config}")
        sys.exit(1)

    print(f"\nModel: {model_config}")
    print(f"Data: {data_config}")

    # Initialize model
    print("\n[1/3] Loading model architecture...")
    model = YOLO(model_config)

    # Training configuration
    train_args = {
        # Image & Batch
        "imgsz": 768,           # ⬆️ Increased from 640 for better keypoint accuracy
        "batch": 16,
        "epochs": 150,
        "patience": 30,
        "save_period": 10,
        "device": 0,            # GPU

        # Data augmentation - STRONGER for Hard Negatives
        "hsv_h": 0.02,          # ⬆️ Hue: 0.015 → 0.02 (+33%)
        "hsv_s": 0.8,           # ⬆️ Saturation: 0.7 → 0.8
        "hsv_v": 0.5,           # ⬆️ Value: 0.4 → 0.5
        "degrees": 15.0,        # ⬆️ Rotation: 10 → 15 degrees
        "translate": 0.15,
        "scale": 0.6,
        "shear": 0.0,
        "flipud": 0.0,          # Fire never flips vertically
        "fliplr": 0.5,
        "mosaic": 1.0,
        "mixup": 0.1,

        # Optimizer
        "optimizer": "AdamW",
        "lr0": 0.001,
        "lrf": 0.01,
        "momentum": 0.937,
        "weight_decay": 0.0005,

        # Loss weights
        "box": 7.5,
        "cls": 0.5,
        "kobj": 2.0,            # ⬆️ Increased from 1.0 - emphasize keypoint objectness
        "pose": 12.0,

        # Validation
        "val": True,
        "plots": True,

        # Project
        "project": "runs",
        "name": "train_run4_hn",
        "exist_ok": False,
    }

    print("\n[2/3] Training configuration:")
    print(f"  Resolution: {train_args['imgsz']}px")
    print(f"  Epochs: {train_args['epochs']} (patience {train_args['patience']})")
    print(f"  Batch: {train_args['batch']}")
    print(f"  Augmentation: hsv({train_args['hsv_h']}/{train_args['hsv_s']}/{train_args['hsv_v']}), "
          f"rotate(±{train_args['degrees']}°)")
    print(f"  Loss weights: box={train_args['box']}, cls={train_args['cls']}, "
          f"kobj={train_args['kobj']}, pose={train_args['pose']}")

    # Train
    print("\n[3/3] Starting training...")
    print("-" * 70)

    results = model.train(
        data=data_config,
        **train_args
    )

    print("\n" + "=" * 70)
    print("Training completed!")
    print(f"Best weights: {Path(train_args['project']) / train_args['name'] / 'weights' / 'best.pt'}")
    print("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())

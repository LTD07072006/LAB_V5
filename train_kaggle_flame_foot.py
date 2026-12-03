"""Kaggle T4 GPU Training Script for FlameFoot YOLO-Pose.

Designed to run in a free Kaggle Notebook with a GPU T4 accelerator (~20-25 minutes).
Implements all improvements from SCHEMA.md:
1. flip_idx: [0] -> Enables horizontal flip data augmentation (fliplr=0.5).
2. flipud=0.0 -> Forbids vertical flips (flames burn upwards from the ground).
3. Primary-box filtering -> 1 keypoint per image on the primary flame (4,509 clean samples).
4. Boosted pose loss (pose=15.0) -> Prioritizes ground-contact keypoint accuracy over general bbox.
5. Close mosaic at epoch -10 -> Sharpens boundary localization in final training epochs.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import yaml
from ultralytics import YOLO


def setup_kaggle_environment(working_dir: Path = Path("/kaggle/working")):
    print("=" * 80)
    print("🔥 SETTING UP KAGGLE ENVIRONMENT FOR FLAMEFOOT TRAINING")
    print("=" * 80)

    dataset_input = Path("/kaggle/input/datasets/pengbo00/home-fire-dataset")
    if not dataset_input.exists():
        # Alternative Kaggle input path
        alt_input = Path("/kaggle/input/home-fire-dataset")
        if alt_input.exists():
            dataset_input = alt_input
        else:
            print(f"[!] Warning: {dataset_input} not found. Running in local/test mode.")

    data_dir = working_dir / "dataset"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Link images from Kaggle input
    for split in ["train", "val", "test"]:
        img_dst = data_dir / split / "images"
        lbl_dst = data_dir / split / "labels"
        img_dst.mkdir(parents=True, exist_ok=True)
        lbl_dst.mkdir(parents=True, exist_ok=True)
        
        # Link images
        img_src = dataset_input / split / "images"
        if img_src.exists():
            os.system(f"ln -sf {img_src}/*.jpg {img_dst}/ 2>/dev/null")

    # Generate clean Primary-Box labels directly from dataset_labels.json (exact coordinates preserved)
    labels_json_path = dataset_input / "dataset_labels.json"
    if not labels_json_path.exists():
        labels_json_path = Path("/kaggle/input/dataset_labels.json")

    if labels_json_path.exists():
        print(f"Generating clean Primary-Box labels from {labels_json_path}...")
        with open(labels_json_path, "r", encoding="utf-8") as f:
            records = json.load(f)
        
        gen_count = 0
        for item in records:
            p = item.get("image_path", "")
            fname = Path(p).name
            stem = Path(p).stem
            
            # Determine split
            split = "train"
            for s in ["train", "val", "test"]:
                if f"/{s}/" in p or f"\\{s}\\" in p:
                    split = s
                    break
            
            lbl_file = data_dir / split / "labels" / f"{stem}.txt"
            if item.get("has_fire") == 1 and item.get("boxes"):
                boxes = sorted(item["boxes"], key=lambda b: b["bbox"][2] * b["bbox"][3], reverse=True)
                primary = boxes[0]["bbox"]
                fb = item.get("fire_base")
                if not fb:
                    fb = [primary[0], primary[1] + primary[3] / 2.0]
                
                # Format: 0 cx cy w h kx ky
                line = f"0 {primary[0]:.6f} {primary[1]:.6f} {primary[2]:.6f} {primary[3]:.6f} {fb[0]:.6f} {fb[1]:.6f}\n"
                lbl_file.write_text(line, encoding="utf-8")
                gen_count += 1
            else:
                lbl_file.write_text("", encoding="utf-8")
        print(f"Generated {gen_count} Primary-Box label files.")
    else:
        # Fallback: link existing labels if dataset_labels.json not present directly
        for split in ["train", "val", "test"]:
            lbl_src = dataset_input / split / "labels"
            lbl_dst = data_dir / split / "labels"
            if lbl_src.exists():
                os.system(f"ln -sf {lbl_src}/*.txt {lbl_dst}/ 2>/dev/null")

    # Setup YAML configuration
    yaml_config = {
        "path": str(data_dir),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "kpt_shape": [1, 2],
        "flip_idx": [0],  # CRITICAL: enables fliplr in Ultralytics
        "names": {0: "fire"},
    }

    yaml_path = working_dir / "flame_foot_kaggle.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(yaml_config, f, default_flow_style=False)
    print(f"Created training YAML at: {yaml_path}")

    return yaml_path


def train_flame_foot_model(
    yaml_path: Path,
    base_model: str = "yolov8n-pose.pt",  # or yolo11n-pose.pt
    epochs: int = 35,
    imgsz: int = 640,
    batch: int = 16,
    project: str = "/kaggle/working/runs",
    name: str = "flame_foot_yolo_t4",
):
    print("=" * 80)
    print(f"🚀 STARTING FLAMEFOOT TRAINING ({epochs} EPOCHS, BATCH {batch}, IMGSZ {imgsz})")
    print("=" * 80)

    model = YOLO(base_model)

    # Train with optimal hyperparameters
    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=project,
        name=name,
        device=0,  # Use Kaggle GPU T4
        workers=4,
        # Hyperparameters tailored for flame foot contact
        pose=15.0,        # Boosted keypoint loss weight (default 12.0)
        box=7.5,          # Standard bbox loss weight
        cls=0.5,          # 1 class, low classification weight
        fliplr=0.5,       # Enabled via flip_idx: [0]
        flipud=0.0,       # Ground contact cannot be flipped vertically!
        mosaic=0.8,       # Context mixing
        close_mosaic=10,  # Disable mosaic in final 10 epochs for crisp contact boundaries
        cos_lr=True,      # Cosine annealing learning rate
        lr0=0.01,
        lrf=0.01,
        patience=15,
        save=True,
        verbose=True,
    )

    print("\n" + "=" * 80)
    print("🎉 TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    best_weights = Path(project) / name / "weights" / "best.pt"
    print(f"Best checkpoint saved at: {best_weights}")
    return best_weights


if __name__ == "__main__":
    yaml_file = setup_kaggle_environment()
    # If on Kaggle with GPU:
    # train_flame_foot_model(yaml_file, epochs=35)

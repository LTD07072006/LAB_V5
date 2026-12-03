"""Training script for FireBase-YOLO26n-Pose on Home Fire Dataset.

Features:
- Loads architecture: firebase_yolo26n_pose.yaml (P2-Micro Detection Head)
- Initializes with pretrained weights: yolo11n-pose.pt
- Auto-detects CUDA / CPU
- Supports custom epochs, imgsz, batch size, and resume
- Copies best.pt to models/FireBase_YOLO26/best.pt when training finishes
"""
import argparse
import os
import shutil
from pathlib import Path
import torch
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser(description="Train FireBase-YOLO26n-Pose")
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=384, help="Image resolution (384 or 640)")
    parser.add_argument("--device", type=str, default="", help="Device: '0', 'cpu', etc.")
    parser.add_argument("--workers", type=int, default=0, help="Dataloader workers (0 for Windows CPU)")
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    args = parser.parse_args()

    # Hardware detection
    if not args.device:
        device = "0" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    base_dir = Path("D:/LAB/FireGrounder-V3/models/FireBase_YOLO26")
    yaml_arch = base_dir / "firebase_yolo26n_pose.yaml"
    data_yaml = Path("D:/LAB/FireGrounder-V3/datasets/home-fire-dataset/fire_base_pose.yaml")

    assert yaml_arch.is_file(), f"Model architecture not found at: {yaml_arch}"
    assert data_yaml.is_file(), f"Dataset config not found at: {data_yaml}"

    print("=" * 70)
    print("🔥 HUẤN LUYỆN FIREBASE-YOLO26n-POSE TRÊN HOME FIRE DATASET")
    print(f"• Thiết bị           : {device.upper()} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() and device != 'cpu' else 'Intel CPU'})")
    print(f"• File kiến trúc     : {yaml_arch}")
    print(f"• Dữ liệu            : {data_yaml}")
    print(f"• Epochs             : {args.epochs}")
    print(f"• Kích thước ảnh     : {args.imgsz}")
    print(f"• Batch size         : {args.batch}")
    print("=" * 70)

    # Khởi tạo mô hình kiến trúc P2-Head và nạp pretrained weights
    print("Khởi tạo mô hình và chuyển trọng số pretrained yolo11n-pose.pt...")
    model = YOLO(str(yaml_arch)).load("yolo11n-pose.pt")

    save_project = base_dir / "training_runs"
    run_name = "firebase_yolo26n_trained"

    # Huấn luyện
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=device,
        workers=args.workers,
        project=str(save_project),
        name=run_name,
        exist_ok=True,
        optimizer="AdamW",
        lr0=0.002,
        cos_lr=True,
        close_mosaic=5,
        save=True,
        verbose=True,
        resume=args.resume
    )

    best_ckpt = save_project / run_name / "weights" / "best.pt"
    if best_ckpt.is_file():
        target_best = base_dir / "best.pt"
        shutil.copy2(best_ckpt, target_best)
        print(f"\n✅ Đã hoàn tất huấn luyện! Checkpoint tốt nhất đã được lưu tại:")
        print(f"   • {best_ckpt}")
        print(f"   • {target_best}")

if __name__ == "__main__":
    main()

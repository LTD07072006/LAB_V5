#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
═══════════════════════════════════════════════════════════════════════════════
FLAMEFOOT YOLO-POSE — KAGGLE SELF-CONTAINED TRAINING PIPELINE
═══════════════════════════════════════════════════════════════════════════════

Script huấn luyện FireBase-YOLO26n-Pose với nhãn primary-box 8 cột nhúng sẵn.
KHÔNG phụ thuộc vào file nhãn bên ngoài — chạy độc lập 100% trên Kaggle GPU T4.

Tác giả: FireGrounder-V3 Project
Môi trường: Kaggle Notebook (Tesla T4 x2, 30 GB RAM, 73 GB disk)
Dataset gốc: pengbo00/home-fire-dataset (6500 ảnh, 3900 train / 1300 val / 1300 test)
Nhãn: Primary-box 8 cột (class cx cy w h kx ky visibility) — 4509 ảnh có lửa

═══════════════════════════════════════════════════════════════════════════════
HƯỚNG DẪN SỬ DỤNG TRÊN KAGGLE (3 BƯỚC)
═══════════════════════════════════════════════════════════════════════════════

1. Tạo Notebook mới trên Kaggle, bật GPU T4 x2
2. Add dataset: pengbo00/home-fire-dataset (hoặc upload ảnh vào /kaggle/input)
3. Copy toàn bộ script này vào một cell và chạy:

   !python train_flamefoot_kaggle_embedded.py --device 0

Hoặc chạy trong notebook:

   %run train_flamefoot_kaggle_embedded.py --device 0

Thời gian dự kiến: ~20-25 phút (35 epochs, batch 16, imgsz 640)

═══════════════════════════════════════════════════════════════════════════════
"""

import argparse
import base64
import gzip
import io
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

# ═══════════════════════════════════════════════════════════════════════════
# CẤU HÌNH
# ═══════════════════════════════════════════════════════════════════════════

FIREBASE_YAML = """# FireBase-YOLO26n-Pose Architecture Definition
# Novelty: High-Resolution P2-Micro Detection Head for Tiny Fire & Ground-Contact Localization
# 4 Detection Scales: P2 (stride 4, 1/4 res), P3 (stride 8), P4 (stride 16), P5 (stride 32)

nc: 1
kpt_shape: [1, 3]
scale: n
scales:
  n: [0.50, 0.25, 1024]

backbone:
  - [-1, 1, Conv, [64, 3, 2]]            # 0-P1/2
  - [-1, 1, Conv, [128, 3, 2]]           # 1-P2/4
  - [-1, 2, C3k2, [256, False, 0.25]]    # 2-P2/4
  - [-1, 1, Conv, [256, 3, 2]]           # 3-P3/8
  - [-1, 2, C3k2, [512, False, 0.25]]    # 4-P3/8
  - [-1, 1, Conv, [512, 3, 2]]           # 5-P4/16
  - [-1, 2, C3k2, [512, True]]           # 6-P4/16
  - [-1, 1, Conv, [1024, 3, 2]]          # 7-P5/32
  - [-1, 2, C3k2, [1024, True]]          # 8-P5/32
  - [-1, 1, SPPF, [1024, 5]]             # 9-P5/32
  - [-1, 2, C2PSA, [1024]]               # 10-P5/32

head:
  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]
  - [[-1, 6], 1, Concat, [1]]
  - [-1, 2, C3k2, [512, True]]
  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]
  - [[-1, 4], 1, Concat, [1]]
  - [-1, 2, C3k2, [256, True]]
  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]
  - [[-1, 2], 1, Concat, [1]]
  - [-1, 2, C3k2, [128, True]]           # 19 (P2)
  - [-1, 1, Conv, [128, 3, 2]]
  - [[-1, 16], 1, Concat, [1]]
  - [-1, 2, C3k2, [256, True]]           # 22 (P3)
  - [-1, 1, Conv, [256, 3, 2]]
  - [[-1, 13], 1, Concat, [1]]
  - [-1, 2, C3k2, [512, True]]           # 25 (P4)
  - [-1, 1, Conv, [512, 3, 2]]
  - [[-1, 10], 1, Concat, [1]]
  - [-1, 1, C3k2, [1024, True, 0.5, True]]  # 28 (P5)
  - [[19, 22, 25, 28], 1, Pose26, [nc, kpt_shape]]  # 29
"""

# Nhãn primary-box 8 cột (gzip + base64) — sẽ được sinh sau
LABELS_EMBEDDED = ""  # Placeholder — sẽ thay thế bằng nhãn thật

HP = dict(
    epochs=35,
    imgsz=640,
    batch=16,
    pose=15.0,
    box=7.5,
    cls=0.5,
    fliplr=0.5,
    flipud=0.0,
    mosaic=0.5,
    close_mosaic=10,
    cos_lr=True,
    optimizer="AdamW",
    lr0=0.002,
    lrf=0.01,
    patience=15,
    seed=0,
    deterministic=True,
)

# ═══════════════════════════════════════════════════════════════════════════
# TIỆN ÍCH
# ═══════════════════════════════════════════════════════════════════════════

def section(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

def fail(msg):
    print("\n" + "!" * 80)
    print("LỖI: " + msg)
    print("!" * 80)
    raise SystemExit(1)

def ensure_ultralytics():
    try:
        import ultralytics
        ver = ultralytics.__version__
        major = int(ver.split(".")[0])
        minor = int(ver.split(".")[1])
        if major < 8 or (major == 8 and minor < 3):
            print(f"[!] ultralytics {ver} quá cũ, cần >=8.3.0 (Pose26 module)")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "ultralytics>=8.3.0"])
    except ImportError:
        print("[setup] Cài ultralytics...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics>=8.3.0"])

# ═══════════════════════════════════════════════════════════════════════════
# TÌM DATASET KAGGLE
# ═══════════════════════════════════════════════════════════════════════════

def find_kaggle_dataset():
    """Tìm thư mục chứa train/images, val/images, test/images."""
    # Ưu tiên: dataset chính thức pengbo00
    candidates = [
        Path("/kaggle/input/home-fire-dataset"),
        Path("/kaggle/input/pengbo00/home-fire-dataset"),
        Path("/kaggle/input/datasets/pengbo00/home-fire-dataset"),
    ]

    for p in candidates:
        if (p / "train" / "images").is_dir() and (p / "val" / "images").is_dir():
            return p

    # Quét toàn bộ /kaggle/input
    base = Path("/kaggle/input")
    if base.is_dir():
        for p in base.rglob("train"):
            if (p / "images").is_dir() and (p.parent / "val" / "images").is_dir():
                return p.parent

    fail(
        "Không tìm thấy dataset home-fire-dataset trong /kaggle/input.\n"
        "Bạn cần Add Data → Search 'pengbo00/home-fire-dataset' và attach vào notebook."
    )

# ═══════════════════════════════════════════════════════════════════════════
# GIẢI NÉN NHÃN TỪ EMBEDDED STRING
# ═══════════════════════════════════════════════════════════════════════════

def decode_labels():
    """Giải mã nhãn từ base64 gzip → dict[split][stem] = line."""
    if not LABELS_EMBEDDED or LABELS_EMBEDDED.strip() == "":
        fail(
            "Nhãn chưa được nhúng vào script.\n"
            "Chạy: python generate_embedded_labels.py để tạo script có nhãn."
        )

    try:
        compressed = base64.b64decode(LABELS_EMBEDDED)
        jsonl = gzip.decompress(compressed).decode("utf-8")
    except Exception as e:
        fail(f"Giải mã nhãn thất bại: {e}")

    labels = {"train": {}, "val": {}, "test": {}}
    for line in jsonl.strip().split("\n"):
        if not line:
            continue
        rec = json.loads(line)
        split = rec["split"]
        stem = rec["stem"]
        label_line = rec.get("label", "")  # rỗng = file 0-byte
        labels[split][stem] = label_line

    return labels

def write_labels(labels, work_root):
    """Ghi nhãn ra /kaggle/working/dataset/<split>/labels/<stem>.txt."""
    n_files = n_nonempty = n_lines = 0

    for split in ("train", "val", "test"):
        lbl_dir = work_root / split / "labels"
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for stem, line in labels[split].items():
            txt_file = lbl_dir / f"{stem}.txt"
            txt_file.write_text(line, encoding="utf-8")
            n_files += 1
            if line.strip():
                n_nonempty += 1
                n_lines += line.count("\n") + (1 if line and not line.endswith("\n") else 0)

    print(f"  Đã ghi: {n_files} file nhãn ({n_nonempty} có nội dung, {n_files - n_nonempty} rỗng)")
    print(f"  Tổng dòng: {n_lines}")

    # Verify invariants
    if n_files != 6500:
        fail(f"Số file nhãn sai: {n_files}, mong đợi 6500")
    if n_nonempty != 4509:
        fail(f"Số file có nội dung sai: {n_nonempty}, mong đợi 4509")
    if n_lines != 4509:
        fail(f"Số dòng nhãn sai: {n_lines}, mong đợi 4509 (primary-box)")

    print("  ✓ Verified: 6500 / 4509 / 4509")
    return {"files": n_files, "fire_images": n_nonempty, "lines": n_lines}

# ═══════════════════════════════════════════════════════════════════════════
# CHUẨN BỊ WORK DATASET
# ═══════════════════════════════════════════════════════════════════════════

def link_images(dataset_root, work_root):
    """Symlink thư mục images (Linux) hoặc copy (Windows fallback)."""
    for split in ("train", "val", "test"):
        src = dataset_root / split / "images"
        dst = work_root / split / "images"

        if not src.is_dir():
            print(f"  [!] Thiếu {split}/images — bỏ qua")
            continue

        dst.parent.mkdir(parents=True, exist_ok=True)

        # Kaggle = Linux → symlink
        try:
            if dst.exists() or dst.is_symlink():
                if dst.is_symlink():
                    dst.unlink()
                else:
                    shutil.rmtree(dst)
            os.symlink(src, dst, target_is_directory=True)
            method = "symlink"
        except (OSError, NotImplementedError):
            # Fallback: copy (chậm nhưng chắc chắn)
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
            method = "copy"

        n_img = sum(1 for _ in dst.glob("*"))
        print(f"  [{split}] {n_img} ảnh ({method})")

# ═══════════════════════════════════════════════════════════════════════════
# VERIFY DATASET
# ═══════════════════════════════════════════════════════════════════════════

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def verify_dataset(work_root):
    section("KIỂM TRA NHÃN ↔ ẢNH")

    print(f"{'split':<7}{'ảnh':>7}{'nhãn':>7}{'có lửa':>8}{'nền':>7}{'thiếu':>7}")
    print("-" * 49)

    stats = {}
    for split in ("train", "val", "test"):
        img_dir = work_root / split / "images"
        lbl_dir = work_root / split / "labels"

        if not img_dir.is_dir():
            continue

        imgs = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT}
        lbls = {p.stem: p for p in lbl_dir.glob("*.txt")} if lbl_dir.is_dir() else {}

        if not imgs:
            fail(f"[{split}] 0 ảnh — kiểm tra dataset root")

        missing = sorted(set(imgs) - set(lbls))
        fire = sum(1 for f in lbls.values() if f.stat().st_size > 0)

        print(f"{split:<7}{len(imgs):>7}{len(lbls):>7}{fire:>8}"
              f"{len(lbls) - fire:>7}{len(missing):>7}")

        if missing:
            fail(f"[{split}] {len(missing)} ảnh thiếu nhãn, vd: {missing[:3]}")
        if fire == 0:
            fail(f"[{split}] 0 ảnh có lửa — model sẽ học toàn nền!")

        stats[split] = {"images": len(imgs), "fire_images": fire}

    total_fire = sum(s["fire_images"] for s in stats.values())
    print(f"\n  Tổng ảnh có lửa: {total_fire}")
    if total_fire != 4509:
        print(f"  [!] Mong đợi 4509, có {total_fire}")

    return stats

# ═══════════════════════════════════════════════════════════════════════════
# DATA YAML
# ═══════════════════════════════════════════════════════════════════════════

def write_data_yaml(work_root, out_path):
    import yaml
    cfg = {
        "path": str(work_root).replace("\\", "/"),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "kpt_shape": [1, 3],
        "flip_idx": [0],  # BẮT BUỘC để bật fliplr
        "names": {0: "fire"},
    }
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
    print(f"  Data YAML: {out_path}")

# ═══════════════════════════════════════════════════════════════════════════
# MODEL
# ═══════════════════════════════════════════════════════════════════════════

def build_model(yaml_path, pretrained="yolo11n-pose.pt", strict=False):
    from ultralytics import YOLO

    print(f"  Kiến trúc: {yaml_path}")
    print(f"  Pretrained: {pretrained}")

    try:
        model = YOLO(str(yaml_path))
        model = model.load(pretrained)
        return model
    except Exception as e:
        msg = (
            f"Lỗi nạp kiến trúc: {type(e).__name__}: {e}\n"
            "Nguyên nhân: ultralytics quá cũ, thiếu module Pose26.\n"
            "Chạy: !pip install -U 'ultralytics>=8.3.0'"
        )
        if strict:
            fail(msg)
        print(f"  [!] {msg}")
        print("  [!] Fallback: dùng model gốc (sẽ mất đầu P2)")
        return YOLO(pretrained)

# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="FlameFoot Kaggle Training (Embedded Labels)")
    ap.add_argument("--device", default="auto", help="0 | cpu | auto")
    ap.add_argument("--epochs", type=int, default=HP["epochs"])
    ap.add_argument("--batch", type=int, default=HP["batch"])
    ap.add_argument("--imgsz", type=int, default=HP["imgsz"])
    ap.add_argument("--dry-run", action="store_true", help="Chỉ verify dữ liệu, không train")
    ap.add_argument("--strict", action="store_true", help="Lỗi nếu không nạp được FireBase-YOLO26")
    args = ap.parse_args()

    t_start = time.time()

    # ═══════════════════════════════════════════════════════════════════════
    section("1. TÌM DATASET KAGGLE")
    dataset_root = find_kaggle_dataset()
    print(f"  Dataset: {dataset_root}")
    for split in ("train", "val", "test"):
        d = dataset_root / split / "images"
        if d.is_dir():
            print(f"    {split:<6}: {sum(1 for _ in d.iterdir())} ảnh")

    # ═══════════════════════════════════════════════════════════════════════
    section("2. GIẢI MÃ NHÃN NHÚNG")
    labels = decode_labels()
    print(f"  train: {len(labels['train'])} file")
    print(f"  val  : {len(labels['val'])} file")
    print(f"  test : {len(labels['test'])} file")

    # ═══════════════════════════════════════════════════════════════════════
    section("3. CHUẨN BỊ WORK DATASET")
    work_root = Path("/kaggle/working/dataset")
    if work_root.exists():
        shutil.rmtree(work_root)
    work_root.mkdir(parents=True)

    label_info = write_labels(labels, work_root)
    link_images(dataset_root, work_root)

    # ═══════════════════════════════════════════════════════════════════════
    stats = verify_dataset(work_root)

    # ═══════════════════════════════════════════════════════════════════════
    section("4. DATA YAML")
    data_yaml = Path("/kaggle/working/flame_foot.yaml")
    write_data_yaml(work_root, data_yaml)

    # ═══════════════════════════════════════════════════════════════════════
    section("5. KIẾN TRÚC FIREBASE-YOLO26")
    yaml_path = Path("/kaggle/working/firebase_yolo26n_pose.yaml")
    yaml_path.write_text(FIREBASE_YAML, encoding="utf-8")
    print(f"  Đã ghi: {yaml_path}")

    if args.dry_run:
        section("DRY-RUN: Dữ liệu OK, không train")
        print(f"  Dataset: {dataset_root}")
        print(f"  Work: {work_root}")
        print(f"  Labels: {label_info['fire_images']} ảnh có lửa")
        print("\n  Bỏ --dry-run để train thật.")
        return

    # ═══════════════════════════════════════════════════════════════════════
    section("6. CÀI ĐẶT ULTRALYTICS")
    ensure_ultralytics()

    import torch
    device = args.device
    if device == "auto":
        device = 0 if torch.cuda.is_available() else "cpu"
    if device != "cpu" and not torch.cuda.is_available():
        print("  [!] Không có CUDA → chuyển sang CPU")
        device = "cpu"

    print(f"  Device: {device}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)} x{torch.cuda.device_count()}")

    # ═══════════════════════════════════════════════════════════════════════
    section("7. HUẤN LUYỆN")
    model = build_model(yaml_path, "yolo11n-pose.pt", strict=args.strict)

    hp = {k: v for k, v in HP.items() if k not in ("epochs", "imgsz", "batch")}

    print(f"\n  Epochs: {args.epochs}")
    print(f"  Batch: {args.batch}")
    print(f"  Imgsz: {args.imgsz}")
    print(f"  Pose loss weight: {hp['pose']}")
    print(f"  Optimizer: {hp['optimizer']}")
    print(f"  LR: {hp['lr0']} → {hp['lrf']}")

    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=4 if device != "cpu" else 0,
        project="/kaggle/working/runs",
        name="flame_foot_v1",
        exist_ok=True,
        save=True,
        plots=True,
        verbose=True,
        **hp,
    )

    run_dir = Path("/kaggle/working/runs/flame_foot_v1")
    best_pt = run_dir / "weights" / "best.pt"

    if not best_pt.is_file():
        fail(f"Không tìm thấy {best_pt}")

    # ═══════════════════════════════════════════════════════════════════════
    section("8. VALIDATION")
    try:
        results = model.val(data=str(data_yaml), split="test", verbose=False)
        metrics = {k: float(v) for k, v in getattr(results, "results_dict", {}).items()}
        print("\n  Metrics trên tập Test:")
        for k, v in metrics.items():
            if "map" in k.lower() or "precision" in k.lower() or "recall" in k.lower():
                print(f"    {k:<28}: {v:.4f}")
    except Exception as e:
        print(f"  [!] Validation lỗi: {e}")

    # ═══════════════════════════════════════════════════════════════════════
    section("9. ĐÓNG GÓI")
    out_zip = Path("/kaggle/working/flame_foot_v1_weights.zip")
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(best_pt, arcname="best.pt")
        for f in ["weights/last.pt", "results.csv", "args.yaml"]:
            p = run_dir / f
            if p.is_file():
                zf.write(p, arcname=Path(f).name)

    print(f"  Đã đóng gói: {out_zip} ({out_zip.stat().st_size / 1024 / 1024:.2f} MB)")

    # ═══════════════════════════════════════════════════════════════════════
    section("HOÀN TẤT")
    duration = (time.time() - t_start) / 60
    print(f"  best.pt: {best_pt}")
    print(f"  Weights ZIP: {out_zip}")
    print(f"  Thời gian: {duration:.1f} phút")
    print("\n  Download file ZIP về máy và copy vào:")
    print("    models/FireBase_YOLO26/best.pt")

if __name__ == "__main__":
    main()

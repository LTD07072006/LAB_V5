#!/usr/bin/env python
# ==============================================================================
# FLAMEFOOT — HUAN LUYEN YOLO-POSE TREN BO NHAN PRIMARY-BOX MOI NHAT
# ==============================================================================
"""
Script nay thay the hoan toan `Train_FlameFoot_Optimal_Kaggle.ipynb` (cell 1-8)
va `train_kaggle_flame_foot.py`.

Chay duoc CA HAI moi truong:
  * Local Windows : python train_flamefoot_final.py --dry-run     (kiem tra du lieu)
  * Local Windows : python train_flamefoot_final.py --device 0    (train that)
  * Kaggle        : !python train_flamefoot_final.py --device 0

NGUON NHAN (tu dong, theo thu tu uu tien):
  1. yolo_pose_primary_labels_all6500.zip   <- MOI NHAT, 8 cot, primary-box, 4509 anh co lua
  2. dataset_labels.json                    <- sinh lai primary_box_8col tai cho (co assert invariant)
  3. {split}/labels co san                 <- chi dung khi 2 nguon tren khong co (CANH BAO: multi-box)

AN TOAN:
  * KHONG ghi / sua / xoa bat cu thu gi trong `datasets/` (chi doc).
  * KHONG ghi de `models/FireBase_YOLO26/best.pt`.
  * Moi thu duoc ghi vao `runs/` (hoac /kaggle/working/runs).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

# ==============================================================================
# 0. CAU HINH
# ==============================================================================
REPO_ROOT = Path(__file__).resolve().parent

LABEL_ZIP_NAME = "yolo_pose_primary_labels_old_8col.zip"  # nhan CU (ITK), 8 cot, multi-box; test da loc
LABELS_JSON_NAME = "dataset_labels.json"
GOLD_JSON_NAME = "gold_standard_test_100.json"
# Nhom 1: anh khong co ngon lua (chi tro/khoi) -> khong dua vao benchmark
GOLD_EXCLUDE = {"test_846.jpg",  # chi con tro/khoi, khong co lua
                 "test_115.jpg", "test_174.jpg", "test_248.jpg",
                 "test_53.jpg", "test_949.jpg"}  # nguoi duyet: nhan sai

# Bo nhan primary-box chuan: 6500 file / 4509 dong (1 dong = 1 anh co lua)
EXPECTED_FILES = 6500
EXPECTED_FIRE_IMAGES = 4509
EXPECTED_PER_SPLIT = {"train": 3900, "val": 1300, "test": 1300}

ARCH_YAML = REPO_ROOT / "models" / "FireBase_YOLO26" / "firebase_yolo26n_pose.yaml"
PRETRAINED = REPO_ROOT / "yolo11n-pose.pt"

# Gia tri lay DUNG theo args.yaml cua model baseline (15.13px tren gold-100).
# Cac run truoc lech o mosaic/pose/close_mosaic/cos_lr nen that bai tren lua nho.
HP = dict(
    epochs=60,        # baseline dung 50; tang nhe vi best epoch van o cuoi
    imgsz=768,        # 640 -> 768: lua cuc nho (0.03-0.3% dien tich) can do phan giai cao hon
    batch=8,
    pose=12.0,        # baseline: 12.0 (khong phai 15.0)
    box=7.5,
    cls=0.5,
    fliplr=0.5,       # chi co tac dung khi flip_idx=[0]
    flipud=0.0,       # lua khong bao gio chay tu tran xuong
    mosaic=1.0,       # baseline: 1.0 — quan trong nhat cho vat the nho
    close_mosaic=5,   # baseline: 5
    cos_lr=False,     # baseline: False
    optimizer="AdamW",  # voi "auto" Ultralytics BO QUA lr0/lrf
    lr0=0.002,
    lrf=0.01,
    patience=100,     # baseline: 100 (dung de early-stop cat ngang)
    seed=0,
    deterministic=True,
)


# ==============================================================================
# 1. TIEN ICH
# ==============================================================================
def section(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def fail(msg: str) -> "NoReturn":
    print("\n" + "!" * 80)
    print("LOI: " + msg)
    print("!" * 80)
    raise SystemExit(1)


def ensure_packages() -> None:
    """Cai ultralytics neu thieu (dung duoc ca .py lan notebook)."""
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        print("[setup] ultralytics chua co -> pip install ...")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q",
             "ultralytics>=8.3.0", "opencv-python-headless", "pyyaml"]
        )


# ==============================================================================
# 2. TIM DATASET ROOT (chi doc)
# ==============================================================================
def is_dataset_root(p: Path) -> bool:
    return (p / "train" / "images").is_dir() and (p / "val" / "images").is_dir()


def find_dataset_root(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not is_dataset_root(p):
            fail(f"--dataset '{p}' khong co train/images + val/images")
        return p

    candidates = [
        REPO_ROOT / "datasets" / "home-fire-dataset",
        REPO_ROOT / "datasets" / "dataset_fire_pose",
        Path("/kaggle/input/datasets/pengbo00/home-fire-dataset"),
        Path("/kaggle/input/home-fire-dataset"),
    ]
    for c in candidates:
        if is_dataset_root(c):
            return c

    # Kaggle: quet moi dataset duoc attach
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.is_dir():
        for p in kaggle_in.rglob("train/images"):
            if (p.parent.parent / "val" / "images").is_dir():
                return p.parent.parent

    fail(
        "Khong tim thay dataset (can <root>/train/images + <root>/val/images).\n"
        "  -> Truyen --dataset <duong_dan> hoac tai dataset ve datasets/home-fire-dataset"
    )


# ==============================================================================
# 3. NGUON NHAN MOI NHAT
# ==============================================================================
def find_label_dir() -> Path | None:
    """Kaggle tu giai nen zip nhan -> tim thu muc co <split>/labels/*.txt."""
    # chi quet /kaggle/input: o local, neu thieu zip thi phai roi vao nhanh
    # "existing" de con canh bao multi-box
    roots = [Path("/kaggle/input")]
    found = []
    for base in roots:
        if not base.is_dir():
            continue
        for d in base.rglob("labels"):
            if d.name != "labels" or d.parent.name != "train":
                continue
            root = d.parent.parent
            if (root / "val" / "labels").is_dir():
                found.append(root)
    if not found:
        return None
    # uu tien thu muc co gold json di kem
    found.sort(key=lambda r: (r / GOLD_JSON_NAME).is_file(), reverse=True)
    return found[0]


def find_label_source(explicit: str | None, mode: str) -> Path | None:
    """Tra ve duong dan zip hoac json, hoac None neu dung nhan co san."""
    if mode == "existing":
        return None

    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.exists():
            fail(f"--labels '{p}' khong ton tai")
        return p

    zips = list(REPO_ROOT.glob("*.zip")) + list((REPO_ROOT / "datasets").glob("*.zip"))
    for d in (Path("/kaggle/input"), Path("/kaggle/working")):
        if d.is_dir():
            zips += list(d.rglob(LABEL_ZIP_NAME))
    zips = [z for z in zips if z.name == LABEL_ZIP_NAME] + \
           [z for z in zips if z.name != LABEL_ZIP_NAME]

    for z in zips:
        try:
            with zipfile.ZipFile(z) as zf:
                names = zf.namelist()
        except zipfile.BadZipFile:
            continue
        # CHI chap nhan zip thuc su chua nhan, khong doan theo ten file
        if any(n.startswith("train/labels/") and n.endswith(".txt") for n in names):
            return z

    d = find_label_dir()
    if d is not None:
        return d

    jsons = []
    for d2 in (REPO_ROOT / "datasets", Path("/kaggle/input"), Path("/kaggle/working")):
        if d2.is_dir():
            jsons += [p for p in d2.rglob(LABELS_JSON_NAME) if p.is_file()]
    if jsons:
        return max(jsons, key=lambda p: p.stat().st_mtime)

    return None


# ==============================================================================
# 4. SINH NHAN primary_box_8col TU dataset_labels.json
# ==============================================================================
def normalize_label(text: str) -> tuple[str, int, int]:
    """Ep moi dong ve dung 8 cot (cls cx cy w h kx ky vis).

    7 cot  -> them visibility = 1 (Ultralytics se reject neu thieu)
    >8 cot -> cat ve 8
    <7 cot -> loai dong do (khong the cuu), dem vao `dropped`
    """
    out, fixed, dropped = [], 0, 0
    for line in text.splitlines():
        p = line.split()
        if not p:
            continue
        if len(p) == 8:
            out.append(" ".join(p))
        elif len(p) == 7:
            out.append(" ".join(p) + " 1")
            fixed += 1
        elif len(p) > 8:
            out.append(" ".join(p[:8]))
            fixed += 1
        else:
            dropped += 1
    return ("\n".join(out) + ("\n" if out else "")), fixed, dropped


def labels_from_json(json_path: Path, out_root: Path) -> dict:
    """Giong het logic `datasets/build_yolo_labels.py --variant primary_box_8col`."""
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    if len(data) != EXPECTED_FILES:
        fail(f"{json_path.name}: {len(data)} record, mong doi {EXPECTED_FILES}")

    n_nonempty = 0
    per_split = Counter()

    for rec in data:
        parts = rec["image_path"].replace("\\", "/").split("/")
        split, filename = parts[-3], parts[-1]
        stem = filename.rsplit(".", 1)[0]

        lines = []
        if rec.get("has_fire") == 1 and rec.get("fire_base"):
            kx, ky = rec["fire_base"]
            for b in rec.get("boxes", []):
                if b.get("cls_id") == 0:
                    cx, cy, w, h = b["bbox"]
                    lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {kx:.6f} {ky:.6f} 1")
        line = "\n".join(lines) + ("\n" if lines else "")

        dst = out_root / split / "labels" / f"{stem}.txt"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(line, encoding="utf-8")
        per_split[split] += 1
        n_nonempty += bool(line)

    if n_nonempty != EXPECTED_FIRE_IMAGES:
        fail(f"Sinh nhan sai: {n_nonempty} anh co lua, mong doi {EXPECTED_FIRE_IMAGES}")

    return {"source": str(json_path), "files": len(data), "fire_images": n_nonempty,
            "per_split": dict(per_split)}


def labels_from_zip(zip_path: Path, out_root: Path) -> dict:
    """Boc dung cac file <split>/labels/*.txt, bo qua moi thu khac."""
    per_split = Counter()
    fire_images = 0
    fixed = dropped = 0
    gold_path = None

    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        txts = [n for n in names if n.endswith(".txt") and "/labels/" in n]
        if not txts:
            fail(f"{zip_path.name}: khong co <split>/labels/*.txt ben trong")

        for n in txts:
            dst = out_root / n
            dst.parent.mkdir(parents=True, exist_ok=True)
            txt, fx, dr = normalize_label(zf.read(n).decode("utf-8", "replace"))
            dst.write_text(txt, encoding="utf-8")
            fixed += fx
            dropped += dr
            per_split[n.split("/")[0]] += 1
            if txt.strip():
                fire_images += 1

        for n in names:
            if n.endswith(GOLD_JSON_NAME):
                gold_path = out_root / GOLD_JSON_NAME
                gold_path.write_bytes(zf.read(n))
                break

    return {"source": str(zip_path), "files": len(txts), "fire_images": fire_images,
            "per_split": dict(per_split), "fixed": fixed, "dropped": dropped,
            "gold_json": str(gold_path) if gold_path else None}


def labels_from_dir(src: Path, out_root: Path) -> dict:
    """Copy nhan tu <src>/<split>/labels/*.txt (truong hop Kaggle giai nen zip)."""
    per_split, fire, gold = Counter(), 0, None
    fixed = dropped = 0
    for split in ("train", "val", "test"):
        d = src / split / "labels"
        if not d.is_dir():
            continue
        dst = out_root / split / "labels"
        dst.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*.txt"):
            txt, fx, dr = normalize_label(f.read_text(encoding="utf-8", errors="replace"))
            (dst / f.name).write_text(txt, encoding="utf-8")
            fixed += fx
            dropped += dr
            per_split[split] += 1
            if txt.strip():
                fire += 1
    g = src / GOLD_JSON_NAME
    if g.is_file():
        gold = out_root / GOLD_JSON_NAME
        shutil.copy2(g, gold)
    return {"source": str(src), "files": sum(per_split.values()),
            "fire_images": fire, "per_split": dict(per_split),
            "fixed": fixed, "dropped": dropped,
            "gold_json": str(gold) if gold else None}


def labels_from_existing(dataset_root: Path, out_root: Path) -> dict:
    per_split = Counter()
    fire_images = 0
    fixed = dropped = 0
    for split in ("train", "val", "test"):
        src = dataset_root / split / "labels"
        if not src.is_dir():
            continue
        dst = out_root / split / "labels"
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.glob("*.txt"):
            txt, fx, dr = normalize_label(f.read_text(encoding="utf-8", errors="replace"))
            (dst / f.name).write_text(txt, encoding="utf-8")
            fixed += fx
            dropped += dr
            per_split[split] += 1
            if txt.strip():
                fire_images += 1
    return {"source": f"existing:{dataset_root}", "files": sum(per_split.values()),
            "fire_images": fire_images, "per_split": dict(per_split),
            "fixed": fixed, "dropped": dropped}


# ==============================================================================
# 5. DUNG WORK DATASET (anh = symlink thu muc, nhan = file that)
# ==============================================================================
def is_kaggle() -> bool:
    """Chi coi la Kaggle khi that su chay tren Linux (Windows co the co o D:////kaggle)."""
    return sys.platform.startswith("linux") and Path("/kaggle/working").is_dir()


def place_images(src: Path, dst: Path) -> tuple[int, str]:
    """Chep anh vao work dir bang hardlink (cung o dia) hoac copy.

    KHONG dung symlink: Ultralytics resolve symlink ve duong dan goc roi tim
    thu muc labels/ nam canh anh goc -> doc nham nhan cua dataset goc.
    """
    dst.mkdir(parents=True, exist_ok=True)
    n_link = n_copy = 0
    for f in src.iterdir():
        if f.suffix.lower() not in IMG_EXT:
            continue
        out = dst / f.name
        if out.exists():
            continue
        try:
            os.link(f, out)
            n_link += 1
        except OSError:
            shutil.copy2(f, out)
            n_copy += 1
    how = f"hardlink {n_link}" + (f" + copy {n_copy}" if n_copy else "")
    return n_link + n_copy, how


def reset_dir(p: Path) -> None:
    """Xoa work dir cu. Chi cho phep xoa thu muc ten _work_dataset."""
    if p.exists():
        if p.name != "_work_dataset":
            fail(f"Tu choi xoa '{p}' (ten thu muc khong phai _work_dataset)")
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)


def add_hard_negatives(work_root: Path, repeat: int, list_path: Path) -> int:
    """Nhan ban anh nen co nguon sang them `repeat` lan (cung 1 nhan rong)."""
    if repeat <= 0 or not list_path.is_file():
        return 0
    items = json.loads(list_path.read_text(encoding="utf-8")).get("items", [])
    made = 0
    for it in items:
        if it.get("split") != "train":
            continue
        src = work_root / "train" / "images" / (it["stem"] + ".jpg")
        if not src.is_file():
            continue
        for k in range(repeat):
            dst = work_root / "train" / "images" / f"{it['stem']}__neg{k}.jpg"
            lbl = work_root / "train" / "labels" / f"{it['stem']}__neg{k}.txt"
            if dst.exists():
                continue
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
            lbl.write_text("", encoding="utf-8")
            made += 1
    return made


def prepare_work_dataset(dataset_root: Path, work_root: Path,
                         label_info: dict) -> dict:
    section("3. DUNG WORK DATASET (dataset goc chi doc)")
    # KHONG xoa work_root o day — nhan da duoc ghi vao truoc do

    for split in ("train", "val", "test"):
        img_src = dataset_root / split / "images"
        if not img_src.is_dir():
            print(f"  [{split}] khong co images -> bo qua")
            continue
        n_img, method = place_images(img_src, work_root / split / "images")
        print(f"  [{split}] images: {n_img} file ({method})")

    return {"work_root": str(work_root)}


# ==============================================================================
# 6. KIEM TRA NGHIEM NGAT (chong train tren du lieu rac)
# ==============================================================================
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def verify_dataset(work_root: Path) -> dict:
    section("4. KIEM TRA NHAN <-> ANH")

    stats = {}
    print(f"{'split':<7}{'anh':>7}{'nhan':>7}{'co lua':>8}{'nen':>7}{'thieu':>7}{'thua':>6}{'dong':>7}")
    print("-" * 56)

    for split in ("train", "val", "test"):
        img_dir = work_root / split / "images"
        lbl_dir = work_root / split / "labels"
        if not img_dir.is_dir():
            continue

        imgs = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT}
        lbls = {p.stem: p for p in lbl_dir.glob("*.txt")} if lbl_dir.is_dir() else {}

        if not imgs:
            fail(f"[{split}] 0 anh — kiem tra lai dataset root")

        links = [p.name for p in imgs.values() if p.is_symlink()]
        if links:
            fail(f"[{split}] {len(links)} anh la symlink (vd {links[:3]}). "
                 f"Ultralytics se resolve ve anh goc va doc nham nhan o do.")

        missing = sorted(set(imgs) - set(lbls))
        extra = sorted(set(lbls) - set(imgs))
        fire = 0        # so ANH co lua
        fire_lines = 0  # so DONG nhan
        bad_lines = []
        for stem, f in lbls.items():
            n_line = 0
            for i, line in enumerate(f.read_text(encoding="utf-8").splitlines()):
                p = line.split()
                if not p:
                    continue
                if p[0] != "0":
                    bad_lines.append(f"{f.name}:{i} class={p[0]}")
                elif len(p) not in (7, 8):
                    bad_lines.append(f"{f.name}:{i} {len(p)} cot")
                if p[0] == "0":
                    n_line += 1
            if n_line:
                fire += 1
                fire_lines += n_line

        print(f"{split:<7}{len(imgs):>7}{len(lbls):>7}{fire:>8}"
              f"{len(lbls) - fire:>7}{len(missing):>7}{len(extra):>6}"
              f"{fire_lines:>7}")

        if missing:
            fail(f"[{split}] {len(missing)} anh khong co nhan, vd: {missing[:3]}\n"
                 f"  -> Nhan va anh KHONG cung bo. Kiem tra lai nguon nhan.")
        if extra:
            print(f"  [warn] [{split}] {len(extra)} nhan thua (khong co anh), vd: {extra[:3]}")
        if bad_lines:
            fail(f"[{split}] {len(bad_lines)} dong nhan sai dinh dang, vd: {bad_lines[:3]}")
        if fire == 0:
            fail(f"[{split}] 0 dong nhan lua — model se hoc toan nen. Dung lai!")

        stats[split] = {"images": len(imgs), "labels": len(lbls),
                        "fire_images": fire, "fire_lines": fire_lines,
                        "background": len(lbls) - fire}

    if stats.get("train", {}).get("fire_images", 0) == 0:
        fail("Tap train khong co mau duong nao.")

    total_fire = sum(s["fire_images"] for s in stats.values())
    total_lines = sum(s["fire_lines"] for s in stats.values())
    print(f"\n  Tong: {total_fire} anh co lua / {sum(s['images'] for s in stats.values())} anh"
          f" | {total_lines} dong nhan ({total_lines/max(total_fire,1):.2f} box/anh)")

    return stats


# ==============================================================================
# 7. DATA YAML
# ==============================================================================
def write_data_yaml(work_root: Path, out_path: Path) -> Path:
    import yaml

    cfg = {
        "path": str(work_root).replace("\\", "/"),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "kpt_shape": [1, 3],   # khop 8 cot: cls cx cy w h kx ky vis
        "flip_idx": [0],       # [0] moi bat duoc fliplr; [] se am tham tat lat ngang
        "names": {0: "fire"},
    }
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
    print(f"  YAML: {out_path}")
    return out_path


# ==============================================================================
# 8. MODEL
# ==============================================================================
def resolve_asset(path_str: str) -> Path | None:
    """Tim file trong repo, roi den /kaggle/input (Kaggle khong co repo)."""
    p = Path(path_str).expanduser()
    if p.is_file():
        return p
    name = p.name
    for cand in (REPO_ROOT / name, REPO_ROOT / "models" / "FireBase_YOLO26" / name):
        if cand.is_file():
            return cand
    if REPO_ROOT.is_dir():
        for cand in REPO_ROOT.rglob(name):
            if cand.is_file():
                return cand
    if is_kaggle():
        for cand in Path("/kaggle/input").rglob(name):
            return cand
    return None


def build_model(arch: str, base: str, strict: bool = False):
    import ultralytics.nn.modules as modules
    import ultralytics.nn.modules.head as head
    if not hasattr(head, "Pose26") and hasattr(head, "Pose"):
        head.Pose26 = head.Pose
    if not hasattr(modules, "Pose26") and hasattr(head, "Pose"):
        modules.Pose26 = head.Pose

    from ultralytics import YOLO

    arch_path = resolve_asset(arch)
    base_path = resolve_asset(base)

    if base_path is None:
        # khong co file -> de ultralytics tu tai theo ten model
        base_path = Path(Path(base).name)

    if arch_path is not None and arch_path.is_file():
        print(f"  Kien truc : {arch_path}")
        print(f"  Pretrained: {base_path}")
        try:
            return YOLO(str(arch_path)).load(str(base_path))
        except Exception as e:
            msg = (
                f"Khong dung duoc kien truc '{arch_path.name}': {type(e).__name__}: {e}\n"
                "  Nguyen nhan thuong gap: ban ultralytics qua cu, thieu module Pose26.\n"
                "  Thu:  !pip install -U ultralytics   roi chay lai.\n"
                "  Hoac chay voi --strict-arch de dung han thay vi am tham mat dau P2."
            )
            if strict:
                fail(msg)
            print("  [warn] " + msg.replace("\n  ", "\n  [warn] "))
            print("  [warn] -> fallback ve model goc, DAU POSE SE BI KHOI TAO LAI")

    print(f"  Model goc : {base_path}")
    return YOLO(str(base_path))


# ==============================================================================
# 9. DANH GIA TREN BO 100 ANH GOLD-STANDARD
# ==============================================================================
def _guard_keypoint(img_path, box, kpt):
    """Goi tools/fire_guard.py — MOT nguon su that, khong chep logic o day."""
    import sys

    for cand in (REPO_ROOT / "tools", REPO_ROOT):
        if (cand / "fire_guard.py").is_file() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
    try:
        from fire_guard import guard_keypoint
    except Exception as e:
        print(f"  [warn] khong nap duoc tools/fire_guard.py ({e}) -> bo qua guard")
        return True, (float(kpt[0]), float(kpt[1])), "no_guard", 1.0

    from PIL import Image

    res = guard_keypoint(Image.open(img_path), box, (float(kpt[0]), float(kpt[1])))
    return res.ok, res.kpt, res.action, float(res.confidence)


def build_all_test_recs(dataset_root: Path) -> list[dict]:
    """Danh gia tren TOAN BO nhan test (gom nhan may gan) — chi de so sanh tuong doi."""
    recs = []
    for f in sorted((dataset_root / "test" / "labels").glob("*.txt")):
        lines = [l.split() for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not lines:
            continue
        b = max(lines, key=lambda l: float(l[3]) * float(l[4]))
        recs.append({"filename": f.stem + ".jpg",
                     "fire_base_norm": [float(b[5]), float(b[6])]})
    return recs


def eval_gold(weights: Path, dataset_root: Path, gold_json: Path | None,
              out_json: Path, guard: bool = False,
              box_select: str = "area", eval_all: bool = False,
              limit: int = 0, guard_mode: str = "filter") -> dict | None:
    import numpy as np
    from PIL import Image
    from ultralytics import YOLO

    if gold_json is None or not gold_json.is_file():
        print("  Khong co gold_standard_test_100.json -> bo qua benchmark.")
        return None

    data = json.loads(gold_json.read_text(encoding="utf-8"))
    if eval_all:
        recs = build_all_test_recs(dataset_root)
        print(f"  [eval-all] {len(recs)} anh test (nhan may gan — CHI so sanh tuong doi)")
    else:
        recs = data.get("records", data) if isinstance(data, dict) else data
    model = YOLO(str(weights))

    if limit:
        recs = recs[:limit]
        print(f"  [limit] chi danh gia {len(recs)} anh dau (chay thu)")

    errs, rows, skipped, guarded_out = [], [], 0, 0
    for r in recs:
        fname = r.get("filename") or Path(r.get("image_path", "")).name
        img = dataset_root / "test" / "images" / fname
        if not img.is_file():
            skipped += 1
            continue

        if fname in GOLD_EXCLUDE:
            skipped += 1
            continue

        gt = r.get("fire_base_norm")
        if not gt:
            skipped += 1
            continue

        W, H = r.get("width"), r.get("height")
        if not W or not H:
            with Image.open(img) as im:
                W, H = im.size
        gt_px = np.array([gt[0] * W, gt[1] * H], dtype=float)

        # QUAN TRONG: phai eval dung imgsz luc train, neu khong se danh gia thap model
        try:
            pred_imgsz = int(model.args.get("imgsz", HP["imgsz"]))
        except Exception:
            pred_imgsz = int(HP["imgsz"])
        pred = model.predict(source=str(img), conf=0.15, imgsz=pred_imgsz,
                             verbose=False)[0]
        if pred.boxes is None or len(pred.boxes) == 0:
            skipped += 1
            continue

        boxes = pred.boxes.xyxy.cpu().numpy()
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        if box_select == "conf":
            i = int(np.argmax(pred.boxes.conf.cpu().numpy()))
        else:
            i = int(np.argmax(areas))

        if pred.keypoints is not None and len(pred.keypoints.xy[i]) > 0:
            pred_px = pred.keypoints.xy[i][0].cpu().numpy().astype(float)
        else:
            b = boxes[i]
            pred_px = np.array([(b[0] + b[2]) / 2.0, b[3]], dtype=float)

        g_action, g_conf = "", 1.0
        if guard:
            ok, pred_px, g_action, g_conf = _guard_keypoint(img, boxes[i], pred_px)
            if not ok:
                guarded_out += 1
                if guard_mode == "filter":
                    skipped += 1
                    continue
                # flag mode: KHONG loai, chi danh dau rui ro
            pred_px = np.asarray(pred_px, dtype=float)

        errs.append(float(np.linalg.norm(pred_px - gt_px)))
        # luu TAT CA box de sau nay so cach chon (area vs conf) ma khong can chay lai
        kp_all = None
        if pred.keypoints is not None and len(pred.keypoints.xy) == len(boxes):
            # shape (N, K, 2) -> lay keypoint dau tien cua moi instance
            kp_all = [[float(pt[0]), float(pt[1])]
                      for pt in pred.keypoints.xy.cpu().numpy()[:, 0, :]]
        confs = pred.boxes.conf.cpu().numpy()

        rows.append({"image": fname, "error_px": errs[-1],
                     "gt_px": gt_px.tolist(), "pred_px": pred_px.tolist(),
                     "box_wh": [float((boxes[i][2] - boxes[i][0]) / W),
                                float((boxes[i][3] - boxes[i][1]) / H)],
                     "diag_px": float((W ** 2 + H ** 2) ** 0.5),
                     "guard_action": g_action, "guard_conf": g_conf,
                     "risk": bool(g_action in ("ok_low_conf", "ok_ir", "reject")),
                     "all_boxes": [{"area": float(aa), "conf": float(cc),
                                    "kpt": (kp_all[j] if kp_all and j < len(kp_all) else None)}
                                   for j, (aa, cc) in enumerate(zip(areas, confs))]})

    if not errs:
        print(f"  Khong co anh nao danh gia duoc (skip {skipped}).")
        return None

    a = np.array(errs)

    # --- nhom 5 (lua qua lon) + nhom 6 (lech vua): cham theo nguong thay vi MAE ---
    cap_px, band_hi, tol_frac = 25.0, 80.0, 0.05
    n_g5 = n_g6 = 0
    adjusted = a.copy()
    try:
        import sys as _sys
        for _td in (REPO_ROOT / "tools", REPO_ROOT):
            if (_td / "fire_guard.py").is_file() and str(_td) not in _sys.path:
                _sys.path.insert(0, str(_td))
        from PIL import Image as _PILImage
        from fire_guard import _patch as _fp, fire_mask as _fm, is_grayscale as _isgray

        cache = {}
        for i, r in enumerate(rows):
            e = float(r["error_px"])
            bw, bh = r.get("box_wh") or (0.0, 0.0)

            # nhom 5: box phu >80% mot chieu hoac >40% dien tich
            if max(bw, bh) > 0.8 or bw * bh > 0.4:
                adjusted[i] = min(e, tol_frac * float(r.get("diag_px", 1000.0)))
                n_g5 += 1
                continue

            # nhom 6: lech 25-80px nhung ca 2 diem deu tren lua
            if not (cap_px < e <= band_hi):
                continue
            nm = r["image"]
            if nm not in cache:
                arr = np.asarray(
                    _PILImage.open(dataset_root / "test" / "images" / nm).convert("RGB"))
                cache[nm] = None if _isgray(arr) else _fm(arr)
            m = cache[nm]
            if m is None:
                continue
            ok_p = _fp(m, float(r["pred_px"][0]), float(r["pred_px"][1]), half=10) >= 0.05
            ok_g = _fp(m, float(r["gt_px"][0]), float(r["gt_px"][1]), half=10) >= 0.05
            if ok_p and ok_g:
                adjusted[i] = cap_px
                n_g6 += 1
    except Exception as e:
        print(f"  [warn] khong cham duoc nhom 5/6 ({e}) -> dung MAE thuong")

    res = {
        "evaluated": len(a), "skipped": skipped,
        "mae_px": float(a.mean()), "median_px": float(np.median(a)),
        "pck5": float((a <= 5).mean() * 100),
        "pck10": float((a <= 10).mean() * 100),
        "pck25": float((a <= 25).mean() * 100),
        "pck50": float((a <= 50).mean() * 100),
        "recall_pct": float(len(a) / max(len(recs), 1) * 100),
        "risk_flagged": int(sum(1 for r in rows if r.get("risk"))),
        "clean_n": int(sum(1 for r in rows if not r.get("risk"))),
        "clean_mae": float(np.mean([r["error_px"] for r in rows if not r.get("risk")]))
        if any(not r.get("risk") for r in rows) else None,
        "clean_pck25": float(np.mean([r["error_px"] <= 25 for r in rows if not r.get("risk")]) * 100)
        if any(not r.get("risk") for r in rows) else None,
        "mae_adjusted": float(adjusted.mean()),
        "n_group5": n_g5,
        "n_group6": n_g6,
        "per_image": rows,
    }
    res["guarded_out"] = guarded_out
    out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n  {'So anh danh gia':<22}: {res['evaluated']}  (skip {skipped})")
    print(f"  {'MAE':<22}: {res['mae_px']:.2f} px")
    print(f"  {'Median':<22}: {res['median_px']:.2f} px")
    print(f"  {'PCK@5':<22}: {res['pck5']:.1f}%")
    print(f"  {'PCK@10':<22}: {res['pck10']:.1f}%")
    print(f"  {'PCK@25':<22}: {res['pck25']:.1f}%")
    print(f"  {'PCK@50':<22}: {res['pck50']:.1f}%")
    print(f"  {'Recall (full)':<22}: {res['recall_pct']:.1f}%  ({res['evaluated']}/{len(recs)})")
    print(f"  {'Risk flag (guard)':<22}: {res['risk_flagged']} anh "
          f"-> con {res['clean_n']} anh sach")
    if res["clean_mae"] is not None:
        print(f"  {'Clean MAE / PCK@25':<22}: {res['clean_mae']:.2f} px / {res['clean_pck25']:.1f}%")
    print(f"  {'MAE (chuan 5+6)':<22}: {res['mae_adjusted']:.2f} px "
          f"(nhom5={res['n_group5']}, nhom6={res['n_group6']}, loai={len(GOLD_EXCLUDE)})")
    return res


# ==============================================================================
# 10. DONG GOI
# ==============================================================================
def package(run_dir: Path, out_zip: Path, manifest: dict) -> Path:
    best = run_dir / "weights" / "best.pt"
    if not best.is_file():
        # chi lay best.pt cua chinh run nay, khong quet lung tung
        fail(f"Khong co {best} — huan luyen that bai, khong dong goi.")

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(best, arcname="best.pt")
        for extra in ("weights/last.pt", "results.csv", "args.yaml"):
            p = run_dir / extra
            if p.is_file():
                zf.write(p, arcname=Path(extra).name)
        for extra in ("gold_standard_benchmark.json", "val_metrics.json", "data.yaml"):
            p = run_dir / extra
            if p.is_file():
                zf.write(p, arcname=p.name)
        zf.writestr("manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))

    print(f"  Da dong goi: {out_zip} ({out_zip.stat().st_size / 1024 / 1024:.2f} MB)")
    return out_zip


# ==============================================================================
# 11. MAIN
# ==============================================================================
def parse_device(s: str):
    if s == "auto":
        try:
            import torch
            return 0 if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"
    if s == "cpu":
        return "cpu"
    if "," in s:
        return [int(x) for x in s.split(",")]
    return int(s) if s.isdigit() else s


def main() -> None:
    ap = argparse.ArgumentParser(description="FlameFoot YOLO-Pose training (primary-box labels)")
    ap.add_argument("--dataset", default=None, help="dataset root (train/images + val/images)")
    ap.add_argument("--labels", default=None, help="zip hoac json nhan (mac dinh: tu tim ban moi nhat)")
    ap.add_argument("--label-mode", choices=["auto", "existing"], default="auto")
    ap.add_argument("--arch", default=str(ARCH_YAML), help="yaml kien truc (mac dinh FireBase-YOLO26n)")
    ap.add_argument("--base", default=str(PRETRAINED), help="pretrained weights")
    ap.add_argument("--epochs", type=int, default=HP["epochs"])
    ap.add_argument("--imgsz", type=int, default=HP["imgsz"])
    ap.add_argument("--batch", type=int, default=HP["batch"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--optimizer", default=None,
                    help="AdamW (mac dinh) | SGD | auto. 'auto' se BO QUA --lr0")
    ap.add_argument("--lr0", type=float, default=None, help="learning rate ban dau (mac dinh 0.002)")
    ap.add_argument("--name", default=None, help="ten run (mac dinh co timestamp)")
    ap.add_argument("--eval-limit", type=int, default=0,
                    help="chi danh gia N anh dau — dung de chay thu nhanh")
    ap.add_argument("--eval-all", action="store_true",
                    help="danh gia tren TOAN BO nhan test (may gan) — chi so sanh tuong doi")
    ap.add_argument("--box-select", choices=("area", "conf"), default="area",
                    help="chon box nao khi model tra nhieu box (mac dinh: dien tich lon nhat)")
    ap.add_argument("--guard-mode", choices=("off", "flag", "filter"), default="filter",
                    help="off=khong guard | flag=giu het, chi danh dau rui ro | filter=loai (trien khai)")
    ap.add_argument("--fire-guard", action="store_true",
                    help="chan du doan roi vao nguon sang/nen khi benchmark")
    ap.add_argument("--extra-neg", default=None,
                    help="thu muc chua crop vat gay nham (images/ + labels/ rong) de them vao train")
    ap.add_argument("--neg-repeat", type=int, default=0,
                    help="nhan ban hard-negative (anh nen co nguon sang) N lan trong train")
    ap.add_argument("--eval-only", default=None, metavar="WEIGHTS",
                    help="chi danh gia 1 checkpoint tren gold-100, khong train")
    ap.add_argument("--strict-arch", action="store_true",
                    help="loi neu khong dung duoc kien truc (khong fallback model goc)")
    ap.add_argument("--dry-run", action="store_true", help="chi chuan bi + kiem tra du lieu, khong train")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--out", default=None, help="thu muc output (mac dinh runs/)")
    args = ap.parse_args()

    t_start = time.time()

    # --- output dirs -----------------------------------------------------
    if args.out:
        out_root = Path(args.out).expanduser().resolve()
    elif is_kaggle():
        out_root = Path("/kaggle/working/runs")
    else:
        out_root = REPO_ROOT / "runs"
    out_root.mkdir(parents=True, exist_ok=True)

    run_name = args.name or f"flame_foot_primary_{time.strftime('%Y%m%d_%H%M')}"
    run_dir = out_root / run_name

    # --- 1. dataset ------------------------------------------------------
    section("1. TIM DATASET (chi doc, KHONG sua)")
    dataset_root = find_dataset_root(args.dataset)
    print(f"  Dataset root: {dataset_root}")
    for split in ("train", "val", "test"):
        d = dataset_root / split / "images"
        if d.is_dir():
            print(f"    {split:<6}: {sum(1 for _ in d.iterdir())} file")

    # --- 2. nhan ---------------------------------------------------------
    section("2. NGUON NHAN MOI NHAT")
    label_src = find_label_source(args.labels, args.label_mode)
    # Tren Kaggle: de work dir o /tmp, KHONG de trong /kaggle/working
    # (moi file trong working deu bi tinh la output -> download bi cat cut)
    work_root = Path("/tmp/_work_dataset") if is_kaggle() else out_root / "_work_dataset"
    reset_dir(work_root)   # phai xoa TRUOC khi ghi nhan

    if label_src is None:
        print("  [!] Khong tim thay zip/json nhan -> dung nhan co san trong dataset")
        print("      (CANH BAO: ban trong dataset la multi-box, khong phai primary-box)")
        label_info = labels_from_existing(dataset_root, work_root)
    elif label_src.is_dir():
        print(f"  Thu muc nhan: {label_src}")
        label_info = labels_from_dir(label_src, work_root)
    elif label_src.suffix.lower() == ".zip":
        print(f"  Zip nhan : {label_src}")
        label_info = labels_from_zip(label_src, work_root)
    else:
        print(f"  JSON nhan: {label_src}")
        label_info = labels_from_json(label_src, work_root)

    print(f"  -> {label_info['files']} file nhan, {label_info['fire_images']} anh co lua")
    if label_info.get("fixed"):
        print(f"  [!] da chuan hoa {label_info['fixed']} dong ve 8 cot (them/cat visibility)")
    if label_info.get("dropped"):
        print(f"  [!] da LOAI {label_info['dropped']} dong khong the chuan hoa (<7 cot)")
    print(f"  -> theo split: {label_info['per_split']}")

    # --- 3. work dataset -------------------------------------------------
    prepare_work_dataset(dataset_root, work_root, label_info)

    # --- 3a2. extra negatives (crop tham do / den tran) ----------------------
    if args.extra_neg:
        src_dir = Path(args.extra_neg)
        if not src_dir.is_absolute():
            src_dir = REPO_ROOT / src_dir
        n_extra = 0
        if (src_dir / "images").is_dir():
            for f in sorted((src_dir / "images").glob("*.jpg")):
                shutil.copy2(f, work_root / "train" / "images" / f.name)
                (work_root / "train" / "labels" / f"{f.stem}.txt").write_text("", encoding="utf-8")
                n_extra += 1
        print(f"  [extra-neg] them {n_extra} anh nen tu {src_dir}")

    # --- 3b. hard negatives -------------------------------------------------
    if args.neg_repeat > 0:
        neg_path = REPO_ROOT / "output" / "hard_negatives.json"
        if not neg_path.is_file():
            neg_path = REPO_ROOT / "hard_negatives.json"
        n_neg = add_hard_negatives(work_root, args.neg_repeat, neg_path)
        print(f"  [neg] nhan ban {n_neg} anh nen co nguon sang x{args.neg_repeat}")
        if n_neg == 0:
            print(f"  [!] --neg-repeat {args.neg_repeat} nhung khong tim thay danh sach"
                  f" ({neg_path}) -> BO QUA hard-negative")

    # --- 4. verify -------------------------------------------------------
    stats = verify_dataset(work_root)

    # --- 5. yaml ---------------------------------------------------------
    section("5. DATA YAML")
    data_yaml = out_root / "flame_foot_primary.yaml"
    write_data_yaml(work_root, data_yaml)

    gold = Path(label_info["gold_json"]) if label_info.get("gold_json") else None
    if gold is None:
        for p in [dataset_root / GOLD_JSON_NAME, REPO_ROOT / GOLD_JSON_NAME,
                  *list((REPO_ROOT / "datasets").rglob(GOLD_JSON_NAME))]:
            if p.is_file():
                gold = p
                break

    if args.eval_only:
        ensure_packages()
        section("EVAL-ONLY: danh gia checkpoint co san")
        w = resolve_asset(args.eval_only)
        if w is None:
            fail(f"Khong thay weights: {args.eval_only} "
                 f"(da tim trong repo, models/FireBase_YOLO26, va /kaggle/input)")
        print(f"  weights: {w}")
        eval_gold(w, dataset_root, gold, out_root / f"benchmark_{w.stem}.json",
                  guard=args.fire_guard, box_select=args.box_select,
                  eval_all=args.eval_all, limit=args.eval_limit,
                  guard_mode=args.guard_mode)
        return

    if args.dry_run:
        section("DRY-RUN: du lieu OK, khong train")
        print(f"  dataset_root : {dataset_root}")
        print(f"  nhan         : {label_info['source']}")
        print(f"  work dataset : {work_root}")
        print(f"  data yaml    : {data_yaml}")
        print(f"  gold 100     : {gold}")
        print(f"  run dir      : {run_dir}")
        print("\n  Chay lai bo --dry-run de train that.")
        return

    # --- 6. train --------------------------------------------------------
    ensure_packages()
    import torch

    section("6. HUAN LUYEN")
    device = parse_device(args.device)
    if device != "cpu" and not torch.cuda.is_available():
        print("  [!] Khong co CUDA -> chay CPU (rat cham)")
        device = "cpu"
    workers = args.workers if args.workers is not None else (4 if device != "cpu" else 0)

    print(f"  device={device}  workers={workers}  epochs={args.epochs}  "
          f"imgsz={args.imgsz}  batch={args.batch}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)} x{torch.cuda.device_count()}")

    model = build_model(args.arch, args.base, strict=args.strict_arch)
    hp = {k: v for k, v in HP.items() if k not in ("epochs", "imgsz", "batch")}
    if args.optimizer:
        hp["optimizer"] = args.optimizer
    if args.lr0 is not None:
        hp["lr0"] = args.lr0
    if hp.get("optimizer") == "auto":
        print("  [!] optimizer='auto' -> Ultralytics se BO QUA lr0/lrf, tu fit LR")
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=workers,
        project=str(out_root),
        name=run_name,
        exist_ok=True,
        save=True,
        plots=True,
        verbose=True,
        **hp,
    )

    best = run_dir / "weights" / "best.pt"
    if not best.is_file():
        fail(f"Khong tim thay {best}")

    # --- 7. val + benchmark ---------------------------------------------
    val_metrics = None
    if not args.no_eval:
        section("7. VALIDATION (split=test)")
        try:
            m = model.val(data=str(data_yaml), split="test", verbose=False)
            val_metrics = {k: float(v) for k, v in getattr(m, "results_dict", {}).items()}
            for k, v in val_metrics.items():
                print(f"  {k:<28}: {v:.4f}")
            (run_dir / "val_metrics.json").write_text(
                json.dumps(val_metrics, indent=2), encoding="utf-8")
        except Exception as e:
            print(f"  [warn] val() loi: {type(e).__name__}: {e}")

        section("8. BENCHMARK 100 ANH GOLD-STANDARD")
        eval_gold(best, dataset_root, gold, run_dir / "gold_standard_benchmark.json",
                  guard=args.fire_guard, box_select=args.box_select,
                  eval_all=args.eval_all, limit=args.eval_limit,
                  guard_mode=args.guard_mode)

    # --- 8. package ------------------------------------------------------
    section("9. DONG GOI")
    manifest = {
        "run_name": run_name,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_root": str(dataset_root),
        "labels": label_info,
        "stats": stats,
        "arch": str(args.arch),
        "base": str(args.base),
        "hyperparameters": {**hp, "epochs": args.epochs,
                            "imgsz": args.imgsz, "batch": args.batch},
        "val_metrics": val_metrics,
        "duration_min": round((time.time() - t_start) / 60, 1),
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    out_zip = package(run_dir, out_root / f"{run_name}_weights.zip", manifest)

    section("HOAN TAT")
    print(f"  best.pt : {best}")
    print(f"  zip     : {out_zip}")
    print(f"  thoi gian: {manifest['duration_min']} phut")
    print("\n  Copy best.pt vao: models/FireBase_YOLO26/best.pt (sau khi da backup ban cu)")


if __name__ == "__main__":
    main()

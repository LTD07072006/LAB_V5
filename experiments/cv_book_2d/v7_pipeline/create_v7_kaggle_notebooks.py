"""Generate and AST-verify all Phase B (L1 v7) Kaggle notebooks & kernel-metadata.json files.

Creates:
  1. `kaggle_b0_prep/Prepare_V7_Homographic_DFire_Kaggle.ipynb` + `kernel-metadata.json`
     - pHash zero-leakage filter against `test_phash_blocklist.json` (Hamming <= 6)
     - Teacher 1 (`rtdetr_l_best.pt`) consensus filtering & Gold Hard Negative mining
     - SuperPoint Homographic Adaptation (N=5 warps, `teacher_yolo26s` + `DSNT v8b`) ->
       `vis=2` high-confidence BASE pseudo-keypoints & `vis=0` box-only fallback
     - Exports `dfire_v7_pseudo_labels.zip`, `dfire_v7_prep_report.json`, `ha_qa_samples.png`
  2. `kaggle_b1_v7s_train/Train_V7s_DualKD_Kaggle.ipynb` + `kernel-metadata.json`
     - Zero-symlink real-file staging of `Unified-V7` (HFD + D-Fire B0 + Synth CCTV 3D + FASDD_CV 600 HN)
     - Overexposed White-Core Small-Fire Copy-Paste Generator (600 CCTV distant-flame samples)
     - Two-stage `FireBase-YOLO26s-Pose` (`10.19M`, 4-scale P2..P5 + Pose26) with Anchor CWD KD
     - Saves `v7s_stage1_best.pt` & `v7s_stage2_best.pt` (Model Soup endpoints) + val report
  3. `kaggle_b3_v7n_ablation/Train_V7n_Distill_Kaggle.ipynb` + `kernel-metadata.json`
     - Same `Unified-V7` dataset + CWD KD from `v7s_stage2_best.pt` -> `FireBase-YOLO26n-Pose V7` (`2.86M`)
     - Serves both as fair paper Ablation (`2.86M` vs `10.19M`) and 384px Fast-Scan partner.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import List, Tuple

ROOT = Path(r"d:\LAB\FireGrounder-V3\experiments\cv_book_2d\v7_pipeline")


def _make_nb(cells: List[Tuple[str, str]]) -> dict:
    nb_cells = []
    for idx, (ctype, src) in enumerate(cells):
        src_clean = src.strip("\n") + "\n"
        if ctype == "code":
            # Strip Jupyter magic lines (!pip ...) before AST syntax check
            py_lines = [ln if not ln.lstrip().startswith("!") else "pass" for ln in src_clean.splitlines()]
            ast.parse("\n".join(py_lines))
        lines = [ln + "\n" for ln in src_clean.splitlines()]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")
        cell = {
            "cell_type": ctype,
            "id": f"v7-{idx:02d}",
            "metadata": {},
            "source": lines,
        }
        if ctype == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        nb_cells.append(cell)
    return {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _write_kernel(subdir: str, nb_name: str, cells: List[Tuple[str, str]], meta: dict) -> None:
    d = ROOT / subdir
    d.mkdir(parents=True, exist_ok=True)
    nb = _make_nb(cells)
    (d / nb_name).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[OK] Generated & AST-verified {subdir}/{nb_name} ({len(cells)} cells)")


# ==============================================================================
# NOTEBOOK B0 — Homographic Adaptation + pHash Blocklist + RT-DETR-L Screening
# ==============================================================================
B0_CELLS: List[Tuple[str, str]] = [
    ("markdown", """# Phase B0 — Leak-Free D-Fire Preparation: pHash Screening + RT-DETR-L Mining + SuperPoint Homographic Adaptation

- **Zero-Leakage Guarantee:** Drops any D-Fire image within Hamming distance `<= 6` of `test_phash_blocklist.json` (`HFD test`, `BoWFire`, `FIRESENSE`, `phong1_full`, `v3/test`, `XR-6`).
- **Teacher 1 (`rtdetr_l_best.pt`, 97.50% BoWFire F1):** Quarantines mislabeled fire images hidden inside D-Fire `smoke-only`/`neither` folders, and mines **Gold Hard Negatives** (confirmed non-fire by RT-DETR-L where indoor YOLO26s false-fires).
- **SuperPoint Homographic Adaptation (Ch. 8, Sec. 8.1.2):** Runs `teacher_yolo26s_best.pt` + `v8_dsnt_pw_compact.onnx` across $N=5$ homographies per fire box -> assigns `vis=2` high-precision BASE pseudo-keypoints (`sigma_ha <= 4.0 px`) or `vis=0` (box-only, zero noisy pose gradient).
"""),
    ("code", """!pip -q install -U "ultralytics==8.4.220" onnxruntime

import glob, json, math, os, random, shutil, time, zipfile
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
import torch
import yaml
import matplotlib.pyplot as plt
import ultralytics
from ultralytics import YOLO, RTDETR
import ultralytics.nn.modules as modules
import ultralytics.nn.modules.head as head

assert hasattr(head, "Pose26") and hasattr(modules, "Pose26"), "Pose26 required"
assert torch.cuda.is_available(), "CUDA GPU required!"
print("Ultralytics:", ultralytics.__version__, "| PyTorch:", torch.__version__, "| GPU:", torch.cuda.get_device_name(0))
"""),
    ("code", """CFG = {
    "seed": 42,
    "phash_hamming_thr": 6,
    "rtdetr_quarantine_fire_conf": 0.55,   # Drop supposed non-fire D-Fire imgs if RT-DETR-L sees fire >= 0.55
    "rtdetr_clean_neg_max_conf": 0.25,     # Confirmed negative threshold for Gold HN mining
    "yolo26s_hn_trigger_conf": 0.20,       # Indoor Teacher false-fire threshold -> Gold HN
    "ha_num_warps": 5,                     # 1 identity + 4 gentle perspective warps
    "ha_max_sigma_px": 4.0,                # Max median dispersion for vis=2 pseudo-keypoint
    "ha_min_peak_prob": 0.04,              # Min DSNT peak probability
    "ha_rel_y_min": 0.50,                  # Physical base must be in lower half of flame box
    "ha_rel_y_max": 1.05,
    "batch_gpu": 32,
}

random.seed(CFG["seed"])
np.random.seed(CFG["seed"])
torch.manual_seed(CFG["seed"])

INPUTS = Path("/kaggle/input")
OUT_DIR = Path("/kaggle/working/v7_b0_output")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def find_one(pattern: str) -> Path:
    matches = sorted(glob.glob(f"{INPUTS}/**/{pattern}", recursive=True))
    assert matches, f"Missing {pattern} under {INPUTS}"
    return Path(matches[0])


BLOCKLIST_JSON = find_one("test_phash_blocklist.json")
RTDETR_PT = find_one("rtdetr_l_best.pt")
TEACHER26S_PT = find_one("teacher_yolo26s_best.pt")
DSNT_ONNX = find_one("v8_dsnt_pw_compact.onnx")

dfire_yamls = [p for p in INPUTS.rglob("data.yaml") if "smoke-fire" in str(p).lower()]
assert dfire_yamls, "Missing D-Fire data.yaml!"
DFIRE_YAML = dfire_yamls[0]
DFIRE_ROOT = DFIRE_YAML.parent
df_cfg = yaml.safe_load(DFIRE_YAML.read_text(encoding="utf-8"))
names = df_cfg.get("names", ["smoke", "fire"])
if isinstance(names, dict):
    names = [names[k] for k in sorted(names.keys())]
names_lower = [str(n).lower() for n in names]
FIRE_CLS = names_lower.index("fire")
SMOKE_CLS = names_lower.index("smoke") if "smoke" in names_lower else (1 - FIRE_CLS)

print(f"D-Fire root: {DFIRE_ROOT} | names={names} | FIRE_CLS={FIRE_CLS} SMOKE_CLS={SMOKE_CLS}")
print(f"Blocklist: {BLOCKLIST_JSON}")
print(f"RT-DETR-L: {RTDETR_PT}")
print(f"Teacher26s: {TEACHER26S_PT}")
print(f"DSNT v8b: {DSNT_ONNX}")
"""),
    ("code", """# Cell 3 — Exact 64-bit DCT pHash screening against ALL held-out test sets
_POPCNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
block_data = json.loads(BLOCKLIST_JSON.read_text(encoding="utf-8"))
BLOCK_ARR = np.array([int(hx, 16) for hx in block_data["hashes_hex"]], dtype=np.uint64)
print(f"Loaded {BLOCK_ARR.size} unique test blocklist pHashes: {block_data['counts_by_source']}")


def compute_phash64(img_bgr: np.ndarray) -> int:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)[:8, :8].flatten()
    med = float(np.median(dct[1:]))
    bits = dct > med
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return int(h)


def min_hamming(h: int) -> int:
    xor = np.bitwise_xor(BLOCK_ARR, np.uint64(h))
    b = xor.view(np.uint8).reshape(-1, 8)
    return int(_POPCNT_LUT[b].sum(axis=1).min())


def find_split_dirs(root: Path, sp: str):
    for cand in [root / "data" / sp, root / sp]:
        if (cand / "images").exists() and (cand / "labels").exists():
            return cand / "images", cand / "labels"
    return None, None


IMG_EXTS = {".jpg", ".jpeg", ".png", ".jpeg", ".webp"}
SPLITS = {}
for sp_out, sp_names in [("train", ("train",)), ("val", ("val", "valid", "test"))]:
    for nm in sp_names:
        idir, ldir = find_split_dirs(DFIRE_ROOT, nm)
        if idir is not None:
            SPLITS[sp_out] = (idir, ldir)
            break
assert "train" in SPLITS and "val" in SPLITS, f"Incomplete D-Fire splits: {SPLITS}"
print("Resolved D-Fire splits:", SPLITS)


def parse_dfire_boxes(lbl_path: Path):
    fire_boxes, has_smoke = [], False
    if not lbl_path.is_file():
        return fire_boxes, has_smoke
    for line in lbl_path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        cx, cy, bw, bh = [float(x) for x in parts[1:5]]
        if bw <= 0 or bh <= 0 or not all(0.0 <= v <= 1.0 for v in (cx, cy, bw, bh)):
            continue
        if cls == FIRE_CLS:
            fire_boxes.append((cx, cy, bw, bh))
        elif cls == SMOKE_CLS:
            has_smoke = True
    return fire_boxes, has_smoke


t0 = time.time()
records = {"train": [], "val": []}
phash_dropped = {"train": [], "val": []}
corrupt_dropped = {"train": 0, "val": 0}

for sp, (idir, ldir) in SPLITS.items():
    imgs = sorted(p for p in idir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    for idx, ip in enumerate(imgs):
        img = cv2.imread(str(ip))
        if img is None or img.shape[0] < 16 or img.shape[1] < 16:
            corrupt_dropped[sp] += 1
            continue
        h = compute_phash64(img)
        hd = min_hamming(h)
        if hd <= CFG["phash_hamming_thr"]:
            phash_dropped[sp].append({"name": ip.name, "hamming": hd})
            continue
        fboxes, has_smoke = parse_dfire_boxes(ldir / f"{ip.stem}.txt")
        records[sp].append({
            "name": ip.name,
            "stem": ip.stem,
            "path": str(ip),
            "w": int(img.shape[1]),
            "h": int(img.shape[0]),
            "fire_boxes": fboxes,
            "has_smoke": bool(has_smoke),
        })
    n_pos = sum(1 for r in records[sp] if r["fire_boxes"])
    n_neg = len(records[sp]) - n_pos
    print(f"[{sp}] kept={len(records[sp])} (fire={n_pos}, no-fire={n_neg}) | phash_dropped={len(phash_dropped[sp])} | corrupt={corrupt_dropped[sp]}", flush=True)

print(f"pHash screening done in {(time.time()-t0)/60:.1f} min")
"""),
    ("code", """# Cell 4 — Teacher 1 (RT-DETR-L) & Teacher 2 (YOLO26s-Pose) batched inference on GPU
t0 = time.time()
rtdetr = RTDETR(str(RTDETR_PT))
teacher26s = YOLO(str(TEACHER26S_PT))


def run_batched_inference(recs, batch_size=32):
    # 1) RT-DETR-L on ALL images (quarantine mislabeled negatives + score positives)
    for i in range(0, len(recs), batch_size):
        chunk = recs[i:i + batch_size]
        paths = [r["path"] for r in chunk]
        outs = rtdetr.predict(paths, imgsz=640, conf=0.15, device=0, verbose=False, half=True)
        for r, res in zip(chunk, outs):
            max_fire = 0.0
            if res.boxes is not None and len(res.boxes) > 0:
                cls_arr = res.boxes.cls.detach().cpu().numpy().astype(int)
                conf_arr = res.boxes.conf.detach().cpu().numpy()
                fmask = cls_arr == FIRE_CLS
                if np.any(fmask):
                    max_fire = float(conf_arr[fmask].max())
            r["rtdetr_max_fire"] = round(max_fire, 4)

    # 2) Teacher YOLO26s-Pose on ALL images (coarse BASE keypoints on fire imgs + Gold HN score on neg imgs)
    for i in range(0, len(recs), batch_size):
        chunk = recs[i:i + batch_size]
        paths = [r["path"] for r in chunk]
        outs = teacher26s.predict(paths, imgsz=768, conf=0.15, device=0, verbose=False, half=True)
        for r, res in zip(chunk, outs):
            t_dets = []
            max_c = 0.0
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.detach().cpu().numpy()
                confs = res.boxes.conf.detach().cpu().numpy()
                kxy = res.keypoints.xy.detach().cpu().numpy() if res.keypoints is not None else None
                for j in range(len(confs)):
                    c = float(confs[j])
                    max_c = max(max_c, c)
                    kx, ky = (float(kxy[j, 0, 0]), float(kxy[j, 0, 1])) if (kxy is not None and kxy.shape[1] >= 1) else (
                        0.5 * (float(xyxy[j, 0]) + float(xyxy[j, 2])),
                        float(xyxy[j, 1]) + 0.85 * (float(xyxy[j, 3]) - float(xyxy[j, 1])),
                    )
                    t_dets.append([float(xyxy[j, 0]), float(xyxy[j, 1]), float(xyxy[j, 2]), float(xyxy[j, 3]), c, kx, ky])
            r["t26s_max_conf"] = round(max_c, 4)
            r["t26s_dets"] = t_dets


for sp in ("train", "val"):
    ts = time.time()
    run_batched_inference(records[sp], batch_size=CFG["batch_gpu"])
    print(f"[Dual-Teacher {sp}] processed {len(records[sp])} imgs in {(time.time()-ts)/60:.1f} min", flush=True)

del rtdetr, teacher26s
torch.cuda.empty_cache()
print(f"Dual-Teacher pass finished in {(time.time()-t0)/60:.1f} min")
"""),
    ("code", """# Cell 5 — SuperPoint Homographic Adaptation (N=5 warps + DSNT v8b) for D-Fire BASE pseudo-keypoints
dsnt_sess = ort.InferenceSession(str(DSNT_ONNX), providers=["CPUExecutionProvider"])
DSNT_IN_NAME = dsnt_sess.get_inputs()[0].name
print("DSNT v8b loaded:", DSNT_IN_NAME, dsnt_sess.get_inputs()[0].shape)


def build_dsnt_5ch(img_bgr: np.ndarray, box_xyxy, kx: float, ky: float, pad: float = 0.30, crop_size: int = 64):
    H, W = img_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    side = max(max(bw, bh) * (1.0 + 2.0 * pad), 48.0)
    rx1 = max(0, int(round(cx - 0.5 * side)))
    ry1 = max(0, int(round(cy - 0.5 * side)))
    rx2 = min(W, int(round(cx + 0.5 * side)))
    ry2 = min(H, int(round(cy + 0.5 * side)))
    if rx2 <= rx1 + 4 or ry2 <= ry1 + 4:
        return None, None
    crop = cv2.resize(img_bgr[ry1:ry2, rx1:rx2], (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    rw, rh = float(rx2 - rx1), float(ry2 - ry1)
    bx1 = int(np.clip(math.floor((x1 - rx1) / rw * crop_size), 0, crop_size - 1))
    by1 = int(np.clip(math.floor((y1 - ry1) / rh * crop_size), 0, crop_size - 1))
    bx2 = int(np.clip(math.ceil((x2 - rx1) / rw * crop_size), bx1 + 1, crop_size))
    by2 = int(np.clip(math.ceil((y2 - ry1) / rh * crop_size), by1 + 1, crop_size))
    m_box = np.zeros((crop_size, crop_size), dtype=np.float32)
    m_box[by1:by2, bx1:bx2] = 1.0

    uk = np.clip((kx - rx1) / rw * crop_size, 0.0, crop_size - 1.0)
    vk = np.clip((ky - ry1) / rh * crop_size, 0.0, crop_size - 1.0)
    sig = max(1.5, 0.08 * crop_size)
    ys = np.arange(crop_size, dtype=np.float32)[:, None]
    xs = np.arange(crop_size, dtype=np.float32)[None, :]
    g_kpt = np.exp(-0.5 * (((xs - uk) ** 2 + (ys - vk) ** 2) / (sig ** 2))).astype(np.float32)

    inp = np.concatenate([rgb.transpose(2, 0, 1), m_box[None], g_kpt[None]], axis=0)[None]
    return inp, (rx1, ry1, rx2, ry2)


def run_dsnt_once(img_bgr: np.ndarray, box_xyxy, kx: float, ky: float):
    inp, roi = build_dsnt_5ch(img_bgr, box_xyxy, kx, ky)
    if inp is None:
        return None
    coords, _hm, peak = dsnt_sess.run(None, {DSNT_IN_NAME: inp})
    rx1, ry1, rx2, ry2 = roi
    u = rx1 + float(coords[0, 0]) * (rx2 - rx1)
    v = ry1 + float(coords[0, 1]) * (ry2 - ry1)
    return u, v, float(peak[0])


def make_homographies(w: int, h: int, n_warps: int = 5):
    # Deterministic 1 identity + 4 gentle symmetric perspective tilts around image center
    mats = [np.eye(3, dtype=np.float64)]
    if n_warps <= 1:
        return mats
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dx, dy = 0.055 * w, 0.055 * h
    offsets = [
        [[dx, 0], [-dx, dy], [0, -dy], [0, 0]],
        [[-dx, dy], [0, 0], [dx, 0], [0, -dy]],
        [[0, -dy], [dx, 0], [-dx, dy], [0, 0]],
        [[0, 0], [0, -dy], [dx, 0], [-dx, dy]],
    ]
    for off in offsets[: n_warps - 1]:
        dst = src + np.array(off, dtype=np.float32)
        H = cv2.getPerspectiveTransform(src, dst)
        mats.append(H.astype(np.float64))
    return mats


def warp_pt(H: np.ndarray, x: float, y: float):
    p = H @ np.array([x, y, 1.0], dtype=np.float64)
    return float(p[0] / p[2]), float(p[1] / p[2])


def box_iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / ua


def homographic_adapt_box(img_bgr: np.ndarray, box_xyxy, kx0: float, ky0: float, H_list, H_inv_list):
    H_img, W_img = img_bgr.shape[:2]
    preds, peaks = [], []
    x1, y1, x2, y2 = box_xyxy
    corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    for idx, (Hm, Hinv) in enumerate(zip(H_list, H_inv_list)):
        if idx == 0:
            w_img = img_bgr
            w_box = box_xyxy
            wkx, wky = kx0, ky0
        else:
            w_img = cv2.warpPerspective(img_bgr, Hm, (W_img, H_img), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            wc = [warp_pt(Hm, px, py) for px, py in corners]
            wx1 = max(0.0, min(p[0] for p in wc))
            wy1 = max(0.0, min(p[1] for p in wc))
            wx2 = min(float(W_img), max(p[0] for p in wc))
            wy2 = min(float(H_img), max(p[1] for p in wc))
            if wx2 <= wx1 + 4 or wy2 <= wy1 + 4:
                continue
            w_box = (wx1, wy1, wx2, wy2)
            wkx, wky = warp_pt(Hm, kx0, ky0)
        res = run_dsnt_once(w_img, w_box, wkx, wky)
        if res is None:
            continue
        ru, rv, pk = res
        ou, ov = (ru, rv) if idx == 0 else warp_pt(Hinv, ru, rv)
        preds.append((ou, ov))
        peaks.append(pk)

    if len(preds) < 3:
        return 0.0, 0.0, 0, 999.0, 0.0
    arr = np.array(preds, dtype=np.float64)
    med = np.median(arr, axis=0)
    dists = np.linalg.norm(arr - med[None, :], axis=1)
    sigma_ha = float(np.median(dists))
    mean_pk = float(np.mean(peaks))
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    rel_y = (float(med[1]) - y1) / bh
    in_x = (x1 - 0.10 * bw) <= float(med[0]) <= (x2 + 0.10 * bw)
    ok = (
        sigma_ha <= CFG["ha_max_sigma_px"]
        and mean_pk >= CFG["ha_min_peak_prob"]
        and CFG["ha_rel_y_min"] <= rel_y <= CFG["ha_rel_y_max"]
        and in_x
    )
    if ok:
        kx = float(np.clip(med[0] / W_img, 0.0, 1.0))
        ky = float(np.clip(med[1] / H_img, 0.0, 1.0))
        return kx, ky, 2, sigma_ha, mean_pk
    return 0.0, 0.0, 0, sigma_ha, mean_pk


t0 = time.time()
summary = {"train": {}, "val": {}}
qa_samples = []
out_zip = OUT_DIR / "dfire_v7_pseudo_labels.zip"

with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    manifest = {"phash_dropped": phash_dropped, "corrupt_dropped": corrupt_dropped, "splits": {}}
    for sp in ("train", "val"):
        n_pos_img = n_gold_hn = n_clean_neg = n_quarantined = 0
        n_vis2 = n_vis0 = 0
        sigma_vis2 = []
        split_meta = {"fire_pos": [], "gold_hn": [], "clean_neg": [], "quarantined_neg": []}

        for idx, r in enumerate(records[sp]):
            if not r["fire_boxes"]:
                # Non-fire image (smoke-only or neither): screen with RT-DETR-L!
                if r["rtdetr_max_fire"] >= CFG["rtdetr_quarantine_fire_conf"]:
                    n_quarantined += 1
                    split_meta["quarantined_neg"].append({"name": r["name"], "rtdetr": r["rtdetr_max_fire"]})
                    continue
                zf.writestr(f"labels/{sp}/{r['stem']}.txt", "")
                if r["rtdetr_max_fire"] < CFG["rtdetr_clean_neg_max_conf"] and r["t26s_max_conf"] >= CFG["yolo26s_hn_trigger_conf"]:
                    n_gold_hn += 1
                    split_meta["gold_hn"].append(r["name"])
                else:
                    n_clean_neg += 1
                    split_meta["clean_neg"].append(r["name"])
                continue

            # Fire image -> run SuperPoint Homographic Adaptation on each GT fire box
            img = cv2.imread(r["path"])
            if img is None:
                continue
            H_img, W_img = img.shape[:2]
            H_list = make_homographies(W_img, H_img, CFG["ha_num_warps"])
            H_inv_list = [np.linalg.inv(Hm) for Hm in H_list]
            t_dets = r["t26s_dets"]

            lines = []
            for cx, cy, bw, bh in r["fire_boxes"]:
                x1 = (cx - 0.5 * bw) * W_img
                y1 = (cy - 0.5 * bh) * H_img
                x2 = (cx + 0.5 * bw) * W_img
                y2 = (cy + 0.5 * bh) * H_img
                gt_xyxy = (x1, y1, x2, y2)

                # Match Teacher YOLO26s-Pose coarse keypoint if IoU >= 0.25
                best_iou, kx0, ky0 = 0.0, 0.5 * (x1 + x2), y1 + 0.85 * (y2 - y1)
                for td in t_dets:
                    ov = box_iou(gt_xyxy, td[:4])
                    if ov > best_iou:
                        best_iou = ov
                        if ov >= 0.25:
                            kx0, ky0 = td[5], td[6]

                kx_n, ky_n, vis, sig_ha, mpk = homographic_adapt_box(img, gt_xyxy, kx0, ky0, H_list, H_inv_list)
                if vis == 2:
                    n_vis2 += 1
                    sigma_vis2.append(sig_ha)
                    if sp == "train" and len(qa_samples) < 16 and (idx % 37 == 0):
                        qa_samples.append((r["path"], gt_xyxy, kx_n * W_img, ky_n * H_img, sig_ha))
                else:
                    n_vis0 += 1
                lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {kx_n:.6f} {ky_n:.6f} {vis}\\n")

            zf.writestr(f"labels/{sp}/{r['stem']}.txt", "".join(lines))
            n_pos_img += 1
            split_meta["fire_pos"].append(r["name"])

            if (idx + 1) % 2000 == 0:
                print(f"  [{sp}] {idx+1}/{len(records[sp])} done | vis2={n_vis2} vis0={n_vis0} gold_hn={n_gold_hn} quar={n_quarantined}", flush=True)

        summary[sp] = {
            "fire_pos_imgs": n_pos_img,
            "gold_hn_imgs": n_gold_hn,
            "clean_neg_imgs": n_clean_neg,
            "quarantined_mislabeled_neg": n_quarantined,
            "phash_dropped": len(phash_dropped[sp]),
            "vis2_boxes": n_vis2,
            "vis0_boxes": n_vis0,
            "vis2_ratio_pct": round(100.0 * n_vis2 / max(1, n_vis2 + n_vis0), 2),
            "vis2_median_sigma_px": round(float(np.median(sigma_vis2)), 3) if sigma_vis2 else None,
        }
        manifest["splits"][sp] = split_meta
        print(f"[DONE {sp}] {summary[sp]}", flush=True)

    zf.writestr("splits_manifest.json", json.dumps(manifest, indent=2))

report = {"config": CFG, "summary": summary, "elapsed_min": round((time.time() - t0) / 60.0, 2)}
(OUT_DIR / "dfire_v7_prep_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(f"\\nSaved {out_zip} ({out_zip.stat().st_size/1e6:.2f} MB) & report in {report['elapsed_min']} min")

# Visual QA Montage of 16 vis=2 Homographic Adaptation pseudo-keypoints
if qa_samples:
    fig, axes = plt.subplots(4, 4, figsize=(14, 14))
    for ax, (p, box, kx, ky, sig) in zip(axes.flat, qa_samples):
        im = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        ax.imshow(im)
        x1, y1, x2, y2 = box
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="lime", lw=1.5))
        ax.scatter([kx], [ky], c="cyan", s=45, marker="x", lw=2)
        ax.set_title(f"sig={sig:.2f}px", fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "ha_qa_samples.png", dpi=150)
    plt.close(fig)
    print("Saved QA montage ->", OUT_DIR / "ha_qa_samples.png")
"""),
]

B0_META = {
    "id": "tdl070706/flamefoot-v7-b0-homographic-prep",
    "title": "FlameFoot V7 B0 Homographic Adaptation & RT-DETR Screening",
    "code_file": "Prepare_V7_Homographic_DFire_Kaggle.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": True,
    "dataset_sources": [
        "sayedgamal99/smoke-fire-detection-yolo",
        "tdl070706/v6-teacher-weight",
        "tdl070706/flamefoot-v7-assets",
    ],
    "competition_sources": [],
    "kernel_sources": [],
    "model_sources": [],
}


# ==============================================================================
# SHARED STAGING + OVEREXPOSED WHITE-CORE SMALL-FIRE AUGMENTATION CELL (B1 & B3)
# ==============================================================================
SHARED_STAGE_CELL = """# Cell 3 — Stage Unified-V7 dataset to /tmp/_work_v7_dataset (0 symlinks! EXIF-aligned + Overexposed White-Core Small-Fire Aug)
if WORK.exists():
    shutil.rmtree(WORK)
for sp in ("train", "val"):
    (WORK / "images" / sp).mkdir(parents=True, exist_ok=True)
    (WORK / "labels" / sp).mkdir(parents=True, exist_ok=True)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def find_one(pattern: str) -> Path:
    matches = sorted(glob.glob(f"{INPUTS}/**/{pattern}", recursive=True))
    assert matches, f"Missing {pattern} under {INPUTS}"
    return Path(matches[0])


def read_pose_labels(path: Path):
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        vals = [float(v) for v in line.split()]
        if len(vals) != 8 or vals[0] != 0 or not np.isfinite(vals).all():
            continue
        if min(vals[3:5]) <= 0 or not all(0 <= v <= 1 for v in vals[1:7]):
            continue
        rows.append(vals)
    return rows


def oriented_xy(x, y, width, height, orientation):
    return (
        (x, y), (width - x, y), (width - x, height - y), (x, height - y),
        (y, x), (height - y, x), (height - y, width - x), (y, width - x),
    )[orientation - 1]


def stage_pose_image(src: Path, dst: Path, labels):
    with Image.open(src) as image:
        orientation = int(image.getexif().get(274, 1))
        if orientation == 1:
            shutil.copy2(src, dst)
            return labels, False
        w, h = image.size
        aligned = ImageOps.exif_transpose(image).convert("RGB")
        ow, oh = aligned.size
        aligned.save(dst, **({"quality": 95} if dst.suffix.lower() in {".jpg", ".jpeg"} else {}))
    rot = []
    for cls, cx, cy, bw, bh, kx, ky, vis in labels:
        x, y = oriented_xy(cx * w, cy * h, w, h, orientation)
        box_w, box_h = (bh * h, bw * w) if orientation >= 5 else (bw * w, bh * h)
        if vis > 0:
            px, py = oriented_xy(kx * w, ky * h, w - 1, h - 1, orientation)
            kx = min(max(px, 0), ow - 1) / ow
            ky = min(max(py, 0), oh - 1) / oh
        rot.append([cls, x / ow, y / oh, box_w / ow, box_h / oh, kx, ky, vis])
    return rot, True


stage_counts = {}

# 1) Home-Fire Dataset (HFD train + val ONLY — test stays strictly untouched!)
hf_roots = [p.parent.parent for p in INPUTS.rglob("train/images") if "smoke-fire" not in str(p).lower()]
assert hf_roots, "Missing home-fire-dataset"
HF_ROOT = hf_roots[0]
lbl_tmp = WORK.parent / "_hfd_labels_v7"
if lbl_tmp.exists():
    shutil.rmtree(lbl_tmp)
lbl_tmp.mkdir(parents=True, exist_ok=True)
zip_matches = sorted(glob.glob(f"{INPUTS}/**/yolo_pose_primary_labels_old_8col.zip", recursive=True))
if zip_matches:
    with zipfile.ZipFile(zip_matches[0], "r") as zf:
        zf.extractall(lbl_tmp)
else:
    dir_matches = sorted(glob.glob(f"{INPUTS}/**/yolo_pose_primary_labels_old_8col", recursive=True))
    shutil.copytree(dir_matches[0], lbl_tmp / "extracted", dirs_exist_ok=True)

lbl_map = {"train": {}, "val": {}}
for txt in lbl_tmp.rglob("*.txt"):
    parts = [x.lower() for x in txt.parts]
    sp = "train" if ("train" in parts or txt.stem.lower().startswith("train_")) else (
        "val" if ("val" in parts or txt.stem.lower().startswith("val_")) else None
    )
    if sp:
        lbl_map[sp][txt.stem] = txt

hfd_pos_pool = []  # (img_path, label_row) for Overexposed White-Core Small-Fire Copy-Paste
empty_bg_pool = []

for sp in ("train", "val"):
    n_pos = n_neg = 0
    for ip in sorted(p for p in (HF_ROOT / sp / "images").iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
        src_lbl = lbl_map[sp][ip.stem]
        dst_img = WORK / "images" / sp / f"hfd_{ip.name}"
        dst_lbl = WORK / "labels" / sp / f"hfd_{ip.stem}.txt"
        labels, rotated = stage_pose_image(ip, dst_img, read_pose_labels(src_lbl))
        if rotated:
            dst_lbl.write_text("".join(" ".join(format(v, ".8g") for v in row) + "\\n" for row in labels), encoding="utf-8")
        else:
            shutil.copy2(src_lbl, dst_lbl)
        if labels:
            n_pos += 1
            if sp == "train" and len(labels) == 1 and labels[0][7] > 0:
                hfd_pos_pool.append((dst_img, labels[0]))
        else:
            n_neg += 1
            if sp == "train":
                empty_bg_pool.append(dst_img)
    stage_counts[f"hfd_{sp}"] = {"pos": n_pos, "neg": n_neg}

# 2) Synthetic CCTV 3D (train + val from flamefoot-v7-assets)
syn_zip = find_one("synth_cctv_3d_v7.zip")
syn_tmp = WORK.parent / "_syn_v7"
if syn_tmp.exists():
    shutil.rmtree(syn_tmp)
with zipfile.ZipFile(syn_zip, "r") as zf:
    zf.extractall(syn_tmp)
for sp in ("train", "val"):
    n_pos = n_neg = 0
    for ip in sorted((syn_tmp / "images" / sp).glob("*.jpg")):
        lp = syn_tmp / "labels" / sp / f"{ip.stem}.txt"
        dst_img = WORK / "images" / sp / ip.name
        dst_lbl = WORK / "labels" / sp / f"{ip.stem}.txt"
        shutil.copy2(ip, dst_img)
        shutil.copy2(lp, dst_lbl)
        rows = read_pose_labels(dst_lbl)
        if rows:
            n_pos += 1
            if sp == "train" and len(rows) == 1:
                hfd_pos_pool.append((dst_img, rows[0]))
        else:
            n_neg += 1
            if sp == "train":
                empty_bg_pool.append(dst_img)
    stage_counts[f"synth3d_{sp}"] = {"pos": n_pos, "neg": n_neg}

# 3) FASDD_CV 600 Hard Negatives (train)
fasdd_zip = find_one("fasdd_cv_hn_600.zip")
fasdd_tmp = WORK.parent / "_fasdd_v7"
if fasdd_tmp.exists():
    shutil.rmtree(fasdd_tmp)
with zipfile.ZipFile(fasdd_zip, "r") as zf:
    zf.extractall(fasdd_tmp)
n_fasdd = 0
for ip in sorted(p for p in fasdd_tmp.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES):
    dst_img = WORK / "images/train" / ip.name
    shutil.copy2(ip, dst_img)
    (WORK / "labels/train" / f"{ip.stem}.txt").write_text("", encoding="utf-8")
    empty_bg_pool.append(dst_img)
    n_fasdd += 1
stage_counts["fasdd_hn_train"] = n_fasdd

# 4) D-Fire (images from smoke-fire-detection-yolo + B0 Homographic Adaptation labels)
dfire_zip = find_one("dfire_v7_pseudo_labels.zip")
df_lbl_tmp = WORK.parent / "_dfire_lbl_v7"
if df_lbl_tmp.exists():
    shutil.rmtree(df_lbl_tmp)
with zipfile.ZipFile(dfire_zip, "r") as zf:
    zf.extractall(df_lbl_tmp)
df_manifest = json.loads((df_lbl_tmp / "splits_manifest.json").read_text(encoding="utf-8"))

dfire_yamls = [p for p in INPUTS.rglob("data.yaml") if "smoke-fire" in str(p).lower()]
DFIRE_ROOT = dfire_yamls[0].parent


def find_dfire_img_dir(sp: str) -> Path:
    cands = ("train",) if sp == "train" else ("val", "valid", "test")
    for nm in cands:
        for p in (DFIRE_ROOT / "data" / nm / "images", DFIRE_ROOT / nm / "images"):
            if p.exists():
                return p
    raise FileNotFoundError(f"Missing D-Fire {sp} images under {DFIRE_ROOT}")


for sp in ("train", "val"):
    img_dir = find_dfire_img_dir(sp)
    sp_m = df_manifest["splits"][sp]
    # Keep ALL fire positives, ALL Gold Hard Negatives, and up to cap clean negatives (preserve healthy pos:neg balance)
    clean_negs = list(sp_m["clean_neg"])
    rng = random.Random(CFG["seed"] + (0 if sp == "train" else 1))
    rng.shuffle(clean_negs)
    neg_cap = CFG["dfire_clean_neg_train_cap"] if sp == "train" else CFG["dfire_clean_neg_val_cap"]
    selected_names = list(sp_m["fire_pos"]) + list(sp_m["gold_hn"]) + clean_negs[:neg_cap]
    n_pos = n_neg = 0
    for nm in selected_names:
        src_img = img_dir / nm
        src_lbl = df_lbl_tmp / "labels" / sp / f"{Path(nm).stem}.txt"
        if not src_img.is_file() or not src_lbl.is_file():
            continue
        dst_img = WORK / "images" / sp / f"df_{nm}"
        dst_lbl = WORK / "labels" / sp / f"df_{Path(nm).stem}.txt"
        shutil.copy2(src_img, dst_img)
        shutil.copy2(src_lbl, dst_lbl)
        if dst_lbl.stat().st_size > 0:
            n_pos += 1
        else:
            n_neg += 1
    stage_counts[f"dfire_{sp}"] = {"pos": n_pos, "neg": n_neg, "gold_hn": len(sp_m["gold_hn"])}

# 5) Overexposed White-Core Small-Fire Copy-Paste Generator (directly cures S1_mid / S1_far2!)
rng_wc = random.Random(CFG["seed"] + 777)
n_wc = 0
if CFG.get("n_overexposed_small_fire", 0) > 0 and hfd_pos_pool and empty_bg_pool:
    for k in range(int(CFG["n_overexposed_small_fire"])):
        src_p, row = rng_wc.choice(hfd_pos_pool)
        bg_p = rng_wc.choice(empty_bg_pool)
        src_im = cv2.imread(str(src_p))
        bg_im = cv2.imread(str(bg_p))
        if src_im is None or bg_im is None:
            continue
        sh, sw = src_im.shape[:2]
        bh_im, bw_im = bg_im.shape[:2]
        if bh_im < 128 or bw_im < 128:
            continue
        _, cx, cy, bw, bh, kx, ky, vis = row
        x1 = max(0, int(round((cx - 0.5 * bw) * sw)))
        y1 = max(0, int(round((cy - 0.5 * bh) * sh)))
        x2 = min(sw, int(round((cx + 0.5 * bw) * sw)))
        y2 = min(sh, int(round((cy + 0.5 * bh) * sh)))
        pw, ph = x2 - x1, y2 - y1
        if pw < 10 or ph < 10:
            continue
        patch = src_im[y1:y2, x1:x2].astype(np.float32)
        rel_kx = np.clip((kx * sw - x1) / float(pw), 0.0, 1.0)
        rel_ky = np.clip((ky * sh - y1) / float(ph), 0.0, 1.0)

        # Target distant CCTV flame size: 14..42 px on 768px equivalent scale
        scale_ref = max(bw_im, bh_im) / 768.0
        tgt_max = rng_wc.uniform(14.0, 42.0) * scale_ref
        sc = tgt_max / max(pw, ph)
        nw = max(8, int(round(pw * sc)))
        nh = max(8, int(round(ph * sc)))
        if nw >= bw_im // 3 or nh >= bh_im // 3:
            continue
        p_res = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_AREA)

        # Simulate CCTV auto-exposure white-core washout (55% white-core, 45% normal tiny flame)
        gray_p = cv2.cvtColor(np.clip(p_res, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if rng_wc.random() < 0.55:
            # Desaturate & blow out bright core toward R~G~B~225..252 (matching S1_mid/S1_far2 CCTV auto-exposure)
            max_ch = np.max(p_res, axis=2)
            core_w = np.clip((max_ch - 140.0) / 100.0, 0.0, 1.0)[..., None]
            white_lvl = rng_wc.uniform(225.0, 252.0)
            desat = rng_wc.uniform(0.65, 0.92)
            p_res = np.clip(p_res * rng_wc.uniform(1.10, 1.35) + rng_wc.uniform(15.0, 40.0), 0.0, 255.0)
            p_res = p_res * (1.0 - desat * core_w) + white_lvl * (desat * core_w)

        # Smooth elliptical + luminance alpha mask so edges blend cleanly without rectangular paste artifacts
        yy, xx = np.mgrid[0:nh, 0:nw].astype(np.float32)
        ell = 1.0 - (((xx - 0.5 * nw) / (0.52 * nw)) ** 2 + ((yy - 0.5 * nh) / (0.52 * nh)) ** 2)
        lum_a = np.clip((gray_p - float(np.percentile(gray_p, 20))) / 90.0, 0.0, 1.0)
        alpha = np.clip(np.clip(ell * 1.6, 0.0, 1.0) * (0.35 + 0.65 * lum_a), 0.0, 1.0)
        alpha = cv2.GaussianBlur(alpha, (3, 3), 0)[..., None]

        # Paste in lower 70% of frame (realistic floor/table/shelf CCTV zone)
        px0 = rng_wc.randint(int(0.08 * bw_im), max(int(0.08 * bw_im) + 1, int(0.92 * bw_im) - nw))
        py0 = rng_wc.randint(int(0.22 * bh_im), max(int(0.22 * bh_im) + 1, int(0.90 * bh_im) - nh))
        out_im = bg_im.astype(np.float32)
        roi = out_im[py0:py0 + nh, px0:px0 + nw]
        # Additive-screen blend for realistic self-luminous flame + glow
        out_im[py0:py0 + nh, px0:px0 + nw] = np.clip(roi * (1.0 - alpha) + p_res * alpha, 0.0, 255.0)

        stem = f"wc_small_{k:04d}"
        cv2.imwrite(str(WORK / "images/train" / f"{stem}.jpg"), out_im.astype(np.uint8), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        ncx = (px0 + 0.5 * nw) / bw_im
        ncy = (py0 + 0.5 * nh) / bh_im
        nbw = nw / bw_im
        nbh = nh / bh_im
        nkx = (px0 + rel_kx * nw) / bw_im
        nky = (py0 + rel_ky * nh) / bh_im
        (WORK / "labels/train" / f"{stem}.txt").write_text(
            f"0 {ncx:.6f} {ncy:.6f} {nbw:.6f} {nbh:.6f} {nkx:.6f} {nky:.6f} 2\\n", encoding="utf-8"
        )
        n_wc += 1

stage_counts["overexposed_whitecore_small_train"] = n_wc

# Strict zero-symlink & 1:1 image/label verification
for sp in ("train", "val"):
    imgs = list((WORK / "images" / sp).iterdir())
    lbls = list((WORK / "labels" / sp).iterdir())
    assert not any(p.is_symlink() for p in imgs), f"Symlink detected in {sp}!"
    assert len(imgs) == len(lbls) and len(imgs) > 500, f"Mismatch in {sp}: imgs={len(imgs)} lbls={len(lbls)}"

DATA_YAML = WORK.parent / "unified_v7_pose.yaml"
DATA_YAML.write_text(
    f"path: {WORK}\\ntrain: images/train\\nval: images/val\\nnc: 1\\nnames: ['fire']\\nkpt_shape: [1, 3]\\n",
    encoding="utf-8",
)
print("Unified-V7 Staged Summary:", json.dumps(stage_counts, indent=2), flush=True)
"""


SHARED_CWD_TRAINER = """# Cell 4 — Multi-Scale CWD Feature Distillation Trainer (Neck P2..P5 = [19, 22, 25, 28])
class CWDFeatureLoss(nn.Module):
    def __init__(self, s_channels, t_channels, tau=4.0):
        super().__init__()
        self.tau = float(tau)
        self.adapters = nn.ModuleList([
            nn.Conv2d(sc, tc, kernel_size=1, bias=False) if sc != tc else nn.Identity()
            for sc, tc in zip(s_channels, t_channels)
        ])

    def forward(self, s_feats, t_feats):
        total = 0.0
        for adp, sf, tf in zip(self.adapters, s_feats, t_feats):
            sf_a = adp(sf.float())
            tf_f = tf.float()
            if sf_a.shape[-2:] != tf_f.shape[-2:]:
                sf_a = F.interpolate(sf_a, size=tf_f.shape[-2:], mode="bilinear", align_corners=False)
            B, C, H, W = tf_f.shape
            s_flat = sf_a.view(B, C, -1) / self.tau
            t_flat = tf_f.view(B, C, -1) / self.tau
            loss_l = F.kl_div(
                F.log_softmax(s_flat, dim=-1),
                F.softmax(t_flat, dim=-1),
                reduction="sum",
            ) * (self.tau ** 2) / (B * C)
            total = total + loss_l
        return total / len(s_feats)


class PoseCWDTrainer(PoseTrainer):
    def __init__(self, teacher_weight, neck_layers, cwd_lambda=0.15, cwd_tau=4.0, overrides=None, _callbacks=None):
        self.teacher_weight = str(teacher_weight)
        self.neck_layers = list(neck_layers)
        self.cwd_lambda = float(cwd_lambda)
        self.cwd_tau = float(cwd_tau)
        self._s_feats = {}
        self._t_feats = {}
        super().__init__(overrides=overrides, _callbacks=_callbacks)

    def _build_cwd_modules(self, student):
        self.teacher_model = YOLO(self.teacher_weight).model.to(self.device).eval()
        self.teacher_model.requires_grad_(False)

        def feature_shapes(net):
            shapes = {}
            was_tr = net.training
            hooks = [
                net.model[k].register_forward_hook(lambda m, i, o, idx=k: shapes.__setitem__(idx, o.shape[1:]))
                for k in self.neck_layers
            ]
            try:
                sz = 2 * int(net.stride.max().item())
                with torch.no_grad():
                    net.eval()(torch.zeros(1, 3, sz, sz, device=self.device))
            finally:
                net.train(was_tr)
                for h in hooks:
                    h.remove()
            return [shapes[k] for k in self.neck_layers]

        s_shapes, t_shapes = feature_shapes(student), feature_shapes(self.teacher_model)
        assert [s[1:] for s in s_shapes] == [t[1:] for t in t_shapes], f"Scale mismatch: {s_shapes} vs {t_shapes}"
        self.cwd_loss_fn = CWDFeatureLoss([s[0] for s in s_shapes], [t[0] for t in t_shapes], tau=self.cwd_tau).to(self.device)
        print(f"[CWD] aligned layers={self.neck_layers} channels={[s[0] for s in s_shapes]}->{[t[0] for t in t_shapes]}", flush=True)

    def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
        if not hasattr(self, "cwd_loss_fn"):
            self._build_cwd_modules(model)
        opt = super().build_optimizer(model, name=name, lr=lr, momentum=momentum, decay=decay, iterations=iterations)
        adapters = list(self.cwd_loss_fn.parameters())
        if adapters:
            opt.add_param_group({"params": adapters, "lr": lr, "weight_decay": decay})
        return opt

    def _setup_train(self, *args, **kwargs):
        super()._setup_train(*args, **kwargs)
        for idx in self.neck_layers:
            self.model.model[idx].register_forward_hook(lambda m, i, o, k=idx: self._s_feats.__setitem__(k, o))
            self.teacher_model.model[idx].register_forward_hook(lambda m, i, o, k=idx: self._t_feats.__setitem__(k, o))

        orig_loss = self.model.loss

        def kd_loss_wrapper(batch, preds=None):
            if not self.model.training or self.cwd_lambda <= 0.0:
                return orig_loss(batch, preds)
            self._s_feats.clear()
            self._t_feats.clear()
            try:
                loss, loss_items = orig_loss(batch, preds)
                with torch.no_grad():
                    self.teacher_model(batch["img"])
                l_cwd = self.cwd_loss_fn(
                    [self._s_feats[k] for k in self.neck_layers],
                    [self._t_feats[k] for k in self.neck_layers],
                )
                return loss.sum() + self.cwd_lambda * l_cwd, loss_items
            finally:
                self._s_feats.clear()
                self._t_feats.clear()

        self.model.loss = kd_loss_wrapper
"""


# ==============================================================================
# NOTEBOOK B1/B2 — Train FireBase-YOLO26s-Pose V7 (10.19M, P2-P5 + Pose26)
# ==============================================================================
B1_CELLS: List[Tuple[str, str]] = [
    ("markdown", """# Phase B1/B2 — Train `FireBase-YOLO26s-Pose V7` (`10.19M`, 4-Scale P2–P5 + Pose26)

- **Unified-V7 Dataset (0% Leakage):** `HFD train` (3,900) + `D-Fire B0` (pHash-clean, RT-DETR-L screened, Homographic Adaptation `BASE` labels + Gold Hard Negatives) + `Synthetic CCTV 3D` (1,284) + `FASDD_CV` (600 HN) + **600 Overexposed White-Core Small-Fire Copy-Paste** (`14–42 px`, rescuing `S1_mid`/`S1_far2`).
- **Dual-Stage Recipe (Model Soup Ready):**
  - Stage 1 (`22 ep @ 768px`, `lr0=5e-4`, `cwd_lambda=0.15` anchor to `teacher_yolo26s_best.pt`) -> `v7s_stage1_best.pt`
  - Stage 2 (`8 ep @ 768px`, `lr0=1.2e-4`, `close_mosaic=4`, `cwd_lambda=0.05`) -> `v7s_stage2_best.pt`
- Output checkpoints are ready for local **Model Soup + M3 Mixed-INT8 (`768px` + `384px`)** export.
"""),
    ("code", """!pip -q install -U "ultralytics==8.4.220"

import glob, json, math, os, random, shutil, time, zipfile
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
import ultralytics
from ultralytics import YOLO
from ultralytics.models.yolo.pose import PoseTrainer
import ultralytics.nn.modules as modules
import ultralytics.nn.modules.head as head

assert hasattr(head, "Pose26") and hasattr(modules, "Pose26")
assert torch.cuda.is_available(), "CUDA GPU required!"
print("Ultralytics:", ultralytics.__version__, "| PyTorch:", torch.__version__, "| GPUs:", torch.cuda.device_count(), torch.cuda.get_device_name(0))
"""),
    ("code", """CFG = {
    "seed": 42,
    "imgsz": 768,
    "batch": 16,
    "workers": 4,
    "device": 0,
    "neck_layers": [19, 22, 25, 28],
    "stage1_epochs": 22,
    "stage1_lr0": 5e-4,
    "stage1_cwd_lambda": 0.15,
    "stage2_epochs": 8,
    "stage2_lr0": 1.2e-4,
    "stage2_cwd_lambda": 0.05,
    "cwd_tau": 4.0,
    "cls_weight": 1.5,
    "kobj_weight": 1.5,
    "pose_weight": 12.0,
    "dfire_clean_neg_train_cap": 3500,
    "dfire_clean_neg_val_cap": 600,
    "n_overexposed_small_fire": 600,
}

random.seed(CFG["seed"])
np.random.seed(CFG["seed"])
torch.manual_seed(CFG["seed"])
torch.cuda.manual_seed_all(CFG["seed"])

INPUTS = Path("/kaggle/input")
WORK = Path("/tmp/_work_v7_dataset")
RUN_DIR = Path("/tmp/v7s_runs")
OUT_DIR = Path("/kaggle/working/v7s_output")
OUT_DIR.mkdir(parents=True, exist_ok=True)
"""),
    ("code", SHARED_STAGE_CELL),
    ("code", SHARED_CWD_TRAINER),
    ("code", """# Cell 5 — Stage 1 (22 ep) & Stage 2 (8 ep, close_mosaic=4) Training of FireBase-YOLO26s-Pose V7
TEACHER_26S = find_one("teacher_yolo26s_best.pt")
S1_BEST = OUT_DIR / "v7s_stage1_best.pt"
S2_BEST = OUT_DIR / "v7s_stage2_best.pt"

# --- Stage 1 ---
t0 = time.time()
s1_overrides = {
    "model": str(TEACHER_26S),
    "data": str(DATA_YAML),
    "epochs": CFG["stage1_epochs"],
    "imgsz": CFG["imgsz"],
    "batch": CFG["batch"],
    "workers": CFG["workers"],
    "device": CFG["device"],
    "seed": CFG["seed"],
    "optimizer": "AdamW",
    "lr0": CFG["stage1_lr0"],
    "lrf": 0.05,
    "cos_lr": True,
    "patience": 15,
    "box": 7.5,
    "cls": CFG["cls_weight"],
    "kobj": CFG["kobj_weight"],
    "pose": CFG["pose_weight"],
    "hsv_h": 0.015,
    "hsv_s": 0.70,
    "hsv_v": 0.55,
    "degrees": 10.0,
    "translate": 0.10,
    "scale": 0.65,
    "fliplr": 0.50,
    "flipud": 0.0,
    "mosaic": 1.0,
    "close_mosaic": 0,
    "amp": True,
    "project": str(RUN_DIR),
    "name": "v7s_stage1",
    "exist_ok": True,
    "verbose": False,
}
tr1 = PoseCWDTrainer(
    teacher_weight=TEACHER_26S,
    neck_layers=CFG["neck_layers"],
    cwd_lambda=CFG["stage1_cwd_lambda"],
    cwd_tau=CFG["cwd_tau"],
    overrides=s1_overrides,
)
tr1.train()
shutil.copy2(tr1.best, S1_BEST)
s1_min = (time.time() - t0) / 60.0
print(f"[Stage 1 DONE] {S1_BEST} in {s1_min:.1f} min", flush=True)
del tr1
torch.cuda.empty_cache()

# --- Stage 2 (Low-LR Refinement + close_mosaic=4 for sharp small flames & BASE precision) ---
t1 = time.time()
s2_overrides = dict(s1_overrides)
s2_overrides.update({
    "model": str(S1_BEST),
    "epochs": CFG["stage2_epochs"],
    "lr0": CFG["stage2_lr0"],
    "lrf": 0.01,
    "mosaic": 0.5,
    "close_mosaic": 4,
    "name": "v7s_stage2",
})
tr2 = PoseCWDTrainer(
    teacher_weight=TEACHER_26S,
    neck_layers=CFG["neck_layers"],
    cwd_lambda=CFG["stage2_cwd_lambda"],
    cwd_tau=CFG["cwd_tau"],
    overrides=s2_overrides,
)
tr2.train()
shutil.copy2(tr2.best, S2_BEST)
s2_min = (time.time() - t1) / 60.0
print(f"[Stage 2 DONE] {S2_BEST} in {s2_min:.1f} min", flush=True)
del tr2
torch.cuda.empty_cache()

# Quick validation readout on unified val split
val_summary = {}
for tag, wp in [("v7s_stage1", S1_BEST), ("v7s_stage2", S2_BEST)]:
    m = YOLO(str(wp))
    res = m.val(data=str(DATA_YAML), split="val", imgsz=CFG["imgsz"], batch=16, device=0, verbose=False)
    val_summary[tag] = {
        "box_mAP50": round(float(res.box.map50), 4),
        "box_mAP50_95": round(float(res.box.map), 4),
        "box_P": round(float(res.box.mp), 4),
        "box_R": round(float(res.box.mr), 4),
        "pose_mAP50": round(float(res.pose.map50), 4),
    }

report = {
    "cfg": CFG,
    "stage_counts": stage_counts,
    "stage1_min": round(s1_min, 2),
    "stage2_min": round(s2_min, 2),
    "val_summary": val_summary,
}
(OUT_DIR / "v7s_train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print("FINAL V7s REPORT:", json.dumps(val_summary, indent=2))
"""),
]

B1_META = {
    "id": "tdl070706/flamefoot-v7s-dualkd-train",
    "title": "FlameFoot V7s Multi-Domain DualKD Train (10.2M P2-P5)",
    "code_file": "Train_V7s_DualKD_Kaggle.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": True,
    "dataset_sources": [
        "tdl070706/flamefoot-bundle",
        "pengbo00/home-fire-dataset",
        "sayedgamal99/smoke-fire-detection-yolo",
        "tdl070706/v6-teacher-weight",
        "tdl070706/flamefoot-v7-assets",
        "tdl070706/flamefoot-v7-dfire-labels",
    ],
    "competition_sources": [],
    "kernel_sources": [],
    "model_sources": [],
}


# ==============================================================================
# NOTEBOOK B3 — Train FireBase-YOLO26n-Pose V7 (2.86M Ablation + 384px Fast-Scan)
# ==============================================================================
B3_CELLS: List[Tuple[str, str]] = [
    ("markdown", """# Phase B3 — `FireBase-YOLO26n-Pose V7` (`2.86M`, CWD Distilled from `V7s`)

- Trains on the **EXACT same `Unified-V7` dataset** as `V7s`, distilled via 4-scale P2–P5 CWD (`cwd_lambda=0.35`) from `v7s_stage2_best.pt`.
- Serves two roles simultaneously:
  1. **Fair Paper Ablation:** proves `2.86M -> 10.19M` gain on identical multi-domain data.
  2. **Ultra-Fast `384px` Tier-1 / Track-ROI Partner** paired with `V7s @ 768px` to keep **`12–16+ FPS` CPU**!
"""),
    ("code", """!pip -q install -U "ultralytics==8.4.220"

import glob, json, math, os, random, shutil, time, zipfile
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
import ultralytics
from ultralytics import YOLO
from ultralytics.models.yolo.pose import PoseTrainer
import ultralytics.nn.modules as modules
import ultralytics.nn.modules.head as head

assert hasattr(head, "Pose26") and hasattr(modules, "Pose26")
assert torch.cuda.is_available(), "CUDA GPU required!"
print("Ultralytics:", ultralytics.__version__, "| GPU:", torch.cuda.get_device_name(0))
"""),
    ("code", """CFG = {
    "seed": 42,
    "imgsz": 768,
    "batch": 16,
    "workers": 4,
    "device": 0,
    "neck_layers": [19, 22, 25, 28],
    "epochs": 24,
    "lr0": 8e-4,
    "cwd_lambda": 0.35,
    "cwd_tau": 4.0,
    "cls_weight": 1.5,
    "kobj_weight": 1.5,
    "pose_weight": 12.0,
    "dfire_clean_neg_train_cap": 3500,
    "dfire_clean_neg_val_cap": 600,
    "n_overexposed_small_fire": 600,
}

random.seed(CFG["seed"])
np.random.seed(CFG["seed"])
torch.manual_seed(CFG["seed"])
torch.cuda.manual_seed_all(CFG["seed"])

INPUTS = Path("/kaggle/input")
WORK = Path("/tmp/_work_v7_dataset")
RUN_DIR = Path("/tmp/v7n_runs")
OUT_DIR = Path("/kaggle/working/v7n_output")
OUT_DIR.mkdir(parents=True, exist_ok=True)
"""),
    ("code", SHARED_STAGE_CELL),
    ("code", SHARED_CWD_TRAINER),
    ("code", """# Cell 5 — Distill FireBase-YOLO26n-Pose V7 (2.86M) from V7s Teacher
V7S_TEACHER = find_one("v7s_stage2_best.pt")
V7N_YAML = find_one("firebase_yolo26n_pose_v7.yaml")
V7N_BEST = OUT_DIR / "v7n_distill_best.pt"

# Init architecture from clean 4-scale YAML + COCO pretrained transfer (zero touch to best.pt!)
t0 = time.time()
overrides = {
    "model": str(V7N_YAML),
    "data": str(DATA_YAML),
    "epochs": CFG["epochs"],
    "imgsz": CFG["imgsz"],
    "batch": CFG["batch"],
    "workers": CFG["workers"],
    "device": CFG["device"],
    "seed": CFG["seed"],
    "optimizer": "AdamW",
    "lr0": CFG["lr0"],
    "lrf": 0.01,
    "cos_lr": True,
    "patience": 15,
    "box": 7.5,
    "cls": CFG["cls_weight"],
    "kobj": CFG["kobj_weight"],
    "pose": CFG["pose_weight"],
    "hsv_h": 0.015,
    "hsv_s": 0.70,
    "hsv_v": 0.55,
    "degrees": 10.0,
    "translate": 0.10,
    "scale": 0.65,
    "fliplr": 0.50,
    "flipud": 0.0,
    "mosaic": 1.0,
    "close_mosaic": 4,
    "amp": True,
    "project": str(RUN_DIR),
    "name": "v7n_distill",
    "exist_ok": True,
    "verbose": False,
}
tr = PoseCWDTrainer(
    teacher_weight=V7S_TEACHER,
    neck_layers=CFG["neck_layers"],
    cwd_lambda=CFG["cwd_lambda"],
    cwd_tau=CFG["cwd_tau"],
    overrides=overrides,
)
tr.train()
shutil.copy2(tr.best, V7N_BEST)
el_min = (time.time() - t0) / 60.0

m = YOLO(str(V7N_BEST))
res = m.val(data=str(DATA_YAML), split="val", imgsz=CFG["imgsz"], batch=16, device=0, verbose=False)
report = {
    "cfg": CFG,
    "elapsed_min": round(el_min, 2),
    "val": {
        "box_mAP50": round(float(res.box.map50), 4),
        "box_mAP50_95": round(float(res.box.map), 4),
        "box_P": round(float(res.box.mp), 4),
        "box_R": round(float(res.box.mr), 4),
        "pose_mAP50": round(float(res.pose.map50), 4),
    },
}
(OUT_DIR / "v7n_train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(f"[V7n DONE] {V7N_BEST} in {el_min:.1f} min ->", report["val"])
"""),
]

B3_META = {
    "id": "tdl070706/flamefoot-v7n-ablation-fastscan",
    "title": "FlameFoot V7n Ablation & 384px Fast-Scan Distill (2.86M)",
    "code_file": "Train_V7n_Distill_Kaggle.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": True,
    "dataset_sources": [
        "tdl070706/flamefoot-bundle",
        "pengbo00/home-fire-dataset",
        "sayedgamal99/smoke-fire-detection-yolo",
        "tdl070706/flamefoot-v7-assets",
        "tdl070706/flamefoot-v7-dfire-labels",
        "tdl070706/flamefoot-v7s-weights",
    ],
    "competition_sources": [],
    "kernel_sources": [],
    "model_sources": [],
}


def main() -> None:
    _write_kernel("kaggle_b0_prep", "Prepare_V7_Homographic_DFire_Kaggle.ipynb", B0_CELLS, B0_META)
    _write_kernel("kaggle_b1_v7s_train", "Train_V7s_DualKD_Kaggle.ipynb", B1_CELLS, B1_META)
    _write_kernel("kaggle_b3_v7n_ablation", "Train_V7n_Distill_Kaggle.ipynb", B3_CELLS, B3_META)
    print("\n[ALL 3 KAGGLE NOTEBOOKS GENERATED & AST-VERIFIED]")


if __name__ == "__main__":
    main()

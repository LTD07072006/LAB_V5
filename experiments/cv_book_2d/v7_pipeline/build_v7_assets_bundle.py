"""Build the leak-free Kaggle dataset bundle `tdl070706/flamefoot-v7-assets` for Phase B (L1 v7).

Packs ALL non-Kaggle-public local assets flat at the root of `kaggle_v7_assets/`
(per AGENTS.md: Kaggle CLI default `--dir-mode skip` ignores subdirectories):
  1. `test_phash_blocklist.json`  — 64-bit DCT pHashes of ALL held-out test sets
     (HFD test 1,300, BoWFire test 226 + train 240, FIRESENSE 27-video keyframes,
      phong1_full 14-video keyframes, v3/test 144, XR-6 231) so Kaggle B0 drops
     any D-Fire near-duplicate (Hamming <= 6) with 100% auditability.
  2. `synth_cctv_3d_v7.zip`       — Leak-free Synthetic CCTV 3D train/val images (JPG q92)
     + exact 8-column YOLO pose labels (`vis=2` ground-truth BASE keypoints).
     Strictly excludes `v3/test` and `XR-6` (layouts 24..29).
  3. `fasdd_cv_hn_600.zip`        — FASDD_CV `neither` hard negatives (pHash-screened).
  4. `rtdetr_l_best.pt`           — Teacher 1 (D-Fire RT-DETR-L, 97.50% BoWFire F1).
  5. `v8_dsnt_pw_compact.onnx`    — DSNT v8b sub-pixel refiner for Homographic Adaptation.
  6. `firebase_yolo26s_pose_v7.yaml` & `firebase_yolo26n_pose_v7.yaml`
  7. `dataset-metadata.json`      — Kaggle private dataset metadata (`tdl070706/flamefoot-v7-assets`).

Zero modifications to frozen repo files (`best.pt`, `datasets/dataset_fire_pose/`, legacy dirs).
"""
from __future__ import annotations

import json
import shutil
import time
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT = Path(r"d:\LAB\FireGrounder-V3")
OUT_ROOT = ROOT / "experiments" / "cv_book_2d" / "v7_pipeline"
BUNDLE_DIR = OUT_ROOT / "kaggle_v7_assets"

HFD_TEST_DIR = ROOT / "datasets" / "home-fire-dataset" / "test" / "images"
BOWFIRE_ROOT = ROOT / "experiments" / "bowfire_public_2d_eval" / "data" / "repo" / "BoWFireDataset"
FIRESENSE_FIRE_DIR = ROOT / "experiments" / "firesense_public_2d_eval" / "data" / "extracted" / "fire"
PHONG1_VID_DIR = ROOT / "experiments" / "real_room_w5_w8" / "phong1_full" / "01_8_canh_lua_va_clip_am"
FASDD_HN_DIR = ROOT / "output" / "external_hard_negatives" / "fasdd_cv_raw"

V3_ROOT = Path(r"D:\LAB\SAM_Experiment\working\synthetic_fire_3d_v3")
ML_ROOT = Path(r"D:\LAB\SAM_Experiment\working\synthetic_fire_3d_multilayout")
ML_VAL_LAYOUTS = {2, 8, 14, 20}

RTDETR_WEIGHT = ROOT / "experiments" / "cv_book_2d" / "kaggle_dfire_out" / "dfire_3detectors" / "rtdetr_l_best.pt"
DSNT_V8B_ONNX = ROOT / "models" / "Depth3D_Localizer" / "weights" / "v8_dsnt_pw_compact.onnx"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

YAML_TEMPLATE = """# FireBase-YOLO26{scale}-Pose V7 (4 scales: P2/4, P3/8, P4/16, P5/32 + Pose26)
nc: 1
kpt_shape: [1, 3]
scale: {scale}
scales:
  n: [0.50, 0.25, 1024]
  s: [0.50, 0.50, 1024]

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
  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]  # 11
  - [[-1, 6], 1, Concat, [1]]                   # 12
  - [-1, 2, C3k2, [512, True]]                  # 13 (P4)

  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]  # 14
  - [[-1, 4], 1, Concat, [1]]                   # 15
  - [-1, 2, C3k2, [256, True]]                  # 16 (P3)

  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]  # 17
  - [[-1, 2], 1, Concat, [1]]                   # 18
  - [-1, 2, C3k2, [128, True]]                  # 19 (P2 - stride 4)

  - [-1, 1, Conv, [128, 3, 2]]                  # 20
  - [[-1, 16], 1, Concat, [1]]                  # 21
  - [-1, 2, C3k2, [256, True]]                  # 22 (P3 - stride 8)

  - [-1, 1, Conv, [256, 3, 2]]                  # 23
  - [[-1, 13], 1, Concat, [1]]                  # 24
  - [-1, 2, C3k2, [512, True]]                  # 25 (P4 - stride 16)

  - [-1, 1, Conv, [512, 3, 2]]                  # 26
  - [[-1, 10], 1, Concat, [1]]                  # 27
  - [-1, 1, C3k2, [1024, True, 0.5, True]]      # 28 (P5 - stride 32)

  - [[19, 22, 25, 28], 1, Pose26, [nc, kpt_shape]] # 29
"""


def compute_phash64(img_bgr: np.ndarray) -> int:
    """Standard 64-bit DCT perceptual hash (32x32 gray -> 8x8 low-freq DCT median)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)[:8, :8].flatten()
    # Exclude DC component dct[0] when computing median for illumination invariance
    med = float(np.median(dct[1:]))
    bits = dct > med
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return int(h)


def compute_phash_file(path: Path) -> Optional[int]:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return None
    return compute_phash64(img)


def sample_video_phashes(vid_path: Path, step: int = 30, max_frames: int = 20) -> List[int]:
    cap = cv2.VideoCapture(str(vid_path))
    hashes: List[int] = []
    idx = 0
    while len(hashes) < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        if idx % step == 0:
            hashes.append(compute_phash64(fr))
        idx += 1
    cap.release()
    return hashes


def min_hamming_distance(h: int, block_arr: np.ndarray) -> int:
    if block_arr.size == 0:
        return 64
    xor = np.bitwise_xor(block_arr, np.uint64(h))
    # Vectorized popcount via byte lookup table
    b = xor.view(np.uint8).reshape(-1, 8)
    return int(_POPCNT_LUT[b].sum(axis=1).min())


_POPCNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def build_test_phash_blocklist() -> Tuple[Dict[str, object], np.ndarray]:
    t0 = time.perf_counter()
    sources: Dict[str, List[int]] = {}

    # 1. HFD test (1,300 images — includes Gold-93, Gold-200, 448 indoor neg, extra_negatives)
    hfd_hashes: List[int] = []
    for p in sorted(HFD_TEST_DIR.iterdir()):
        if p.suffix.lower() in IMG_EXTS:
            h = compute_phash_file(p)
            if h is not None:
                hfd_hashes.append(h)
    sources["hfd_test"] = hfd_hashes

    # 2. BoWFire test (226) + train (240) — keep 100% BoWFire-free
    bow_test: List[int] = []
    for p in sorted((BOWFIRE_ROOT / "dataset" / "img").iterdir()):
        if p.suffix.lower() in IMG_EXTS:
            h = compute_phash_file(p)
            if h is not None:
                bow_test.append(h)
    sources["bowfire_test"] = bow_test

    bow_train: List[int] = []
    bow_tr_dir = BOWFIRE_ROOT / "train"
    if bow_tr_dir.exists():
        for p in sorted(bow_tr_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                h = compute_phash_file(p)
                if h is not None:
                    bow_train.append(h)
    sources["bowfire_train_excluded"] = bow_train

    # 3. FIRESENSE flame videos (27 videos, keyframes)
    fs_hashes: List[int] = []
    if FIRESENSE_FIRE_DIR.exists():
        for vp in sorted(FIRESENSE_FIRE_DIR.rglob("*")):
            if vp.is_file() and vp.suffix.lower() in {".avi", ".mp4", ".mov"}:
                fs_hashes.extend(sample_video_phashes(vp, step=30, max_frames=20))
    sources["firesense_27videos_kf"] = fs_hashes

    # 4. phong1_full videos (14 videos, keyframes)
    p1_hashes: List[int] = []
    if PHONG1_VID_DIR.exists():
        for vp in sorted(PHONG1_VID_DIR.glob("*.mp4")):
            p1_hashes.extend(sample_video_phashes(vp, step=50, max_frames=15))
    sources["phong1_full_kf"] = p1_hashes

    # 5. Synthetic 3D held-out tests: v3/test + XR-6
    synth_test: List[int] = []
    for root, jname in ((V3_ROOT, "test.jsonl"), (ML_ROOT, "test_cross_room.jsonl")):
        jp = root / jname
        if jp.exists():
            for line in jp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                ip = root / rec["image_path"]
                if ip.exists():
                    h = compute_phash_file(ip)
                    if h is not None:
                        synth_test.append(h)
    sources["synth_3d_v3test_xr6"] = synth_test

    unique_hashes = sorted({h for lst in sources.values() for h in lst})
    block_arr = np.array(unique_hashes, dtype=np.uint64)
    payload = {
        "algorithm": "dct_phash64_32x32_8x8_ac_median",
        "recommended_hamming_drop_thr": 6,
        "counts_by_source": {k: len(v) for k, v in sources.items()},
        "unique_count": len(unique_hashes),
        "hashes_hex": [f"{h:016x}" for h in unique_hashes],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(f"[pHash] Built test blocklist: {payload['counts_by_source']} -> {len(unique_hashes)} unique ({payload['elapsed_s']}s)", flush=True)
    return payload, block_arr


def _row_to_pose_line(rec: dict, img_w: int, img_h: int) -> Optional[str]:
    if not rec.get("fire_visible"):
        return None
    bbox = rec.get("bbox_xyxy")
    kp = rec.get("p_fire_pixel")
    if not bbox or not kp or len(bbox) != 4 or len(kp) != 2:
        return None
    x1, y1, x2, y2 = [float(v) for v in bbox]
    x1 = max(0.0, min(float(img_w - 1), x1))
    y1 = max(0.0, min(float(img_h - 1), y1))
    x2 = max(x1 + 1.0, min(float(img_w), x2))
    y2 = max(y1 + 1.0, min(float(img_h), y2))
    bw = (x2 - x1) / float(img_w)
    bh = (y2 - y1) / float(img_h)
    cx = (0.5 * (x1 + x2)) / float(img_w)
    cy = (0.5 * (y1 + y2)) / float(img_h)
    kx = max(0.0, min(1.0, float(kp[0]) / float(img_w)))
    ky = max(0.0, min(1.0, float(kp[1]) / float(img_h)))
    if bw <= 0.0 or bh <= 0.0 or not all(0.0 <= v <= 1.0 for v in (cx, cy, bw, bh, kx, ky)):
        return None
    return f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {kx:.6f} {ky:.6f} 2\n"


def build_synth_cctv_zip(out_zip: Path) -> Dict[str, Dict[str, int]]:
    t0 = time.perf_counter()
    stats = {"train": {"pos": 0, "neg": 0}, "val": {"pos": 0, "neg": 0}}
    entries: List[Tuple[str, str, Path, str]] = []

    # 1. v3/train (all 344 vis + 150 evenly spaced negs) & v3/val (all 88 vis + 40 negs)
    for split, jname, neg_cap in (("train", "train.jsonl", 150), ("val", "val.jsonl", 40)):
        rows = [json.loads(l) for l in (V3_ROOT / jname).read_text(encoding="utf-8").splitlines() if l.strip()]
        vis_rows = [r for r in rows if r.get("fire_visible")]
        neg_rows = [r for r in rows if not r.get("fire_visible")]
        if len(neg_rows) > neg_cap:
            idx = np.linspace(0, len(neg_rows) - 1, neg_cap, dtype=int)
            neg_rows = [neg_rows[i] for i in idx]
        for r in vis_rows:
            ip = V3_ROOT / r["image_path"]
            w, h = int(r["image_size"][0]), int(r["image_size"][1])
            line = _row_to_pose_line(r, w, h)
            if ip.exists() and line is not None:
                entries.append((split, f"synv3_{r['sample_id']}", ip, line))
                stats[split]["pos"] += 1
        for r in neg_rows:
            ip = V3_ROOT / r["image_path"]
            if ip.exists():
                entries.append((split, f"synv3_{r['sample_id']}", ip, ""))
                stats[split]["neg"] += 1

    # 2. multilayout/train.jsonl (layouts NOT in ML_VAL_LAYOUTS -> train; ML_VAL_LAYOUTS -> val)
    ml_rows = [json.loads(l) for l in (ML_ROOT / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in ml_rows:
        lid = int(r["layout_id"])
        assert lid < 24, f"Leakage guard tripped: XR-6 layout {lid} found in train.jsonl!"
        split = "val" if lid in ML_VAL_LAYOUTS else "train"
        ip = ML_ROOT / r["image_path"]
        w, h = int(r["image_size"][0]), int(r["image_size"][1])
        line = _row_to_pose_line(r, w, h)
        if ip.exists() and line is not None:
            entries.append((split, f"synml_{r['sample_id']}", ip, line))
            stats[split]["pos"] += 1

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for split, stem, ip, lbl_txt in entries:
            data = np.fromfile(str(ip), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"Failed to read synthetic image: {ip}")
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if not ok:
                raise RuntimeError(f"JPEG encode failed: {ip}")
            zf.writestr(f"images/{split}/{stem}.jpg", buf.tobytes())
            zf.writestr(f"labels/{split}/{stem}.txt", lbl_txt.encode("utf-8"))

    mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"[Synth3D] Wrote {out_zip.name} ({mb:.1f} MB, {time.perf_counter()-t0:.1f}s): {stats}", flush=True)
    return stats


def build_fasdd_hn_zip(out_zip: Path, block_arr: np.ndarray, hamming_thr: int = 6) -> Dict[str, int]:
    t0 = time.perf_counter()
    kept = dropped = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in sorted(FASDD_HN_DIR.iterdir()):
            if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
                continue
            h = compute_phash_file(p)
            if h is None:
                continue
            if min_hamming_distance(h, block_arr) <= hamming_thr:
                dropped += 1
                continue
            zf.write(p, arcname=f"fasdd_hn_{p.name}")
            kept += 1
    mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"[FASDD_HN] Wrote {out_zip.name} ({mb:.1f} MB, {time.perf_counter()-t0:.1f}s): kept={kept}, phash_dropped={dropped}", flush=True)
    return {"kept": kept, "phash_dropped": dropped}


def main() -> None:
    t0 = time.perf_counter()
    if BUNDLE_DIR.exists():
        shutil.rmtree(BUNDLE_DIR)
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Test pHash blocklist
    phash_payload, block_arr = build_test_phash_blocklist()
    (BUNDLE_DIR / "test_phash_blocklist.json").write_text(
        json.dumps(phash_payload, indent=2), encoding="utf-8"
    )

    # 2. Synthetic CCTV 3D train/val zip
    synth_stats = build_synth_cctv_zip(BUNDLE_DIR / "synth_cctv_3d_v7.zip")

    # 3. FASDD_CV 600 hard negatives zip (pHash-screened)
    fasdd_stats = build_fasdd_hn_zip(BUNDLE_DIR / "fasdd_cv_hn_600.zip", block_arr)

    # 4. Teacher 1 (RT-DETR-L) & DSNT v8b ONNX
    assert RTDETR_WEIGHT.is_file(), f"Missing {RTDETR_WEIGHT}"
    assert DSNT_V8B_ONNX.is_file(), f"Missing {DSNT_V8B_ONNX}"
    shutil.copy2(RTDETR_WEIGHT, BUNDLE_DIR / "rtdetr_l_best.pt")
    shutil.copy2(DSNT_V8B_ONNX, BUNDLE_DIR / "v8_dsnt_pw_compact.onnx")

    # 5. V7 YAMLs
    (BUNDLE_DIR / "firebase_yolo26s_pose_v7.yaml").write_text(YAML_TEMPLATE.format(scale="s"), encoding="utf-8")
    (BUNDLE_DIR / "firebase_yolo26n_pose_v7.yaml").write_text(YAML_TEMPLATE.format(scale="n"), encoding="utf-8")

    # 6. Kaggle private dataset metadata
    meta = {
        "title": "FlameFoot V7 Clean Multi-Domain Assets",
        "id": "tdl070706/flamefoot-v7-assets",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (BUNDLE_DIR / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    total_mb = sum(p.stat().st_size for p in BUNDLE_DIR.iterdir() if p.is_file()) / (1024 * 1024)
    manifest = {
        "bundle_dir": str(BUNDLE_DIR),
        "total_size_mb": round(total_mb, 2),
        "files": {p.name: round(p.stat().st_size / (1024 * 1024), 3) for p in sorted(BUNDLE_DIR.iterdir())},
        "phash_blocklist_counts": phash_payload["counts_by_source"],
        "phash_unique": phash_payload["unique_count"],
        "synth_cctv_3d": synth_stats,
        "fasdd_cv_hn": fasdd_stats,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (OUT_ROOT / "v7_assets_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[DONE] Clean V7 Kaggle bundle ready at {BUNDLE_DIR} ({total_mb:.1f} MB total, {manifest['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()

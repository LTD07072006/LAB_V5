"""Fetch, filter, and pack external confusing Hard Negatives (FASDD_CV neither)
for Run 4 (768px + Hard Negatives) before Kaggle training.

Selects the most confusing non-fire images (warm/red objects, bright LEDs/glare,
dark scenes with bright bulbs) and packs them into:
    kaggle_push/bundle/extra_hard_negatives.zip
"""
from __future__ import annotations

import json
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

HF_TREE_URL = "https://huggingface.co/api/datasets/amir-salar/test-dataset/tree/main/cv/neither"
HF_RAW_BASE = "https://huggingface.co/datasets/amir-salar/test-dataset/resolve/main/"

CACHE_DIR = Path("output/external_hard_negatives/fasdd_cv_raw")
SELECTED_DIR = Path("output/external_hard_negatives/selected_350")
OUT_ZIP = Path("kaggle_push/bundle/extra_hard_negatives.zip")
META_OUT = Path("output/external_hard_negatives/selection_report.json")

POOL_LIMIT = 600
TARGET_COUNT = 350
MAX_SIDE = 1024


def fetch_file_list(limit: int) -> list[str]:
    req = urllib.request.Request(HF_TREE_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        items = json.loads(r.read().decode("utf-8"))
    paths = [x["path"] for x in items if x.get("type") == "file" and x["path"].lower().endswith((".jpg", ".jpeg", ".png"))]
    return paths[:limit]


def download_one(rel_path: str) -> tuple[str, Path | None]:
    fname = Path(rel_path).name
    dst = CACHE_DIR / fname
    if dst.is_file() and dst.stat().st_size > 1024:
        return rel_path, dst
    url = HF_RAW_BASE + rel_path
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            data = r.read()
        if len(data) < 1024:
            return rel_path, None
        dst.write_bytes(data)
        return rel_path, dst
    except Exception:
        return rel_path, None


def score_hardness(img_bgr: np.ndarray) -> dict:
    """Compute how confusing a non-fire image is for a fire detector."""
    small = cv2.resize(img_bgr, (256, 256), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # 1. Warm/red/orange surfaces (carpets, red walls, warm lamps, sunsets)
    warm = (((h <= 28) | (h >= 168)) & (s >= 65) & (v >= 95)).mean()

    # 2. Bright white/LED glare spots
    glare = ((v >= 225) & (s <= 65)).mean()

    # 3. Night / dark indoor scene with localized bright light sources (bulbs, LEDs)
    v_mean = float(v.mean()) / 255.0
    bright_spot = float((v >= 230).mean())
    dark_lamp = (1.0 - v_mean) if (v_mean < 0.45 and 0.001 <= bright_spot <= 0.18) else 0.0

    # Combined hardness score (emphasize warm red/orange + dark indoor lamps + LED glare)
    # Cap fractions so solid red/white screens don't dominate over realistic indoor clutter
    warm_term = min(float(warm), 0.35) * 3.0
    glare_term = min(float(glare), 0.20) * 2.5
    lamp_term = float(dark_lamp) * 1.2
    hardness = warm_term + glare_term + lamp_term

    return {
        "hardness": round(hardness, 4),
        "warm_frac": round(float(warm), 4),
        "glare_frac": round(float(glare), 4),
        "dark_lamp": round(float(dark_lamp), 4),
        "v_mean": round(v_mean, 3),
    }


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    SELECTED_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Listing FASDD_CV neither images from Hugging Face (pool={POOL_LIMIT})...", flush=True)
    rel_paths = fetch_file_list(POOL_LIMIT)
    print(f"  Found {len(rel_paths)} candidate paths", flush=True)

    print(f"[2/4] Downloading {len(rel_paths)} images in parallel...", flush=True)
    downloaded: list[Path] = []
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(download_one, p) for p in rel_paths]
        for i, f in enumerate(as_completed(futs), 1):
            _, p = f.result()
            if p is not None:
                downloaded.append(p)
            if i % 100 == 0 or i == len(rel_paths):
                print(f"  Downloaded {len(downloaded)}/{i}", flush=True)

    print(f"[3/4] Scoring {len(downloaded)} images for Hard-Negative confusability...", flush=True)
    scored = []
    corrupt = 0
    too_small = 0
    for p in sorted(downloaded):
        img = cv2.imread(str(p))
        if img is None:
            corrupt += 1
            continue
        h, w = img.shape[:2]
        if min(h, w) < 160:
            too_small += 1
            continue
        info = score_hardness(img)
        scored.append({"path": p, "name": p.name, "w": w, "h": h, **info})

    print(f"  Valid={len(scored)}, corrupt={corrupt}, too_small={too_small}", flush=True)

    # Sort by hardness descending and pick top TARGET_COUNT
    scored.sort(key=lambda x: x["hardness"], reverse=True)
    selected = scored[:TARGET_COUNT]

    print(f"[4/4] Packing top {len(selected)} Hard Negatives -> {OUT_ZIP}...", flush=True)
    # Clean old selected files
    for old in SELECTED_DIR.glob("*"):
        old.unlink()

    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, item in enumerate(selected, 1):
            img = cv2.imread(str(item["path"]))
            h, w = img.shape[:2]
            if max(h, w) > MAX_SIDE:
                scale = MAX_SIDE / float(max(h, w))
                img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)

            out_name = f"ext_fasdd_hn_{idx:04d}.jpg"
            out_path = SELECTED_DIR / out_name
            cv2.imwrite(str(out_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            zf.write(out_path, arcname=f"images/{out_name}")

    zip_mb = OUT_ZIP.stat().st_size / (1024 * 1024)
    report = {
        "source": "HuggingFace amir-salar/test-dataset (FASDD_CV/neither)",
        "pool_downloaded": len(downloaded),
        "valid_candidates": len(scored),
        "selected_count": len(selected),
        "zip_path": str(OUT_ZIP),
        "zip_size_mb": round(zip_mb, 2),
        "hardness_stats": {
            "min": selected[-1]["hardness"] if selected else 0,
            "median": selected[len(selected) // 2]["hardness"] if selected else 0,
            "max": selected[0]["hardness"] if selected else 0,
        },
        "categories": {
            "high_warm_red_orange": sum(1 for x in selected if x["warm_frac"] >= 0.05),
            "high_led_glare": sum(1 for x in selected if x["glare_frac"] >= 0.03),
            "dark_indoor_lamp": sum(1 for x in selected if x["dark_lamp"] > 0.0),
        },
        "top10": [
            {k: v for k, v in x.items() if k != "path"} for x in selected[:10]
        ],
    }
    META_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=" * 65)
    print(f"DONE! Packed {len(selected)} external Hard Negatives -> {OUT_ZIP} ({zip_mb:.2f} MB)")
    print(f"Categories: {report['categories']}")
    print(f"Hardness range: min={report['hardness_stats']['min']}, med={report['hardness_stats']['median']}, max={report['hardness_stats']['max']}")
    print(f"Report saved to {META_OUT}")
    print("=" * 65)


if __name__ == "__main__":
    main()

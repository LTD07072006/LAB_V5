"""Tim anh CO LUA nhung KHONG CO NHAN (file .txt rong).

QA gate cu chi kiem tra nhan da co -> khong bao gio phat hien duoc "bo sot nhan".
Tool nay lam nguoc lai: quet cac anh nen (nhan rong), tim blob mau lua.

Dung:
    python tools/find_unlabeled_fire.py --split train
    python tools/find_unlabeled_fire.py            # ca 3 split
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("datasets/home-fire-dataset")
WARM_R, WARM_DB, WARM_DG = 170, 45, 10
LUM_MIN, CONTRAST_MIN, SAT_MIN = 90.0, 12.0, 0.30
MIN_BLOB_PX = 60          # blob lua nho nhat (pixel goc)
MAX_AREA_FRAC = 0.5       # blob qua lon -> nhieu la vat sang, khong phai lua nho


def fire_mask(arr: np.ndarray) -> np.ndarray:
    a = arr.astype(np.float32)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    lum = 0.299 * R + 0.587 * G + 0.114 * B
    mx, mn = a.max(axis=2), a.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0)
    warm = (R > WARM_R) & (R > B + WARM_DB) & (G > B + WARM_DG)
    return warm & (lum > LUM_MIN) & (sat > SAT_MIN)


def pool4(mask: np.ndarray) -> np.ndarray:
    """Gop 4x4 bang OR -> giu duoc blob vai pixel, giam 16 lan so pixel."""
    h, w = mask.shape
    h4, w4 = h // 4 * 4, w // 4 * 4
    return mask[:h4, :w4].reshape(h4 // 4, 4, w4 // 4, 4).any(axis=(1, 3))


def blobs(mask: np.ndarray, min_px: int):
    from scipy import ndimage
    lab, n = ndimage.label(mask)
    out = []
    for i in range(1, n + 1):
        m = lab == i
        a = int(m.sum())
        if a < min_px:
            continue
        ys, xs = np.nonzero(m)
        out.append({"area": a, "cx": int(xs.mean()), "cy": int(ys.mean()),
                    "y_max": int(ys.max())})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default=None, choices=["train", "val", "test"])
    ap.add_argument("--out", default="output/unlabeled_fire.csv")
    args = ap.parse_args()

    splits = [args.split] if args.split else ["train", "val", "test"]
    rows = []
    checked = 0
    for sp in splits:
        for f in sorted((ROOT / sp / "labels").glob("*.txt")):
            if f.read_text(encoding="utf-8").strip():
                continue                     # chi xet anh nen
            img = ROOT / sp / "images" / (f.stem + ".jpg")
            if not img.is_file():
                continue
            checked += 1
            if checked % 200 == 0:
                print(f"  ... {checked} anh nen", flush=True)
            im = Image.open(img).convert("RGB")
            W, H = im.size
            a = np.asarray(im)
            mx_, mn_ = a.max(2).astype(np.float32), a.min(2).astype(np.float32)
            if float(np.where(mx_ > 0, (mx_ - mn_) / np.maximum(mx_, 1), 0).mean()) < 0.05:
                continue                     # anh IR/xam: khong xet
            m = fire_mask(a)
            if not m.any():
                continue
            pm = pool4(m)
            bs = blobs(pm, max(3, MIN_BLOB_PX // 16))
            bs = [b for b in bs if (b["area"] * 16) / (W * H) < MAX_AREA_FRAC]
            if not bs:
                continue
            b = max(bs, key=lambda x: x["area"])
            area = b["area"] * 16
            rows.append({"split": sp, "stem": f.stem, "image": f"{sp}/{f.stem}.jpg",
                         "blob_px": area, "blob_pct": round(area / (W * H) * 100, 3),
                         "cx": round(b["cx"] * 4 / W, 4), "cy": round(b["cy"] * 4 / H, 4),
                         "W": W, "H": H, "n_blobs": len(bs)})

    rows.sort(key=lambda r: -r["blob_pct"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(args.out, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    print(f"da quet {checked} anh nen -> {len(rows)} anh CO blob giong lua nhung KHONG co nhan")
    print(f"-> {args.out}")
    for r in rows[:15]:
        print(f"   {r['image']:<24} blob {r['blob_px']:>5}px ({r['blob_pct']:.3f}% anh)")


if __name__ == "__main__":
    main()

"""Hieu chinh bo do "anh co lua nhung khong co nhan".

Doi chung:
  DUONG: 60 anh CO nhan lua -> phai phat hien duoc blob
  AM   : 60 anh NEN (khong co lua) -> khong duoc bao

Thu cac bo nguong khac nhau, chon bo co recall cao ma false-positive thap.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path("datasets/home-fire-dataset")
random.seed(0)


def pool4(m: np.ndarray) -> np.ndarray:
    h, w = m.shape
    h4, w4 = h // 4 * 4, w // 4 * 4
    return m[:h4, :w4].reshape(h4 // 4, 4, w4 // 4, 4).any(axis=(1, 3))


def detect(arr: np.ndarray, lum_min: float, contrast_min: float, sat_min: float,
           min_blob: int, max_pct: float):
    a = arr.astype(np.float32)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    lum = 0.299 * R + 0.587 * G + 0.114 * B
    mx, mn = a.max(axis=2), a.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0)

    h, w = lum.shape
    h4, w4 = h // 4 * 4, w // 4 * 4
    small = lum[:h4, :w4].reshape(h4 // 4, 4, w4 // 4, 4).mean(axis=(1, 3))
    k = 9
    pad = k // 2
    p = np.pad(small, pad, mode="edge")
    c = np.cumsum(np.cumsum(p, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)))
    hh, ww = small.shape
    bg = (c[k:k + hh, k:k + ww] - c[0:hh, k:k + ww]
          - c[k:k + hh, 0:ww] + c[0:hh, 0:ww]) / (k * k)
    con = np.zeros_like(lum)
    con[:h4, :w4] = np.repeat(np.repeat(small - bg, 4, axis=0), 4, axis=1)[:h4, :w4]

    warm = (R > 170) & (R > B + 45) & (G > B + 10)
    m = warm & (lum > lum_min) & (con > contrast_min) & (sat > sat_min)
    if not m.any():
        return 0, 0.0
    pm = pool4(m)
    lab, n = ndimage.label(pm)
    best_area, best_comp = 0, 0.0
    for i in range(1, n + 1):
        sel = lab == i
        area = int(sel.sum()) * 16
        if area < min_blob:
            continue
        if area / (h * w) > max_pct:
            continue
        ys, xs = np.nonzero(sel)
        bw = (xs.max() - xs.min() + 1) * 4
        bh = (ys.max() - ys.min() + 1) * 4
        comp = area / max(bw * bh, 1)
        if area > best_area:
            best_area, best_comp = area, comp
    return best_area, best_comp


def load(sp, stem):
    return np.asarray(Image.open(ROOT / sp / "images" / f"{stem}.jpg").convert("RGB"))


def main() -> None:
    pos = []
    for sp in ("train", "test"):
        for f in sorted((ROOT / sp / "labels").glob("*.txt")):
            if f.read_text(encoding="utf-8").strip():
                pos.append((sp, f.stem))
    pos = random.sample(pos, 60)

    neg = []
    for sp in ("train", "test"):
        for f in sorted((ROOT / sp / "labels").glob("*.txt")):
            if not f.read_text(encoding="utf-8").strip():
                neg.append((sp, f.stem))
    neg = random.sample(neg, 60)

    pos_imgs = [load(sp, st) for sp, st in pos]
    neg_imgs = [load(sp, st) for sp, st in neg]

    cfgs = [
        ("hien tai", 90, 12, 0.30, 60, 0.5),
        ("sat 0.40", 90, 12, 0.40, 60, 0.5),
        ("sat .40 + comp .5", 90, 12, 0.40, 60, 0.5),
        ("sat .40 lum 120", 120, 18, 0.40, 100, 0.02),
        ("sat .45 lum 140", 140, 20, 0.45, 150, 0.01),
        ("chat: sat .5", 150, 22, 0.50, 200, 0.01),
    ]
    print(f"{'bo nguong':<22}{'bat duoc /60':>14}{'bao nham /60':>14}")
    for name, lum, con, sat, mb, mx in cfgs:
        tp = sum(1 for a in pos_imgs if detect(a, lum, con, sat, mb, mx)[0] >= mb)
        fp = sum(1 for a in neg_imgs if detect(a, lum, con, sat, mb, mx)[0] >= mb)
        print(f"{name:<22}{tp:>14}{fp:>14}")


if __name__ == "__main__":
    main()

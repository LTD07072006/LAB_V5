"""Tim hard-negative: anh NEN (khong co lua) nhung co nguon sang manh.

Nhung anh nay la loai model hay nham la lua (den ban, den tuyp, cua so choi sang).
Dua chung vao train voi trong so cao hon de model hoc "sang khong phai lua".
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("datasets/home-fire-dataset")
OUT = Path("output/hard_negatives.json")
BRIGHT_LUM, BRIGHT_SAT = 215, 0.22


def bright_frac(path: Path) -> float:
    im = Image.open(path).convert("RGB")
    im = im.resize((im.width // 8, im.height // 8), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    lum = 0.299 * R + 0.587 * G + 0.114 * B
    mx, mn = a.max(axis=2), a.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0)
    return float(((lum > BRIGHT_LUM) & (sat < BRIGHT_SAT)).mean())


hits = []
for split in ("train", "val"):
    for f in sorted((ROOT / split / "labels").glob("*.txt")):
        if f.read_text(encoding="utf-8").strip():
            continue  # chi lay anh nen (nhan rong)
        img = ROOT / split / "images" / (f.stem + ".jpg")
        if not img.is_file():
            continue
        bf = bright_frac(img)
        if bf >= 0.03:
            hits.append({"split": split, "stem": f.stem, "bright_frac": round(bf, 4)})

hits.sort(key=lambda x: -x["bright_frac"])
OUT.write_text(json.dumps({
    "description": "Anh nen co nguon sang manh - hard negative cho train",
    "threshold_bright_frac": 0.03, "total": len(hits), "items": hits,
}, ensure_ascii=False, indent=2), encoding="utf-8")

print(f"quet xong -> {OUT}")
print(f"  {len(hits)} anh nen co nguon sang (bright_frac >= 0.03)")
for h in hits[:12]:
    print(f"    {h['split']}/{h['stem']:<14} bright={h['bright_frac']:.3f}")

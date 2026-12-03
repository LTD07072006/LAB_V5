"""Quy uoc "goc lua" thong nhat + do lech so voi nhan hien tai.

Quy uoc: goc lua = diem THAP NHAT (y lon nhat) cua pixel mau lua nam trong box.
Muc dich: loai bo tinh mo ho khi nhieu nguoi gan nhan khac nhau (vd lua lon
45% khung hinh thi "goc" nam o dau cung duoc).

Dung:
    python tools/rekeypoint.py --gold output/gold_100_fixed.json
    python tools/rekeypoint.py --split train --limit 500
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("datasets/home-fire-dataset")
WARM_R, WARM_DB, WARM_DG = 170, 45, 10


def lowest_fire_point(im: Image.Image, box, fallback=None):
    """Tra ve (x, y) la pixel mau lua thap nhat trong box, hoac None."""
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(im.width, x1), min(im.height, y1)
    if x1 <= x0 or y1 <= y0:
        return None
    a = np.asarray(im.crop((x0, y0, x1, y1)), dtype=np.float32)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    mask = (R > WARM_R) & (R > B + WARM_DB) & (G > B + WARM_DG)
    if mask.sum() < 10:
        return None
    ys, xs = np.nonzero(mask)
    k = int(np.argmax(ys))
    return float(x0 + xs[k]), float(y0 + ys[k])


def box_from_label(line):
    cx, cy, w, h = map(float, line[1:5])
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default=None)
    ap.add_argument("--split", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="output/rekeypoint_report.json")
    args = ap.parse_args()

    rows = []
    if args.gold:
        recs = [r for r in json.loads(Path(args.gold).read_text(encoding="utf-8"))["records"]
                if not r.get("excluded")]
        for r in recs:
            name = r["filename"]
            lines = [l.split() for l in
                     (ROOT / "test/labels" / (Path(name).stem + ".txt")).read_text().splitlines() if l.strip()]
            if not lines:
                continue
            im = Image.open(ROOT / "test/images" / name)
            bx = box_from_label(lines[0])
            bx = (bx[0] * im.width, bx[1] * im.height, bx[2] * im.width, bx[3] * im.height)
            got = lowest_fire_point(im, bx)
            if got is None:
                continue
            gx, gy = r["fire_base_px"]
            rows.append({"file": name,
                         "rule_px": [round(got[0], 1), round(got[1], 1)],
                         "gold_px": [round(gx, 1), round(gy, 1)],
                         "dist_px": round(((got[0] - gx) ** 2 + (got[1] - gy) ** 2) ** 0.5, 1)})
    else:
        for sp in ([args.split] if args.split else ["train"]):
            files = sorted((ROOT / sp / "labels").glob("*.txt"))
            if args.limit:
                files = files[: args.limit]
            for f in files:
                lines = [l.split() for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
                if not lines:
                    continue
                img = ROOT / sp / "images" / (f.stem + ".jpg")
                if not img.is_file():
                    continue
                im = Image.open(img)
                bx = box_from_label(lines[0])
                bx = (bx[0] * im.width, bx[1] * im.height, bx[2] * im.width, bx[3] * im.height)
                got = lowest_fire_point(im, bx)
                if got is None:
                    continue
                kx, ky = float(lines[0][5]) * im.width, float(lines[0][6]) * im.height
                rows.append({"file": f"{sp}/{f.stem}.jpg",
                             "rule_px": [round(got[0], 1), round(got[1], 1)],
                             "gold_px": [round(kx, 1), round(ky, 1)],
                             "dist_px": round(((got[0] - kx) ** 2 + (got[1] - ky) ** 2) ** 0.5, 1)})

    if not rows:
        print("khong co mau nao")
        return
    d = np.array([r["dist_px"] for r in rows])
    print(f"so mau: {len(rows)}")
    print(f"lech quy uoc vs nhan hien tai: median {np.median(d):.1f}px | "
          f"p75 {np.percentile(d,75):.1f} | p90 {np.percentile(d,90):.1f} | "
          f"<=10px: {(d<=10).mean()*100:.0f}%")
    Path(args.out).write_text(json.dumps({"n": len(rows), "median_px": float(np.median(d)),
                                          "p90_px": float(np.percentile(d, 90)),
                                          "within10_pct": float((d <= 10).mean() * 100),
                                          "rows": rows}, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()

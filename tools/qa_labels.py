"""QA gate cho nhan: kiem tra diem keypoint co nam tren vung mau lua khong.

Bat duoc dung loai loi nhu test_1093 (nhan chi vao day den trang tri).

Dung:
    python tools/qa_labels.py --split test --out output/qa_test.csv
    python tools/qa_labels.py --gold output/gold_100_fixed.json
"""
from __future__ import annotations

import argparse
import csv
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("datasets/home-fire-dataset")

WARM_R, WARM_DB, WARM_DG = 170, 45, 10
BRIGHT_LUM, BRIGHT_SAT = 215, 0.22


def patch_stats(im: Image.Image, x: float, y: float, half: int = 14) -> dict:
    W, H = im.size
    x0, y0 = max(0, int(x) - half), max(0, int(y) - half)
    x1, y1 = min(W, int(x) + half), min(H, int(y) + half)
    if x1 <= x0 or y1 <= y0:
        return {"warm": 0.0, "bright": 0.0, "lum": 0.0}
    a = np.asarray(im.crop((x0, y0, x1, y1)), dtype=np.float32)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    lum = 0.299 * R + 0.587 * G + 0.114 * B
    mx, mn = a.max(axis=2), a.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0)
    warm = ((R > WARM_R) & (R > B + WARM_DB) & (G > B + WARM_DG)).mean()
    bright = ((lum > BRIGHT_LUM) & (sat < BRIGHT_SAT)).mean()
    return {"warm": float(warm), "bright": float(bright), "lum": float(lum.mean())}


def nearby_warm(im: Image.Image, x: float, y: float, radius: int = 160) -> float:
    """Ti le pixel mau lua trong vung lan can (de biet co lua gan do khong)."""
    W, H = im.size
    x0, y0 = max(0, int(x) - radius), max(0, int(y) - radius)
    x1, y1 = min(W, int(x) + radius), min(H, int(y) + radius)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    a = np.asarray(im.crop((x0, y0, x1, y1)), dtype=np.float32)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    return float(((R > WARM_R) & (R > B + WARM_DB) & (G > B + WARM_DG)).mean())


def dist_to_warm(im: Image.Image, x: float, y: float) -> tuple[float, float]:
    """Khoang cach (px) tu diem (x,y) toi pixel mau lua gan nhat + ti le warm toan anh.

    Tinh o DO PHAN GIAI GOC roi moi gop 4x4 bang OR-pooling.
    (Ban cu resize bilinear 1/4 -> ngon lua vai pixel bi xoa mat -> bao sai "khong co lua".)
    """
    a = np.asarray(im, dtype=np.float32)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    mask = (R > WARM_R) & (R > B + WARM_DB) & (G > B + WARM_DG)
    frac = float(mask.mean())
    if not mask.any():
        return float("inf"), frac

    h, w = mask.shape
    h4, w4 = h // 4 * 4, w // 4 * 4
    pooled = mask[:h4, :w4].reshape(h4 // 4, 4, w4 // 4, 4).any(axis=(1, 3))
    ys, xs = np.nonzero(pooled)
    d = np.sqrt((xs - x / 4.0) ** 2 + (ys - y / 4.0) ** 2) * 4.0
    return float(d.min()), frac


def verdict(dpx: float, box_diag: float, bright: float, frac: float) -> tuple[str, str]:
    """Nguong theo KICH THUOC BOX, khong theo duong cheo anh.

    Keypoint nam o DAY ngon lua nen luon cach vung lua mot khoang ~chieu cao lua;
    do theo duong cheo anh se bao sai voi anh nho.
    """
    rel = dpx / box_diag if box_diag else 9.9
    if rel <= 0.6:
        return "ok", ""
    if bright > 0.5:
        return "nghi_nhan_vao_nguon_sang", f"cach lua {dpx:.0f}px ({rel:.1f} lan box), tai diem la vung trang sang"
    if rel <= 1.5:
        return "nghi_nhan_lech", f"cach lua {dpx:.0f}px ({rel:.1f} lan box)"
    return "nghi_khong_co_lua", f"cach lua {dpx:.0f}px ({rel:.1f} lan box), warm toan anh {frac:.4f}"


def box_diag(im_path: Path, W: int, H: int) -> float:
    lbl = im_path.parent.parent / "labels" / (im_path.stem + ".txt")
    if not lbl.is_file():
        return 0.0
    lines = [l.split() for l in lbl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not lines:
        return 0.0
    b = max(lines, key=lambda l: float(l[3]) * float(l[4]))
    w, h = float(b[3]) * W, float(b[4]) * H
    return float((w ** 2 + h ** 2) ** 0.5)


def check_one(im_path: Path, kx: float, ky: float) -> dict:
    im = Image.open(im_path).convert("RGB")
    W, H = im.size
    a0 = np.asarray(im.resize((160, 160), Image.BILINEAR), dtype=np.float32)
    mx0, mn0 = a0.max(axis=2), a0.min(axis=2)
    sat0 = np.where(mx0 > 0, (mx0 - mn0) / np.maximum(mx0, 1), 0)
    if float(sat0.mean()) < 0.05:
        return {"x": round(kx * W, 1), "y": round(ky * H, 1), "dist_warm_px": -1,
                "rel_pct": 0.0, "warm": 0.0, "bright": 0.0,
                "verdict": "bo_qua_anh_xam", "why": "anh hong ngoai/xam, khong kiem tra mau duoc"}
    x, y = kx * W, ky * H
    s = patch_stats(im, x, y)
    dpx, frac = dist_to_warm(im, x, y)
    bd = box_diag(im_path, W, H)
    v, why = verdict(dpx, bd, s["bright"], frac)
    return {"x": round(x, 1), "y": round(y, 1), "dist_warm_px": round(dpx, 1),
            "rel_pct": round(dpx / bd, 2) if bd else 0.0, "warm": round(s["warm"], 3),
            "bright": round(s["bright"], 3), "verdict": v, "why": why}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default=None, choices=["train", "val", "test"])
    ap.add_argument("--gold", default=None, help="file gold json (co records)")
    ap.add_argument("--out", default="output/qa_labels.csv")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    rows = []
    if args.gold:
        recs = json.loads(Path(args.gold).read_text(encoding="utf-8"))["records"]
        for r in recs:
            if r.get("excluded"):
                continue
            kx, ky = r["fire_base_norm"]
            res = check_one(ROOT / "test/images" / r["filename"], kx, ky)
            rows.append({"file": r["filename"], **res})
    else:
        splits = [args.split] if args.split else ["train", "val", "test"]
        for sp in splits:
            files = sorted((ROOT / sp / "labels").glob("*.txt"))
            if args.limit:
                files = files[: args.limit]
            for f in files:
                lines = [l.split() for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
                if not lines:
                    continue
                kx, ky = float(lines[0][5]), float(lines[0][6])
                img = ROOT / sp / "images" / (f.stem + ".jpg")
                if not img.is_file():
                    continue
                res = check_one(img, kx, ky)
                rows.append({"file": f"{sp}/{f.stem}.jpg", **res})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(out, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    from collections import Counter
    c = Counter(r["verdict"] for r in rows)
    print(f"da kiem {len(rows)} nhan -> {out}")
    for k, v in c.most_common():
        print(f"  {k:<30}{v:>6}")
    bad = [r for r in rows if r["verdict"] != "ok"]
    print(f"\n{len(bad)} nhan can duyet:")
    for r in bad[:25]:
        print(f"  {r['file']:<34} dist={r['dist_warm_px']:>7.0f}px ({r['rel_pct']:>5.2f}%) "
              f"bright={r['bright']:.2f}  {r['verdict']}")


if __name__ == "__main__":
    main()

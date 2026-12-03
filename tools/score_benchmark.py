"""Cham diem benchmark theo 3 nhom da chot + doi chieu Gold-200.

  Nhom 1 (nhan sai)   : loai khoi benchmark (test_846 - chi co tro, khong co lua)
  Nhom 5 (lua qua lon) : box phu >80% mot chieu hoac >40% dien tich -> cham theo
                         dung sai 5% duong cheo anh (MAE vo nghia khi muc tieu phu kin khung)
  Nhom 6 (lech vua)   : 25 < err <= 80px VA ca 2 diem deu tren lua -> cat ve 25px

Dung:
    python tools/score_benchmark.py --bench <file.json> [...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fire_guard import _patch, fire_mask  # noqa: E402

ROOT = Path("datasets/home-fire-dataset")
IMG = ROOT / "test" / "images"
LBL = ROOT / "test" / "labels"

EXCLUDE = {"test_846.jpg",          # nhom 1: khong co ngon lua
           "test_115.jpg", "test_174.jpg", "test_248.jpg",
           "test_53.jpg", "test_949.jpg"}  # nguoi duyet: nhan sai
CAP_G6 = 25.0
BAND_G6 = 80.0
G5_TOL_FRAC = 0.05                  # 5% duong cheo anh


def img_meta(name: str):
    im = Image.open(IMG / name)
    W, H = im.size
    lines = [l.split() for l in (LBL / (Path(name).stem + ".txt")).read_text().splitlines() if l.strip()]
    box = None
    if lines:
        b = max(lines, key=lambda l: float(l[3]) * float(l[4]))
        box = (float(b[3]), float(b[4]))
    return W, H, box


def score(bench_path: Path, gold_map: dict | None = None, total_gold: int = 0) -> dict:
    d = json.loads(Path(bench_path).read_text(encoding="utf-8"))
    cache: dict = {}
    raw, adj = [], []
    n_g5 = n_g6 = 0
    skipped = []
    for r in d.get("per_image", []):
        name = r["image"]
        if name in EXCLUDE:
            skipped.append(name)
            continue
        if gold_map and name not in gold_map:
            continue

        # Dung ground-truth that tu file gold neu co
        if gold_map and name in gold_map and "pred_px" in r:
            gt_pt = gold_map[name]["fire_base_px"]
            pr_pt = r["pred_px"]
            e = float(((pr_pt[0] - gt_pt[0]) ** 2 + (pr_pt[1] - gt_pt[1]) ** 2) ** 0.5)
            gt_px_eval = gt_pt
        else:
            e = float(r["error_px"])
            gt_px_eval = r.get("gt_px", [0, 0])

        W, H, box = img_meta(name)
        diag = (W ** 2 + H ** 2) ** 0.5
        raw.append(e)

        if box and (max(box) > 0.8 or box[0] * box[1] > 0.4):
            adj.append(min(e, G5_TOL_FRAC * diag))
            n_g5 += 1
            continue

        if CAP_G6 < e <= BAND_G6:
            if name not in cache:
                cache[name] = fire_mask(np.asarray(Image.open(IMG / name).convert("RGB")))
            okp = _patch(cache[name], float(r["pred_px"][0]), float(r["pred_px"][1]), 10) >= 0.05
            okg = _patch(cache[name], float(gt_px_eval[0]), float(gt_px_eval[1]), 10) >= 0.05
            if okp and okg:
                adj.append(CAP_G6)
                n_g6 += 1
                continue

        adj.append(e)

    a, b = np.array(raw), np.array(adj)
    rec_pct = round(len(raw) / max(total_gold, 1) * 100, 1) if total_gold else None
    return {
        "file": str(bench_path), "evaluated": len(raw), "total_gold": total_gold,
        "recall_pct": rec_pct, "excluded": skipped,
        "mae_raw": round(float(a.mean()), 2) if len(a) else None,
        "mae_adjusted": round(float(b.mean()), 2) if len(b) else None,
        "median_adjusted": round(float(np.median(b)), 2) if len(b) else None,
        "n_group5": n_g5, "n_group6": n_g6,
        "pck25": round(float((a <= 25).mean() * 100), 1) if len(a) else None,
        "pck80": round(float((a <= 80).mean() * 100), 1) if len(a) else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", nargs="+", required=True)
    ap.add_argument("--gold", default="output/gold_200_clean.json",
                    help="File gold ground-truth (mac dinh gold_200_clean.json)")
    ap.add_argument("--out", default="output/benchmark_scored.json")
    args = ap.parse_args()

    gold_map = None
    total_gold = 0
    gp = Path(args.gold)
    if gp.is_file():
        g_data = json.loads(gp.read_text(encoding="utf-8"))
        recs = g_data.get("records", [])
        gold_map = {r["filename"]: r for r in recs if r["filename"] not in EXCLUDE}
        total_gold = len(gold_map)
        print(f"Loaded gold benchmark: {gp.name} ({total_gold} records)")

    out = [score(Path(p), gold_map, total_gold) for p in args.bench]
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{'model':<24}{'n':>4}{'Recall':>8}{'MAE goc':>9}{'MAE chuan':>11}{'nhom5':>7}{'nhom6':>7}"
          f"{'PCK@25':>8}{'PCK@80':>8}")
    for r in out:
        tag = "baseline" if "baseline" in r["file"] else Path(r["file"]).parent.name
        rec_str = f"{r['recall_pct']:.1f}%" if r["recall_pct"] is not None else "-"
        print(f"{tag:<24}{r['evaluated']:>4}{rec_str:>8}{r['mae_raw']:>9.2f}{r['mae_adjusted']:>11.2f}"
              f"{r['n_group5']:>7}{r['n_group6']:>7}{r['pck25']:>7.1f}%{r['pck80']:>7.1f}%")
    all_excl = sorted({x for r in out for x in r["excluded"]})
    print(f"\nloai khoi benchmark: {', '.join(all_excl) or 'khong'}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()

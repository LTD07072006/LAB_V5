"""Test 2D Low-Confidence Unconfirmed Outlier Gate on Gold-200 V4+V3 cache."""
import json, math
from pathlib import Path
import numpy as np

rows = [json.loads(l) for l in Path("output/v4_dualview_gold200/gold200_v3_v4_cache.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

def best_of(cands):
    return max(cands, key=lambda c: c["conf"], default=None)

def summarize(name, errs, base_errs):
    fin = [e for e in errs if math.isfinite(e)]
    a = np.asarray(fin)
    rescued = sum(1 for b, e in zip(base_errs, errs) if b > 100.0 and e <= 100.0)
    new100 = sum(1 for b, e in zip(base_errs, errs) if b <= 100.0 and e > 100.0)
    print(
        f"{name:<48} | MAE={a.mean():6.2f}px | Med={np.median(a):5.2f}px | "
        f"@10={np.mean(a<=10)*100:5.1f}% | @25={np.mean(a<=25)*100:5.1f}% | "
        f">100={int((a>100).sum()):>2} | Resc={rescued} | New100={new100} | Rec={len(fin)}/{len(errs)}"
    )

e_base = []
e_v4_flip_rescue = []
e_v4_v3_rescue = []
changes_flip = []
changes_v3 = []

for r in rows:
    gt = tuple(r["gt_px"])
    v4f = r["v4_full"]
    v4l = r["v4_flip"]
    v3f = r["v3_full"]
    v3l = r["v3_flip"]

    b4 = best_of(v4f)
    eb = math.dist(b4["point"], gt) if b4 else math.inf
    e_base.append(eb)

    # Strategy 1 (Pure V4 Dual-View Gate):
    # Only override b4 if b4 is missing OR (b4.conf < 0.30 AND no flip4 match within 20px)
    # In that case, pick V4 flip if conf >= 0.35 (or consensus)
    p1 = b4["point"] if b4 else None
    if b4 is None or (b4["conf"] < 0.30 and not any(math.dist(b4["point"], c["point"]) <= 20.0 for c in v4l)):
        bl4 = best_of(v4l)
        if bl4 is not None and bl4["conf"] >= (0.35 if b4 is None else b4["conf"] + 0.15):
            p1 = bl4["point"]
    e1 = math.dist(p1, gt) if p1 is not None else math.inf
    e_v4_flip_rescue.append(e1)
    if abs(e1 - eb) > 1.0 or (math.isfinite(e1) != math.isfinite(eb)):
        changes_flip.append((r["filename"], round(eb, 1), round(e1, 1)))

    # Strategy 2 (V4 + V3 Dual-View Fallback on low-conf unconfirmed/missing):
    p2 = p1
    if b4 is None or (b4["conf"] < 0.30 and not any(math.dist(b4["point"], c["point"]) <= 20.0 for c in v4l)):
        # Check if V4 flip rescued it well with high conf; otherwise check V3 Dual-View consensus
        bl4 = best_of(v4l)
        if bl4 is not None and bl4["conf"] >= 0.40:
            p2 = bl4["point"]
        else:
            # Check V3 dual-view consensus (full+flip <= 15px, min_conf >= 0.30)
            v3_pairs = [
                (min(cf["conf"], cl["conf"]), (0.5*(cf["point"][0]+cl["point"][0]), 0.5*(cf["point"][1]+cl["point"][1])))
                for cf in v3f for cl in v3l
                if math.dist(cf["point"], cl["point"]) <= 15.0 and min(cf["conf"], cl["conf"]) >= 0.30
            ]
            if v3_pairs:
                v3_pairs.sort(reverse=True)
                p2 = v3_pairs[0][1]
    e2 = math.dist(p2, gt) if p2 is not None else math.inf
    e_v4_v3_rescue.append(e2)
    if abs(e2 - eb) > 1.0 or (math.isfinite(e2) != math.isfinite(eb)):
        changes_v3.append((r["filename"], round(eb, 1), round(e2, 1)))

summarize("V4 Single-View (full 768) Baseline", e_base, e_base)
summarize("V4 + Flip Low-Conf Gate (Pure V4)", e_v4_flip_rescue, e_base)
summarize("V4 + V3 Dual-View Low-Conf Gate", e_v4_v3_rescue, e_base)
print("Changes (Pure V4 Flip):", changes_flip)
print("Changes (V4 + V3 DV)  :", changes_v3)

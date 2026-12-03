import json, math
from pathlib import Path

print("=== 1. WORST 3D FRAMES IN temp_v4_768_test ===")
d = json.loads(Path("D:/LAB/SAM_Experiment/output/temp_v4_768_test/temporal_heldout_test.json").read_text(encoding="utf-8"))
for cam in ("camera", "camera_estimated"):
    print(f"\n[{cam}]")
    samples = d["cameras"][cam]["samples"]
    rows = []
    for s in samples:
        aft = s.get("after", {})
        bef = s.get("before", {})
        ae = aft.get("error_m")
        be = bef.get("error_m")
        rows.append((
            ae if ae is not None else -1.0,
            be if be is not None else -1.0,
            s.get("surface_group"),
            s.get("sample_id"),
            aft.get("decision"),
        ))
    rows.sort(reverse=True)
    for r in rows[:8]:
        print(f"  {r[3]:<24} grp={str(r[2]):<8} before={r[1]:.3f}m -> after={r[0]:.3f}m (dec={r[4]})")

print("\n=== 2. V4 >100px CASES ON GOLD-200 ===")
grows = [json.loads(l) for l in Path("output/v4_dualview_gold200/gold200_v3_v4_cache.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
for r in grows:
    gt = tuple(r["gt_px"])
    v4f = r["v4_full"]
    v4l = r["v4_flip"]
    v3f = r["v3_full"]
    b4 = max(v4f, key=lambda c: c["conf"], default=None)
    e4 = math.dist(b4["point"], gt) if b4 else math.inf
    if e4 > 100.0:
        best_v4_any = min([math.dist(c["point"], gt) for c in (v4f + v4l)], default=math.inf)
        best_v3_any = min([math.dist(c["point"], gt) for c in (v3f + r["v3_flip"])], default=math.inf)
        has_flip4 = any(math.dist(b4["point"], c["point"]) <= 15.0 for c in v4l) if b4 else False
        c4 = b4["conf"] if b4 else 0.0
        print(f"  {r['filename']:<14} e4={e4:6.1f}px (conf={c4:.2f}, flip4={str(has_flip4):<5}, n4f={len(v4f)}, n4l={len(v4l)}) | best_v4_any={best_v4_any:5.1f}px | best_v3_any={best_v3_any:5.1f}px")

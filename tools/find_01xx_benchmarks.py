import json
from pathlib import Path

root = Path("D:/LAB/SAM_Experiment/output")
hits = []
for p in sorted(root.rglob("*.json")):
    if p.stat().st_size > 25_000_000:
        continue
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        continue

    def walk(obj, prefix=""):
        if isinstance(obj, dict):
            if "mean_m" in obj and isinstance(obj["mean_m"], (int, float)) and 0.05 < obj["mean_m"] < 0.22:
                hits.append((
                    float(obj["mean_m"]),
                    obj.get("median_m"),
                    obj.get("p95_m"),
                    obj.get("valid"),
                    obj.get("total"),
                    str(p.relative_to(root)),
                    prefix,
                ))
            for k, v in obj.items():
                if k != "samples":
                    walk(v, f"{prefix}.{k}" if prefix else k)
        elif isinstance(obj, list):
            for idx, v in enumerate(obj):
                walk(v, f"{prefix}[{idx}]")

    walk(d)

hits.sort(key=lambda x: x[0])
print(f"Found {len(hits)} metrics with 0.05 < mean_m < 0.22:")
for h in hits[:40]:
    med = f"{h[1]:.3f}m" if isinstance(h[1], (int, float)) else str(h[1])
    p95 = f"{h[2]:.3f}m" if isinstance(h[2], (int, float)) else str(h[2])
    print(f"  mean={h[0]:.3f}m med={med} p95={p95} ({h[3]}/{h[4]}) | {h[5]} :: {h[6]}")

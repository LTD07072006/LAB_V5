import csv
import json
import math
from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parents[1]

with open(ROOT / "output/v4_large_error_rescue/tail49.csv", encoding="utf-8-sig") as f:
    tail49 = {r["image"]: r for r in csv.DictReader(f)}

with open(ROOT / "output/v4_ungated_tail_tile_audit/ungated_progress.jsonl", encoding="utf-8") as f:
    ungated_25 = {json.loads(line)["image"] for line in f}

retention_6 = ["val_356.jpg", "val_17.jpg", "val_569.jpg", "val_243.jpg", "val_689.jpg", "val_1279.jpg"]

val_features = joblib.load(ROOT / "output/v4_candidate_risk/validation768_features.joblib")
feat_by_name = {r["image"]: r for r in val_features}

remaining_18 = [img for img in tail49 if img not in ungated_25 and img not in retention_6]

print(f"Total remaining 18 images:")
print(f"{'Image':<14}{'V4 Err':>10}{'Oracle':>10}{'Options':>10}{'Changed':>10}{'Selected Source':>18}")
print("-" * 75)

for name in remaining_18:
    r = tail49[name]
    feat = feat_by_name.get(name, {})
    opts = feat.get("options", [])
    v4_err = float(r["v4_error_px"])
    ora_err = float(r["oracle_candidate_error_px"])
    chg = r["changed"]
    src = r["selected_source"]
    print(f"{name:<14}{v4_err:>8.1f}px{ora_err:>8.1f}px{len(opts):>10}{chg:>10}{src:>18}")

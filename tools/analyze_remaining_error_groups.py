import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

with open(ROOT / "output/v4_large_error_rescue/tail49.csv", encoding="utf-8-sig") as f:
    tail49 = list(csv.DictReader(f))

with open(ROOT / "output/v4_ungated_tail_tile_audit/ungated_progress.jsonl", encoding="utf-8") as f:
    ungated_25 = {json.loads(line)["image"] for line in f}

retention_6 = {"val_356.jpg", "val_17.jpg", "val_569.jpg", "val_243.jpg", "val_689.jpg", "val_1279.jpg"}

remaining = [r for r in tail49 if r["image"] not in ungated_25]

print(f"Tổng số ảnh còn lại: {len(remaining)} (49 - 25)")
print("-" * 80)
print(f"{'Image':<15}{'V4 Error':>10}{'Oracle Err':>12}{'Changed':>10}{'Group':>20}")
print("-" * 80)

for r in remaining:
    img = r["image"]
    v4_err = float(r["v4_error_px"])
    ora_err = float(r["oracle_candidate_error_px"])
    chg = r["changed"] == "True"
    
    if img in retention_6:
        grp = "Group 6 (Retention)"
    elif chg:
        grp = "Group Rescued/Changed"
    elif ora_err <= 100:
        grp = "Group 7/8 (Unchanged)"
    else:
        grp = "No candidate <=100"
        
    print(f"{img:<15}{v4_err:>8.1f}px{ora_err:>10.1f}px{str(chg):>10}{grp:>25}")

"""Dung lai nhan primary-box theo quy tac DUNG.

Quy tac cu (dang dung): chon box LON NHAT.
  -> Sai o 69/263 anh (26%): keypoint cua nguoi gan nam trong mot box KHAC,
     nen nhan sinh ra co keypoint nam NGOAI box cua no.

Quy tac moi: chon box CHUA keypoint (neu nhieu box cung chua thi lay box lon nhat
trong so do). Chi khi khong box nao chua keypoint moi fallback ve box lon nhat.

Dung: python tools/build_primary_kpbox.py
"""
from __future__ import annotations

import json
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path("datasets/home-fire-dataset")
OUT_ZIP = Path("yolo_pose_primary_labels_kpbox.zip")
SRC_ZIP = Path("yolo_pose_primary_labels_all6500.zip")


def inside(line, kx, ky) -> bool:
    cx, cy, w, h = map(float, line[1:5])
    return (cx - w / 2) <= kx <= (cx + w / 2) and (cy - h / 2) <= ky <= (cy + h / 2)


def pick(lines):
    """Tra ve (line duoc chon, ly_do)."""
    if len(lines) == 1:
        return lines[0], "single"
    kx, ky = float(lines[0][5]), float(lines[0][6])
    holders = [l for l in lines if inside(l, kx, ky)]
    if holders:
        best = max(holders, key=lambda l: float(l[3]) * float(l[4]))
        return best, "chua_keypoint" if len(holders) == 1 else "chua_keypoint_nhieu"
    best = max(lines, key=lambda l: float(l[3]) * float(l[4]))
    return best, "khong_box_nao_chua_kp"


def main() -> None:
    gold = None
    with zipfile.ZipFile(SRC_ZIP) as z:
        for n in z.namelist():
            if n.endswith("gold_standard_test_100.json"):
                gold = z.read(n)
                break

    reasons = Counter()
    changed = 0
    kp_outside_before = kp_outside_after = 0
    n_fire = 0

    with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as out:
        for split in ("train", "val", "test"):
            for f in sorted((ROOT / split / "labels").glob("*.txt")):
                lines = [l.split() for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
                lines = [l for l in lines if l[0] == "0" and len(l) >= 7]
                if not lines:
                    out.writestr(f"{split}/labels/{f.stem}.txt", "")
                    continue
                n_fire += 1
                chosen, why = pick(lines)
                reasons[why] += 1

                kx, ky = float(chosen[5]), float(chosen[6])
                if not inside(chosen, kx, ky):
                    kp_outside_after += 1
                # so voi quy tac cu
                old = max(lines, key=lambda l: float(l[3]) * float(l[4]))
                if not inside(old, float(old[5]), float(old[6])):
                    kp_outside_before += 1
                if old[1:5] != chosen[1:5]:
                    changed += 1

                txt = f"0 {chosen[1]} {chosen[2]} {chosen[3]} {chosen[4]} {chosen[5]} {chosen[6]} 1\n"
                out.writestr(f"{split}/labels/{f.stem}.txt", txt)
        if gold:
            out.writestr("gold_standard_test_100.json", gold)

    print(f"-> {OUT_ZIP} ({OUT_ZIP.stat().st_size/1024/1024:.2f} MB) | {n_fire} anh co lua")
    print(f"  box duoc chon khac quy tac cu: {changed} anh")
    for k, v in reasons.most_common():
        print(f"    {k:<28}{v}")
    print(f"\n  keypoint nam ngoai box cua chinh no:")
    print(f"    quy tac CU (box lon nhat) : {kp_outside_before}  ({kp_outside_before/n_fire*100:.1f}%)")
    print(f"    quy tac MOI (box chua kp) : {kp_outside_after}  ({kp_outside_after/n_fire*100:.1f}%)")


if __name__ == "__main__":
    main()

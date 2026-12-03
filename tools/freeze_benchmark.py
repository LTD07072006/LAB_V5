"""Dong bang benchmark — Giai doan 1.

Tao `benchmark/gold93_v1.json` bat bien tu `output/gold_100_clean.json`,
kem sha256 de phat hien moi thay doi sau nay.

Dung:
    python tools/freeze_benchmark.py            # tao (hoac bao da co)
    python tools/freeze_benchmark.py --verify   # kiem tra toan ven
    python tools/freeze_benchmark.py --force    # tao lai (ghi de) — chi khi that su muon doi benchmark
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

SRC = Path("output/gold_100_clean.json")
OUT_DIR = Path("benchmark")
OUT = OUT_DIR / "gold93_v1.json"
SHA = OUT_DIR / "gold93_v1.sha256"

# Ly do loai tung anh — ghi vao manifest de sau nay khong ai hoi lai
EXCLUDE_REASON = {
    "test_846.jpg": "chi con tro + khoi, khong co ngon lua nao",
    "test_115.jpg": "nguoi duyet: nhan sai",
    "test_174.jpg": "nguoi duyet: nhan sai",
    "test_248.jpg": "nguoi duyet: nhan sai (keypoint roi vao nguon sang)",
    "test_53.jpg":  "nguoi duyet: nhan sai (keypoint roi vao nguon sang)",
    "test_949.jpg": "nguoi duyet: nhan sai (keypoint roi vao nguon sang)",
    "test_411.jpg": "co 2 box lua -> mo ho 'ngam dam nao' (loai tu buoc loc test)",
}


def payload(recs: list[dict]) -> bytes:
    """JSON chuan hoa de bam — thu tu key co dinh, khong phu thuoc format."""
    canon = [{k: r[k] for k in sorted(r)} for r in recs]
    return json.dumps(canon, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def build(force: bool) -> None:
    if OUT.exists() and not force:
        print(f"da co {OUT} — dung --verify de kiem tra, --force de tao lai")
        verify()
        return

    src = json.loads(SRC.read_text(encoding="utf-8"))
    recs = sorted(src["records"], key=lambda r: r["filename"])
    excluded = sorted(set(src.get("excluded", [])) | set(EXCLUDE_REASON) - {None})
    digest = hashlib.sha256(payload(recs)).hexdigest()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "version": "gold93_v1",
        "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sha256": digest,
        "n": len(recs),
        "source": str(SRC),
        "rules": {
            "mae": "MAE tren 93 anh, ap dung nhom 5 (box >80% mot chieu / >40% dien tich "
                   "-> dung sai 5% duong cheo) va nhom 6 (25-80px, ca 2 diem tren lua -> cat 25px)",
            "recall": "Recall TINH TREN TOAN BO 93 anh, KHONG duoc loc bang guard",
            "guard": "guard chi la co canh bao rui ro (risk flag), khong duoc dung de giau ca kho",
        },
        "excluded": [{"file": k, "reason": v} for k, v in sorted(EXCLUDE_REASON.items())],
        "records": recs,
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    SHA.write_text(f"{digest}  {OUT.name}\n", encoding="utf-8")
    print(f"-> {OUT}  ({len(recs)} anh)")
    print(f"   sha256: {digest}")
    print(f"   loai: {len(excluded)} anh (xem 'excluded' trong file)")


def verify() -> bool:
    if not OUT.is_file():
        print(f"chua co {OUT}")
        return False
    data = json.loads(OUT.read_text(encoding="utf-8"))
    recs = data["records"]
    got = hashlib.sha256(payload(recs)).hexdigest()
    ok = got == data["sha256"]
    print(f"{OUT.name}: {len(recs)} anh")
    print(f"  sha256 luu   : {data['sha256']}")
    print(f"  sha256 tinh  : {got}")
    print(f"  ket qua      : {'TOAN VEN' if ok else 'DA BI SUA — benchmark khong con hop le'}")
    if SHA.is_file():
        print(f"  file .sha256 : {SHA.read_text(encoding='utf-8').strip()}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.verify:
        raise SystemExit(0 if verify() else 1)
    build(args.force)


if __name__ == "__main__":
    main()

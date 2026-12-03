"""Tim anh CO LUA nhung KHONG CO NHAN — bang chinh model, khong bang mau.

Ly do: da thu heuristic mau (xem tools/calibrate_unlabeled.py) -> khong tach duoc.
Bo nguong chat nhat van bao nham 6/60 va bo sot 20/60. Mau khong du.

Cach dung model: chay YOLO tren cac anh NEN (nhan rong). Anh nao model bat duoc
voi confidence cao ma nhan lai rong -> kha nang cao la thieu nhan.

CAN ultralytics (chay tren Kaggle hoac may co torch):
    python tools/triage_missing_labels.py --weights models/FireBase_YOLO26/best.pt \
        --split train --conf 0.5
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

ROOT = Path("datasets/home-fire-dataset")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="models/FireBase_YOLO26/best.pt")
    ap.add_argument("--split", default=None, choices=["train", "val", "test"])
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="output/missing_labels.csv")
    args = ap.parse_args()

    from ultralytics import YOLO  # import muon, chi khi chay that

    model = YOLO(args.weights)
    splits = [args.split] if args.split else ["train", "val", "test"]

    rows, checked = [], 0
    for sp in splits:
        for f in sorted((ROOT / sp / "labels").glob("*.txt")):
            if f.read_text(encoding="utf-8").strip():
                continue                       # chi xet anh nen
            img = ROOT / sp / "images" / (f.stem + ".jpg")
            if not img.is_file():
                continue
            checked += 1
            r = model.predict(source=str(img), conf=args.conf, imgsz=args.imgsz,
                              verbose=False)[0]
            if r.boxes is None or len(r.boxes) == 0:
                continue
            confs = r.boxes.conf.cpu().numpy()
            i = int(confs.argmax())
            kpt = None
            if r.keypoints is not None and len(r.keypoints.xy) > i:
                kp = r.keypoints.xy[i][0].cpu().numpy()
                kpt = [round(float(kp[0]), 1), round(float(kp[1]), 1)]
            rows.append({"split": sp, "stem": f.stem, "image": f"{sp}/{f.stem}.jpg",
                         "conf": round(float(confs[i]), 3),
                         "n_boxes": int(len(confs)), "kpt": kpt})

    rows.sort(key=lambda r: -r["conf"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(args.out, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    print(f"quet {checked} anh nen -> {len(rows)} anh model bat duoc (conf>={args.conf})")
    print(f"-> {args.out}")
    for r in rows[:15]:
        print(f"   {r['image']:<24} conf={r['conf']:.2f}  {r['n_boxes']} box  kpt={r['kpt']}")


if __name__ == "__main__":
    main()

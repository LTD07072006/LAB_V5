"""Compare distinct single-fire pose checkpoints on the same Gold-200 inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from ultralytics import YOLO, __version__

root = Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, help="Write results to a separate JSON file.")
parser.add_argument("--limit", type=int, choices=range(1, 201), metavar="N",
                    help="Check only the first N Gold-200 images. Requires --output.")
args = parser.parse_args()
if args.limit is not None and args.output is None:
    parser.error("--limit requires --output")
out = args.output or root / "output" / "flamefoot_checkpoint_benchmark.json"
out.parent.mkdir(parents=True, exist_ok=True)
gold = root / "output" / "gold_200_clean.json"
records = json.loads(gold.read_text(encoding="utf-8"))["records"]
assert len(records) == len({r["filename"] for r in records}) == 200
records = records[:args.limit]
images = [root / "datasets/home-fire-dataset/test/images" / r["filename"] for r in records]
assert all(p.is_file() for p in images)
targets = np.asarray([[r["fire_base_norm"][0] * r["width"], r["fire_base_norm"][1] * r["height"]] for r in records])
weights = {
    "V4 best": "kaggle_outputs/flamefoot-train/runs/v4_targeted/weights/best.pt",
    "V4 last": "kaggle_outputs/flamefoot-train/runs/v4_targeted/weights/last.pt",
    "V3 best": "kaggle_push/final3/runs/v3/weights/best.pt",
    "V3 last": "kaggle_push/final3/runs/v3/weights/last.pt",
    "Baseline best": "models/FireBase_YOLO26/best.pt",
    "Baseline last": "models/FireBase_YOLO26/training_runs/firebase_yolo26n_trained/weights/last.pt",
    "Primary run 1 best": "kaggle_push/final/runs/primary_v1/weights/best.pt",
    "Primary run 1 last": "kaggle_push/final/runs/primary_v1/weights/last.pt",
    "Primary run 2 best": "kaggle_push/final2/runs/primary_v1/weights/best.pt",
    "Primary run 2 last": "kaggle_push/final2/runs/primary_v1/weights/last.pt",
    "Kaggle older best": "models/FireBase_YOLO26/kaggle_best.pt",
}
report = {
    "dataset": str(gold.relative_to(root)), "gold_sha256": hashlib.sha256(gold.read_bytes()).hexdigest(),
    "images": len(images), "settings": {"imgsz": 768, "conf": .15, "iou": .7, "box_selection": "largest area",
    "guard": False, "device": "cpu", "rect": False, "batch": 8, "ultralytics": __version__, "torch": torch.__version__},
    "results": {},
}
torch.set_num_threads(4)
for name, path in weights.items():
    start = time.monotonic()
    print(f"START {name}", flush=True)
    try:
        model = YOLO(str(root / path))
        shape = model.model.yaml.get("kpt_shape")
        if model.task != "pose" or not shape or shape[0] != 1 or len(model.names) != 1:
            raise ValueError(f"Expected one class and one keypoint: {model.task}, {shape}, {model.names}")
        rows = []
        for offset in range(0, len(images), 8):
            preds = model.predict([str(p) for p in images[offset:offset+8]], imgsz=768, conf=.15,
                                  iou=.7, batch=8, rect=False, device="cpu", verbose=False)
            for i, p in enumerate(preds, offset):
                row = {"image": images[i].name, "gt_px": targets[i].tolist(), "error_px": None}
                if p.boxes is not None and len(p.boxes) and p.keypoints is not None:
                    boxes = p.boxes.xyxy.numpy()
                    j = int(np.argmax(np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)))
                    xy = p.keypoints.xy[j, 0].numpy()
                    if np.isfinite(xy).all():
                        row.update(error_px=float(np.linalg.norm(xy - targets[i])),
                                   pred_px=xy.tolist(), conf=float(p.boxes.conf[j]))
                rows.append(row)
        assert [r["image"] for r in rows] == [p.name for p in images]
        errs = np.array([r["error_px"] for r in rows if r["error_px"] is not None])
        n = len(errs)
        stats = {"weights": path, "detected": n, "missed": len(images)-n,
                 "mae_px": float(errs.mean()) if n else None,
                 "median_px": float(np.median(errs)) if n else None,
                 "p90_px": float(np.quantile(errs, .9)) if n else None}
        for threshold in (5, 10, 25, 50):
            hits = int((errs <= threshold).sum())
            stats[f"within_{threshold}px"] = hits
            stats[f"pck{threshold}_detected_pct"] = 100*hits/n if n else None
            stats[f"pck{threshold}_all_pct"] = 100*hits/len(images)
        stats["per_image"] = rows
        report["results"][name] = stats
        print(name, {k:v for k,v in stats.items() if k not in ("per_image","weights")}, round(time.monotonic()-start,1), flush=True)
    except Exception as exc:
        report["results"][name] = {"weights": path, "error": str(exc)}
        print(f"ERROR {name}: {exc!r}", flush=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

if any("error" in result for result in report["results"].values()):
    raise SystemExit(1)


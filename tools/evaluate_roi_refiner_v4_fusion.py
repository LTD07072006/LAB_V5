"""Select a conservative V4/ROI blend on train-stop, then evaluate validation."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from train_roi_refiner_v4_pilot import (COHORT, OUT, ROOT, ROIHeatmapDSNT,
                                        ROIDataset, load_cohort, predict)


ALPHAS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.60, 0.80, 1.0)
SEED = 20261112


def add_blends(rows):
    out = []
    for row in rows:
        v4 = np.asarray(row["v4"], dtype=float)
        roi = np.asarray(row["roi"], dtype=float)
        gt = np.asarray(row["gt"], dtype=float)
        item = dict(row)
        for alpha in ALPHAS:
            point = v4 + alpha * (roi-v4)
            item[f"error_{alpha:g}"] = float(np.linalg.norm(gt-point))
        out.append(item)
    return out


def metrics(rows, key, denominator):
    errors = [r[key] for r in rows]
    return {"n_scored": len(errors), "denominator": denominator,
            "mae_px": float(np.mean(errors)), "median_px": float(np.median(errors)),
            "p90_px": float(np.percentile(errors, 90)),
            "pck25": sum(x <= 25 for x in errors), "pck50": sum(x <= 50 for x in errors)}


def main():
    torch.set_num_threads(8)
    torch.manual_seed(SEED); random.seed(SEED); np.random.seed(SEED)
    cohort = load_cohort()
    train_rows = [r for r in cohort["train"] if r.get("point_supervision") and r.get("selected")]
    rng = random.Random(SEED); rng.shuffle(train_rows)
    n_stop = max(40, round(len(train_rows)*0.20))
    stop_rows = train_rows[:n_stop]
    batch_size = 32
    stop_loader = DataLoader(ROIDataset(stop_rows, "train"), batch_size=batch_size,
                             shuffle=False, num_workers=0)
    val_rows = cohort["validation"]
    val_loader = DataLoader(ROIDataset(val_rows, "validation"), batch_size=batch_size,
                            shuffle=False, num_workers=0)
    checkpoint = torch.load(OUT / "roi_heatmap_dsnt.pt", map_location="cpu", weights_only=False)
    model = ROIHeatmapDSNT()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    stop = add_blends(predict(model, stop_loader, torch.device("cpu")))
    val = add_blends(predict(model, val_loader, torch.device("cpu")))
    base_stop = metrics(stop, "error_0", len(stop_rows))
    eligible = []
    stop_grid = []
    for alpha in ALPHAS:
        m = metrics(stop, f"error_{alpha:g}", len(stop_rows))
        stop_grid.append({"alpha": alpha, **m})
        # The refiner may only be activated if it improves stop MAE and keeps
        # both threshold hit counts and the tail no worse than frozen V4.
        if (alpha > 0 and m["mae_px"] < base_stop["mae_px"]
                and m["pck25"] >= base_stop["pck25"]
                and m["pck50"] >= base_stop["pck50"]
                and m["p90_px"] <= base_stop["p90_px"]):
            eligible.append(alpha)
    locked_alpha = min(eligible, key=lambda a: metrics(stop, f"error_{a:g}", len(stop_rows))["mae_px"]) if eligible else 0.0
    val_baseline = metrics(val, "error_0", len(val_rows))
    val_direct = metrics(val, "error_1", len(val_rows))
    val_fused = metrics(val, f"error_{locked_alpha:g}", len(val_rows))
    report = {"protocol": "Frozen V4 and ROI checkpoint; blend alpha chosen on train-stop only with MAE/PCK25/PCK50/P90 guard; held-out validation evaluated once; Gold not read.",
              "checkpoint_epoch": checkpoint["best_epoch"], "train_stop_images": len(stop),
              "train_stop_baseline": base_stop, "train_stop_grid": stop_grid,
              "locked_alpha": locked_alpha,
              "validation": {"v4": val_baseline, "roi_direct": val_direct,
                             "v4_plus_roi_locked_blend": val_fused}}
    (OUT / "fusion_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

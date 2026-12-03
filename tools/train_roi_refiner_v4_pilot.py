"""Train an isolated ROI heatmap refiner on frozen V4 predictions.

This experiment does not modify or import any legacy FireGrounder/ROI model.
It consumes the frozen V4 visual cohort, trains only on its train split, uses
a deterministic train/stop split for checkpoint selection, then reports the
held-out validation cohort. The Gold split is never read.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "home-fire-dataset"
COHORT = ROOT / "output" / "v4_exif_corrected" / "cohort.json"
OUT = ROOT / "output" / "roi_refiner_v4_exif"
SEED = 20261112
IMAGE_SIZE = 224
HEATMAP_SIZE = 56
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def load_cohort():
    data = json.loads(COHORT.read_text(encoding="utf-8"))
    return data


def split_dir(split: str) -> str:
    return {"validation": "val", "gold": "test"}.get(split, split)


def crop_geometry(row, width, height):
    selected = row.get("selected")
    if not selected:
        return None
    x0, y0, x1, y1 = selected["box"]
    px, py = selected["point"]
    side = max(x1 - x0, y1 - y0, 12.0) * 3.0
    side = min(side, max(width, height) * 1.5)
    return (px - side / 2, py - side / 2, side, px, py)


def crop_roi(image: Image.Image, geom):
    left, top, side, _, _ = geom
    # Pillow pads beyond the image boundary; the square ROI remains centered
    # on the frozen V4 point and has an unambiguous inverse coordinate map.
    return image.crop((round(left), round(top), round(left + side), round(top + side)))


def norm_tensor(image: Image.Image):
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)
    array = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    tensor = torch.from_numpy(array).permute(2, 0, 1).float().div_(255.)
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    return (tensor - mean) / std


class ROIDataset(Dataset):
    def __init__(self, rows, split, augment=False):
        self.split = split
        self.augment = augment
        self.rows = [r for r in rows if r.get("selected") is not None and r.get("gt_px") is not None]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = DATA / split_dir(self.split) / "images" / row["image"]
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            width, height = image.size
            geom = crop_geometry(row, width, height)
            roi = crop_roi(image, geom)
        left, top, side, px, py = geom
        gx, gy = row["gt_px"]
        target = torch.tensor([(gx - left) / side, (gy - top) / side], dtype=torch.float32)
        if self.augment:
            if random.random() < 0.5:
                roi = ImageOps.mirror(roi)
                target[0] = 1.0 - target[0]
            if random.random() < 0.8:
                roi = ImageEnhance.Brightness(roi).enhance(random.uniform(0.85, 1.15))
                roi = ImageEnhance.Contrast(roi).enhance(random.uniform(0.85, 1.15))
                roi = ImageEnhance.Color(roi).enhance(random.uniform(0.85, 1.15))
        return norm_tensor(roi), target, torch.tensor([gx, gy, px, py, left, top, side]), row["image"]


def conv_block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class ROIHeatmapDSNT(nn.Module):
    """ImageNet ResNet18 spatial features with a light FPN heatmap decoder."""
    def __init__(self):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1, self.layer2 = backbone.layer1, backbone.layer2
        self.layer3, self.layer4 = backbone.layer3, backbone.layer4
        self.lat1 = nn.Conv2d(64, 64, 1)
        self.lat2 = nn.Conv2d(128, 64, 1)
        self.lat3 = nn.Conv2d(256, 64, 1)
        self.lat4 = nn.Conv2d(512, 64, 1)
        self.decode = nn.Sequential(conv_block(256, 128), conv_block(128, 64),
                                     nn.Conv2d(64, 1, 1))
        # The point-labelled train cohort is small. Freeze ImageNet features in
        # this first pilot so the ablation measures the ROI heatmap decoder,
        # rather than letting a large backbone overfit 213 fit images.
        self.trunk = (self.stem, self.layer1, self.layer2, self.layer3, self.layer4)
        for module in self.trunk:
            module.requires_grad_(False)
            module.eval()

    def train(self, mode=True):
        super().train(mode)
        for module in self.trunk:
            module.eval()
        return self

    def forward(self, x):
        with torch.no_grad():
            x = self.stem(x)
            f1 = self.layer1(x)  # 56 x 56
            f2 = self.layer2(f1)  # 28 x 28
            f3 = self.layer3(f2)  # 14 x 14
            f4 = self.layer4(f3)  # 7 x 7
        size = (HEATMAP_SIZE, HEATMAP_SIZE)
        features = [F.interpolate(layer(feat), size=size, mode="bilinear", align_corners=False)
                    for layer, feat in ((self.lat1, f1), (self.lat2, f2),
                                        (self.lat3, f3), (self.lat4, f4))]
        return self.decode(torch.cat(features, dim=1))


def dsnt(logits, temperature=0.08):
    b, _, h, w = logits.shape
    probs = torch.softmax(logits.flatten(1) / temperature, dim=1).view(b, h, w)
    xs = torch.linspace(0.0, 1.0, w, device=logits.device)
    ys = torch.linspace(0.0, 1.0, h, device=logits.device)
    x = (probs.sum(dim=1) * xs).sum(dim=1)
    y = (probs.sum(dim=2) * ys).sum(dim=1)
    return torch.stack((x, y), dim=1)


def gaussian_target(points, h=HEATMAP_SIZE, w=HEATMAP_SIZE, sigma=1.5):
    ys = torch.arange(h, device=points.device, dtype=points.dtype).view(1, h, 1)
    xs = torch.arange(w, device=points.device, dtype=points.dtype).view(1, 1, w)
    cx = points[:, 0].clamp(0, 1) * (w - 1)
    cy = points[:, 1].clamp(0, 1) * (h - 1)
    return torch.exp(-((xs-cx[:, None, None])**2 + (ys-cy[:, None, None])**2) / (2*sigma*sigma))


def loss_for(logits, target):
    coord = dsnt(logits)
    heat = torch.sigmoid(logits[:, 0])
    heat_loss = F.mse_loss(heat, gaussian_target(target))
    point_loss = F.smooth_l1_loss(coord, target, beta=0.025)
    return heat_loss + 4.0 * point_loss, heat_loss.detach(), point_loss.detach()


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    rows = []
    for images, target, meta, names in loader:
        images = images.to(device)
        pred = dsnt(model(images)).cpu().numpy()
        meta = meta.numpy()
        for name, p, m in zip(names, pred, meta):
            gx, gy, v4x, v4y, left, top, side = m.tolist()
            rx, ry = left + float(p[0]) * side, top + float(p[1]) * side
            rows.append({"image": name, "gt": [gx, gy], "v4": [v4x, v4y],
                         "roi": [rx, ry], "v4_error": math.dist((gx, gy), (v4x, v4y)),
                         "roi_error": math.dist((gx, gy), (rx, ry))})
    return rows


def metrics(rows, point_key, denominator):
    errors = [r[f"{point_key}_error"] for r in rows]
    return {"n_scored": len(errors), "denominator": denominator,
            "coverage": len(errors) / denominator if denominator else 0.0,
            "mae_px": float(np.mean(errors)) if errors else None,
            "median_px": float(np.median(errors)) if errors else None,
            "p90_px": float(np.percentile(errors, 90)) if errors else None,
            "pck25": sum(e <= 25 for e in errors), "pck50": sum(e <= 50 for e in errors)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(min(8, max(1, torch.get_num_threads())))
    device = torch.device(args.device)
    OUT.mkdir(parents=True, exist_ok=True)
    cohort = load_cohort()
    train_rows = [r for r in cohort["train"] if r.get("point_supervision") and r.get("selected")]
    rng = random.Random(args.seed)
    rng.shuffle(train_rows)
    n_stop = max(40, round(len(train_rows) * 0.20))
    stop_rows, fit_rows = train_rows[:n_stop], train_rows[n_stop:]
    train_loader = DataLoader(ROIDataset(fit_rows, "train", augment=True), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.workers, pin_memory=device.type == "cuda")
    stop_loader = DataLoader(ROIDataset(stop_rows, "train"), batch_size=args.batch_size,
                             shuffle=False, num_workers=args.workers)
    model = ROIHeatmapDSNT().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    best = float("inf"); best_epoch = 0; best_state = None; stale = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for images, target, _, _ in train_loader:
            images, target = images.to(device), target.to(device)
            # Out-of-ROI targets are prevented by the generous 3x box crop;
            # keep a guard to avoid silently training on clamped coordinates.
            valid = ((target >= 0.0) & (target <= 1.0)).all(dim=1)
            if not valid.any():
                continue
            logits = model(images[valid])
            loss, _, _ = loss_for(logits, target[valid])
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step(); losses.append(float(loss.detach()))
        stop_pred = predict(model, stop_loader, device)
        stop_mae = float(np.mean([r["roi_error"] for r in stop_pred]))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "stop_mae_px": stop_mae})
        if stop_mae < best:
            best, best_epoch, stale = stop_mae, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        print(f"epoch {epoch:02d}: loss={np.mean(losses):.5f} stop_mae={stop_mae:.2f} best={best:.2f}@{best_epoch}", flush=True)
        if stale >= 7:
            break
    if best_state is None:
        raise RuntimeError("No valid checkpoint was selected")
    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "seed": args.seed, "best_epoch": best_epoch,
                "heatmap_size": HEATMAP_SIZE, "image_size": IMAGE_SIZE,
                "cohort": str(COHORT.relative_to(ROOT))}, OUT / "roi_heatmap_dsnt.pt")
    validation_rows = cohort["validation"]
    val_loader = DataLoader(ROIDataset(validation_rows, "validation"), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers)
    val_predictions = predict(model, val_loader, device)
    report = {"protocol": "Frozen V4 boxes/points; train-only ROI heatmap DSNT; checkpoint chosen by train-stop; validation evaluated once; Gold not read.",
              "seed": args.seed, "fit_images": len(fit_rows), "stop_images": len(stop_rows),
              "best_epoch": best_epoch, "train_stop_mae_px": best,
              "validation": {"v4": metrics(val_predictions, "v4", len(validation_rows)),
                             "roi_refined": metrics(val_predictions, "roi", len(validation_rows))},
              "history": history}
    (OUT / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (OUT / "per_image.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=("image", "gt", "v4", "roi", "v4_error", "roi_error"))
        writer.writeheader(); writer.writerows(val_predictions)
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2), flush=True)


if __name__ == "__main__":
    main()

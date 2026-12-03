"""Fixed-box DINOv3 ranking and spatial heatmap/offset benchmark."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F

from benchmark_v4_crop_selector import features, measure
from collect_v4_crop_views import SPLITS, read

ENCODER = "vit_small_patch16_dinov3.lvd1689m"
SIZE, GRID, SEED = 256, 32, 20261106
RANK_MARGINS = (0., .15, .30, .60)


def local(point, row):
    x0, y0, x1, y1 = row["crop_bounds"]
    return ((point[0]-x0)/(x1-x0), (point[1]-y0)/(y1-y0))


def original(point, row):
    x0, y0, x1, y1 = row["crop_bounds"]
    return (point[0]*(x1-x0)+x0, point[1]*(y1-y0)+y0)


def reference(row):
    name = row["reference_name"]
    return name, row["options"][name]["point"]


@torch.no_grad()
def encode(data, splits, device):
    import timm

    encoder = timm.create_model(ENCODER, pretrained=True, img_size=SIZE)
    encoder.to(device)
    encoder.eval()
    flat = []
    for name, rows in splits.items():
        for row in rows:
            if row["selected"]:
                row["index"] = len(flat)
                flat.append((data / SPLITS[name] / "images" / row["image"], row["crop_bounds"]))
    rgb, maps = [], []
    mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
    for start in range(0, len(flat), 16):
        batch = []
        for path, crop in flat[start:start+16]:
            with Image.open(path) as image:
                upright = ImageOps.exif_transpose(image)
                x0, y0, x1, y1 = crop
                if not (0 <= x0 < x1 <= upright.width and 0 <= y0 < y1 <= upright.height):
                    raise ValueError(f"Invalid upright crop for {path.name}: {crop}, image size {upright.size}")
                batch.append(np.asarray(upright.convert("RGB").crop(crop).resize((SIZE, SIZE), Image.Resampling.BICUBIC)))
        rgb_batch = torch.from_numpy(np.stack(batch)).to(device).permute(0, 3, 1, 2).contiguous()
        normalized = (rgb_batch.float()/255.-mean)/std
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda", dtype=torch.float16):
            tokens = encoder.forward_features(normalized)[:, encoder.num_prefix_tokens:]
        side = SIZE // 16
        if tokens.shape[1] != side*side or not torch.isfinite(tokens).all():
            raise ValueError(f"Unexpected encoder features: {tokens.shape}")
        maps.append(tokens.transpose(1, 2).reshape(len(batch), -1, side, side).half())
        rgb.append(rgb_batch)
        if start % 128 == 0 or start+len(batch) == len(flat):
            print(f"DINOv3 crops {start+len(batch)}/{len(flat)}", flush=True)
    return torch.cat(rgb), torch.cat(maps)


def descriptors(rows, maps):
    for row in rows:
        if not row["selected"]:
            continue
        options = row["options"]
        embedding = maps[row["index"]].float().unsqueeze(0)
        smooth = F.avg_pool2d(embedding, 3, stride=1, padding=1, count_include_pad=False)
        points = [local(candidate["point"], row) for candidate in options.values()]
        grid = (torch.tensor(points, device=maps.device).reshape(1, 1, -1, 2)*2 - 1)
        around = [F.grid_sample(m, grid, padding_mode="border", align_corners=False)[0, :, 0].T
                  for m in (embedding, smooth)]
        row["geometry"] = torch.tensor([features(row, name, item) for name, item in options.items()],
                                       device=maps.device, dtype=torch.float32)
        row["visual"] = torch.cat([F.normalize(z, dim=1) * math.sqrt(z.shape[1]) for z in around], dim=1)


def ranking_head(train, visual):
    inputs, better, worse, weights = [], [], [], []
    for row in train:
        if not (row["selected"] and row["point_supervision"]):
            continue
        errors = [math.dist(row["gt_px"], c["point"]) for c in row["options"].values()]
        pairs = []
        for a, b in itertools.combinations(range(len(errors)), 2):
            if abs(errors[a]-errors[b]) < 2:
                continue
            lo, hi = sorted((a, b), key=errors.__getitem__)
            weight = 1 + 2*sum(errors[lo] <= t < errors[hi] for t in (25, 50))
            pairs.append((lo, hi, weight))
        if not pairs:
            continue
        offset = sum(len(batch) for batch in inputs)
        inputs.append(rank_inputs(row, visual))
        mass = sum(pair[2] for pair in pairs)
        for lo, hi, weight in pairs:
            better.append(offset+lo)
            worse.append(offset+hi)
            weights.append(weight/mass)
    matrix = torch.cat(inputs)
    mean = matrix.mean(dim=0)
    scale = matrix.std(dim=0, unbiased=False).clamp_min(.1)
    matrix = (matrix-mean)/scale
    device = matrix.device
    pairs = torch.tensor(list(zip(better, worse)), device=device)
    weights = torch.tensor(weights, device=device)
    torch.manual_seed(SEED)
    model = nn.Sequential(nn.Linear(matrix.shape[1], 48), nn.LayerNorm(48), nn.SiLU(), nn.Dropout(.25),
                          nn.Linear(48, 1)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.05)
    for _ in range(30):
        for idx in torch.randperm(len(pairs), device=device).split(128):
            a, b = pairs[idx].unbind(1)
            diff = (model(matrix[a])-model(matrix[b])).squeeze(1)
            loss = (F.softplus(-diff)*weights[idx]).sum()/weights[idx].sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    model.eval()
    return model, mean, scale, {"pairs": len(pairs), "candidate_examples": len(matrix)}


def rank_inputs(row, visual):
    return torch.cat((row["geometry"], row["visual"]), dim=1) if visual else row["geometry"]


@torch.no_grad()
def rank_scores(rows, state, visual):
    model, mean, scale, _ = state
    for row in rows:
        if row["selected"]:
            scores = model((rank_inputs(row, visual)-mean)/scale).view(-1).tolist()
            row["scores"] = dict(zip(row["options"], scores))


def rank_pick(row, margin):
    current = row["reference_name"]
    scores = row["scores"]
    winner = max(scores, key=scores.get)
    name = winner if scores[winner] - scores[current] > margin else current
    return name, row["options"][name]["point"]


def validation_rule(rows):
    base = measure(rows, reference)["metrics"]
    trial = [{"margin": m, "metrics": measure(rows, lambda r: rank_pick(r, m))["metrics"]} for m in RANK_MARGINS]
    def key(metric):
        return (metric["median_px"], -metric["within25"], -metric["within50"], metric["p90_px"])
    good = [r for r in trial if key(r["metrics"]) < key(base) and r["metrics"]["p90_px"] <= base["p90_px"]
            and all(r["metrics"][f"within{t}"] >= base[f"within{t}"] for t in (25, 50))]
    lock = min(good, key=lambda r: key(r["metrics"]))["margin"] if good else None
    diagnostic = min(trial, key=lambda r: key(r["metrics"]))["margin"]
    return {"grid": trial, "lock": lock, "diagnostic": diagnostic}


def block(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=stride, padding=1),
                         nn.GroupNorm(4, cout), nn.SiLU())


class SpatialHead(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.rgb = nn.Sequential(block(3, 16, 2), block(16, 24, 2))
        self.dino = nn.Sequential(nn.Conv2d(channels, 32, 1), nn.GroupNorm(4, 32), nn.SiLU())
        self.fuse = nn.Sequential(block(56, 48), block(48, 48))
        self.heat = nn.Conv2d(48, 1, 1)
        self.fine = nn.Sequential(block(72, 32), nn.Conv2d(32, 2, 1))
        self.contact = nn.Conv2d(48, 1, 1)
        self.visibility = nn.Linear(48, 1)

    def forward(self, rgb, dino):
        fine = self.rgb(rgb.float()/127.5-1.)
        coarse = F.avg_pool2d(fine, 2)
        visual = F.interpolate(self.dino(dino.float()), size=coarse.shape[-2:], mode="bilinear", align_corners=False)
        spatial = self.fuse(torch.cat((coarse, visual), dim=1))
        context = F.interpolate(spatial, size=fine.shape[-2:], mode="bilinear", align_corners=False)
        offset = F.avg_pool2d(self.fine(torch.cat((fine, context), dim=1)), 2).tanh()*2
        return (self.heat(spatial)[:, 0], offset, self.contact(spatial)[:, 0],
                self.visibility(spatial.mean((2, 3))).squeeze(1))


def targets(rows, annotations, device):
    points, use, masks, visibility = [], [], [], []
    for row in rows:
        xy = local(row["gt_px"], row)
        points.append(xy)
        use.append(row["point_supervision"] and all(0 <= v < 1 for v in xy))
        status, rect, *_ = annotations.get(row["image"], ("ambiguous", None))
        visibility.append({"visible": 1, "occluded": 0}.get(status, -1))
        masks.append([v/100 for v in rect] if rect else [0, 0, 0, 0])
    return (torch.tensor(points, device=device), torch.tensor(use, device=device),
            torch.tensor(masks, device=device, dtype=torch.float32), torch.tensor(visibility, device=device))


def spatial_loss(output, points, valid, regions, visibility, auxiliary):
    heat, offsets, contact, visible = output
    axis = torch.arange(GRID, device=heat.device, dtype=heat.dtype)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    grid = torch.stack((xx, yy))[None]
    delta = points[:, :, None, None]*GRID - .5 - grid
    gaussian = (-delta.square().sum(dim=1)/2.0).flatten(1).softmax(dim=1)
    heat_ce = -(heat.flatten(1).log_softmax(dim=1) * gaussian).sum(dim=1)
    near = (delta.abs() <= 1.5).all(dim=1)
    offset_loss = F.smooth_l1_loss(offsets, delta.clamp(-2, 2), reduction="none").sum(1)
    offset_loss = (offset_loss*near).sum((1, 2))/near.sum((1, 2)).clamp_min(1)
    loss = ((heat_ce + .5*offset_loss)*valid).sum()/valid.sum().clamp_min(1)
    if auxiliary:
        known, shown = visibility >= 0, visibility == 1
        loss += .15*(F.binary_cross_entropy_with_logits(visible, visibility.clamp_min(0).float(),
                                                      reduction="none")*known).sum()/known.sum().clamp_min(1)
        if shown.any():
            x0, y0, x1, y1 = regions[shown, :, None, None].unbind(1)
            u, v = (xx+.5)/GRID, (yy+.5)/GRID
            mask = ((u >= x0) & (u <= x1) & (v >= y0) & (v <= y1)).float()
            pixels = F.binary_cross_entropy_with_logits(contact[shown], mask, reduction="none")
            positive = (pixels*mask).sum((1, 2))/mask.sum((1, 2)).clamp_min(1)
            negative = (pixels*(1-mask)).sum((1, 2))/(1-mask).sum((1, 2)).clamp_min(1)
            loss += .30*(positive+negative).mean()
    return loss


def train_spatial(rows, rgb, maps, annotations, auxiliary, epochs):
    device = maps.device
    usable = [r for r in rows if r["selected"]]
    indices = torch.tensor([r["index"] for r in usable], device=device)
    xy, mask, rect, visibility = targets(usable, annotations, device)
    torch.manual_seed(SEED)
    model = SpatialHead(maps.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.0001)
    for epoch in range(epochs):
        total = 0.
        for batch in torch.randperm(len(indices), device=device).split(16):
            ids = indices[batch]
            flip = bool(torch.rand((), device=device) < .5)
            image, embedding, point, region = rgb[ids], maps[ids], xy[batch], rect[batch]
            if flip:
                image, embedding = image.flip((-1,)), embedding.flip((-1,))
                point = torch.stack((1-point[:, 0], point[:, 1]), dim=1)
                region = torch.stack((1-region[:, 2], region[:, 1], 1-region[:, 0], region[:, 3]), dim=1)
            loss = spatial_loss(model(image, embedding), point, mask[batch], region, visibility[batch], auxiliary)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            total += float(loss.detach())*len(batch)
        schedule.step()
        if (epoch+1) % 10 == 0 or epoch+1 == epochs:
            print(f"Spatial auxiliary={auxiliary} epoch {epoch+1}/{epochs} loss={total/len(indices):.4f}", flush=True)
    model.eval()
    return model, {"point_targets": int(mask.sum()), "visible_annotations": int((visibility == 1).sum()),
                   "occluded_annotations": int((visibility == 0).sum())}


@torch.no_grad()
def decode(rows, model, rgb, maps, name, annotations):
    usable = [r for r in rows if r["selected"]]
    status_metrics = []
    for start in range(0, len(usable), 16):
        batch = usable[start:start+16]
        ids = [r["index"] for r in batch]
        heat, offset, contact, visible = model(rgb[ids], maps[ids])
        maxima = heat == F.max_pool2d(heat[:, None], 5, stride=1, padding=2)[:, 0]
        indices = heat.masked_fill(~maxima, -torch.inf).flatten(1).topk(3).indices
        for i, row in enumerate(batch):
            points = []
            for ind in indices[i].tolist():
                y, x = divmod(ind, GRID)
                if maxima[i, y, x]:
                    dx, dy = offset[i, :, y, x].tolist()
                    p = (max(0., min(1., (x+.5+dx)/GRID)), max(0., min(1., (y+.5+dy)/GRID)))
                    points.append(original(p, row))
            row[name] = points
            status, rect, *_ = annotations.get(row["image"], ("ambiguous", None))
            if status != "ambiguous":
                sample = {"image": row["image"], "status": status, "p_visible": float(visible[i].sigmoid())}
                if rect:
                    x0, y0, x1, y1 = [v/100 for v in rect]
                    axis = (torch.arange(GRID, device=heat.device)+.5)/GRID
                    truth = (axis[None, :] >= x0) & (axis[None, :] <= x1) & (axis[:, None] >= y0) & (axis[:, None] <= y1)
                    predicted = contact[i] >= 0
                    sample["contact_iou"] = float((truth & predicted).sum()/(truth | predicted).sum().clamp_min(1))
                status_metrics.append(sample)
    return status_metrics


def oracle(row, method=None):
    options = [(name, candidate["point"]) for name, candidate in row["options"].items()]
    if method:
        options += [(method, point) for point in row[method]]
    return min(options, key=lambda pair: math.dist(row["gt_px"], pair[1]))


def added_hits(rows, method, threshold):
    return [r["image"] for r in rows if r["selected"]
            and math.dist(oracle(r)[1], r["gt_px"]) > threshold >= math.dist(oracle(r, method)[1], r["gt_px"])]


def serial_state(model):
    return {key: value.detach().cpu() for key, value in model.state_dict().items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "annotations", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    splits = read(args.cohort)
    annotations = read(args.annotations)["annotations"]
    train, gold = splits["train"], splits["gold"]
    val = [r for r in splits["validation"] if r["point_supervision"]]
    assert len(gold) == 200 and len(val) == 403
    for name in ("train", "validation"):
        print("annotations", name, Counter(annotations[r["image"]][0] for r in splits[name] if r["image"] in annotations), flush=True)
    rgb, maps = encode(args.data, splits, device)
    for rows in (train, val, gold):
        descriptors(rows, maps)
    report = {"encoder": ENCODER, "epochs": args.epochs, "cohort_sha256": hashlib.sha256(args.cohort.read_bytes()).hexdigest(),
              "annotations_sha256": hashlib.sha256(args.annotations.read_bytes()).hexdigest(),
              "protocol": "Fixed V4 boxes and candidates for ranker. Rank margins locked on validation. "
                          "Spatial arms share initialization, epochs and point supervision; only auxiliary losses differ.",
              "validation": {"reference": measure(val, reference), "oracle_existing": measure(val, oracle)},
              "gold200": {"reference": measure(gold, reference, True), "oracle_existing": measure(gold, oracle)},
              "rankers": {}, "spatial": {}}
    base = report["gold200"]["reference"]["metrics"]
    assert (base["detected"], base["within25"], base["within50"]) == (200, 165, 182), base
    weights = {}
    for name, visual in (("pair_geometry", False), ("pair_dino", True)):
        state = ranking_head(train, visual)
        rank_scores(val, state, visual)
        rule = validation_rule(val)
        rank_scores(gold, state, visual)
        lock = rule["lock"]
        report["rankers"][name] = {**rule, "training": state[3],
                                   "gold_locked": measure(gold, reference if lock is None else lambda r: rank_pick(r, lock), True),
                                   "gold_diagnostic": measure(gold, lambda r: rank_pick(r, rule["diagnostic"]), True)}
        weights[name] = {"weights": serial_state(state[0]), "mean": state[1].cpu(), "scale": state[2].cpu(), "lock": lock}
        print(name, "validation", rule, "Gold", report["rankers"][name]["gold_locked"]["metrics"], flush=True)
    for name, aux in (("point_only", False), ("point_contact_visibility", True)):
        head, training = train_spatial(train, rgb, maps, annotations, aux, args.epochs)
        aux_validation = decode(val, head, rgb, maps, name, annotations)
        decode(gold, head, rgb, maps, name, {})
        report["spatial"][name] = {"training": training, "aux_validation": aux_validation}
        for split, rows in (("validation", val), ("gold200", gold)):
            report["spatial"][name][split] = {
                "top1": measure(rows, lambda r: (name, r[name][0])),
                "oracle_union": measure(rows, lambda r: oracle(r, name)),
                "added_at25": added_hits(rows, name, 25), "added_at50": added_hits(rows, name, 50),
                "candidates": {r["image"]: r[name] for r in rows if r["selected"]},
            }
        weights[name] = serial_state(head)
        print(name, "Gold union", report["spatial"][name]["gold200"]["oracle_union"]["metrics"], flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "benchmark.json").write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")
    torch.save({"encoder": ENCODER, "crop_size": SIZE, "grid": GRID, "heads": weights}, args.output / "heads.pt")


if __name__ == "__main__":
    main()

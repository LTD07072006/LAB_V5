"""Re-evaluate downloaded HRNet-W18 checkpoints with an unconditional top-1 point on every fixed V4 box."""
from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import timm


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'datasets' / 'home-fire-dataset'
COHORT = ROOT / 'kaggle_heatmap_assets_min' / 'cohort_408.json'
MODEL_DIR = ROOT / 'kaggle_outputs' / 'flamefoot_hrnet_w18' / 'flamefoot_hrnet_w18'
OUT = ROOT / 'kaggle_outputs' / 'flamefoot_hrnet_w18' / 'forced_decode_benchmark.json'
PATCH, GRID, BATCH = 256, 64, 8
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


class HRNetPoint(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = timm.create_model(
            'hrnet_w18.ms_aug_in1k', pretrained=False, features_only=True,
            out_indices=(0, 1, 2, 3),
        )
        channels = self.encoder.feature_info.channels()
        self.lateral = nn.ModuleList(nn.Conv2d(c, 64, 1) for c in channels)
        self.fuse = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(),
            nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(),
        )
        self.heat = nn.Conv2d(64, 1, 1)
        self.offset = nn.Conv2d(64, 2, 1)

    def forward(self, x):
        features = self.encoder(x)
        z = self.lateral[-1](features[-1])
        for feat, lateral in zip(reversed(features[:-1]), reversed(self.lateral[:-1])):
            z = F.interpolate(z, size=feat.shape[-2:], mode='bilinear', align_corners=False)
            z = z + lateral(feat)
        z = F.interpolate(z, size=(GRID, GRID), mode='bilinear', align_corners=False)
        z = self.fuse(z)
        return self.heat(z), torch.tanh(self.offset(z)) * 4.0


def crop_for_box(image, box):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = np.asarray(box, dtype=np.float32)
    bw, bh = max(8., x2-x1), max(8., y2-y1)
    cx, cy = (x1+x2)/2, (y1+y2)/2
    scale = PATCH / (max(bw, bh) * 1.55)
    mat = np.array([[scale, 0, PATCH/2-cx*scale],
                    [0, scale, PATCH/2-cy*scale]], dtype=np.float32)
    crop = cv2.warpAffine(image, mat, (PATCH, PATCH), borderValue=(104, 116, 124))
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
    x = torch.from_numpy(((rgb-MEAN)/STD).transpose(2, 0, 1).copy())
    return x, scale, cx, cy


def summarize(errors, denominator):
    e = np.asarray(errors, dtype=np.float64)
    return {
        'n_predictions': int(len(e)), 'denominator': int(denominator),
        'mae_px_on_predictions': float(e.mean()),
        'median_px_on_predictions': float(np.median(e)),
        'p90_px_on_predictions': float(np.quantile(e, .9)),
        **{f'pck{t}_count': int((e <= t).sum()) for t in (5, 10, 25, 50)},
    }


def main():
    torch.set_num_threads(8)
    device = torch.device('cpu')
    cohort = json.loads(COHORT.read_text(encoding='utf-8'))['validation']
    positives = [r for r in cohort if r.get('gt_px') is not None]
    usable = [r for r in positives if r.get('selected') is not None]
    inputs, geom = [], []
    for i, row in enumerate(usable, 1):
        image_path = DATA / 'val' / 'images' / row['image']
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)
        x, scale, cx, cy = crop_for_box(image, row['selected']['box'])
        inputs.append(x)
        geom.append((scale, cx, cy))
        if i % 100 == 0:
            print(f'prepared {i}/{len(usable)}', flush=True)
    tensor = torch.stack(inputs)

    runs = []
    for seed in (17, 29, 43):
        checkpoint = MODEL_DIR / f'hrnet_w18_seed{seed}.pt'
        model = HRNetPoint().to(device).eval()
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        model.load_state_dict(state['state_dict'], strict=True)
        point_preds, point_scores, peak_candidates = [], [], []
        for start in range(0, len(usable), BATCH):
            x = tensor[start:start+BATCH].to(device)
            with torch.no_grad():
                heat, offset = model(x)
            prob = torch.sigmoid(heat[:, 0])
            # Unconditional argmax: the fixed-box task always needs a point, so no arbitrary 0.10 cutoff.
            ids = prob.flatten(1).argmax(1)
            ys, xs = ids // GRID, ids % GRID
            batch_idx = torch.arange(len(x))
            local_x = (xs + offset[batch_idx, 0, ys, xs]) * PATCH / GRID
            local_y = (ys + offset[batch_idx, 1, ys, xs]) * PATCH / GRID
            score = prob.flatten(1).max(1).values
            pooled = F.max_pool2d(prob[:, None], 7, stride=1, padding=3)[:, 0]
            local_max = prob == pooled
            peak_scores = prob.masked_fill(~local_max, -1.).flatten(1)
            n_peaks = min(3, peak_scores.shape[1])
            _, peak_ids = torch.topk(peak_scores, n_peaks, dim=1)

            for j in range(len(x)):
                idx = start + j
                scale, cx, cy = geom[idx]
                def invert(gx, gy):
                    return [float(cx + (float(gx)-PATCH/2)/scale),
                            float(cy + (float(gy)-PATCH/2)/scale)]
                point_preds.append(invert(local_x[j], local_y[j]))
                point_scores.append(float(score[j]))
                candidates = []
                for peak_id in peak_ids[j]:
                    py, px = divmod(int(peak_id), GRID)
                    dx = float(offset[j, 0, py, px])
                    dy = float(offset[j, 1, py, px])
                    candidates.append(invert((px+dx)*PATCH/GRID, (py+dy)*PATCH/GRID))
                peak_candidates.append(candidates)

        records = []
        errors, v4_errors, oracle_errors = [], [], []
        for row, pred, score, candidates in zip(usable, point_preds, point_scores, peak_candidates):
            gt = np.asarray(row['gt_px'], dtype=np.float64)
            error = float(np.linalg.norm(np.asarray(pred)-gt))
            v4_error = float(np.linalg.norm(np.asarray(row['selected']['point'])-gt))
            oracle_error = float(min(np.linalg.norm(np.asarray(c)-gt) for c in candidates))
            errors.append(error)
            v4_errors.append(v4_error)
            oracle_errors.append(float(oracle_error))
            records.append({'image': row['image'], 'gt_px': row['gt_px'],
                'v4_px': row['selected']['point'], 'hrnet_px': pred, 'heatmap_score': score,
                'error_px': error, 'v4_error_px': v4_error, 'top3_oracle_error_px': oracle_error})
        runs.append({
            'seed': seed,
            'checkpoint_epoch': int(state.get('epoch', -1)),
            'heatmap_score_min': float(min(point_scores)),
            'heatmap_score_median': float(np.median(point_scores)),
            'heatmap_score_max': float(max(point_scores)),
            'hrnet_forced_top1': summarize(errors, len(positives)),
            'v4_same_406_rows': summarize(v4_errors, len(positives)),
            'hrnet_top3_oracle_diagnostic': summarize(oracle_errors, len(positives)),
            'predictions': records,
        })
        print(seed, runs[-1]['hrnet_forced_top1'], runs[-1]['v4_same_406_rows'], flush=True)

    keys = ('mae_px_on_predictions', 'median_px_on_predictions', 'p90_px_on_predictions', 'pck25_count', 'pck50_count')
    across_seed = {}
    for method in ('hrnet_forced_top1', 'v4_same_406_rows'):
        across_seed[method] = {}
        for key in keys:
            vals = [r[method][key] for r in runs]
            across_seed[method][key] = {
                'mean': float(np.mean(vals)), 'std': float(np.std(vals, ddof=1)),
                'min': float(np.min(vals)), 'max': float(np.max(vals)),
            }
    report = {
        'protocol': 'Unconditional top-1 on every available fixed V4 box; no score threshold; 408-image frozen validation; no Gold use.',
        'architecture': 'ImageNet-pretrained timm HRNet-W18; stride-4 heatmap + offsets.',
        'positive_labels': len(positives), 'fixed_v4_boxes': len(usable),
        'cohort_sha256': __import__('hashlib').sha256(COHORT.read_bytes()).hexdigest(),
        'runs': runs, 'across_seed': across_seed,
    }
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print('saved', OUT, flush=True)


if __name__ == '__main__':
    main()

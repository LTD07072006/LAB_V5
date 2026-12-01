"""Train a crop-local multi-peak heatmap + offset flame-foot head on Kaggle GPU."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18


ROOT = Path('/kaggle/working')
INPUT = Path('/kaggle/input')
OUT = ROOT / 'flamefoot_heatmap_multipeak'
OUT.mkdir(parents=True, exist_ok=True)
ASSET = next(p for p in INPUT.glob('**/cohort_408.json')) .parent
DATA = next(p.parent.parent for p in INPUT.glob('**/train/images') if p.is_dir())
LABEL_ROOTS = list(INPUT.glob('**/yolo_pose_primary_labels_old_8col/train/labels'))
LABEL_DIR = next((p for p in LABEL_ROOTS if p.is_dir()), DATA / 'train' / 'labels')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED = 20261110
PATCH = 256
GRID = 64
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def read_labels():
    rows = []
    for label in sorted(LABEL_DIR.glob('*.txt')):
        boxes = [list(map(float, line.split())) for line in label.read_text().splitlines()
                 if line.strip() and len(line.split()) == 8]
        if not boxes:
            continue
        _, x, y, w, h, kx, ky, vis = max(boxes, key=lambda b: b[3] * b[4])
        image = DATA / 'train' / 'images' / (label.stem + '.jpg')
        if image.is_file() and vis > 0 and 0 < kx < 1 and 0 < ky < 1 and w > 0 and h > 0:
            rows.append((str(image), [x-w/2, y-h/2, x+w/2, y+h/2], [kx, ky], 'norm'))
    return rows


def affine_crop(image, box, point, training, rng):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = np.asarray(box, dtype=np.float32)
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 2:
        x1, x2 = x1*w, x2*w
        y1, y2 = y1*h, y2*h
    bw, bh = max(8., x2-x1), max(8., y2-y1)
    cx, cy = (x1+x2)/2, (y1+y2)/2
    factor = 1.55
    if training:
        cx += rng.uniform(-.10, .10) * bw
        cy += rng.uniform(-.10, .10) * bh
        factor *= rng.uniform(.88, 1.18)
    scale = PATCH / (max(bw, bh) * factor)
    mat = np.array([[scale, 0, PATCH/2-cx*scale],
                    [0, scale, PATCH/2-cy*scale]], dtype=np.float32)
    crop = cv2.warpAffine(image, mat, (PATCH, PATCH), borderValue=(104, 116, 124))
    px, py = point
    if max(abs(px), abs(py)) <= 2:
        px, py = px*w, py*h
    q = mat[:, :2] @ np.array([px, py], dtype=np.float32) + mat[:, 2]
    if training and rng.random() < .5:
        crop = crop[:, ::-1].copy()
        q[0] = PATCH - 1 - q[0]
    return crop, q


def make_target(point):
    gx, gy = np.asarray(point, np.float32) * (GRID / PATCH)
    yy, xx = np.mgrid[0:GRID, 0:GRID].astype(np.float32)
    dist2 = (xx-gx)**2 + (yy-gy)**2
    heat = np.exp(-dist2 / (2 * 1.5**2)).astype(np.float32)
    offsets = np.stack((gx-xx, gy-yy), axis=0).astype(np.float32)
    weight = (heat > .03).astype(np.float32) * heat
    return heat[None], offsets, weight[None]


class CropDataset(Dataset):
    def __init__(self, rows, train):
        self.rows, self.train = rows, train
        self.rng = random.Random(SEED + (1 if train else 0))
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        path, box, point, space = self.rows[i]
        image = cv2.imread(path)
        if image is None:
            raise FileNotFoundError(path)
        if space == 'norm':
            point = [point[0]*image.shape[1], point[1]*image.shape[0]]
        crop, local = affine_crop(image, box, point, self.train, self.rng)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
        x = torch.from_numpy(((rgb-MEAN)/STD).transpose(2, 0, 1).copy())
        heat, offsets, weight = make_target(local)
        return (x, torch.from_numpy(heat), torch.from_numpy(offsets), torch.from_numpy(weight),
                torch.from_numpy(local.astype(np.float32)))


class MultiPeakOffsetNet(nn.Module):
    """ResNet18 spatial encoder with a stride-4 heatmap and local offset field."""
    def __init__(self):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = (
            backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4)
        self.lat1 = nn.Conv2d(64, 64, 1)
        self.lat2 = nn.Conv2d(128, 64, 1)
        self.lat3 = nn.Conv2d(256, 64, 1)
        self.lat4 = nn.Conv2d(512, 64, 1)
        self.fuse = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.SiLU(),
                                  nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.SiLU())
        self.heat = nn.Conv2d(64, 1, 1)
        self.offset = nn.Conv2d(64, 2, 1)
    def forward(self, x):
        a = self.stem(x)
        b = self.layer1(a)
        c = self.layer2(b)
        d = self.layer3(c)
        e = self.layer4(d)
        z = self.lat4(e)
        for feat, lateral in ((d, self.lat3), (c, self.lat2), (b, self.lat1)):
            z = F.interpolate(z, size=feat.shape[-2:], mode='bilinear', align_corners=False) + lateral(feat)
        z = F.interpolate(z, size=(GRID, GRID), mode='bilinear', align_corners=False)
        z = self.fuse(z)
        return self.heat(z), torch.tanh(self.offset(z)) * 4.0


def metrics(errors, denominator):
    e = np.asarray(errors, dtype=np.float64)
    return {'n': int(len(e)), 'denominator': int(denominator), 'detected': int(len(e)),
            'mae_px': float(e.mean()), 'median_px': float(np.median(e)),
            'p90_px': float(np.quantile(e, .9)),
            'pck25': int((e <= 25).sum()), 'pck50': int((e <= 50).sum())}


@torch.no_grad()
def decode(model, rows, data_dir, device):
    model.eval()
    result = []
    for row in rows:
        image_path = data_dir / 'val' / 'images' / row['image']
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)
        box = row['selected']['box']
        gt = row['gt_px']
        crop, _ = affine_crop(image, box, gt if gt else [0, 0], False, random.Random(0))
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
        x = torch.from_numpy(((rgb-MEAN)/STD).transpose(2, 0, 1).copy())[None].to(device)
        logits, offsets = model(x)
        prob = torch.sigmoid(logits[0, 0])
        # Non-maximum suppression gives spatially distinct hypotheses, not adjacent pixels.
        peaks = prob == F.max_pool2d(prob[None, None], 7, stride=1, padding=3)[0, 0]
        scores = prob.masked_fill(~peaks, -1.)
        k = min(3, int((scores >= .10).sum()))
        coords, peak_scores = [], []
        if k:
            vals, ids = torch.topk(scores.flatten(), k)
            for val, idx in zip(vals, ids):
                gy, gx = divmod(int(idx), GRID)
                dx, dy = offsets[0, :, gy, gx].detach().cpu().numpy()
                local = np.array([(gx+dx)*PATCH/GRID, (gy+dy)*PATCH/GRID], dtype=np.float32)
                x1, y1, x2, y2 = box
                bw, bh = max(8., x2-x1), max(8., y2-y1)
                scale = PATCH/(max(bw, bh)*1.55)
                cx, cy = (x1+x2)/2, (y1+y2)/2
                inverse = np.array([[1/scale, 0, cx-PATCH/(2*scale)],
                                    [0, 1/scale, cy-PATCH/(2*scale)]], dtype=np.float32)
                point = inverse[:, :2] @ local + inverse[:, 2]
                coords.append(point.tolist()); peak_scores.append(float(val))
        result.append({'image': row['image'], 'gt_px': gt,
                       'v4_px': row['selected']['point'], 'predictions': coords,
                       'scores': peak_scores, 'prediction_px': coords[0] if coords else None})
    return result


def main():
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
    torch.set_num_threads(4)
    if DEVICE.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    asset = next(INPUT.glob('**/cohort_408.json')).parent
    split_data = json.loads((asset/'cohort_408.json').read_text(encoding='utf-8'))
    cohort_train, val_rows = split_data['train'], split_data['validation']
    # Use the retained train stop split only for checkpoint selection; never use Gold.
    retained = json.loads((asset/'retained_candidates.json').read_text(encoding='utf-8'))
    stop = [r for r in retained['stop'] if r.get('det') and r.get('gt')]
    stop_names = {r['image'] for r in stop}
    gt_train = [r for r in read_labels() if Path(r[0]).name not in stop_names]
    if not gt_train:
        raise RuntimeError(f'No training labels found at {LABEL_DIR}; refusing to train on an incomplete cohort.')
    cache = json.loads((asset/'train_v4_boxes.json').read_text(encoding='utf-8'))
    v4_train = [(str(DATA/'train'/'images'/name), row['box'], row['gt_px'], 'px')
                for name, row in cache['records'].items() if name not in stop_names]
    train_rows = gt_train + v4_train
    stop_rows = [(str(DATA/'train'/'images'/r['image']), r['det']['box'], r['gt'], 'px') for r in stop]
    print(f'device={DEVICE}; train GT={len(gt_train)}, train V4-box={len(v4_train)}, stop={len(stop_rows)}, validation={len(val_rows)}', flush=True)

    model = MultiPeakOffsetNet().to(DEVICE)
    train_loader = DataLoader(CropDataset(train_rows, True), batch_size=32, shuffle=True,
                              num_workers=4, pin_memory=(DEVICE.type=='cuda'))
    stop_loader = DataLoader(CropDataset(stop_rows, False), batch_size=64, shuffle=False, num_workers=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=2e-5)
    best, best_epoch, history, best_state = float('inf'), 0, [], None
    for epoch in range(1, 21):
        model.train(); total = 0.; count = 0
        for x, heat, offset, weight, _ in train_loader:
            x=x.to(DEVICE, non_blocking=True); heat=heat.to(DEVICE); offset=offset.to(DEVICE); weight=weight.to(DEVICE)
            pred_heat, pred_offset = model(x)
            # MSE yields a spatial probability-like response; offsets recover sub-cell coordinates.
            loss_heat = F.mse_loss(torch.sigmoid(pred_heat), heat)
            loss_offset = (torch.abs(pred_offset-offset).mean(1, keepdim=True)*weight).sum() / weight.sum().clamp_min(1.)
            loss = loss_heat + .25*loss_offset
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); optimizer.step()
            total += float(loss.detach())*len(x); count += len(x)
        scheduler.step()
        # Select checkpoints using point error on the held-out train stop split, never validation.
        model.eval(); stop_errors=[]
        with torch.no_grad():
            for x, heat, offset, weight, target_xy in stop_loader:
                x=x.to(DEVICE); heat=heat.to(DEVICE); offset=offset.to(DEVICE); weight=weight.to(DEVICE)
                ph, po=model(x)
                prob=torch.sigmoid(ph[:,0]); ids=prob.flatten(1).argmax(1)
                ys=ids//GRID; xs=ids%GRID; bi=torch.arange(len(x),device=DEVICE)
                pred=torch.stack(((xs+po[bi,0,ys,xs])*PATCH/GRID,
                                  (ys+po[bi,1,ys,xs])*PATCH/GRID),1)
                stop_errors.extend(torch.linalg.vector_norm(pred.cpu()-target_xy,dim=1).tolist())
        stop_mae=float(np.mean(stop_errors))
        history.append({'epoch':epoch,'train_loss':total/max(1,count),'stop_mae_crop_px':stop_mae})
        if stop_mae < best:
            best, best_epoch = stop_mae, epoch
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            torch.save({'state_dict':best_state,'epoch':epoch,'seed':SEED},OUT/'best_heatmap_offset.pt')
        print(f'epoch {epoch}/20 loss={total/max(1,count):.4f} stop_MAE={stop_mae:.2f}px best={best_epoch} device={DEVICE}',flush=True)

    model.load_state_dict(best_state)
    validation_total=sum(r.get('gt_px') is not None for r in val_rows)
    annotated_rows=[r for r in val_rows if r.get('gt_px') is not None]
    predict_rows=[r for r in annotated_rows if r.get('selected') is not None]
    predictions=decode(model,predict_rows,DATA,DEVICE)
    errs=[float(np.linalg.norm(np.asarray(r['prediction_px'])-np.asarray(r['gt_px']))) for r in predictions if r['prediction_px']]
    v4errs=[float(np.linalg.norm(np.asarray(r['v4_px'])-np.asarray(r['gt_px']))) for r in predictions]
    report={'protocol':'Fixed V4 box; no Gold images/labels used for training, checkpoint selection, or thresholds.',
            'architecture':'ImageNet-pretrained ResNet18 FPN decoder; stride-4 heatmap + dense local offsets; top-3 spatial NMS peaks.',
            'seed':SEED,'device':str(DEVICE),'label_dir':str(LABEL_DIR),
            'train_gt_images':len(gt_train),'train_v4_box_images':len(v4_train),
            'stop_images':len(stop_rows),'validation_images':validation_total,'best_epoch':best_epoch,
            'history':history,'v4_fixed_box':metrics(v4errs,validation_total),
            'heatmap_top1':metrics(errs,validation_total),'predictions':predictions,
            'gold_used':False,'cohort_sha256':hashlib.sha256((asset/'cohort_408.json').read_bytes()).hexdigest()}
    # Oracle@3 is diagnostic only: it estimates candidate coverage and is not a deployable metric.
    oracle=[]
    for r in predictions:
        if not r['predictions']: continue
        gt=np.asarray(r['gt_px']); oracle.append(min(np.linalg.norm(np.asarray(p)-gt) for p in r['predictions']))
    report['heatmap_oracle_top3_diagnostic']=metrics(oracle,validation_total)
    (OUT/'validation_benchmark.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('best_epoch','v4_fixed_box','heatmap_top1','heatmap_oracle_top3_diagnostic')},indent=2),flush=True)


if __name__ == '__main__':
    main()

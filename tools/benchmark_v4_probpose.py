"""Single-BASE ProbPose adaptation for the frozen V4 detector."""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from benchmark_v4_rtmpose import (
    DATA, GOLD, ROOT, WIDTH, HEIGHT, MEAN, STD, BOX_CACHE, load_labels, model_parts, patch,
)

OUT = ROOT / "output/v4_probpose"
ABLATION = ROOT / "output/v4_inference_ablation.json"
CACHED = ROOT / "output/v4_uncertainty/retained_candidates.json"
SEED = 2412
STRIDE = 8
GRID_H, GRID_W = HEIGHT // STRIDE, WIDTH // STRIDE
XY = torch.stack(torch.meshgrid(torch.arange(GRID_W), torch.arange(GRID_H), indexing="xy"), -1)
XY = ((XY.flatten(0, 1) + .5) * STRIDE).float()
KERNEL_AXIS = torch.arange(-5, 6).float()
KERNEL = torch.exp(-.5 * (KERNEL_AXIS[:, None].square() + KERNEL_AXIS[None, :].square()) / 1.5**2)


def cropped_task(path, box, target, kind="px", transform="normal"):
    return path, box, target, kind, transform


def make_training(cached, limit):
    rng = random.Random(SEED)
    labels = load_labels("train")
    gt = rng.sample(labels, min(limit, len(labels)))
    tasks = [cropped_task(path, box, point, "norm", "normal") for path, box, point in gt]
    tasks += [cropped_task(path, box, point, "norm", "shift") for path, box, point in gt[::2]]
    merged = {}
    for key in ("fit", "stop"):
        for row in cached[key]:
            if row["det"]:
                merged[row["image"]] = row["det"]["box"], row["gt"]
    for name, row in json.loads(BOX_CACHE.read_text(encoding="utf-8"))["records"].items():
        merged[name] = row["box"], row["gt_px"]
    for j, (name, (box, point)) in enumerate(sorted(merged.items())):
        path = DATA / "train/images" / name
        tasks.append(cropped_task(path, box, point))
        if j % 3 == 0:
            tasks.append(cropped_task(path, box, point, transform="shift"))
    rng.shuffle(tasks)
    return tasks, {"gt_images": len(gt), "v4_box_images": len(merged)}


def crop_image(image, box, target, kind, transform, rng):
    height, width = image.shape[:2]
    if kind == "norm":
        box = np.asarray(box) * [width, height, width, height]
        target = np.asarray(target) * [width, height]
    if transform == "shift":
        x1, y1, x2, y2 = box
        w, h = max(x2-x1, 8), max(y2-y1, 8)
        zoom = rng.uniform(.72, 1.2)
        # Shift in a random direction. The label is determined after mapping,
        # including cases where the shifted window still contains BASE.
        dx, dy = rng.uniform(-.90, .90)*w, rng.uniform(-.85, .85)*h
        cx, cy = (x1+x2)/2+dx, (y1+y2)/2+dy
        box = (cx-w*zoom/2, cy-h*zoom/2, cx+w*zoom/2, cy+h*zoom/2)
    rgb, affine = patch(image, box, False, rng)
    if transform != "normal" and rng.random() < .5:
        rgb = np.ascontiguousarray(rgb[:, ::-1])
        affine[0] *= -1
        affine[0, 2] += WIDTH-1
    xy = affine[:, :2] @ target + affine[:, 2]
    inv = cv2.invertAffineTransform(affine)
    return rgb, xy, inv


@torch.no_grad()
def extract(backbone, tasks, tag):
    rng = random.Random(SEED + {"train": 0, "calibration": 1, "validation": 2, "gold": 3}.get(tag, 4))
    low, high, points, inverse = [], [], [], []
    for start in range(0, len(tasks), 24):
        images = []
        group = tasks[start:start+24]
        for path, box, target, kind, transform in group:
            im = cv2.imread(str(path))
            if im is None:
                raise FileNotFoundError(path)
            rgb, xy, inv = crop_image(im, box, target, kind, transform, rng)
            images.append(rgb)
            points.append(xy)
            inverse.append(inv)
        x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float()
        x = ((x-MEAN)/STD).contiguous(memory_format=torch.channels_last)
        f8, f32 = backbone(x)
        low.append(f8.contiguous().half())
        high.append(f32.contiguous().half())
        if start % 240 == 0 or start+len(group) == len(tasks):
            print(f"{tag} features {start+len(group)}/{len(tasks)}", flush=True)
    targets = torch.tensor(np.asarray(points), dtype=torch.float32)
    inv = torch.tensor(np.asarray(inverse), dtype=torch.float32)
    inside = ((targets >= 0) & (targets < targets.new_tensor([WIDTH, HEIGHT]))).all(1)
    return torch.cat(low), torch.cat(high), targets, inv, inside


class ProbPoseBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.low = nn.Sequential(nn.Conv2d(96, 24, 1), nn.BatchNorm2d(24), nn.SiLU())
        self.high = nn.Sequential(nn.Conv2d(384, 24, 1), nn.BatchNorm2d(24), nn.SiLU())
        self.fusion = nn.Sequential(nn.Conv2d(50, 32, 3, padding=1), nn.BatchNorm2d(32), nn.SiLU(),
                                    nn.Conv2d(32, 24, 3, padding=1), nn.BatchNorm2d(24), nn.SiLU())
        self.location = nn.Conv2d(24, 1, 1)
        self.presence = nn.Sequential(nn.Linear(50, 32), nn.SiLU(), nn.Linear(32, 1))
        self.quality = nn.Sequential(nn.Linear(54, 32), nn.SiLU(), nn.Linear(32, 1))
        self.register_buffer("grid", (XY / torch.tensor([WIDTH, HEIGHT])).T.reshape(1, 2, GRID_H, GRID_W))
        self.register_buffer("kernel", KERNEL[None, None])

    def forward(self, low, high, inverse):
        x = self.fusion(torch.cat((self.low(low), F.interpolate(self.high(high), size=(GRID_H, GRID_W),
                                   mode="bilinear", align_corners=False), self.grid.expand(len(low), -1, -1, -1)), 1))
        log_p = self.location(x).flatten(1).log_softmax(1)
        p = log_p.exp()
        scale = torch.linalg.vector_norm(inverse[:, 0, :2], dim=1).clamp(.05, 30.)
        pooled = torch.cat((x.mean((2, 3)), x.amax((2, 3)),
                            scale.log()[:, None], p.amax(1, keepdim=True)), 1)
        presence = self.presence(pooled).squeeze(1)
        # Pick the location of maximum expected Gaussian similarity.
        smooth = F.conv2d(p.detach().view(-1, 1, GRID_H, GRID_W), self.kernel, padding=5).flatten(1)
        idx = smooth.argmax(1)
        xy = XY[idx]
        entropy = -(p * log_p).sum(1)
        quality_features = torch.cat((pooled.detach(), entropy.detach()[:, None],
                                     smooth.amax(1, keepdim=True),
                                     xy / xy.new_tensor([WIDTH, HEIGHT])), 1)
        quality = self.quality(quality_features).squeeze(1)
        return log_p, xy, presence, quality


def losses(outputs, target, inverse, inside):
    log_p, xy, presence, quality = outputs
    sq = (XY[None] - target[:, None]).square().sum(-1)
    similarity = torch.exp(-sq / (2*12.**2))
    if inside.any():
        expected = (log_p[inside].exp()*similarity[inside]).sum(1)
        # A small soft-label term stabilizes training of the dense map.
        soft_target = (-sq[inside]/(2*12.**2)).softmax(1)
        loc = -expected.mean() - .2*(soft_target*log_p[inside]).sum(1).mean()
        delta = torch.einsum("bij,bj->bi", inverse[:, :, :2], xy-target)
        accurate = (torch.linalg.vector_norm(delta, dim=1) <= 25).float()
        quality_loss = F.binary_cross_entropy_with_logits(quality[inside], accurate[inside])
    else:
        loc = log_p.sum()*0
        quality_loss = quality.sum()*0
    presence_loss = F.binary_cross_entropy_with_logits(presence, inside.float())
    return loc + .6*presence_loss + .4*quality_loss


@torch.inference_mode()
def decode(model, data):
    model.eval()
    a, b, target, inv, inside = data
    pred, pl, ql = [], [], []
    for start in range(0, len(a), 64):
        indices = slice(start, start+64)
        _, local, presence, quality = model(a[indices].float(), b[indices].float(), inv[indices])
        pred.append(local)
        pl.append(presence)
        ql.append(quality)
    local = torch.cat(pred)
    full = torch.einsum("bij,bj->bi", inv[:, :, :2], local) + inv[:, :, 2]
    error = torch.linalg.vector_norm(torch.einsum("bij,bj->bi", inv[:, :, :2], local-target), dim=1)
    return {"point":full.numpy(), "error":error.numpy(), "inside":inside.numpy(),
            "presence_logit":torch.cat(pl).numpy(), "quality_logit":torch.cat(ql).numpy()}


def create_views(rows, directory, stress=False):
    tasks = [cropped_task(DATA/directory/"images"/r["image"], r["selected"]["box"], r["gt_px"])
             for r in rows]
    if stress:
        tasks += [cropped_task(path,box,target,transform="shift") for path,box,target,_,_ in tasks]
    return tasks


def positive_rows(rows):
    return [r for r in rows if r["gt_px"] is not None and r["selected"] is not None]


def fit(model, train, val, epochs, seed):
    rng = torch.Generator().manual_seed(seed)
    low, high, target, inv, inside = train
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.0001)
    best = None
    history = []
    for epoch in range(1, epochs+1):
        model.train()
        avg = 0.
        for ids in torch.randperm(len(low), generator=rng).split(48):
            loss = losses(model(low[ids].float(), high[ids].float(), inv[ids]),
                          target[ids], inv[ids], inside[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            avg += float(loss.detach())*len(ids)
        schedule.step()
        d = decode(model,val)
        mae = float(d["error"].mean())
        hit50 = int((d["error"]<=50).sum())
        history.append({"epoch":epoch,"loss":avg/len(low),"validation_mae":mae,"within50":hit50})
        key = (mae, -hit50)
        if best is None or key<best[0]:
            best = key,epoch,{k:v.detach().clone() for k,v in model.state_dict().items()}
        print(f"Epoch {epoch}/{epochs}: validation MAE {mae:.2f}, <=50 px {hit50}/{len(d['error'])}",flush=True)
    model.load_state_dict(best[2])
    return best[1],history


def fit_calibrators(d):
    from sklearn.linear_model import LogisticRegression

    inside = d["inside"]
    pairs = ((d["presence_logit"],inside),
             (d["quality_logit"][inside],d["error"][inside]<=25))
    models = [LogisticRegression().fit(x[:,None], y) for x,y in pairs]
    return {k:[float(m.coef_[0,0]),float(m.intercept_[0])] for k,m in zip(("presence","quality"),models)}


def probabilities(d, calibration):
    from scipy.special import expit

    p,q = (expit(d[k+"_logit"]*a+b) for k,(a,b) in calibration.items())
    return p,q


def binary_report(y, p):
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    y = np.asarray(y,dtype=bool)
    return {"n":len(y),"positives":int(y.sum()),"auroc":float(roc_auc_score(y,p)) if y.any() and not y.all() else None,
            "ap":float(average_precision_score(y,p)) if y.any() else None,"brier":float(brier_score_loss(y,p))}


def metric(error):
    return {"n":len(error),"mae":float(error.mean()),"p90":float(np.quantile(error,.9)),
            "within25":int((error<=25).sum()),"within50":int((error<=50).sum())}


def gate_score(rows, d, p, q, rule):
    gt = np.asarray([r["gt_px"] for r in rows])
    v4 = np.asarray([r["selected"]["point"] for r in rows])
    if rule is None:
        use = np.zeros(len(rows),dtype=bool)
    else:
        min_presence, min_quality = rule
        use = (p>=min_presence)&(q>=min_quality)
    error = np.linalg.norm(np.where(use[:,None],d["point"],v4)-gt,axis=1)
    return {**metric(error),"replaced":int(use.sum())},use,error


def summarize(rows,d,calibration,rule,total):
    p,q = probabilities(d,calibration)
    active,use,error = gate_score(rows,d,p,q,rule)
    base = gate_score(rows,d,p,q,None)[0]
    return {"total":total,"v4":base,"probpose":metric(d["error"]),"gated":active,
            "natural_presence":binary_report(d["inside"],p),
            "quality_within25_given_present":binary_report(d["error"][d["inside"]]<=25,q[d["inside"]]),
            "per_image":[{"image":r["image"],"gt_px":r["gt_px"],"v4_px":r["selected"]["point"],
                          "probpose_px":point.tolist(),"v4_error_px":r["error_px"],"probpose_error_px":float(e),
                          "presence_prob":float(pp),"quality_given_present_prob":float(qq),
                          "inside":bool(in_crop),"replaced":bool(u),"gated_error_px":float(g)}
                         for r,point,e,pp,qq,in_crop,u,g in zip(rows,d["point"],d["error"],p,q,d["inside"],use,error)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deps", type=Path, default=Path("D:/LAB/tmp/v4-rtmpose-deps"))
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--train-limit", type=int, default=1200)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(0)
    torch.manual_seed(SEED)
    OUT.mkdir(parents=True,exist_ok=True)
    cached = json.loads(CACHED.read_text(encoding="utf-8"))
    ablation = json.loads(ABLATION.read_text(encoding="utf-8"))
    val = positive_rows(ablation["validation"]["results"]["area"]["per_image"])
    cal_rows = [{"image":r["image"],"selected":r["det"],"gt_px":r["gt"]}
                for r in cached["calibration"] if r["det"]]
    assert not {r["image"] for r in val} & {r["image"] for r in cal_rows}
    backbone,_ = model_parts(args.deps)
    backbone.out_indices = (2,4)
    train_tasks,counts = make_training(cached,args.train_limit)
    train = extract(backbone,train_tasks,"train")
    val_features = extract(backbone,create_views(val,"val"),"validation")
    model = ProbPoseBase()
    epoch,history = fit(model,train,val_features,args.epochs,SEED)
    val_pred = decode(model,val_features)

    counts.update(views=len(train[0]),inside=int(train[-1].sum()),outside=int((~train[-1]).sum()))
    del train,val_features
    cal_features = extract(backbone,create_views(cal_rows,"val",True),"calibration")
    cal_pred = decode(model,cal_features)
    cal = fit_calibrators(cal_pred)
    del cal_features
    vp,vq = probabilities(val_pred,cal)
    base = gate_score(val,val_pred,vp,vq,None)[0]
    grid = [(rule,gate_score(val,val_pred,vp,vq,rule)[0])
            for rule in [(p,q) for p in (.6,.75,.9) for q in (.5,.65,.75,.85,.9)]]
    admissible = [(r,m) for r,m in grid if m["replaced"] and m["mae"]<base["mae"]
                  and m["within25"]>=base["within25"] and m["within50"]>=base["within50"]]
    locked = min(admissible,key=lambda v:v[1]["mae"])[0] if admissible else None
    print("Locked rule",locked,"val baseline",base,"val raw",metric(val_pred["error"]),flush=True)
    torch.save({"head":model.state_dict(),"calibration":cal,"locked_rule":locked,"epoch":epoch,
                "backbone":"output/rtmpose_v4/rtmpose-t-coco.pth"},OUT/"probpose-base.pt")
    report = {"paper":"https://arxiv.org/abs/2412.02254",
              "protocol":"Frozen CSPNeXt-t stride 8 + 32 features, normalized 2D location map trained with expected Gaussian similarity, crop presence classifier and <=25px quality conditional on presence. Uses fixed V4 boxes, no new manual visibility labels.",
              "training":counts,"epoch":epoch,"history":history,"calibration":cal,
              "calibration_views":len(cal_pred["inside"]),"locked_rule":locked,"validation_grid":grid,
              "validation":summarize(val,val_pred,cal,locked,128),"gold":{}}
    gold = ablation["gold_ranking_repeat"]["results"]
    for key in ("area","confidence+tile"):
        rows = positive_rows(gold[key]["per_image"])
        tasks = create_views(rows,"test",stress=key=="area")
        f = extract(backbone,tasks,"gold")
        predicted = decode(model,f)
        if key=="area":
            inverse = f[3][len(rows):].numpy()
            old_point = np.asarray([r["selected"]["point"] for r in rows])
            local = np.linalg.solve(inverse[:,:,:2],(old_point-inverse[:,:,2])[...,None]).squeeze(-1)
            v4_inside = ((local>=0)&(local<[WIDTH,HEIGHT])).all(1)
        del f
        natural = {k:v[:len(rows)] for k,v in predicted.items()}
        summary = summarize(rows,natural,cal,locked,200)
        if key=="area":
            shifted = {k:v[len(rows):] for k,v in predicted.items()}
            p,q = probabilities(shifted,cal)
            m = shifted["inside"]
            summary["shifted_crop_stress"] = {"presence":binary_report(m,p),
                "quality_within25_given_present":binary_report(shifted["error"][m]<=25,q[m]),
                "presence_at_half":{"outside_rejected":int((p[~m]<.5).sum()),"inside_kept":int((p[m]>=.5).sum())},
                "v4_point_inside_reference":{"metrics":binary_report(m,v4_inside.astype(float)),
                    "outside_rejected":int((~v4_inside & ~m).sum()),"inside_kept":int((v4_inside & m).sum())}}
        report["gold"][key] = summary
        print(key,summary["v4"],summary["probpose"],summary["gated"],flush=True)
        (OUT/"benchmark.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")


if __name__ == "__main__":
    main()

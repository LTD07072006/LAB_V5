"""Prepare and benchmark a single-keypoint RTMPose-t head on existing FireGrounder splits."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import random
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from benchmark_v4_inference import DATA, GOLD, ROOT, WEIGHTS, candidates, choose, predict

OUT = ROOT / "output/rtmpose_v4"
SOURCE = OUT / "rtmpose-t-coco.pth"
BOX_CACHE = OUT / "train_v4_boxes.json"
REPORT = OUT / "benchmark.json"
CKPT = OUT / "rtmpose-t-base.pt"
V4_REPORT = ROOT / "output/v4_inference_ablation.json"
WIDTH, HEIGHT = 192, 256
SEED = 19
MEAN = torch.tensor([123.675, 116.28, 103.53])[None, :, None, None]
STD = torch.tensor([58.395, 57.12, 57.375])[None, :, None, None]


def load_labels(split):
    records = []
    # Primary selection follows the largest annotated fire, as in the project protocol.
    for path in sorted((DATA / split / "labels").glob("*.txt")):
        boxes = [line.split() for line in path.read_text().splitlines() if line.strip()]
        boxes = [list(map(float, b)) for b in boxes if len(b) == 8]
        if not boxes:
            continue
        _, x, y, w, h, kx, ky, visible = max(boxes, key=lambda b: b[3]*b[4])
        img = DATA / split / "images" / (path.stem + ".jpg")
        if visible > 0 and 0 < kx < 1 and 0 < ky < 1 and w > 0 and h > 0 and img.is_file():
            records.append((img, (x-w/2,y-h/2,x+w/2,y+h/2), (kx,ky)))
    return records


def collect_boxes(count):
    from ultralytics import YOLO
    train = load_labels("train")
    train = random.Random(SEED).sample(train, min(count, len(train)))
    model = YOLO(str(WEIGHTS))
    out = {}
    for start in range(0, len(train), 8):
        batch = train[start:start+8]
        preds = predict(model, [str(row[0]) for row in batch])
        for row, pred in zip(batch, preds):
            img, box, point = row
            w, h = pred.orig_shape[1], pred.orig_shape[0]
            gt = np.array(box)*[w,h,w,h]
            kx, ky = point[0]*w, point[1]*h
            chosen = choose(candidates(pred, "full"), "area")
            if chosen:
                x1,y1,x2,y2 = chosen.box
                inter = max(0,min(x2,gt[2])-max(x1,gt[0]))*max(0,min(y2,gt[3])-max(y1,gt[1]))
                gt_area = (gt[2]-gt[0])*(gt[3]-gt[1])
                # Keep V4 proposals that correspond to the labeled flame.
                if inter/max(1e-6, chosen.area+gt_area-inter) >= .30:
                    out[img.name] = {"box": list(chosen.box), "gt_px": [kx,ky]}
        if start%48 == 0 or start+len(batch)==len(train):
            print(f"Train V4 boxes {start+len(batch)}/{len(train)}, matched {len(out)}", flush=True)
    BOX_CACHE.write_text(json.dumps({"requested":len(train), "records":out},indent=2),encoding="utf-8")


def cpu_openmmlab(deps):
    """Import the original backbone and GAU without loading compiled detection ops."""
    sys.path.insert(0, str(deps))
    import mmdet
    import mmpose

    def namespace(name, path):
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module
        return module

    det = Path(mmdet.__file__).parent
    pose = Path(mmpose.__file__).parent
    namespace("mmdet.models", det/"models")
    namespace("mmdet.models.backbones", det/"models/backbones")
    layers = namespace("mmdet.models.layers", det/"models/layers")
    # These aliases are used only by the type annotations in the upstream layers.
    utils = namespace("mmdet.utils", det/"utils")
    utils.ConfigType = utils.MultiConfig = dict
    utils.OptConfigType = utils.OptMultiConfig = dict | None
    layers.CSPLayer = importlib.import_module("mmdet.models.layers.csp_layer").CSPLayer
    backbone = importlib.import_module("mmdet.models.backbones.cspnext").CSPNeXt
    namespace("mmpose.models", pose/"models")
    namespace("mmpose.models.utils", pose/"models/utils")
    namespace("mmpose.utils", pose/"utils")
    transform = importlib.import_module("mmpose.models.utils.transformer")
    block = importlib.import_module("mmpose.models.utils.rtmcc_block")
    return backbone, transform.ScaleNorm, block.RTMCCBlock


class BaseHead(nn.Module):
    """RTMCC architecture with one output token for BASE."""
    def __init__(self, scale_norm, block):
        super().__init__()
        self.final_layer = nn.Conv2d(384, 1, 7, padding=3)
        self.mlp = nn.Sequential(scale_norm(48), nn.Linear(48, 256, bias=False))
        self.gau = block(1, 256, 256, s=128, expansion_factor=2, dropout_rate=0.,
                         drop_path=0., act_fn="SiLU", use_rel_bias=False, pos_enc=False)
        self.cls_x = nn.Linear(256, WIDTH*2, bias=False)
        self.cls_y = nn.Linear(256, HEIGHT*2, bias=False)

    def forward(self, feature):
        z = self.gau(self.mlp(self.final_layer(feature).flatten(2)))
        return self.cls_x(z).squeeze(1), self.cls_y(z).squeeze(1)


def model_parts(deps):
    backbone_cls, scale_norm, block = cpu_openmmlab(deps)
    backbone = backbone_cls(arch="P5", expand_ratio=.5, deepen_factor=.167,
                            widen_factor=.375, out_indices=(4,), channel_attention=True,
                            norm_cfg={"type":"BN"}, act_cfg={"type":"SiLU"})
    head = BaseHead(scale_norm, block)
    # Only deserialize the exact checkpoint downloaded from OpenMMLab for this run.
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if digest != "77ffc7e802acf10951c353e8bc68b4f05218121177ceaea163aa124436ba6fb7":
        raise ValueError("Unexpected OpenMMLab checkpoint digest")
    weights = torch.load(SOURCE, map_location="cpu", weights_only=False)["state_dict"]
    backbone.load_state_dict({k.removeprefix("backbone."): v for k,v in weights.items()
                              if k.startswith("backbone.")}, strict=True)
    pose = {k.removeprefix("head."): v for k,v in weights.items() if k.startswith("head.")}
    for key in ("final_layer.weight", "final_layer.bias"):
        pose[key] = pose[key].mean(dim=0, keepdim=True)
    head.load_state_dict(pose, strict=True)
    backbone.eval()
    backbone.requires_grad_(False).to(memory_format=torch.channels_last)
    return backbone, head

def patch(image, box, jitter, rng):
    """Aspect-preserving affine from the detector box to the RTMPose canvas."""
    x1,y1,x2,y2 = box
    w,h = max(8.,x2-x1),max(8.,y2-y1)
    x,y = (x1+x2)/2,(y1+y2)/2
    factor = 1.25
    if jitter:
        x += rng.uniform(-.10,.10)*w
        y += rng.uniform(-.10,.10)*h
        factor *= rng.uniform(.85,1.22)
    scale = min(WIDTH/w, HEIGHT/h) / factor
    affine = np.array([[scale,0,WIDTH*.5-x*scale],[0,scale,HEIGHT*.5-y*scale]],dtype=np.float32)
    rgb = cv2.warpAffine(image,affine,(WIDTH,HEIGHT),borderValue=(104,116,124))[:,:,::-1].copy()
    flip = jitter and rng.random() < .5
    if flip:
        rgb = np.ascontiguousarray(rgb[:,::-1])
        affine[0] = -affine[0]
        affine[0,2] += WIDTH-1
    return rgb,affine


@torch.no_grad()
def features(backbone, tasks, label):
    """Cache frozen features and geometry once for each training or scoring view."""
    rng = random.Random(SEED)
    chunks, transforms, targets, indices = [], [], [], []
    for start in range(0,len(tasks),24):
        images = []
        for j,(path,box,point,space,jitter) in enumerate(tasks[start:start+24],start):
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(path)
            h,w = image.shape[:2]
            if space == "norm":
                box = np.asarray(box)*[w,h,w,h]
                point = np.asarray(point)*[w,h]
            rgb, affine = patch(image,box,jitter,rng)
            local = affine[:,:2]@point+affine[:,2]
            if label == "train" and not (0 <= local[0] < WIDTH-.5 and 0 <= local[1] < HEIGHT-.5):
                continue
            images.append(rgb)
            targets.append(local.tolist())
            transforms.append(cv2.invertAffineTransform(affine))
            indices.append(j)
        if images:
            inputs = torch.from_numpy(np.stack(images)).permute(0,3,1,2).float()
            inputs = ((inputs-MEAN)/STD).contiguous(memory_format=torch.channels_last)
            chunks.append(backbone(inputs)[-1].contiguous().half())
        if start%240 == 0 or start+24>=len(tasks):
            print(f"{label} features {min(start+24,len(tasks))}/{len(tasks)}, kept {len(indices)}",flush=True)
    return torch.cat(chunks), torch.tensor(targets), np.stack(transforms), indices


def train_tasks(limit):
    labels = load_labels("train")
    selected = random.Random(SEED+1).sample(labels,min(limit,len(labels)))
    tasks = [(path,box,point,"norm",jitter) for path,box,point in selected for jitter in (False,True)]
    counts = {"available_gt":len(labels),"sampled_gt":len(selected),"gt_views":len(tasks)}
    cache = json.loads(BOX_CACHE.read_text(encoding="utf-8"))
    for name,row in cache["records"].items():
        path = DATA/"train/images"/name
        for jitter in (False,True):
            tasks.append((path,row["box"],row["gt_px"],"px",jitter))
    counts.update(v4_train_images_requested=cache["requested"],v4_train_boxes_matched=len(cache["records"]),
                  v4_views=2*len(cache["records"]))
    return tasks,counts


def eval_tasks(split, rows, truth_boxes=None):
    directory = "val" if split=="validation" else "test"
    selected = [row for row in rows if row["gt_px"] is not None and
                (row["selected"] is not None if truth_boxes is None else row["image"] in truth_boxes)]
    tasks = [(DATA/directory/"images"/row["image"],
              row["selected"]["box"] if truth_boxes is None else truth_boxes[row["image"]],
              row["gt_px"],"px",False) for row in selected]
    return tasks, selected


def soft_axis(points, length, sigma):
    bins = torch.arange(length,dtype=torch.float32)
    return torch.softmax(-.5*((bins[None,:]-points[:,None]*2)/sigma).square(),dim=-1)


@torch.no_grad()
def decode(head, feats, inverse):
    head.eval()
    points = []
    for batch in feats.split(64):
        xs,ys = head(batch.float())
        points.append(torch.stack((xs.argmax(-1),ys.argmax(-1)),dim=1).numpy()*.5)
    pixels = np.concatenate(points)
    return np.einsum("bij,bj->bi",inverse[:,:,:2],pixels)+inverse[:,:,2]


def describe(errors,total):
    e = np.asarray(errors)
    return {"total_positives":total,"with_prediction":len(e),
            "mae_px":float(e.mean()),"p90_px":float(np.quantile(e,.9)),
            "median_px":float(np.median(e)),
            **{f"within_{limit}px":int((e<=limit).sum()) for limit in (10,25,50)}}


def compare(head, cached, rows, total, weight):
    feats, _, inverse, indices = cached
    assert indices == list(range(len(rows)))
    rt = decode(head,feats,inverse)
    gt = np.asarray([row["gt_px"] for row in rows])
    old = np.asarray([row["selected"]["point"] for row in rows])
    mixed = old + (rt-old)*weight
    before = np.linalg.norm(old-gt,axis=1)
    after = np.linalg.norm(mixed-gt,axis=1)
    return describe(before,total),describe(after,total),[
        {"image":row["image"],"gt_px":g.tolist(),"v4_px":p.tolist(),"rtmpose_px":q.tolist(),
         "output_px":m.tolist(),"v4_error_px":float(b),"error_px":float(a)}
        for row,g,p,q,m,b,a in zip(rows,gt,old,rt,mixed,before,after)]


def train(deps,limit,epochs):
    torch.manual_seed(SEED)
    cv2.setNumThreads(0)
    backbone, head = model_parts(deps)
    print("Loaded official CSPNeXt-t backbone and RTMCC weights.",flush=True)
    previous = json.loads(V4_REPORT.read_text(encoding="utf-8"))
    assert previous["settings"]["gold_sha256"] == hashlib.sha256(GOLD.read_bytes()).hexdigest()
    val_full = previous["validation"]["results"]["area"]["per_image"]
    val_total = sum(row["gt_px"] is not None for row in val_full)
    vt, vr = eval_tasks("validation",val_full)
    vc = features(backbone,vt,"validation")
    tasks, counts = train_tasks(limit)
    ft, pt, _, kept = features(backbone,tasks,"train")
    counts.update(train_views=len(kept), dropped_outside_crop=len(tasks)-len(kept),
                  gt_views_kept=sum(i<counts["gt_views"] for i in kept),
                  v4_views_kept=sum(i>=counts["gt_views"] for i in kept))
    target_x,target_y = soft_axis(pt[:,0],WIDTH*2,4.9),soft_axis(pt[:,1],HEIGHT*2,5.66)
    opt = torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=.00008)
    best = (float("inf"),None,None)
    history = []
    for epoch in range(1,epochs+1):
        head.train()
        loss_sum = 0.
        for idx in torch.randperm(len(ft)).split(64):
            xs,ys = head(ft[idx].float())
            loss = -(target_x[idx]*F.log_softmax(xs,dim=1)).sum(1).mean()
            loss -= (target_y[idx]*F.log_softmax(ys,dim=1)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),5.)
            opt.step()
            loss_sum += float(loss.detach())*len(idx)
        sched.step()
        _,vm,_ = compare(head,vc,vr,val_total,1.)
        history.append({"epoch":epoch,"loss":loss_sum/len(ft),"validation":vm})
        if vm["mae_px"] < best[0]:
            best = vm["mae_px"],epoch,{k:t.detach().clone() for k,t in head.state_dict().items()}
            torch.save({"head":best[2],"epoch":epoch,"source_sha256":hashlib.sha256(SOURCE.read_bytes()).hexdigest()},CKPT)
        print(f"epoch {epoch}/{epochs}: val MAE {vm['mae_px']:.2f} px; PCK50 {vm['within_50px']}/{val_total}",flush=True)
    head.load_state_dict(best[2])
    val = {str(w):compare(head,vc,vr,val_total,w) for w in (0.,.25,.5,.75,1.)}
    base = val["0.0"][0]
    options = [w for w,(_,m,_) in val.items()
               if m["within_25px"]>=base["within_25px"] and m["within_50px"]>=base["within_50px"]]
    weight = min(options,key=lambda w:val[w][1]["mae_px"])
    report = {"training":counts,"history":history,"best_epoch":best[1],"selected_blend_weight":float(weight),
              "architecture":"Official RTMPose-t CSPNeXt frozen; fine-tuned single-BASE RTMCC/SimCC head",
              "selection_rule":"Best raw validation MAE checkpoint; choose blend by validation MAE with PCK25 and PCK50 no worse than V4.",
              "source_weights_sha256":hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              "gold_sha256":previous["settings"]["gold_sha256"],
              "validation":{w:{"baseline":b,"metrics":m,"per_image":rows} for w,(b,m,rows) in val.items()}}
    REPORT.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print("Locked epoch",best[1],"and RTMPose blend weight",weight,flush=True)
    gold = previous["gold_ranking_repeat"]["results"]
    records = json.loads(GOLD.read_text(encoding="utf-8"))["records"]
    oracle = {row["filename"]:row["primary_box_xyxy"] for row in records if row.get("primary_box_xyxy")}
    report["gold"] = {}
    for key in ("area","confidence+tile"):
        tasks,rows = eval_tasks("gold",gold[key]["per_image"])
        cached = features(backbone,tasks,"gold "+key)
        report["gold"][key] = {}
        for label,w in (("rtmpose",1.),("locked_blend",float(weight))):
            base,m,detail = compare(head,cached,rows,200,w)
            report["gold"][key][label] = {"baseline":base,"metrics":m,"per_image":detail}
        print(key,report["gold"][key]["rtmpose"]["metrics"],flush=True)
    gt_tasks,gt_rows = eval_tasks("gold",gold["area"]["per_image"],oracle)
    feats,_,inverse,indices = features(backbone,gt_tasks,"gold GT-box")
    assert len(indices)==len(gt_rows)
    predicted = decode(head,feats,inverse)
    errors = np.linalg.norm(predicted-np.asarray([row["gt_px"] for row in gt_rows]),axis=1)
    report["gold"]["gt_box_diagnostic"] = {"metrics":describe(errors,200),
                                          "per_image":[{"image":r["image"],"error_px":float(e)}
                                                       for r,e in zip(gt_rows,errors)]}
    REPORT.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect-boxes",type=int)
    parser.add_argument("--deps", type=Path, default=Path("D:/LAB/tmp/v4-rtmpose-deps"))
    parser.add_argument("--train-limit", type=int, default=1400)
    parser.add_argument("--epochs", type=int, default=24)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    if args.collect_boxes is not None:
        collect_boxes(args.collect_boxes)
        return
    train(args.deps,args.train_limit,args.epochs)


if __name__ == "__main__":
    main()

"""Choose a heatmap decoder on train-stop and evaluate it on validation."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from train_roi_refiner_v4_pilot import (OUT, ROIHeatmapDSNT, ROIDataset,
                                        load_cohort)


SEED = 20261112
TEMPERATURES = (0.03, 0.05, 0.08, 0.12, 0.20, 0.35, 0.60, 1.0)


def decode(logits, temperature=None):
    b, _, h, w = logits.shape
    if temperature is None:
        indices = logits[:, 0].flatten(1).argmax(1)
        return torch.stack((indices % w / (w-1), indices // w / (h-1)), dim=1)
    probs = torch.softmax(logits.flatten(1) / temperature, dim=1).view(b, h, w)
    xs = torch.linspace(0., 1., w, device=logits.device)
    ys = torch.linspace(0., 1., h, device=logits.device)
    return torch.stack(((probs.sum(1)*xs).sum(1), (probs.sum(2)*ys).sum(1)), dim=1)


@torch.no_grad()
def predict_all(model, loader):
    model.eval(); rows=[]
    for images, _, meta, names in loader:
        logits=model(images)
        meta=meta.numpy()
        decoded={f"t{t:g}":decode(logits,t).numpy() for t in TEMPERATURES}
        decoded["argmax"]=decode(logits,None).numpy()
        for i,(name,m) in enumerate(zip(names,meta)):
            gx,gy,vx,vy,left,top,side=m.tolist()
            item={"image":name,"gt":[gx,gy],"v4":[vx,vy]}
            for key,points in decoded.items():
                px=left+float(points[i,0])*side; py=top+float(points[i,1])*side
                item[key]=[px,py]
                item[f"e_{key}"]=float(np.hypot(gx-px,gy-py))
            item["e_v4"]=float(np.hypot(gx-vx,gy-vy))
            rows.append(item)
    return rows


def metrics(rows,key,denominator):
    errs=[r[key] for r in rows]
    return {"n_scored":len(errs),"denominator":denominator,"mae_px":float(np.mean(errs)),
            "median_px":float(np.median(errs)),"p90_px":float(np.percentile(errs,90)),
            "pck25":sum(e<=25 for e in errs),"pck50":sum(e<=50 for e in errs)}


def main():
    torch.set_num_threads(8); torch.manual_seed(SEED); random.seed(SEED); np.random.seed(SEED)
    cohort=load_cohort(); train=[r for r in cohort["train"] if r.get("point_supervision") and r.get("selected")]
    rng=random.Random(SEED); rng.shuffle(train); stop=train[:max(40,round(len(train)*.2))]
    checkpoint=torch.load(OUT/"roi_heatmap_dsnt.pt",map_location="cpu",weights_only=False)
    model=ROIHeatmapDSNT(); model.load_state_dict(checkpoint["state_dict"]); model.eval()
    stop_loader=DataLoader(ROIDataset(stop,"train"),batch_size=32,shuffle=False)
    val_rows=cohort["validation"]
    val_loader=DataLoader(ROIDataset(val_rows,"validation"),batch_size=32,shuffle=False)
    stop_pred=predict_all(model,stop_loader); val_pred=predict_all(model,val_loader)
    names=[*(f"t{t:g}" for t in TEMPERATURES),"argmax"]
    baseline=metrics(stop_pred,"e_v4",len(stop))
    grid=[]
    for name in names:
        m=metrics(stop_pred,f"e_{name}",len(stop))
        eligible=(m["mae_px"]<baseline["mae_px"] and m["pck25"]>=baseline["pck25"]
                  and m["pck50"]>=baseline["pck50"] and m["p90_px"]<=baseline["p90_px"])
        grid.append({"decoder":name,"eligible":eligible,**m})
    choices=[x for x in grid if x["eligible"]]
    locked=min(choices,key=lambda x:x["mae_px"])["decoder"] if choices else "v4"
    report={"protocol":"Decoder chosen on train-stop with MAE/PCK/P90 guard; validation evaluated once; Gold not read.",
            "checkpoint_epoch":checkpoint["best_epoch"],"train_stop_v4":baseline,"train_stop_grid":grid,
            "locked_decoder":locked,
            "validation":{"v4":metrics(val_pred,"e_v4",len(val_rows)),
                          **{name:metrics(val_pred,f"e_{name}",len(val_rows)) for name in names}}}
    (OUT/"decoder_ablation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__": main()

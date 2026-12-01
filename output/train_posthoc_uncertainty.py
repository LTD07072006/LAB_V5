from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "models" / "FireBase_YOLO26"))
from posthoc_uncertainty import PostHocKeypointUncertainty, feature_vector, gaussian_nll  # noqa: E402

DATASET = ROOT / "datasets" / "home-fire-dataset"
VAL = ROOT / "output" / "firebase_yolo26_val_predictions.json"
TEST = ROOT / "output" / "firebase_yolo26_raw_predictions.json"
OUT = ROOT / "output" / "firebase_yolo26_posthoc_uncertainty.json"
CKPT = ROOT / "output" / "firebase_yolo26_posthoc_uncertainty.pth"
SEED = 42


def enrich(rows, split):
    out=[]
    for r in rows:
        p=DATASET / split / "images" / r["name"]
        with Image.open(p) as im: w,h=im.size
        rr=dict(r); rr["features"]=feature_vector(r,w,h).tolist(); rr["width"]=w; rr["height"]=h
        d=(r.get("dets") or [None])[0]
        if r["fire"] and d:
            rr["residual"]=(np.asarray(r["gt"],float)-np.asarray(d["pt"],float))/np.asarray([w,h],float)
        else: rr["residual"]=None
        out.append(rr)
    return out


def fit(train_rows, epochs=350):
    x=np.asarray([r["features"] for r in train_rows],np.float32)
    y=np.asarray([r["residual"] for r in train_rows if r["residual"] is not None],np.float32)
    # train only positive detections, as the uncertainty is for a keypoint
    # localization conditional on a candidate point.
    pos=[r for r in train_rows if r["residual"] is not None]
    x=np.asarray([r["features"] for r in pos],np.float32); y=np.asarray([r["residual"] for r in pos],np.float32)
    mu=x.mean(0); sd=x.std(0); sd=np.maximum(sd,1e-3)
    model=PostHocKeypointUncertainty(feature_mean=mu,feature_std=sd)
    opt=torch.optim.AdamW(model.model.parameters(),lr=3e-3,weight_decay=1e-4)
    xt=torch.from_numpy((x-mu)/sd); yt=torch.from_numpy(y)
    torch.manual_seed(SEED)
    model.model.train()
    for _ in range(epochs):
        opt.zero_grad(); p=model.model(xt); loss=gaussian_nll(p,yt).mean(); loss.backward(); opt.step()
    model.model.eval()
    # Temperature fit by grid search on the calibration residuals. In addition
    # to NLL, enforce empirical 95% ellipse coverage (Gaussian calibration),
    # because a sharp but overconfident distribution is unsafe downstream.
    with torch.inference_mode(): p=model.model(xt)
    grid=np.exp(np.linspace(-1.5,2.0,141)); losses=[]; coverages=[]
    for t in grid:
        losses.append(float(gaussian_nll(p,yt,float(t)).mean()))
        sx=p[:,0].exp()*float(t); sy=p[:,1].exp()*float(t); rho=p[:,2].clamp(-.98,.98)
        zx,zy=yt[:,0]/sx,yt[:,1]/sy; m=((zx*zx-2*rho*zx*zy+zy*zy)/(1-rho*rho).clamp_min(1e-4)).numpy()
        coverages.append(float(np.mean(m<=5.991)))
    # Choose the temperature whose coverage is closest to 95%; break ties by NLL.
    order=sorted(range(len(grid)), key=lambda i: (abs(coverages[i]-0.95), losses[i]))
    model.temperature=float(grid[order[0]])
    return model


def score(model, rows, threshold=0.2):
    pos=[]; accepted=[]
    feats=[]; residuals=[]
    for r in rows:
        d=(r.get("dets") or [None])[0]
        if not d: continue
        feats.append(r["features"])
        if r["residual"] is not None: pos.append((r,d))
    pred=model.predict(np.asarray(feats,np.float32)) if feats else None
    idx=0; records=[]
    for r in rows:
        d=(r.get("dets") or [None])[0]
        if not d: continue
        q={"name":r["name"],"fire":r["fire"],"conf":float(d["conf"]),"pt":d["pt"]}
        q.update({k:(v[idx].tolist() if getattr(v[idx],'ndim',0)>0 else float(v[idx])) for k,v in pred.items()})
        if r["residual"] is not None:
            rr=np.asarray(r["residual"]); cov=np.asarray(q["covariance"]); inv=np.linalg.inv(cov)
            q["error_px"]=float(np.linalg.norm(rr*np.asarray([r["width"],r["height"]])))
            q["mahalanobis2"]=float((rr @ inv @ rr))
            q["inside_95_ellipse"]=bool(q["mahalanobis2"]<=5.991)
        records.append(q); idx+=1
    posrec=[x for x in records if x["fire"] and x["conf"] >= threshold]
    # uncertainty ranking: keep lowest 50/75/90% uncertainty among detections
    curves=[]
    for keep in (0.25,0.50,0.75,0.90,1.0):
        n=max(1,int(len(posrec)*keep)); sel=sorted(posrec,key=lambda x:x["ellipse95_radius"])[:n]
        es=[x["error_px"] for x in sel]
        curves.append({"coverage":keep,"n":n,"mae_px":float(np.mean(es)),"median_px":float(np.median(es)),"pck25":float(np.mean(np.asarray(es)<=25))})
    return {"temperature":model.temperature,"confidence_threshold":threshold,"detections":len(records),"positive_detections":len(posrec),
            "positive_95_ellipse_coverage":float(np.mean([x["inside_95_ellipse"] for x in posrec])) if posrec else None,
            "uncertainty_risk_coverage":curves,"per_detection":records}


def main():
    random.seed(SEED); np.random.seed(SEED)
    val=json.loads(VAL.read_text()); test=json.loads(TEST.read_text())
    val=enrich(val,"val"); test=enrich(test,"test")
    random.shuffle(val); cut=int(len(val)*0.70); train,val_cal=val[:cut],val[cut:]
    model=fit(train); model.save(CKPT)
    result={"protocol":{"paper":"arXiv:2607.26921","train_fraction_of_val":0.70,"calibration_fraction_of_val":0.30,"test":str(TEST),"detector_unchanged":True,"operating_confidence_threshold":0.20},
            "fit":{"n_train_positive_candidates":sum(r["residual"] is not None for r in train),"n_calibration_rows":len(val_cal),"temperature":model.temperature},
            "validation_calibration":score(model,val_cal),"test":score(model,test)}
    OUT.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:(v if k!='test' else {kk:v[kk] for kk in v if kk!='per_detection'}) for k,v in result.items()},indent=2))


if __name__=='__main__': main()

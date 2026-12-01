from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
rows=json.loads((ROOT/'output/firebase_yolo26_raw_predictions.json').read_text())
TH=0.15

def summ(a):
    a=np.asarray(a,float)
    return {'n':len(a),'mae_px':float(a.mean()),'median_px':float(np.median(a)),
            'p90_px':float(np.percentile(a,90)),'pck10':float(np.mean(a<=10)),
            'pck25':float(np.mean(a<=25))} if len(a) else {}

def point(dets, mode):
    ds=[d for d in dets if float(d['conf'])>=TH]
    if not ds: return None
    ds=sorted(ds,key=lambda d:float(d['conf']),reverse=True)
    if mode=='top1': return np.asarray(ds[0]['pt'],float)
    if mode=='top3mean': ds=ds[:3]
    elif mode=='top5mean': ds=ds[:5]
    elif mode=='top3w': ds=ds[:3]
    elif mode=='cluster':
        c=np.asarray(ds[0]['pt'],float)
        ds=[d for d in ds if np.linalg.norm(np.asarray(d['pt'])-c)<=50]
    if mode in ('top3w','cluster'):
        w=np.asarray([float(d['conf'])**2 for d in ds]); p=np.asarray([d['pt'] for d in ds],float)
        return (p*w[:,None]).sum(0)/w.sum()
    p=np.asarray([d['pt'] for d in ds],float); return p.mean(0)

out={}
for mode in ('top1','top3mean','top5mean','top3w','cluster'):
    errs=[]; tp=fp=fn=0
    for r in rows:
        p=point(r['dets'],mode); accepted=p is not None
        if r['fire']:
            if accepted:
                tp+=1; errs.append(float(np.linalg.norm(p-np.asarray(r['gt'],float))))
            else: fn+=1
        elif accepted: fp+=1
    out[mode]={'tp':tp,'fn':fn,'fp':fp,'recall':tp/852,'precision':tp/(tp+fp),'f1':2*tp/(2*tp+fp+fn),'localization':summ(errs)}

(ROOT/'output/firebase_yolo26_keypoint_fusion.json').write_text(json.dumps({'threshold':TH,'strategies':out},indent=2))
print(json.dumps(out,indent=2))

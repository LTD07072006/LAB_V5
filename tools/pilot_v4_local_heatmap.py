"""Train a small local heatmap and ROI-presence head on grouped V4 OOF crops."""
from __future__ import annotations

import argparse
import json
import math
import sys
from itertools import product
from pathlib import Path
from time import perf_counter

import cv2
import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from evaluate_unified_verifier import detection_record, inputs, label_inputs, measure_runs
import v4_pairwise_verifier as v


GRID = 24
SIZE = 96
LATENCY_SCOPE = 'ROI extraction, presence head and any authorized heatmap decode, no detector or image decode'


class LocalHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3,16,3,2,1),nn.ReLU(),nn.Conv2d(16,24,3,2,1),nn.ReLU(),
                                      nn.Conv2d(24,32,3,1,1),nn.ReLU())
        self.presence = nn.Linear(32,1)
        self.heatmap = nn.Conv2d(32,1,1)

    def forward(self,image):
        features=self.features(image)
        return self.heatmap(features).flatten(1),self.presence(features.mean((2,3))).flatten()


def extract(image,base):
    h,w=image.shape[:2]
    x,y=base.point
    side=max(72.,min(220.,.85*max(base.box[2]-base.box[0],base.box[3]-base.box[1])))
    x0=max(0,math.floor(x-.50*side))
    x1=min(w,math.ceil(x+.50*side))
    y0=max(0,math.floor(y-.45*side))
    y1=min(h,math.ceil(y+.55*side))
    if x1<=x0 or y1<=y0:
        return None,None
    patch=cv2.resize(image[y0:y1,x0:x1],(SIZE,SIZE),interpolation=cv2.INTER_AREA)
    return patch,(x0,y0,x1,y1)


def inside(gt,roi):
    return gt is not None and roi is not None and roi[0]<=gt[0]<=roi[2] and roi[1]<=gt[1]<=roi[3]


def training_examples(rows):
    result=[]
    for item in rows:
        pool=v.prepared_candidates(item['candidates'])
        base=v.oof_base(pool)
        if base is None:
            continue
        image=cv2.imread(str(v.DATA/'train/images'/item['image']))
        if image is None:
            raise FileNotFoundError(item['image'])
        patch,roi=extract(image,base)
        if patch is None:
            continue
        assigned=next(float(c['gt_iou']) for c in item['candidates'] if v.Detection.from_record(c)==base)
        gt=item['gt_px']
        valid=inside(gt,roi) and assigned>=.25
        normalized=((gt[0]-roi[0])/(roi[2]-roi[0]),(gt[1]-roi[1])/(roi[3]-roi[1])) if valid else (0.,0.)
        result.append({'image':item['image'],'patch':patch,'roi':roi,'base':base,'gt':gt,'present':valid,
                       'normalized':normalized})
    return result


def tensor(batch):
    return torch.as_tensor(np.ascontiguousarray(np.asarray(batch).transpose(0,3,1,2))).float()/255.


def fit(rows,epochs):
    network=LocalHead()
    optimizer=torch.optim.AdamW(network.parameters(),lr=.002,weight_decay=.002)
    data=tensor([r['patch'] for r in rows])
    t=torch.tensor([r['normalized'] for r in rows])
    present=torch.tensor([r['present'] for r in rows],dtype=torch.float32)
    gy,gx=torch.meshgrid(torch.arange(GRID),torch.arange(GRID),indexing='ij')
    coordinates=torch.stack((gx.flatten(),gy.flatten()),dim=-1)
    dist=torch.sum((coordinates[None]-(GRID-1)*t[:,None])**2,dim=-1)
    heat_target=torch.softmax(-dist/(2.*1.25**2),dim=-1)
    for epoch in range(epochs):
        for indices in torch.randperm(len(rows)).split(64):
            logits,visibility=network(data[indices])
            mask=present[indices]
            heatloss=-(heat_target[indices]*F.log_softmax(logits,dim=1)).sum(1)
            loss=(heatloss*mask).sum()/mask.sum().clamp_min(1.) + F.binary_cross_entropy_with_logits(visibility,mask)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        print(f'Heatmap epoch {epoch+1}/{epochs}',flush=True)
    return network.eval()


def decode(heat,rois):
    probability=torch.softmax(heat,dim=1).numpy().reshape(-1,GRID,GRID)
    points=[]
    for p,roi in zip(probability,rois,strict=True):
        iy,ix=np.unravel_index(p.argmax(),p.shape)
        y0,y1=max(0,iy-1),min(GRID,iy+2)
        x0,x1=max(0,ix-1),min(GRID,ix+2)
        weights=p[y0:y1,x0:x1]
        weights=weights/weights.sum()
        px=float((weights.sum(axis=0)*np.arange(x0,x1)).sum())/(GRID-1)
        py=float((weights.sum(axis=1)*np.arange(y0,y1)).sum())/(GRID-1)
        points.append((roi[0]+px*(roi[2]-roi[0]),roi[1]+py*(roi[3]-roi[1])))
    return points


@torch.inference_mode()
def predict(network,patches,rois):
    heat,visibility=network(tensor(patches))
    return decode(heat,rois),visibility.numpy()


@torch.inference_mode()
def refine_if_present(network,calibrator,patch,roi,base,policy):
    features=network.features(tensor([patch]))
    logits=network.presence(features.mean((2,3))).numpy()
    probability=float(calibrator.predict_proba(logits)[0,1])
    if not policy or probability<policy['presence']:
        return base,probability
    point=decode(network.heatmap(features).flatten(1),[roi])[0]
    return choose(base,point,probability,policy),probability


def predict_examples(network,examples):
    points,logits=[],[]
    for offset in range(0,len(examples),64):
        batch=examples[offset:offset+64]
        p,q=predict(network,[r['patch'] for r in batch],[r['roi'] for r in batch])
        points.extend(p)
        logits.extend(q)
    return points,np.asarray(logits).reshape(-1,1)


def choose(base,refined,roi_probability,policy):
    if policy and roi_probability>=policy['presence'] and math.dist(base,refined)<=policy['max_move_px']:
        return refined
    return base


def tune(examples,points,probabilities):
    baseline=[v.point_error(r['base'].point,r['gt']) for r in examples]
    base=v.metric_values(baseline,baseline,[False]*len(baseline))
    trials=[]
    for presence,max_move in product((.85,.90,.95,.98),(15.,25.,40.)):
        policy={'presence':presence,'max_move_px':max_move}
        selected=[choose(r['base'].point,p,q,policy) for r,p,q in zip(examples,points,probabilities,strict=True)]
        errors=[v.point_error(p,r['gt']) for r,p in zip(examples,selected,strict=True)]
        metrics=v.metric_values(baseline,errors,[p!=r['base'].point for r,p in zip(examples,selected,strict=True)])
        safe=(metrics['new100']==0 and metrics['mean_px']<base['mean_px'] and metrics['over100']<=base['over100']
              and metrics['pck25']>=base['pck25'] and metrics['pck50']>=base['pck50'])
        trials.append({'policy':policy,'metrics':metrics,'safe':safe})
    locked=min((t for t in trials if t['safe']),key=lambda t:(t['metrics']['over100'],t['metrics']['mean_px']),default=None)
    return locked['policy'] if locked else None,{'baseline':base,'selected':locked,'grid':trials}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs',type=int,default=8)
    parser.add_argument('--save-dir',type=Path,default=v.OUT/'p2')
    args=parser.parse_args()
    torch.manual_seed(v.SEED)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    args.save_dir.mkdir(parents=True,exist_ok=True)
    state=joblib.load(v.OUT/'pairwise_verifier.joblib')
    training=training_examples([r for i in range(3) for r in v.load_rows(v.CACHE/f'oof_fold{i}.jsonl')])
    stop=training_examples(v.load_rows(v.CACHE/'train_stop.jsonl'))
    cal_names,lock_names=set(state['calibration_images']),set(state['lock_images'])
    calibration=[r for r in stop if r['image'] in cal_names]
    lock=[r for r in stop if r['image'] in lock_names]
    network=fit(training,args.epochs)
    _,cal_logits=predict_examples(network,calibration)
    with threadpool_limits(limits=2):
        calibrator=LogisticRegression(C=100.,max_iter=500).fit(cal_logits,[r['present'] for r in calibration])
        points,lock_logits=predict_examples(network,lock)
        policy,stop_report=tune(lock,points,calibrator.predict_proba(lock_logits)[:,1])
    v.write_json(args.save_dir/'train_stop.json',stop_report)
    torch.save({'state_dict':network.state_dict(),'policy':policy},args.save_dir/'local_heatmap.pt')
    joblib.dump(calibrator,args.save_dir/'roi_calibrator.joblib')
    print(f'Local heatmap locked policy: {policy}',flush=True)
    cache=v.CACHE/'validation.jsonl'
    frozen,pools=inputs(cache)
    runs=[]
    for i,name in enumerate(frozen,1):
        image=cv2.imread(str(v.DATA/'val/images'/name))
        if image is None:
            raise FileNotFoundError(name)
        h,w=image.shape[:2]
        base=frozen[name]
        start=perf_counter()
        patch,roi=extract(image,base) if base else (None,None)
        source=detection_record(base)
        prediction=source.copy() if source else None
        presence=None
        if patch is not None:
            prediction['point'],presence=refine_if_present(network,calibrator,patch,roi,base.point,policy)
        moved=prediction is not None and prediction['point']!=base.point
        if moved:
            prediction['source']='local_heatmap'
        points=[c.point for c in pools[name] if v.valid_in_image(c,w,h)]
        runs.append({'image':name,'width':w,'height':h,'presence':presence,'roi_tight':base.box if base else None,
                     'roi_extended':roi,'oracle_raw':points,'oracle_unfiltered':points,'oracle_hard':points,
                     'variants':{'v4':{'prediction':source,'changed':False,'replay_ms':None},
                                 'heatmap':{'prediction':prediction,'changed':moved,'replay_ms':1000*(perf_counter()-start)}}})
        if i%250==0:
            print(f'Blind heatmap {i}/1300',flush=True)
    (args.save_dir/'predictions.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in runs),encoding='utf-8')
    labels=label_inputs(cache)
    measured,_,_=measure_runs(runs,labels,args.save_dir,extended_roi_name='Local heatmap ROI',replay_scope=LATENCY_SCOPE)
    v.write_json(args.save_dir/'summary.json',{'protocol':'Isolated local ROI pilot on V4, no detector or P0 policy replacement.',
                 'training_crops':len(training),'train_roi_positive':sum(r['present'] for r in training),'policy':policy,
                 'roi_contains_gt_among_refinements':sum(r['variants']['heatmap']['changed'] and inside(labels[r['image']][0],r['roi_extended']) for r in runs),
                 'variants':measured})
    print(measured['heatmap']['metrics'],flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()

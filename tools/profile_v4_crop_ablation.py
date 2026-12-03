"""Profile full960, tile960 and crop extensions on a fixed unlabeled CPU sample."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

import benchmark_v4_resolution_tile as infer
from evaluate_unified_verifier import csv_write, inputs, label_inputs
from fix_v4_tile_candidate_retention import get_tile_candidates
import v4_pairwise_verifier as v


def full_view(model,image):
    result = model.predict(image,imgsz=960,conf=.15,iou=.65,max_det=100,rect=False,device='cpu',verbose=False)[0]
    return [{'box':b,'point':p,'conf':c,'kp_conf':kp,'source':'full960'}
            for b,p,c,kp in infer.read_detections(result) if p is not None]


def from_roi(model,image,box,extend):
    h,w=image.shape[:2]
    x,y,r,b=box
    x,y=max(0,math.floor(x)),max(0,math.floor(y))
    r,b=min(w,math.ceil(r)),min(h,math.ceil(b+extend*(b-y)))
    if r<=x or b<=y:
        return []
    view=(image[y:b,x:r],x,y)
    return get_tile_candidates(model,image,views=[view],conf=.15)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples',type=int,default=12)
    parser.add_argument('--save-dir',type=Path,default=v.OUT/'p1')
    args=parser.parse_args()
    if not 2<=args.samples<=1300:
        raise ValueError('Sample count must be between 2 and 1300')
    args.save_dir.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    cache=v.CACHE/'validation.jsonl'
    frozen,_=inputs(cache)
    names=np.random.default_rng(v.SEED).choice(sorted(frozen),args.samples,replace=False)
    model=infer.YOLO(str(infer.V4))
    first=cv2.imread(str(v.DATA/'val/images'/names[0]))
    results=[]
    with torch.inference_mode():
        full_view(model,first)
        get_tile_candidates(model,first,views=infer.tiles(first),conf=.15)
        for i,name in enumerate(names,1):
            image=cv2.imread(str(v.DATA/'val/images'/name))
            if image is None:
                raise FileNotFoundError(name)
            base=frozen[name]
            branches={'full960':lambda:full_view(model,image),
                      'tile960':lambda:get_tile_candidates(model,image,views=infer.tiles(image),conf=.15)}
            if base is not None:
                branches.update({'tight_roi960':lambda:from_roi(model,image,base.box,0.),
                                 'down_roi960':lambda:from_roi(model,image,base.box,.25)})
            for branch,run in branches.items():
                start=perf_counter()
                outputs=run()
                elapsed=1000*(perf_counter()-start)
                h,w=image.shape[:2]
                pool=[d for c in outputs if v.valid_in_image((d:=v.Detection.from_record(c)),w,h)]
                top=max((c for c in pool if c.confidence>=.25),key=lambda c:(v.area(c.box),c.confidence),default=None)
                results.append({'image':str(name),'branch':branch,'ms':elapsed,'candidates':len(pool),
                                'point':top.point if top else None,'pool':[c.point for c in pool]})
            print(f'CPU profile {i}/{len(names)}',flush=True)
    (args.save_dir/'profile_predictions.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in results),encoding='utf-8')
    labels=label_inputs(cache)
    table=[]
    for branch in ('full960','tile960','tight_roi960','down_roi960'):
        run=[r for r in results if r['branch']==branch]
        positive=[r for r in run if labels[r['image']][0] is not None]
        errors=[v.point_error(r['point'],labels[r['image']][0]) for r in positive]
        finite=[e for e in errors if math.isfinite(e)]
        latencies=[r['ms'] for r in run]
        table.append({'branch':branch,'images':len(run),'positive':len(positive),'missing':len(errors)-len(finite),
                      'top1_mean_px':float(np.mean(finite)) if finite else None,
                      'top1_pck25':sum(e<=25 for e in errors),'top1_pck50':sum(e<=50 for e in errors),
                      'top1_over100':sum(e>100 for e in finite),
                      'oracle100':sum(any(math.dist(p,labels[r['image']][0])<=100 for p in r['pool']) for r in positive),
                      'p50_ms':float(np.percentile(latencies,50)),'p95_ms':float(np.percentile(latencies,95))})
    csv_write(args.save_dir/'crop_latency_pilot.csv',table)
    v.write_json(args.save_dir/'crop_latency_protocol.json',{'seed':v.SEED,'images':names.tolist(),'device':'CPU, 4 Torch threads',
                 'timing':'Includes YOLO inference and geometry decoding, excludes image loading. Full and tile are separate arms.',
                 'scope':'Fixed unlabeled sample; top1 is diagnostic and does not run the P0 verifier.',
                 'checkpoint':str(infer.V4),'checkpoint_sha256':v.digest(infer.V4)})
    print(json.dumps(table,indent=2),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()

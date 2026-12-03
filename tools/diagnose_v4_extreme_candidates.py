"""Explore independent full/flip/tile candidates for the known validation failures.

This is a diagnostic on selected failures, not a model-selection benchmark.
Scores never use GT to select a candidate; the oracle is explicitly diagnostic.
"""
import hashlib
import json
import math
import argparse
import random
from pathlib import Path
import cv2
from ultralytics import YOLO
from benchmark_v4_inference import WEIGHTS, candidates, tiles
from collect_v4_crop_views import WEIGHTS_SHA256
from normalize_v4_cohort_exif import DATA, OUT


def main():
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--train-stop',action='store_true',help='Evaluate fixed train-stop instead of selected validation failures')
    group.add_argument('--train-fit',action='store_true',help='Collect candidates on the disjoint train-fit split')
    args=parser.parse_args()
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != WEIGHTS_SHA256:
        raise ValueError('Unexpected V4 checkpoint')
    cohort=json.loads((OUT/'cohort.json').read_text(encoding='utf-8'))
    if args.train_stop or args.train_fit:
        train=[r for r in cohort['train'] if r.get('point_supervision') and r.get('selected')]
        random.Random(20261112).shuffle(train)
        n_stop=max(40,round(.2*len(train)))
        cases=train[:n_stop] if args.train_stop else train[n_stop:]; split='train'
        report_path=OUT/('multiview_train_stop.json' if args.train_stop else 'multiview_train_fit.json')
    else:
        cases=[r for r in cohort['validation'] if r.get('selected') is None or
               math.dist(r['gt_px'],r['selected']['point'])>100]; split='val'
        report_path=OUT/'extreme_candidate_diagnostic.json'
    model=YOLO(str(WEIGHTS)); records=[]
    for i,row in enumerate(cases,1):
        path=DATA/split/'images'/row['image']; image=cv2.imread(str(path)); h,w=image.shape[:2]
        regions=[image,cv2.flip(image,1)]; tile_views=list(tiles(image)); regions.extend(x[0] for x in tile_views)
        predictions=model.predict(regions,imgsz=768,conf=.15,iou=.7,batch=6,rect=False,device='cpu',verbose=False)
        pool=[]
        for j,result in enumerate(predictions):
            for c in candidates(result,'full' if j==0 else 'flip' if j==1 else f'tile{j-2}',
                                (0,0) if j<2 else tile_views[j-2][1]):
                x0,y0,x1,y1=c.box; px,py=c.point
                if j==1:
                    x0,x1=w-x1,w-x0; px=w-1-px
                pool.append({'source':c.source,'point':[px,py],'box':[x0,y0,x1,y1],
                             'conf':c.conf,'kp_conf':c.kp_conf})
        selected=max(pool,key=lambda c:c['conf'],default=None)
        # GT is used only after predictions are collected, to measure coverage.
        oracle=min(pool,key=lambda c:math.dist(row['gt_px'],c['point']),default=None)
        records.append({'image':row['image'],'n_candidates':len(pool),
                        'v4_error_px':math.dist(row['gt_px'],row['selected']['point']) if row.get('selected') else None,
                        'confidence_choice':selected,
                        'confidence_error_px':math.dist(row['gt_px'],selected['point']) if selected else None,
                        'oracle_diagnostic':oracle,
                        'oracle_error_px':math.dist(row['gt_px'],oracle['point']) if oracle else None,
                        'candidates':pool})
        print(f"{i}/{len(cases)} {row['image']} candidates={len(pool)}",flush=True)
        report_path.write_text(json.dumps({'protocol':('Train-stop fixed split' if args.train_stop else 'Train-fit fixed split') if (args.train_stop or args.train_fit) else 'Selected validation failures only', 'note':'Confidence choice uses no GT; oracle uses GT and is diagnostic; no background or full-cohort evaluation.', 'records':records},indent=2),encoding='utf-8')


if __name__=='__main__': main()

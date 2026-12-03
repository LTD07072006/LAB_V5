"""Generate inspectable V4 box/keypoint proposals without ground-truth input.

The 11 default images are the previously reviewed validation cases. Original,
horizontal flip and four overlapping tiles are inferred independently. Every
keypoint hypothesis is preserved even when overlapping boxes are grouped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import cv2
from ultralytics import YOLO
from benchmark_v4_inference import WEIGHTS, candidates, tiles
from collect_v4_crop_views import WEIGHTS_SHA256
from normalize_v4_cohort_exif import DATA, ROOT

NAMES = ('val_1194', 'val_1003', 'val_228', 'val_489', 'val_91', 'val_362',
         'val_815', 'val_1149', 'val_38', 'val_724', 'val_568')
OUT = ROOT / 'output/v4_box_proposals_11'


def iou(a, b):
    x0, y0, x1, y1 = a; u0, v0, u1, v1 = b
    inter = max(0., min(x1,u1)-max(x0,u0))*max(0., min(y1,v1)-max(y0,v0))
    union = max(0., x1-x0)*max(0., y1-y0)+max(0., u1-u0)*max(0., v1-v0)-inter
    return inter/union if union > 0 else 0.


def expanded(box, factor, width, height):
    x0,y0,x1,y1=box; cx=(x0+x1)/2; cy=(y0+y1)/2
    half_w=(x1-x0)*factor/2; half_h=(y1-y0)*factor/2
    return [max(0.,cx-half_w),max(0.,cy-half_h),min(float(width),cx+half_w),min(float(height),cy+half_h)]


def expanded_context(box, width, height):
    """Add at least 48 original-image pixels around each detection."""
    x0,y0,x1,y1=box
    pad_x=max(48.,.25*(x1-x0)); pad_y=max(48.,.25*(y1-y0))
    return [max(0.,x0-pad_x),max(0.,y0-pad_y),min(float(width),x1+pad_x),min(float(height),y1+pad_y)]


def group_boxes(proposals, width, height, threshold):
    """Greedy box grouping, preserving all original candidates and points."""
    groups=[]
    for proposal in sorted(proposals,key=lambda p:p['confidence'],reverse=True):
        group=next((g for g in groups if iou(g['box'],proposal['box']) >= threshold),None)
        if group is None:
            box=proposal['box']
            group={'id':len(groups)+1,'box':box,'max_confidence':proposal['confidence'],
                   'roi_1_2x':expanded(box,1.2,width,height),'roi_1_5x':expanded(box,1.5,width,height),
                   'roi_2x':expanded(box,2.,width,height),
                   'roi_context_min48px':expanded_context(box,width,height),
                   'members':[]}
            groups.append(group)
        group['members'].append(proposal)
    return groups


def generate(model, path, conf, device, threshold):
    image=cv2.imread(str(path))
    if image is None:raise ValueError(f'Cannot decode image: {path}')
    height,width=image.shape[:2]
    tile_views=list(tiles(image))
    inputs=[image,cv2.flip(image,1)]+[tile for tile,_ in tile_views]
    results=model.predict(inputs,imgsz=768,conf=conf,iou=.7,batch=6,rect=False,device=device,verbose=False)
    if len(results)!=len(inputs):raise ValueError(f'Unexpected batch output for {path}')
    proposals=[]
    for index,result in enumerate(results):
        source='full' if index==0 else 'flip' if index==1 else f'tile{index-2}'
        offset=(0,0) if index<2 else tile_views[index-2][1]
        for item in candidates(result,source,offset):
            x0,y0,x1,y1=item.box; px,py=item.point
            if index==1:
                x0,x1=width-x1,width-x0
                px=width-1-px
            box=[max(0.,x0),max(0.,y0),min(float(width),x1),min(float(height),y1)]
            if box[2]<=box[0] or box[3]<=box[1]:continue
            if not all(math.isfinite(v) for v in (*box,px,py,item.conf,item.kp_conf)):continue
            proposals.append({'source':source,'box':box,'point':[px,py],
                              'confidence':item.conf,'keypoint_confidence':item.kp_conf,
                              'point_in_image':0<=px<width and 0<=py<height})
    groups=group_boxes(proposals,width,height,threshold)
    return image,{'image':path.name,'image_path':str(path),'upright_size':[width,height],
                  'n_detections':len(proposals),'n_groups':len(groups),'groups':groups}


def overlay(image, record, path):
    canvas=image.copy(); colors=[(0,255,255),(255,160,0),(255,0,255),(0,200,0),(0,90,255),(255,80,80)]
    for group in record['groups']:
        color=colors[(group['id']-1)%len(colors)]
        x0,y0,x1,y1=[round(v) for v in group['box']]
        cv2.rectangle(canvas,(x0,y0),(x1,y1),color,2)
        text=f"{group['id']} {group['max_confidence']:.2f}"
        cv2.putText(canvas,text,(max(0,x0),max(16,y0-4)),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),4,cv2.LINE_AA)
        cv2.putText(canvas,text,(max(0,x0),max(16,y0-4)),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2,cv2.LINE_AA)
        px,py=group['members'][0]['point']
        if 0<=px<canvas.shape[1] and 0<=py<canvas.shape[0]:
            cv2.drawMarker(canvas,(round(px),round(py)),color,cv2.MARKER_CROSS,18,2)
    if not cv2.imwrite(str(path),canvas):raise RuntimeError(f'Failed to write {path}')


def roi_overlay(image, record, path):
    canvas=image.copy(); colors=[(0,255,255),(255,160,0),(255,0,255),(0,200,0),(0,90,255),(255,80,80)]
    for group in record['groups']:
        color=colors[(group['id']-1)%len(colors)]
        x0,y0,x1,y1=[round(v) for v in group['roi_context_min48px']]
        cv2.rectangle(canvas,(x0,y0),(x1,y1),color,2)
        text=f"{group['id']} ROI min48"
        cv2.putText(canvas,text,(max(0,x0),max(16,y0-4)),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),4,cv2.LINE_AA)
        cv2.putText(canvas,text,(max(0,x0),max(16,y0-4)),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2,cv2.LINE_AA)
    if not cv2.imwrite(str(path),canvas):raise RuntimeError(f'Failed to write {path}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images',nargs='*',type=Path,help='Image paths; defaults to the 11 validation cases')
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--confidence',type=float,default=.15)
    parser.add_argument('--group-iou',type=float,default=.55)
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    if not 0<=args.confidence<=1 or not 0<args.group_iou<=1:parser.error('Invalid confidence or IoU')
    digest=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    if digest!=WEIGHTS_SHA256:raise ValueError('Unexpected V4 checkpoint')
    paths=args.images or [DATA/'val'/'images'/f'{name}.jpg' for name in NAMES]
    if len({p.name for p in paths})!=len(paths):raise ValueError('Duplicate image names')
    args.out.mkdir(parents=True,exist_ok=True); (args.out/'overlays').mkdir(exist_ok=True)
    (args.out/'roi_overlays').mkdir(exist_ok=True)
    model=YOLO(str(WEIGHTS)); records=[]
    for path in paths:
        image,record=generate(model,path,args.confidence,args.device,args.group_iou)
        overlay(image,record,args.out/'overlays'/path.name)
        roi_overlay(image,record,args.out/'roi_overlays'/path.name)
        records.append(record)
        print(f"{len(records)}/{len(paths)} {path.name}: {record['n_detections']} detections in {record['n_groups']} groups",flush=True)
        (args.out/'proposals.json').write_text(json.dumps({'protocol':{'weights_sha256':digest,'views':['full','flip','tile0','tile1','tile2','tile3'],
              'confidence_threshold':args.confidence,'group_iou':args.group_iou,'ground_truth_used_for_proposals':False,
              'group_order':'representative detection confidence, not an automatic correct-fire decision',
              'roi_note':'ROI 1.2x, 1.5x, 2x and context-min48px are deterministic expansions of each group representative, not detector predictions.',
              'coordinates':'EXIF-upright pixels in the original image'},'records':records},indent=2),encoding='utf-8')


if __name__=='__main__':main()

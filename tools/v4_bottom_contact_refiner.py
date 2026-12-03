"""Benchmark bounded V4 contact refinements on the frozen single-point split."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

import v4_pairwise_verifier as v
from evaluate_unified_verifier import csv_write, inputs, label_inputs


OUT = v.ROOT/'output/v4_bottom_contact'
SHIFT_CAP = 35.
KEYPOINT_MIN = .40
EDGE_MIN = .035
CROP_PEAK_MIN = .12
CACHE_SCORE_FOR_NO_CROP = .55
SCORE_WEIGHTS = (.55, .35, .10)
STOP_WEIGHTS = v.CACHE/'folds/fold0/weights/last.pt'
VAL_WEIGHTS = v.ROOT/'kaggle_outputs/flamefoot-train/runs/v4_targeted/weights/best.pt'


@dataclass(frozen=True)
class Region:
    box: tuple[float, float, float, float]
    radius: float


@dataclass(frozen=True)
class Field:
    x: int
    y: int
    gradient: np.ndarray


@dataclass(frozen=True)
class Option:
    detection: v.Detection
    shift: float
    edge: float
    score: float


@dataclass
class Frame:
    base: v.Detection | None
    region: Region | None
    raw: tuple[v.Detection, ...]
    crop: tuple[v.Detection, ...]
    options_768: tuple[Option, ...]
    options_960: tuple[Option, ...]
    options_contact: tuple[Option, ...]
    needs_crop: bool
    peak_edge: float
    feature_ms: float
    crop_ms: float


def contact_zone(base, width, height):
    if not v.valid_in_image(base,width,height):
        return None
    x0,y0,x1,y1=base.box
    w,h=x1-x0,y1-y0
    px,py=base.point
    bounds=(max(0.,px-.15*w),max(0.,y1-.10*h,py-3.),
            min(math.nextafter(float(width),0.),px+.15*w),
            min(math.nextafter(float(height),0.),y1+.25*h))
    radius=min(SHIFT_CAP,.25*h)
    if bounds[0]>bounds[2] or bounds[1]>bounds[3] or radius<=0.:
        return None
    region=Region(bounds,radius)
    return region if math.dist(base.point,clip_point(base.point,bounds))<=radius else None


def clip_point(point, box):
    x,y=point
    left,top,right,bottom=box
    return max(left,min(right,x)),max(top,min(bottom,y))


def contains(box, point, eps=0.):
    return box[0]-eps<=point[0]<=box[2]+eps and box[1]-eps<=point[1]<=box[3]+eps


def feasible(region, base, point):
    return region is not None and contains(region.box,point) and 1e-6<math.dist(base.point,point)<=region.radius


def contact_field(image, base, region):
    # Only sample the part of the CSZ within reach of the circular shift budget.
    h,w=image.shape[:2]
    px,py=base.point
    left,top,right,bottom=region.box
    r=region.radius
    x=max(0,math.floor(max(left,px-r))-5)
    y=max(0,math.floor(max(top,py-r))-5)
    x1=min(w,math.ceil(min(right,px+r))+6)
    y1=min(h,math.ceil(min(bottom,py+r))+6)
    patch=image[y:y1,x:x1]
    gray=cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)/255.
    # Positive when intensity drops in the downward image direction.
    edge=np.clip(-cv2.Sobel(cv2.blur(gray,(5,1)),cv2.CV_32F,0,1,ksize=3,scale=.25),0.,1.)
    return Field(x,y,edge)


def edge_at(field, point):
    x=int(round(point[0]))-field.x
    y=int(round(point[1]))-field.y
    h,w=field.gradient.shape
    if not (0<=x<w and 0<=y<h):
        return None
    value=float(field.gradient[y,x])
    peak=float(field.gradient[max(0,y-2):y+3,x].max())
    return value if value>=EDGE_MIN and value>=.90*peak else None


def peak_in_reach(field, region, base):
    yy,xx=np.ogrid[:field.gradient.shape[0],:field.gradient.shape[1]]
    xx,yy=xx+field.x,yy+field.y
    left,top,right,bottom=region.box
    r2=(xx-base.point[0])**2+(yy-base.point[1])**2
    valid=(left<=xx)&(xx<=right)&(top<=yy)&(yy<=bottom)&(r2>1e-12)&(r2<=region.radius**2)
    return float(field.gradient[valid].max()) if valid.any() else 0.


def rank_candidates(base, region, field, candidates):
    options=[]
    if region is None:
        return ()
    for d in candidates:
        if d.keypoint_confidence<KEYPOINT_MIN or not feasible(region,base,d.point):
            continue
        edge=edge_at(field,d.point)
        if edge is None:
            continue
        move=math.dist(base.point,d.point)
        w1,w2,w3=SCORE_WEIGHTS
        score=w1*d.keypoint_confidence+w2*edge-w3*move/SHIFT_CAP
        options.append(Option(d,move,edge,score))
    return tuple(sorted(options,key=lambda o:(-o.score,o.shift,o.detection.source,o.detection.point)))


def warm_contact_options(image, base, region):
    """Find a compact warm-colour component within the exact contact band."""
    left, top, right, bottom = region.box
    x0, y0, x1, y1 = math.ceil(left), math.ceil(top), math.floor(right) + 1, math.floor(bottom) + 1
    if x1 - x0 < 3 or y1 - y0 < 3:
        return ()
    patch = image[y0:y1, x0:x1].astype(np.float32) / 255.
    yy, xx = np.ogrid[y0:y1, x0:x1]
    reachable = (xx - base.point[0])**2 + (yy - base.point[1])**2 <= region.radius**2
    blue, green, red = np.moveaxis(patch, -1, 0)
    chroma = red - np.maximum(green, blue)
    mask = ((chroma >= .18) & (red >= .48) & reachable).astype(np.uint8)
    # Thin warm filaments can connect two otherwise independent contact lobes.
    kernel_width = max(3, int(.35 * (x1 - x0)) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, kernel_width), dtype=np.uint8),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    options = []
    for i in range(1, count):
        _, row, width, height, area = stats[i]
        if row == 0 or row + height == y1 - y0 or height < 3 or area < 9 or width < .35 * (x1 - x0):
            continue
        candidate = (float(centers[i, 0] + x0), float(centers[i, 1] + y0))
        if not feasible(region, base, candidate):
            continue
        strength = float(chroma[labels == i].mean())
        coverage = width / (x1 - x0)
        fill = area / (width * height)
        shift = math.dist(base.point, candidate)
        score = .58 * strength + .30 * coverage + .12 * fill - .10 * shift / SHIFT_CAP
        detection = v.Detection(candidate, base.box, base.confidence, base.keypoint_confidence, 'warm_contact')
        options.append(Option(detection, shift, strength, score))
    return tuple(sorted(options, key=lambda o: (-o.score, o.shift, o.detection.point)))


def refine_keypoint(image, point, box, threshold, confidence=1.):
    """Runtime entry point for the standalone warm-contact variant."""
    base = v.Detection.from_record({'point': point, 'box': box, 'conf': confidence}, 'full640')
    height, width = image.shape[:2]
    region = contact_zone(base, width, height)
    if threshold is None or region is None:
        return point, None
    options = warm_contact_options(image, base, region)
    if not options or options[0].score < threshold:
        return point, None
    chosen = options[0]
    return chosen.detection.point, {'shift_px': chosen.shift, 'score': chosen.score, 'source': chosen.detection.source}


def crop_bounds(base,width,height):
    x,y,r,b=base.box
    w,h=r-x,b-y
    half=max(48.,.45*w)
    left=max(0,math.floor(base.point[0]-half))
    right=min(width,math.ceil(base.point[0]+half))
    top=max(0,math.floor(b-max(48.,.60*h)))
    bottom=min(height,math.ceil(b+.25*h))
    return left,top,right,bottom


class CropDetector:
    def __init__(self, checkpoint):
        self.checkpoint=checkpoint
        self.model=None

    def predict(self, image, base):
        height,width=image.shape[:2]
        left,top,right,bottom=crop_bounds(base,width,height)
        if left>=right or top>=bottom:
            return (),0.
        from ultralytics import YOLO
        import torch

        patch=image[top:bottom,left:right]
        kwargs={'imgsz':960,'conf':.15,'iou':.65,'device':'cpu','rect':True,'verbose':False,'max_det':100}
        if self.model is None:
            torch.set_num_threads(4)
            self.model=YOLO(str(self.checkpoint))
            self.model.predict(patch,**kwargs)  # Initialize before timing.
        start=perf_counter()
        result=self.model.predict(patch,**kwargs)[0]
        elapsed=1000*(perf_counter()-start)
        detections=[]
        if result.keypoints is None:
            return (),elapsed
        kp=result.keypoints.conf
        if kp is None:
            return (),elapsed
        for box,point,conf,s in zip(result.boxes.xyxy.cpu().tolist(),result.keypoints.xy[:,0].cpu().tolist(),
                                   result.boxes.conf.cpu().tolist(),kp[:,0].cpu().tolist(),strict=True):
            if point[0]==point[1]==0.:
                continue
            candidate=v.Detection.from_record({'box':(box[0]+left,box[1]+top,box[2]+left,box[3]+top),
                                                'point':(point[0]+left,point[1]+top),'conf':conf,
                                                'kp_conf':s,'source':'bottom960'})
            if v.valid_in_image(candidate,width,height):
                detections.append(candidate)
        return tuple(detections),elapsed


def prepare(image, base, candidates, crop_detector=None):
    start=perf_counter()
    height,width=image.shape[:2]
    raw=tuple(c for c in candidates if v.valid_in_image(c,width,height))
    region=contact_zone(base,width,height)
    if region is None:
        return Frame(base,None,raw,(),(),(),(),False,0.,1000*(perf_counter()-start),0.)
    field=contact_field(image,base,region)
    options=rank_candidates(base,region,field,raw)
    contact=warm_contact_options(image,base,region)
    peak=peak_in_reach(field,region,base)
    routed=peak>=CROP_PEAK_MIN and (not options or options[0].score<CACHE_SCORE_FOR_NO_CROP)
    cost=1000*(perf_counter()-start)
    if not routed or crop_detector is None:
        return Frame(base,region,raw,(),options,options,contact,routed,peak,cost,0.)
    crop,latency=crop_detector.predict(image,base)
    rerank=perf_counter()
    combined=tuple(sorted((*options,*rank_candidates(base,region,field,crop)),
                          key=lambda o:(-o.score,o.shift,o.detection.source,o.detection.point)))
    cost+=1000*(perf_counter()-rerank)
    return Frame(base,region,raw,crop,options,combined,contact,routed,peak,cost,latency)


def select_candidate(frame, threshold, options_attribute):
    options=getattr(frame,options_attribute)
    chosen=options[0] if options else None
    return chosen if threshold is not None and chosen and chosen.score>=threshold else None


def point(d):
    return d.point if d else None


def load_frames(candidates, bases, image_dir, detector, name):
    output={}
    for i,(image_name,base) in enumerate(bases.items(),1):
        image=cv2.imread(str(image_dir/image_name))
        if image is None:
            raise FileNotFoundError(image_dir/image_name)
        output[image_name]=prepare(image,base,candidates[image_name],detector)
        if i%100==0 or i==len(bases):
            routed=sum(f.needs_crop for f in output.values())
            print(f'{name}: {i}/{len(bases)}, crop routes {routed}',flush=True)
    return output


def lock_threshold(frames, labels, attribute):
    names=list(frames)
    before=[v.point_error(point(frames[n].base),labels[n]) for n in names]
    baseline=v.metric_values(before,before,[False]*len(names))
    grid=[]
    for threshold in np.arange(.20,.86,.025).round(3).tolist():
        choices=[select_candidate(frames[n],threshold,attribute) for n in names]
        after=[v.point_error(point(c.detection if c else frames[n].base),labels[n]) for n,c in zip(names,choices,strict=True)]
        metrics=v.metric_values(before,after,[bool(c) for c in choices])
        improved=sum(x is not None and y<x for x,y in zip(before,after,strict=True))
        eligible=metrics['new100']==0 and improved>0 and metrics['mean_px']<baseline['mean_px']
        grid.append({'threshold':threshold,'improved':improved,'metrics':metrics,'eligible':eligible})
    best=min((t for t in grid if t['eligible']),key=lambda t:(-t['metrics']['rescued100'],-t['improved'],t['metrics']['mean_px'],-t['threshold']),default=None)
    return {'threshold':best['threshold'] if best else None,'locked':best,'baseline':baseline,'grid':grid}


def closest_legal_error(gt, base, region):
    """Exact continuous bound via projections to the rectangle, disk, and their intersections."""
    original=math.dist(gt,base.point)
    if region is None:
        return original
    box,r=region.box,region.radius
    bx,by=base.point
    projected=clip_point(gt,box)
    if math.dist(projected,base.point)<=r:
        return min(original,math.dist(projected,gt))
    candidates=[]
    if original:
        candidates.append((bx+(gt[0]-bx)*r/original,by+(gt[1]-by)*r/original))
    for x in (box[0],box[2]):
        disc=r*r-(x-bx)**2
        if disc>=0.:
            candidates.extend([(x,by+math.sqrt(disc)),(x,by-math.sqrt(disc))])
    for y in (box[1],box[3]):
        disc=r*r-(y-by)**2
        if disc>=0.:
            candidates.extend([(bx+math.sqrt(disc),y),(bx-math.sqrt(disc),y)])
    return min([original,*[math.dist(gt,c) for c in candidates if contains(box,c,1e-7)]])


def serial_predictions(frames, locked, p0):
    rows=[]
    for name,f in frames.items():
        variants={'v4':point(f.base)}
        picks={}
        for label,state in locked.items():
            c=select_candidate(f,state['threshold'],label)
            variants[label]=point(c.detection if c else f.base)
            picks[label]={'source':c.detection.source,'shift_px':c.shift,'score':c.score,'edge':c.edge} if c else None
            if c and not feasible(f.region,f.base,c.detection.point):
                raise AssertionError('Selected shift violated the geometric contract')
        frozen = p0[name]['prediction']
        variants['p0_geometry'] = tuple(frozen['point']) if frozen else None
        for label in locked:
            key = f'p0_plus_{label}'
            selected = not p0[name]['changed'] and picks[label] is not None
            variants[key] = variants[label] if selected else variants['p0_geometry']
            picks[key] = picks[label] if selected else None
        rows.append({'image':name,'predictions':variants,'picks':picks,'crop_routed':f.needs_crop,
                     'peak_edge':f.peak_edge,'feature_ms':f.feature_ms,'crop_ms':f.crop_ms})
    return rows


def score_validation(frames, rows, metadata, subgroup, locked, output, crop_enabled):
    names=list(frames)
    before=[v.point_error(point(frames[n].base),metadata[n][0]) for n in names]
    tail={n for n,e in zip(names,before,strict=True) if e is not None and 100<e<math.inf}
    base_good=sum(e is not None and e<=65 for e in before)
    boundary=sum(e is not None and 65<e<=100 for e in before)
    result={}
    legacy,latency,per_image=[],[],[]
    errors={}
    oracles={'raw768':{},'raw768_960':{},'feasible768':{},'feasible768_960':{},'gradient768_960':{},'continuous_csz_bound':{}}
    for i,n in enumerate(names):
        gt=metadata[n][0]
        if gt is None or frames[n].base is None:
            continue
        f=frames[n]
        all_c=f.raw+f.crop
        pools={'raw768':f.raw,'raw768_960':all_c,
               'feasible768':tuple(c for c in f.raw if c.keypoint_confidence>=KEYPOINT_MIN and feasible(f.region,f.base,c.point)),
               'feasible768_960':tuple(c for c in all_c if c.keypoint_confidence>=KEYPOINT_MIN and feasible(f.region,f.base,c.point)),
               'gradient768_960':tuple(c.detection for c in f.options_960)}
        for k,pool in pools.items():
            oracles[k][n]=min((before[i],*(math.dist(gt,c.point) for c in pool)))
        oracles['continuous_csz_bound'][n]=closest_legal_error(gt,f.base,f.region)
    p0_before=[v.point_error(r['predictions']['p0_geometry'], metadata[r['image']][0]) for r in rows]
    for k in rows[0]['predictions']:
        after=[v.point_error(r['predictions'][k],metadata[r['image']][0]) for r in rows]
        errors[k]=after
        changes=[r['predictions'][k]!=r['predictions']['v4'] for r in rows]
        m=v.metric_values(before,after,changes)
        rescued=[n for n,e in zip(names,after,strict=True) if n in tail and e<=100]
        new=[n for n,b,a in zip(names,before,after,strict=True) if b is not None and b<=100<a<math.inf]
        m['background_fp']=sum(b is None and r['predictions'][k] is not None for b,r in zip(before,rows,strict=True))
        m['background']=sum(x is None for x in before)
        new_vs_p0=[n for n,b,a in zip(names,p0_before,after,strict=True) if b is not None and b<=100<a<math.inf]
        rescued_vs_p0=[n for n,b,a in zip(names,p0_before,after,strict=True) if b is not None and 100<b<math.inf and a<=100]
        result[k]={'metrics':m,'rescued':rescued,'rescued_in25':[n for n in rescued if n in subgroup],
                   'new_large':new,'new_large_vs_p0':new_vs_p0,'rescued_vs_p0':rescued_vs_p0,
                   'target_met':(m['new100']==0 and not new_vs_p0 and m['over100']<=38)}
        legacy.append({'variant':k,**m,'rescued_in25':len(result[k]['rescued_in25'])})
        ms=[metadata[n][1] or 0. for n in names] if k=='v4' else [r['feature_ms']+(r['crop_ms'] if k=='options_960' else 0.) for r in rows]
        latency.append({'variant':k,'images':len(ms),'routed_crops':sum(f.needs_crop for f in frames.values()) if k=='options_960' and crop_enabled else 0,
                        'P50_ms':float(np.percentile(ms,50)),'P95_ms':float(np.percentile(ms,95)),
                        'scope':'archived 640 detector' if k=='v4' else 'feature and extra detector CPU only; cached full/flip/tile768 generation excluded'})
    oracle=[]
    for cohort,subset in ('val894',{n for n,b in zip(names,before,strict=True) if b is not None}),('tail49',tail),('ungated25',subgroup):
        for k,table in oracles.items():
            values=[table.get(n,math.inf) for n in subset]
            oracle.append({'cohort':cohort,'stage':k,'images':len(values),**{f'within_{t}':sum(e<=t for e in values) for t in (25,50,100)}})
    for i,r in enumerate(rows):
        name=r['image']
        f=frames[name]
        entry={'image':name,'in_ungated25':name in subgroup,'in_tail49':name in tail,'crop_routed':r['crop_routed'],
               'radius_px':f.region.radius if f.region else None,
               'num_bottom960':len(f.crop),'eligible768':len(f.options_768),'eligible_combined':len(f.options_960)}
        for k,es in errors.items():
            e=es[i]
            entry[f'{k}_error_px']=e if e is not None and math.isfinite(e) else None
            pick=r['picks'].get(k)
            entry[f'{k}_shift_px']=pick['shift_px'] if pick else 0.
            entry[f'{k}_picked_source']=pick['source'] if pick else ('full640' if f.base else None)
        for k,table in oracles.items():
            entry[f'{k}_best_px']=table.get(name)
        per_image.append(entry)
    csv_write(output/'legacy_benchmark.csv',legacy)
    csv_write(output/'oracle_coverage.csv',oracle)
    csv_write(output/'latency.csv',latency)
    csv_write(output/'per_image.csv',per_image)
    csv_write(output/'ungated25.csv',[r for r in per_image if r['in_ungated25']])
    return {'results':result,'oracle':oracle,'latency':latency,'safety':{'baseline_at_most65':base_good,'baseline_65_to100':boundary,
            'protected_by_effective_cap':sum(b is not None and b+(frames[n].region.radius if frames[n].region else 0.)<=100
                                             for n,b in zip(names,before,strict=True)),
            'baseline_scored':sum(e is not None and math.isfinite(e) for e in before)},
            'geometry_ceiling_tail49':[n for n in names if n in tail and oracles['continuous_csz_bound'][n]<=100],
            'geometry_ceiling_ungated25':[n for n in names if n in subgroup and oracles['continuous_csz_bound'].get(n,math.inf)<=100]}


def replay_locked_crop(frames, folder):
    state = json.loads((folder/'train_stop.json').read_text(encoding='utf-8'))['options_960']
    archive = {row['image']: row for row in v.load_rows(folder/'predictions.jsonl')}
    if archive.keys() != frames.keys():
        raise ValueError('Archived crop decisions do not align with frozen validation')
    for name, frame in frames.items():
        row = archive[name]
        original = tuple(row['predictions']['v4']) if row['predictions']['v4'] is not None else None
        if original != point(frame.base):
            raise ValueError(f'Archived crop base differs: {name}')
        pick = row['picks']['options_960']
        options = ()
        if pick is not None:
            candidate = tuple(row['predictions']['options_960'])
            if not feasible(frame.region, frame.base, candidate) or pick['score'] < state['threshold']:
                raise ValueError(f'Archived candidate is outside the locked contact policy: {name}')
            detection = replace(frame.base, point=candidate, source=pick['source'])
            options = (Option(detection, math.dist(candidate, frame.base.point), pick['edge'], pick['score']),)
        frames[name] = replace(frame, options_960=options)
    return state


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save-dir',type=Path,default=OUT)
    parser.add_argument('--cached-only',action='store_true',help='Skip all live 960 px crop inference')
    parser.add_argument('--replay-crop', type=Path, help='Reuse a previous full-cohort crop pass with its train-stop lock')
    args=parser.parse_args()
    if args.replay_crop and not args.cached_only:
        parser.error('--replay-crop requires --cached-only')
    args.save_dir.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    stop_rows=v.load_rows(v.CACHE/'train_stop.jsonl')
    scene=json.loads(v.SCENES.read_text(encoding='utf-8'))
    stop_names={r['image'] for r in stop_rows}
    if stop_names!={r['image'] for r in scene['stop']} or stop_names&{r['image'] for r in scene['fit']}:
        raise ValueError('Train-stop does not match the held-out scene manifest')
    stop_candidates={r['image']:v.prepared_candidates(r['candidates']) for r in stop_rows}
    stop_bases={n:v.oof_base(c) for n,c in stop_candidates.items()}
    crop_enabled=not args.cached_only
    stop=load_frames(stop_candidates,stop_bases,v.DATA/'train/images',CropDetector(STOP_WEIGHTS) if crop_enabled else None,'train-stop')
    stop_labels={r['image']:r['gt_px'] for r in stop_rows}
    variants=('options_768','options_960','options_contact') if crop_enabled else ('options_768','options_contact')
    locked={key:lock_threshold(stop,stop_labels,key) for key in variants}
    v.write_json(args.save_dir/'train_stop.json',locked)
    print('Locked thresholds:',{k:h['threshold'] for k,h in locked.items()},flush=True)
    cache=v.CACHE/'validation.jsonl'
    frozen,candidates=inputs(cache)
    frames=load_frames(candidates,frozen,v.DATA/'val/images',CropDetector(VAL_WEIGHTS) if crop_enabled else None,'validation')
    if args.replay_crop:
        locked['options_960'] = replay_locked_crop(frames, args.replay_crop)
        v.write_json(args.save_dir/'train_stop.json',locked)
    p0={r['image']:r['variants']['geometry'] for r in v.load_rows(v.ROOT/'output/v4_research_rescue/predictions.jsonl')}
    if p0.keys()!=frames.keys():
        raise ValueError('P0 predictions do not match the frozen validation cohort')
    rows=serial_predictions(frames,locked,p0)
    with (args.save_dir/'predictions.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
        for row in rows:
            stream.write(json.dumps(row,allow_nan=False)+'\n')
    with (v.ROOT/'output/v4_ungated_tail_tile_audit/ungated_cases.csv').open(encoding='utf-8-sig') as stream:
        subgroup={r['image'] for r in csv.DictReader(stream)}
    if len(subgroup)!=25 or not subgroup<=frames.keys():
        raise ValueError('Unexpected diagnostic subgroup')
    result=score_validation(frames,rows,label_inputs(cache),subgroup,locked,args.save_dir,crop_enabled)
    result['protocol']={'max_shift_px':SHIFT_CAP,'height_scale':.25,'minimum_delta_y':-3.,'kp_min':KEYPOINT_MIN,
                        'horizontal_half_width_ratio':.15,'roi_above_ratio':.10,'roi_below_ratio':.25,
                        'edge_min':EDGE_MIN,'crop_peak_min':CROP_PEAK_MIN,'cached_score_to_skip_crop':CACHE_SCORE_FOR_NO_CROP,
                        'scores':SCORE_WEIGHTS,'crop_enabled':crop_enabled,'crop_rectangular_letterbox':True,
                        'archived_crop_replay':str(args.replay_crop.resolve()) if args.replay_crop else None,
                        'stop_weights':str(STOP_WEIGHTS) if crop_enabled else None,
                        'validation_weights':str(VAL_WEIGHTS) if crop_enabled else None,
                        'safety_statement':'By the triangle inequality only baseline errors <=65 px are uniformly protected by the 35 px cap.'}
    v.write_json(args.save_dir/'summary.json',result)
    print(json.dumps({'results':result['results'],'safety':result['safety'],
                      'geometric_max_rescues':len(result['geometry_ceiling_tail49'])},indent=2),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()

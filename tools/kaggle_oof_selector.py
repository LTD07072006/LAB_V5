"""Kaggle GPU: grouped V4-architecture OOF detectors and candidate selector.

Fold detectors start from the public COCO checkpoint, never the project V4
checkpoint. Stop images and every OOF holdout are absent from the corresponding
detector training. Validation labels are used only after the gate is locked.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import random
import shutil
import time
import zipfile
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.ensemble import HistGradientBoostingClassifier
from ultralytics import YOLO

INPUT=Path('/kaggle/input')
WORK=Path('/kaggle/working')
OUT=WORK/'oof_selector_results'
# Staging images are scratch, not notebook output artifacts. Keeping them out
# of /kaggle/working prevents a 1+ GB training-image export on every run.
STAGE=Path('/tmp/fire_oof_dataset')


def find_unique(filename):
    matches=list(INPUT.rglob(filename))
    if len(matches)!=1:raise RuntimeError(f'Expected one {filename}, found {matches}')
    return matches[0]


def find_source():
    for p in (INPUT/'datasets/pengbo00/home-fire-dataset',INPUT/'home-fire-dataset'):
        if (p/'train/images').is_dir():return p
    matches=[p.parent.parent for p in INPUT.glob('**/train/images') if p.is_dir()]
    if len(matches)!=1:raise RuntimeError(f'Cannot resolve Home-Fire dataset: {matches}')
    return matches[0]


def find_bundle_asset(name):
    for folder in (INPUT/'datasets/tdl070706/flamefoot-bundle',INPUT/'flamefoot-bundle'):
        if (folder/name).is_file():return folder/name
    matches=[p for p in INPUT.rglob(name) if 'flamefoot-bundle' in p.parts]
    top=[p for p in matches if p.parent.name=='flamefoot-bundle']
    if len(top)==1:return top[0]
    raise RuntimeError(f'Cannot unambiguously find bundle asset {name}: {matches}')


def log(event,**values):
    print(json.dumps({'event':event,**values},ensure_ascii=False),flush=True)


def stage_images(source,labels_zip,train_names,val_names):
    images=STAGE/'images'; labels=STAGE/'labels';images.mkdir(parents=True,exist_ok=True);labels.mkdir(exist_ok=True)
    with zipfile.ZipFile(labels_zip) as archive:
        for split,names in (('train',train_names),('val',val_names)):
            for i,name in enumerate(names,1):
                src=source/split/'images'/name; dst=images/name
                if not src.is_file():raise FileNotFoundError(src)
                with Image.open(src) as im:
                    orient=im.getexif().get(274,1)
                    if orient!=1:
                        ImageOps.exif_transpose(im).convert('RGB').save(dst,quality=95,subsampling=0)
                    else:shutil.copyfile(src,dst)
                label_name=f'{split}/labels/{Path(name).stem}.txt'
                (labels/(Path(name).stem+'.txt')).write_bytes(archive.read(label_name))
                if i%500==0:log('stage',split=split,done=i,total=len(names))
    return images


def read_gt(path,image):
    h,w=image.shape[:2]
    rows=[list(map(float,line.split())) for line in path.read_text().splitlines() if line.strip()]
    if not rows:return None,[]
    if any(len(r)!=8 for r in rows):raise ValueError(f'Invalid 8-column label: {path}')
    points={(round(r[5],7),round(r[6],7),int(r[7])) for r in rows}
    if len(points)!=1:raise ValueError(f'Conflicting point labels: {path}')
    x,y,v=next(iter(points))
    if v<=0:return None,[]
    gt=[x*w,y*h]
    boxes=[[(r[1]-r[3]/2)*w,(r[2]-r[4]/2)*h,(r[1]+r[3]/2)*w,(r[2]+r[4]/2)*h] for r in rows if int(r[0])==0]
    containing=[b for b in boxes if b[0]<=gt[0]<=b[2] and b[1]<=gt[1]<=b[3]]
    primary=max(containing or boxes,key=lambda b:(b[2]-b[0])*(b[3]-b[1])) if boxes else None
    return gt,[primary] if primary else []


def tiles(image):
    h,w=image.shape[:2];tw=min(w,math.ceil(w/1.75));th=min(h,math.ceil(h/1.75))
    return [(image[y:y+th,x:x+tw].copy(),(x,y)) for y in sorted({0,h-th}) for x in sorted({0,w-tw})]


def iou(a,b):
    x0,y0,x1,y1=a;u0,v0,u1,v1=b
    inter=max(0,min(x1,u1)-max(x0,u0))*max(0,min(y1,v1)-max(y0,v0))
    return inter/max(1e-9,(x1-x0)*(y1-y0)+(u1-u0)*(v1-v0)-inter)


def appearance(image,box):
    h,w=image.shape[:2];x0,y0,x1,y1=box
    x0=max(0,min(w-1,int(x0)));y0=max(0,min(h-1,int(y0)))
    x1=max(x0+1,min(w,int(math.ceil(x1))));y1=max(y0+1,min(h,int(math.ceil(y1))))
    crop=cv2.resize(image[y0:y1,x0:x1],(48,48),interpolation=cv2.INTER_AREA)
    hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV);gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    feats=[]
    for part in (hsv,hsv[:24],hsv[24:]):
        H,S,V=[part[:,:,i].astype(np.float32) for i in range(3)]
        feats.extend([float(S.mean()/255),float(S.std()/255),float(V.mean()/255),float(V.std()/255),
                      float(((H<35)&(S>60)&(V>120)).mean()),float(((S<55)&(V>200)).mean()),float((V>245).mean())])
    hist=cv2.calcHist([hsv],[0,1],None,[8,4],[0,180,0,256]).flatten();hist/=max(float(hist.sum()),1.)
    return feats+hist.tolist()+[float(cv2.Laplacian(gray,cv2.CV_32F).var()/65025)]


def collect(model,names,split,source_weights,path,log_prefix):
    records=[];started=time.monotonic()
    with path.open('w',encoding='utf-8') as file:
        for i,name in enumerate(names,1):
            image=cv2.imread(str(STAGE/'images'/name));
            if image is None:raise ValueError(f'Cannot read {name}')
            h,w=image.shape[:2]; ts=tiles(image); views=[image,cv2.flip(image,1)]+[t[0] for t in ts]
            results=model.predict(views,imgsz=768,conf=.15,iou=.7,batch=6,rect=False,device=0,verbose=False)
            if len(results)!=6:raise ValueError('Inference batch lost a view')
            candidates=[]
            for j,res in enumerate(results):
                if res.boxes is None or res.keypoints is None:continue
                xy=res.boxes.xyxy.cpu().numpy();points=res.keypoints.xy[:,0].cpu().numpy()
                conf=res.boxes.conf.cpu().numpy(); kp=res.keypoints.conf
                kp=kp[:,0].cpu().numpy() if kp is not None else np.ones(len(conf))
                dx,dy=(0,0) if j<2 else ts[j-2][1]
                for box,point,c,k in zip(xy,points,conf,kp):
                    x0,y0,x1,y1=map(float,box);px,py=map(float,point)
                    if j==1:x0,x1=w-x1,w-x0;px=w-1-px
                    x0=max(0.,x0+dx);y0=max(0.,y0+dy);x1=min(float(w),x1+dx);y1=min(float(h),y1+dy)
                    px+=dx;py+=dy
                    if x1<=x0 or y1<=y0 or not all(math.isfinite(z) for z in (x0,y0,x1,y1,px,py,c,k)):continue
                    candidates.append({'source':'full' if j==0 else 'flip' if j==1 else f'tile{j-2}',
                                       'box':[x0,y0,x1,y1],'point':[px,py],'conf':float(c),'kp_conf':float(k)})
            gt,boxes=read_gt(STAGE/'labels'/(Path(name).stem+'.txt'),image)
            for c in candidates:
                x0,y0,x1,y1=c['box'];px,py=c['point'];bw=max(x1-x0,1);bh=max(y1-y0,1)
                agreements=[iou(c['box'],o['box']) for o in candidates if o is not c and o['source']!=c['source']]
                c['features']=[c['conf'],c['kp_conf'],math.log(max(bw*bh/(w*h),1e-8)),math.log(bw/bh),
                               px/w,py/h,(px-x0)/bw,(py-y0)/bh,float(c['source']=='full'),float(c['source']=='flip'),
                               float(c['source'].startswith('tile')),max(agreements,default=0.),sum(v>=.5 for v in agreements)]+appearance(image,c['box'])
                c['error_px']=math.dist(c['point'],gt) if gt is not None else None
                c['gt_iou']=max((iou(c['box'],b) for b in boxes),default=0.)
                c['is_good']=int(gt is not None and c['error_px']<=50 and c['gt_iou']>=.3)
            full=[c for c in candidates if c['source']=='full' and c['conf']>=.25]
            baseline=max(full,key=lambda c:c['conf'],default=None)
            record={'image':name,'gt_px':gt,'is_positive':gt is not None,'base_source':source_weights.get(name),
                    'baseline_index':candidates.index(baseline) if baseline is not None else None,'candidates':candidates}
            records.append(record);file.write(json.dumps(record,allow_nan=False)+'\n')
            if i%100==0 or i==len(names):log('proposals',stage=log_prefix,done=i,total=len(names),elapsed_s=round(time.monotonic()-started,1),candidates=sum(len(r['candidates']) for r in records))
    return records


def fit_selector(records):
    features=[];targets=[];weights=[]
    label_weights={'manual':1.,'sam3':.7,'yolo_fallback':.35}
    for row in records:
        for c in row['candidates']:
            features.append(c['features']);targets.append(c['is_good'])
            weights.append((label_weights.get(row['base_source'],.7) if row['is_positive'] else 1.)/len(row['candidates']))
    if not features or len(set(targets))<2:raise RuntimeError(f'Insufficient positive/negative candidate labels: n={len(features)} counts={np.bincount(targets) if targets else []}')
    model=HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=15,l2_regularization=1.,learning_rate=.05,early_stopping=False,random_state=20261112)
    model.fit(np.asarray(features),np.asarray(targets),sample_weight=np.asarray(weights))
    return model,{'images':len(records),'candidates':len(features),'good_candidates':int(sum(targets))}


def attach_scores(model,records):
    items=[c for row in records for c in row['candidates']]
    if not items:return
    scores=model.predict_proba(np.asarray([c['features'] for c in items]))[:,1]
    for c,s in zip(items,scores):c['quality']=float(s)


def evaluate(records,threshold=None,margin=0.):
    errors=[];baseline_pair=[];positive=negative=fp=detected=p25=p50=changed=0
    for row in records:
        items=row['candidates'];bi=row['baseline_index'];base=items[bi] if bi is not None else None
        chosen=base
        if threshold is not None and items:
            best=max(items,key=lambda c:c['quality'])
            if best['quality']>=threshold and (base is None or best['quality']>=base['quality']+margin):chosen=best
        changed+=int(chosen is not base)
        if row['is_positive']:
            positive+=1
            if chosen is not None:
                detected+=1;e=chosen['error_px'];errors.append(e);p25+=e<=25;p50+=e<=50
                if base is not None:baseline_pair.append(e)
        else:
            negative+=1;fp+=chosen is not None
    return {'positive':positive,'negative':negative,'detected':detected,'coverage':detected/max(positive,1),
            'mae_px':float(np.mean(errors)) if errors else None,'mae_on_v4_detected_px':float(np.mean(baseline_pair)) if baseline_pair else None,
            'p90_px':float(np.percentile(errors,90)) if errors else None,'pck25':int(p25),'pck50':int(p50),
            'fp_images':int(fp),'changed':changed}


def baseline_model(arch,pretrained):
    import ultralytics.nn.modules as modules
    import ultralytics.nn.modules.head as head
    if not hasattr(head,'Pose26') or not hasattr(modules,'Pose26'):
        raise RuntimeError('Installed Ultralytics does not provide Pose26; do not silently use a different model')
    model=YOLO(str(arch)).load(str(pretrained))
    if type(model.model.model[-1]).__name__!='Pose26':raise RuntimeError('Unexpected architecture head')
    return model


def run_fold(index,train_names,held_names,images,arch,base,epochs,source_weights):
    log('fold_start',fold=index,train=len(train_names),held_out=len(held_names),epochs=epochs)
    train_file=WORK/f'fold_{index}_train.txt'
    train_file.write_text('\n'.join(str(images/n) for n in train_names)+'\n')
    data=WORK/f'fold_{index}.yaml'
    # Final-epoch validation, if forced by the trainer, uses train only.
    data.write_text(f'path: {STAGE}\ntrain: {train_file}\nval: {train_file}\nkpt_shape: [1, 3]\nflip_idx: [0]\nnames:\n  0: fire\n')
    model=baseline_model(arch,base)
    def monitor_epoch(trainer):
        values=getattr(trainer,'loss_items',None)
        if values is not None:
            def flatten(value):
                if value is None:return []
                if isinstance(value,dict):return [v for child in value.values() for v in flatten(child)]
                if isinstance(value,(list,tuple)):return [v for child in value for v in flatten(child)]
                if torch.is_tensor(value):return [float(v) for v in value.detach().float().cpu().flatten()]
                if isinstance(value,(int,float,np.number)):return [float(value)]
                raise TypeError(f'Unexpected loss item type: {type(value).__name__}')
            flat=flatten(values)
            if not all(math.isfinite(v) for v in flat):raise RuntimeError(f'Non-finite training loss in fold {index}, epoch {trainer.epoch+1}')
            log('epoch_loss',fold=index,epoch=int(trainer.epoch+1),losses=[round(v,5) for v in flat])
    model.add_callback('on_train_epoch_end',monitor_epoch)
    started=time.monotonic()
    model.train(data=str(data),epochs=epochs,imgsz=768,batch=8,device=0,workers=2,
                project=str(OUT/'folds'),name=f'fold{index}',exist_ok=True,save=True,plots=False,
                val=False,amp=True,optimizer='AdamW',lr0=.002,lrf=.01,pose=12.,box=7.5,cls=.5,
                fliplr=.5,flipud=0.,mosaic=1.,close_mosaic=min(5,max(0,epochs-1)),patience=epochs+5,seed=20261112+index,verbose=True)
    checkpoint=OUT/'folds'/f'fold{index}'/'weights'/'last.pt'
    if not checkpoint.is_file():raise RuntimeError(f'Missing final fold checkpoint {checkpoint}')
    log('fold_trained',fold=index,seconds=round(time.monotonic()-started,1),checkpoint=str(checkpoint))
    detector=YOLO(str(checkpoint))
    rec=collect(detector,held_names,'train',source_weights,OUT/f'oof_fold{index}.jsonl',f'oof_fold{index}')
    if epochs>1 and held_names and not any(r['candidates'] for r in rec):
        raise RuntimeError(f'No OOF candidates from fold {index}; stop before consuming quota on further folds')
    return checkpoint,rec


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['smoke','full'],required=True);ap.add_argument('--epochs',type=int,default=45)
    args=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if not torch.cuda.is_available():raise RuntimeError('GPU is not available')
    torch.set_num_threads(4);random.seed(20261112);np.random.seed(20261112);torch.manual_seed(20261112)
    split=json.loads(find_unique('oof_scene_split.json').read_text()); manifest=json.loads(find_unique('full_selector_train_manifest.json').read_text())
    # Kaggle auto-extracts .zip uploads; a .bundle suffix preserves the archive.
    asset=find_unique('oof_labels.bundle').parent; labels_zip=asset/'oof_labels.bundle';v4=asset/'v4_best.pt'
    arch=find_bundle_asset('firebase_yolo26n_pose.yaml');base=find_bundle_asset('yolo11n-pose.pt');source=find_source()
    if hashlib.sha256(v4.read_bytes()).hexdigest()!='840e7ace94fc43118638e7c7f1e589552af88d2f60cb5e4c44cf1bb21b268a8f':
        raise RuntimeError('The production V4 checkpoint does not match the frozen benchmark')
    if hashlib.sha256(base.read_bytes()).digest()==hashlib.sha256(v4.read_bytes()).digest():
        raise RuntimeError('OOF initializer must not be the project V4 checkpoint')
    weight_map={r['image']:r.get('base_source') for r in manifest['positive']}; fit=split['fit'];stop=split['stop']
    assert len({r['image'] for r in fit}|{r['image'] for r in stop})==len(fit)+len(stop)
    for f in split['folds']:
        assert set(f['train']).isdisjoint(f['held_out']) and set(f['held_out']).isdisjoint(r['image'] for r in stop)
    if args.mode=='smoke':
        f=split['folds'][0];rand=random.Random(20261112)
        fit_by_name={r['image']:r for r in fit}
        def mixed(names,n):
            a=[x for x in names if fit_by_name.get(x,{}).get('target')==1];b=[x for x in names if fit_by_name.get(x,{}).get('target')==0]
            rand.shuffle(a);rand.shuffle(b);return a[:n//2]+b[:n//2]
        train_names=mixed(f['train'],96);held_names=mixed(f['held_out'],24)
        stop_names=[r['image'] for r in stop[:24]]
        train_all=list(dict.fromkeys(train_names+held_names+stop_names));val_names=[]
    else:
        train_all=[r['image'] for r in fit+stop]
        val_names=sorted(p.name for p in (source/'val/images').glob('*.jpg'))
    log('start',mode=args.mode,gpu=torch.cuda.get_device_name(0),fit=len(fit),stop=len(stop),quarantined=len(split['quarantined_train']),staged_train=len(train_all),validation=len(val_names))
    images=stage_images(source,labels_zip,train_all,val_names)
    if args.mode=='smoke':
        ckpt,oof=run_fold(0,train_names,held_names,images,arch,base,1,weight_map)
        # Test feature/selector plumbing with the existing V4 only in smoke; its
        # predictions are deliberately not used in the full OOF training.
        probe_names=train_names[:24]+train_names[len(train_names)//2:len(train_names)//2+24]
        probe=collect(YOLO(str(v4)),probe_names,'train',weight_map,OUT/'smoke_probe.jsonl','smoke_v4_probe')
        model,stats=fit_selector(probe);attach_scores(model,probe)
        log('smoke_success',oof_images=len(oof),probe=stats,checkpoint=str(ckpt))
        (OUT/'smoke_success.json').write_text(json.dumps({'oof_images':len(oof),'probe':stats,'mode':'smoke'}))
        return
    all_oof=[];checkpoints=[]
    for f in split['folds']:
        ckpt,rows=run_fold(f['fold'],f['train'],f['held_out'],images,arch,base,args.epochs,weight_map)
        checkpoints.append(ckpt);all_oof.extend(rows)
    if len(all_oof)!=len(fit) or len({r['image'] for r in all_oof})!=len(fit):raise RuntimeError('OOF coverage mismatch')
    selector,training=fit_selector(all_oof);joblib.dump(selector,OUT/'selector.joblib');log('selector_fitted',**training)
    stop_records=collect(YOLO(str(checkpoints[0])),[r['image'] for r in stop],'train',weight_map,OUT/'train_stop.jsonl','train_stop')
    attach_scores(selector,stop_records);baseline=evaluate(stop_records);grid=[]
    for threshold in (.4,.5,.6,.7,.8,.9,.95):
        for margin in (0.,.05,.1,.2):
            m=evaluate(stop_records,threshold,margin)
            ok=(m['changed']>0 and m['mae_on_v4_detected_px'] is not None and baseline['mae_px'] is not None
                and m['mae_on_v4_detected_px']<baseline['mae_px'] and m['p90_px']<=baseline['p90_px']
                and m['pck25']>=baseline['pck25'] and m['pck50']>=baseline['pck50']
                and m['detected']>=baseline['detected'] and m['fp_images']<=baseline['fp_images'])
            grid.append({'threshold':threshold,'margin':margin,'metrics':m,'eligible':bool(ok)})
    valid=[g for g in grid if g['eligible']];gate=min(valid,key=lambda g:g['metrics']['mae_on_v4_detected_px']) if valid else None
    log('gate_locked',gate=gate,baseline=baseline)
    val=collect(YOLO(str(v4)),val_names,'val',{},OUT/'validation.jsonl','validation_v4')
    attach_scores(selector,val)
    report={'protocol':'Three grouped OOF V4-architecture detectors initialized from COCO; stop excluded from all detector training; validation uses frozen production V4 after gate lock. Test labels not used.',
            'scene_split':split['summary'],'training':training,'train_stop_baseline':baseline,'train_stop_grid':grid,
            'locked_gate':gate,'validation_baseline':evaluate(val),
            'validation_selected':evaluate(val,gate['threshold'],gate['margin']) if gate else evaluate(val),
            'limitations':['Visual similarity groups are a proxy for scene/clip IDs.', 'Production V4 differs from OOF replica detectors.', 'Validation has been explored previously and is not a pristine test set.', 'val_362 is a suspected incorrect positive label and remains in this unmodified validation score.']}
    (OUT/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');log('full_success',validation_baseline=report['validation_baseline'],validation_selected=report['validation_selected'],locked_gate=gate)


if __name__=='__main__':main()

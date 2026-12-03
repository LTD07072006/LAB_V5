"""Train a crop-conditioned residual head while keeping each V4 box fixed."""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path('/kaggle/working')
INPUT = Path('/kaggle/input')
OUT = ROOT/'flamefoot_residual_output'
OUT.mkdir(parents=True, exist_ok=True)
ASSET = next(INPUT.rglob('v4_best.pt')).parent
DATA = next(p.parent.parent for p in INPUT.glob('**/train/images') if p.is_dir())
sys.path.insert(0, str(ASSET))

import benchmark_v4_inference as inf
inf.ROOT, inf.DATA, inf.WEIGHTS = ROOT, DATA, ASSET/'v4_best.pt'
import benchmark_v4_rtmpose as rtm
rtm.DATA, rtm.ROOT, rtm.SOURCE = DATA, ROOT, ASSET/'rtmpose-t-coco.pth'
import benchmark_v4_probpose as pp
pp.DATA = DATA

DEVICE = torch.device('cuda')
WIDTH, HEIGHT = pp.WIDTH, pp.HEIGHT
SCALE = 32.0
SEED = 20261105


def load_rows():
    retained = json.loads((ASSET/'retained_candidates.json').read_text(encoding='utf-8'))
    ablation = json.loads((ASSET/'v4_inference_ablation.json').read_text(encoding='utf-8'))
    fit, stop = [], []
    for split, target in (('fit', fit), ('stop', stop)):
        for row in retained[split]:
            if row['det']:
                det = {**row['det'], 'source': row['det'].get('source', 'full')}
                target.append({'image': row['image'], 'gt_px': row['gt'], 'selected': det})
    val_all = ablation['validation']['results']['area']['per_image']
    gold_all = ablation['gold_ranking_repeat']['results']['area']['per_image']
    val = [r for r in val_all if r['gt_px'] is not None and r['selected'] is not None]
    gold = [r for r in gold_all if r['gt_px'] is not None and r['selected'] is not None]
    assert (len(fit),len(stop),len(val),len(gold)) == (314,63,126,196)
    return fit, stop, val_all, val, gold_all, gold


def make_tasks(rows, split, augments, seed):
    tasks = []
    for row in rows:
        base = row['selected']
        path = DATA/split/'images'/row['image']
        tasks.append((path, base['box'], base['point'], row['gt_px'],
                      base['conf'], base['kp_conf'], 'normal'))
        for _ in range(augments):
            tasks.append((path, base['box'], base['point'], row['gt_px'],
                          base['conf'], base['kp_conf'], 'shift'))
    # Preserve row order: downstream metrics pair extracted coordinates with rows.
    # Training itself shuffles feature indices each epoch.
    return tasks


@torch.no_grad()
def extract(backbone, tasks, name):
    lows, highs, base_xy, gt_xy, inverse, base_px, gt_px = [], [], [], [], [], [], []
    confs, kpconfs, scale_features = [], [], []
    for start in range(0,len(tasks),24):
        ims, group_base, group_gt, group_inv = [], [], [], []
        group_base_px, group_gt_px, group_conf, group_kp, group_scale = [], [], [], [], []
        for path, box, point, target, conf, kp_conf, transform in tasks[start:start+24]:
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(path)
            rgb, local_gt, invmat = pp.crop_image(image, box, target, 'px', transform,
                                                  random.Random(SEED+start+len(ims)))
            affine = cv2.invertAffineTransform(invmat)
            local_base = affine[:,:2]@np.asarray(point,dtype=np.float32)+affine[:,2]
            ims.append(rgb); group_base.append(local_base); group_gt.append(local_gt)
            group_inv.append(invmat); group_base_px.append(point); group_gt_px.append(target)
            group_conf.append(conf); group_kp.append(kp_conf)
            group_scale.append(float(np.sqrt(abs(np.linalg.det(invmat[:,:2])))))
        x = torch.from_numpy(np.stack(ims)).permute(0,3,1,2).float().to(DEVICE)
        x = ((x-pp.MEAN.to(DEVICE))/pp.STD.to(DEVICE)).contiguous(memory_format=torch.channels_last)
        f8,f32 = backbone(x)
        lows.append(f8); highs.append(f32)
        base_xy.extend(group_base); gt_xy.extend(group_gt); inverse.extend(group_inv)
        base_px.extend(group_base_px); gt_px.extend(group_gt_px)
        confs.extend(group_conf); kpconfs.extend(group_kp); scale_features.extend(group_scale)
        if start % 240 == 0 or start+len(ims) == len(tasks):
            print(f'{name} feature maps {start+len(ims)}/{len(tasks)}',flush=True)
    return {
        'low':torch.cat(lows), 'high':torch.cat(highs),
        'base_xy':torch.tensor(np.asarray(base_xy),dtype=torch.float32,device=DEVICE),
        'gt_xy':torch.tensor(np.asarray(gt_xy),dtype=torch.float32,device=DEVICE),
        'inverse':torch.tensor(np.asarray(inverse),dtype=torch.float32,device=DEVICE),
        'base_px':torch.tensor(np.asarray(base_px),dtype=torch.float32,device=DEVICE),
        'gt_px':torch.tensor(np.asarray(gt_px),dtype=torch.float32,device=DEVICE),
        'conf':torch.tensor(confs,dtype=torch.float32,device=DEVICE),
        'kp_conf':torch.tensor(kpconfs,dtype=torch.float32,device=DEVICE),
        'scale':torch.tensor(scale_features,dtype=torch.float32,device=DEVICE),
    }


class ResidualHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(965,256),nn.SiLU(),nn.Dropout(.15),
                                 nn.Linear(256,128),nn.SiLU(),nn.Linear(128,2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,data,ids=None):
        if ids is None:
            low,high = data['low'],data['high']
            base_xy,conf,kp_conf,scale = data['base_xy'],data['conf'],data['kp_conf'],data['scale']
        else:
            low,high = data['low'][ids],data['high'][ids]
            base_xy,conf,kp_conf,scale = data['base_xy'][ids],data['conf'][ids],data['kp_conf'][ids],data['scale'][ids]
        grid = torch.stack((2*base_xy[:,0]/(WIDTH-1)-1,2*base_xy[:,1]/(HEIGHT-1)-1),-1).view(-1,1,1,2)
        local8 = F.grid_sample(low,grid,mode='bilinear',padding_mode='border',align_corners=True).flatten(1)
        local32 = F.grid_sample(high,grid,mode='bilinear',padding_mode='border',align_corners=True).flatten(1)
        pooled = torch.cat((low.mean((2,3)),high.mean((2,3)),local8,local32,
                            (base_xy/ base_xy.new_tensor([WIDTH,HEIGHT])),
                            torch.log(scale.clamp_min(1e-4))[:,None],
                            conf[:,None],kp_conf[:,None]),1)
        # 96+384+96+384+2+1+1+1 = 965.
        delta = self.net(pooled)
        return delta


def points_from(data, residual_local):
    delta_px = residual_local*SCALE
    delta_orig = torch.einsum('bij,bj->bi',data['inverse'][:,:,:2],delta_px)
    return data['base_px']+delta_orig


def stats(rows, points, denominator):
    gt = torch.tensor(np.asarray([r['gt_px'] for r in rows]),dtype=torch.float32,device=DEVICE)
    error = torch.linalg.vector_norm(points-gt,dim=1)
    return {'n':int(len(error)),'denominator':int(denominator),
            'mae_px':float(error.mean().item()),'p90_px':float(torch.quantile(error,.9).item()),
            'within25':int((error<=25).sum().item()),'within50':int((error<=50).sum().item())},error


def train_head(head,fit,stop,epochs=100):
    opt=torch.optim.AdamW(head.parameters(),lr=.0015,weight_decay=.02)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00008)
    best=None; history=[]
    target=(fit['gt_xy']-fit['base_xy'])/SCALE
    ids=torch.arange(len(target),device=DEVICE)
    for epoch in range(1,epochs+1):
        head.train(); order=ids[torch.randperm(len(ids),device=DEVICE)]; loss_sum=0.
        for batch in order.split(64):
            pred=head(fit,batch)
            loss=F.smooth_l1_loss(pred,target[batch],beta=.25)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(),2.)
            opt.step(); loss_sum+=float(loss.detach())*len(batch)
        schedule.step(); head.eval()
        with torch.inference_mode():
            pred=head(stop); points=points_from(stop,pred)
            val,err=stats(stop['rows'],points,len(stop['rows']))
        # Do not choose an epoch that lowers MAE by sacrificing either PCK count.
        base=stop['baseline']
        admissible=val['within25']>=base['within25'] and val['within50']>=base['within50']
        key=(0 if admissible else 1,val['mae_px'], -val['within50'], -val['within25'])
        history.append({'epoch':epoch,'loss':loss_sum/len(target),**val,'admissible':admissible})
        if best is None or key<best[0]:
            best=(key,epoch,{k:v.detach().clone() for k,v in head.state_dict().items()},val)
        if epoch==1 or epoch%10==0 or epoch==epochs:
            print(f"epoch {epoch}/{epochs}: stop MAE {val['mae_px']:.2f}px PCK25/50 {val['within25']}/{val['within50']}; admissible={admissible}",flush=True)
    head.load_state_dict(best[2]); head.eval()
    return best[1],best[3],history


def evaluate_alpha(head,data,rows,denominator,alphas):
    base=stats(rows,data['base_px'],denominator)[0]
    with torch.inference_mode(): residual=head(data)
    output=[]
    for alpha in alphas:
        points=points_from(data,residual*alpha)
        score,error=stats(rows,points,denominator)
        score['alpha']=float(alpha)
        output.append((score,points.detach().clone(),error.detach().clone()))
    eligible=[x for x in output if x[0]['mae_px']<base['mae_px']
              and x[0]['within25']>=base['within25'] and x[0]['within50']>=base['within50']]
    locked=min(eligible,key=lambda x:(x[0]['mae_px'],-x[0]['within50'],-x[0]['within25'])) if eligible else None
    return base,output,locked


def main():
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
    torch.set_num_threads(4); torch.backends.cudnn.benchmark=True
    fit_rows,stop_rows,val_all,val_rows,gold_all,gold_rows=load_rows()
    print('GPU',torch.cuda.get_device_name(0),'train-fit/stop',len(fit_rows),len(stop_rows),
          'val',len(val_rows),'Gold matched',len(gold_rows),flush=True)
    backbone,_=rtm.model_parts(Path('/kaggle/working'))
    backbone.out_indices=(2,4)
    backbone.to(DEVICE)
    backbone.eval()
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    fit=extract(backbone,make_tasks(fit_rows,'train',3,SEED),'train fit')
    stop=extract(backbone,make_tasks(stop_rows,'train',0,SEED+1),'train stop evaluation')
    val=extract(backbone,make_tasks(val_rows,'val',0,SEED+2),'validation')
    gold=extract(backbone,make_tasks(gold_rows,'test',0,SEED+3),'Gold-200 fixed boxes')
    del backbone
    stop['rows']=stop_rows
    stop['baseline']=stats(stop_rows,stop['base_px'],len(stop_rows))[0]
    head=ResidualHead().to(DEVICE)
    best_epoch,stop_score,history=train_head(head,fit,stop)

    val_base,val_grid,val_locked=evaluate_alpha(head,val,val_rows,128,[0.,.25,.5,.75,1.,1.25,1.5])
    alphas=[{'alpha':v[0]['alpha'],'metrics':{k:x for k,x in v[0].items() if k!='alpha'}} for v in val_grid]
    if val_locked is None:
        alpha=0.; locked={'alpha':0.,**val_base,'replaced':0,'fallback':True}
    else:
        alpha=val_locked[0]['alpha']; locked={**val_locked[0],'replaced':len(val_rows),'fallback':False}
    gold_base,gold_grid,_=evaluate_alpha(head,gold,gold_rows,200,[alpha])
    gold_points=points_from(gold,head(gold)*alpha)
    gold_score,gold_error=stats(gold_rows,gold_points,200)
    val_points=points_from(val,head(val)*alpha)
    val_score,val_error=stats(val_rows,val_points,128)
    gold_per=[]
    gold_err=gold_error.detach().cpu().numpy(); gold_new=gold_points.detach().cpu().numpy()
    for i,row in enumerate(gold_rows):
        old=np.asarray(row['selected']['point'],dtype=float); new=gold_new[i]; gt=np.asarray(row['gt_px'],dtype=float)
        gold_per.append({'image':row['image'],'gt_px':gt.tolist(),'v4_px':old.tolist(),
                         'residual_px':new.tolist(),'v4_error_px':float(np.linalg.norm(old-gt)),
                         'residual_error_px':float(gold_err[i]),
                         'delta_error_px':float(gold_err[i]-np.linalg.norm(old-gt))})
    report={'protocol':'Fixed V4 area-selected box and point; train residual head on frozen CSPNeXt crop features; augment training crops only; pick model epoch on held-out train stop; lock residual scale on validation preserving PCK25/PCK50; score Gold after lock.',
            'device':torch.cuda.get_device_name(0),'counts':{'train_fit':len(fit_rows),'train_stop':len(stop_rows),
                'validation_positives':len(val_all),'validation_boxes':len(val_rows),
                'gold_positives':len(gold_all),'gold_boxes':len(gold_rows)},
            'head':{'best_epoch':best_epoch,'stop_metrics':stop_score,'feature':'frozen RTMPose-t CSPNeXt out indices 2 and 4; global and point-local features plus V4 point/confidence',
                    'target':'2D displacement from V4 keypoint in crop coordinates'},
            'validation':{'baseline':val_base,'alpha_grid':alphas,'locked':locked,'residual_head':val_score},
            'gold200':{'baseline_fixed_box':gold_base,'residual_head_fixed_box':gold_score,
                       'target':{'mae_le_20':gold_score['mae_px']<=20,
                                 'within25_ge_164':gold_score['within25']>=164,
                                 'within50_ge_181':gold_score['within50']>=181,
                                 'coverage_matches_baseline':gold_score['n']==gold_base['n']},
                       'note':'Coordinate metrics use the 196 images with an existing V4 area box; all 200 Gold images remain in the PCK denominator.'},
            'per_image':gold_per,'training_history':history}
    (OUT/'benchmark.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    torch.save({'state_dict':head.state_dict(),'alpha':alpha,'best_epoch':best_epoch,
                'feature_contract':'frozen RTMPose-t CSPNeXt features, input V4 point, V4 box/confidences'},OUT/'residual_head.pt')
    (OUT/'per_image.json').write_text(json.dumps(gold_per,indent=2),encoding='utf-8')
    print('VALIDATION locked',json.dumps(locked),flush=True)
    print('GOLD fixed-box baseline',json.dumps(gold_base),flush=True)
    print('GOLD fixed-box residual',json.dumps(gold_score),flush=True)
    print('Artifacts',sorted(p.name for p in OUT.iterdir()),flush=True)


if __name__=='__main__':
    main()

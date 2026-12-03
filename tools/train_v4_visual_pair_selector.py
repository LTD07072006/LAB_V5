"""Train a visual pairwise challenger-vs-V4 selector using frozen V4 proposals.

Candidate features use geometry and RGB/HSV crop statistics, never GT. Labels
are used only for fitting on train-fit and choosing the gate on train-stop.
The selected validation failures are reported as exploratory diagnostics.
"""
from __future__ import annotations
import json
import math
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from normalize_v4_cohort_exif import DATA, OUT
from train_multiview_v4_selector import feat


def visual_features(image, box):
    height,width=image.shape[:2]
    x0,y0,x1,y1=box
    left=max(0,min(width-1,int(math.floor(x0)))); top=max(0,min(height-1,int(math.floor(y0))))
    right=max(left+1,min(width,int(math.ceil(x1)))); bottom=max(top+1,min(height,int(math.ceil(y1))))
    patch=cv2.resize(image[top:bottom,left:right],(64,64),interpolation=cv2.INTER_AREA)
    hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
    gray=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)
    result=[]
    for region in (hsv,hsv[:32],hsv[32:]):
        h,s,v=(region[:,:,i].astype(np.float32) for i in range(3))
        result.extend([float(s.mean()/255),float(s.std()/255),float(v.mean()/255),float(v.std()/255),
                       float(np.mean((h<35)&(s>60)&(v>120))),float(np.mean((s<55)&(v>200))),
                       float(np.mean(v>245)),float(np.mean(v<45))])
    hist=cv2.calcHist([hsv],[0,1],None,[8,4],[0,180,0,256]).reshape(-1)
    hist=hist/max(float(hist.sum()),1.)
    result.extend(hist.tolist())
    result.extend([float(cv2.Laplacian(gray,cv2.CV_32F).var()/65025),
                   float(np.mean(cv2.Canny(gray,50,150)>0))])
    return np.asarray(result,dtype=np.float32)


def prepare(records, cohort_rows, split):
    lookup={r['image']:r for r in cohort_rows}; output=[]
    for record in records:
        row=lookup[record['image']]
        if row.get('selected') is None:continue
        path=DATA/split/'images'/record['image']; image=cv2.imread(str(path))
        if image is None:raise ValueError(f'Cannot read {path}')
        h,w=image.shape[:2]
        base={**row['selected'],'source':'v4'}
        options=[base]+record['candidates']
        matrix=np.asarray([np.concatenate((np.asarray(feat(c,base,w,h),dtype=np.float32),
                                            visual_features(image,c['box']))) for c in options])
        errors=np.asarray([math.dist(c['point'],row['gt_px']) for c in options])
        output.append({'image':record['image'],'options':options,'features':matrix,'errors':errors})
    return output


def train(rows):
    pairs=[]; labels=[]; weights=[]; informative=0
    for row in rows:
        deltas=row['errors'][1:]-row['errors'][0]
        valid=[i for i,d in enumerate(deltas,1) if abs(d)>=5 and
               math.dist(row['options'][i]['point'],row['options'][0]['point'])>=1]
        if not valid:continue
        informative+=1
        for i in valid:
            difference=row['features'][i]-row['features'][0]
            win=int(row['errors'][i]+5<row['errors'][0])
            weight=(1.+min(abs(row['errors'][i]-row['errors'][0]),100.)/100.)/len(valid)
            pairs.extend((difference,-difference));labels.extend((win,1-win));weights.extend((weight,weight))
    matrix=np.asarray(pairs); labels=np.asarray(labels); weights=np.asarray(weights)
    model=make_pipeline(StandardScaler(with_mean=False),LogisticRegression(C=.5,fit_intercept=False,max_iter=2000,random_state=20261112))
    model.fit(matrix,labels,logisticregression__sample_weight=weights)
    return model,{'fit_images':len(rows),'informative_images':informative,'mirrored_pairs':len(labels)}


def predict_row(model,row,threshold):
    if threshold is None or len(row['options'])<=1:return 0,0.5
    differences=row['features'][1:]-row['features'][0]
    probabilities=model.predict_proba(differences)[:,1]
    valid=[i for i in range(1,len(row['options'])) if
           math.dist(row['options'][i]['point'],row['options'][0]['point'])>=1]
    if not valid:return 0,0.5
    best=max(valid,key=lambda i:probabilities[i-1]); score=float(probabilities[best-1])
    return (best,score) if score>=threshold else (0,score)


def score(rows,model,threshold):
    details=[]
    for row in rows:
        idx,prob=predict_row(model,row,threshold)
        details.append({'image':row['image'],'selected':row['options'][idx]['source'],
                        'changed':idx!=0,'pair_probability':prob,
                        'base_error_px':float(row['errors'][0]),'error_px':float(row['errors'][idx])})
    e=np.asarray([r['error_px'] for r in details])
    m={'n':len(e),'mae_px':float(e.mean()),'median_px':float(np.median(e)),
       'p90_px':float(np.percentile(e,90)),'pck25':int((e<=25).sum()),
       'pck50':int((e<=50).sum()),'changed':sum(r['changed'] for r in details)}
    return m,details


def main():
    cohort=json.loads((OUT/'cohort.json').read_text(encoding='utf-8'))
    fit_records=json.loads((OUT/'multiview_train_fit.json').read_text(encoding='utf-8'))['records']
    stop_records=json.loads((OUT/'multiview_train_stop.json').read_text(encoding='utf-8'))['records']
    if (len(fit_records),len(stop_records))!=(213,53):raise ValueError('Incomplete cached train splits')
    fit_rows=prepare(fit_records,cohort['train'],'train');print('fit features',len(fit_rows),flush=True)
    stop_rows=prepare(stop_records,cohort['train'],'train');print('stop features',len(stop_rows),flush=True)
    model,training=train(fit_rows)
    base,_=score(stop_rows,model,None);grid=[]
    for threshold in (.5,.55,.6,.65,.7,.75,.8,.85,.9,.95):
        m,_=score(stop_rows,model,threshold)
        eligible=(m['changed']>0 and m['mae_px']<base['mae_px'] and m['p90_px']<=base['p90_px']
                  and m['pck25']>=base['pck25'] and m['pck50']>=base['pck50'])
        grid.append({'threshold':threshold,'metrics':m,'eligible':eligible})
    options=[r for r in grid if r['eligible']]
    threshold=min(options,key=lambda r:r['metrics']['mae_px'])['threshold'] if options else None
    locked,stop_details=score(stop_rows,model,threshold)
    conservative_metrics,conservative_details=score(stop_rows,model,.95)
    joblib.dump({'model':model,'threshold':threshold,'feature_version':'geometry_hsv_v1'},OUT/'visual_pair_selector.joblib')
    # Read validation failures only after the threshold is frozen on train-stop.
    extreme=json.loads((OUT/'extreme_candidate_diagnostic.json').read_text(encoding='utf-8'))['records']
    val_rows=prepare(extreme,cohort['validation'],'val')
    val_metrics,val_details=score(val_rows,model,threshold)
    output={'protocol':'Train-fit pairwise candidate preference; threshold frozen on train-stop; selected validation failures only are diagnostic; Gold not read.',
            'training':training,'train_stop_baseline':base,'train_stop_grid':grid,'locked_threshold':threshold,
            'train_stop_selected':locked,'train_stop_per_image':stop_details,
            'diagnostic_threshold_0_95':{'metrics':conservative_metrics,
                                         'changed_cases':[r for r in conservative_details if r['changed']]},
            'validation_extreme':val_metrics,'validation_extreme_per_image':val_details,
            'limitations':'Frozen V4 was trained on train-fit/train-stop images; V4 predictions are not out-of-fold. Validation cases were selected for large error. Background false positives have not been measured.'}
    (OUT/'visual_pair_selector.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(json.dumps({k:output[k] for k in ('training','train_stop_baseline','locked_threshold','train_stop_selected','validation_extreme')},indent=2),flush=True)


if __name__=='__main__':main()

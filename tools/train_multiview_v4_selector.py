"""Fit a multiview error ranker on train-fit; lock its margin on train-stop."""
import json
import math
from pathlib import Path
import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestRegressor
from normalize_v4_cohort_exif import OUT, DATA


def feat(candidate, base, width, height):
    x0,y0,x1,y1=candidate['box']; px,py=candidate['point']
    a,b,c,d=base['box']; vx,vy=base['point']; bw=max(c-a,1); bh=max(d-b,1)
    cw=max(x1-x0,1); ch=max(y1-y0,1); diag=max(math.hypot(bw,bh),1)
    source=candidate['source']
    return [candidate['conf'],candidate['kp_conf'],base['conf'],base['kp_conf'],
            candidate['conf']-base['conf'],math.log(cw*ch/(width*height)),math.log(cw/ch),
            (px-x0)/cw,(py-y0)/ch,(px-vx)/diag,(py-vy)/diag,
            math.dist((px,py),(vx,vy))/diag,(px/width),(py/height),
            float(source=='v4'),float(source=='full'),float(source=='flip'),float(source.startswith('tile'))]


def assemble(records, rows, split):
    by_name={r['image']:r for r in rows}; out=[]
    for record in records:
        row=by_name[record['image']]; base={**row['selected'],'source':'v4'}
        options=[base]+record['candidates']
        with Image.open(DATA/split/'images'/record['image']) as im:
            width,height=im.size
        features=np.asarray([feat(c,base,width,height) for c in options],dtype=np.float32)
        errors=np.asarray([math.dist(c['point'],row['gt_px']) for c in options])
        out.append({'image':record['image'],'features':features,'errors':errors,'options':options})
    return out


def metrics(rows,model,margin):
    errors=[]; changed=0; details=[]
    for row in rows:
        risks=model.predict(row['features'])
        idx=int(np.argmin(risks))
        if idx and risks[0]-risks[idx]<margin:idx=0
        if idx and math.dist(row['options'][idx]['point'],row['options'][0]['point'])<1:idx=0
        error=float(row['errors'][idx]);errors.append(error);changed+=int(idx!=0)
        details.append({'image':row['image'],'chosen':row['options'][idx]['source'],'v4_error_px':float(row['errors'][0]),'error_px':error})
    e=np.asarray(errors)
    return {'n':len(e),'mae_px':float(e.mean()),'median_px':float(np.median(e)),'p90_px':float(np.percentile(e,90)),
            'pck25':int((e<=25).sum()),'pck50':int((e<=50).sum()),'changed':changed},details


def main():
    cohort=json.loads((OUT/'cohort.json').read_text(encoding='utf-8'))
    fit_records=json.loads((OUT/'multiview_train_fit.json').read_text())['records']
    stop_records=json.loads((OUT/'multiview_train_stop.json').read_text())['records']
    if len(fit_records)!=213 or len(stop_records)!=53: raise ValueError('Incomplete fixed-split candidate caches')
    fit_rows=assemble(fit_records,cohort['train'],'train');stop_rows=assemble(stop_records,cohort['train'],'train')
    features=np.concatenate([r['features'] for r in fit_rows]); targets=np.concatenate([np.log1p(r['errors']) for r in fit_rows])
    weights=np.concatenate([np.full(len(r['errors']),1/len(r['errors'])) for r in fit_rows])
    model=RandomForestRegressor(n_estimators=200,min_samples_leaf=5,max_features=.8,random_state=20261112,n_jobs=-1)
    model.fit(features,targets,sample_weight=weights)
    base,_=metrics(stop_rows,model,float('inf')); grid=[]
    for margin in [0.,.05,.1,.2,.3,.5,.75,1.]:
        m,_=metrics(stop_rows,model,margin)
        eligible=(m['changed']>0 and m['mae_px']<base['mae_px'] and m['p90_px']<=base['p90_px']
                  and m['pck25']>=base['pck25'] and m['pck50']>=base['pck50'])
        grid.append({'margin':margin,'metrics':m,'eligible':eligible})
    eligible=[r for r in grid if r['eligible']]
    margin=min(eligible,key=lambda r:r['metrics']['mae_px'])['margin'] if eligible else None
    selected,details=metrics(stop_rows,model,margin if margin is not None else float('inf'))
    report={'protocol':'Train-fit learns candidate error; train-stop selects gate; full/flip/tiles and cached V4, no validation selection.',
            'fit_images':len(fit_rows),'stop_images':len(stop_rows),'fit_candidates':len(features),
            'stop_v4':base,'stop_grid':grid,'locked_margin':margin,'stop_selected':selected,'stop_per_image':details,
            'limitation':'The frozen V4 detector was trained on these train images; detector predictions are not out-of-fold. Background false positives not measured.'}
    (OUT/'multiview_selector_train_stop.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    joblib.dump({'model':model,'margin':margin},OUT/'multiview_selector.joblib')
    print(json.dumps({k:v for k,v in report.items() if k not in ('stop_grid','stop_per_image')},indent=2))


if __name__=='__main__':main()

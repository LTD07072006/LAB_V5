"""Re-score frozen validation predictions with the locked Kaggle selector."""
import json
import math
import sys
from pathlib import Path
import joblib
import numpy as np
import sklearn

INPUT=Path('/kaggle/input');WORK=Path('/kaggle/working')


def main():
    matches=list(INPUT.rglob('report.json'))
    matches=[p for p in matches if (p.parent/'selector.joblib').is_file() and (p.parent/'validation.jsonl').is_file()]
    if len(matches)!=1:raise ValueError(f'Cannot find unique OOF run output: {matches}')
    root=matches[0].parent; report=json.loads(matches[0].read_text());gate=report['locked_gate']
    model=joblib.load(root/'selector.joblib')
    records=[json.loads(line) for line in (root/'validation.jsonl').read_text().splitlines() if line.strip()]
    flat=[c for row in records for c in row['candidates']]
    scores=model.predict_proba(np.asarray([c['features'] for c in flat]))[:,1]
    for c,s in zip(flat,scores):c['quality']=float(s)
    details=[]
    for row in records:
        c=row['candidates'];idx=row['baseline_index'];base=c[idx] if idx is not None else None;selected=base
        if gate is not None and c:
            best=max(c,key=lambda x:x['quality'])
            if best['quality']>=gate['threshold'] and (base is None or best['quality']>=base['quality']+gate['margin']):selected=best
        details.append({'image':row['image'],'is_positive':row['is_positive'],
                        'baseline_source':base['source'] if base else None,
                        'selected_source':selected['source'] if selected else None,
                        'changed':selected is not base,
                        'baseline_error_px':base['error_px'] if base else None,
                        'selected_error_px':selected['error_px'] if selected else None,
                        'baseline_point':base['point'] if base else None,
                        'selected_point':selected['point'] if selected else None,
                        'candidate_count':len(c)})
    positives=[r for r in details if r['is_positive']];negatives=[r for r in details if not r['is_positive']]
    def stats(which):
        err=[r[f'{which}_error_px'] for r in positives if r[f'{which}_error_px'] is not None]
        return {'positive':len(positives),'negative':len(negatives),'detected':len(err),
                'mae_px':float(np.mean(err)),'p90_px':float(np.percentile(err,90)),
                'pck25':sum(x<=25 for x in err),'pck50':sum(x<=50 for x in err),
                'fp_images':sum(r[f'{which}_source'] is not None for r in negatives)}
    baseline=stats('baseline'); selected=stats('selected')
    for key in ('detected','pck25','pck50','fp_images'):
        assert baseline[key]==report['validation_baseline'][key],(key,baseline,report['validation_baseline'])
        assert selected[key]==report['validation_selected'][key],(key,selected,report['validation_selected'])
    assert abs(baseline['mae_px']-report['validation_baseline']['mae_px'])<1e-7
    assert abs(selected['mae_px']-report['validation_selected']['mae_px'])<1e-7
    names={'val_1194.jpg','val_1003.jpg','val_228.jpg','val_489.jpg','val_91.jpg','val_362.jpg',
           'val_815.jpg','val_1149.jpg','val_38.jpg','val_724.jpg','val_568.jpg'}
    paired=[r for r in positives if r['baseline_error_px'] is not None and r['selected_error_px'] is not None]
    output={'python':sys.version,'sklearn':sklearn.__version__,'gate':gate,'baseline':baseline,'selected':selected,
            'changed_positive':sum(r['changed'] for r in positives),'changed_negative':sum(r['changed'] for r in negatives),
            'pck25_rescued':sum(r['baseline_error_px'] is not None and r['baseline_error_px']>25 and r['selected_error_px'] is not None and r['selected_error_px']<=25 for r in positives),
            'pck25_lost':sum(r['baseline_error_px'] is not None and r['baseline_error_px']<=25 and (r['selected_error_px'] is None or r['selected_error_px']>25) for r in positives),
            'pck50_rescued':sum(r['baseline_error_px'] is not None and r['baseline_error_px']>50 and r['selected_error_px'] is not None and r['selected_error_px']<=50 for r in positives),
            'pck50_lost':sum(r['baseline_error_px'] is not None and r['baseline_error_px']<=50 and (r['selected_error_px'] is None or r['selected_error_px']>50) for r in positives),
            'paired_mae_delta_px':float(np.mean([r['selected_error_px']-r['baseline_error_px'] for r in paired])),
            'cases_11':[r for r in details if r['image'] in names],'per_image':details}
    (WORK/'oof_postprocess.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in output.items() if k!='per_image'},indent=2),flush=True)


if __name__=='__main__':main()

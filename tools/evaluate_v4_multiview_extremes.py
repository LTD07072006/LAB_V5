"""Report the locked train-stop selector on the selected validation failures."""
import json
import joblib
from normalize_v4_cohort_exif import OUT
from train_multiview_v4_selector import assemble, metrics


def main():
    cohort=json.loads((OUT/'cohort.json').read_text(encoding='utf-8'))
    rows={r['image']:r for r in cohort['validation']}
    records=json.loads((OUT/'extreme_candidate_diagnostic.json').read_text(encoding='utf-8'))['records']
    misses=[r['image'] for r in records if rows[r['image']]['selected'] is None]
    records=[r for r in records if rows[r['image']]['selected'] is not None]
    state=joblib.load(OUT/'multiview_selector.joblib')
    data=assemble(records,cohort['validation'],'val')
    margin=state['margin']
    result,details=metrics(data,state['model'],margin if margin is not None else float('inf'))
    report={'protocol':'Diagnostic on preselected validation failures only. Model and gate already locked on train/train-stop. Not an unbiased validation benchmark.',
            'locked_margin':margin,'selected_metrics':result,'per_image':details,'missing_v4':misses}
    (OUT/'multiview_extreme_selector.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

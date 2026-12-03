"""Score proposal coverage diagnostically; never use GT to generate boxes."""
import json
import math
from pathlib import Path
from generate_v4_box_proposals import OUT, DATA, iou
from normalize_v4_cohort_exif import OUT as COHORT_OUT


def main():
    proposals=json.loads((OUT/'proposals.json').read_text(encoding='utf-8'))
    cohort=json.loads((COHORT_OUT/'cohort.json').read_text(encoding='utf-8'))
    rows={r['image']:r for r in cohort['validation']}; results=[]
    for record in proposals['records']:
        name=record['image']; row=rows[name]; width,height=record['upright_size']
        base={'image':name,'n_detections':record['n_detections'],'n_groups':record['n_groups']}
        if name=='val_362.jpg':
            results.append({**base,'excluded_from_gt_audit':'Suspected invalid positive; no visible flame. Kept for proposal inspection.'})
            continue
        label=DATA/'val'/'labels'/(Path(name).stem+'.txt')
        lines=[line.split() for line in label.read_text().splitlines() if line.strip()]
        if len(lines)!=1 or len(lines[0])!=8:raise ValueError(f'Expected one pose label: {name}')
        _,cx,cy,bw,bh,_,_,_=map(float,lines[0])
        gt_box=[(cx-bw/2)*width,(cy-bh/2)*height,(cx+bw/2)*width,(cy+bh/2)*height]
        gt_point=row['gt_px']
        candidates=[{'group_id':g['id'],**member} for g in record['groups'] for member in g['members']]
        best_box=max(candidates,key=lambda c:iou(c['box'],gt_box),default=None)
        best_point=min(candidates,key=lambda c:math.dist(c['point'],gt_point),default=None)
        groups=record['groups']
        target_in_roi=lambda key:any(g[key][0]<=gt_point[0]<=g[key][2] and g[key][1]<=gt_point[1]<=g[key][3] for g in groups)
        results.append({**base,'gt_box':gt_box,'gt_point':gt_point,
                        'best_box_iou_oracle':iou(best_box['box'],gt_box) if best_box else None,
                        'best_box_group_oracle':best_box['group_id'] if best_box else None,
                        'best_point_error_px_oracle':math.dist(best_point['point'],gt_point) if best_point else None,
                        'best_point_group_oracle':best_point['group_id'] if best_point else None,
                        'best_point_source_oracle':best_point['source'] if best_point else None,
                        'gt_point_in_any_box':any(g['box'][0]<=gt_point[0]<=g['box'][2] and g['box'][1]<=gt_point[1]<=g['box'][3] for g in groups),
                        'gt_point_in_any_roi_1_2x':target_in_roi('roi_1_2x'),
                        'gt_point_in_any_roi_1_5x':target_in_roi('roi_1_5x'),
                        'gt_point_in_any_roi_2x':target_in_roi('roi_2x'),
                        'gt_point_in_any_roi_context_min48px':target_in_roi('roi_context_min48px'),
                        'label_review':'ambiguous contact point' if name in ('val_815.jpg','val_489.jpg','val_724.jpg','val_568.jpg','val_38.jpg') else 'existing label, not revalidated independently'})
    scored=[r for r in results if 'best_box_iou_oracle' in r]
    report={'protocol':'Selected validation failures only; GT is used solely for coverage diagnostics after proposal generation. Oracle scores do not select predictions.',
            'excluded':['val_362.jpg'], 'images_scored':len(scored),
            'at_least_one_box_iou_ge_0_5':sum(r['best_box_iou_oracle'] is not None and r['best_box_iou_oracle']>=.5 for r in scored),
            'at_least_one_point_within_25px':sum(r['best_point_error_px_oracle'] is not None and r['best_point_error_px_oracle']<=25 for r in scored),
            'at_least_one_point_within_50px':sum(r['best_point_error_px_oracle'] is not None and r['best_point_error_px_oracle']<=50 for r in scored),
            'results':results}
    (OUT/'coverage_diagnostic.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

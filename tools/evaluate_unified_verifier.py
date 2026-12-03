"""Run one V4 pairwise policy for every validation image, then score the saved points."""
from __future__ import annotations

import argparse
import csv
import filecmp
import json
import math
import statistics
import sys
from pathlib import Path
from time import perf_counter

import cv2
import joblib
import numpy as np
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

import v4_pairwise_verifier as v


def csv_write(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def detection_record(d):
    return {'point':d.point,'box':d.box,'source':d.source} if d else None


def inputs(cache):
    frozen = {r['image']:v.Detection.from_record(r['full640'],'full640') for r in v.load_rows(v.FROZEN)}
    raw = {r['image']:v.prepared_candidates(r['candidates']) for r in v.load_rows(cache)}
    if raw.keys()!=frozen.keys() or len(raw)!=1300:
        raise ValueError('Validation prediction cache does not align with the 1,300 frozen images')
    return frozen,raw


def label_inputs(cache):
    frozen = {r['image']:(r['gt'],r['full640_ms']) for r in v.load_rows(v.FROZEN)}
    for r in v.load_rows(cache):
        gt = r['gt_px']
        old = frozen[r['image']][0]
        if (gt is None)!=(old is None) or (gt is not None and math.dist(gt,old)>.001):
            raise ValueError(f'GT frame mismatch for {r["image"]}')
    return frozen


def choose(pairs, variant):
    start = perf_counter()
    policy = variant['lock']['policy']
    scores = v.score(pairs,variant['model']) if policy is not None else None
    index = v.select_index(pairs,scores,policy)
    picked = pairs.options[index] if index is not None else pairs.base
    return {'prediction':detection_record(picked), 'changed':index is not None,
            'scores':dict(zip(('gain','damage','correct'),(float(x[index]) for x in scores),strict=True)) if index is not None else None,
            'replay_ms':pairs.elapsed_ms+1000*(perf_counter()-start)}


def run_predictions(path, variant_models, cache, stage):
    frozen,raw = inputs(cache)
    runs = []
    with path.open('w',encoding='utf-8',newline='\n') as stream, threadpool_limits(limits=2):
        for i,(name,base) in enumerate(frozen.items(),1):
            image = cv2.imread(str(v.DATA/'val/images'/name))
            if image is None:
                raise FileNotFoundError(name)
            h,w = image.shape[:2]
            pool = tuple(c for c in raw[name] if v.valid_in_image(c,w,h))
            pairs = v.pair_features(image,base,pool)
            variants = {'v4':{'prediction':detection_record(base),'changed':False,'scores':None,'replay_ms':None}}
            variants.update({key:choose(pairs,variant) for key,variant in variant_models.items()})
            if stage=='p1':
                for family in ('full','flip','tile'):
                    remaining = tuple(c for c in pool if v.family(c)!=family)
                    variants[f'without_{family}'] = choose(v.pair_features(image,base,remaining),variant_models['context'])
            exact = [c.point for c in pool]
            survived = [c.point for c,ok in zip(pairs.options,pairs.hard_mask,strict=True) if ok]
            row = {'image':name,'width':w,'height':h,'variants':variants,
                   'oracle_raw':exact,'oracle_unfiltered': [c.point for c in pairs.options],
                   'oracle_hard':survived,
                   'roi_tight':base.box if base else None,
                   'roi_extended':[*base.box[:3],min(h,base.box[3]+.25*(base.box[3]-base.box[1]))] if base else None}
            stream.write(json.dumps(row,allow_nan=False)+'\n')
            runs.append(row)
            if i%250==0:
                print(f'Blind validation {i}/{len(frozen)}',flush=True)
    return runs


def error(d, gt):
    return v.point_error(d['point'] if d else None,gt)


def load_instances(r, gt):
    data = v.ROOT/'datasets/home-fire-dataset/val'
    path = data/'labels'/Path(r['image']).with_suffix('.txt').name
    if not path.exists():
        return [] if gt is None else None
    h,w = r['height'],r['width']
    if not filecmp.cmp(data/'images'/r['image'],v.DATA/'val/images'/r['image'],shallow=False):
        return None
    instances = []
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        fields = line.split()
        if len(fields)<8:
            continue
        cx,cy,bw,bh,x,y,visible = map(float,fields[1:8])
        if visible>0 and 0<=x<=1 and 0<=y<=1 and min(bw,bh)>0:
            instances.append({'box':((cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h),'point':(x*w,y*h)})
    return instances if instances or gt is None else None


def match_instances(predictions, instances, diagonal):
    if not predictions or not instances:
        return []
    n = len(predictions)
    cost = np.full((n,len(instances)+n),2*(n+1)*diagonal)
    cost[:,len(instances):] = (n+1)*diagonal
    for i,p in enumerate(predictions):
        for j,q in enumerate(instances):
            if v.iou(p['box'],q['box'])>=.25:
                cost[i,j] = math.dist(p['point'],q['point'])
    ix,jx = linear_sum_assignment(cost)
    return [float(cost[i,j]) for i,j in zip(ix,jx,strict=True) if j<len(instances) and cost[i,j]<(n+1)*diagonal]


def measure_runs(runs, annotations, output, extended_roi_name='V4 box + bottom 25%',
                 replay_scope='cached pool feature extraction and scoring, no detector or image decode'):
    names = list(runs[0]['variants'])
    before = [error(r['variants']['v4']['prediction'],annotations[r['image']][0]) for r in runs]
    stop_names = {row['image'] for row in csv.DictReader((v.ROOT/'output/v4_ungated_tail_tile_audit/ungated_cases.csv').open(encoding='utf-8-sig'))}
    original_tail = {r['image'] for i,r in enumerate(runs) if before[i] is not None and 100<before[i]<math.inf}
    details = [{'image':r['image'],'v4_error_px':before[i] if before[i] is not None and math.isfinite(before[i]) else None}
               for i,r in enumerate(runs)]
    instance_gt = [load_instances(r,annotations[r['image']][0]) for r in runs]
    table, instances = [], []
    result = {}
    for name in names:
        picks = [r['variants'][name] for r in runs]
        errors = [error(p['prediction'],annotations[r['image']][0]) for r,p in zip(runs,picks,strict=True)]
        m = v.metric_values(before,errors,[p['changed'] for p in picks])
        m['background_fp'] = sum(p['prediction'] is not None and before[i] is None for i,p in enumerate(picks))
        m['background'] = sum(e is None for e in before)
        latencies = [annotations[r['image']][1] if name=='v4' else p['replay_ms'] for r,p in zip(runs,picks,strict=True)]
        latencies = [x for x in latencies if x is not None]
        m.update({'p50_ms':float(np.percentile(latencies,50)),'p95_ms':float(np.percentile(latencies,95)),
                  'latency_scope':'archived V4 640 detector' if name=='v4' else replay_scope})
        rescued = [r['image'] for i,r in enumerate(runs) if r['image'] in original_tail and errors[i]<=100]
        regressions = [r['image'] for i,r in enumerate(runs) if before[i] is not None and before[i]<=100<errors[i]<math.inf]
        result[name] = {'metrics':m,'rescued':rescued,'rescued_in_ungated25':[n for n in rescued if n in stop_names],
                        'regressions':regressions}
        table.append({'variant':name,**m,'rescued_in_25':len(result[name]['rescued_in_ungated25'])})
        matched, gt_count, pred_count, skipped = [],0,0,0
        for i,(r,p,gt_instances) in enumerate(zip(runs,picks,instance_gt,strict=True)):
            e = errors[i]
            details[i][f'{name}_error_px'] = e if e is not None and math.isfinite(e) else None
            details[i][f'{name}_source'] = p['prediction']['source'] if p['prediction'] else None
            if gt_instances is None:
                skipped += 1
                continue
            predicted = [p['prediction']] if p['prediction'] else []
            gt_count += len(gt_instances)
            pred_count += len(predicted)
            matched.extend(match_instances(predicted,gt_instances,math.hypot(r['width'],r['height'])))
        instances.append({'variant':name,'images_with_available_instance_labels':len(runs)-skipped,
                          'unavailable_labels_or_frame_mismatch':skipped,'gt_instances':gt_count,'matched':len(matched),
                          'match_rate':len(matched)/gt_count if gt_count else None,'unmatched_gt':gt_count-len(matched),
                          'extra_predictions':pred_count-len(matched),'matched_mean_px':statistics.mean(matched) if matched else None})
    oracle = []
    for cohort,nameset in [('all_positive',None),('baseline_tail49',original_tail),('ungated25',stop_names)]:
        selected = [r for r in runs if annotations[r['image']][0] is not None and (nameset is None or r['image'] in nameset)]
        for stage in ('oracle_raw','oracle_unfiltered','oracle_hard'):
            closest = []
            for r in selected:
                base = r['variants']['v4']['prediction']
                points = [base['point']] if base else []
                points.extend(r[stage])
                closest.append(min((math.dist(p,annotations[r['image']][0]) for p in points),default=math.inf))
            oracle.append({'cohort':cohort,'stage':stage,'images':len(closest),
                           **{f'within{t}':sum(e<=t for e in closest) for t in (25,50,100)}})
    roi = []
    for label,key in [('V4 box','roi_tight'),(extended_roi_name,'roi_extended')]:
        rows = [r for r in runs if annotations[r['image']][0] is not None and r[key]]
        covered = []
        for r in rows:
            x,y = annotations[r['image']][0]
            a,b,c,d = r[key]
            covered.append(a<=x<=c and b<=y<=d)
        roi.append({'roi':label,'valid_v4_points':len(covered),'gt_inside':sum(covered),
                    'tail49_gt_inside':sum(ok and r['image'] in original_tail for r,ok in zip(rows,covered,strict=True))})
    csv_write(output/'legacy_benchmark.csv',table)
    csv_write(output/'per_image.csv',details)
    csv_write(output/'oracle_candidate_coverage.csv',oracle)
    csv_write(output/'multi_instance_matching.csv',instances)
    csv_write(output/'roi_coverage.csv',roi)
    return result,oracle,instances


def plot_stop(state, output):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    fig,axes = plt.subplots(1,2,figsize=(10,4))
    curve,reliability = [],[]
    for name,variant in state['variants'].items():
        grid = variant['lock']['grid']
        total = len(state['lock_images'])
        xs = [100*t['metrics']['switches']/total for t in grid]
        ys = [t['metrics']['new100'] for t in grid]
        axes[0].scatter(xs,ys,s=14,alpha=.5,label=name)
        curve.extend({'variant':name,'switch_percent':x,'new100':y,**t['policy']} for x,y,t in zip(xs,ys,grid,strict=True))
        for key,stats in variant.get('calibration_report',{}).items():
            reliability.extend({'variant':name,'event':key,'raw_brier':stats['raw_brier'],
                                'platt_brier':stats['platt_brier'],**row} for row in stats['bins'])
            if key=='damage':
                bins = [row for row in stats['bins'] if row['pairs']]
                axes[1].plot([row['predicted'] for row in bins],[row['observed'] for row in bins],'o-',label=name)
    axes[0].set(xlabel='Images switched (%)',ylabel='New errors >100 px',title='Risk and switching on policy-lock split')
    axes[1].plot([0,1],[0,1],'--',color='gray')
    axes[1].set(xlabel='Predicted damage probability',ylabel='Observed event rate',title='Platt calibration on policy-lock split')
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    fig.savefig(output/'risk_and_calibration.png',dpi=150)
    plt.close(fig)
    csv_write(output/'risk_coverage.csv',curve)
    csv_write(output/'reliability.csv',reliability)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split',choices=('val',),default='val')
    parser.add_argument('--save-dir',type=Path,default=v.OUT)
    parser.add_argument('--model',type=Path,default=v.OUT/'pairwise_verifier.joblib')
    parser.add_argument('--cache',type=Path,default=v.CACHE/'validation.jsonl')
    parser.add_argument('--stage',choices=('p0','p1'),default='p0')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    state = joblib.load(args.model)
    variants = state['variants']
    if args.stage=='p0':
        variants = {k:item for k,item in variants.items() if k in ('geometry','context')}
    elif not {'context_hard','context_soft'}<=variants.keys():
        raise ValueError('Lock the P1 corridor variants on train-stop first')
    args.save_dir.mkdir(parents=True,exist_ok=True)
    runs = run_predictions(args.save_dir/'predictions.jsonl',variants,args.cache,args.stage)
    results,oracle,instances = measure_runs(runs,label_inputs(args.cache),args.save_dir)
    eligibility = {name:(m['new100']==0 and m['rescued100']>=10 and m['pck25']>=721 and m['pck50']>=783
                         and m['mean_px']<=25.0 and m['median_px']<=6.90)
                   for name,r in results.items() if name in variants for m in (r['metrics'],)}
    summary = {'stage':args.stage,'prediction_cache_sha256':v.digest(args.cache),'model_sha256':v.digest(args.model),
               'protocol':'Uniform candidate cache already generated with full/flip/tile 768 for all 1300 images. Legacy V4 640 baseline. Validation is exploratory.',
               'variants':results,'oracle':oracle,'instance_matching':instances,'acceptance':eligibility,
               'promotion':max((n for n in eligibility if eligibility[n]),
                               key=lambda n:results[n]['metrics']['rescued100'],default=None)}
    v.write_json(args.save_dir/'summary.json',summary)
    plot_stop({**state,'variants':variants},args.save_dir)
    for k,r in results.items():
        m = r['metrics']
        print(f'{k}: mean={m["mean_px"]:.2f}; median={m["median_px"]:.2f}; >100={m["over100"]}; rescued={m["rescued100"]}; new={m["new100"]}',flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()

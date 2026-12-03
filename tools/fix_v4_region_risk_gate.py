"""Lock separate local refinement and distant replacement gates on train-stop."""
import csv
import json
import math

import joblib
from threadpoolctl import threadpool_limits

import fix_v4_candidate_risk as risk
import benchmark_v4_large_error_rescue as rescue

OUT = risk.ROOT / 'output/v4_region_risk_gate'


def select(rows, local_margin, remote_margin, risk_cap=None):
    converted, details = [], []
    for row in rows:
        best = 0
        eligible = []
        for index, candidate in enumerate(row['options'][1:], 1):
            overlap = rescue.iou(row['base']['box'], candidate['box'])
            local = overlap >= .35
            margin = local_margin if local else remote_margin
            gain = row['risk'][0] - row['risk'][index]
            if (margin is not None and gain >= margin
                    and (risk_cap is None or row['risk'][index] <= risk_cap)):
                eligible.append((row['risk'][index], index, local, gain))
        chosen = min(eligible, default=None)
        if chosen:
            best = chosen[1]
        candidate = row['options'][best] if row['options'] else row['base']
        converted.append({'gt': row['gt_px'], 'full640': row['base'], 'selected': candidate})
        details.append({'image': row['image'], 'changed': best > 0,
                        'local': chosen[2] if chosen else None,
                        'gain': chosen[3] if chosen else None,
                        'base_error_px': rescue.error(row, row['base']),
                        'selected_error_px': rescue.error(row, candidate),
                        'selected_point': candidate['point'] if candidate else None,
                        'selected_box': candidate['box'] if candidate else None})
    return risk.pair.inference.metrics(converted, 'selected'), details


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = joblib.load(risk.OUT/'selector.joblib')['model']
    stop = joblib.load(risk.OUT/'stop_features.joblib')
    with threadpool_limits(limits=2):
        risk.attach(stop, model)
        base, _ = select(stop, None, None)
        trials = []
        for local in (None, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200):
            for remote in (None, 50, 100, 150, 200, 300):
                m, _ = select(stop, local, remote)
                accepted = (m['over100'] < base['over100'] and m['pck25'] >= base['pck25']
                            and m['pck50'] >= base['pck50'] and m['mean_px'] < base['mean_px'])
                trials.append({'local_margin': local, 'remote_margin': remote,
                               'metrics': m, 'accepted': accepted})
        locked = min((t for t in trials if t['accepted']), default=None,
                     key=lambda t: (t['metrics']['over100'], t['metrics']['new100'], t['metrics']['mean_px']))
        local, remote = (locked['local_margin'], locked['remote_margin']) if locked else (None, None)
        cap_trials = []
        for cap in (10, 25, 50, 75, 100, None):
            m, _ = select(stop, local, remote, cap)
            accepted = (m['over100'] < base['over100'] and m['pck25'] >= base['pck25']
                        and m['pck50'] >= base['pck50'] and m['mean_px'] < base['mean_px'])
            cap_trials.append({'risk_cap': cap, 'metrics': m, 'accepted': accepted})
        capped = min((t for t in cap_trials if t['accepted']), default=None,
                     key=lambda t: (t['metrics']['over100'], t['metrics']['new100'],
                                    t['metrics']['mean_px'], t['risk_cap'] if t['risk_cap'] is not None else 10000))
        risk_cap = capped['risk_cap'] if capped else None
        if locked:
            locked = {**locked, 'risk_cap': risk_cap, 'metrics': capped['metrics'] if capped else locked['metrics']}
        joblib.dump({'model': model, 'local_margin': local, 'remote_margin': remote,
                     'risk_cap': risk_cap, 'feature_version': 'candidate_context_support_fraction_v1'},
                    OUT/'selector.joblib')
        (OUT/'train_stop.json').write_text(json.dumps({'locked': locked, 'grid': trials, 'cap_trials': cap_trials}, indent=2), encoding='utf-8')
        print('Locked local/remote', local, remote, flush=True)
        val = joblib.load(risk.OUT/'validation768_features.joblib')
        target = joblib.load(risk.OUT/'target960_features.joblib')
        risk.attach(val, model)
        risk.attach(target, model)
        val_metrics, val_details = select(val, local, remote, risk_cap)
        target_metrics, target_details = select(target, local, remote, risk_cap)
        target_by_name = {r['image']: r for r in target}
        mixed = [target_by_name.get(r['image'], r) for r in val]
        mixed_metrics, mixed_details = select(mixed, local, remote, risk_cap)
        baseline, _ = select(val, None, None)
    result = {'protocol': 'Candidate risk model trained on OOF crops. Two margins selected exclusively '
                         'on stop for local (box IoU>=.35) and distant candidates. Validation previously '
                         'explored, including development of this variant. Mixed 768/960 replay is diagnostic.',
              'locked': locked, 'baseline': baseline, 'validation768': val_metrics,
              'target25_960': target_metrics, 'mixed_replay': mixed_metrics,
              'target_decisions': target_details, 'production_ready': False}
    (OUT/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    for filename, details in [('per_image.csv', mixed_details), ('target25.csv', target_details),
                              ('validation768.csv', val_details)]:
        with (OUT/filename).open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(details[0]))
            writer.writeheader()
            writer.writerows(details)
    print(json.dumps({k:v for k,v in result.items() if k!='target_decisions'}, indent=2), flush=True)


if __name__ == '__main__':
    main()

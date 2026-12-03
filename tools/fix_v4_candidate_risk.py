"""Estimate individual candidate localization risk on OOF data and lock on stop."""
from __future__ import annotations

import csv
import json
import math

import cv2
import joblib
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

import fix_v4_ungated_pair_ranker as pair
import benchmark_v4_large_error_rescue as rescue

ROOT = pair.ROOT
OUT = ROOT / 'output/v4_candidate_risk'


def prepare(records, split):
    rows = []
    for index, row in enumerate(records, 1):
        base = row['base']
        if base is None or base.get('point') is None:
            rows.append({**row, 'options': [], 'matrix': []})
            continue
        image = cv2.imread(str(pair.inference.DATA / split / 'images' / row['image']))
        if image is None:
            raise ValueError(row['image'])
        height, width = image.shape[:2]
        tiles = [c for c in row['candidates'] if c['source'].startswith('tile')
                 and 0 <= c['point'][0] < width and 0 <= c['point'][1] < height]
        box = base['box']
        flip = row.get('flip')
        if flip is None:
            flips = [c for c in row['candidates'] if c['source'] == 'flip' and c['conf'] >= .25]
            flip = max(flips, key=lambda c: (rescue.area(c['box']), c['conf']), default=None)
        flip_gap = math.dist(base['point'], flip['point']) if flip and flip['point'] else 0.
        gate = (pair.inference.span(box) / max(height, width) < .20
                or min(box[:2]) < 8 or box[2] > width-8 or box[3] > height-8
                or flip_gap > .05 * max(8., rescue.diag(box)))
        options = [base] + tiles if gate else [base]
        matrix = []
        for candidate in options:
            features = pair.candidate_features(image, candidate, tiles)
            # Use support fraction, independent of the number of tiles in a grid.
            features = np.delete(features, 8)
            matrix.append(features)
        rows.append({**row, 'options': options, 'matrix': matrix, 'gate': gate})
        if index % 200 == 0:
            print(f'{split} candidate features {index}/{len(records)}', flush=True)
    return rows


def train(rows):
    x, y, weights = [], [], []
    for row in rows:
        for candidate, features in zip(row['options'], row['matrix'], strict=True):
            error = rescue.error(row, candidate)
            cost = min(error, 400) + 100 * (error > 100) if error is not None else 500.
            weight = rescue.LABEL_WEIGHTS.get(row.get('base_source'), .7) if error is not None else 1.
            x.append(features)
            y.append(cost)
            weights.append(weight / len(row['options']))
    model = HistGradientBoostingRegressor(max_iter=150, max_leaf_nodes=15,
                min_samples_leaf=30, learning_rate=.05, l2_regularization=5.,
                random_state=20261119, early_stopping=False)
    model.fit(np.asarray(x), np.asarray(y), sample_weight=np.asarray(weights))
    return model, len(x)


def attach(rows, model):
    for row in rows:
        row['risk'] = model.predict(np.asarray(row['matrix'])).tolist() if row['matrix'] else []


def evaluate(rows, margin):
    converted, details = [], []
    for row in rows:
        risks = row['risk']
        best = int(np.argmin(risks)) if risks else 0
        gain = risks[0] - risks[best] if risks else 0.
        changed = best > 0 and margin is not None and gain >= margin
        selected = row['options'][best] if changed else row['base']
        converted.append({'gt': row['gt_px'], 'full640': row['base'], 'risk': selected})
        before = rescue.error(row, row['base'])
        after = rescue.error(row, selected)
        details.append({'image': row['image'], 'changed': changed, 'gate': row.get('gate', False),
                        'predicted_gain': gain, 'base_error_px': before, 'selected_error_px': after,
                        'selected_point': selected['point'] if selected else None,
                        'selected_box': selected['box'] if selected else None,
                        'selected_source': selected.get('source', 'full640') if selected else None})
    return pair.inference.metrics(converted, 'risk'), details


def features(name, records, split):
    path = OUT / f'{name}_features.joblib'
    if path.exists():
        return joblib.load(path)
    rows = prepare(records, split)
    joblib.dump(rows, path)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    cache = rescue.CACHE
    fit = rescue.prepare_fit([r for i in range(3) for r in pair.load(cache / f'oof_fold{i}.jsonl')])
    stop = rescue.prepare_fit(pair.load(cache / 'train_stop.jsonl'))
    if {r['image'] for r in fit} & {r['image'] for r in stop}:
        raise ValueError('Fit-stop overlap')
    with threadpool_limits(limits=2):
        fit = features('fit', fit, 'train')
        stop = features('stop', stop, 'train')
        model, samples = train(fit)
        attach(stop, model)
        stop_base, _ = evaluate(stop, None)
        grid = []
        for margin in (5, 10, 20, 30, 50, 75, 100, 150, 200):
            m, _ = evaluate(stop, margin)
            accepted = (m['over100'] < stop_base['over100'] and m['pck25'] >= stop_base['pck25']
                        and m['pck50'] >= stop_base['pck50'] and m['mean_px'] < stop_base['mean_px'])
            grid.append({'margin': margin, 'accepted': accepted, 'metrics': m})
        locked = min((g for g in grid if g['accepted']), default=None,
                     key=lambda g: (g['metrics']['over100'], g['metrics']['new100'], g['metrics']['mean_px']))
        margin = locked['margin'] if locked else None
        joblib.dump({'model': model, 'margin': margin, 'feature_version': 'candidate_context_support_fraction_v1'}, OUT/'selector.joblib')
        (OUT/'train_stop.json').write_text(json.dumps({'baseline': stop_base, 'grid': grid, 'locked': locked}, indent=2), encoding='utf-8')
        print('Locked margin', margin, flush=True)
        val = rescue.prepare_validation(pair.load(cache/'validation.jsonl'))
        frozen = {r['image']: r for r in pair.load(pair.inference.OUT/'hybrid_progress.jsonl')}
        for row in val:
            det = frozen[row['image']]['full640']
            row['base'] = {**det, 'kp_conf': det['kp']} if det else None
        val = features('validation768', val, 'val')
        target = features('target960', pair.collect_tiles(), 'val')
        attach(val, model)
        attach(target, model)
        baseline, _ = evaluate(val, None)
        val_metrics, val_details = evaluate(val, margin)
        target_metrics, target_details = evaluate(target, margin)
        replacements = {r['image']: r for r in target}
        # Combined replay applies the 960 pool to the selected 25 images and 768 elsewhere.
        mixed = [replacements.get(r['image'], r) for r in val]
        mixed_metrics, mixed_details = evaluate(mixed, margin)
    result = {'protocol': 'Individual candidate cost min(error,400)+100*I(error>100), fitted only on '
                         'grouped OOF train predictions. Includes negative candidates. Stop margin locked '
                         'before validation. Gate uses box size, image border, and flip disagreement. '
                         'Support fraction replaces absolute tile count. Mixed replay is exploratory '
                         'because 25 validation failure images receive a different tile grid.',
              'training_candidates': samples, 'locked': locked, 'baseline': baseline,
              'validation768': val_metrics, 'target25_960': target_metrics,
              'mixed_replay': mixed_metrics, 'target_decisions': target_details,
              'production_ready': False}
    (OUT/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    for name, rows in [('per_image.csv', mixed_details), ('validation768.csv', val_details), ('target25.csv', target_details)]:
        with (OUT/name).open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({k: v for k, v in result.items() if k != 'target_decisions'}, indent=2), flush=True)


if __name__ == '__main__':
    main()

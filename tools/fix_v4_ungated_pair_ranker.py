"""Train on grouped OOF crops, lock on stop, then replay validation and target tiles.

The 960 px target cohort was selected using validation errors. Its full-set
rollup is a diagnostic of applying changes only to those 25 images.
"""
from __future__ import annotations

import csv
import argparse
import json
import math
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

import benchmark_v4_resolution_tile as inference
import benchmark_v4_large_error_rescue as rescue
from kaggle_oof_selector import appearance

ROOT = inference.ROOT
OUT = ROOT / 'output/v4_ungated_pair_ranker'
THRESHOLDS = (10, 25, 50, 75, 100, 150, 200, 300, 400, 600)
OBJECTIVE = 'gain'


def load(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]


def collect_tiles():
    path = ROOT / 'output/v4_ungated_pair_ranker/target960.jsonl'
    rows = {row['image']: row for row in load(path)} if path.exists() else {}
    targets = load(ROOT / 'output/v4_ungated_tail_tile_audit/ungated_progress.jsonl')
    pending = [row for row in targets if row['image'] not in rows]
    if pending:
        model = inference.YOLO(str(inference.V4))
        with path.open('a', encoding='utf-8') as stream, torch.inference_mode():
            for row in pending:
                image = cv2.imread(str(inference.DATA / 'val/images' / row['image']))
                if image is None:
                    raise ValueError(row['image'])
                groups = inference.crop_detections(model, inference.tiles(image), image, 'cpu')
                candidates = [{**det, 'source': f'tile{tile}', 'kp_conf': det['kp']}
                              for tile, group in enumerate(groups) for det in group]
                result = {'image': row['image'], 'gt_px': row['gt'],
                          'base': {**row['full'], 'kp_conf': row['full']['kp']},
                          'candidates': candidates, 'flip': row['flip']}
                stream.write(json.dumps(result, allow_nan=False) + '\n')
                stream.flush()
                rows[row['image']] = result
                print(f'960 candidates {len(rows)}/25', flush=True)
    return list(rows.values())


def candidate_features(image, det, candidates):
    height, width = image.shape[:2]
    x0, y0, x1, y1 = det['box']
    bw, bh = max(1., x1-x0), max(1., y1-y0)
    px, py = det['point']
    tile_sources = {c['source'] for c in candidates if c['source'].startswith('tile')}
    supporters = {c['source'] for c in candidates if c['source'].startswith('tile')
                  and rescue.iou(det['box'], c['box']) >= .35
                  and math.dist(det['point'], c['point']) <= max(16., .35 * math.hypot(bw, bh))}
    context, _, _ = inference.context_crop(image, det['box'])
    geometry = [det['conf'], det['kp_conf'], math.log(bw*bh/(width*height)),
                math.log(bw/bh), px/width, py/height, (px-x0)/bw, (py-y0)/bh,
                len(supporters), len(supporters)/max(1, len(tile_sources))]
    return np.asarray(geometry + appearance(image, det['box'])
                      + appearance(context, [0, 0, context.shape[1], context.shape[0]]), dtype=np.float32)


def prepare(rows, split):
    output = []
    for index, row in enumerate(rows, 1):
        base = row['base']
        if base is None or base.get('point') is None:
            output.append({**row, 'options': [], 'matrix': []})
            continue
        image = cv2.imread(str(inference.DATA / split / 'images' / row['image']))
        if image is None:
            raise ValueError(row['image'])
        h, w = image.shape[:2]
        candidates = [c for c in row['candidates'] if c['source'].startswith('tile')
                      and 0 <= c['point'][0] < w and 0 <= c['point'][1] < h]
        # Fixed geometric extension, independent of validation labels.
        box = base['box']
        gate = (inference.span(box) / max(h, w) < .20 or min(box[:2]) < 8
                or box[2] > w-8 or box[3] > h-8)
        options = [c for c in candidates if math.dist(c['point'], base['point']) >= 1] if gate else []
        baseline_features = candidate_features(image, base, candidates)
        matrix = []
        for candidate in options:
            features = candidate_features(image, candidate, candidates)
            matrix.append(np.concatenate([baseline_features, features, features-baseline_features,
                          [rescue.iou(box, candidate['box']),
                           math.dist(base['point'], candidate['point']) / max(8, rescue.diag(box))]]))
        output.append({**row, 'options': options, 'matrix': matrix, 'gate': gate})
        if index % 200 == 0:
            print(f'{split} features {index}/{len(rows)}', flush=True)
    return output


def fit(rows):
    x, y, weights = [], [], []
    for row in rows:
        if row['gt_px'] is None or not row['options']:
            continue
        before = math.dist(row['base']['point'], row['gt_px'])
        weight = rescue.LABEL_WEIGHTS.get(row.get('base_source'), .7) / len(row['options'])
        for candidate, features in zip(row['options'], row['matrix'], strict=True):
            after = math.dist(candidate['point'], row['gt_px'])
            x.append(features)
            gain = min(before, 400)-min(after, 400)+100*(int(before>100)-int(after>100))
            y.append(int(after+5 < before) if OBJECTIVE == 'win' else gain)
            weights.append(weight * (3 if OBJECTIVE == 'win' and before <= 100 < after else 1))
    estimator = HistGradientBoostingClassifier if OBJECTIVE == 'win' else HistGradientBoostingRegressor
    model = estimator(max_iter=120, max_leaf_nodes=7,
                min_samples_leaf=30, l2_regularization=5., learning_rate=.05,
                early_stopping=False, random_state=20261118)
    model.fit(np.asarray(x), np.asarray(y), sample_weight=np.asarray(weights))
    return model, len(x)


def score(rows, model):
    for row in rows:
        if not row['options']:
            row['scores'] = []
        elif OBJECTIVE == 'win':
            row['scores'] = model.predict_proba(np.asarray(row['matrix']))[:, 1].tolist()
        else:
            row['scores'] = model.predict(np.asarray(row['matrix'])).tolist()


def evaluate(rows, threshold):
    converted, details = [], []
    for row in rows:
        best = int(np.argmax(row['scores'])) if row['scores'] else None
        change = best is not None and threshold is not None and row['scores'][best] >= threshold
        selected = row['options'][best] if change else row['base']
        converted.append({'gt': row['gt_px'], 'full640': row['base'], 'learned': selected})
        before = rescue.error(row, row['base'])
        after = rescue.error(row, selected)
        details.append({'image': row['image'], 'changed': change, 'base_error_px': before,
                        'selected_error_px': after, 'score': row['scores'][best] if best is not None else None,
                        'selected_point': selected['point'] if selected else None,
                        'selected_source': selected.get('source', 'full640') if selected else None})
    return inference.metrics(converted, 'learned'), details


def main():
    global OUT, OBJECTIVE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--objective', choices=('gain', 'win'), default='gain')
    args = parser.parse_args()
    OBJECTIVE = args.objective
    if OBJECTIVE == 'win':
        OUT = ROOT / 'output/v4_ungated_pair_classifier'
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cache = rescue.CACHE
    fit_rows = rescue.prepare_fit([row for fold in range(3)
                                  for row in load(cache / f'oof_fold{fold}.jsonl')])
    stop_rows = rescue.prepare_fit(load(cache / 'train_stop.jsonl'))
    if {r['image'] for r in fit_rows} & {r['image'] for r in stop_rows}:
        raise ValueError('Fit-stop overlap')
    with threadpool_limits(limits=2):
        train = prepare(fit_rows, 'train')
        stop = prepare(stop_rows, 'train')
        model, pairs = fit(train)
        score(stop, model)
        baseline_stop, _ = evaluate(stop, None)
        trials = []
        thresholds = (.55, .6, .65, .7, .75, .8, .85, .9, .95, .975, .99) if OBJECTIVE == 'win' else THRESHOLDS
        for threshold in thresholds:
            metrics, _ = evaluate(stop, threshold)
            accepted = (metrics['over100'] < baseline_stop['over100']
                        and metrics['pck25'] >= baseline_stop['pck25']
                        and metrics['pck50'] >= baseline_stop['pck50']
                        and metrics['mean_px'] < baseline_stop['mean_px'])
            trials.append({'threshold': threshold, 'accepted': accepted, 'metrics': metrics})
        eligible = [trial for trial in trials if trial['accepted']]
        locked = min(eligible, key=lambda t: (t['metrics']['over100'], t['metrics']['new100'],
                                             t['metrics']['mean_px']), default=None)
        threshold = locked['threshold'] if locked else None
        joblib.dump({'model': model, 'threshold': threshold, 'features': 'context_tile_consensus_v1'},
                    OUT / 'selector.joblib')
        print('Stop locked', threshold, flush=True)
        (OUT / 'train_stop.json').write_text(json.dumps({'baseline': baseline_stop, 'grid': trials,
                                                       'locked': locked}, indent=2), encoding='utf-8')
        # Validation labels are read only after the model and stop threshold are saved.
        validation = rescue.prepare_validation(load(cache / 'validation.jsonl'))
        frozen = {r['image']: r for r in load(inference.OUT / 'hybrid_progress.jsonl')}
        for row in validation:
            det = frozen[row['image']]['full640']
            row['base'] = {**det, 'kp_conf': det['kp']} if det else None
        replay = prepare(validation, 'val')
        score(replay, model)
        replay_metrics, replay_details = evaluate(replay, threshold)
        targets = prepare(collect_tiles(), 'val')
        score(targets, model)
        target_metrics, target_details = evaluate(targets, threshold)
        baseline, _ = evaluate(replay, None)
        target_by_name = {r['image']: r for r in targets}
        # Target-only rollup explicitly leaves controls at their original predictions.
        merged = [target_by_name.get(r['image'], {**r, 'options': [], 'matrix': [], 'scores': []})
                  for r in replay]
        rollup, details = evaluate(merged, threshold)
    replay_accepted = (replay_metrics['over100'] < baseline['over100']
                       and replay_metrics['pck25'] >= baseline['pck25']
                       and replay_metrics['pck50'] >= baseline['pck50']
                       and replay_metrics['background_fp'] <= baseline['background_fp'])
    result = {'objective': OBJECTIVE, 'validation_768_acceptance': replay_accepted,
              'target960_fixed': target_metrics['over100'] < 25,
              'production_ready': False,
              'protocol': 'Context and tile-consensus pair ranker trained on grouped OOF 768 px views. '
                         'Geometric gate: box span <20% image long side or within 8 px of image edge. '
                         'Threshold selected on train-stop before validation. '
                         '768 px replay evaluates all validation controls. 960 px target rollup is '
                         'diagnostic only: 25 target images were previously selected by GT error.',
              'training_images': len(train), 'training_pairs': pairs, 'locked': locked,
              'baseline': baseline, 'validation_768_replay': replay_metrics,
              'target25_960': target_metrics, 'target_only_full_validation_rollup': rollup,
              'target_changed': [r for r in target_details if r['changed']],
              'limits': ['OOF four-tile 768 to nine-tile 960 distribution shift.',
                         '960 px candidate collection only covers 25 preselected failures.',
                         'Full validation deployment at 960 px remains unmeasured.',
                         'Perceptual scene grouping is a proxy. Validation previously explored.']}
    (OUT / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    for name, rows in [('per_image.csv', details), ('replay768.csv', replay_details)]:
        with (OUT / name).open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()

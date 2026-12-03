"""Train a candidate selector on grouped OOF, lock on train-stop, replay V4 validation."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from itertools import product

import cv2
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

import benchmark_v4_large_error_rescue as rescue
import benchmark_v4_resolution_tile as infer
from fix_v4_ungated_pair_ranker import candidate_features, load

ROOT = infer.ROOT
OUT = ROOT / 'output/v4_tail49_blind'


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def quality(c):
    return math.sqrt(max(0., c['conf'] * c['kp_conf']))


def normalized(c):
    return {'box': c['box'], 'point': c['point'], 'conf': c['conf'],
            'kp_conf': c.get('kp_conf', c.get('kp', 0.)), 'source': c['source'],
            'near_tile_edge': c.get('near_tile_edge', False)}


def spatial_pool(candidates):
    """Keep a high-quality point and a distinct tile-edge point per region."""
    clusters = []
    for c in sorted(candidates, key=quality, reverse=True):
        match = next((group for group in clusters if rescue.iou(c['box'], group[0]['box']) >= .40
                      and math.dist(c['point'], group[0]['point']) < max(12., .15 * rescue.diag(group[0]['box']))), None)
        if match is None:
            clusters.append([c])
        else:
            match.append(c)
    representatives = [group[0] for group in clusters[:24]]
    edges = [next((c for c in group[1:] if c.get('near_tile_edge')
                   and math.dist(c['point'], group[0]['point']) >= 4), None) for group in clusters[:24]]
    return representatives + [c for c in edges if c is not None][:8]


def support(c, observations):
    radius = max(12., .20 * rescue.diag(c['box']))
    sources = {x['source'] for x in observations if rescue.iou(c['box'], x['box']) >= .30
               and math.dist(c['point'], x['point']) <= radius}
    return len(sources), any(s.startswith('context') for s in sources)


def make_features(image, base, candidates, pool_builder=None):
    h, w = image.shape[:2]
    base = normalized(base)
    observations = [normalized(c) for c in candidates if infer.valid_point(c, image)
                    and rescue.area(c['box']) > 0 and c['conf'] >= .05]
    selected = (pool_builder(base, observations) if pool_builder else
                spatial_pool([c for c in observations if math.dist(base['point'], c['point']) >= 3]))
    if not selected:
        return [], [], []
    options = [base, *selected]
    features, evidence = [], []
    for c in options:
        source_count, context = support(c, observations)
        # Same visual features for train and validation. Use fractions across tile layouts.
        x = np.delete(candidate_features(image, c, observations), 8)
        features.append(np.r_[x, min(source_count, 4) / 4., c['kp_conf'] - c['conf']])
        evidence.append((c['conf'], source_count, context, c['source'].startswith('context')))
    first = features[0]
    pairs = [np.r_[first, x, x-first, rescue.iou(base['box'], c['box']),
                  math.dist(base['point'], c['point']) / max(8., rescue.diag(base['box'])),
                  math.dist(base['point'], c['point']) / math.hypot(w, h)]
             for c, x in zip(options[1:], features[1:], strict=True)]
    return options, np.asarray(features, dtype=np.float32), (np.asarray(pairs, dtype=np.float32), evidence[1:])


def extra_views(image, candidates):
    grid = infer.tiles(image)
    for c in candidates:
        source = c['source']
        if not source.startswith('tile'):
            yield c
            continue
        index = int(source.removeprefix('tile'))
        edge = c.get('near_tile_edge', False)
        if index < len(grid) and 'near_tile_edge' not in c:
            crop, x, y = grid[index]
            h, w = crop.shape[:2]
            x0, y0, x1, y1 = c['box']
            edge = min(x0-x, y0-y, x+w-x1, y+h-y1) <= .06 * min(w, h)
        yield {**c, 'source': f'tile960_{index}', 'near_tile_edge': edge}


def prepare(records, split, supplemental=None, pool_builder=None):
    supplemental = supplemental or {}
    prepared = []
    for index, row in enumerate(records, 1):
        base = row['base']
        options, features, pair_data = [], [], []
        if base is not None and base['point'] is not None:
            image = cv2.imread(str(infer.DATA / split / 'images' / row['image']))
            if image is None:
                raise FileNotFoundError(row['image'])
            candidates = row['candidates']
            if row['image'] in supplemental:
                candidates = candidates + list(extra_views(image, supplemental[row['image']]))
            options, features, pair_data = make_features(image, base, candidates, pool_builder)
        prepared.append((row, options, features, pair_data))
        if index % 250 == 0:
            print(f'{split} features {index}/{len(records)}', flush=True)
    return prepared


def cost(error):
    return min(error, 400.) + 100. * (error > 100.)


def fit(prepared):
    risks_x, risks_y, risks_w, pairs_x, pairs_y, pairs_w = [], [], [], [], [], []
    for row, options, features, pair_data in prepared:
        if row['gt_px'] is None or not options:
            continue
        errors = [rescue.error(row, c) for c in options]
        target = [cost(e) for e in errors]
        weight = rescue.LABEL_WEIGHTS.get(row.get('base_source'), .7)
        risks_x.extend(features)
        risks_y.extend(target)
        risks_w.extend([weight / len(options)] * len(options))
        pairs_x.extend(pair_data[0])
        pairs_y.extend(target[0]-value for value in target[1:])
        pairs_w.extend((2. if errors[0] <= 100 < error else 1.) * weight / (len(options)-1)
                       for error in errors[1:])
    params = dict(max_iter=150, max_leaf_nodes=15, min_samples_leaf=25, learning_rate=.05,
                  l2_regularization=5., early_stopping=False, random_state=20261119)
    return (HistGradientBoostingRegressor(**params).fit(risks_x, risks_y, sample_weight=risks_w),
            HistGradientBoostingRegressor(**params).fit(pairs_x, pairs_y, sample_weight=pairs_w))


def predict(prepared, models):
    risk, gain = models
    scored = []
    for row, options, features, data in prepared:
        rankings = []
        if options:
            costs = risk.predict(features).clip(0.)
            for index, (benefit, evidence) in enumerate(zip(gain.predict(data[0]), data[1], strict=True), 1):
                relative = (costs[0] - costs[index]) / max(1., costs[0])
                rankings.append((index, float(relative), float(benefit), float(costs[index]), evidence))
        scored.append((row, options, rankings))
    return scored


def select_candidate(base, options, rankings, policy):
    """Return one prediction using only candidates, model scores and locked thresholds."""
    if policy is None:
        return base
    local, remote, min_gain, min_conf, override, *guard = policy
    qualified = []
    for index, relative, gain, risk, (conf, supporters, context, from_context) in rankings:
        candidate = options[index]
        if conf < min_conf or (from_context and supporters < 2):
            continue
        overlap = rescue.iou(base['box'], candidate['box'])
        if guard and overlap < .35 and candidate['source'] == 'full' and supporters < guard[0]:
            continue
        threshold = local if overlap >= .35 else remote
        lower_risk = relative > 0. and relative >= threshold
        corroborated = context or supporters >= 2
        high_priority = override and corroborated and conf >= .85 and risk < 30. and relative > 0.
        if gain >= min_gain and (lower_risk or high_priority):
            qualified.append((gain, -risk, -index))
    if not qualified:
        return base
    _, _, reverse_index = max(qualified)
    return options[-reverse_index]


def evaluate(scored, policy):
    rows = []
    for row, options, rankings in scored:
        base = row['base']
        selected = select_candidate(base, options, rankings, policy)
        before, after = rescue.error(row, base), rescue.error(row, selected)
        oracle = min((rescue.error(row, c) for c in [base, *options] if c is not None), default=None) if row['gt_px'] else None
        rows.append({'image': row['image'], 'gt': row['gt_px'], 'full640': base, 'selected': selected,
                     'base_error_px': before, 'selected_error_px': after, 'oracle_error_px': oracle,
                     'changed': selected is not base, 'options': len(options),
                     'selected_source': selected['source'] if selected else None})
    return rows


def metrics(rows):
    values = [r['selected_error_px'] for r in rows if r['selected_error_px'] is not None]
    stats = infer.metrics(rows, 'selected')
    stats['median_px'] = statistics.median(values) if values else None
    return stats


def summary(rows):
    return {'selector': metrics(rows), 'oracle_coverage': {f'within_{t}': sum(
        r['oracle_error_px'] is not None and r['oracle_error_px'] <= t for r in rows) for t in (25, 50, 100)},
        'rescued_cases': [r['image'] for r in rows if r['base_error_px'] is not None
                          and r['base_error_px'] > 100 >= r['selected_error_px']],
        'new_large_errors': [r['image'] for r in rows if r['base_error_px'] is not None
                             and r['base_error_px'] <= 100 < r['selected_error_px']]}


def revised_label_scores(rows):
    """Re-score fixed predictions against visible points in the current label files."""
    dataset = ROOT / 'datasets/home-fire-dataset/val'
    details = []
    for r in rows:
        name = r['image']
        image_path = infer.DATA / 'val/images' / name
        if image_path.read_bytes() != (dataset / 'images' / name).read_bytes():
            raise ValueError(f'Revised label file is in a different image frame: {name}')
        h, w = cv2.imread(str(image_path)).shape[:2]
        label = dataset / 'labels' / image_path.with_suffix('.txt').name
        points = set()
        for line in label.read_text(encoding='utf-8').splitlines():
            values = line.split()
            if len(values) >= 8 and float(values[7]) > 0:
                x, y = map(float, values[5:7])
                if 0 <= x <= 1 and 0 <= y <= 1:
                    points.add((x*w, y*h))
        if not points:
            raise ValueError(f'No visible points in {label}')
        base = r['full640']['point']
        chosen = r['selected']['point']
        details.append({'image': name, 'annotation_count': len(points),
                        'base_error_px': min(math.dist(base, p) for p in points),
                        'selected_error_px': min(math.dist(chosen, p) for p in points)})
    return details


def revised_label_summary(details):
    def stats(field):
        values = [r[field] for r in details]
        return {'mean_px': statistics.mean(values), 'median_px': statistics.median(values),
                'pck25': sum(e <= 25 for e in values), 'pck50': sum(e <= 50 for e in values),
                'over100': sum(e > 100 for e in values)}

    return {'images': len(details), 'multi_point_images': sum(r['annotation_count'] > 1 for r in details),
            'baseline': stats('base_error_px'), 'selected': stats('selected_error_px')}


def lock(scored):
    baseline = metrics(evaluate(scored, None))
    eligible = []
    for policy in product((.00, .20, .40), (.20, .45, .65), (0., 10., 25., 45., 70.), (.25, .50), (False, True)):
        m = metrics(evaluate(scored, policy))
        if (m['over100'] < baseline['over100'] and m['mean_px'] < baseline['mean_px']
                and m['pck25'] >= baseline['pck25'] and m['pck50'] >= baseline['pck50']):
            eligible.append((policy, m))
    best = min(eligible, key=lambda item: (item[1]['over100'], item[1]['new100'],
                                          item[1]['mean_px']), default=(None, baseline))
    return {'policy_fields': ['relative_local', 'relative_remote', 'pair_gain', 'confidence', 'override'],
            'policy': best[0], 'metrics': best[1], 'baseline': baseline, 'eligible': len(eligible)}


def lock_guard(scored, original):
    fields = original['policy_fields'] + ['remote_full_min_views']
    baseline = original['baseline']
    choices = []
    if original['policy'] is not None:
        for support in (2, 3, 4):
            policy = (*original['policy'], support)
            m = metrics(evaluate(scored, policy))
            if (m['over100'] < baseline['over100'] and m['mean_px'] < baseline['mean_px']
                    and m['pck25'] >= baseline['pck25'] and m['pck50'] >= baseline['pck50']):
                choices.append((policy, m))
    best = min(choices, key=lambda item: (item[1]['new100'], item[1]['over100'],
                                         item[1]['mean_px']), default=(None, baseline))
    return {'policy_fields': fields, 'policy': best[0], 'metrics': best[1], 'baseline': baseline,
            'eligible': len(choices)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--supplemental', action='store_true', help='Replay extra views on the 49 diagnostic targets.')
    parser.add_argument('--guarded', action='store_true', help='Also require multi-view support for distant full-frame replacements.')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    destination = OUT / 'guarded' if args.guarded else OUT
    destination.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    checkpoint = OUT / 'selector.joblib'
    with threadpool_limits(limits=2):
        if checkpoint.exists():
            state = joblib.load(checkpoint)
        else:
            fit_rows = rescue.prepare_fit([r for i in range(3) for r in load(rescue.CACHE / f'oof_fold{i}.jsonl')])
            stop_rows = rescue.prepare_fit(load(rescue.CACHE / 'train_stop.jsonl'))
            if {r['image'] for r in fit_rows} & {r['image'] for r in stop_rows}:
                raise ValueError('OOF fit and train-stop overlap')
            models = fit(prepare(fit_rows, 'train'))
            locked = lock(predict(prepare(stop_rows, 'train'), models))
            state = {'models': models, 'locked': locked}
            joblib.dump(state, checkpoint)
        if args.guarded:
            stop_rows = rescue.prepare_fit(load(rescue.CACHE / 'train_stop.jsonl'))
            locked = lock_guard(predict(prepare(stop_rows, 'train'), state['models']), state['locked'])
            state = {**state, 'locked': locked}
            joblib.dump(state, destination / 'selector.joblib')
        print('Locked on train-stop:', state['locked']['policy'], flush=True)
        tail = {r['image'] for r in read_csv(ROOT / 'output/v4_large_error_rescue/tail49.csv')}
        ungated = {r['image'] for r in read_csv(ROOT / 'output/v4_ungated_tail_tile_audit/ungated_cases.csv')}
        if len(tail) != 49 or len(ungated) != 25 or not ungated <= tail:
            raise ValueError('The frozen tail49/ungated25 cohorts no longer match')
        validation = load(rescue.CACHE / 'validation.jsonl')
        frozen = {r['image']: r for r in load(infer.OUT / 'hybrid_progress.jsonl')}
        for row in validation:
            ref = frozen[row['image']]
            if row['gt_px'] != ref['gt'] and (row['gt_px'] is None or ref['gt'] is None or math.dist(row['gt_px'], ref['gt']) > .001):
                raise ValueError(f'GT frame mismatch: {row["image"]}')
            row['gt_px'] = ref['gt']
            row['base'] = {**ref['full640'], 'source': 'full640'} if ref['full640'] else None
        policy = state['locked']['policy']
        base_scores = predict(prepare(validation, 'val'), state['models'])
        baseline = evaluate(base_scores, None)
        uniform = evaluate(base_scores, policy)
        active = uniform
        if args.supplemental:
            extra = {r['image']: [*r['tiles'], *r['context']] for r in load(OUT / 'supplemental_views.jsonl')}
            if set(extra) != tail:
                raise ValueError(f'Supplemental coverage is {len(set(extra) & tail)}/{len(tail)}')
            target = [r for r in validation if r['image'] in tail]
            targeted = predict(prepare(target, 'val', extra), state['models'])
            replacement = {r['image']: r for r in evaluate(targeted, policy)}
            active = [replacement.get(r['image'], r) for r in uniform]
    result = {'protocol': 'Grouped OOF fit, train-stop thresholds, frozen single-point GT; supplemental views only on known tail if enabled.',
              'locked': state['locked'], 'baseline': summary(baseline), 'uniform768': summary(uniform),
              'active_replay': summary(active), 'supplemental': args.supplemental,
              'guarded': args.guarded, 'production_ready': False}
    groups = {'tail49': tail, 'ungated25': ungated, 'other24': tail-ungated,
              'retention6': {f'val_{n}.jpg' for n in (356, 17, 569, 243, 689, 1279)},
              'context8': {f'val_{n}.jpg' for n in (91, 1181, 1094, 337, 442, 328, 1112, 276)},
              'unchanged7': {f'val_{n}.jpg' for n in (500, 194, 1286, 894, 159, 939, 381)},
              'multi_fire_review': {f'val_{n}.jpg' for n in (266, 96, 1122, 1133, 357, 786, 239, 1254,
                                                           569, 872, 727, 171, 1112, 276, 1094, 159, 939, 381, 17)}}
    result['groups'] = {key: {'baseline': metrics([r for r in baseline if r['image'] in names]),
                              **summary([r for r in active if r['image'] in names])} for key, names in groups.items()}
    revised = revised_label_scores([r for r in active if r['image'] in tail])
    result['current_txt_nearest_point_diagnostic'] = revised_label_summary(revised)
    (destination / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    uniform_by_name = {r['image']: r for r in uniform}
    detail = [{**{k: v for k, v in r.items() if k not in ('gt', 'full640', 'selected')},
               'uniform_error_px': uniform_by_name[r['image']]['selected_error_px'],
               'gt': r['gt'], 'base_point': r['full640']['point'] if r['full640'] else None,
               'selected_point': r['selected']['point'] if r['selected'] else None} for r in active]
    write_csv(destination / 'per_image.csv', detail)
    write_csv(destination / 'tail49.csv', [r for r in detail if r['image'] in tail])
    write_csv(destination / 'tail49_current_labels.csv', revised)
    print(json.dumps({k: result[k] for k in ('locked', 'uniform768', 'active_replay')}, indent=2), flush=True)


if __name__ == '__main__':
    main()

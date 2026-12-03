"""Benchmark a V4 selector constrained by the flame base corridor and flip agreement."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import asdict, dataclass, replace
from itertools import product

import cv2
import joblib
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

import benchmark_v4_large_error_rescue as rescue
import benchmark_v4_tail49_blind as blind
from collect_v4_tail25_bottom_views import OUT, touches_border
from fix_v4_ungated_pair_ranker import load

ROOT = blind.ROOT
PREVIOUS = ROOT / 'output/v4_tail49_blind'
MONITORED = {'val_1189.jpg', 'val_1268.jpg', 'val_553.jpg'}
RESULTS = OUT / 'elastic'
CONSENSUS_RADIUS = 25.


@dataclass(frozen=True)
class Policy:
    local_risk_gain: float
    remote_risk_gain: float
    min_pair_gain: float
    flip_weight: float
    min_local_views: int
    consensus_reanchor: bool
    min_base_tail_risk: float
    large_local_min_gain: float = 0.
    consensus_mode: int = 0
    local_trust: bool = False
    self_anchor: bool = False
    strict_consensus_priority: bool = False


@dataclass(frozen=True)
class Proposal:
    candidate: dict
    local: bool
    relative_gain: float
    pair_gain: float
    flip_agrees: bool
    supports: int
    consensus_reanchor: bool
    base_tail_risk: float | None
    cluster_views: int
    cluster_families: int
    cluster_triple: bool
    cluster_medoid: bool
    self_anchored: bool


def horizontal_overlap(box, other):
    overlap = max(0., min(box[2], other[2]) - max(box[0], other[0]))
    width = min(box[2]-box[0], other[2]-other[0])
    return overlap / max(1., width)


def anchored(box, other):
    return rescue.iou(box, other) >= .25 or horizontal_overlap(box, other) >= .50


def adaptive_bottom_band(anchor, candidate, image_height, corroborated):
    h = anchor[3]-anchor[1]
    if h <= 0:
        return False
    candidate_bottom = candidate['box'][3]
    lower_context = (anchor[3] >= image_height-8 or
                     (corroborated and rescue.iou(anchor, candidate['box']) >= .25
                      and candidate_bottom > anchor[3]))
    ceiling = anchor[3] - (.65 if h >= 250. else .40)*h
    floor = min(image_height, anchor[3] + (.25 if lower_context else .10)*h)
    return candidate_bottom >= ceiling and ceiling <= candidate['point'][1] <= floor


def view_family(source):
    return next((name for name in ('full', 'flip', 'tile', 'context') if source.startswith(name)), source)


def view_key(source):
    family = view_family(source)
    return family if family in ('full', 'flip') else source


def detection_key(candidate):
    return candidate['source'], tuple(candidate['point']), tuple(candidate['box'])


def consensus_clusters(base, observations):
    """Cluster detections in image coordinates and count one vote per view."""
    detections = [base, *observations]
    points = np.asarray([c['point'] for c in detections])
    distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    remaining = set(range(len(detections)))
    keys = [view_key(c['source']) for c in detections]
    clusters = []
    while remaining:
        # Radius neighborhoods avoid chains of adjacent tiles merging distant fires.
        options = []
        for index in sorted(remaining):
            similar = sorted(j for j in remaining if distances[index, j] <= CONSENSUS_RADIUS)
            closest_by_view = {}
            for j in similar:
                d = distances[index, j]
                closest_by_view[keys[j]] = min(d, closest_by_view.get(keys[j], math.inf))
            families = {view_family(k) for k in closest_by_view}
            score = (len(closest_by_view), len(families), -sum(closest_by_view.values()),
                     blind.quality(detections[index]))
            options.append((score, index, similar, families))
        score, index, neighbors, families = max(options, key=lambda option: option[0])
        clusters.append((detections[index], [detections[i] for i in neighbors], score[0], families))
        remaining.difference_update(neighbors)
    return clusters


def consensus_pool(base, observations):
    medoids = [c for c, _, _, _ in consensus_clusters(base, observations)
               if math.dist(base['point'], c['point']) >= 3.]
    ordinary = blind.spatial_pool([c for c in observations if math.dist(base['point'], c['point']) >= 3.])
    unique = {detection_key(c): c for c in medoids + ordinary}
    return list(unique.values())


def view_risk_features(candidate, observations, size):
    width, height = size
    box, point = candidate['box'], candidate['point']
    bw, bh = max(1., box[2]-box[0]), max(1., box[3]-box[1])
    agreements = {other['source'] for other in observations if rescue.iou(box, other['box']) >= .30
                  and math.dist(point, other['point']) <= max(12., .20*rescue.diag(box))}
    sources = {c['source'] for c in observations}
    return [candidate['conf'], candidate['kp_conf'], math.log(bw*bh/(width*height)), math.log(bw/bh),
            point[0]/width, point[1]/height, (point[0]-box[0])/bw, (box[3]-point[1])/bh,
            float(touches_border(box, width, height)), len(agreements)/max(1, len(sources)),
            float('flip' in agreements), float('full' in agreements),
            sum(s.startswith('tile') for s in agreements)/max(1, sum(s.startswith('tile') for s in sources))]


def load_sizes(split):
    return {r['name']: (r['width'], r['height']) for r in json.loads(
        (blind.infer.DATA / f'{split}.json').read_text(encoding='utf-8'))}


def fit_tail_risk(records):
    sizes = load_sizes('train')
    x, y, weight = [], [], []
    for r in records:
        if r['gt_px'] is None or not r['candidates']:
            continue
        candidates = r['candidates']
        source_weight = rescue.LABEL_WEIGHTS.get(r.get('base_source'), .7) / len(candidates)
        for candidate in candidates:
            x.append(view_risk_features(candidate, candidates, sizes[r['image']]))
            y.append(rescue.error(r, candidate) > 100.)
            weight.append(source_weight)
    model = HistGradientBoostingClassifier(max_iter=125, max_leaf_nodes=9, min_samples_leaf=35,
                                           l2_regularization=3., early_stopping=False, random_state=20261119)
    return model.fit(x, y, sample_weight=weight)


def generate_proposals(base, options, rankings, observations, size, base_tail_risk=None,
                       corroborate_remote=False, verify_distant_crop=False):
    """Build a geometry mask using only detections in the original image frame."""
    if not options:
        return [], {'flip_gap_px': None, 'remote_allowed': False, 'bottom_rejected': 0, 'remote_rejected': 0}
    width, height = size
    flips = [c for c in observations if view_family(c['source']) == 'flip' and c['conf'] >= .25]
    flips640 = [c for c in flips if c['source'] == 'flip640']
    flip = max(flips640 or flips, key=lambda c: (rescue.area(c['box']), c['conf']), default=None)
    flip_gap = math.dist(base['point'], flip['point']) if flip else None
    remote_allowed = touches_border(base['box'], width, height) or (flip_gap is not None and flip_gap > 50.)
    out = []
    rejected_bottom, rejected_remote = 0, 0
    clusters = consensus_clusters(blind.normalized(base), observations)
    main_point = clusters[0][0]['point']
    cluster_for = {detection_key(c): cluster for cluster in clusters for c in cluster[1]}
    for index, relative, gain, _, evidence in rankings:
        c = options[index]
        box, ref = c['box'], base['box']
        vertical = max(0., min(box[3], ref[3])-max(box[1], ref[1]))
        local = (rescue.iou(ref, box) >= .25 or
                 (horizontal_overlap(ref, box) >= .50 and vertical >= .25*min(box[3]-box[1], ref[3]-ref[1])))
        flip_agrees = flip is not None and math.dist(c['point'], flip['point']) <= 30.
        supports = evidence[1]
        medoid, members, views, families = cluster_for.get(detection_key(c), (c, [], 1, {view_family(c['source'])}))
        medoid_distance = math.dist(medoid['point'], main_point)
        if (verify_distant_crop and math.dist(base['point'], c['point']) > 150.
                and not ({'context', 'tile'} <= families and bool({'full', 'flip'} & families))):
            rejected_remote += 1
            continue
        tile_support = 'tile' in families
        flip_anchor = flip_agrees and anchored(flip['box'], c['box'])
        reanchor = not local and not flip_anchor
        independent = (not local and c['conf'] >= .70 and views >= 2 and tile_support
                       and (len(families) >= 2 or views >= 3) and rescue.iou(ref, box) < .25)
        self_anchored = reanchor and independent and not remote_allowed
        if not local:
            if corroborate_remote:
                tile_support = any(view_family(other['source']) == 'tile' and rescue.iou(box, other['box']) >= .25
                                   and math.dist(c['point'], other['point']) <= CONSENSUS_RADIUS for other in members)
                # A new source outside the old gate needs a distinct crop or a complete TTA confirmation.
                independently_confirmed = ({'full', 'flip', 'tile'} <= families or
                                           ('context' in families and len(families) >= 3))
                if not remote_allowed and not independently_confirmed:
                    rejected_remote += 1
                    continue
                if (math.dist(base['point'], c['point']) > 150. and view_family(c['source']) == 'full'
                        and not independently_confirmed and not flip_anchor):
                    rejected_remote += 1
                    continue
            if (not (remote_allowed or independent) or not tile_support
                    or (reanchor and max(views, supports) < 2)):
                rejected_remote += 1
                continue
        anchor = base['box'] if local else (c['box'] if reanchor else flip['box'])
        if not adaptive_bottom_band(anchor, c, height, views >= 2):
            rejected_bottom += 1
            continue
        if c['source'].startswith('context') and max(views, supports) < 2:
            continue
        if medoid_distance > 150. and views < 2:
            continue
        out.append(Proposal(c, local, relative, gain, flip_agrees, supports, reanchor, base_tail_risk,
                            views, len(families), {'full', 'flip', 'tile'} <= families,
                            detection_key(c) == detection_key(medoid), self_anchored))
    return out, {'flip_gap_px': flip_gap, 'remote_allowed': remote_allowed,
                 'bottom_rejected': rejected_bottom, 'remote_rejected': rejected_remote}


def select_candidate(base, proposals, policy):
    """Rank masked proposals by predicted gain, box confidence and flip consensus."""
    if policy is None:
        return base
    accepted = []
    for p in proposals:
        c = p.candidate
        if p.consensus_reanchor and not policy.consensus_reanchor:
            continue
        if p.self_anchored and not policy.self_anchor:
            continue
        if policy.consensus_mode == 2 and not p.cluster_medoid:
            continue
        if p.base_tail_risk is not None and p.base_tail_risk < policy.min_base_tail_risk:
            continue
        min_relative = policy.local_risk_gain if p.local else policy.remote_risk_gain
        min_gain = policy.min_pair_gain if p.local else max(0., policy.min_pair_gain)
        move = math.dist(base['point'], c['point'])
        trusted = (policy.local_trust and p.local and c['conf'] >= .85 and
                   (rescue.iou(base['box'], c['box']) >= .40 or move <= 100.))
        if trusted:
            min_relative = 0.
            min_gain = -10.
        if p.local and move > 100. and policy.large_local_min_gain:
            min_gain = max(min_gain, policy.large_local_min_gain)
        min_views = policy.min_local_views if p.local else 2
        min_confidence = .60 if p.local else (.80 if p.consensus_reanchor and not p.self_anchored else .70)
        support_count = p.cluster_views if policy.consensus_mode else p.supports
        if (c['conf'] < min_confidence or support_count < min_views
                or (p.relative_gain <= 0 and not trusted) or p.relative_gain < min_relative or p.pair_gain < min_gain):
            continue
        gain_score = p.pair_gain / (60.+abs(p.pair_gain))
        score = gain_score + p.relative_gain + .10*c['conf'] + policy.flip_weight*p.flip_agrees
        if policy.consensus_mode:
            rank_bonus = .08*min(4, p.cluster_views-1) + .10*max(0, p.cluster_families-1)
            score += rank_bonus + .45*p.cluster_triple
        if policy.consensus_mode == 2 and policy.strict_consensus_priority:
            rank = (p.cluster_triple, p.cluster_views, p.cluster_families, score, -move)
        else:
            rank = (score, -move)
        accepted.append((rank, c))
    return max(accepted, key=lambda item: item[0])[1] if accepted else base


def prepare(records, split, models, supplemental=None, tail_risk=None, corroborate_remote=False,
            verify_distant_crop=False):
    supplemental = supplemental or {}
    sizes = load_sizes(split)
    scored = blind.predict(blind.prepare(records, split, supplemental, consensus_pool), models)
    rows = []
    for record, options, rankings in scored:
        observations = [blind.normalized(c) for c in record['candidates']]
        observations += [blind.normalized({**c, 'source': c['source'].replace('tile', 'tile960_', 1)
                                           if c['source'].startswith('tile') else c['source']})
                         for c in supplemental.get(record['image'], [])]
        size = sizes[record['image']]
        base_tail_risk = None
        if tail_risk is not None and options:
            probabilities = tail_risk.predict_proba(np.asarray([view_risk_features(c, observations, size)
                                                                  for c in options]))[:, 1]
            base_tail_risk = float(probabilities[0])
            rankings = [(i, (probabilities[0]-probabilities[i])/max(.02, probabilities[0]),
                         200.*(probabilities[0]-probabilities[i]) + .20*gain, probabilities[i], evidence)
                        for i, _, gain, _, evidence in rankings]
        proposals, stats = generate_proposals(record['base'], options, rankings, observations, size, base_tail_risk,
                                              corroborate_remote, verify_distant_crop)
        rows.append((record, options, proposals, stats))
    return rows


def predict_points(prepared, policy):
    return [(r, options, proposals, gate, select_candidate(r['base'], proposals, policy))
            for r, options, proposals, gate in prepared]


def measure(predictions, labels=None, diagnostics=False):
    details = []
    for r, options, proposals, gate, selected in predictions:
        if labels is not None:
            r = {**r, 'gt_px': labels[r['image']]}
        base = r['base']
        before = rescue.error(r, base)
        after = rescue.error(r, selected)
        row = {'image': r['image'], 'gt': r['gt_px'], 'full640': base, 'selected': selected,
               'base_error_px': before, 'selected_error_px': after}
        if diagnostics:
            row.update(gate)
            row['pool_size'] = len(options)
            row['pool_after_filter'] = len(proposals)
            row['candidate_oracle_error_px'] = min((rescue.error(r, c) for c in options[1:]), default=None) if r['gt_px'] else None
            row['filtered_oracle_error_px'] = min((rescue.error(r, p.candidate) for p in proposals), default=None) if r['gt_px'] else None
            choice = next((p for p in proposals if p.candidate is selected), None)
            row['selected_cluster_views'] = choice.cluster_views if choice else None
            row['selected_cluster_medoid'] = choice.cluster_medoid if choice else None
            row['selected_self_anchored'] = choice.self_anchored if choice else None
        details.append(row)
    return details


def evaluate(prepared, policy):
    return measure(predict_points(prepared, policy))


def tune(prepared, has_tail_risk=False, all_methods=False, strict_consensus_priority=False):
    baseline = blind.metrics(evaluate(prepared, None))
    trials = []
    risk_thresholds = (.15, .30, .45, .60) if has_tail_risk else (0.,)
    variants = ((2, True, True),) if all_methods else tuple(product((0, 1, 2), (False, True), (False, True)))
    for params in product((0., .15, .35), (.05, .25), (0., 15., 35.), (.15,), (1, 2), (True,), risk_thresholds):
        for mode, trust, self_anchor in variants:
            policy = Policy(*params, consensus_mode=mode, local_trust=trust, self_anchor=self_anchor,
                            strict_consensus_priority=strict_consensus_priority)
            m = blind.metrics(evaluate(prepared, policy))
            trials.append((policy, m))
    safe = [(p, m) for p, m in trials if (m['new100'] == 0 and m['over100'] < baseline['over100']
            and m['mean_px'] < baseline['mean_px'] and m['pck25'] >= baseline['pck25']
            and m['pck50'] >= baseline['pck50'])]
    locked, metrics = min(safe, key=lambda pair: (pair[1]['over100'], pair[1]['mean_px']), default=(None, baseline))
    regression_free = [(p, m) for p, m in trials if m['new100'] == 0]
    first = lambda choices: min(choices, key=lambda pair: (pair[1]['over100'], pair[1]['mean_px']), default=(None, baseline))
    best_any, best_any_metrics = first(trials)
    best_safe, best_safe_metrics = first(regression_free)
    return locked, {'policy': asdict(locked) if locked else None, 'baseline': baseline,
                    'selected': metrics, 'accepted_policies': len(safe), 'trials': len(trials),
                    'without_constraints': {'policy': asdict(best_any), 'metrics': best_any_metrics},
                    'zero_new_only': {'policy': asdict(best_safe) if best_safe else None, 'metrics': best_safe_metrics,
                                      'eligible': len(regression_free)}}


def lock_jump_guard(prepared, policy, locked):
    if policy is None:
        return policy, locked
    baseline = locked['baseline']
    candidates = []
    for gain in (25., 35., 50., 70., 100.):
        guard = replace(policy, large_local_min_gain=gain)
        m = blind.metrics(evaluate(prepared, guard))
        if (m['new100'] == 0 and m['over100'] < baseline['over100'] and m['mean_px'] < baseline['mean_px']
                and m['pck25'] >= baseline['pck25'] and m['pck50'] >= baseline['pck50']):
            candidates.append((guard, m))
    guarded, metrics = min(candidates, key=lambda item: (item[1]['over100'], item[1]['mean_px'],
                                                       -item[0].large_local_min_gain), default=(None, baseline))
    return guarded, {**locked, 'unguarded_policy': locked['policy'], 'unguarded_metrics': locked['selected'],
                     'jump_guard_candidates': len(candidates), 'policy': asdict(guarded) if guarded else None,
                     'selected': metrics}


def validation_records():
    frozen = {r['image']: r for r in load(blind.infer.OUT / 'hybrid_progress.jsonl')}
    results = load(rescue.CACHE / 'validation.jsonl')
    if {r['image'] for r in results} != set(frozen):
        raise ValueError('Validation cache does not match the frozen image set')
    return [{'image': r['image'], 'candidates': [blind.normalized(c) for c in r['candidates']],
             'base': {**frozen[r['image']]['full640'], 'source': 'full640'} if frozen[r['image']]['full640'] else None}
            for r in results]


def validation_labels():
    frozen = {r['image']: r['gt'] for r in load(blind.infer.OUT / 'hybrid_progress.jsonl')}
    for r in load(rescue.CACHE / 'validation.jsonl'):
        gt, ref = r['gt_px'], frozen[r['image']]
        if gt != ref and (gt is None or ref is None or math.dist(gt, ref) > .001):
            raise ValueError(f'GT frame mismatch: {r["image"]}')
    return frozen


def report(rows):
    return {'metrics': blind.metrics(rows), 'rescued': [r['image'] for r in rows if r['base_error_px'] is not None
            and r['base_error_px'] > 100 >= r['selected_error_px']],
            'regressions': [r['image'] for r in rows if r['base_error_px'] is not None
                            and r['base_error_px'] <= 100 < r['selected_error_px']],
            'monitor': {r['image']: [r['base_error_px'], r['selected_error_px']] for r in rows if r['image'] in MONITORED}}


def match_instances(predictions, instances, image_diagonal):
    """Match compatible boxes one-to-one, then minimize contact-point distance."""
    if not predictions or not instances:
        return []
    count = len(predictions)
    unmatched = (count+1)*image_diagonal
    cost = np.full((count, len(instances)+count), unmatched*2.)
    cost[:, len(instances):] = unmatched
    for i, prediction in enumerate(predictions):
        for j, instance in enumerate(instances):
            if rescue.iou(prediction['box'], instance['box']) >= .25:
                cost[i, j] = math.dist(prediction['point'], instance['point'])
    rows, cols = linear_sum_assignment(cost)
    return [(int(i), int(j), float(cost[i, j])) for i, j in zip(rows, cols, strict=True)
            if j < len(instances) and cost[i, j] < unmatched]


def instance_report(rows, targets):
    dataset = ROOT / 'datasets/home-fire-dataset/val'
    sizes = load_sizes('val')
    detail = []
    for row in rows:
        name = row['image']
        image_path = dataset / 'images' / name
        if image_path.read_bytes() != (blind.infer.DATA / 'val/images' / name).read_bytes():
            raise ValueError(f'Instance labels use a different image frame: {name}')
        width, height = sizes[name]
        instances = []
        for line in (dataset / 'labels' / image_path.with_suffix('.txt').name).read_text(encoding='utf-8').splitlines():
            columns = line.split()
            if len(columns) < 8:
                continue
            cx, cy, bw, bh, x, y, visible = map(float, columns[1:8])
            if visible <= 0 or not (0 <= x <= 1 and 0 <= y <= 1) or min(bw, bh) <= 0:
                continue
            instances.append({'box': [(cx-bw/2)*width, (cy-bh/2)*height,
                                      (cx+bw/2)*width, (cy+bh/2)*height], 'point': (x*width, y*height)})
        counts = {'image': name, 'instances': len(instances),
                  'distinct_points': len({p['point'] for p in instances})}
        for field in ('full640', 'selected'):
            predictions = [row[field]] if row[field] else []
            assignment = match_instances(predictions, instances, math.hypot(width, height))
            counts[f'{field}_matched_error_px'] = assignment[0][2] if assignment else None
            counts[f'{field}_matched_label'] = assignment[0][1]+1 if assignment else None
        detail.append(counts)

    def metrics(group, field):
        errors = [r[f'{field}_matched_error_px'] for r in group if r[f'{field}_matched_error_px'] is not None]
        total = sum(r['instances'] for r in group)
        return {'images': len(group), 'instances': total, 'matched': len(errors), 'unmatched_gt': total-len(errors),
                'unmatched_predictions': len(group)-len(errors), 'mean_matched_px': statistics.mean(errors) if errors else None,
                'median_matched_px': statistics.median(errors) if errors else None, 'pck25': sum(e <= 25 for e in errors),
                'pck50': sum(e <= 50 for e in errors), 'matched_over100': sum(e > 100 for e in errors)}

    cohorts = {'tail25': [r for r in detail if r['image'] in targets], 'tail49': detail}
    return {k: {f: metrics(group, f) for f in ('full640', 'selected')} for k, group in cohorts.items()}, detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bottom-crops', action='store_true', help='Include measured 960 px bottom crops on the fixed cohort.')
    parser.add_argument('--tail-risk', action='store_true', help='Use a dedicated OOF classifier for probability of error over 100 px.')
    parser.add_argument('--local-jump-guard', action='store_true', help='Require stronger evidence for local moves over 100 px.')
    parser.add_argument('--all-methods', action='store_true', help='Require medoids, Local Trust and independent self-anchoring.')
    parser.add_argument('--corroborate-remote', action='store_true', help='Require stronger evidence for distant source changes.')
    parser.add_argument('--verify-distant-crop', action='store_true', help='Require a matching context crop before moving over 150 px.')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    destination = RESULTS
    if args.corroborate_remote:
        destination /= 'corroborated'
    if args.all_methods:
        destination /= 'all_methods'
    if args.verify_distant_crop:
        destination /= 'crop_guard'
    destination.mkdir(parents=True, exist_ok=True)
    tail = {r['image'] for r in blind.read_csv(PREVIOUS / 'tail49.csv')}
    targets = {r['image'] for r in blind.read_csv(ROOT / 'output/v4_ungated_tail_tile_audit/ungated_cases.csv')}
    if len(tail) != 49 or len(targets) != 25 or not targets <= tail:
        raise ValueError('Expected 25 targets within the 49-image frozen cohort')
    extra = {r['image']: r['tiles'] + r['context'] for r in load(PREVIOUS / 'supplemental_views.jsonl') if r['image'] in tail}
    if set(extra) != tail:
        raise ValueError('Incomplete supplemental candidate pool for tail49')
    flip_path = ROOT / 'output/v4_ungated_tail_tile_audit/ungated_progress.jsonl'
    for row in load(flip_path):
        if row['image'] in targets and row.get('flip') and row['flip'].get('point'):
            extra[row['image']].append({**row['flip'], 'source': 'flip640'})
    if args.bottom_crops:
        bottom = {r['image']: r['candidates'] for r in load(OUT / 'bottom_views.jsonl')}
        if set(bottom) != targets:
            raise ValueError('Bottom crop collection is incomplete')
        extra = {name: candidates + bottom.get(name, []) for name, candidates in extra.items()}
    models = joblib.load(PREVIOUS / 'selector.joblib')['models']
    with threadpool_limits(limits=2):
        stop = rescue.prepare_fit(load(rescue.CACHE / 'train_stop.jsonl'))
        tail_risk = None
        if args.tail_risk:
            fit = [r for i in range(3) for r in load(rescue.CACHE / f'oof_fold{i}.jsonl')]
            if {r['image'] for r in fit} & {r['image'] for r in stop}:
                raise ValueError('OOF fit and train-stop overlap')
            tail_risk = fit_tail_risk(fit)
            print('Trained OOF tail risk classifier', flush=True)
        prepared_stop = prepare(stop, 'train', models, tail_risk=tail_risk, corroborate_remote=args.corroborate_remote,
                                verify_distant_crop=args.verify_distant_crop)
        policy, locked = tune(prepared_stop, has_tail_risk=args.tail_risk, all_methods=args.all_methods,
                              strict_consensus_priority=args.verify_distant_crop)
        if args.local_jump_guard:
            policy, locked = lock_jump_guard(prepared_stop, policy, locked)
        (destination / 'train_stop.json').write_text(json.dumps(locked, indent=2, allow_nan=False), encoding='utf-8')
        print('Locked train-stop policy:', policy, flush=True)
        validation = validation_records()
        uniform_prepared = prepare(validation, 'val', models, tail_risk=tail_risk,
                                   corroborate_remote=args.corroborate_remote, verify_distant_crop=args.verify_distant_crop)
        expanded_prepared = prepare([r for r in validation if r['image'] in tail], 'val', models, extra, tail_risk,
                                    args.corroborate_remote, args.verify_distant_crop)
        predictions = [predict_points(uniform_prepared, None), predict_points(uniform_prepared, policy),
                       predict_points(expanded_prepared, policy)]
    labels = validation_labels()
    baseline = measure(predictions[0], labels)
    uniform = measure(predictions[1], labels)
    expanded = measure(predictions[2], labels, diagnostics=True)
    targeted = [r for r in expanded if r['image'] in targets]
    replacement = {r['image']: r for r in expanded}
    mixed25 = [replacement.get(r['image'], r) if r['image'] in targets else r for r in uniform]
    mixed = [replacement.get(r['image'], r) for r in uniform]
    instance_metrics, instance_details = instance_report(expanded, targets)
    current = blind.revised_label_scores(targeted)
    current_by_name = {r['image']: r for r in current}
    uniform_by_name = {r['image']: r for r in uniform}
    result = {'train_stop': locked, 'baseline': report(baseline), 'uniform768': report(uniform),
              'targeted_mixed_diagnostic': report(mixed25), 'tail49_mixed_diagnostic': report(mixed),
              'targets': report(targeted), 'tail49': report(expanded),
              'targets_uniform768': report([r for r in uniform if r['image'] in targets]),
              'target_current_txt': blind.revised_label_summary(current),
              'box_matched_instances': instance_metrics,
              'pool_oracle': {k: sum(r[k] is not None and r[k] <= 100 for r in targeted) for k in
                              ('candidate_oracle_error_px', 'filtered_oracle_error_px')},
              'target_bottom_crops': args.bottom_crops, 'tail_risk_model': args.tail_risk,
              'local_jump_guard': args.local_jump_guard,
              'all_methods': args.all_methods, 'corroborate_remote': args.corroborate_remote,
              'verify_distant_crop': args.verify_distant_crop,
              'meeting_release_limits_uniform': result_limits(uniform, targets),
              'meeting_diagnostic_limits_tail25': result_limits(mixed25, targets),
              'meeting_diagnostic_limits_tail49': result_limits(mixed, targets),
              'protocol': 'Frozen single-point GT, nearest visible TXT and box-matched instance evaluation. Supplemental pools use known error cohorts.'}
    detail = [{**{k: v for k, v in r.items() if k not in ('gt', 'full640', 'selected')},
               'uniform768_error_px': uniform_by_name[r['image']]['selected_error_px'],
               'current_gt_points': current_by_name[r['image']]['annotation_count'],
               'current_gt_base_error_px': current_by_name[r['image']]['base_error_px'],
               'current_gt_selected_error_px': current_by_name[r['image']]['selected_error_px'],
               'selected_source': r['selected']['source'], 'base_point': r['full640']['point'],
               'selected_point': r['selected']['point']} for r in targeted]
    blind.write_csv(destination / 'tail25_results.csv', detail)
    blind.write_csv(destination / 'tail49_results.csv', [
        {**{k: v for k, v in r.items() if k not in ('gt', 'full640', 'selected')},
         'selected_source': r['selected']['source'], 'selected_point': r['selected']['point']} for r in expanded])
    blind.write_csv(destination / 'instance_results.csv', instance_details)
    mixed25_lookup = {r['image']: r['selected_error_px'] for r in mixed25}
    blind.write_csv(destination / 'validation_results.csv', [
        {'image': r['image'], 'base_error_px': r['base_error_px'],
         'uniform_error_px': uniform_by_name[r['image']]['selected_error_px'],
         'mixed25_error_px': mixed25_lookup[r['image']], 'mixed_error_px': r['selected_error_px'],
         'source': r['selected']['source'] if r['selected'] else None} for r in mixed])
    (destination / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('uniform768', 'targets', 'tail49', 'pool_oracle')}, indent=2), flush=True)


def result_limits(rows, targets):
    metrics = blind.metrics(rows)
    targeted = blind.metrics([r for r in rows if r['image'] in targets])
    return metrics['new100'] == 0 and metrics['over100'] <= 35 and targeted['rescued100'] >= 10


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    main()

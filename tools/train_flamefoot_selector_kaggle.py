"""Train a small candidate-error selector on Kaggle GPU; validate before Gold-200."""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingRegressor


ROOT = Path('/kaggle/working')
INPUT = Path('/kaggle/input')
OUT = ROOT / 'flamefoot_selector_output'
OUT.mkdir(parents=True, exist_ok=True)
ASSET = next(p for p in INPUT.glob('**/v4_best.pt')) .parent
DATA = next(p.parent.parent for p in INPUT.glob('**/train/images') if p.is_dir())
TOOLS = ASSET
sys.path.insert(0, str(TOOLS))

import benchmark_v4_inference as inf
inf.ROOT = ROOT
inf.DATA = DATA
inf.GOLD = ASSET / 'gold_200_clean.json'
inf.WEIGHTS = ASSET / 'v4_best.pt'
inf.BATCH = 16
inf.predict = lambda model, images: model.predict(
    images, imgsz=768, conf=.15, iou=.7, batch=16, rect=False, device=0, verbose=False)

import benchmark_v4_consensus as consensus
import benchmark_v4_rtmpose as rtm
rtm.DATA = DATA
rtm.ROOT = ROOT
rtm.WEIGHTS = ASSET / 'v4_best.pt'
rtm.SOURCE = ASSET / 'rtmpose-t-coco.pth'

import benchmark_v4_probpose as pp
pp.DATA = DATA
pp.ROOT = ROOT
pp.GOLD = ASSET / 'gold_200_clean.json'
pp.CACHED = ASSET / 'retained_candidates.json'
pp.ABLATION = ASSET / 'v4_inference_ablation.json'
pp.BOX_CACHE = ASSET / 'train_v4_boxes.json'

DEVICE = torch.device('cuda')
MIN_IOU = .30
CANDIDATE_NAMES = ('v4', 'crop', 'flip', 'probpose')


def positive_rows(rows):
    return [r for r in rows if r.get('gt_px') is not None and r.get('selected') is not None]


def metrics(rows, selected_points, denominator=None):
    gt = np.asarray([r['gt_px'] for r in rows], dtype=np.float64)
    errors = np.linalg.norm(np.asarray(selected_points, dtype=np.float64)-gt, axis=1)
    return {'n': len(errors), 'denominator': denominator or len(rows), 'mae_px': float(errors.mean()),
            'p90_px': float(np.quantile(errors, .9)), 'within25': int((errors <= 25).sum()),
            'within50': int((errors <= 50).sum())}


def load_sources():
    ablation = json.loads((ASSET/'v4_inference_ablation.json').read_text(encoding='utf-8'))
    uncertainty = json.loads((ASSET/'retained_candidates.json').read_text(encoding='utf-8'))
    prob_report = json.loads((ASSET/'probpose_benchmark.json').read_text(encoding='utf-8'))
    train = []
    seen = set()
    for split in ('fit', 'stop'):
        for d in uncertainty[split]:
            if d['det'] is None or d['image'] in seen:
                continue
            seen.add(d['image'])
            det = {**d['det'], 'source': d['det'].get('source', 'full')}
            train.append({'image': d['image'], 'gt_px': d['gt'], 'selected': det,
                          'small': d['gt_area'] < .01})
    val_all = ablation['validation']['results']['area']['per_image']
    gold_all = ablation['gold_ranking_repeat']['results']['confidence+tile']['per_image']
    val = positive_rows(val_all)
    gold = positive_rows(gold_all)
    assert len(train) >= 300, f'expected >=300 train V4 boxes, found {len(train)}'
    assert len(val) == 126 and len(gold) == 200, (len(val), len(gold))
    val_quality = {r['image']: r for r in prob_report['validation']['per_image']}
    gold_quality = {r['image']: r for r in prob_report['gold']['confidence+tile']['per_image']}
    return train, val_all, val, gold, val_quality, gold_quality, ablation


def probpose_train_quality(rows, checkpoint):
    print('Loading frozen RTMPose-t feature extractor on GPU', flush=True)
    backbone, _ = rtm.model_parts(Path('/kaggle/working'))
    backbone.out_indices = (2, 4)
    backbone.to(DEVICE).eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    model = pp.ProbPoseBase().to(DEVICE).eval()
    pp.XY = pp.XY.to(DEVICE)
    model.load_state_dict(checkpoint['head'])
    rng = np.random.RandomState(2412)
    lows, highs, targets, inverses, inside = [], [], [], [], []
    tasks = [(DATA/'train/images'/r['image'], r['selected']['box'], r['gt_px'], 'px', 'normal')
             for r in rows]
    for start in range(0, len(tasks), 32):
        ims, local_targets, invs = [], [], []
        for path, box, point, kind, transform in tasks[start:start+32]:
            import cv2
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(path)
            rgb, xy, invmat = pp.crop_image(image, box, point, kind, transform, rng)
            ims.append(rgb)
            local_targets.append(xy)
            invs.append(invmat)
        x = torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2).float().to(DEVICE)
        x = ((x-pp.MEAN.to(DEVICE))/pp.STD.to(DEVICE)).contiguous(memory_format=torch.channels_last)
        with torch.inference_mode():
            low, high = backbone(x)
        lows.append(low.half())
        highs.append(high.half())
        targets.extend(local_targets)
        inverses.extend(invs)
        if start % 128 == 0 or start+len(ims) == len(tasks):
            print(f'ProbPose train quality {start+len(ims)}/{len(tasks)}', flush=True)
    low, high = torch.cat(lows), torch.cat(highs)
    target = torch.tensor(np.asarray(targets), dtype=torch.float32, device=DEVICE)
    inverse = torch.tensor(np.asarray(inverses), dtype=torch.float32, device=DEVICE)
    is_inside = ((target >= 0) & (target < target.new_tensor([pp.WIDTH, pp.HEIGHT]))).all(1)
    presence, quality = [], []
    with torch.inference_mode():
        for i in range(0, len(low), 64):
            _, _, p, q = model(low[i:i+64].float(), high[i:i+64].float(), inverse[i:i+64])
            presence.extend(p.cpu().numpy().tolist())
            quality.extend(q.cpu().numpy().tolist())
    from scipy.special import expit
    cal = checkpoint['calibration']
    p = expit(np.asarray(presence)*cal['presence'][0]+cal['presence'][1])
    q = expit(np.asarray(quality)*cal['quality'][0]+cal['quality'][1])
    points = []
    # Re-decode the same head output with the official inverse crop transform.
    with torch.inference_mode():
        for i in range(0, len(low), 64):
            _, xy, _, _ = model(low[i:i+64].float(), high[i:i+64].float(), inverse[i:i+64])
            points.extend(xy.cpu().numpy().tolist())
    inv_cpu = np.asarray(inverses)
    full_points = np.einsum('bij,bj->bi', inv_cpu[:, :, :2], np.asarray(points))+inv_cpu[:, :, 2]
    return {r['image']: {'point': full_points[i].tolist(), 'presence': float(p[i]),
                         'quality': float(q[i]), 'inside': bool(is_inside[i].item())}
            for i, r in enumerate(rows)}


def cached_quality(rows, quality_map):
    result = {}
    for row in rows:
        q = quality_map[row['image']]
        result[row['image']] = {
            'point': q['probpose_px'], 'presence': q['presence_prob'],
            'quality': q['quality_given_present_prob'], 'inside': q['inside']}
    return result


def rows_with_candidates(model, rows, directory, qmap, tag):
    ev = consensus.crop_evidence(model, DATA/directory/'images', {'area': rows}, tag)
    enriched = []
    for row in rows:
        base = consensus.candidate(row)
        crop, flip = ev.get((row['image'], base), (None, None))
        q = qmap[row['image']]
        candidates = {'v4': base}
        if crop is not None and inf.iou(base, crop) >= MIN_IOU:
            candidates['crop'] = crop
        if flip is not None and inf.iou(base, flip) >= MIN_IOU:
            candidates['flip'] = flip
        candidates['probpose'] = inf.Candidate(tuple(base.box), tuple(q['point']),
                                               float(q['presence']), float(q['quality']), 'probpose')
        enriched.append({**row, 'candidates': candidates, 'prob_quality': q,
                         'crop_iou': inf.iou(base, crop) if crop else None,
                         'flip_iou': inf.iou(base, flip) if flip else None,
                         'crop_flip_gap': (math.dist(crop.point, flip.point)/max(1., math.hypot(
                             base.box[2]-base.box[0], base.box[3]-base.box[1])))
                             if crop and flip else None})
    return enriched


def candidate_features(row, candidate_name, candidate):
    base = row['selected']
    bx1, by1, bx2, by2 = base['box']
    px, py = candidate.point
    diag = max(1., math.hypot(bx2-bx1, by2-by1))
    onehot = [float(candidate_name == n) for n in CANDIDATE_NAMES]
    if candidate_name == 'probpose':
        conf, kp = row['prob_quality']['presence'], row['prob_quality']['quality']
    else:
        conf, kp = candidate.conf, candidate.kp_conf
    overlap = 1. if candidate_name == 'probpose' else inf.iou(consensus.candidate(row), candidate)
    gap = row['crop_flip_gap'] if row['crop_flip_gap'] is not None else 9.
    q = row['prob_quality']
    return onehot + [float(conf), float(kp), (px-base['point'][0])/diag,
                     (py-base['point'][1])/diag, (px-bx1)/max(1., bx2-bx1),
                     (py-by1)/max(1., by2-by1), float(overlap), float(gap),
                     float(q['presence']), float(q['quality']), float(q['inside'])]


def fit_selector(train_rows):
    X, y = [], []
    for row in train_rows:
        for name, candidate in row['candidates'].items():
            X.append(candidate_features(row, name, candidate))
            y.append(math.dist(row['gt_px'], candidate.point))
    model = HistGradientBoostingRegressor(max_iter=140, learning_rate=.045,
        max_leaf_nodes=7, max_depth=3, min_samples_leaf=18, l2_regularization=8.,
        random_state=20261105, early_stopping=False)
    model.fit(np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32))
    return model, {'candidate_rows': len(y), 'training_images': len(train_rows),
                   'feature_count': len(X[0]), 'target': 'candidate Euclidean error in original-image pixels'}


def choose(model, row, margin):
    opts = row['candidates']
    names = list(opts)
    pred = model.predict(np.asarray([candidate_features(row, n, opts[n]) for n in names], dtype=np.float32))
    scores = dict(zip(names, pred.tolist()))
    best = min(names, key=scores.get)
    if best != 'v4' and scores[best] + margin < scores['v4']:
        return best, opts[best].point, scores
    return 'v4', opts['v4'].point, scores


def fit_winner_classifier(train_rows):
    X, y = [], []
    for row in train_rows:
        errors = {name: math.dist(row['gt_px'], candidate.point)
                  for name, candidate in row['candidates'].items()}
        winner = min(errors, key=errors.get)
        for name, candidate in row['candidates'].items():
            X.append(candidate_features(row, name, candidate))
            y.append(int(name == winner))
    model = ExtraTreesClassifier(n_estimators=400, max_depth=7, min_samples_leaf=12,
        max_features=.9, class_weight='balanced_subsample', n_jobs=4,
        random_state=20261105)
    model.fit(np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int8))
    return model, {'candidate_rows': len(y), 'training_images': len(train_rows),
                   'feature_count': len(X[0]), 'target': 'whether this candidate is closest to the flame-foot label'}


def choose_winner(model, row, margin):
    opts = row['candidates']
    names = list(opts)
    X = np.asarray([candidate_features(row, n, opts[n]) for n in names], dtype=np.float32)
    positive_col = list(model.classes_).index(1)
    pred = model.predict_proba(X)[:, positive_col]
    scores = dict(zip(names, pred.tolist()))
    best = max(names, key=scores.get)
    if best != 'v4' and scores[best] - scores['v4'] > margin:
        return best, opts[best].point, scores
    return 'v4', opts['v4'].point, scores


def main():
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    print('GPU:', torch.cuda.get_device_name(0), flush=True)
    print('DATA:', DATA, 'ASSETS:', ASSET, flush=True)
    train, val_all, val, gold, val_quality_cache, gold_quality_cache, ablation = load_sources()
    checkpoint = torch.load(ASSET/'probpose-base.pt', map_location='cpu', weights_only=False)
    train_quality = probpose_train_quality(train, checkpoint)
    val_quality = cached_quality(val, val_quality_cache)
    gold_quality = cached_quality(gold, gold_quality_cache)
    model = inf.YOLO(str(ASSET/'v4_best.pt'))
    # Candidate extraction only; V4 box/point outputs remain fixed to the saved benchmark.
    train_e = rows_with_candidates(model, train, Path('train'), train_quality, 'train')
    val_e = rows_with_candidates(model, val, Path('val'), val_quality, 'validation')
    gold_e = rows_with_candidates(model, gold, Path('test'), gold_quality, 'gold')
    regressor, regressor_info = fit_selector(train_e)
    classifier, classifier_info = fit_winner_classifier(train_e)

    # Lock only a replacement margin on validation. A threshold must preserve both PCK counts.
    base_val_rows = [r for r in val_all if r['gt_px'] is not None]
    val_detected = positive_rows(base_val_rows)
    base_val_points = [r['selected']['point'] for r in val_detected]
    val_candidates = {r['image']: r for r in val_e}
    margins = [0., 1., 2., 3., 4., 6., 8., 10., 14., 20., 30.]
    base_val = metrics(val_detected, base_val_points, denominator=len(base_val_rows))
    def validation_trials(kind, model, thresholds):
        trials = []
        picker = choose if kind == 'error_regressor' else choose_winner
        for margin_value in thresholds:
            points, sources = [], []
            for row in val_detected:
                enriched = val_candidates[row['image']]
                source, point, _ = picker(model, enriched, margin_value)
                points.append(point); sources.append(source)
            score = metrics(val_detected, points, denominator=len(base_val_rows))
            trials.append({'margin': margin_value, **score,
                           'replaced': sum(s != 'v4' for s in sources)})
        return trials

    reg_trials = validation_trials('error_regressor', regressor, margins)
    cls_margins = [0., .01, .02, .04, .06, .08, .10, .15, .20, .30, .40, .60]
    cls_trials = validation_trials('winner_classifier', classifier, cls_margins)

    def best_valid(kind, trials):
        eligible = [t for t in trials if t['mae_px'] < base_val['mae_px']
                    and t['within25'] >= base_val['within25']
                    and t['within50'] >= base_val['within50']]
        if not eligible:
            return None
        best = min(eligible, key=lambda t: (t['mae_px'], -t['within50'],
                                            -t['within25'], t['replaced']))
        return {**best, 'model_type': kind, 'fallback': False}

    reg_locked = best_valid('error_regressor', reg_trials)
    cls_locked = best_valid('winner_classifier', cls_trials)
    valid_options = [x for x in (reg_locked, cls_locked) if x is not None]
    locked = min(valid_options, key=lambda x: (x['mae_px'], -x['within50'],
                                               -x['within25'])) if valid_options else None
    if locked is None:
        locked = {'margin': None, **base_val, 'replaced': 0,
                  'model_type': 'v4_fallback', 'fallback': True}
        selector, selector_kind = regressor, 'error_regressor'
    elif locked['model_type'] == 'winner_classifier':
        selector, selector_kind = classifier, 'winner_classifier'
    else:
        selector, selector_kind = regressor, 'error_regressor'
    margin = locked['margin']

    gold_points, gold_sources, per_image = [], [], []
    for row in gold_e:
        picker = choose if selector_kind == 'error_regressor' else choose_winner
        source, point, scores = picker(selector, row, margin) if margin is not None else (
            'v4', row['candidates']['v4'].point, {})
        gold_points.append(point); gold_sources.append(source)
        per_image.append({'image': row['image'], 'gt_px': row['gt_px'],
                          'source': source, 'point_px': list(point),
                          'errors_px': {n: math.dist(row['gt_px'], c.point)
                                        for n, c in row['candidates'].items()},
                          'scores_px': scores, 'box_source': row['selected'].get('source')})
    gold_score = metrics(gold, gold_points)
    gold_base = metrics(gold, [r['selected']['point'] for r in gold])
    oracle = metrics(gold, [min(r['candidates'].values(),
                                key=lambda c: math.dist(r['gt_px'], c.point)).point for r in gold_e])
    report = {'protocol': 'Train error regressor and candidate-winner classifier on train only; select the better validation policy subject to preserving PCK25/PCK50; score Gold-200 once after locking. Frozen V4 boxes; crop/flip matched at IoU>=0.30; ProbPose presence and <=25px quality are features.',
              'device': torch.cuda.get_device_name(0), 'data': str(DATA),
              'counts': {'train_images': len(train_e), 'validation_v4_detected': len(val),
                         'validation_positives': len(base_val_rows), 'gold_positives': len(gold),
                         'gold_with_prediction': len(gold_points)},
              'fit': {'error_regressor': regressor_info, 'winner_classifier': classifier_info},
              'validation': {'baseline': base_val, 'error_regressor_trials': reg_trials,
                             'winner_classifier_trials': cls_trials, 'locked': locked},
              'gold200': {'baseline_v4_plus_tile': gold_base, 'selector': gold_score,
                          'oracle_candidate_ceiling': oracle,
                          'target': {'mae_le_20': gold_score['mae_px'] <= 20,
                                     'coverage_200': gold_score['n'] == 200,
                                     'within25_ge_164': gold_score['within25'] >= 164,
                                     'within50_ge_181': gold_score['within50'] >= 181},
                          'source_counts': {n: gold_sources.count(n) for n in CANDIDATE_NAMES}},
              'per_image': per_image}
    (OUT/'benchmark.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    import joblib
    joblib.dump({'model': selector, 'model_type': selector_kind, 'margin': margin,
                 'features': ['source_onehot4','confidence','keypoint_or_probpose_quality',
                              'normalized_dx','normalized_dy','relative_x','relative_y','box_iou',
                              'crop_flip_gap','probpose_presence','probpose_quality','probpose_inside']},
                OUT/'candidate_selector.joblib')
    (OUT/'per_image.json').write_text(json.dumps(per_image, indent=2), encoding='utf-8')
    print('VALIDATION locked:', json.dumps(locked), flush=True)
    print('GOLD200 baseline:', json.dumps(gold_base), flush=True)
    print('GOLD200 selector:', json.dumps(gold_score), flush=True)
    print('GOLD200 oracle upper bound:', json.dumps(oracle), flush=True)
    print('Artifacts:', sorted(p.name for p in OUT.iterdir()), flush=True)


if __name__ == '__main__':
    main()

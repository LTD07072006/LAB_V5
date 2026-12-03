"""Train/lock a conservative V4 point selector without validation tuning."""
import json
import random
import joblib
from benchmark_v4_crop_selector import fit, probabilities, selector_point, measure, base_point
from normalize_v4_cohort_exif import OUT

SEED = 20261112
MARGINS = (0., .025, .05, .10, .15, .25)


def main():
    cohort = json.loads((OUT / 'cohort.json').read_text(encoding='utf-8'))
    train = [r for r in cohort['train'] if r.get('point_supervision') and r.get('selected')]
    random.Random(SEED).shuffle(train)
    n_stop = max(40, round(.2 * len(train)))
    stop, fit_rows = train[:n_stop], train[n_stop:]
    models, training = fit(fit_rows)
    probabilities(stop, models)
    baseline = measure(stop, base_point)['metrics']
    grid = []
    for margin in MARGINS:
        result = measure(stop, lambda r, m=margin: selector_point(r, m))['metrics']
        eligible = (result['mae_px'] < baseline['mae_px'] and result['p90_px'] <= baseline['p90_px']
                    and result['within25'] >= baseline['within25'] and result['within50'] >= baseline['within50'])
        grid.append({'margin': margin, 'eligible': eligible, 'metrics': result})
    eligible = [r for r in grid if r['eligible']]
    margin = min(eligible, key=lambda r: r['metrics']['mae_px'])['margin'] if eligible else None
    val = cohort['validation']
    probabilities(val, models)
    pred = base_point if margin is None else lambda r: selector_point(r, margin)
    v4 = measure(val, base_point, True)
    result = measure(val, pred, True)
    report = {'protocol': 'fit and margin selection on train/train-stop only; EXIF-corrected validation assessed once; Gold not used',
              'seed': SEED, 'fit_images': len(fit_rows), 'stop_images': len(stop), 'training': training,
              'stop_baseline': baseline, 'stop_grid': grid, 'locked_margin': margin,
              'validation_v4': v4['metrics'], 'validation_selected': result['metrics'],
              'per_image': result['per_image']}
    (OUT / 'train_stop_selector_benchmark.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    joblib.dump({'models': models, 'margin': margin, 'seed': SEED}, OUT / 'train_stop_selector.joblib')
    print(json.dumps({k: v for k, v in report.items() if k != 'per_image'}, indent=2))


if __name__ == '__main__':
    main()

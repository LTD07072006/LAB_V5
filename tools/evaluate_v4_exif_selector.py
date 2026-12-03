"""Evaluate the existing train-fitted selector on the EXIF-corrected cohort.

The selector margin was previously chosen on this validation cohort. Results
are exploratory; no validation labels are used to choose per-image outputs.
"""
import json
import math
from pathlib import Path
import joblib
from benchmark_v4_crop_selector import probabilities, selector_point, measure, base_point
from normalize_v4_cohort_exif import OUT, ROOT


def main():
    cohort = json.loads((OUT / 'cohort.json').read_text(encoding='utf-8'))
    saved = joblib.load(ROOT / 'output/v4_crop_selector/selector.joblib')
    rows = cohort['validation']
    probabilities(rows, saved['models'])
    margin = saved['margin']
    if margin is None:
        raise ValueError('No locked selector margin')
    def pick(row):
        return selector_point(row, margin)
    baseline = measure(rows, base_point, True)
    selected = measure(rows, pick, True)
    errors = {r['image']: r for r in selected['per_image']}
    large = []
    for row in rows:
        pred = errors[row['image']]
        if pred['v4_error_px'] is not None and pred['v4_error_px'] > 100:
            candidates = {name: math.dist(row['gt_px'], candidate['point'])
                          for name, candidate in row['options'].items()}
            large.append({'image': row['image'], 'v4_error_px': pred['v4_error_px'],
                          'selected': pred['source'], 'selected_error_px': pred['error_px'],
                          'candidates_errors_diagnostic_only': candidates})
    payload = {'protocol': 'EXIF-corrected cohort; previously trained selector and previously validation-selected margin; no per-image GT selection. Validation remains exploratory.',
               'margin': margin, 'baseline': baseline['metrics'], 'selector': selected['metrics'],
               'large_error_cases': sorted(large, key=lambda r: r['v4_error_px'], reverse=True),
               'missing': [r['image'] for r in selected['per_image'] if r['source'] == 'miss']}
    (OUT / 'selector_benchmark.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()

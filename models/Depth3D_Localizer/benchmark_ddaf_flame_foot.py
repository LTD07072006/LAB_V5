"""Evaluate DDAF equation (9) on frozen FlameFoot boxes in original image pixels."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.optimize import minimize


ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'kaggle_heatmap_ranker_v3_assets'
RANKER = ROOT / 'output/heatmap_peak_ranker_v3/kaggle_output/flamefoot_heatmap_ranker_v2/validation_benchmark.json'
HEATMAP = ROOT / 'output/heatmap_multipeak_v1/validation_benchmark.json'
PAPER = 'https://doi.org/10.1371/journal.pone.0301839'
FIGURE = 'https://doi.org/10.1371/journal.pone.0301839.g009'
FIG9_FRACTIONS = (0.47, 0.77)  # Published Fig. 9, last panel: box (3822,305)-(3991,593), dot (3902,526).
RADIUS = 5
LABELS = {
    'box_center': 'Tam box',
    'lower20_center': 'Tam dai 20% duoi',
    'bottom_center': 'Giua canh day',
    'ddaf_fig9': 'DDAF theo Hinh 9 (uoc luong)',
    'ddaf_fit': 'DDAF hieu chinh tren FIT',
    'v4': 'V4',
    'selector': 'Selector da khoa',
    'ranker_v8': 'Ranker v8',
    'heatmap_top3_oracle': 'Oracle heatmap top 3 (dung nhan)',
}


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def equation9(box, fractions):
    x1, y1, x2, y2 = box
    u, v = fractions  # u = 1/kappa, v = 1/lambda.
    return x1 + u * (x2 - x1), y1 + v * (y2 - y1)


def fit_fractions(rows):
    boxes = np.array([row['det']['box'] for row in rows], dtype=float)
    gt = np.array([row['gt'] for row in rows], dtype=float)
    offsets = boxes[:, :2] - gt
    sizes = boxes[:, 2:] - boxes[:, :2]

    def mean_pixel_error(fractions):
        return np.linalg.norm(offsets + sizes * fractions, axis=1).mean()

    result = minimize(mean_pixel_error, FIG9_FRACTIONS, bounds=[(0, 1), (0, 1)], method='L-BFGS-B')
    if not result.success:
        raise RuntimeError(f'Could not fit box fractions: {result.message}')
    return tuple(map(float, result.x))


def validate_cohort(cohort, ranker, heatmap, training):
    names = {row['image'] for row in cohort}
    detected = {row['image'] for row in cohort if row['selected'] is not None}
    fit = {row['image'] for row in training['fit']}
    stop = {row['image'] for row in training['stop']}
    if len(names) != len(cohort) or names != ranker.keys() or detected != heatmap.keys():
        raise ValueError('The stored results do not match the frozen cohort.')
    if fit & stop or names & (fit | stop):
        raise ValueError('FIT, STOP and validation contain overlapping image IDs.')
    for row in cohort:
        name = row['image']
        det = row['selected']
        expected = ranker[name]
        if row['gt_px'] != expected['gt_px'] or (det['point'] if det else None) != expected['v4_px']:
            raise ValueError(f'Ranker coordinates do not match the frozen cohort for {name}.')
        if det and (heatmap[name]['gt_px'] != row['gt_px'] or heatmap[name]['v4_px'] != det['point']):
            raise ValueError(f'Heatmap coordinates do not match the frozen cohort for {name}.')


def upright_ground_truth(cohort, source):
    # Run4 labels for the rotated JPEGs are in the raw raster frame. The
    # detector boxes and saved predictions use the EXIF-corrected frame.
    corrected = {}
    for row in cohort:
        name, gt, det = row['image'], row['gt_px'], row['selected']
        with Image.open(source / name) as im:
            w, h = im.size
            orientation = im.getexif().get(274, 1)
        x, y = gt
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError(f'Ground truth falls outside the original raster for {name}.')
        if orientation == 8:
            corrected[name] = {'orientation': orientation, 'gt_px': [y, w - 1 - x]}
            w, h = h, w
        elif orientation != 1:
            raise ValueError(f'Unsupported EXIF orientation {orientation} for {name}.')
        if det:
            x1, y1, x2, y2 = det['box']
            if not (0 <= x1 < x2 <= w + .01 and 0 <= y1 < y2 <= h + .01):
                raise ValueError(f'Frozen box falls outside the upright frame for {name}.')
    return corrected


def evaluate(cohort, ranker, heatmap, fig9, fitted, corrections):
    rows = []
    for row in cohort:
        name, gt, det = row['image'], row['gt_px'], row['selected']
        if name in corrections:
            gt = corrections[name]['gt_px']
        box = det['box'] if det else None
        reference = ranker[name]
        peaks = heatmap[name]['predictions'] if det else []
        points = {
            'box_center': equation9(box, (0.5, 0.5)) if det else None,
            'lower20_center': equation9(box, (0.5, 0.9)) if det else None,
            'bottom_center': equation9(box, (0.5, 1)) if det else None,
            'ddaf_fig9': equation9(box, fig9) if det else None,
            'ddaf_fit': equation9(box, fitted) if det else None,
            'v4': reference['v4_px'],
            'selector': reference['selector_px'],
            'ranker_v8': reference['prediction_px'],
            'heatmap_top3_oracle': min(peaks, key=lambda p: math.dist(p, gt), default=None),
        }
        errors = {name: math.dist(point, gt) if point is not None else None for name, point in points.items()}
        rows.append({'image': name, 'gt': gt, 'box': box, 'points': points, 'errors': errors})
    return rows


def metrics(errors):
    valid = np.array([error for error in errors if error is not None])
    return {
        'detected': len(valid),
        'denominator': len(errors),
        'mae_px': float(valid.mean()),
        'median_px': float(np.median(valid)),
        'p90_px': float(np.percentile(valid, 90)),
        **{f'pck{t}': int((valid <= t).sum()) for t in (RADIUS, 25, 50)},
    }


def overlay(row, source, size, stage='comparison'):
    with Image.open(source / row['image']) as file:
        im = ImageOps.exif_transpose(file).convert('RGB')
    box, gt, points = row['box'], row['gt'], row['points']
    if box and stage != 'input':
        x1, y1, x2, y2 = box
        # Keep the detector box in view even when the reference point is far away.
        w, h = max(x2 - x1, 55), max(y2 - y1, 55)
        bounds = (max(0, int(x1 - .25*w)), max(0, int(y1 - .2*h)),
                  min(im.width, math.ceil(x2 + .25*w)), min(im.height, math.ceil(y2 + .3*h)))
    else:
        bounds = (0, 0, im.width, im.height)
    cropped = im.crop(bounds)
    scale = min(size[0]/cropped.width, size[1]/cropped.height)
    preview = cropped.resize((round(cropped.width*scale), round(cropped.height*scale)), Image.Resampling.LANCZOS)
    left, top = (size[0]-preview.width)//2, (size[1]-preview.height)//2
    panel = Image.new('RGB', size, '#131820')
    panel.paste(preview, (left, top))
    draw = ImageDraw.Draw(panel)

    def xy(point):
        return ((point[0]-bounds[0])*scale+left, (point[1]-bounds[1])*scale+top)

    def dot(point, radius, color, fill=False):
        x, y = xy(point)
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), outline=color,
                     fill=color if fill else None, width=2)

    if box and stage != 'input':
        draw.rectangle((*xy(box[:2]), *xy(box[2:])), outline='#ff554e', width=2)
    if box and stage == 'coarse':
        draw.rectangle((*xy((box[0], (box[1]+box[3])/2)), *xy(box[2:])), outline='white', width=2)
    if box and stage in ('fine', 'comparison'):
        dot(points['ddaf_fig9'], max(1, RADIUS*scale), '#44adff', fill=stage == 'fine')
    if stage == 'comparison':
        if box:
            dot(points['v4'], 3, '#ffca4c', fill=True)
            dot(points['ddaf_fit'], 3, '#e599ff', fill=True)
        if bounds[0] <= gt[0] < bounds[2] and bounds[1] <= gt[1] < bounds[3]:
            x, y = xy(gt)
            draw.line((x-5, y, x+5, y), fill='#6dff8a', width=2)
            draw.line((x, y-5, x, y+5), fill='#6dff8a', width=2)
        else:
            draw.text((10, 10), 'GT ngoai crop', fill='#6dff8a', font=ImageFont.load_default(size=14),
                      stroke_width=2, stroke_fill='#131820')
    return panel


def write_gallery(rows, source, out):
    pages = out / 'images'
    pages.mkdir(exist_ok=True)
    font = ImageFont.load_default(size=16)
    detected = sorted((r for r in rows if r['box']), key=lambda r: r['errors']['ddaf_fig9'])
    examples = [detected[round((len(detected)-1)*p)] for p in (.05, .5, .9, .99)]
    steps = [('input', 'Anh goc'), ('box', '1. Box V4 (phong to)'), ('coarse', '2. Vung duoi (minh hoa)'),
             ('fine', '3. Vung DDAF ban kinh 5 px')]
    fig = Image.new('RGB', (1280, 220*len(examples)+36), '#131820')
    draw = ImageDraw.Draw(fig)
    for i, (stage, label) in enumerate(steps):
        draw.text((320*i+10, 8), label, fill='white', font=font)
        for j, row in enumerate(examples):
            y = 36 + 220*j
            fig.paste(overlay(row, source, (314, 192), stage), (320*i+3, y))
            if i == 3:
                label_row = f"{row['image']} | sai so {row['errors']['ddaf_fig9']:.1f} px"
            else:
                label_row = row['image']
            draw.text((320*i+10, y+195), label_row, fill='white', font=font)
    fig.save(out / 'ddaf_steps.jpg', quality=91)

    rows = sorted(rows, key=lambda r: r['image'])
    for start in range(0, len(rows), 24):
        batch = rows[start:start+24]
        sheet = Image.new('RGB', (1440, 6*212+38), '#131820')
        draw = ImageDraw.Draw(sheet)
        draw.text((10, 9), 'Xanh duong: vung DDAF Hinh 9 | Tim: DDAF FIT | Vang: V4 | Xanh la: GT | Do: box V4',
                  fill='white', font=font)
        for index, row in enumerate(batch):
            x, y = (index%4)*360, (index//4)*212+36
            sheet.paste(overlay(row, source, (352, 180)), (x+4, y))
            e = row['errors']
            label = f"{row['image']} | DDAF {e['ddaf_fig9']:.1f} px | V4 {e['v4']:.1f} px" if row['box'] else f"{row['image']} | Thieu box V4"
            draw.text((x+8, y+183), label, fill='white', font=font)
        sheet.save(pages / f'page_{start//24+1:02d}.jpg', quality=89)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'output/ddaf_flame_foot')
    parser.add_argument('--images', type=Path, default=ROOT / 'datasets/dataset_fire_pose_run4/val/images')
    parser.add_argument('--fractions', type=float, nargs=2, metavar=('ONE_OVER_KAPPA', 'ONE_OVER_LAMBDA'),
                        help='Use explicit fractions in place of the Figure 9 estimate.')
    args = parser.parse_args()
    fig9 = tuple(args.fractions or FIG9_FRACTIONS)
    if not all(0 <= value <= 1 for value in fig9):
        parser.error('--fractions must be between 0 and 1.')
    cohort_path = ASSETS / 'ranker_cohort.json'
    training_path = ASSETS / 'retained_candidates.json'
    cohort = load(cohort_path)['validation']
    training = load(training_path)
    ranker = {r['image']: r for r in load(RANKER)['predictions']}
    heatmap = {r['image']: r for r in load(HEATMAP)['predictions']}
    validate_cohort(cohort, ranker, heatmap, training)
    fitted = fit_fractions(training['fit'])
    corrections = upright_ground_truth(cohort, args.images)
    historical = evaluate(cohort, ranker, heatmap, fig9, fitted, {})
    rows = evaluate(cohort, ranker, heatmap, fig9, fitted, corrections)
    summary = {name: metrics([r['errors'][name] for r in rows]) for name in LABELS}
    stop = {
        name: metrics([math.dist(equation9(r['det']['box'], fractions), r['gt']) for r in training['stop']])
        for name, fractions in [('ddaf_fig9', fig9), ('ddaf_fit', fitted), ('bottom_center', (0.5, 1))]
    }
    args.out.mkdir(parents=True, exist_ok=True)
    payload = {
        'paper': PAPER, 'figure': FIGURE, 'radius_px': RADIUS,
        'coarse_region_visual_only': 'Lower half of V4 box, approximately as illustrated in Figure 9.',
        'figure9_digitization_px': {'box_xyxy': [3822, 305, 3991, 593], 'marker_center': [3902, 526]},
        'figure9_or_explicit_fractions': fig9, 'figure9_fractions_estimated': args.fractions is None,
        'fit_fractions': fitted, 'fit_objective': 'mean Euclidean error in original pixels; fractions constrained to [0,1]',
        'fit_images': len(training['fit']), 'stop_images': len(training['stop']),
        'gold_used': False, 'box_source': 'Frozen V4 boxes',
        'sha256': {p.name if p != HEATMAP else 'heatmap_validation_benchmark.json': hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (cohort_path, training_path, RANKER, HEATMAP)},
        'validation': summary,
        'validation_as_previously_scored': {name: metrics([r['errors'][name] for r in historical]) for name in LABELS},
        'upright_gt_corrections': corrections,
        'stop_diagnostic': stop,
    }
    (args.out / 'benchmark.json').write_text(json.dumps(payload, indent=2)+'\n', encoding='utf-8')
    with (args.out / 'per_image.csv').open('w', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['image', 'gt_x', 'gt_y', 'previous_gt_x', 'previous_gt_y', 'x1', 'y1', 'x2', 'y2',
                         *[f'{name}_{key}' for name in LABELS for key in ('x', 'y', 'error_px')]])
        for row, previous in zip(rows, historical, strict=True):
            writer.writerow([row['image'], *row['gt'], *previous['gt'], *(row['box'] or [None]*4),
                             *[value for name in LABELS for value in
                               (*(row['points'][name] or [None, None]), row['errors'][name])]])
    write_gallery(rows, args.images, args.out)
    print(f'Figure 9 fractions: {fig9}; FIT fractions: {fitted}')
    for name, m in summary.items():
        print(f"{name}: {m['mae_px']:.2f} / {m['median_px']:.2f} / {m['p90_px']:.2f} px | "
              f"PCK@5/25/50 {m['pck5']}/{m['pck25']}/{m['pck50']} out of {m['denominator']}")
    print(f'Wrote benchmark, per-image predictions and image sheets to {args.out.resolve()}')


if __name__ == '__main__':
    main()

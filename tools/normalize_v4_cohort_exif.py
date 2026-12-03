"""Create an upright-coordinate copy of the frozen V4 visual cohort.

The source cohort's GT points are raw-image pixels. Predictions are in the
EXIF-upright frame. Originals are never overwritten. For rotated images, the
point's raw-coordinate provenance is checked against the YOLO label file.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'datasets/home-fire-dataset'
SOURCE = ROOT / 'output/v4_visual/cohort.json'
OUT = ROOT / 'output/v4_exif_corrected'
SPLITS = {'train': 'train', 'validation': 'val', 'gold': 'test'}


def point_upright(point, width, height, orientation):
    x, y = point
    transforms = {
        1: (x, y), 2: (width - 1 - x, y),
        3: (width - 1 - x, height - 1 - y), 4: (x, height - 1 - y),
        5: (y, x), 6: (height - 1 - y, x),
        7: (height - 1 - y, width - 1 - x), 8: (y, width - 1 - x),
    }
    if orientation not in transforms:
        raise ValueError(f'Unsupported EXIF orientation: {orientation}')
    return list(transforms[orientation])


def box_upright(box, width, height, orientation):
    # Boxes describe continuous pixel edges in [0, width] x [0, height],
    # unlike point coordinates which use pixel centers and width-1/height-1.
    x0, y0, x1, y1 = box
    def edge(x, y):
        return {1: (x, y), 2: (width-x, y), 3: (width-x, height-y),
                4: (x, height-y), 5: (y, x), 6: (height-y, x),
                7: (height-y, width-x), 8: (y, width-x)}[orientation]
    corners = [edge(x, y) for x in (x0, x1) for y in (y0, y1)]
    xs, ys = zip(*corners)
    return [min(xs), min(ys), max(xs), max(ys)]


def corrected_cohort(cohort):
    result = copy.deepcopy(cohort)
    changes = []
    for split, directory in SPLITS.items():
        for row in result[split]:
            image_path = DATA / directory / 'images' / row['image']
            with Image.open(image_path) as image:
                width, height = image.size
                orientation = image.getexif().get(274, 1)
            if orientation == 1:
                continue
            if not row.get('gt_px'):
                raise ValueError(f'Missing GT for rotated image {image_path}')
            label_path = image_path.parent.parent / 'labels' / (image_path.stem + '.txt')
            lines = [line.split() for line in label_path.read_text().splitlines() if line.strip()]
            targets = [(float(line[5])*width, float(line[6])*height)
                       for line in lines if len(line) == 8 and float(line[7]) > 0]
            if not targets or min(math.dist(row['gt_px'], p) for p in targets) > 0.02:
                raise ValueError(f'Cannot confirm raw-coordinate GT provenance for {image_path}')
            original = row['gt_px'][:]
            row['gt_px'] = point_upright(original, width, height, orientation)
            if row.get('gt_box') is not None:
                row['gt_box'] = box_upright(row['gt_box'], width, height, orientation)
            changes.append({'split': split, 'image': row['image'], 'orientation': orientation,
                            'raw_size': [width, height], 'raw_gt_px': original,
                            'upright_gt_px': row['gt_px']})
    return result, changes


def main():
    source_bytes = SOURCE.read_bytes()
    corrected, changes = corrected_cohort(json.loads(source_bytes))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'cohort.json').write_text(json.dumps(corrected, indent=2), encoding='utf-8')
    metadata = {'source': str(SOURCE.relative_to(ROOT)),
                'source_sha256': hashlib.sha256(source_bytes).hexdigest(),
                'coordinate_frame': 'EXIF-upright pixel coordinates',
                'prediction_frame': 'unchanged; saved V4 upright coordinates',
                'changes': changes}
    (OUT / 'provenance.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()

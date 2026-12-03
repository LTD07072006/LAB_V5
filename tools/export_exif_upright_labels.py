"""Export a separate EXIF-upright YOLO pose label set; never edit the source."""
import json
import shutil
from pathlib import Path
from normalize_v4_cohort_exif import DATA, OUT, point_upright, box_upright


def convert_line(line, width, height, orientation):
    values = line.split()
    if len(values) != 8:
        raise ValueError(f'Expected eight YOLO pose columns, got {len(values)}: {line}')
    cls, cx, cy, bw, bh, x, y, visibility = map(float, values)
    raw_box = [(cx-bw/2)*width, (cy-bh/2)*height,
               (cx+bw/2)*width, (cy+bh/2)*height]
    x0, y0, x1, y1 = box_upright(raw_box, width, height, orientation)
    out_w, out_h = (height, width) if orientation in (5, 6, 7, 8) else (width, height)
    px, py = point_upright((x*width, y*height), width, height, orientation) if visibility > 0 else (0., 0.)
    result = [cls, (x0+x1)/(2*out_w), (y0+y1)/(2*out_h), (x1-x0)/out_w, (y1-y0)/out_h,
              px/out_w, py/out_h, visibility]
    if any(v < -1e-5 or v > 1+1e-5 for v in result[1:7]):
        raise ValueError(f'Converted label outside image: {result}')
    return f'{int(cls)} ' + ' '.join(f'{v:.8f}' for v in result[1:7]) + f' {int(visibility)}'


def main():
    inventory = json.loads((OUT/'dataset_exif_inventory.json').read_text(encoding='utf-8'))
    label_root = OUT/'upright_labels'
    stats = {}
    for split, info in inventory.items():
        rotated = {Path(r['image']).stem: r for r in info['oriented_images']}
        destination = label_root/split/'labels'
        destination.mkdir(parents=True, exist_ok=True)
        converted = 0
        files = list((DATA/split/'labels').glob('*.txt'))
        for source in files:
            target = destination/source.name
            if source.stem not in rotated:
                shutil.copyfile(source, target)
                continue
            row = rotated[source.stem]
            width, height = row['raw_size']
            lines = [convert_line(line, width, height, row['orientation'])
                     for line in source.read_text().splitlines() if line.strip()]
            target.write_text('\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')
            converted += 1
        stats[split] = {'labels_exported': len(files), 'rotated_labels_converted': converted}
        if converted != len(rotated):
            raise ValueError(f'{split}: missing labels for an EXIF-oriented image')
    manifest = {'source': str(DATA), 'image_frame': 'EXIF-upright', 'stats': stats,
                'note': 'Labels only: pair with upright-decoded images in an isolated dataset; source images and labels were not changed.'}
    (label_root/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()

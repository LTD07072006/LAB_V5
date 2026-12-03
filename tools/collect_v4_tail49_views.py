"""Collect supplemental V4 views for the fixed validation diagnostic cohort."""
from __future__ import annotations

import csv
import json
import math

import cv2
import torch

from benchmark_v4_large_error_rescue import CACHE, ROOT, iou
from benchmark_v4_resolution_tile import DATA, V4, YOLO, context_crop, read_detections, tiles
from fix_v4_tile_candidate_retention import get_tile_candidates
from fix_v4_ungated_pair_ranker import load

OUT = ROOT / 'output/v4_tail49_blind'


def context_views(model, image, candidates):
    proposals = []
    for candidate in sorted(candidates, key=lambda c: c['conf'] * c['kp_conf'], reverse=True):
        if any(iou(candidate['box'], other['box']) > .40 for other in proposals):
            continue
        proposals.append(candidate)
        if len(proposals) == 4:
            break
    crops = [context_crop(image, c['box']) for c in proposals]
    if not crops:
        return []
    results = model.predict([crop for crop, _, _ in crops], imgsz=768, device='cpu',
                            conf=.15, iou=.65, rect=False, verbose=False)
    candidates = []
    for index, ((_, dx, dy), result) in enumerate(zip(crops, results, strict=True)):
        for box, point, conf, kp in read_detections(result):
            if point is None or not all(map(math.isfinite, point)):
                continue
            candidates.append({'source': f'context{index}', 'conf': conf, 'kp_conf': kp,
                               'point': [point[0]+dx, point[1]+dy],
                               'box': [box[0]+dx, box[1]+dy, box[2]+dx, box[3]+dy]})
    return candidates


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    with (ROOT / 'output/v4_large_error_rescue/tail49.csv').open(encoding='utf-8-sig') as stream:
        names = [r['image'] for r in csv.DictReader(stream)]
    cache = {r['image']: r['candidates'] for r in load(CACHE / 'validation.jsonl')}
    tile960 = {r['image']: r['candidates'] for r in load(ROOT / 'output/v4_ungated_pair_ranker/target960.jsonl')}
    for record in json.loads((ROOT / 'output/v4_tile_candidate_retention/report.json').read_text(encoding='utf-8'))['records']:
        tile960[record['image']] = record['candidates']
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'supplemental_views.jsonl'
    done = {r['image'] for r in load(path)} if path.exists() else set()
    pending = [name for name in names if name not in done]
    if not pending:
        return
    model = YOLO(str(V4))
    with path.open('a', encoding='utf-8') as stream, torch.inference_mode():
        for index, name in enumerate(pending, len(done)+1):
            image = cv2.imread(str(DATA / 'val/images' / name))
            if image is None:
                raise FileNotFoundError(name)
            candidates = tile960.get(name)
            if candidates is None:
                candidates = get_tile_candidates(model, image, views=tiles(image), conf=.10)
            context = context_views(model, image, cache[name] + candidates)
            stream.write(json.dumps({'image': name, 'tiles': candidates, 'context': context}, allow_nan=False)+'\n')
            stream.flush()
            print(f'{index}/{len(names)} {name}: {len(candidates)} tiles, {len(context)} context detections', flush=True)


if __name__ == '__main__':
    main()

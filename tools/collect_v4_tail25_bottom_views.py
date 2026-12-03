"""Run V4 on crops around the lower part of detector boxes for the tail25 audit."""
from __future__ import annotations

import json
import math

import cv2
import torch

from benchmark_v4_resolution_tile import ROOT, V4, YOLO
from benchmark_v4_tail49_blind import read_csv
from fix_v4_tile_candidate_retention import get_tile_candidates
from fix_v4_ungated_pair_ranker import load

OUT = ROOT / 'output/v4_tail25_rescue'


def touches_border(box, width, height):
    x0, y0, x1, y1 = box
    return min(x0, y0, width-x1, height-y1) <= 8


def bottom_views(image, box):
    """Keep flame context above the anchor and ground context below the box."""
    height, width = image.shape[:2]
    x0, y0, x1, y1 = box
    box_w, box_h = x1-x0, y1-y0
    crop_w = max(96., .70*box_w, 1.05*box_h)
    crop_h = max(96., .90*box_h, .50*crop_w)
    bottom = min(height, math.ceil(y1 + max(16., .18*box_h)))
    top = max(0, math.floor(y1 - crop_h))
    seen = set()
    for fraction in (.20, .50, .80):
        center = x0+fraction*box_w
        left, right = max(0, math.floor(center-crop_w/2)), min(width, math.ceil(center+crop_w/2))
        bounds = left, top, right, bottom
        if bounds not in seen and right > left and bottom > top:
            seen.add(bounds)
            yield image[top:bottom, left:right], left, top


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    tail49 = {r['image'] for r in read_csv(ROOT / 'output/v4_tail49_blind/tail49.csv')}
    names = [r['image'] for r in read_csv(ROOT / 'output/v4_ungated_tail_tile_audit/ungated_cases.csv')]
    if len(set(names)) != 25 or not set(names) <= tail49:
        raise ValueError('Unexpected frozen target cohort')
    views = {r['image']: r for r in load(ROOT / 'output/v4_ungated_tail_tile_audit/ungated_progress.jsonl')}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'bottom_views.jsonl'
    complete = {r['image'] for r in load(path)} if path.exists() else set()
    if not set(names)-complete:
        return
    model = YOLO(str(V4))
    with torch.inference_mode(), path.open('a', encoding='utf-8') as stream:
        for name in names:
            if name in complete:
                continue
            image = cv2.imread(str(ROOT / 'datasets/home-fire-dataset/val/images' / name))
            if image is None:
                raise FileNotFoundError(name)
            height, width = image.shape[:2]
            base, flip = views[name]['full'], views[name]['flip']
            crops = list(bottom_views(image, base['box']))
            if flip and (math.dist(base['point'], flip['point']) > 50 or touches_border(base['box'], width, height)):
                crops += list(bottom_views(image, flip['box']))
            candidates = get_tile_candidates(model, image, views=crops, conf=.15, start_offset=200)
            stream.write(json.dumps({'image': name, 'candidates': candidates}, allow_nan=False)+'\n')
            stream.flush()
            complete.add(name)
            print(f'{len(complete)}/25 {name}: {len(crops)} crops, {len(candidates)} candidates', flush=True)


if __name__ == '__main__':
    main()

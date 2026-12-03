"""Fit V4 pair verifiers on grouped OOF predictions and lock on train-stop."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

import v4_pairwise_verifier as v


def cache_examples(records, image_dir):
    examples = []
    for i, row in enumerate(records,1):
        candidates = v.prepared_candidates(row['candidates'])
        base = v.oof_base(candidates)
        if base is None:
            pairs = v.ImagePairs(None,(),candidates,None,None,np.empty(0,dtype=bool),np.empty(0))
        else:
            image = cv2.imread(str(image_dir/row['image']))
            if image is None:
                raise FileNotFoundError(image_dir/row['image'])
            pairs = v.pair_features(image,base,candidates)
        # Supervision is attached after visual feature extraction.
        iou_by_candidate = {c:float(raw['gt_iou']) for raw in row['candidates']
                            if (c:=v.Detection.from_record(raw)) is not None}
        examples.append((pairs,(row['gt_px'],row.get('base_source')),iou_by_candidate))
        if i%250==0:
            print(f'Pair features {i}/{len(records)}',flush=True)
    return examples


def verify_split(fit_batches, stop, scene):
    fit = {r['image']:r['scene_group'] for r in scene['fit']}
    held = {r['image']:r['scene_group'] for r in scene['stop']}
    if set(fit.values()) & set(held.values()):
        raise ValueError('OOF and stop share a near-duplicate scene group')
    ids = [r['image'] for batch in fit_batches for r in batch]
    stop_ids = [r['image'] for r in stop]
    if len(ids)!=len(set(ids)) or set(ids)!=set(fit) or set(stop_ids)!=set(held) or len(stop_ids)!=len(held):
        raise ValueError('OOF/stop caches must match the supplied scene manifest exactly')
    if len(fit_batches)>1:
        by_id = {r['fold']:r for r in scene['folds']}
        for i,batch in enumerate(fit_batches):
            split = by_id[i]
            if set(r['image'] for r in batch)!=set(split['held_out']):
                raise ValueError(f'OOF fold {i} does not match the manifest')
            if {fit[n] for n in split['train']} & {fit[n] for n in split['held_out']}:
                raise ValueError(f'OOF fold {i} has a scene shared with detector training')
    return held


def stop_split(records, groups):
    y = np.asarray([int(r['gt_px'] is not None) for r in records])
    g = np.asarray([groups[r['image']] for r in records])
    splitter = StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=v.SEED)
    lock, calibration = next(splitter.split(np.zeros(len(records)),y,g))
    if set(g[lock]) & set(g[calibration]):
        raise RuntimeError('Calibration and policy lock share a scene group')
    return calibration,lock,g


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--oof-cache',type=Path,default=v.CACHE,help='OOF fold directory or combined JSONL file')
    parser.add_argument('--stop-split',type=Path,default=v.CACHE/'train_stop.jsonl')
    parser.add_argument('--scene-split',type=Path,default=v.SCENES)
    parser.add_argument('--save-dir',type=Path,default=v.OUT)
    parser.add_argument('--stage',choices=('p0','p1'),default='p0')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.save_dir.mkdir(parents=True,exist_ok=True)
    files = sorted(args.oof_cache.glob('oof_fold*.jsonl')) if args.oof_cache.is_dir() else [args.oof_cache]
    if not files:
        raise ValueError('No OOF prediction files')
    files_hash = {str(p):v.digest(p) for p in [*files,args.stop_split,args.scene_split]}
    records = [v.load_rows(p) for p in files]
    stop = v.load_rows(args.stop_split)
    manifest = json.loads(args.scene_split.read_text(encoding='utf-8-sig'))
    held_groups = verify_split(records,stop,manifest)
    cal_indices,lock_indices,groups = stop_split(stop,held_groups)
    artifact = args.save_dir/'pairwise_verifier.joblib'
    with threadpool_limits(limits=2):
        if args.stage=='p0':
            train_pairs = cache_examples([r for batch in records for r in batch],v.DATA/'train/images')
            stop_pairs = cache_examples(stop,v.DATA/'train/images')
            calibration = [stop_pairs[i] for i in cal_indices]
            lock = [stop_pairs[i] for i in lock_indices]
            state = {'version':1,'files_sha256':files_hash,'variants':{},'scene_protocol':manifest['protocol'],
                     'scene_limit':manifest['limitation'],
                     'calibration_images':[stop[i]['image'] for i in cal_indices],
                     'lock_images':[stop[i]['image'] for i in lock_indices]}
            for mode in ('geometry','context'):
                model,counts = v.fit_estimators(train_pairs,mode)
                cal_counts = v.fit_calibration(model,calibration)
                predictions = [v.score(p,model) for p,_,_ in lock]
                variant = v.lock_policy(lock,predictions,groups[lock_indices],'none')
                state['variants'][mode] = {'model':model,'training':counts,'calibration_events':cal_counts,
                                          'calibration_report':v.calibration_report(lock,model),'lock':variant}
                print(f'{mode} locked {variant["policy"]}',flush=True)
        else:
            state = joblib.load(artifact)
            if state['files_sha256']!=files_hash or state['lock_images']!=[stop[i]['image'] for i in lock_indices]:
                raise ValueError('P1 must reuse the frozen P0 fitting and policy split')
            lock = cache_examples([stop[i] for i in lock_indices],v.DATA/'train/images')
            model = state['variants']['context']['model']
            predictions = [v.score(p,model) for p,_,_ in lock]
            for corridor in ('hard','soft'):
                variant = v.lock_policy(lock,predictions,groups[lock_indices],corridor)
                state['variants'][f'context_{corridor}'] = {'model':model,'lock':variant}
                print(f'{corridor} corridor locked {variant["policy"]}',flush=True)
    temporary = artifact.with_suffix('.tmp')
    joblib.dump(state,temporary)
    os.replace(temporary,artifact)
    report = {**state,'variants':{k:{f:x for f,x in v0.items() if f!='model'} for k,v0 in state['variants'].items()}}
    v.write_json(args.save_dir/'train_stop.json',report)
    print(f'Saved {artifact}',flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()

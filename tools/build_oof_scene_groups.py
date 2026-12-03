"""Build conservative near-duplicate scene groups and grouped OOF folds.

Images from validation/test are inspected only for duplicate grouping. Their
labels are never read. Groups overlapping either split are quarantined from
train/stop. Similarity is only a proxy for scene IDs; it cannot prove that
dissimilar frames do not share a scene.
"""
from __future__ import annotations
import hashlib
import json
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from sklearn.model_selection import StratifiedGroupKFold
from normalize_v4_cohort_exif import OUT

DATA=OUT/'home_fire_upright_dataset'


def signature(item):
    split,path=item
    with Image.open(path) as src:
        image=ImageOps.exif_transpose(src).convert('RGB')
        small=np.asarray(image.resize((32,32),Image.Resampling.BILINEAR),dtype=np.uint8)
        gray=np.asarray(image.convert('L').resize((17,16),Image.Resampling.BILINEAR))
        dhash=np.packbits(gray[:,1:]>gray[:,:-1]).reshape(-1)
    return split,path.name,dhash,small


def main():
    manifest_path=OUT/'full_selector_train_manifest.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    pos={r['image'] for r in manifest['positive']}; neg={r['image'] for r in manifest['negative']}
    files=[(split,p) for split in ('train','val','test') for p in sorted((DATA/split/'images').glob('*.jpg'))]
    with ThreadPoolExecutor(max_workers=8) as pool:
        records=[]
        for i,r in enumerate(pool.map(signature,files),1):
            records.append(r)
            if i%1000==0:print('thumbnail',i,'/',len(files),flush=True)
    hashes=np.stack([r[2] for r in records]); thumbnails=np.stack([r[3] for r in records]).astype(np.int16)
    n=len(records); parents=list(range(n));sizes=[1]*n
    def find(x):
        while parents[x]!=x:
            parents[x]=parents[parents[x]];x=parents[x]
        return x
    def union(a,b):
        a=find(a);b=find(b)
        if a==b:return
        if sizes[a]<sizes[b]:a,b=b,a
        parents[b]=a;sizes[a]+=sizes[b]
    bits=np.array([int(i).bit_count() for i in range(256)],dtype=np.uint8)
    pairs=0
    for i in range(n-1):
        hamming=bits[np.bitwise_xor(hashes[i+1:],hashes[i])].sum(axis=1)
        indexes=np.flatnonzero(hamming<=16)+i+1
        for j in indexes:
            if np.abs(thumbnails[i]-thumbnails[j]).mean()<=8.0:
                union(i,int(j));pairs+=1
        if (i+1)%1000==0:print('compare',i+1,'/',n,'pairs',pairs,flush=True)
    group_splits=defaultdict(set)
    for i,(split,*_) in enumerate(records):group_splits[find(i)].add(split)
    train=[];quarantine=[]
    for i,(split,name,*_) in enumerate(records):
        if split!='train':continue
        root=find(i);label=1 if name in pos else 0 if name in neg else None
        if label is None:raise ValueError(f'Unknown train image {name}')
        item={'image':name,'target':label,'scene_group':f'g{root:05d}'}
        (quarantine if group_splits[root]&{'val','test'} else train).append(item)
    x=np.zeros((len(train),1));y=np.asarray([r['target'] for r in train]);groups=np.asarray([r['scene_group'] for r in train])
    outer=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=20261112)
    fit_idx,stop_idx=next(outer.split(x,y,groups))
    fit=[train[int(i)] for i in fit_idx];stop=[train[int(i)] for i in stop_idx]
    inner=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=20261113)
    xx=np.zeros((len(fit),1));yy=np.asarray([r['target'] for r in fit]);gg=np.asarray([r['scene_group'] for r in fit])
    folds=[]
    for nfold,(tr,ho) in enumerate(inner.split(xx,yy,gg)):
        ftrain=[fit[int(i)]['image'] for i in tr];held=[fit[int(i)]['image'] for i in ho]
        assert set(gg[tr]).isdisjoint(set(gg[ho]))
        folds.append({'fold':nfold,'train':ftrain,'held_out':held})
    assert {r['scene_group'] for r in fit}.isdisjoint({r['scene_group'] for r in stop})
    result={'protocol':'dHash 256-bit Hamming <=16 and mean 32x32 RGB difference <=8; transitive components; train groups touching val/test quarantined; grouped 20% stop and 3 OOF folds.',
            'limitation':'Perceptual similarity is a proxy, not verified scene or clip metadata; dissimilar frames from one scene may still cross splits.',
            'manifest_sha256':hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            'pair_edges':pairs,'groups':len(group_splits),'quarantined_train':quarantine,'fit':fit,'stop':stop,'folds':folds,
            'summary':{'fit_images':len(fit),'stop_images':len(stop),'quarantined':len(quarantine),
                       'fit_targets':dict(Counter(str(r['target']) for r in fit)),
                       'stop_targets':dict(Counter(str(r['target']) for r in stop)),
                       'held_out_sizes':[len(f['held_out']) for f in folds]}}
    (OUT/'oof_scene_split.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result['summary'],indent=2),flush=True)


if __name__=='__main__':main()

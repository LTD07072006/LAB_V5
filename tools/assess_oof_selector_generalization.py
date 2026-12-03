"""Audit a locked OOF selector without selecting a gate on validation.

Approximate clusters use the project's thumbnail near-duplicate rule; they are
not verified clip IDs. The bootstrap describes sensitivity, not a new test set.
"""
import json
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from build_oof_scene_groups import signature
from normalize_v4_cohort_exif import OUT


ROOT=Path(__file__).resolve().parents[1]
POST=ROOT/'kaggle_outputs/fire_oof_selector_post/oof_postprocess.json'
DEST=ROOT/'kaggle_outputs/fire_oof_selector_post/generalization_audit.json'


def main():
    data=json.loads(POST.read_text(encoding='utf-8')); rows=data['per_image']
    files=[('val',OUT/'home_fire_upright_dataset'/'val/images'/r['image']) for r in rows]
    with ThreadPoolExecutor(max_workers=8) as pool: sig=list(pool.map(signature,files))
    hashes=np.stack([r[2] for r in sig]);thumbs=np.stack([r[3] for r in sig]).astype(np.int16)
    parents=list(range(len(rows)));size=[1]*len(rows);bits=np.array([int(i).bit_count() for i in range(256)],dtype=np.uint8)
    def find(x):
        while parents[x]!=x:parents[x]=parents[parents[x]];x=parents[x]
        return x
    def union(a,b):
        a=find(a);b=find(b)
        if a==b:return
        if size[a]<size[b]:a,b=b,a
        parents[b]=a;size[a]+=size[b]
    edges=0
    for i in range(len(rows)-1):
        dist=bits[np.bitwise_xor(hashes[i+1:],hashes[i])].sum(axis=1)
        for j in np.flatnonzero(dist<=16)+i+1:
            if np.abs(thumbs[i]-thumbs[j]).mean()<=8:
                union(i,int(j));edges+=1
    groups=defaultdict(list)
    for i,row in enumerate(rows):groups[find(i)].append(row)
    paired=[r for r in rows if r['is_positive'] and r['baseline_error_px'] is not None and r['selected_error_px'] is not None]
    changes=[r for r in paired if r['changed']]
    def diff(r):return r['selected_error_px']-r['baseline_error_px']
    gain=sorted(changes,key=diff);harm=sorted(changes,key=diff,reverse=True)
    # Cluster bootstrap of paired mean error difference; same images in each pair.
    sums=[];counts=[]
    for group in groups.values():
        x=[diff(r) for r in group if r['is_positive'] and r['baseline_error_px'] is not None and r['selected_error_px'] is not None]
        if x:sums.append(sum(x));counts.append(len(x))
    sums=np.asarray(sums);counts=np.asarray(counts);rng=np.random.default_rng(20261112);sample=[]
    for _ in range(3000):
        indices=rng.integers(0,len(sums),len(sums));sample.append(float(sums[indices].sum()/counts[indices].sum()))
    sizes=Counter(len(g) for g in groups.values())
    out={'protocol':'Gate frozen on train-stop before validation. Bootstrap resamples approximate validation near-duplicate groups; group rule is imperfect and validation has been explored previously.',
         'validation_images':len(rows),'near_duplicate_groups':len(groups),'duplicate_edges':edges,
         'groups_with_multiple_images':sum(n for k,n in sizes.items() if k>1),
         'largest_group':max(sizes),'paired_positive_images':len(paired),'changed_paired_images':len(changes),
         'paired_mean_delta_px':float(np.mean([diff(r) for r in paired])),
         'cluster_bootstrap_95pct_delta_px':[float(x) for x in np.percentile(sample,[2.5,97.5])],
         'improved_over_5px':sum(diff(r)<-5 for r in changes),'worsened_over_5px':sum(diff(r)>5 for r in changes),
         'improved_cases':gain[:10],'worsened_cases':harm[:10],
         'limitations':['Visual-near-duplicate groups are not true scene/clip IDs.',
                        'Resampling does not correct earlier validation exploration or label uncertainty.',
                        'OOF replicas and production V4 have different training histories.']}
    DEST.write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in out.items() if k not in ('improved_cases','worsened_cases')},indent=2),flush=True)


if __name__=='__main__':main()

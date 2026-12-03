"""Prepare the EXIF-upright train split for later multiview proposal training.

Only train images/labels are read. This does not run V4 or create a train/stop
split: scene/clip grouping still needs to be resolved before model selection.
"""
import hashlib
import json
from pathlib import Path
from PIL import Image
from normalize_v4_cohort_exif import OUT, ROOT


def main():
    dataset=OUT/'home_fire_upright_dataset'; split=dataset/'train'
    meta=json.loads((dataset/'manifest.json').read_text(encoding='utf-8'))
    canonical_path=ROOT/'datasets/fire_ground_dataset/dataset_labels.json'
    canonical=json.loads(canonical_path.read_text(encoding='utf-8'))
    source={Path(r['image_path'].replace('\\','/')).name:r for r in canonical if '/train/' in r['image_path'].replace('\\','/')}
    positive=[]; negative=[]; unavailable=[]
    for label in sorted((split/'labels').glob('*.txt')):
        image=split/'images'/(label.stem+'.jpg')
        if not image.exists():raise FileNotFoundError(image)
        lines=[line.split() for line in label.read_text().splitlines() if line.strip()]
        entry={'image':image.name,'image_path':str(image.relative_to(ROOT)),
               'label_path':str(label.relative_to(ROOT)),'base_source':source.get(image.name,{}).get('base_source'),
               'scene_id':None}
        if not lines:
            negative.append(entry);continue
        if any(len(line)!=8 for line in lines):raise ValueError(f'Unexpected label format: {label}')
        rows=[list(map(float,line)) for line in lines if int(float(line[0]))==0]
        points={(round(r[5],8),round(r[6],8),int(r[7])) for r in rows}
        if len(points)!=1:raise ValueError(f'Inconsistent fire points in {label}')
        x,y,visibility=next(iter(points))
        if visibility<=0:
            unavailable.append(entry);continue
        with Image.open(image) as im: width,height=im.size
        entry.update({'image_size':[width,height],'gt_point_normalized':[x,y],
                      'gt_point_px':[x*width,y*height],
                      'gt_boxes_normalized':[r[1:5] for r in rows]})
        positive.append(entry)
    report={'protocol':'Training split only; EXIF-upright image/label copy. GT annotations are training labels, not detector predictions.',
            'dataset_manifest_sha256':hashlib.sha256((dataset/'manifest.json').read_bytes()).hexdigest(),
            'canonical_labels_sha256':hashlib.sha256(canonical_path.read_bytes()).hexdigest(),
            'counts':{'positive':len(positive),'negative':len(negative),'unavailable_point':len(unavailable)},
            'split_status':'unassigned: derive scene/clip groups and exclude near-duplicate scenes before train/stop split',
            'positive':positive,'negative':negative,'unavailable_point':unavailable}
    (OUT/'full_selector_train_manifest.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('counts','split_status')},indent=2))


if __name__=='__main__':main()

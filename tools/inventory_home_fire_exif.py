"""Record EXIF orientation and raw sizes without modifying Home-Fire."""
from collections import Counter
import json
from PIL import Image
from normalize_v4_cohort_exif import DATA, OUT


def main():
    result={}
    for split in ('train','val','test'):
        counts=Counter(); oriented=[]; total=0
        for path in sorted((DATA/split/'images').iterdir()):
            if not path.is_file() or path.suffix.lower() not in ('.jpg','.jpeg','.png'):continue
            with Image.open(path) as image:
                orientation=image.getexif().get(274,1); size=list(image.size)
            counts[str(orientation)]+=1; total+=1
            if orientation!=1:
                label=DATA/split/'labels'/(path.stem+'.txt')
                oriented.append({'image':path.name,'orientation':orientation,'raw_size':size,
                                 'has_label':label.exists() and bool(label.read_text().strip())})
        result[split]={'images':total,'orientation_counts':dict(counts),
                       'oriented_positive_labels':sum(r['has_label'] for r in oriented),'oriented_images':oriented}
        print(split,total,dict(counts),flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'dataset_exif_inventory.json').write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__=='__main__':main()

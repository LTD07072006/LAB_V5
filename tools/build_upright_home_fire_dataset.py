"""Build an independent Home-Fire copy with upright images and pose labels."""
import hashlib
import json
import shutil
from pathlib import Path
from PIL import Image, ImageOps
from normalize_v4_cohort_exif import DATA, OUT


def main():
    inventory=json.loads((OUT/'dataset_exif_inventory.json').read_text(encoding='utf-8'))
    target=OUT/'home_fire_upright_dataset'
    if target.exists():
        raise FileExistsError(f'Refusing to overwrite {target}')
    target.mkdir(parents=True)
    counts={}
    for split,info in inventory.items():
        images=target/split/'images'; labels=target/split/'labels'
        images.mkdir(parents=True);labels.mkdir(parents=True)
        oriented={r['image'] for r in info['oriented_images']}
        n=0
        for source in (DATA/split/'images').iterdir():
            if not source.is_file() or source.suffix.lower() not in ('.jpg','.jpeg','.png'):continue
            dest=images/source.name
            if source.name in oriented:
                with Image.open(source) as original:
                    upright=ImageOps.exif_transpose(original).convert('RGB')
                    upright.save(dest,quality=95,subsampling=0)
            else:
                shutil.copyfile(source,dest)
            label=OUT/'upright_labels'/split/'labels'/(source.stem+'.txt')
            if not label.exists():raise FileNotFoundError(label)
            shutil.copyfile(label,labels/label.name)
            n+=1
            if n%500==0:print(f'{split} {n}/{info["images"]}',flush=True)
        if n!=info['images']:raise ValueError(f'{split}: image count changed')
        counts[split]={'images':n,'physically_rotated':len(oriented)}
    yaml=(f'path: {target.resolve().as_posix()}\ntrain: train/images\nval: val/images\n'
          'test: test/images\nkpt_shape: [1, 3]\nflip_idx: []\nnames:\n  0: fire\n')
    (target/'dataset.yaml').write_text(yaml,encoding='utf-8')
    manifest={'source':str(DATA),'label_manifest_sha256':hashlib.sha256((OUT/'upright_labels/manifest.json').read_bytes()).hexdigest(),
              'splits':counts,'image_policy':'Independent copies; EXIF-oriented images physically rotated, re-encoded JPEG quality 95; original data unchanged.'}
    (target/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(manifest,indent=2),flush=True)


if __name__=='__main__':main()

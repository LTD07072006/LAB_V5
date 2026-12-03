import json
from pathlib import Path

val_cache_path = Path('kaggle_outputs/fire_oof_selector_full/oof_selector_results/validation.jsonl')
with open(val_cache_path, 'r', encoding='utf-8-sig') as f:
    for line in f:
        r = json.loads(line)
        if r['image'] in ('val_1131.jpg', 'val_270.jpg', 'val_553.jpg', 'val_276.jpg'):
            cands = r['candidates']
            fulls = [c for c in cands if c['source'] == 'full']
            flips = [c for c in cands if c['source'] == 'flip']
            print(f"{r['image']}:")
            if fulls:
                print(f"  full: pt={[round(x,1) for x in fulls[0]['point']]}, box={[round(x,1) for x in fulls[0]['box']]}")
            if flips:
                print(f"  flip: pt={[round(x,1) for x in flips[0]['point']]}, box={[round(x,1) for x in flips[0]['box']]}")

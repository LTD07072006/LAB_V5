import json
import math
import pandas as pd
import benchmark_v4_tail49_blind as blind
import benchmark_v4_large_error_rescue as rescue
from collect_v4_tail25_bottom_views import OUT
import fix_v4_tail25_rescue as t25

sizes = {r['name']: (r['width'], r['height']) for r in json.loads(
    (blind.infer.DATA / 'val.json').read_text(encoding='utf-8'))}

supplemental = {}
for path in sorted(OUT.glob('*.json')):
    supplemental[path.stem] = json.loads(path.read_text(encoding='utf-8'))

records = t25.validation_records()
records_by_name = {r['image']: r for r in records}

# Load models and tail_risk
state = blind.joblib.load(blind.OUT / 'selector.joblib')
tail_risk = t25.fit_tail_risk(rescue.prepare_fit([r for i in range(3) for r in t25.load(rescue.CACHE / f'oof_fold{i}.jsonl')]))

target_names = ['val_1297.jpg', 'val_239.jpg', 'val_397.jpg', 'val_540.jpg', 'val_568.jpg', 'val_786.jpg', 'val_802.jpg', 'val_902.jpg']
target_records = [records_by_name[name] for name in target_names]

prepared = t25.prepare(target_records, 'val', state['models'], supplemental, tail_risk)

print('=== INSPECTING THE 8 SELECTOR RANKING FAILURE IMAGES ===\n')
for r, options, proposals, gate in prepared:
    img_name = r['image']
    gt = r['gt_px']
    base = r['base']
    base_err = rescue.error(r, base)
    
    print(f"==================================================================")
    print(f"Image: {img_name} | GT: {[round(x,1) for x in gt]} | Base err: {base_err:.1f}px (conf={base['conf']:.2f})")
    print(f"Proposals passed geometry filter: {len(proposals)} / {len(options)}")
    
    for i, p in enumerate(proposals):
        c = p.candidate
        err = rescue.error(r, c)
        move = math.dist(base['point'], c['point'])
        gain_score = p.pair_gain / (60. + abs(p.pair_gain))
        print(f"  [{i}] src={c['source']:<10} | err={err:5.1f}px | move={move:5.1f}px | conf={c['conf']:.2f} | local={p.local} | "
              f"rel_gain={p.relative_gain:+.2f} | pair_gain={p.pair_gain:+.1f} | flip_agrees={p.flip_agrees} | supports={p.supports}")

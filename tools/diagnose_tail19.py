import json
import math
import pandas as pd
import benchmark_v4_tail49_blind as blind
import benchmark_v4_large_error_rescue as rescue
from collect_v4_tail25_bottom_views import OUT, touches_border
import fix_v4_tail25_rescue as t25

sizes = {r['name']: (r['width'], r['height']) for r in json.loads(
    (blind.infer.DATA / 'val.json').read_text(encoding='utf-8'))}

supplemental = {}
for path in sorted(OUT.glob('*.json')):
    supplemental[path.stem] = json.loads(path.read_text(encoding='utf-8'))

records = t25.validation_records()
records_by_name = {r['image']: r for r in records}

df = pd.read_csv('output/v4_tail25_rescue/tail25_results.csv')

print('========================================================================')
print('=== 1. DIAGNOSIS OF 11 GEOMETRIC FILTER LOSS IMAGES ===')
print('========================================================================')
mask_g = (df['candidate_oracle_error_px'] <= 100) & (df['filtered_oracle_error_px'] > 100)
for _, row in df[mask_g].iterrows():
    img_name = row['image']
    r = records_by_name[img_name]
    base = r['base']
    size = sizes[img_name]
    gt = r['gt_px']
    
    cands = [blind.normalized(c) for c in r['candidates']]
    supp = [blind.normalized({**c, 'source': c['source'].replace('tile', 'tile960_', 1) if c['source'].startswith('tile') else c['source']}) for c in supplemental.get(img_name, [])]
    all_cands = cands + supp
    
    best_c = min(all_cands, key=lambda c: math.dist(c['point'], gt))
    dist = math.dist(best_c['point'], gt)
    base_dist = math.dist(base['point'], gt)
    
    h = base['box'][3] - base['box'][1]
    w = base['box'][2] - base['box'][0]
    
    local = rescue.iou(base['box'], best_c['box']) >= 0.25 or (max(0., min(base['box'][2], best_c['box'][2]) - max(base['box'][0], best_c['box'][0])) / max(1., min(w, best_c['box'][2]-best_c['box'][0])) >= 0.50)
    
    flips = [c for c in all_cands if c['source'] == 'flip' and c['conf'] >= 0.25]
    flip = max(flips, key=lambda c: (rescue.area(c['box']), c['conf']), default=None)
    flip_gap = math.dist(base['point'], flip['point']) if flip else None
    remote_allowed = touches_border(base['box'], size[0], size[1]) or (flip_gap is not None and flip_gap > 50.)
    
    cand_h = best_c['box'][3] - best_c['box'][1]
    bottom_ok = (best_c['box'][3] >= base['box'][1] + 0.50*h and base['box'][3] - 0.40*h <= best_c['point'][1] <= base['box'][3] + 0.10*h)
    
    print(f"\nImage: {img_name} | GT: {[round(x,1) for x in gt]} | Base err: {base_dist:.1f}px")
    print(f"  Best cand: {best_c['source']} | err: {dist:.1f}px | conf: {best_c['conf']:.2f} | pt: {[round(p,1) for p in best_c['point']]}")
    print(f"  Base box: {[round(x,1) for x in base['box']]} (w={w:.1f}, h={h:.1f})")
    print(f"  Cand box: {[round(x,1) for x in best_c['box']]} (w={best_c['box'][2]-best_c['box'][0]:.1f}, h={cand_h:.1f})")
    print(f"  Geometry: local={local}, remote_allowed={remote_allowed}, flip_gap={round(flip_gap,1) if flip_gap else 'None'}")
    print(f"  Bottom band: ok={bottom_ok} | cand_y={best_c['point'][1]:.1f} in [{base['box'][3]-0.4*h:.1f}, {base['box'][3]+0.1*h:.1f}]? | cand_bottom={best_c['box'][3]:.1f} >= {base['box'][1]+0.5*h:.1f}?")


print('\n========================================================================')
print('=== 2. DIAGNOSIS OF 8 SELECTOR RANKING FAILURE IMAGES ===')
print('========================================================================')
mask_s = (df['filtered_oracle_error_px'] <= 100) & (df['selected_error_px'] > 100)
for _, row in df[mask_s].iterrows():
    img_name = row['image']
    r = records_by_name[img_name]
    base = r['base']
    gt = r['gt_px']
    base_dist = math.dist(base['point'], gt)
    print(f"\nImage: {img_name} | Base err: {base_dist:.1f}px | Selected err: {row['selected_error_px']:.1f}px ({row['selected_source']}) | Filtered oracle: {row['filtered_oracle_error_px']:.1f}px")

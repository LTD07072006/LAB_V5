import csv

with open('output/v4_bottom_contact/per_image.csv', encoding='utf-8-sig') as f:
    rows = list(csv.DictReader(f))

tail49 = [r for r in rows if r['in_tail49'] == 'True']
ungated25 = [r for r in rows if r['in_ungated25'] == 'True']

print('Tail49 switches in options_768:')
n_sw = 0
for r in tail49:
    s = float(r.get('options_768_shift_px', 0) or 0)
    if s > 0:
        n_sw += 1
        print('  {}: shift={:.1f}px, v4_err={:.1f}, opt768_err={:.1f}'.format(
            r['image'], s, float(r['v4_error_px']), float(r['options_768_error_px'])))
print('Total tail49 switches in options_768: {} / 49'.format(n_sw))

print('\nTail49 switches in options_960:')
n_sw960 = 0
for r in tail49:
    s = float(r.get('options_960_shift_px', 0) or 0)
    if s > 0:
        n_sw960 += 1
        print('  {}: shift={:.1f}px, v4_err={:.1f}, opt960_err={:.1f}'.format(
            r['image'], s, float(r['v4_error_px']), float(r['options_960_error_px'])))
print('Total tail49 switches in options_960: {} / 49'.format(n_sw960))

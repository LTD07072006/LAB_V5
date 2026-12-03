import json
from pathlib import Path

base = Path('D:/LAB/SAM_Experiment/output')

print('========================================================================')
print('=== 1. CONTOUR_CROP (Latest: 2026-11-22 13:57) ===')
print('========================================================================')
p = base / 'contour_crop' / 'heldout_test.json'
if p.exists():
    d = json.loads(p.read_text(encoding='utf-8'))
    print('Policy:', d.get('policy'))
    print('Baseline:', d.get('baseline'))
    print('After:', d.get('after'))
    print('Input box crop:', d.get('input_box_crop'))

print('\n========================================================================')
print('=== 2. GROUND_PLANE_COMPARISON (2026-11-22 13:50) ===')
print('========================================================================')
p = base / 'ground_plane_comparison' / 'heldout_test.json'
if p.exists():
    d = json.loads(p.read_text(encoding='utf-8'))
    print('Description:', d.get('description'))
    for cam_name, cam_data in d.get('cameras', {}).items():
        print(f"  Camera: {cam_name}")
        for k, v in cam_data.items():
            if isinstance(v, dict):
                print(f"    {k}: mean={v.get('mean_m', v.get('mean'))}, median={v.get('median_m', v.get('median'))}, p95={v.get('p95_m', v.get('p95'))}")
            else:
                print(f"    {k}: {v}")

print('\n========================================================================')
print('=== 3. TEMPORAL_BOX_VERIFICATION (2026-11-21 19:41) ===')
print('========================================================================')
p = base / 'temporal_box_verification' / 'heldout_test.json'
if p.exists():
    d = json.loads(p.read_text(encoding='utf-8'))
    print('Summary:', json.dumps(d.get('summary'), indent=2))

print('\n========================================================================')
print('=== 4. CAD_CONTOUR_POSE (2026-11-21 19:09) ===')
print('========================================================================')
p = base / 'cad_contour_pose' / 'heldout_test.json'
if p.exists():
    d = json.loads(p.read_text(encoding='utf-8'))
    print('Settings:', d.get('settings'))
    print('Before:', d.get('before'))
    print('After:', d.get('after'))
    print('Paired:', d.get('paired'))

print('\n========================================================================')
print('=== 5. REPROJECTION_JUMP (2026-11-20 12:54) ===')
print('========================================================================')
p = base / 'reprojection_jump' / 'heldout_test.json'
if p.exists():
    d = json.loads(p.read_text(encoding='utf-8'))
    print('Policy:', d.get('policy'))
    print('Geometry only:', d.get('geometry_only'))
    print('Verified:', d.get('verified'))

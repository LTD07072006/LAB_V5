import json
from pathlib import Path

base = Path('D:/LAB/SAM_Experiment/output')
subdirs = [
    'mesh_stability',
    'reprojection_jump',
    'cad_contour_pose',
    'temporal_box_verification',
    'ground_plane_comparison',
    'contour_crop'
]

print('========================================================================================')
print('=== COMPARING ALL 3D BENCHMARKS IN D:/LAB/SAM_Experiment/output ===')
print('========================================================================================')

for s in subdirs:
    p_heldout = base / s / 'heldout_test.json'
    p_profile = base / s / 'profile.json'
    print(f"\n>>> EXPERIMENT: {s}")
    if p_profile.exists():
        try:
            prof = json.loads(p_profile.read_text(encoding='utf-8'))
            print('  Profile rec:', prof.get('recommended'))
            if 'variants' in prof:
                print('  Variants in profile:', list(prof['variants'].keys()))
        except Exception as e:
            print('  Profile read error:', e)
            
    if p_heldout.exists():
        try:
            hd = json.loads(p_heldout.read_text(encoding='utf-8'))
            print('  Recommended in heldout:', hd.get('recommended'))
            metrics = hd.get('metrics', {})
            for cam in ['camera', 'camera_estimated']:
                if cam in metrics:
                    print(f"  [Camera: {cam}]")
                    for method, vals in metrics[cam].items():
                        m = vals.get('room_mesh', vals)
                        if isinstance(m, dict) and ('mean_m' in m or 'valid' in m):
                            valid = m.get('valid')
                            total = m.get('total')
                            mean_m = m.get('mean_m', 0.0)
                            med_m = m.get('median_m', 0.0)
                            p95_m = m.get('p95_m', 0.0)
                            print(f"    {method:<24} | valid: {valid}/{total} | mean: {mean_m:.4f}m | med: {med_m:.4f}m | p95: {p95_m:.4f}m")
        except Exception as e:
            print('  Heldout read error:', e)

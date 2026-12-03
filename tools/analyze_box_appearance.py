import cv2
import numpy as np
import json
from pathlib import Path

val_cache_path = Path('kaggle_outputs/fire_oof_selector_full/oof_selector_results/validation.jsonl')
val_frozen_path = Path('output/v4_resolution_tile_ablation/hybrid_progress.jsonl')
val_img_dir = Path('D:/LAB/FireGrounder-V3/DDAF_Reproduction/work/data/val/images')

gt_map = {}
cand_map = {}
with open(val_cache_path, 'r', encoding='utf-8-sig') as f:
    for line in f:
        r = json.loads(line)
        gt_map[r['image']] = r['gt_px']
        cand_map[r['image']] = r.get('candidates', [])

v4_map = {}
with open(val_frozen_path, 'r', encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        v4_map[r['image']] = r['full640']

targets = [
    ('TRUE_IN_FLIP', ['val_1181.jpg', 'val_276.jpg', 'val_727.jpg', 'val_939.jpg', 'val_442.jpg', 'val_328.jpg', 'val_1279.jpg']),
    ('TRUE_IN_BASE', ['val_1131.jpg', 'val_270.jpg', 'val_553.jpg'])
]

def analyze_box_appearance(img, box):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    h_img, w_img = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img, x2), min(h_img, y2)
    if x2 <= x1 or y2 <= y1:
        return {}
    patch = img[y1:y2, x1:x2]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    
    fire_pixels = ((h < 35) | (h > 170)) & (s > 50) & (v > 100)
    warm_ratio = float(fire_pixels.mean())
    mean_val = float(v.mean() / 255.0)
    max_val = float(v.max() / 255.0)
    mean_sat = float(s.mean() / 255.0)
    
    b, g, r = cv2.split(patch.astype(np.float32) / 255.0)
    chroma = np.maximum(0.0, r - np.maximum(g, b))
    mean_chroma = float(chroma.mean())
    max_chroma = float(chroma.max())
    
    return {
        'warm_ratio': warm_ratio,
        'mean_val': mean_val,
        'max_val': max_val,
        'mean_sat': mean_sat,
        'mean_chroma': mean_chroma,
        'max_chroma': max_chroma,
        'area': (x2 - x1) * (y2 - y1)
    }

for group_name, imgs in targets:
    print(f"\n=================== {group_name} ===================")
    for name in imgs:
        img = cv2.imread(str(val_img_dir / name))
        if img is None:
            continue
        v4_entry = v4_map[name]
        base_box = v4_entry['box']
        
        cands = cand_map.get(name, [])
        flips = [c for c in cands if c.get('source') == 'flip']
        flip_box = flips[0]['box'] if flips else None
        
        app_base = analyze_box_appearance(img, base_box)
        app_flip = analyze_box_appearance(img, flip_box) if flip_box else {}
        
        print(f"\nImage: {name} | GT: {gt_map[name]}")
        print(f"  BASE (box={[round(x,1) for x in base_box]}): warm={app_base.get('warm_ratio',0):.2f}, chroma={app_base.get('mean_chroma',0):.2f}, area={app_base.get('area',0)}, conf={v4_entry['conf']:.2f}, kp={v4_entry.get('kp_conf', v4_entry.get('kp')):.2f}")
        if flips:
            print(f"  FLIP (box={[round(x,1) for x in flip_box]}): warm={app_flip.get('warm_ratio',0):.2f}, chroma={app_flip.get('mean_chroma',0):.2f}, area={app_flip.get('area',0)}, conf={flips[0]['conf']:.2f}, kp={flips[0].get('kp_conf', flips[0].get('kp')):.2f}")

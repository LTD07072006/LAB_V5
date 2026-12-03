import json
import joblib
import cv2
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, 'tools')
import v4_pairwise_verifier as v

# Load model
model_path = Path('output/v4_research_rescue/pairwise_verifier.joblib')
state = joblib.load(model_path)
geom_model = state['variants']['geometry']['model']
policy = state['variants']['geometry']['lock']['policy']

from evaluate_unified_verifier import inputs
cache = v.CACHE / 'validation.jsonl'
frozen, raw = inputs(cache)
val_img_dir = v.DATA / 'val/images'

targets = ['val_1181.jpg', 'val_1112.jpg', 'val_276.jpg', 'val_727.jpg', 'val_939.jpg', 'val_442.jpg']

print(f"P0 Geometry Policy: {policy}")

for name in targets:
    img = cv2.imread(str(val_img_dir / name))
    base = frozen[name]
    pool = raw[name]
    pairs = v.pair_features(img, base, pool)
    scores = v.score(pairs, geom_model)
    gain, damage, correct = scores
    
    print(f"\n=== {name} (base conf={base.confidence:.2f}, kp={base.keypoint_confidence:.2f}) ===")
    for i, opt in enumerate(pairs.options):
        # Only print candidates with high gain or near GT
        if gain[i] > 10.0 or damage[i] < 0.30 or opt.source in ('full', 'flip', 'tile2', 'tile3'):
            print(f"  [{i}] src={opt.source:<6} | conf={opt.confidence:.2f} | kp={opt.keypoint_confidence:.2f} | gain={gain[i]:+6.1f} | damage={damage[i]:.3f} | correct={correct[i]:.3f} | feasible={(gain[i]>=policy['gain'] and damage[i]<=policy['damage'] and correct[i]>=policy['correct'])}")

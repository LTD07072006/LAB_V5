import json
import math
from pathlib import Path
import sys
sys.path.insert(0, 'tools')
import v4_pairwise_verifier as v
from evaluate_unified_verifier import inputs, label_inputs

cache = v.CACHE / 'validation.jsonl'
frozen, raw = inputs(cache)
labels = label_inputs(cache)

target_images = {
    'val_1094.jpg', 'val_1181.jpg', 'val_194.jpg', 'val_276.jpg', 
    'val_337.jpg', 'val_500.jpg', 'val_1189.jpg', 'val_489.jpg'
}

for name in target_images:
    base = frozen[name]
    gt = labels[name][0]
    b_err = math.dist(base.point, gt) if gt else None
    print(f"{name}: base_pt={base.point}, b_err={b_err:.1f}px, conf={base.confidence:.3f}, kp_conf={base.keypoint_confidence:.3f}, box={[round(x,1) for x in base.box]}")

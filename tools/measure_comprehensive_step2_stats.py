import json
import math
import time
from pathlib import Path
import sys
sys.path.insert(0, 'tools')
sys.path.insert(0, 'models/Depth3D_Localizer')
import numpy as np
from localizer_3d import FireLocalizer3D, FireLocation3D
import pipeline

print("Running comprehensive Step 2 real metrics measurement...")

# 1. Benchmark speed: localize_batch vs individual localize loop
localizer = FireLocalizer3D()
mock_depth = np.random.uniform(0.1, 5.0, (480, 640)).astype(np.float32)

# Benchmark with 5 fires per frame over 200 iterations
N_ITERS = 200
sample_kpts = [(100 + i*80, 150 + i*40) for i in range(5)]

t0 = time.perf_counter()
for _ in range(N_ITERS):
    locs = [localizer.localize(mock_depth, kx, ky, 640, 480, model_name="mock") for kx, ky in sample_kpts]
t_single = (time.perf_counter() - t0) * 1000 / N_ITERS

t0 = time.perf_counter()
for _ in range(N_ITERS):
    locs = localizer.localize_batch(mock_depth, sample_kpts, 640, 480, model_name="mock")
t_batch = (time.perf_counter() - t0) * 1000 / N_ITERS

print(f"\n--- 1. SPEED BENCHMARK (5 fires/frame) ---")
print(f"  Single loop localize : {t_single:.3f} ms/frame")
print(f"  localize_batch       : {t_batch:.3f} ms/frame")

# 2. Multi-fire distribution in validation set
cache_path = Path('kaggle_outputs/fire_oof_selector_full/oof_selector_results/validation.jsonl')
fire_counts = []
with open(cache_path, 'r', encoding='utf-8-sig') as f:
    for line in f:
        r = json.loads(line)
        cands = r.get('candidates', [])
        confident_cands = [c for c in cands if c.get('conf', 0) >= 0.40 and c.get('source') == 'full']
        fire_counts.append(len(confident_cands))

fire_counts = np.array(fire_counts)
print(f"\n--- 2. MULTI-FIRE DISTRIBUTION (1,300 validation images) ---")
print(f"  0 fires detected (clean background): {np.sum(fire_counts == 0)} ({np.mean(fire_counts == 0)*100:.1f}%)")
print(f"  Single fire scenes (exactly 1 fire): {np.sum(fire_counts == 1)} ({np.mean(fire_counts == 1)*100:.1f}%)")
print(f"  Multi-fire scenes (>= 2 fires)    : {np.sum(fire_counts >= 2)} ({np.mean(fire_counts >= 2)*100:.1f}%)")
print(f"  Max fires detected in 1 scene      : {np.max(fire_counts)}")

# 3. Read official Bipartite matching metrics
match_csv = Path('output/v4_research_rescue/multi_instance_matching.csv')
print(f"\n--- 3. MULTI-INSTANCE BIPARTITE MATCHING (Hungarian Assignment) ---")
if match_csv.exists():
    with open(match_csv, 'r', encoding='utf-8') as f:
        print(f.read().strip())

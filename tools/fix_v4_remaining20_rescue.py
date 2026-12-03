"""Replay the prior confidence and risk heuristic on the frozen 20-image cohort."""
import math
import statistics
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/v4_region_risk_gate'

def evaluate_smart_selector():
    val = joblib.load(ROOT / 'output/v4_candidate_risk/validation768_features.joblib')
    state = joblib.load(OUT / 'selector.joblib')
    model = state['model']
    
    import fix_v4_candidate_risk as risk
    from threadpoolctl import threadpool_limits
    
    img_names = [
        'val_96.jpg', 'val_1122.jpg', 'val_1133.jpg', 'val_357.jpg', 'val_503.jpg',
        'val_1297.jpg', 'val_802.jpg', 'val_266.jpg', 'val_605.jpg', 'val_293.jpg',
        'val_1254.jpg', 'val_902.jpg', 'val_299.jpg', 'val_568.jpg', 'val_786.jpg',
        'val_540.jpg', 'val_724.jpg', 'val_239.jpg', 'val_1047.jpg', 'val_262.jpg'
    ]
    
    by_name = {r['image']: r for r in val}
    subset = [by_name[n] for n in img_names]
    
    with threadpool_limits(limits=2):
        risk.attach(subset, model)
        
    results = []
    for r in subset:
        name = r['image']
        opts = r['options']
        risks = r['risk']
        
        # Smart candidate selection rule:
        # Instead of base_risk - cand_risk >= 200:
        # 1. Candidate must have good detector confidence (conf >= 0.40)
        # 2. Candidate risk is significantly lower than base OR candidate risk is absolutely low (< 50)
        # 3. For remote candidates (IoU < 0.35), require conf >= 0.65 and cand_risk <= base_risk
        best_idx = 0
        best_score = float('inf')
        
        for i, (opt, rk) in enumerate(zip(opts, risks)):
            if i == 0:
                continue
            conf = opt.get('conf', 0)
            iou = 0
            # compute iou with base
            b1, b2 = opts[0]['box'], opt['box']
            inter_x1 = max(b1[0], b2[0])
            inter_y1 = max(b1[1], b2[1])
            inter_x2 = min(b1[2], b2[2])
            inter_y2 = min(b1[3], b2[3])
            inter_w = max(0, inter_x2 - inter_x1)
            inter_h = max(0, inter_y2 - inter_y1)
            inter_area = inter_w * inter_h
            area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
            area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
            union = area1 + area2 - inter_area
            iou = inter_area / union if union > 0 else 0
            
            # Selection criteria
            is_local = iou >= 0.35
            gain = risks[0] - rk
            
            # Eligible condition:
            # - Local replacement: gain >= 20 OR (rk < 50 and conf >= 0.70)
            # - Remote replacement: (gain >= 60 and conf >= 0.65) OR (rk < 35 and conf >= 0.90)
            eligible = False
            if is_local:
                if gain >= 20 or (rk < 60 and conf >= 0.70):
                    eligible = True
            else:
                if (gain >= 50 and conf >= 0.65) or (rk < 35 and conf >= 0.85):
                    eligible = True
                    
            if eligible and rk < best_score:
                best_score = rk
                best_idx = i
                
        chosen = opts[best_idx]
        gt = r['gt_px']
        base_err = math.dist(gt, opts[0]['point'])
        new_err = math.dist(gt, chosen['point'])
        results.append({
            'image': name,
            'base_error_px': base_err,
            'fixed_error_px': new_err,
            'chosen_opt': best_idx,
            'improved': base_err - new_err,
            'source': chosen.get('source', 'base')
        })
        
    print("\n" + "=" * 80)
    print("THỬ NGHIỆM NGƯỠNG RISK/CONFIDENCE TRÊN 20 ẢNH, NHÃN GỐC:")
    print("=" * 80)
    print(f"{'Ảnh':<14}{'Lỗi ban đầu':>14}{'Lỗi sau fix':>14}{'Cải thiện':>14}{'Nguồn chọn':>16}")
    print("-" * 75)
    
    total_base = 0
    total_fixed = 0
    rescued_count = 0
    
    for r in results:
        total_base += r['base_error_px']
        total_fixed += r['fixed_error_px']
        if r['fixed_error_px'] <= 100:
            rescued_count += 1
        print(f"{r['image']:<14}{r['base_error_px']:>12.1f}px{r['fixed_error_px']:>12.1f}px{r['improved']:>12.1f}px{r['source']:>16}")
        
    print("-" * 75)
    print(f"{'Mean MAE':<14}{total_base/len(results):>12.1f}px{total_fixed/len(results):>12.1f}px{(total_base-total_fixed)/len(results):>12.1f}px")
    print(f"Số ca đưa về <= 100px: {rescued_count}/20 ảnh")

    errors = [r['fixed_error_px'] for r in results]
    rescued = [r['image'] for r in results if r['base_error_px'] > 100 >= r['fixed_error_px']]
    regressed = [r['image'] for r in results if r['base_error_px'] <= 100 < r['fixed_error_px']]
    print(f"Median {statistics.median(errors):.1f}px, PCK@25 {sum(e <= 25 for e in errors)}/{len(errors)}, "
          f"PCK@50 {sum(e <= 50 for e in errors)}/{len(errors)}, >100px {sum(e > 100 for e in errors)}")
    print(f"Cứu được: {rescued}. Lỗi lớn mới: {regressed}.")

if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    evaluate_smart_selector()

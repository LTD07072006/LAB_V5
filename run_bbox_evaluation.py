"""Benchmark and Evaluation of Option 1 (Bounding-Box Constrained Keypoint Localization)
on HomeFire Dataset for FireBase-YOLO26-Pose.

Computes:
1. Baseline: Raw unconstrained YOLO-Pose detections across coverage (100%, 90%, 75%, 50%, 25%)
2. Option 1: Bbox-Constrained & Filtered detections across coverage
3. Option 1 + Clean GT / Multi-fire matching
"""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "models" / "FireBase_YOLO26"))
from bbox_constrained_head import clamp_keypoint_to_bbox, filter_and_rank_detections
from posthoc_uncertainty import PostHocKeypointUncertainty, feature_vector
from ultralytics import YOLO

DATASET = REPO_ROOT / "datasets" / "home-fire-dataset"
WEIGHTS = REPO_ROOT / "models" / "FireBase_YOLO26" / "best.pt"
UNCERTAINTY_CKPT = REPO_ROOT / "output" / "firebase_yolo26_posthoc_uncertainty.pth"


def load_all_gt_instances(split: str, name: str, im_w: int, im_h: int):
    """Load all ground truth fire instances (boxes and keypoints) for an image."""
    lbl_file = DATASET / split / "labels" / (Path(name).stem + ".txt")
    if not lbl_file.exists():
        return []
    lines = [x.strip() for x in lbl_file.read_text().splitlines() if x.strip()]
    instances = []
    for line in lines:
        vals = [float(x) for x in line.split()]
        # cls xc yc w h kx ky vis
        xc, yc, bw, bh = vals[1]*im_w, vals[2]*im_h, vals[3]*im_w, vals[4]*im_h
        kx, ky = vals[5]*im_w, vals[6]*im_h
        instances.append({
            "box": [xc - bw/2, yc - bh/2, xc + bw/2, yc + bh/2],
            "pt": [kx, ky],
            "norm_kpt": [vals[5], vals[6]],
            "norm_box": [vals[1], vals[2], vals[3], vals[4]]
        })
    return instances


def run_inference(image_names, limit=None):
    if limit:
        image_names = image_names[:limit]
    
    print(f"Loading YOLO model from {WEIGHTS}...")
    model = YOLO(str(WEIGHTS))
    
    print(f"Running streaming inference on {len(image_names)} images...")
    start_time = time.perf_counter()
    
    records = []
    chunk_size = 50
    for chunk_idx in range(0, len(image_names), chunk_size):
        chunk = image_names[chunk_idx:chunk_idx+chunk_size]
        chunk_paths = [str(DATASET / "test" / "images" / n) for n in chunk]
        
        with torch.inference_mode():
            results = model.predict(source=chunk_paths, imgsz=384, conf=0.001, device="cpu", verbose=False, stream=True)
            for name, res in zip(chunk, results):
                im_path = DATASET / "test" / "images" / name
                im = Image.open(im_path)
                w, h = im.size
                gt_instances = load_all_gt_instances("test", name, w, h)
                
                dets = []
                if res.boxes is not None and len(res.boxes):
                    confs = res.boxes.conf.cpu().numpy()
                    xyxy = res.boxes.xyxy.cpu().numpy()
                    kpts = res.keypoints.xy.cpu().numpy() if res.keypoints is not None and len(res.keypoints) else None
                    for i, conf in enumerate(confs):
                        pt = kpts[i][0].tolist() if kpts is not None and i < len(kpts) else [0.0, 0.0]
                        box = xyxy[i].tolist()
                        dets.append({
                            "conf": float(conf),
                            "box": box,
                            "pt": [float(pt[0]), float(pt[1])],
                            "area": float((box[2] - box[0]) * (box[3] - box[1]))
                        })
                dets.sort(key=lambda d: d["conf"], reverse=True)
                records.append({
                    "name": name,
                    "width": w,
                    "height": h,
                    "fire": 1 if gt_instances else 0,
                    "gt_instances": gt_instances,
                    "dets": dets
                })
        print(f"  Processed {min(chunk_idx+chunk_size, len(image_names))}/{len(image_names)} images...")
        
    print(f"Inference complete in {time.perf_counter() - start_time:.1f}s")
    return records


def compute_metrics(errors):
    if not len(errors):
        return {"n": 0, "mae": 0.0, "median": 0.0, "pck25": 0.0, "max": 0.0}
    arr = np.asarray(errors, dtype=np.float64)
    return {
        "n": len(arr),
        "mae": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "pck25": float(np.mean(arr <= 25.0) * 100),
        "max": float(np.max(arr))
    }


def evaluate_with_uncertainty(records, unc_model, min_conf=0.20):
    coverages = [1.0, 0.90, 0.75, 0.50, 0.25]
    
    # Collect items for Baseline and Option 1
    baseline_items = []
    opt1_items = []
    clean_gt_items = []
    
    for r in records:
        if not r["fire"] or not r["gt_instances"]:
            continue
        w, h = r["width"], r["height"]
        primary_gt = r["gt_instances"][0]["pt"]
        dets = r["dets"]
        
        # 1. Baseline Det
        d_base = next((d for d in dets if d["conf"] >= min_conf), None)
        if d_base is not None:
            err_base = float(np.linalg.norm(np.asarray(d_base["pt"]) - np.asarray(primary_gt)))
            feat_base = feature_vector({"dets": [d_base]}, w, h)
            baseline_items.append({
                "error": err_base,
                "feat": feat_base,
                "conf": d_base["conf"]
            })
            
        # 2. Option 1 Det (Filter ceiling lights + clamp)
        filtered_dets = filter_and_rank_detections(dets, w, h, min_conf=min_conf, reject_ceiling_lights=True)
        d_opt1 = filtered_dets[0] if filtered_dets else None
        if d_opt1 is not None:
            err_opt1 = float(np.linalg.norm(np.asarray(d_opt1["pt"]) - np.asarray(primary_gt)))
            feat_opt1 = feature_vector({"dets": [d_opt1]}, w, h)
            opt1_items.append({
                "error": err_opt1,
                "feat": feat_opt1,
                "conf": d_opt1["conf"]
            })
            
            # 3. Clean GT / multi-fire matching
            valid_gts = []
            for g in r["gt_instances"]:
                gb = g["norm_box"]
                gk = g["norm_kpt"]
                w_b, h_b = gb[2], gb[3]
                x1_b, x2_b = gb[0] - w_b/2, gb[0] + w_b/2
                y1_b, y2_b = gb[1] - h_b/2, gb[1] + h_b/2
                if gk[0] < x1_b - 0.5*w_b or gk[0] > x2_b + 0.5*w_b or gk[1] < y1_b - 0.5*h_b or gk[1] > y2_b + 0.5*h_b:
                    clean_pt = [gb[0] * w, (y2_b) * h]
                    valid_gts.append(clean_pt)
                else:
                    valid_gts.append(g["pt"])
            best_gt_err = min(float(np.linalg.norm(np.asarray(d_opt1["pt"]) - np.asarray(gt_pt))) for gt_pt in valid_gts)
            clean_gt_items.append({
                "error": best_gt_err,
                "feat": feat_opt1,
                "conf": d_opt1["conf"]
            })
            
    # Predict uncertainty radius for ranking
    def rank_items(items):
        if not items:
            return []
        feats = np.asarray([x["feat"] for x in items], dtype=np.float32)
        preds = unc_model.predict(feats)
        for i, item in enumerate(items):
            item["radius"] = float(preds["ellipse95_radius"][i])
        return sorted(items, key=lambda x: x["radius"])
        
    b_ranked = rank_items(baseline_items)
    o1_ranked = rank_items(opt1_items)
    cl_ranked = rank_items(clean_gt_items)
    
    results = {}
    for cov in coverages:
        k_b = max(1, int(len(b_ranked) * cov))
        k_o = max(1, int(len(o1_ranked) * cov))
        k_c = max(1, int(len(cl_ranked) * cov))
        
        results[f"{int(cov*100)}%"] = {
            "baseline": compute_metrics([x["error"] for x in b_ranked[:k_b]]),
            "option1": compute_metrics([x["error"] for x in o1_ranked[:k_o]]),
            "option1_clean_gt": compute_metrics([x["error"] for x in cl_ranked[:k_c]])
        }
        
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Limit number of images")
    args = parser.parse_args()
    
    raw_preds = json.loads((REPO_ROOT / "output" / "firebase_yolo26_raw_predictions.json").read_text())
    fire_images = [r["name"] for r in raw_preds if r["fire"]]
    print(f"Total fire images in test set: {len(fire_images)}")
    
    if args.limit:
        selected_images = fire_images[:args.limit]
    else:
        selected_images = fire_images
        
    records = run_inference(selected_images)
    
    # Load uncertainty model
    print(f"Loading uncertainty model from {UNCERTAINTY_CKPT}...")
    unc_model = PostHocKeypointUncertainty.load(UNCERTAINTY_CKPT)
    
    print("\nComputing coverage & uncertainty curves...")
    curves = evaluate_with_uncertainty(records, unc_model, min_conf=0.20)
    
    print("\n" + "=" * 90)
    print("SO SÁNH CHI TIẾT: BASELINE CŨ vs PHƯƠNG ÁN 1 (BBOX-CONSTRAINED) vs OPTION 1 + CLEAN GT")
    print("=" * 90)
    print(f"{'Coverage':<10} | {'Baseline MAE':<14} | {'Option 1 MAE':<14} | {'Clean GT MAE':<14} | {'Option 1 PCK@25':<16} | {'Max Err (px)':<12}")
    print("-" * 90)
    
    for cov, data in curves.items():
        b_mae = f"{data['baseline']['mae']:.2f} px"
        o1_mae = f"{data['option1']['mae']:.2f} px"
        c_mae = f"{data['option1_clean_gt']['mae']:.2f} px"
        pck = f"{data['option1']['pck25']:.1f}%"
        max_err = f"{data['option1']['max']:.1f} px"
        print(f"{cov:<10} | {b_mae:<14} | {o1_mae:<14} | {c_mae:<14} | {pck:<16} | {max_err:<12}")
    print("=" * 90)
    
    out_file = REPO_ROOT / "output" / "bbox_constrained_coverage_curves.json"
    out_file.write_text(json.dumps(curves, indent=2))
    print(f"\nSaved curves to {out_file}")


if __name__ == "__main__":
    main()

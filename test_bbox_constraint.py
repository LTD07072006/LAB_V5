import sys
import json
from pathlib import Path
import numpy as np
from PIL import Image

REPO_ROOT = Path("D:/LAB/FireGrounder-V3")
sys.path.insert(0, str(REPO_ROOT / "models" / "FireBase_YOLO26"))
from bbox_constrained_head import clamp_keypoint_to_bbox, filter_and_rank_detections
from ultralytics import YOLO

weights = REPO_ROOT / "models" / "FireBase_YOLO26" / "best.pt"
dataset = REPO_ROOT / "datasets" / "home-fire-dataset"
model = YOLO(str(weights))

def run_evaluation(image_names, desc="Evaluation"):
    print(f"\n--- {desc} (count={len(image_names)}) ---")
    raw_errors = []
    constrained_errors = []
    
    # Process images
    image_paths = [dataset / "test" / "images" / n for n in image_names]
    results = model.predict(source=image_paths, imgsz=384, conf=0.001, device="cpu", verbose=False)
    
    for name, res in zip(image_names, results):
        lbl_file = dataset / "test" / "labels" / (Path(name).stem + ".txt")
        if not lbl_file.exists():
            continue
        im = Image.open(dataset / "test" / "images" / name)
        w, h = im.size
        
        # Load GT
        lines = [x.strip() for x in lbl_file.read_text().splitlines() if x.strip()]
        if not lines:
            continue
        vals = lines[0].split()
        gt = [float(vals[5]) * w, float(vals[6]) * h]
        
        # Extract detections with boxes
        dets = []
        if res.boxes is not None and len(res.boxes):
            confs = res.boxes.conf.cpu().numpy()
            xyxy = res.boxes.xyxy.cpu().numpy()
            kpts = res.keypoints.xy.cpu().numpy() if res.keypoints is not None and len(res.keypoints) else None
            for i, conf in enumerate(confs):
                pt = kpts[i][0].tolist() if kpts is not None and i < len(kpts) else [0.0, 0.0]
                box = xyxy[i].tolist()
                dets.append({"conf": float(conf), "box": box, "pt": [float(pt[0]), float(pt[1])]})
        dets.sort(key=lambda d: d["conf"], reverse=True)
        
        # Old baseline: blind dets[0] at conf >= 0.20
        d_old = next((d for d in dets if d["conf"] >= 0.20), None)
        if d_old is not None:
            err_old = float(np.linalg.norm(np.asarray(d_old["pt"]) - np.asarray(gt)))
            raw_errors.append(err_old)
        
        # Option 1: Bbox-Constrained & Filtered ranking
        filtered_dets = filter_and_rank_detections(dets, w, h, min_conf=0.20, reject_ceiling_lights=True)
        d_new = filtered_dets[0] if filtered_dets else None
        if d_new is not None:
            err_new = float(np.linalg.norm(np.asarray(d_new["pt"]) - np.asarray(gt)))
            constrained_errors.append(err_new)
            
    r_errs = np.asarray(raw_errors)
    c_errs = np.asarray(constrained_errors)
    
    if len(r_errs):
        print(f"OLD BASELINE:  count={len(r_errs)} | MAE={r_errs.mean():.2f} px | Median={np.median(r_errs):.2f} px | Max={r_errs.max():.2f} px | PCK@25={np.mean(r_errs<=25)*100:.1f}%")
    if len(c_errs):
        print(f"OPTION 1 BBOX: count={len(c_errs)} | MAE={c_errs.mean():.2f} px | Median={np.median(c_errs):.2f} px | Max={c_errs.max():.2f} px | PCK@25={np.mean(c_errs<=25)*100:.1f}%")

if __name__ == "__main__":
    # 1. Test specifically on the worst outliers that previously broke the MAE
    worst_outliers = ["test_1288.jpg", "test_1235.jpg", "test_409.jpg", "test_36.jpg", "test_1100.jpg"]
    run_evaluation(worst_outliers, desc="TOP WORST OUTLIERS EVALUATION")
    
    # 2. Test on a random 40-image test slice to see general impact
    dataset = REPO_ROOT / "datasets" / "home-fire-dataset"
    all_test_imgs = [p.name for p in (dataset / "test" / "images").glob("*.jpg")]
    slice_40 = all_test_imgs[:40]
    run_evaluation(slice_40, desc="40-IMAGE RANDOM TEST SLICE EVALUATION")

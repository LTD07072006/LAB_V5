"""Export Ground Truth YOLO-pose label files into the repository dataset."""
from pathlib import Path
import numpy as np

DATASET_ROOT = Path("D:/LAB/FireGrounder-V3/datasets/home-fire-dataset")
CACHE_DIR = Path("D:/LAB/FireGrounder-V3/datasets/dataset_fire_pose/labels")

def export_split(split_name: str):
    cache_path = CACHE_DIR / f"{split_name}.cache"
    if not cache_path.exists():
        print(f"Cache not found: {cache_path}")
        return
    data = np.load(cache_path, allow_pickle=True).item()
    labels = data["labels"]
    out_dir = DATASET_ROOT / split_name / "labels_pose"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    count_written = 0
    count_fire = 0
    for item in labels:
        im_name = Path(item["im_file"]).name
        txt_name = Path(im_name).stem + ".txt"
        out_file = out_dir / txt_name
        
        lines = []
        bboxes = item.get("bboxes", [])
        keypoints = item.get("keypoints", [])
        classes = item.get("cls", [])
        
        if len(bboxes) > 0 and len(keypoints) > 0:
            count_fire += 1
            for i in range(len(bboxes)):
                cls_id = int(classes[i][0]) if len(classes) > i and len(classes[i]) > 0 else 0
                xc, yc, w, h = bboxes[i]
                if i < len(keypoints) and len(keypoints[i]) > 0:
                    kx, ky = keypoints[i][0][:2]
                    vis = int(keypoints[i][0][2]) if len(keypoints[i][0]) > 2 else 2
                else:
                    kx, ky, vis = xc, yc + h / 2.0, 1
                lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f} {kx:.6f} {ky:.6f} {vis}")
        
        out_file.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        count_written += 1
        
    print(f"[{split_name}] Exported {count_written} label files to {out_dir} ({count_fire} with fire)")

if __name__ == "__main__":
    for s in ["train", "val", "test"]:
        export_split(s)
    
    # Also write a clean dataset yaml file
    yaml_content = f"""path: {DATASET_ROOT.as_posix()}
train: train/images
val: val/images
test: test/images

# Keypoint shape: 1 keypoint (BASE of fire), 2 coordinates (x, y)
kpt_shape: [1, 2]
flip_idx: []

names:
  0: fire
"""
    yaml_file = DATASET_ROOT / "fire_base_pose.yaml"
    yaml_file.write_text(yaml_content, encoding="utf-8")
    print(f"Saved dataset yaml to {yaml_file}")

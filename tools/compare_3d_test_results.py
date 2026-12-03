import json
from pathlib import Path

old_p = Path("D:/LAB/SAM_Experiment/output/mesh_stability/test_inference.json")
new_p = Path("D:/LAB/FireGrounder-V3/output/v4_v7_3d_test/test_inference_768.json")

old_d = json.loads(old_p.read_text(encoding="utf-8"))
new_d = json.loads(new_p.read_text(encoding="utf-8"))

print("=== DETECTOR SUMMARY (144 frames: 92 visible, 52 non-visible) ===")
print(f"Old V4 (640px): {old_d['detector']}")
print(f"New V4 (768px): {new_d['detector']}")

def show_metrics(label, m):
    if not m:
        print(f"  {label:<24}: N/A")
        return
    print(
        f"  {label:<24}: valid={m['valid']:>2}/{m['total']} ({m['coverage']*100:5.1f}%) | "
        f"mean={m['mean_m']:.3f}m | med={m['median_m']:.3f}m | p95={m['p95_m']:.3f}m | "
        f"<=50cm={m['within_50cm_of_total']*100:5.1f}%"
    )

for cam_key in ("camera", "camera_estimated"):
    print(f"\n=== 3D METRICS [{cam_key}] -> all_visible ===")
    om = old_d["metrics"].get(cam_key, {}).get("v4_pixel", {}).get("all_visible", {})
    nm = new_d["metrics"].get(cam_key, {}).get("v4_pixel", {}).get("all_visible", {})
    for method in ("room_mesh", "visible_support", "floor_plane"):
        show_metrics(f"Old 640 [{method}]", om.get(method))
        show_metrics(f"New 768 [{method}]", nm.get(method))
    if "corrected_mesh" in om:
        show_metrics("Old 640 [corrected]", om.get("corrected_mesh"))
    if "stabilized_mesh" in om:
        show_metrics("Old 640 [stabilized]", om.get("stabilized_mesh"))

    gm = new_d["metrics"].get(cam_key, {}).get("gt_pixel", {}).get("all_visible", {})
    if "room_mesh" in gm:
        show_metrics("GT Oracle [room_mesh]", gm.get("room_mesh"))

# Check 2D pixel error on the 92 visible frames if available
for tag, d in [("Old 640", old_d), ("New 768", new_d)]:
    errs_2d = []
    for s in d.get("samples", []):
        if s.get("visible") and s.get("pixel_error_px") is not None:
            errs_2d.append(s["pixel_error_px"])
    if errs_2d:
        import numpy as np
        a = np.asarray(errs_2d)
        print(f"\n2D pixel error ({tag}, n={len(a)}): mean={a.mean():.2f}px, med={np.median(a):.2f}px, p95={np.percentile(a,95):.2f}px")

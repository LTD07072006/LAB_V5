import json
from pathlib import Path

base_dir = Path("output/kaggle_run4_v7_results/runs")

print("=== GOLD-200 BENCHMARK COMPARISON (with Fire Guard) ===")
for label, p in [
    ("1. BASELINE", base_dir / "benchmark_baseline_best.json"),
    ("2. V3 (Primary)", base_dir / "benchmark_v3_best.json"),
    ("3. V4 (Targeted + 350 FASDD_CV)", base_dir / "v4_targeted/gold_standard_benchmark.json"),
]:
    d = json.loads(p.read_text(encoding="utf-8"))
    det = d["evaluated"]
    tot = det + d["skipped"]
    print(
        f"{label:<33} | MAE={d['mae_px']:6.2f}px | Med={d['median_px']:5.2f}px | "
        f"PCK@5={d['pck5']:5.1f}% | PCK@10={d['pck10']:5.1f}% | PCK@25={d['pck25']:5.1f}% | "
        f"PCK@50={d['pck50']:5.1f}% | Recall={det}/{tot} ({d['recall_pct']:.1f}%) | "
        f"CleanMAE={d['clean_mae']:5.2f}px"
    )

print("\n=== V4 TARGETED VAL METRICS (val & test splits) ===")
vm = json.loads((base_dir / "v4_targeted/val_metrics.json").read_text(encoding="utf-8"))
print(json.dumps(vm, indent=2))

print("\n=== LAST 5 EPOCHS (results.csv) ===")
lines = (base_dir / "v4_targeted/results.csv").read_text(encoding="utf-8").splitlines()
print(lines[0])
for l in lines[-5:]:
    print(l)

# Test 3 hard FP images if ultralytics is installed
fp_imgs = ["test_418.jpg", "test_888.jpg", "test_99.jpg"]
img_dir = Path("DDAF_Reproduction/work/data/test/images")
if img_dir.is_dir():
    try:
        from ultralytics import YOLO
        import ultralytics.nn.modules as modules
        import ultralytics.nn.modules.head as head
        if not hasattr(head, "Pose26") and hasattr(head, "Pose"):
            head.Pose26 = head.Pose
        if not hasattr(modules, "Pose26") and hasattr(head, "Pose"):
            modules.Pose26 = head.Pose

        models = {
            "baseline": YOLO("kaggle_push/bundle/baseline_best.pt"),
            "v3": YOLO("kaggle_push/bundle/v3_best.pt"),
            "v4_targeted": YOLO(str(base_dir / "v4_targeted/weights/best.pt")),
        }
        print("\n=== FALSE POSITIVE CHECK ON TARGET IMAGES (conf >= 0.05) ===")
        for im_name in fp_imgs:
            im_p = img_dir / im_name
            if not im_p.is_file():
                continue
            row_str = [f"{im_name:<12}"]
            for m_name, m in models.items():
                imgsz = 640 if m_name == "baseline" else 768
                res = m.predict(str(im_p), conf=0.05, imgsz=imgsz, verbose=False)[0]
                max_c = float(res.boxes.conf.max()) if (res.boxes is not None and len(res.boxes) > 0) else 0.0
                n_b = len(res.boxes) if res.boxes is not None else 0
                row_str.append(f"{m_name}: max_conf={max_c:.3f} (n={n_b})")
            print(" | ".join(row_str))
    except Exception as e:
        print(f"\n[warn] Could not run FP check: {e}")

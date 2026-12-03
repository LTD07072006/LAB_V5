import json
import zipfile
from pathlib import Path

import numpy as np

R1 = Path("kaggle_push/final/runs")
R2 = Path("kaggle_push/final2/runs")
OUT = Path("output")
OUT.mkdir(exist_ok=True)

gold = {g["filename"]: g for g in json.loads(
    zipfile.ZipFile("yolo_pose_primary_labels_all6500.zip")
    .read("gold_standard_test_100.json"))["records"]}
meta = json.load(open("datasets/home-fire-dataset/dataset_labels.json", encoding="utf-8"))
by = {Path(r["image_path"].replace("\\", "/")).name: r for r in meta}

preds = {
    "baseline": {r["image"]: r["error_px"]
                 for r in json.loads((R2 / "benchmark_baseline_best.json").read_text())["per_image"]},
    "run1_35ep": {r["image"]: r["error_px"]
                  for r in json.loads((R1 / "primary_v1/gold_standard_benchmark.json").read_text())["per_image"]},
    "run2_60ep": {r["image"]: r["error_px"]
                  for r in json.loads((R2 / "primary_v1/gold_standard_benchmark.json").read_text())["per_image"]},
}

setA = [n for n in gold if len([b for b in by[n].get("boxes", []) if b.get("cls_id") == 0]) == 1]
setB = [n for n in gold if len(by[n].get("boxes", [])) == 1]
sets = {"ALL (100)": sorted(gold), "A. 1 box lua (99)": sorted(setA), "B. 1 box tong (69)": sorted(setB)}

lines = ["# Benchmark trên tập test đã lọc\n"]


def metrics(imgs, p):
    hit = [p[i] for i in imgs if i in p]
    n = len(imgs)
    if not hit:
        return dict(n=n, det=0, miss=n, rate=0.0, mae=None, med=None, p10=None, p25=None)
    e = np.array(hit)
    return dict(n=n, det=len(hit), miss=n - len(hit), rate=len(hit) / n * 100,
                mae=float(e.mean()), med=float(np.median(e)),
                p10=float((e <= 10).mean() * 100), p25=float((e <= 25).mean() * 100))


for title, imgs in sets.items():
    print(f"\n{'='*74}\n{title}\n{'='*74}")
    lines.append(f"\n## {title}\n")
    print(f"{'model':<11}{'bat':>6}{'sot':>6}{'rate':>8}{'MAE':>9}{'Median':>9}{'PCK@10':>9}{'PCK@25':>9}")
    lines.append("| model | bắt | sót | rate | MAE | Median | PCK@10 | PCK@25 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for name, p in preds.items():
        m = metrics(imgs, p)
        print(f"{name:<11}{m['det']:>6}{m['miss']:>6}{m['rate']:>7.0f}%{m['mae']:>9.2f}"
              f"{m['med']:>9.2f}{m['p10']:>8.1f}%{m['p25']:>8.1f}%")
        lines.append(f"| {name} | {m['det']} | {m['miss']} | {m['rate']:.0f}% | {m['mae']:.2f} | "
                     f"{m['med']:.2f} | {m['p10']:.1f}% | {m['p25']:.1f}% |")

    # so tren tap giao cua ca 3
    common = [i for i in imgs if all(i in p for p in preds.values())]
    if common:
        print(f"  -- tren {len(common)} anh ca 3 model deu bat --")
        for name, p in preds.items():
            e = np.array([p[i] for i in common])
            print(f"     {name:<10} MAE {e.mean():6.2f} | Median {np.median(e):6.2f} | "
                  f"PCK@10 {(e<=10).mean()*100:5.1f}%")

(OUT / "new_testset_metrics.md").write_text("\n".join(lines), encoding="utf-8")
(OUT / "gold_A_single_fire.json").write_text(
    json.dumps({"description": "100 gold images, chi giu anh co dung 1 box lua",
                "total": len(setA), "records": [gold[n] for n in sorted(setA)]},
               ensure_ascii=False, indent=2), encoding="utf-8")
(OUT / "gold_B_single_box.json").write_text(
    json.dumps({"description": "100 gold images, chi giu anh co dung 1 box (khong co box khoi)",
                "total": len(setB), "records": [gold[n] for n in sorted(setB)]},
               ensure_ascii=False, indent=2), encoding="utf-8")
print("\n-> output/new_testset_metrics.md, gold_A_single_fire.json, gold_B_single_box.json")

import json
import csv
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

print("=" * 80)
print("1. FIREGROUNDER-V3: BENCHMARK TRÊN TẬP TEST GOLD-200 (BẢN MỚI NHẤT)")
print("=" * 80)

scored_path = Path("output/benchmark_scored.json")
if scored_path.exists():
    data = json.loads(scored_path.read_text(encoding="utf-8"))
    print(f"{'Mô hình':<28}{'Số ảnh':>8}{'Recall':>9}{'MAE Gốc':>11}{'MAE Chuẩn':>12}{'Median':>10}{'PCK@25':>9}{'PCK@80':>9}")
    print("-" * 96)
    for r in data:
        f = Path(r["file"]).stem.replace("gold_standard_benchmark", "v4_targeted").replace("benchmark_", "")
        rec_str = f"{r['recall_pct']:.1f}%" if r.get('recall_pct') else "-"
        print(f"{f:<28}{r['evaluated']:>8}{rec_str:>9}{r['mae_raw']:>11.2f}{r['mae_adjusted']:>12.2f}{r['median_adjusted']:>10.2f}{r['pck25']:>8.1f}%{r['pck80']:>8.1f}%")

print("\n" + "=" * 80)
print("2. SAM_EXPERIMENT: CÁC THỰC NGHIỆM TIỀN ĐỀ TRƯỚC ĐÂY")
print("=" * 80)

sam_root = Path(r"D:\LAB\SAM_Experiment")

# A. Gold standard 100 summary
p1 = sam_root / "gold_standard_100_benchmark_summary.json"
if p1.exists():
    d1 = json.loads(p1.read_text(encoding="utf-8"))
    print(f"\n[A] File: gold_standard_100_benchmark_summary.json")
    if isinstance(d1, dict):
        for k, v in list(d1.items())[:6]:
            if isinstance(v, dict):
                print(f"  • {k}: MAE={v.get('mae_px', v.get('mae'))}, Median={v.get('median_px', v.get('median'))}, PCK={v.get('pck_10', v.get('pck'))}")
            else:
                print(f"  • {k}: {v}")

# B. 2D ablation report 20261017
p2 = sam_root / "2D_PARAMETER_ABLATION_REPORT_20261017.md"
if p2.exists():
    print(f"\n[B] File: 2D_PARAMETER_ABLATION_REPORT_20261017.md (Tóm tắt):")
    lines = p2.read_text(encoding="utf-8").splitlines()
    for l in lines[:25]:
        if l.startswith("#") or l.startswith("|") or l.startswith("-"):
            print("  ", l)

# C. Benchmark 2D checkpoints
p3 = sam_root / "output" / "benchmark_2d_checkpoints_20261015" / "metrics.csv"
if p3.exists():
    print(f"\n[C] File: output/benchmark_2d_checkpoints_20261015/metrics.csv:")
    with open(p3, encoding="utf-8") as f:
        rdr = csv.reader(f)
        for row in list(rdr)[:10]:
            print("  ", " | ".join(row))

# D. Base source benchmark 20261103
p4 = sam_root / "output" / "base_source_benchmark_20261103" / "base_source_benchmark_summary.json"
if p4.exists():
    print(f"\n[D] File: output/base_source_benchmark_20261103/base_source_benchmark_summary.json:")
    d4 = json.loads(p4.read_text(encoding="utf-8"))
    if isinstance(d4, dict):
        for k, v in list(d4.items())[:6]:
            print(f"  • {k}: {v}")

"""Phase A exact 1-to-1 verification on `phong1_full` (reusing Q5 harness, separate output dir)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(r"d:\LAB\FireGrounder-V3")
sys.path.insert(0, str(ROOT / "experiments" / "q5_dynamic_hbg_eval"))

import benchmark_q5_dynamic_hbg as q5  # noqa: E402


def main() -> None:
    out_dir = ROOT / "experiments" / "phase_a_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    q5.OUT_DIR = out_dir
    q5.OUT_JSON = out_dir / "eval_phase_a_phong1_q5.json"
    q5.OUT_FIG = out_dir / "phase_a_phong1_q5_comparison.png"
    q5.main()


if __name__ == "__main__":
    main()

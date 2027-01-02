"""Phase A exact 1-to-1 verification on FIRESENSE-27 Protocol B (separate output dir)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(r"d:\LAB\FireGrounder-V3")
sys.path.insert(0, str(ROOT / "experiments" / "firesense_public_2d_eval"))

import verify_post_bugfix_firesense as vfs  # noqa: E402


def main() -> None:
    out_dir = ROOT / "experiments" / "phase_a_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    vfs.CKPT_JSON = out_dir / "phase_a_firesense_ckpt.json"
    vfs.OUT_JSON = out_dir / "eval_phase_a_firesense_proto_b.json"
    vfs.main()


if __name__ == "__main__":
    main()

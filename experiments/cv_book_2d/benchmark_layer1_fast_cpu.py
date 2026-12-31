"""
Layer 1 Real-Time Edge CPU Scheduler Benchmark (Zero Training, Frozen best.pt)
=============================================================================
Paired before/after benchmark on real CCTV clips comparing:
  - Baseline: legacy AdaptiveLayer1Config (v2 benchmark settings, num_threads=4)
  - Upgraded: AdaptiveLayer1Config.fast_edge_cpu() (auto physical-core num_threads=2)

Clips:
  - Active/Idle speed + FP: fire2_active (100f), nofire2_idle (60f), smoke1 (54f), nofire1 (63f)
  - Recall preservation   : fire1, fire3, fire4, fire and smoke (all @ 2 fps)

Saves: experiments/cv_book_2d/output/paper_layer1_fast_cpu.json
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DEPTH3D_DIR = ROOT / "models" / "Depth3D_Localizer"
for _p in (str(ROOT), str(DEPTH3D_DIR), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmark_priority4_runtime import (  # noqa: E402
    SOUP_384,
    SOUP_768,
    _extract_clip_frames,
    _resolve_video,
)
from cctv_4layer_pipeline import (  # noqa: E402
    AdaptiveLayer1Config,
    CameraCalibrationProfile,
    FireCCTV4LayerPipeline,
)
from cctv_geometry_3d import DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS  # noqa: E402
from dsnt_uncertainty import DEFAULT_DSNT_PW_ONNX, DSNTUncertaintyEstimator  # noqa: E402
from static_bg_foreground_gate import ForegroundGateConfig  # noqa: E402
from temporal_layer4 import Layer4Config  # noqa: E402

OUT_JSON = HERE / "output" / "paper_layer1_fast_cpu.json"

BENCH_CLIPS = [
    ("fire2_active", "fire2.mp4", 45.0, 95.0, True),
    ("nofire2_idle", "nofire2.mp4", 0.0, 30.0, False),
    ("smoke1", "smoke1.mp4", 0.0, 27.0, False),
    ("nofire1", "nofire1.mp4", 0.0, 31.5, False),
    ("fire4", "fire4.mp4", 0.0, 60.0, True),
]


def run_clip(
    frames: List[Any],
    W0: int,
    H0: int,
    mode: str,
    dsnt: DSNTUncertaintyEstimator,
) -> Dict[str, Any]:
    cam = CameraCalibrationProfile.from_fov(W0, H0, 70.0, 3.0, 20.0)
    if mode == "baseline_v2":
        acfg = AdaptiveLayer1Config(
            enabled=True,
            enable_track_roi=True,
            roi_allow_miss_frames=1,
            roi_track_conf=0.30,
            enable_dsnt_track=True,
            roi_outside_min_r=165,
            roi_outside_min_rb=35,
            roi_outside_min_rg=-999,
        )
        nth = 4
    else:
        acfg = AdaptiveLayer1Config.fast_edge_cpu()
        nth = None  # auto physical-core default (2 on 4-logical Intel)

    pipe = FireCCTV4LayerPipeline(
        onnx_path=SOUP_768,
        fast_onnx_path=SOUP_384,
        fast_imgsz=384,
        imgsz=768,
        camera=cam,
        lifting_weights=DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS,
        dsnt_estimator=dsnt,
        adaptive_cfg=acfg,
        layer4_cfg=Layer4Config(calib_cov=cam.calib_cov),
        num_threads=nth,
    )
    pipe.set_static_background_reference(frames[0], cfg=ForegroundGateConfig(ema_enabled=True))

    alerts = 0
    first_alert_idx = None
    t0 = time.perf_counter()
    for idx, fr in enumerate(frames):
        outs = pipe.process_frame(fr)
        if any(getattr(o, "is_confirmed", False) or getattr(o, "alert", False) for o in outs):
            alerts += 1
            if first_alert_idx is None:
                first_alert_idx = idx
    elapsed = time.perf_counter() - t0
    st = dict(pipe.adaptive_gate.stats) if pipe.adaptive_gate is not None else {}
    return {
        "n_frames": int(len(frames)),
        "alerts": int(alerts),
        "first_alert_idx": first_alert_idx,
        "elapsed_s": round(elapsed, 4),
        "fps": round(len(frames) / max(elapsed, 1e-6), 2),
        "ms_per_frame": round(1000.0 * elapsed / max(len(frames), 1), 2),
        "tiers": st,
    }


def main() -> None:
    print("=== Layer 1 Real-Time Edge CPU Scheduler Benchmark ===")
    dsnt = DSNTUncertaintyEstimator(
        DEFAULT_DSNT_PW_ONNX, calib_scale=0.65, disagreement_weight=0.30, sigma_min_px=1.5, refine_blend=1.0
    )
    results: Dict[str, Any] = {"benchmark": "layer1_fast_edge_cpu", "clips": {}}

    for name, vname, s0, s1, is_fire in BENCH_CLIPS:
        vp = _resolve_video(vname)
        if vp is None:
            print(f"  [SKIP] {name} ({vname} not found)")
            continue
        frames, _, W0, H0, _ = _extract_clip_frames(vp, s0, s1, sample_fps=2.0)
        if not frames:
            print(f"  [SKIP] {name} (no frames)")
            continue
        b = run_clip(frames, W0, H0, "baseline_v2", dsnt)
        f = run_clip(frames, W0, H0, "fast_edge_cpu", dsnt)
        speedup = f["fps"] / max(b["fps"], 1e-6)
        results["clips"][name] = {
            "is_fire": is_fire,
            "baseline_v2": b,
            "fast_edge_cpu": f,
            "speedup_x": round(speedup, 2),
        }
        bt = b["tiers"]
        ft = f["tiers"]
        print(
            f"  {name:15s} ({len(frames):3d}f): "
            f"base={b['fps']:5.2f} FPS (alerts={b['alerts']:2d}, onset={b['first_alert_idx']}, "
            f"T0/T1/T2/R/D={bt.get('tier0_skip',0)}/{bt.get('tier1_fast_only',0)}/{bt.get('tier2_highres',0)}/{bt.get('tier2_track_roi',0)}/{bt.get('tier25_dsnt',0)}) -> "
            f"fast={f['fps']:5.2f} FPS [{speedup:.2f}x] (alerts={f['alerts']:2d}, onset={f['first_alert_idx']}, "
            f"T0/T1/T2/R/D={ft.get('tier0_skip',0)}/{ft.get('tier1_fast_only',0)}/{ft.get('tier2_highres',0)}/{ft.get('tier2_track_roi',0)}/{ft.get('tier25_dsnt',0)})"
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved: {OUT_JSON}")


if __name__ == "__main__":
    main()

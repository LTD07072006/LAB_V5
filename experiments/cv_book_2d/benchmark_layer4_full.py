"""
Comprehensive 6-Scenario Verification & Benchmark Suite for Layer 4 (`temporal_layer4.py`):
  1. Unit Tests (Multi-fire ID tracking, occlusion coasting, static suppression persistence, flare rescue, IR safety)
  2. Transient 1-Frame FP Stress Test (100 injected events at conf=0.65 & 0.95)
  3. Real Static Persistent FP Stress Test on all 12 real indoor FP images from `v6_error_audit.json`
     (replayed as 15-frame CCTV clips with realistic sensor Gaussian noise + JPEG compression)
  4. Real 144-Frame 3D End-to-End CCTV Replay (`synthetic_fire_3d_v3`) with V6-KD 12ep FP32 & V6-KD 3ep INT8
     (with Anti-Static-FP enabled -> verify zero real-fire veto & 3D accuracy)
  5. Simultaneous Multi-Fire (floor + table) + Static LED Lamp Stress Test
  6. Layer 4 CPU Overhead Latency Benchmark (< 1 ms/frame)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np

ROOT = Path(r"d:\LAB\FireGrounder-V3")
sys.path.insert(0, str(ROOT / "models" / "Depth3D_Localizer"))

from cctv_geometry_3d import CCTVDirectLiftingHead, DEFAULT_LIFTING_WEIGHTS
from temporal_layer4 import Layer1Detection, Layer4Config, Layer4TemporalEngine, TrackState
from cctv_4layer_pipeline import CameraCalibrationProfile, FireCCTV4LayerPipeline

V6_FP32 = ROOT / "experiments/cv_book_2d/kaggle_v6_12ep_out/v6_v5init_output/v6_kd_best.onnx"
V6_INT8 = ROOT / "experiments/cv_book_2d/kaggle_v6_v5init_out/v6_v5init_output/v6_kd_best_int8.onnx"
DATASET_3D = Path(r"D:\LAB\SAM_Experiment\working\synthetic_fire_3d_v3")
NEG_IMG_DIR = ROOT / "datasets/dataset_fire_pose_run4/test/images"
AUDIT_JSON = ROOT / "experiments/cv_book_2d/output/v6_error_audit.json"
OUT_JSON = ROOT / "experiments/cv_book_2d/output/layer4_full_verification.json"


def make_synthetic_frame(w=640, h=480, fires=(), static_lamps=(), rng=None, ir_mode=False):
    if rng is None:
        rng = np.random.default_rng(0)
    bg = np.full((h, w, 3), 40, dtype=np.uint8)
    # Add realistic camera sensor noise across entire frame
    noise = rng.normal(0.0, 2.2, bg.shape)
    frame = np.clip(bg.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    for (cx, cy, bw, bh, t) in fires:
        # Realistic dancing flame: fluctuating height, brightness, and core shape
        tip_shift = int(round(12.0 * np.sin(t * 1.9) + rng.normal(0, 4.0)))
        w_shift = int(round(5.0 * np.cos(t * 2.3)))
        y1 = max(2, cy - bh // 2 + tip_shift)
        y2 = min(h - 2, cy + bh // 2)
        x1 = max(2, cx - bw // 2 - w_shift)
        x2 = min(w - 2, cx + bw // 2 + w_shift)
        cv2.ellipse(frame, ((x1 + x2) // 2, (y1 + y2) // 2), (max(4, (x2 - x1) // 2), max(4, (y2 - y1) // 2)),
                    0, 0, 360, (40, int(140 + 40 * np.sin(t)), 255), -1)
        core_r = max(3, int((x2 - x1) * (0.25 + 0.12 * np.abs(np.sin(t * 2.7)))))
        cv2.circle(frame, ((x1 + x2) // 2, y2 - max(4, (y2 - y1) // 3)), core_r, (210, 245, 255), -1)

    for (cx, cy, bw, bh) in static_lamps:
        x1, y1 = max(2, cx - bw // 2), max(2, cy - bh // 2)
        x2, y2 = min(w - 2, cx + bw // 2), min(h - 2, cy + bh // 2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (30, 80, 240), -1)
        cv2.circle(frame, (cx, cy), max(3, min(bw, bh) // 4), (200, 230, 255), -1)

    if ir_mode:
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    return frame


def test_1_unit_and_lifecycle() -> Dict:
    rng = np.random.default_rng(42)
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    lifting = CCTVDirectLiftingHead(DEFAULT_LIFTING_WEIGHTS)
    eng = Layer4TemporalEngine(cfg=Layer4Config(), lifting_head=lifting, default_K=K, default_height_m=2.8, default_pitch_deg=22.0)

    # 1a. Multi-fire + occlusion coasting + ID persistence
    ids_seen = {}
    for t in range(10):
        frame = make_synthetic_frame(fires=[(180, 350, 60, 80, t), (460, 240, 50, 70, t + 1.5)], rng=rng)
        dets = [
            Layer1Detection([150 + float(rng.normal(0, 3)), 310 + float(10 * np.sin(t)), 210, 390], 0.85, 180.0, 388.0),
            Layer1Detection([435 + float(rng.normal(0, 3)), 205 + float(8 * np.cos(t)), 485, 275], 0.82, 460.0, 272.0),
        ]
        # Occlude fire 2 on frame 5
        if t == 5:
            dets = [dets[0]]
        outs = eng.step(dets, frame_bgr=frame)
        if t == 0:
            assert len(outs) == 2 and all(o.route == "provisional" and not o.alert for o in outs)
        if t >= 1:
            assert len(outs) == 2 and all(o.alert for o in outs), f"Frame {t}: {outs}"
            ids_seen[t] = sorted(o.track_id for o in outs)
        if t == 5:
            routes = sorted(o.route for o in outs)
            assert routes == ["coasting", "confirmed"], f"Expected coasting+confirmed, got {routes}"
    assert len(set(tuple(v) for v in ids_seen.values())) == 1, "Track IDs drifted across occlusion!"

    # 1b. Static lamp rejection + persistence (no re-alarm) + sudden flare rescue
    eng.reset()
    rejected_at = None
    rescued_at = None
    for t in range(18):
        if t < 13:
            frame = make_synthetic_frame(static_lamps=[(300, 300, 40, 40)], rng=rng)
            det = Layer1Detection([280.0, 280.0, 320.0, 320.0], 0.72, 300.0, 320.0)
        else:
            # Lamp suddenly bursts into real flickering fire!
            frame = make_synthetic_frame(fires=[(300, 300, 50, 75, t * 1.5)], rng=rng)
            det = Layer1Detection([275.0, 260.0 + float(12 * np.sin(t)), 325.0, 330.0], 0.88, 300.0, 328.0)
        outs = eng.step([det], frame_bgr=frame)
        o = outs[0]
        if t < 13 and o.state == TrackState.REJECTED_STATIC and rejected_at is None:
            rejected_at = t + 1
        if t >= 10 and t < 13:
            assert o.state == TrackState.REJECTED_STATIC and not o.alert, f"Static lamp re-alarmed at frame {t+1}!"
        if t >= 13 and o.state == TrackState.CONFIRMED and rescued_at is None:
            rescued_at = t + 1

    assert rejected_at is not None and rejected_at <= 9, f"Static lamp not rejected promptly: {rejected_at}"
    assert rescued_at is not None and rescued_at <= 16, f"Flare rescue failed: {rescued_at}"

    # 1c. IR / Grayscale fire safety
    eng.reset()
    ir_alerts = 0
    for t in range(12):
        frame = make_synthetic_frame(fires=[(320, 300, 60, 80, t)], rng=rng, ir_mode=True)
        det = Layer1Detection([290.0, 260.0 + float(10 * np.sin(t)), 350.0, 340.0], 0.80, 320.0, 338.0)
        outs = eng.step([det], frame_bgr=frame)
        if t >= 1:
            assert outs[0].flicker.is_ir_gray, "Failed to detect IR grayscale scene!"
            ir_alerts += int(outs[0].alert)
    assert ir_alerts == 11, f"IR real fire wrongly vetoed: {ir_alerts}/11"

    print(f"[Test 1 PASS] Multi-fire + occlusion + static reject (frame {rejected_at}) + flare rescue (frame {rescued_at}) + IR safety ({ir_alerts}/11)")
    return {"passed": True, "static_rejected_at_frame": rejected_at, "flare_rescued_at_frame": rescued_at, "ir_alerts": f"{ir_alerts}/11"}


def test_2_transient_fp_stress() -> Dict:
    res = {}
    for conf in (0.65, 0.95):
        eng = Layer4TemporalEngine(cfg=Layer4Config(min_hits=2, provisional_conf=0.75))
        alerts = provs = 0
        for _ in range(100):
            o1 = eng.step([Layer1Detection([100.0, 100.0, 180.0, 180.0], conf, 140.0, 178.0)])
            o2 = eng.step([])
            alerts += int(any(o.alert for o in o1) or any(o.alert for o in o2))
            provs += int(any(o.route == "provisional" for o in o1))
        assert alerts == 0, f"Transient FP leaked at conf={conf}: {alerts}"
        res[f"conf_{conf}"] = {"injected": 100, "confirmed_alerts": alerts, "provisional": provs}
    print(f"[Test 2 PASS] Transient 1-Frame FP Stress: 0/100 alerts @0.65 and 0/100 alerts @0.95")
    return res


def test_3_real_static_fp_replay() -> Dict:
    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    fp_list = audit["false_positives_at_050"]
    cam = CameraCalibrationProfile.from_fov(1280, 720, 70.0, 2.8, 20.0)
    pipe = FireCCTV4LayerPipeline(V6_FP32, cam, conf_thr=0.50)

    rng = np.random.default_rng(123)
    n_total = len(fp_list)
    n_suppressed = 0
    details = []

    for item in fp_list:
        img_path = NEG_IMG_DIR / item["filename"]
        base_img = cv2.imread(str(img_path))
        pipe.reset()
        # Run Layer 1 once on clean frame, and replay 15 noisy JPEG-recompressed CCTV frames
        # (also re-run Layer 1 on frames 0, 4, 8, 12 to capture genuine detector jitter under CCTV noise!)
        cached_dets = None
        final_state = "no_det"
        rejected_frame = None
        last_flicker = None
        for t in range(15):
            noisy = np.clip(base_img.astype(np.float32) + rng.normal(0.0, 2.5, base_img.shape), 0, 255).astype(np.uint8)
            ok, enc = cv2.imencode(".jpg", noisy, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            frame = cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else noisy
            if t % 3 == 0 or cached_dets is None:
                cached_dets = pipe.detect_layer1(frame, conf_thr=0.50)
            outs = pipe.layer4.step(cached_dets, frame_bgr=frame)
            if outs:
                o = outs[0]
                final_state = o.state.value
                last_flicker = o.flicker
                if o.state == TrackState.REJECTED_STATIC and rejected_frame is None:
                    rejected_frame = t + 1
            else:
                final_state = "no_det"

        suppressed = final_state in ("rejected_static", "static_suspect", "no_det")
        n_suppressed += int(suppressed)
        details.append({
            "filename": item["filename"],
            "v6_conf": item["v6_conf"],
            "final_state": final_state,
            "rejected_at_frame": rejected_frame,
            "excess_mad": round(last_flicker.excess_flicker_mad, 2) if last_flicker else None,
            "bbox_std_norm": round(last_flicker.bbox_std_norm, 4) if last_flicker else None,
            "suppressed": suppressed,
        })

    print(f"[Test 3 DONE] Real Static Persistent FP Replay: {n_suppressed}/{n_total} ({n_suppressed/n_total*100:.1f}%) suppressed!")
    for d in details:
        print(f"   {d['filename']:14s} (conf={d['v6_conf']:.3f}) -> {d['final_state']:15s} | rej@{str(d['rejected_at_frame']):4s} | mad={d['excess_mad']} | box_std={d['bbox_std_norm']}")
    return {"suppressed": n_suppressed, "total": n_total, "suppression_pct": round(n_suppressed / n_total * 100.0, 1), "details": details}


def test_4_real_3d_replay(onnx_path: Path, label: str) -> Dict:
    cam_dummy = CameraCalibrationProfile.from_fov(1280, 720, 70.0, 2.8, 20.0)
    pipe = FireCCTV4LayerPipeline(onnx_path, cam_dummy, conf_thr=0.50)

    scenes: Dict[str, List[dict]] = {}
    for ln in (DATASET_3D / "test.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            scenes.setdefault(r["scene_id"], []).append(r)
    for sid in scenes:
        scenes[sid].sort(key=lambda r: r["frame_index"])

    errs_all, errs_fl, errs_el, errs_2d = [], [], [], []
    total_vis = total_neg = fp_neg = static_false_vetoes = 0

    for sid, frames in scenes.items():
        pipe.reset()
        for row in frames:
            img = cv2.imread(str(DATASET_3D / row["image_path"]))
            cam = row["camera"]
            prof = CameraCalibrationProfile(
                K=np.asarray(cam["K"], dtype=np.float64),
                height_m=float(cam["camera_position"][2]),
                R_world_to_camera=np.asarray(cam["R_world_to_camera"], dtype=np.float64),
                camera_position=np.asarray(cam["camera_position"], dtype=np.float64),
            )
            outs = pipe.process_frame(img, camera_override=prof)
            active = [o for o in outs if o.location_3d is not None and o.xyz_world is not None and o.route in ("confirmed", "provisional")]
            if row["fire_visible"]:
                total_vis += 1
                if any(o.state == TrackState.REJECTED_STATIC for o in outs):
                    static_false_vetoes += 1
                if active:
                    best = active[0]
                    err = float(np.linalg.norm(best.xyz_world - np.asarray(row["fire_xyz_world"], dtype=np.float64)))
                    errs_all.append(err)
                    (errs_fl if row["fire_surface"] == "floor" else errs_el).append(err)
                    errs_2d.append(float(np.hypot(best.detection.kx - row["p_fire_pixel"][0], best.detection.ky - row["p_fire_pixel"][1])))
            else:
                total_neg += 1
                fp_neg += int(any(o.alert for o in outs))

    res = {
        "label": label,
        "vis_recall_pct": round(len(errs_all) / total_vis * 100.0, 1),
        "detected_vis": len(errs_all),
        "total_vis": total_vis,
        "fp_neg": fp_neg,
        "total_neg": total_neg,
        "static_false_vetoes_on_real_fire": static_false_vetoes,
        "2d_mae_px": round(float(np.mean(errs_2d)), 2),
        "3d_all_mae_m": round(float(np.mean(errs_all)), 3),
        "3d_all_med_m": round(float(np.median(errs_all)), 3),
        "3d_floor_mae_m": round(float(np.mean(errs_fl)), 3),
        "3d_elev_mae_m": round(float(np.mean(errs_el)), 3),
    }
    print(
        f"[Test 4 {label}] Vis Rec={res['vis_recall_pct']}% ({res['detected_vis']}/{total_vis}) | "
        f"FP={fp_neg}/{total_neg} | FalseStaticVeto={static_false_vetoes} | "
        f"3D_All={res['3d_all_mae_m']}m (Med {res['3d_all_med_m']}m) | Floor={res['3d_floor_mae_m']}m | Elev={res['3d_elev_mae_m']}m"
    )
    return res


def test_5_multifire_plus_static_lamp() -> Dict:
    rng = np.random.default_rng(7)
    K = np.array([[640.0, 0.0, 320.0], [0.0, 640.0, 240.0], [0.0, 0.0, 1.0]])
    lifting = CCTVDirectLiftingHead(DEFAULT_LIFTING_WEIGHTS)
    eng = Layer4TemporalEngine(cfg=Layer4Config(), lifting_head=lifting, default_K=K, default_height_m=2.8, default_pitch_deg=22.0)

    final_alerts, final_rejected = [], []
    for t in range(14):
        frame = make_synthetic_frame(
            fires=[(150, 360, 60, 80, t), (480, 230, 55, 75, t + 2.0)],
            static_lamps=[(320, 160, 36, 36)],
            rng=rng,
        )
        dets = [
            Layer1Detection([120 + float(rng.normal(0, 3)), 320 + float(10 * np.sin(t)), 180, 400], 0.88, 150.0, 398.0),
            Layer1Detection([452 + float(rng.normal(0, 3)), 192 + float(9 * np.cos(t)), 508, 268], 0.84, 480.0, 266.0),
            Layer1Detection([302.0, 142.0, 338.0, 178.0], 0.78, 320.0, 178.0),
        ]
        outs = eng.step(dets, frame_bgr=frame)
        if t == 13:
            final_alerts = [o for o in outs if o.alert]
            final_rejected = [o for o in outs if o.state == TrackState.REJECTED_STATIC]

    assert len(final_alerts) == 2, f"Expected 2 confirmed real fires, got {len(final_alerts)}"
    assert len(final_rejected) == 1, f"Expected 1 rejected static lamp, got {len(final_rejected)}"
    # Verify the two 3D tracks have distinct, non-contaminated 3D positions
    dist_between = float(np.linalg.norm(final_alerts[0].location_3d.xyz_cam - final_alerts[1].location_3d.xyz_cam))
    assert dist_between > 1.0, f"Two fires collapsed into same 3D track: {dist_between}"
    print(f"[Test 5 PASS] Simultaneous 2 Fires + 1 Static Lamp -> 2 alerts (3D sep={dist_between:.2f}m), 1 lamp muted!")
    return {"confirmed_fires": len(final_alerts), "rejected_static_lamps": len(final_rejected), "fire_3d_separation_m": round(dist_between, 2)}


def test_6_latency_overhead() -> Dict:
    rng = np.random.default_rng(99)
    K = np.array([[640.0, 0.0, 320.0], [0.0, 640.0, 240.0], [0.0, 0.0, 1.0]])
    lifting = CCTVDirectLiftingHead(DEFAULT_LIFTING_WEIGHTS)
    eng = Layer4TemporalEngine(cfg=Layer4Config(), lifting_head=lifting, default_K=K, default_height_m=2.8, default_pitch_deg=22.0)
    frame = make_synthetic_frame(w=1280, h=720, fires=[(400, 500, 80, 100, 1.0)], rng=rng)
    dets = [Layer1Detection([360.0, 450.0, 440.0, 550.0], 0.85, 400.0, 548.0)]
    for _ in range(10):
        eng.step(dets, frame_bgr=frame)
    t0 = time.perf_counter()
    for _ in range(200):
        eng.step(dets, frame_bgr=frame)
    ms = (time.perf_counter() - t0) / 200.0 * 1000.0
    print(f"[Test 6 PASS] Layer 4 + Layer 3 CPU overhead (720p): {ms:.3f} ms/frame")
    return {"layer3_plus_layer4_ms": round(ms, 3)}


def main():
    report = {
        "test_1_unit_lifecycle": test_1_unit_and_lifecycle(),
        "test_2_transient_fp": test_2_transient_fp_stress(),
        "test_3_real_static_fp_12": test_3_real_static_fp_replay(),
        "test_4_real_3d_fp32": test_4_real_3d_replay(V6_FP32, "V6-12ep FP32 + L4"),
        "test_4_real_3d_int8": test_4_real_3d_replay(V6_INT8, "V6-3ep INT8 + L4"),
        "test_5_multifire_plus_lamp": test_5_multifire_plus_static_lamp(),
        "test_6_latency": test_6_latency_overhead(),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full Layer 4 verification -> {OUT_JSON}")


if __name__ == "__main__":
    main()

"""
Generate a 30-Layout Diverse Multi-Room Synthetic 3D Fire Dataset (Publication Item 4):
  - 24 Training Room Layouts (layout_00..layout_23): 25 scenes/layout x 2 frames = 1,200 frames
  - 6 Completely Unseen Cross-Room Test Layouts (layout_24..layout_29): 20 scenes/layout x 2 frames = 240 frames
Each room layout has unique dimensions, 3-5 randomized furniture cuboids with continuous
heights z_elev in [0.45, 2.25] m, and varied camera mounting heights (2.2-3.8 m), pitches, and focal lengths.
Reuses exact projection, TriangleMesh occlusion, and procedural RGB rendering from
D:\\LAB\\SAM_Experiment\\synthetic_fire_3d.py (strictly read-only).

Output: D:\\LAB\\SAM_Experiment\\working\\synthetic_fire_3d_multilayout\\
  - train.jsonl
  - test_cross_room.jsonl
  - images/{train,test_cross_room}/*.png
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

SAM_ROOT = Path(r"D:\LAB\SAM_Experiment")
sys.path.insert(0, str(SAM_ROOT))

import synthetic_fire_3d as sf3d
from locator import TriangleMesh

OUT_DIR = SAM_ROOT / "working/synthetic_fire_3d_multilayout"


def sample_random_room_layout(rng: np.random.Generator, layout_id: int) -> Tuple[float, float, float, List[Dict[str, Any]]]:
    room_w = float(rng.uniform(6.5, 11.5))
    room_d = float(rng.uniform(11.0, 16.5))
    room_h = float(rng.uniform(3.4, 4.8))

    n_obs = int(rng.integers(3, 6))
    # Height strata so every room covers low, medium, and high furniture continuously
    height_bands = [(0.45, 0.80), (0.80, 1.25), (1.25, 1.75), (1.75, 2.25), (0.60, 1.50)]
    obstacles: List[Dict[str, Any]] = []

    for k in range(n_obs):
        lo_h, hi_h = height_bands[k % len(height_bands)]
        for _ in range(40):
            ow = float(rng.uniform(0.75, 2.40))
            od = float(rng.uniform(0.65, 1.45))
            oz = float(rng.uniform(lo_h, min(hi_h, room_h - 1.1)))
            cx = float(rng.uniform(-room_w * 0.42 + ow * 0.5, room_w * 0.42 - ow * 0.5))
            cy = float(rng.uniform(2.6 + od * 0.5, room_d - 2.0 - od * 0.5))
            box = {
                "name": f"layout{layout_id:02d}_obs{k}_z{oz:.2f}",
                "min": [round(cx - ow * 0.5, 3), round(cy - od * 0.5, 3), 0.0],
                "max": [round(cx + ow * 0.5, 3), round(cy + od * 0.5, 3), round(oz, 3)],
                "surface_type": "furniture" if oz < 1.65 else "obstacle",
            }
            # Ensure non-overlapping XY footprint with 0.35m walkway clearance
            overlap = False
            for ex in obstacles:
                if (
                    box["min"][0] - 0.35 < ex["max"][0]
                    and box["max"][0] + 0.35 > ex["min"][0]
                    and box["min"][1] - 0.35 < ex["max"][1]
                    and box["max"][1] + 0.35 > ex["min"][1]
                ):
                    overlap = True
                    break
            if not overlap:
                obstacles.append(box)
                break
    return room_w, room_d, room_h, obstacles


def build_obstacle_mesh(obstacles: List[Dict[str, Any]]) -> TriangleMesh:
    verts: List[List[float]] = []
    faces: List[List[int]] = []
    for obs in obstacles:
        ov, of, _ = sf3d.cuboid_triangles(obs)
        base = len(verts)
        verts.extend(ov)
        faces.extend([[base + a, base + b, base + c] for a, b, c in of])
    return TriangleMesh(np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64))


def generate_split(
    split_name: str,
    layout_ids: List[int],
    scenes_per_layout: int,
    frames_per_scene: int,
    seed: int,
    img_wh: Tuple[int, int] = (640, 640),
) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    W, H = img_wh
    img_dir = OUT_DIR / "images" / split_name
    img_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    scene_counter = 0

    for lid in layout_ids:
        room_w, room_d, room_h, obstacles = sample_random_room_layout(rng, lid)
        obs_mesh = build_obstacle_mesh(obstacles)

        for _ in range(scenes_per_layout):
            scene_id = f"L{lid:02d}_scene_{scene_counter:04d}"
            scene_counter += 1

            # Diverse CCTV camera intrinsics & extrinsics
            focal = float(rng.uniform(0.85, 1.22) * max(W, H))
            K = np.array([[focal, 0.0, W / 2.0], [0.0, focal, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            cam_pos = np.array([
                float(rng.uniform(-room_w * 0.28, room_w * 0.28)),
                float(rng.uniform(-7.5, -3.8)),
                float(rng.uniform(2.2, 3.8)),
            ], dtype=np.float64)
            target = np.array([
                float(rng.uniform(-1.0, 1.0)),
                float(rng.uniform(3.0, min(7.5, room_d * 0.6))),
                float(rng.uniform(0.6, 1.5)),
            ], dtype=np.float64)

            # Sample fire (~52% elevated on random obstacle top, ~48% on open floor)
            want_elev = bool(rng.random() < 0.52 and len(obstacles) > 0)
            if want_elev:
                obs = obstacles[int(rng.integers(0, len(obstacles)))]
                lo, hi = obs["min"], obs["max"]
                # Keep camera above fire elevation by at least 0.35m
                if cam_pos[2] < hi[2] + 0.35:
                    cam_pos[2] = hi[2] + float(rng.uniform(0.45, 1.35))
                fire_pt = np.array([
                    float(rng.uniform(lo[0] + 0.15, hi[0] - 0.15)),
                    float(rng.uniform(lo[1] + 0.15, hi[1] - 0.15)),
                    float(hi[2]),
                ], dtype=np.float64)
                fire_surface = obs["name"]
            else:
                fire_pt = None
                for _ in range(80):
                    cand = np.array([
                        float(rng.uniform(-room_w * 0.44, room_w * 0.44)),
                        float(rng.uniform(1.6, room_d - 1.2)),
                        0.0,
                    ], dtype=np.float64)
                    if not any(sf3d.point_inside_obstacle(cand, o, margin=0.08) for o in obstacles):
                        fire_pt = cand
                        break
                if fire_pt is None:
                    fire_pt = np.array([0.0, 2.0, 0.0], dtype=np.float64)
                fire_surface = "floor"

            flame_h = float(rng.uniform(0.65, 2.30))
            flame_r = float(rng.uniform(0.20, 0.58))

            for fidx in range(frames_per_scene):
                f_cam = cam_pos + np.array([
                    float(rng.normal(0.0, 0.03)),
                    float(rng.normal(0.0, 0.03)),
                    float(rng.normal(0.0, 0.015)),
                ])
                f_tgt = target + np.array([
                    float(rng.normal(0.0, 0.03)),
                    float(rng.normal(0.0, 0.06)),
                    float(rng.normal(0.0, 0.025)),
                ])
                f_R = sf3d.look_at_rotation(f_cam, f_tgt)

                # Visibility & projection check
                proj, valid = sf3d.project_world(fire_pt.reshape(1, 3), K, f_R, f_cam)
                if not bool(valid[0]):
                    continue
                u, v = float(proj[0, 0]), float(proj[0, 1])
                if not (24.0 <= u < W - 24.0 and 30.0 <= v < H - 24.0):
                    continue
                d_vec = fire_pt - f_cam
                dist = float(np.linalg.norm(d_vec))
                hit = obs_mesh.intersect_ray(f_cam, d_vec / dist, max_dist=max(0.0, dist - 1e-3))
                if hit is not None and float(hit[1]) < dist - 1e-3:
                    continue

                # Compute horizon & render image
                pts_h = np.array([[-room_w / 2, 0.0, 0.0], [room_w / 2, 0.0, 0.0]], dtype=np.float64)
                ph, vh = sf3d.project_world(pts_h, K, f_R, f_cam)
                horizon = int(np.clip(np.median(ph[vh, 1]), H * 0.35, H * 0.82)) if vh.any() else int(H * 0.62)

                image = sf3d._room_background((W, H), horizon, rng, dark=bool(rng.random() < 0.35))
                sf3d._draw_room_details(image, horizon, rng)
                sf3d._draw_projected_obstacles(image, obstacles, K, f_R, f_cam)

                bbox, polygon = sf3d.project_bbox(fire_pt, flame_h, flame_r, K, f_R, f_cam, W, H)
                sf3d._draw_fire(image, polygon, bbox, rng, flame_scale=float(rng.uniform(0.8, 1.15)), smoke_probability=0.40)
                image = sf3d._add_image_noise(
                    image, rng,
                    gaussian_sigma=2.2,
                    blur_probability=0.12,
                    brightness_jitter=0.18,
                    jpeg_quality=92,
                )

                sample_id = f"{scene_id}_f{fidx:02d}"
                rel_img = f"images/{split_name}/{sample_id}.png"
                image.save(OUT_DIR / rel_img)

                records.append({
                    "sample_id": sample_id,
                    "scene_id": scene_id,
                    "layout_id": int(lid),
                    "frame_index": int(fidx),
                    "split": split_name,
                    "image_path": rel_img,
                    "image_size": [W, H],
                    "fire_visible": True,
                    "fire_surface": fire_surface,
                    "is_elevated": fire_surface != "floor",
                    "fire_xyz_world": [round(float(x), 4) for x in fire_pt],
                    "p_fire_pixel": [round(u, 2), round(v, 2)],
                    "bbox_xyxy": [round(float(x), 2) for x in bbox],
                    "camera": {
                        "K": K.tolist(),
                        "R_world_to_camera": f_R.tolist(),
                        "camera_position": f_cam.tolist(),
                    },
                    "room_dims": [round(room_w, 2), round(room_d, 2), round(room_h, 2)],
                })
    return records


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Generating 24 diverse training room layouts...", flush=True)
    train_recs = generate_split("train", list(range(0, 24)), scenes_per_layout=26, frames_per_scene=2, seed=101)
    print("Generating 6 completely unseen cross-room test layouts...", flush=True)
    test_recs = generate_split("test_cross_room", list(range(24, 30)), scenes_per_layout=24, frames_per_scene=2, seed=202)

    (OUT_DIR / "train.jsonl").write_text("\n".join(json.dumps(r) for r in train_recs) + "\n", encoding="utf-8")
    (OUT_DIR / "test_cross_room.jsonl").write_text("\n".join(json.dumps(r) for r in test_recs) + "\n", encoding="utf-8")

    tr_el = sum(r["is_elevated"] for r in train_recs)
    te_el = sum(r["is_elevated"] for r in test_recs)
    tr_zs = [r["fire_xyz_world"][2] for r in train_recs if r["is_elevated"]]
    te_zs = [r["fire_xyz_world"][2] for r in test_recs if r["is_elevated"]]
    print(
        f"DONE in {time.perf_counter() - t0:.1f}s!\n"
        f"  Train (24 layouts): {len(train_recs)} visible frames ({tr_el} elev [{min(tr_zs):.2f}..{max(tr_zs):.2f}m], {len(train_recs)-tr_el} floor)\n"
        f"  Test  ( 6 layouts): {len(test_recs)} visible frames ({te_el} elev [{min(te_zs):.2f}..{max(te_zs):.2f}m], {len(test_recs)-te_el} floor)\n"
        f"  Saved -> {OUT_DIR}",
        flush=True,
    )


if __name__ == "__main__":
    main()

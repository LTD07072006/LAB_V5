"""Re-score six difficult images with spatially diverse tile candidate retention.

GT is only used for post-hoc diagnostics. The OOF risk model and its stop-locked
local/remote margins choose the returned point without looking at GT.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import benchmark_v4_resolution_tile as infer
import benchmark_v4_large_error_rescue as rescue
import fix_v4_ungated_pair_ranker as pair

OUT = ROOT / "output/v4_tile_candidate_retention"
NAMES = ["val_569.jpg", "val_243.jpg", "val_689.jpg", "val_1279.jpg", "val_356.jpg", "val_17.jpg"]
TILE_CONF = .15
TILE_SIZE = 960
MAX_DIVERSE = 12


def load_base_rows():
    p = ROOT / "output/v4_resolution_tile_ablation/hybrid_progress.jsonl"
    return {r["image"]: r for r in (json.loads(line) for line in p.read_text(encoding="utf-8").splitlines())
            if r["image"] in NAMES}


def load_labels():
    data = json.loads((infer.DATA / "val.json").read_text(encoding="utf-8"))
    return {r["name"]: r for r in data if r["name"] in NAMES}


def dense_tiles(image):
    h, w = image.shape[:2]
    tile_h, tile_w = math.ceil(h * .45), math.ceil(w * .45)
    ys = sorted({round(i * (h - tile_h) / 3) for i in range(4)})
    xs = sorted({round(i * (w - tile_w) / 3) for i in range(4)})
    return [(image[y:y + tile_h, x:x + tile_w], x, y) for y in ys for x in xs]


def get_tile_candidates(model, image, views=None, conf=TILE_CONF, start_offset=0):
    out = []
    views = views if views is not None else infer.tiles(image)
    for start in range(0, len(views), 3):
        chunk = views[start:start + 3]
        results = model.predict([v[0] for v in chunk], imgsz=TILE_SIZE, conf=conf,
                                iou=.65, max_det=100, rect=False, device="cpu", verbose=False)
        for local_i, (res, (_, dx, dy)) in enumerate(zip(results, chunk, strict=True)):
            tile_id = start_offset + start + local_i
            tile_h, tile_w = chunk[local_i][0].shape[:2]
            if res.keypoints is None:
                continue
            boxes = res.boxes.xyxy.cpu().numpy()
            points = res.keypoints.xy[:, 0].cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            kpconfs = (res.keypoints.conf[:, 0].cpu().numpy() if res.keypoints.conf is not None
                       else np.zeros(len(boxes), dtype=np.float32))
            for box, point, det_conf, kp in zip(boxes, points, confs, kpconfs, strict=True):
                gb = [float(box[0] + dx), float(box[1] + dy), float(box[2] + dx), float(box[3] + dy)]
                gp = [float(point[0] + dx), float(point[1] + dy)]
                if not (0 <= gp[0] < image.shape[1] and 0 <= gp[1] < image.shape[0]):
                    continue
                gaps = [box[0], box[1], tile_w - box[2], tile_h - box[3]]
                edge_gap = max(0., min(float(x) for x in gaps))
                edge_fraction = edge_gap / max(1., min(tile_w, tile_h))
                out.append({"box": gb, "point": gp, "conf": float(det_conf), "kp_conf": float(kp),
                            "source": f"tile{tile_id}", "tile_id": tile_id,
                            "edge_fraction": float(edge_fraction), "near_tile_edge": edge_fraction <= .06})
    return out


def quality(c):
    return math.sqrt(max(0., c["conf"] * c["kp_conf"]))


def close(a, b):
    d = math.hypot(a["box"][2] - a["box"][0], a["box"][3] - a["box"][1])
    return (rescue.iou(a["box"], b["box"]) >= .25
            or math.dist(a["point"], b["point"]) <= max(24., .22 * d))


def cluster_candidates(candidates):
    clusters = []
    for c in sorted(candidates, key=quality, reverse=True):
        hit = next((cl for cl in clusters if any(close(c, other) for other in cl)), None)
        if hit is None:
            clusters.append([c])
        else:
            hit.append(c)
    return clusters


def diverse_pool(candidates):
    clusters = cluster_candidates(candidates)
    reps = []
    for cl in clusters:
        support = len({x["tile_id"] for x in cl})
        best = max(cl, key=lambda c: quality(c) + .045 * min(3, support - 1)
                   + (.035 if c["near_tile_edge"] else 0.))
        best = dict(best)
        best["tile_support"] = support
        best["retention_score"] = quality(best) + .045 * min(3, support - 1) + (.035 if best["near_tile_edge"] else 0.)
        reps.append(best)
    reps.sort(key=lambda c: c["retention_score"], reverse=True)
    chosen = reps[:MAX_DIVERSE]
    # Reserve space for up to four spatially distinct edge-touching proposals.
    for c in sorted((x for x in reps if x["near_tile_edge"]), key=lambda x: x["retention_score"], reverse=True):
        if len(chosen) >= MAX_DIVERSE:
            break
        if c not in chosen and all(not close(c, x) for x in chosen):
            chosen.append(c)
    return chosen, clusters


def legacy_two(candidates, base):
    kept = []
    for c in sorted(candidates, key=quality, reverse=True):
        if rescue.iou(base["box"], c["box"]) >= .20:
            continue
        if any(rescue.iou(c["box"], x["box"]) >= .35 for x in kept):
            continue
        kept.append(c)
        if len(kept) >= 2:
            break
    return kept


def matrix_features(image, candidates):
    return np.asarray([np.delete(pair.candidate_features(image, c, candidates), 8) for c in candidates],
                      dtype=np.float32)


def choose(base, pool, scores, local_margin, remote_margin):
    base_score = float(scores[0])
    eligible = []
    for c, score in zip(pool, scores[1:], strict=True):
        local = rescue.iou(base["box"], c["box"]) >= .35
        margin = local_margin if local else remote_margin
        gain = base_score - float(score)
        if margin is not None and gain >= margin:
            eligible.append((float(score), c, local, gain))
    best = min(eligible, default=None, key=lambda x: x[0])
    return (best[1], {"changed": True, "local": best[2], "predicted_gain": best[3], "base_risk": base_score,
                      "selected_risk": best[0]}) if best else (base, {"changed": False, "local": None,
                                                                       "predicted_gain": 0., "base_risk": base_score,
                                                                       "selected_risk": base_score})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    labels, old = load_labels(), load_base_rows()
    if set(labels) != set(NAMES) or set(old) != set(NAMES):
        raise RuntimeError("Missing target images, labels, or frozen V4 predictions")
    gate_state = joblib.load(ROOT / "output/v4_region_risk_gate/selector.joblib")
    risk_model = gate_state["model"]
    local_margin, remote_margin = gate_state["local_margin"], gate_state["remote_margin"]
    model = YOLO(str(infer.V4))
    records = []
    with torch.inference_mode():
        for index, name in enumerate(NAMES, 1):
            image = cv2.imread(str(infer.DATA / "val/images" / name))
            if image is None:
                raise RuntimeError(f"Cannot read image {name}")
            base_old = old[name]["full640"]
            if base_old is None:
                raise RuntimeError(f"No V4 base for {name}")
            base = {**base_old, "kp_conf": base_old.get("kp", 0.), "source": "full640"}
            original_cands = get_tile_candidates(model, image, conf=.15, start_offset=0)
            dense_cands = get_tile_candidates(model, image, views=dense_tiles(image), conf=.05,
                                              start_offset=100)
            tile_cands = original_cands + dense_cands
            kept_old = legacy_two(original_cands, base)
            kept_diverse, clusters = diverse_pool(tile_cands)
            all_pool = tile_cands
            # Score base plus every saved candidate using the frozen OOF risk model.
            base_risk = float(risk_model.predict(matrix_features(image, [base] + tile_cands))[0])
            all_scores = risk_model.predict(matrix_features(image, [base] + all_pool)).astype(float).tolist()
            old_pool = kept_old
            diverse_pool_rows = kept_diverse
            old_scores = risk_model.predict(matrix_features(image, [base] + old_pool)).astype(float).tolist() if old_pool else [base_risk]
            diverse_scores = risk_model.predict(matrix_features(image, [base] + diverse_pool_rows)).astype(float).tolist() if diverse_pool_rows else [base_risk]
            selected_all, dec_all = choose(base, all_pool, all_scores, local_margin, remote_margin)
            selected_old, dec_old = choose(base, old_pool, old_scores, local_margin, remote_margin)
            selected_div, dec_div = choose(base, diverse_pool_rows, diverse_scores, local_margin, remote_margin)
            primary = max(labels[name]["objects"], key=lambda obj: rescue.area(obj["box"]))
            gt = primary["point"]
            # Selectors above never consult GT; distances below are diagnostic only.
            errors = lambda c: math.dist(gt, c["point"])
            oracle = min(tile_cands, key=errors) if tile_cands else None
            oracle_initial = min(original_cands, key=errors) if original_cands else None
            oracle_dense = min(dense_cands, key=errors) if dense_cands else None
            records.append({"image": name, "gt": gt, "base": base, "candidate_count": len(tile_cands),
                            "initial_candidate_count": len(original_cands), "dense_candidate_count": len(dense_cands),
                            "spatial_clusters": len(clusters), "legacy_retained": len(kept_old),
                            "diverse_retained": len(kept_diverse),
                            "near_edge_candidates": sum(c["near_tile_edge"] for c in tile_cands),
                            "multi_tile_supported_clusters": sum(len({c["tile_id"] for c in cl}) >= 2 for cl in clusters),
                            "oracle_error_px": errors(oracle) if oracle else None,
                            "oracle_initial_error_px": errors(oracle_initial) if oracle_initial else None,
                            "oracle_dense_error_px": errors(oracle_dense) if oracle_dense else None,
                            "legacy": {"selected": selected_old, "decision": dec_old, "error_px": errors(selected_old)},
                            "all_candidates": {"selected": selected_all, "decision": dec_all, "error_px": errors(selected_all)},
                            "diverse": {"selected": selected_div, "decision": dec_div, "error_px": errors(selected_div)},
                            "legacy_kept": kept_old, "diverse_kept": diverse_pool_rows,
                            "initial_candidates": original_cands, "dense_candidates": dense_cands,
                            "candidates": tile_cands})
            oracle_error = errors(oracle) if oracle else None
            print(f"{index}/{len(NAMES)} {name}: pool={len(tile_cands)}, diverse={len(kept_diverse)}, "
                  f"base={errors(base):.1f}px, diverse={errors(selected_div):.1f}px, "
                  f"oracle={oracle_error if oracle_error is not None else 'none'}", flush=True)
    report = {"protocol": "Frozen V4 full640 base; nine overlapping 960px tiles; all tile detections at conf>=.15. "
                          "Candidate pools are compared using the risk model trained on grouped OOF and margins locked on train-stop. "
                          "No GT enters candidate retention or selection; GT is used only for post-hoc error and oracle coverage. "
                          "These six cases were selected validation failures, so this is a targeted diagnostic, not an unbiased benchmark.",
              "tile_conf": TILE_CONF, "dense_tile_conf": .05, "initial_tile_grid": "3x3 at 45% tile extent, conf .15",
              "dense_tile_grid": "4x4 at 45% tile extent, conf .05",
              "tile_size": TILE_SIZE, "max_diverse": MAX_DIVERSE,
              "local_margin": local_margin, "remote_margin": remote_margin, "records": records}
    (OUT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    fields = ["image", "candidate_count", "initial_candidate_count", "dense_candidate_count",
              "spatial_clusters", "legacy_retained", "diverse_retained",
              "near_edge_candidates", "multi_tile_supported_clusters", "base_error_px", "legacy_error_px",
              "all_candidates_error_px", "diverse_error_px", "oracle_error_px", "oracle_initial_error_px",
              "oracle_dense_error_px", "diverse_changed"]
    with (OUT / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in records:
            w.writerow({"image": r["image"], "candidate_count": r["candidate_count"],
                        "initial_candidate_count": r["initial_candidate_count"],
                        "dense_candidate_count": r["dense_candidate_count"],
                        "spatial_clusters": r["spatial_clusters"], "legacy_retained": r["legacy_retained"],
                        "diverse_retained": r["diverse_retained"], "near_edge_candidates": r["near_edge_candidates"],
                        "multi_tile_supported_clusters": r["multi_tile_supported_clusters"],
                        "base_error_px": round(math.dist(r["gt"], r["base"]["point"]), 3),
                        "legacy_error_px": round(r["legacy"]["error_px"], 3),
                        "all_candidates_error_px": round(r["all_candidates"]["error_px"], 3),
                        "diverse_error_px": round(r["diverse"]["error_px"], 3),
                        "oracle_error_px": round(r["oracle_error_px"], 3) if r["oracle_error_px"] is not None else "",
                        "oracle_initial_error_px": round(r["oracle_initial_error_px"], 3) if r["oracle_initial_error_px"] is not None else "",
                        "oracle_dense_error_px": round(r["oracle_dense_error_px"], 3) if r["oracle_dense_error_px"] is not None else "",
                        "diverse_changed": r["diverse"]["decision"]["changed"]})
    print("REPORT", OUT / "report.json", flush=True)


if __name__ == "__main__":
    main()

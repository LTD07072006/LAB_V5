"""Ablate visual label review and error/scene weights for the V4 point selector."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict

import joblib

from audit_v4_training_labels import DATA, OUT, STRATA, load, near, stratum
from benchmark_v4_crop_selector import base_point, enrich, fit, measure, probabilities, rank, selector_point, signature
from collect_v4_crop_views import read

MARGIN = .025


def scene_clusters(rows, data, manual):
    names = [r["image"] for r in rows]
    parent = dict.fromkeys(names)

    def root(name):
        while parent[name] is not None:
            name = parent[name]
        return name

    def merge(first, second):
        a, b = root(first), root(second)
        if a != b:
            parent[b] = a

    observed = []
    for name in names:
        image = signature(data / "train/images" / name)
        for other_name, other_image in observed:
            if near(image, other_image):
                merge(other_name, name)
        observed.append((name, image))
    for group in manual.values():
        members = [name for name in group if name in parent]
        for name in members[1:]:
            merge(members[0], name)
    return {name: root(name) for name in names}


def balanced_weights(rows, scenes):
    groups = Counter(scenes.values())
    tags = {r["image"]: stratum(math.dist(r["gt_px"], r["selected"]["point"])) for r in rows}
    scene_adjusted = {name: 1 / groups[scene] for name, scene in scenes.items()}
    mass = Counter()
    for name, weight in scene_adjusted.items():
        mass[tags[name]] += weight
    weights = {name: weight / math.sqrt(mass[tags[name]]) for name, weight in scene_adjusted.items()}
    by_scene = Counter()
    for name, weight in weights.items():
        by_scene[scenes[name]] += weight
    # Bound the contribution of a rare stratum coming from a single scene.
    cap = 2 * sum(by_scene.values()) / len(by_scene)
    for name in weights:
        weights[name] *= min(1, cap/by_scene[scenes[name]])
    normalization = len(rows) / sum(weights.values())
    weights = {name: weight * normalization for name, weight in weights.items()}
    by_stratum = {tag: {"images": sum(g == tag for g in tags.values()),
                        "weight_fraction": sum(w for name, w in weights.items() if tags[name] == tag)/len(rows)}
                  for tag in STRATA}
    scene_weight = Counter()
    for name, weight in weights.items():
        scene_weight[scenes[name]] += weight
    stats = {"groups": len(groups), "groups_with_multiple_images": sum(n > 1 for n in groups.values()),
             "largest_group_images": max(groups.values()),
             "largest_group_raw_fraction": max(groups.values()) / len(rows),
             "maximum_weighted_group_fraction": max(scene_weight.values()) / len(rows),
             "strata": by_stratum}
    return weights, stats


def approved(reference, result):
    return (result["median_px"] <= reference["median_px"] and result["p90_px"] <= reference["p90_px"]
            and result["within25"] >= reference["within25"] and result["within50"] >= reference["within50"]
            and rank(result) < rank(reference))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=type(DATA), default=DATA)
    parser.add_argument("--output", type=type(OUT), default=OUT)
    args = parser.parse_args()
    decisions = read(OUT / "review_decisions.json")
    sample = read(OUT / "audit_sample.json")
    reviewed = decisions["decisions"]
    if set(reviewed) != {r["image"] for r in sample}:
        raise ValueError("Review decisions must cover the frozen audit sample")
    manual = decisions["manual_scene_groups"]
    splits = load()
    # Remove visually confirmed scene overlap in every training arm.
    linked_to_validation = {name for group in manual.values() if any(n.startswith("val_") for n in group)
                            for name in group if name.startswith("train_")}
    train = [row for row in splits["train"] if row["image"] not in linked_to_validation]
    validation = splits["validation"]
    gold = splits["gold"]
    excluded = {name for name, (decision, *_) in reviewed.items() if decision == "exclude"}
    clean_train = [row for row in train if row["image"] not in excluded]
    clean_val = [row for row in validation if row["image"] not in excluded]
    for rows in (train, validation, gold):
        enrich(rows)
    weights, distribution = balanced_weights(clean_train, scene_clusters(clean_train, args.data, manual))
    reference = measure(clean_val, base_point)["metrics"]
    variants = {"control": (train, None), "review_only": (clean_train, None), "review_balanced": (clean_train, weights)}
    val_results, models, training = {}, {}, {}
    for name, (rows, weights_for_variant) in variants.items():
        models[name], training[name] = fit(rows, weights_for_variant)
        probabilities(validation, models[name])
        metric = measure(clean_val, lambda r: selector_point(r, MARGIN))["metrics"]
        val_results[name] = {"cleaned": metric, "approved": approved(reference, metric),
                             "original": measure(validation, lambda r: selector_point(r, MARGIN))["metrics"]}

    eligible = [name for name, result in val_results.items() if result["approved"]]
    locked = min(eligible, key=lambda name: rank(val_results[name]["cleaned"])) if eligible else None
    gold_results = {"v4": measure(gold, base_point, True)}
    for name, model in models.items():
        probabilities(gold, model)
        gold_results[name] = measure(gold, lambda r: selector_point(r, MARGIN), True)
    val_reference = {"cleaned": reference, "original": measure(validation, base_point)["metrics"]}
    actual = gold_results["v4"]["metrics"]
    if (actual["n"], actual["detected"], actual["within25"], actual["within50"]) != (200, 200, 164, 181):
        raise ValueError("Gold-200 baseline changed")
    review_counts = defaultdict(Counter)
    for row in sample:
        review_counts[row["split"]][reviewed[row["image"]][0]] += 1
    report = {
        "protocol": {"fixed_v4_boxes": True, "fixed_selector_margin": MARGIN,
                     "weights": "Inverse scene size, tempered inverse error-stratum mass, capped scene mass.",
                     "error_bins_px": {"easy": [0,15], "near25": [15,35], "near50": [35,65], "large": [65,None]},
                     "scene_proxy": "Image similarity and visually identified scenes; clip identifiers unavailable.",
                     "validation_guard": "Median, PCK25, PCK50 and P90 must be at least as good as V4, with an improvement."},
        "audit_counts": review_counts, "manual_train_validation_overlap_removed": sorted(linked_to_validation),
        "effective_exclusions": {"train": sorted(r["image"] for r in train if r["image"] in excluded),
                                 "validation": sorted(r["image"] for r in validation if r["image"] in excluded)},
        "training": training, "balance": distribution,
        "validation_baseline": val_reference, "validation": val_results, "validation_choice": locked,
        "gold200": gold_results,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    joblib.dump({"models": models["review_balanced"], "margin": MARGIN, "validation_choice": locked},
                args.output / "balanced_selector.joblib")
    print("audit", dict(review_counts), "train", training, "balance", distribution)
    print("validation", val_reference, val_results, "locked", locked)
    print("Gold-200", {name: value["metrics"] for name, value in gold_results.items()})


if __name__ == "__main__":
    main()

"""Train-only fusion of AEGG-FD image centre with frozen V4 flame-foot output."""
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DATA = PROJECT / "DDAF_Reproduction/work/data"
TRAIN_CACHE = PROJECT / "output/v4_sam2_mask_foot/cache/train"
VAL_ROWS = PROJECT / "DDAF_Reproduction/results/v4_validation_640_cpu/per_image.csv"
OUT = HERE / "results/fusion"
sys.path.insert(0, str(HERE))
from aegg_fd_compare import aegg_fd_point  # noqa: E402


def features(box, v4, fd, shape, maxgray):
    h_img, w_img = shape
    x1, y1, x2, y2 = map(float, box)
    w, h = max(1., x2-x1), max(1., y2-y1)
    return np.asarray([
        (v4[0]-x1)/w, (v4[1]-y1)/h,
        (fd[0]-x1)/w, (fd[1]-y1)/h,
        (fd[0]-v4[0])/w, (fd[1]-v4[1])/h,
        math.log(w/w_img), math.log(h/h_img), math.log(w/h),
        ((x1+x2)/2)/w_img, ((y1+y2)/2)/h_img,
        maxgray/255.,
    ], dtype=np.float64)


def maxgray_for(image, box):
    x1, y1, x2, y2 = map(float, box)
    x0, y0 = max(0, int(math.floor(x1))), max(0, int(math.floor(y1)))
    xx, yy = min(image.shape[1], int(math.ceil(x2))), min(image.shape[0], int(math.ceil(y2)))
    gray = cv2.cvtColor(image[y0:yy, x0:xx], cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    opened = cv2.morphologyEx(blur, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    return float(opened.max())


def load_train(method):
    xs, ys = [], []
    for path in sorted(TRAIN_CACHE.glob("*.npz")):
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["metadata"]))
        if not meta.get("v4"):
            continue
        img = cv2.imread(str(DATA / "train/images" / meta["image"]))
        if img is None:
            continue
        fd, score = aegg_fd_point(img, meta["box"], method)
        xs.append(features(meta["box"], meta["v4"], fd, img.shape[:2], score))
        x1, y1, x2, y2 = meta["box"]
        ys.append([(meta["gt"][0]-meta["v4"][0])/max(1., x2-x1),
                   (meta["gt"][1]-meta["v4"][1])/max(1., y2-y1)])
    return np.asarray(xs), np.asarray(ys)


def fit_standardized(x, y, alpha):
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-8] = 1.
    z = (x-mean)/scale
    design = np.column_stack([np.ones(len(z)), z])
    penalty = np.eye(design.shape[1]) * alpha
    penalty[0, 0] = 0.
    coef = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return mean, scale, coef


def predict(x, model):
    mean, scale, coef = model
    z = (x-mean)/scale
    return np.column_stack([np.ones(len(z)), z]) @ coef


def cv_alpha(x, y, widths, heights):
    rng = np.random.default_rng(20261111)
    order = rng.permutation(len(x))
    folds = np.array_split(order, 5)
    scores = []
    for alpha in (.001, .01, .1, 1., 10., 100.):
        errors = []
        for fold in folds:
            train_idx = np.setdiff1d(order, fold, assume_unique=True)
            model = fit_standardized(x[train_idx], y[train_idx], alpha)
            delta = predict(x[fold], model)
            errors.extend(np.sqrt((delta[:, 0]*widths[fold])**2 + (delta[:, 1]*heights[fold])**2))
        scores.append((float(np.mean(errors)), alpha))
    return min(scores)[1], scores


def cv_alpha_axis(x, y, size, axis):
    rng = np.random.default_rng(20261111 + axis)
    order = rng.permutation(len(x))
    folds = np.array_split(order, 5)
    scores = []
    for alpha in (.001, .01, .1, 1., 10., 100.):
        errors = []
        for fold in folds:
            train_idx = np.setdiff1d(order, fold, assume_unique=True)
            model = fit_standardized(x[train_idx], y[train_idx, axis:axis+1], alpha)
            delta = predict(x[fold], model).reshape(-1)
            errors.extend(np.abs(delta * size[fold]))
        scores.append((float(np.mean(errors)), alpha))
    return min(scores)[1], scores


def metrics(errors):
    e = np.asarray(errors, dtype=float)
    return {"n": int(len(e)), "mae_px": float(e.mean()), "median_px": float(np.median(e)),
            "p90_px": float(np.quantile(e, .9)),
            **{f"pck{t}_count": int((e <= t).sum()) for t in (5, 25, 50)}}


def run(method):
    xtr, ytr = load_train(method)
    # Reconstruct train box sizes from cached examples to score inner CV in pixels.
    widths, heights = [], []
    for path in sorted(TRAIN_CACHE.glob("*.npz")):
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["metadata"]))
        if meta.get("v4"):
            widths.append(max(1., meta["box"][2]-meta["box"][0]))
            heights.append(max(1., meta["box"][3]-meta["box"][1]))
    widths, heights = np.asarray(widths), np.asarray(heights)
    if len(xtr) < 80:
        raise RuntimeError(f"Only {len(xtr)} usable train samples")
    alpha, cv_scores = cv_alpha(xtr, ytr, widths, heights)
    model = fit_standardized(xtr, ytr, alpha)
    alpha_x, cv_x = cv_alpha_axis(xtr, ytr, widths, 0)
    model_x = fit_standardized(xtr, ytr[:, 0:1], alpha_x)
    alpha_y, cv_y = cv_alpha_axis(xtr, ytr, heights, 1)
    model_y = fit_standardized(xtr, ytr[:, 1:2], alpha_y)

    val = []
    with VAL_ROWS.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if not row["v4_box"] or not row["v4_px"] or not row["gt_px"]:
                continue
            name = row["image"]
            box, v4, gt = json.loads(row["v4_box"]), json.loads(row["v4_px"]), json.loads(row["gt_px"])
            img = cv2.imread(str(DATA / "val/images" / name))
            fd, score = aegg_fd_point(img, box, method)
            x = features(box, v4, fd, img.shape[:2], score)[None]
            dxy = predict(x, model)[0]
            dx_only = float(predict(x, model_x)[0, 0])
            dy_only = float(predict(x, model_y)[0, 0])
            bw, bh = max(1., box[2]-box[0]), max(1., box[3]-box[1])
            fused = [float(v4[0]+dxy[0]*bw), float(v4[1]+dxy[1]*bh)]
            fused_x = [float(v4[0]+dx_only*bw), float(v4[1])]
            fused_y = [float(v4[0]), float(v4[1]+dy_only*bh)]
            val.append({"image": name, "gt_px": gt, "v4_px": v4, "fd_center_px": fd,
                        "fused_px": fused, "v4_error_px": float(row["v4_error_px"]),
                        "fd_error_px": math.dist(fd, gt), "fused_error_px": math.dist(fused, gt),
                        "fused_x_only_px": fused_x, "fused_x_only_error_px": math.dist(fused_x, gt),
                        "fused_y_only_px": fused_y, "fused_y_only_error_px": math.dist(fused_y, gt),
                        "fd_max_gray": score, "box": box})

    v4e = [r["v4_error_px"] for r in val]
    fde = [r["fd_error_px"] for r in val]
    fuse = [r["fused_error_px"] for r in val]
    report = {"protocol": "Frozen V4; AEGG-FD image-processing center as train-only correction feature; train CV selects ridge alpha; validation scored once.",
              "test_split_used": False, "method": method, "train_examples": len(xtr),
              "ridge_alpha_selected_by_5fold_train_cv": alpha,
              "train_cv_mae_candidates_px": {str(a): s for s,a in cv_scores},
              "validation_examples": len(val), "v4": metrics(v4e), "aegg_fd_center_direct": metrics(fde),
              "v4_plus_aegg_fd_train_only_fusion": metrics(fuse),
              "x_axis_only": {"alpha": alpha_x, "train_cv_mae_abs_x_px": min(cv_x)[0],
                              "metrics": metrics([r["fused_x_only_error_px"] for r in val]),
                              "x_mae_px": float(np.mean([abs(r["fused_x_only_px"][0]-r["gt_px"][0]) for r in val]))},
              "y_axis_only": {"alpha": alpha_y, "train_cv_mae_abs_y_px": min(cv_y)[0],
                              "metrics": metrics([r["fused_y_only_error_px"] for r in val]),
                              "y_mae_px": float(np.mean([abs(r["fused_y_only_px"][1]-r["gt_px"][1]) for r in val]))},
              "paired_fusion": {"improved": sum(b<a for a,b in zip(v4e,fuse)),
                                "worsened": sum(b>a for a,b in zip(v4e,fuse)),
                                "mean_delta_fused_minus_v4_px": float(np.mean(np.asarray(fuse)-np.asarray(v4e)))},
              "note": "AEGG-FD paper locates flame centre, while this project labels flame_foot. This is a transfer/fusion experiment, not a same-target reproduction; V4 remains unchanged."}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{method}_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with (OUT / f"{method}_per_image.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(val[0]))
        writer.writeheader()
        writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                          for k,v in r.items()} for r in val)
    print(json.dumps({k: report[k] for k in ("method", "train_examples", "ridge_alpha_selected_by_5fold_train_cv",
              "validation_examples", "v4", "aegg_fd_center_direct", "v4_plus_aegg_fd_train_only_fusion", "paired_fusion")}, indent=2))


if __name__ == "__main__":
    for variant in ("aegg_fd_open3", "gray_gaussian_max"):
        run(variant)

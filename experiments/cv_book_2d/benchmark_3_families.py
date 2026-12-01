"""
Benchmark 3 Vision Backbone Families on EuroSAT (2D Image Classification + Grad-CAM + Occlusion Robustness)
Directly aligned with:
  - Giao trinh Thi giac may (Le Thanh Ha), Chapter 7:
    * Sec 7.2.1 (CNN): EfficientNetV2-S (23.9M)
    * Sec 7.2.2.3 (Transformer/Hybrid): MaxViT-Tiny (30.9M)
    * Sec 7.2.4 (Post-Transformer 2024-2025): MambaOut-Tiny (26.5M, CVPR 2025)
    * Sec 7.2.2.E: Grad-CAM interpretability & occlusion robustness
    * Sec 7.3.1: Stratified leak-free train/val/test split
    * Sec 7.4.1-7.4.2: Transfer learning (Linear Probe on out-of-domain satellite imagery)
    * Sec 7.5.2-7.5.3: Accuracy, Macro-F1, Top-3 Acc, Params, GFLOPs, CPU Latency/FPS
"""

import os
import sys
import json
import time
import csv
from pathlib import Path

# Keep caches on drive D (C: has limited space) and fix Windows OpenBLAS/SSL
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("HF_HOME", "D:/LAB/.hf_cache")
os.environ.setdefault("TORCH_HOME", "D:/LAB/.torch_cache")
import certifi
os.environ["SSL_CERT_FILE"] = certifi.where()

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import EuroSAT
from PIL import Image
import timm
from timm.data import resolve_model_data_config, create_transform
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2


SEED = 42
DATASET_ROOT = Path("D:/LAB/datasets_2d/eurosat")
OUT_DIR = Path("d:/LAB/FireGrounder-V3/experiments/cv_book_2d/output")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Balanced stratified split sizes per class (10 classes -> 300 / 100 / 200 = 800 passes incl. occluded)
TRAIN_PER_CLASS = 30
VAL_PER_CLASS = 10
TEST_PER_CLASS = 20
BATCH_SIZE = 32
INPUT_SIZE = (3, 224, 224)

MODELS = [
    {
        "label": "EfficientNetV2-S",
        "family": "CNN (Mục 7.2.1)",
        "timm_name": "efficientnetv2_rw_s.ra2_in1k",
    },
    {
        "label": "MaxViT-Tiny",
        "family": "Transformer/Hybrid (Mục 7.2.2.3)",
        "timm_name": "maxvit_tiny_tf_224.in1k",
    },
    {
        "label": "MambaOut-Tiny",
        "family": "Post-Transformer (Mục 7.2.4)",
        "timm_name": "mambaout_tiny.in1k",
    },
]

GRADCAM_CLASSES = ["Highway", "River", "Industrial", "Residential", "Forest", "SeaLake"]


def build_stratified_split(ds: EuroSAT, seed: int = SEED):
    split_file = OUT_DIR / f"eurosat_split_seed{seed}_{TRAIN_PER_CLASS}_{VAL_PER_CLASS}_{TEST_PER_CLASS}.json"
    if split_file.exists():
        with open(split_file, "r", encoding="utf-8") as f:
            return json.load(f)

    rng = np.random.default_rng(seed)
    targets = np.array(ds.targets)
    train_idx, val_idx, test_idx = [], [], []
    for cls_id in range(len(ds.classes)):
        cls_indices = np.where(targets == cls_id)[0]
        rng.shuffle(cls_indices)
        n_tr = TRAIN_PER_CLASS
        n_va = VAL_PER_CLASS
        n_te = TEST_PER_CLASS
        train_idx.extend(cls_indices[:n_tr].tolist())
        val_idx.extend(cls_indices[n_tr : n_tr + n_va].tolist())
        test_idx.extend(cls_indices[n_tr + n_va : n_tr + n_va + n_te].tolist())

    # Sanity check: zero overlap (no data leakage)
    assert len(set(train_idx) & set(val_idx)) == 0
    assert len(set(train_idx) & set(test_idx)) == 0
    assert len(set(val_idx) & set(test_idx)) == 0

    split = {
        "seed": seed,
        "classes": ds.classes,
        "train": train_idx,
        "val": val_idx,
        "test": test_idx,
    }
    with open(split_file, "w", encoding="utf-8") as f:
        json.dump(split, f, indent=2)
    return split


class CenterOccludeTransform:
    """Applies base transform, then masks out a centered square patch (fraction of H, W)."""

    def __init__(self, base_transform, frac: float = 0.5):
        # frac=0.5 of H and W -> 25% of total image area occluded
        self.base_transform = base_transform
        self.frac = frac

    def __call__(self, img):
        t = self.base_transform(img).clone()
        _, h, w = t.shape
        ch, cw = int(h * self.frac), int(w * self.frac)
        y0 = (h - ch) // 2
        x0 = (w - cw) // 2
        t[:, y0 : y0 + ch, x0 : x0 + cw] = 0.0
        return t


def profile_model(model: nn.Module, input_size=(1, 3, 224, 224)):
    model.eval()
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    x = torch.randn(*input_size)

    # FLOPs using PyTorch 2.x FlopCounterMode
    gflops = None
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc:
            with torch.no_grad():
                _ = model(x)
        gflops = fc.get_total_flops() / 1e9
    except Exception as e:
        print(f"  [warn] FlopCounterMode failed: {e}")

    # CPU latency (single image, 3 warmup + 15 timed)
    with torch.no_grad():
        for _ in range(3):
            _ = model(x)
        t0 = time.perf_counter()
        n_runs = 15
        for _ in range(n_runs):
            _ = model(x)
        elapsed = (time.perf_counter() - t0) / n_runs
    latency_ms = elapsed * 1000.0
    fps = 1.0 / elapsed
    return params_m, gflops, latency_ms, fps


@torch.no_grad()
def extract_features(model: nn.Module, loader: DataLoader):
    model.eval()
    feats_list, labels_list = [], []
    for imgs, labels in loader:
        f = model.forward_features(imgs)
        pooled = model.forward_head(f, pre_logits=True)
        if pooled.ndim > 2:
            pooled = pooled.flatten(1)
        feats_list.append(pooled.cpu().numpy())
        labels_list.append(labels.numpy())
    return np.concatenate(feats_list, axis=0), np.concatenate(labels_list, axis=0)


class GradCAMWrapper(nn.Module):
    """Wraps a timm backbone + trained StandardScaler + LogisticRegression head as a single differentiable nn.Module."""

    def __init__(self, backbone: nn.Module, scaler: StandardScaler, clf: LogisticRegression):
        super().__init__()
        self.backbone = backbone
        mean = torch.tensor(scaler.mean_, dtype=torch.float32)
        scale = torch.tensor(scaler.scale_, dtype=torch.float32)
        self.register_buffer("feat_mean", mean)
        self.register_buffer("feat_scale", scale)

        in_dim = clf.coef_.shape[1]
        num_classes = clf.coef_.shape[0]
        self.head = nn.Linear(in_dim, num_classes)
        with torch.no_grad():
            self.head.weight.copy_(torch.tensor(clf.coef_, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(clf.intercept_, dtype=torch.float32))

    def compute_gradcam(self, x: torch.Tensor, target_class: int | None = None):
        self.eval()
        self.zero_grad(set_to_none=True)

        feat = self.backbone.forward_features(x)
        feat.retain_grad()

        pooled = self.backbone.forward_head(feat, pre_logits=True)
        if pooled.ndim > 2:
            pooled = pooled.flatten(1)
        normed = (pooled - self.feat_mean) / self.feat_scale
        logits = self.head(normed)
        probs = F.softmax(logits, dim=1)
        pred_cls = int(logits.argmax(dim=1).item())
        pred_conf = float(probs[0, pred_cls].item())
        cls_id = pred_cls if target_class is None else target_class

        score = logits[0, cls_id]
        score.backward()

        grads = feat.grad[0].detach()
        acts = feat[0].detach()

        # Detect NHWC vs NCHW: MambaOut outputs (H, W, C); EfficientNet/MaxViT output (C, H, W)
        if acts.ndim == 3:
            if acts.shape[0] == acts.shape[1] and acts.shape[2] > acts.shape[0]:
                # (H, W, C) -> (C, H, W)
                acts = acts.permute(2, 0, 1)
                grads = grads.permute(2, 0, 1)
        else:
            raise ValueError(f"Unexpected feature shape for Grad-CAM: {acts.shape}")

        weights = grads.mean(dim=(1, 2), keepdim=True)  # (C, 1, 1)
        cam = (weights * acts).sum(dim=0)
        cam = F.relu(cam).cpu().numpy()
        if cam.max() > 1e-8:
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)
        return cam, pred_cls, pred_conf


def overlay_cam(rgb_pil: Image.Image, cam: np.ndarray, size: int = 224, alpha: float = 0.45):
    rgb = np.array(rgb_pil.resize((size, size), Image.BICUBIC))
    cam_resized = cv2.resize(cam, (size, size), interpolation=cv2.INTER_CUBIC)
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    blended = np.uint8(np.clip((1.0 - alpha) * rgb + alpha * heatmap, 0, 255))
    return rgb, blended


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("Loading EuroSAT dataset...")
    base_ds = EuroSAT(root=str(DATASET_ROOT), download=False)
    split = build_stratified_split(base_ds, seed=SEED)
    classes = split["classes"]
    print(
        f"Split ready: train={len(split['train'])}, val={len(split['val'])}, "
        f"test={len(split['test'])}, classes={len(classes)}"
    )

    # Pick 1 representative test sample per target Grad-CAM class
    targets = np.array(base_ds.targets)
    gradcam_indices = []
    for cname in GRADCAM_CLASSES:
        cid = classes.index(cname)
        # First test index of this class
        idx = next(i for i in split["test"] if targets[i] == cid)
        gradcam_indices.append((cname, cid, idx))

    results = []
    gradcam_panels = {m["label"]: [] for m in MODELS}
    orig_images = []

    for cname, cid, idx in gradcam_indices:
        pil_img, _ = base_ds[idx]
        orig_images.append((cname, pil_img))

    for cfg in MODELS:
        label = cfg["label"]
        tname = cfg["timm_name"]
        print(f"\n=== [{label}] ({tname}) ===")

        model = timm.create_model(tname, pretrained=True, num_classes=0)
        data_cfg = resolve_model_data_config(model)
        data_cfg["input_size"] = INPUT_SIZE  # Fair matched 224x224 across all 3 families
        eval_tf = create_transform(**data_cfg, is_training=False)
        occ_tf = CenterOccludeTransform(eval_tf, frac=0.5)

        # Profile backbone + 10-class head
        full_for_profile = timm.create_model(tname, pretrained=False, num_classes=len(classes))
        params_m, gflops, latency_ms, fps = profile_model(full_for_profile)
        del full_for_profile
        print(
            f"  Profile: Params={params_m:.2f}M | GFLOPs={gflops:.2f} | "
            f"CPU Latency={latency_ms:.1f} ms/img ({fps:.1f} FPS)"
        )

        # Build loaders with model-specific transform
        ds_eval = EuroSAT(root=str(DATASET_ROOT), download=False, transform=eval_tf)
        ds_occ = EuroSAT(root=str(DATASET_ROOT), download=False, transform=occ_tf)

        tr_loader = DataLoader(Subset(ds_eval, split["train"]), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        va_loader = DataLoader(Subset(ds_eval, split["val"]), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        te_loader = DataLoader(Subset(ds_eval, split["test"]), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        te_occ_loader = DataLoader(Subset(ds_occ, split["test"]), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

        t0 = time.perf_counter()
        X_tr, y_tr = extract_features(model, tr_loader)
        X_va, y_va = extract_features(model, va_loader)
        X_te, y_te = extract_features(model, te_loader)
        X_occ, y_occ = extract_features(model, te_occ_loader)
        feat_sec = time.perf_counter() - t0
        print(f"  Feature extraction ({X_tr.shape[1]}-dim) done in {feat_sec:.1f}s")

        # Fit scaler strictly on train (prevent data leakage)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_va_s = scaler.transform(X_va)
        X_te_s = scaler.transform(X_te)
        X_occ_s = scaler.transform(X_occ)

        # Select best regularization C on val set
        best_c, best_va_f1, best_clf = None, -1.0, None
        for c_val in [0.01, 0.05, 0.1, 0.5, 1.0, 5.0]:
            clf = LogisticRegression(C=c_val, max_iter=1000, random_state=SEED)
            clf.fit(X_tr_s, y_tr)
            va_pred = clf.predict(X_va_s)
            va_f1 = f1_score(y_va, va_pred, average="macro")
            if va_f1 > best_va_f1:
                best_va_f1 = va_f1
                best_c = c_val
                best_clf = clf

        # Evaluate on clean test & center-occluded test
        te_pred = best_clf.predict(X_te_s)
        te_prob = best_clf.predict_proba(X_te_s)
        occ_pred = best_clf.predict(X_occ_s)

        acc = float(accuracy_score(y_te, te_pred))
        macro_f1 = float(f1_score(y_te, te_pred, average="macro"))
        top3 = float(top_k_accuracy_score(y_te, te_prob, k=3))
        per_cls_f1 = f1_score(y_te, te_pred, average=None).tolist()
        cm = confusion_matrix(y_te, te_pred).tolist()

        occ_acc = float(accuracy_score(y_occ, occ_pred))
        occ_f1 = float(f1_score(y_occ, occ_pred, average="macro"))
        occ_drop = acc - occ_acc

        print(
            f"  Best C={best_c} (val F1={best_va_f1*100:.2f}%) -> "
            f"Test Acc={acc*100:.2f}% | Macro-F1={macro_f1*100:.2f}% | Top-3={top3*100:.2f}% | "
            f"Occluded(25%) Acc={occ_acc*100:.2f}% (drop {occ_drop*100:.2f}pp)"
        )

        # Compute Grad-CAM on the 6 representative test images
        wrapper = GradCAMWrapper(model, scaler, best_clf)
        for cname, cid, idx in gradcam_indices:
            pil_img, _ = base_ds[idx]
            inp = eval_tf(pil_img).unsqueeze(0)
            cam, pred_cls, pred_conf = wrapper.compute_gradcam(inp, target_class=None)
            _, blended = overlay_cam(pil_img, cam, size=224, alpha=0.45)
            gradcam_panels[label].append(
                {
                    "gt": cname,
                    "pred": classes[pred_cls],
                    "conf": pred_conf,
                    "correct": pred_cls == cid,
                    "img": blended,
                }
            )

        results.append(
            {
                "model": label,
                "family": cfg["family"],
                "timm_name": tname,
                "feat_dim": int(X_tr.shape[1]),
                "params_M": round(params_m, 2),
                "gflops": round(gflops, 2) if gflops is not None else None,
                "cpu_latency_ms": round(latency_ms, 2),
                "cpu_fps": round(fps, 2),
                "best_C": best_c,
                "val_macro_f1": round(best_va_f1 * 100, 2),
                "test_acc": round(acc * 100, 2),
                "test_macro_f1": round(macro_f1 * 100, 2),
                "test_top3_acc": round(top3 * 100, 2),
                "occ25_acc": round(occ_acc * 100, 2),
                "occ25_macro_f1": round(occ_f1 * 100, 2),
                "occ25_drop_pp": round(occ_drop * 100, 2),
                "per_class_f1": {classes[i]: round(per_cls_f1[i] * 100, 2) for i in range(len(classes))},
                "confusion_matrix": cm,
            }
        )
        # Incremental save after each model so results are available immediately
        with open(OUT_DIR / "results_summary.json", "w", encoding="utf-8") as f:
            json.dump({"dataset": "EuroSAT", "split": {"train": len(split["train"]), "val": len(split["val"]), "test": len(split["test"])}, "results": results}, f, indent=2, ensure_ascii=False)
        print(f"  [saved] Incremental results updated ({len(results)}/{len(MODELS)} models)", flush=True)

    # Save JSON and CSV summaries
    with open(OUT_DIR / "results_summary.json", "w", encoding="utf-8") as f:
        json.dump({"dataset": "EuroSAT", "split": {"train": len(split["train"]), "val": len(split["val"]), "test": len(split["test"])}, "results": results}, f, indent=2, ensure_ascii=False)

    csv_fields = [
        "model", "family", "params_M", "gflops", "cpu_latency_ms", "cpu_fps",
        "val_macro_f1", "test_acc", "test_macro_f1", "test_top3_acc",
        "occ25_acc", "occ25_drop_pp"
    ]
    with open(OUT_DIR / "results_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in results:
            w.writerow({k: r[k] for k in csv_fields})

    # Plot 1: Grad-CAM 6x4 comparison grid
    n_rows = len(orig_images)
    n_cols = 1 + len(MODELS)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.4 * n_cols, 3.1 * n_rows), dpi=140)
    col_titles = ["Original (EuroSAT)"] + [f"{m['label']}\n({m['family'].split(' (')[0]})" for m in MODELS]

    for r_i, (cname, pil_img) in enumerate(orig_images):
        axes[r_i, 0].imshow(pil_img.resize((224, 224), Image.BICUBIC))
        axes[r_i, 0].set_ylabel(cname, fontsize=11, fontweight="bold")
        axes[r_i, 0].set_xticks([])
        axes[r_i, 0].set_yticks([])
        if r_i == 0:
            axes[r_i, 0].set_title(col_titles[0], fontsize=11, fontweight="bold")

        for c_i, m in enumerate(MODELS, start=1):
            p = gradcam_panels[m["label"]][r_i]
            axes[r_i, c_i].imshow(p["img"])
            axes[r_i, c_i].set_xticks([])
            axes[r_i, c_i].set_yticks([])
            color = "#1b7a2f" if p["correct"] else "#c62828"
            axes[r_i, c_i].set_xlabel(
                f"Pred: {p['pred']} ({p['conf']*100:.1f}%)",
                fontsize=9.5,
                color=color,
                fontweight="bold",
            )
            if r_i == 0:
                axes[r_i, c_i].set_title(col_titles[c_i], fontsize=11, fontweight="bold")

    fig.suptitle(
        "Grad-CAM Comparison: CNN vs. Transformer/Hybrid vs. Post-Transformer (EuroSAT Test)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    plt.savefig(OUT_DIR / "gradcam_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Metrics comparison chart
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=140)
    names = [r["model"] for r in results]
    x = np.arange(len(names))
    w = 0.25

    axes[0].bar(x - w, [r["test_acc"] for r in results], w, label="Clean Test Acc")
    axes[0].bar(x, [r["test_macro_f1"] for r in results], w, label="Clean Macro-F1")
    axes[0].bar(x + w, [r["occ25_acc"] for r in results], w, label="Occluded (25%) Acc")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=12)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_ylim(0, 105)
    axes[0].set_title("Accuracy & Occlusion Robustness")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x - 0.18, [r["params_M"] for r in results], 0.35, label="Params (M)")
    axes[1].bar(x + 0.18, [r["gflops"] or 0 for r in results], 0.35, label="GFLOPs")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=12)
    axes[1].set_ylabel("Params (M) / GFLOPs")
    axes[1].set_title("Model Complexity (Params & FLOPs)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    axes[2].bar(x, [r["cpu_latency_ms"] for r in results], 0.5, color=["#1f77b4", "#ff7f0e", "#2ca02c"])
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names, rotation=12)
    axes[2].set_ylabel("CPU Latency (ms / image)")
    axes[2].set_title("Single-Image Inference Latency (CPU)")
    axes[2].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "metrics_comparison.png", bbox_inches="tight")
    plt.close(fig)

    print(f"\nAll done! Saved outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()

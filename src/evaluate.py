"""Evaluation of the ensemble on val/: S1 metrics + confusion matrix, S2 by object size, S3 errors, CPU timing."""
import argparse
import json
import math
import shutil
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, recall_score)
from torchvision import datasets

from .common import load_config, load_ensemble, pick_device, predict_members


def plot_confusion(cm, classes, path):
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, data, title, fmt in ((axes[0], cm, "Confusion matrix (counts)", "d"),
                                 (axes[1], norm, "Confusion matrix (row-normalised = recall)", ".2f")):
        ax.imshow(data, cmap="Blues")
        ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(title)
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, format(data[i, j], fmt), ha="center", va="center", fontsize=8,
                        color="white" if data[i, j] > data.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def size_analysis(cfg, paths, y_true, y_pred, out_dir):
    """S2: accuracy / macro-F1 separately for small, medium and large crops (size = sqrt(w*h))."""
    sizes = np.array([math.sqrt(w * h) for w, h in (Image.open(p).size for p in paths)])
    lo, hi = cfg["eval"]["size_bins"]
    groups = {f"small (<{lo}px)": sizes < lo,
              f"medium ({lo}-{hi}px)": (sizes >= lo) & (sizes < hi),
              f"large (>={hi}px)": sizes >= hi}
    rows = []
    for name, m in groups.items():
        if m.sum() == 0:
            rows.append(dict(group=name, n=0))
            continue
        rows.append(dict(group=name, n=int(m.sum()), accuracy=accuracy_score(y_true[m], y_pred[m]),
                         macro_f1=f1_score(y_true[m], y_pred[m], average="macro",
                                           labels=np.unique(y_true[m]), zero_division=0)))
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "size_analysis.csv", index=False)
    print("\nBy object size:\n", df.round(4).to_string(index=False))


def error_analysis(cfg, classes, paths, y_true, y_pred, probs, out_dir):
    """S3: most confused class pairs and the most confident mistakes of each pair."""
    K, e = len(classes), cfg["eval"]
    cm = confusion_matrix(y_true, y_pred, labels=range(K))
    pairs = sorted(((cm[i, j], i, j) for i in range(K) for j in range(K) if i != j and cm[i, j] > 0), reverse=True)
    pd.DataFrame([dict(true=classes[i], predicted=classes[j], count=int(n), share_of_true_class=n / cm[i].sum())
                  for n, i, j in pairs]).to_csv(out_dir / "confused_pairs.csv", index=False)
    top = pairs[:e["top_confused_pairs"]]
    if not top:
        return
    k = e["examples_per_pair"]
    fig, axes = plt.subplots(len(top), k, figsize=(k * 1.7, len(top) * 2.1), squeeze=False)
    for r, (n, i, j) in enumerate(top):
        idxs = np.where((y_true == i) & (y_pred == j))[0]
        idxs = idxs[np.argsort(-probs[idxs, j])][:k]          # most confident mistakes first
        folder = out_dir / "error_examples" / f"{classes[i]}__as__{classes[j]}"
        folder.mkdir(parents=True, exist_ok=True)
        for c in range(k):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(idxs):
                p = paths[idxs[c]]
                shutil.copy(p, folder / f"{probs[idxs[c], j]:.2f}_{Path(p).name}")
                ax.imshow(Image.open(p).convert("RGB"))
                title = f"{probs[idxs[c], j]:.2f}"
                if c == 0:
                    title = f"true={classes[i]}\npred={classes[j]} (n={n})\n" + title
                ax.set_title(title, fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "error_examples.png", dpi=150)
    plt.close(fig)


def benchmark_cpu(cfg, paths):
    """Mean ms per image of the whole ensemble on CPU, including file reading and preprocessing.
    Reports both one-image-at-a-time and batched (folder) mode."""
    e, d = cfg["eval"], cfg["data"]
    torch.set_num_threads(cfg["inference"]["num_threads"])
    members, _ = load_ensemble(cfg, "cpu")
    sample = paths[:e["bench_images"]]
    args = (d["image_size"], d["mean"], d["std"])
    bs = cfg["inference"]["batch_size"]

    for p in sample[:e["bench_warmup"]]:
        predict_members(members, [p], *args, 1, "cpu")
    t0 = time.perf_counter()
    for p in sample:
        predict_members(members, [p], *args, 1, "cpu")
    single = (time.perf_counter() - t0) / len(sample) * 1000

    predict_members(members, sample[:bs], *args, bs, "cpu")           # warm-up batch
    t0 = time.perf_counter()
    predict_members(members, sample, *args, bs, "cpu")
    batched = (time.perf_counter() - t0) / len(sample) * 1000
    return single, batched


def main(cfg):
    e, d = cfg["eval"], cfg["data"]
    out_dir = Path(cfg["output"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(e["device"])
    members, classes = load_ensemble(cfg, device)
    K = len(classes)

    ds = datasets.ImageFolder(Path(d["root"]) / d["val_dir"])
    assert ds.classes == classes, "val/ classes differ from the model's classes"
    paths = [p for p, _ in ds.samples]
    y_true = np.array(ds.targets)
    P = predict_members(members, paths, d["image_size"], d["mean"], d["std"], d["batch_size"], device)
    probs = P.mean(axis=0)                                   # ensemble = average of probabilities
    y_pred = probs.argmax(1)

    # ablation: every member alone vs the ensemble
    names = [m["name"] for m in cfg["ensemble"]["members"]] + ["ENSEMBLE"]
    ablation = []
    for name, pr in zip(names, list(P) + [probs]):
        yp = pr.argmax(1)
        ablation.append(dict(model=name, accuracy=accuracy_score(y_true, yp),
                             macro_f1=f1_score(y_true, yp, average="macro"),
                             min_recall=recall_score(y_true, yp, average=None).min()))
    ablation = pd.DataFrame(ablation)
    ablation.to_csv(out_dir / "ablation.csv", index=False)
    print(ablation.round(4).to_string(index=False), "\n")

    # S1: metrics + confusion matrix
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=range(K), zero_division=0)
    acc, macro_f1 = accuracy_score(y_true, y_pred), f1.mean()
    rows = [dict(name=c, precision=prec[i], recall=rec[i], f1=f1[i], support=int(sup[i]))
            for i, c in enumerate(classes)]
    rows.append(dict(name="macro avg", precision=prec.mean(), recall=rec.mean(), f1=macro_f1, support=int(sup.sum())))
    rows.append(dict(name="overall accuracy", accuracy=acc, support=int(sup.sum())))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    print(metrics.round(4).to_string(index=False))

    cm = confusion_matrix(y_true, y_pred, labels=range(K))
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(out_dir / "confusion_matrix.csv")
    plot_confusion(cm, classes, out_dir / "confusion_matrix.png")

    size_analysis(cfg, paths, y_true, y_pred, out_dir)                    # S2
    error_analysis(cfg, classes, paths, y_true, y_pred, probs, out_dir)   # S3

    single, batched = benchmark_cpu(cfg, paths)
    checks = {"accuracy": acc >= e["min_accuracy"], "macro_f1": macro_f1 >= e["min_macro_f1"],
              "min_class_recall": rec.min() >= e["min_class_recall"],
              "cpu_time_batched": batched <= e["max_ms_per_image"],
              "cpu_time_single_image": single <= e["max_ms_per_image"]}
    summary = dict(accuracy=acc, macro_f1=macro_f1, min_class_recall=rec.min(),
                   cpu_ms_per_image_batched=batched, cpu_ms_per_image_single=single,
                   cpu_threads=cfg["inference"]["num_threads"])
    (out_dir / "summary.json").write_text(json.dumps(dict(summary=summary, passed=checks), indent=2, default=float))
    print("\nAcceptance criteria:")
    for k, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {k}")
    print(f"  accuracy={acc:.4f} macroF1={macro_f1:.4f} minRecall={rec.min():.3f} "
          f"cpu: {batched:.1f} ms/img batched, {single:.1f} ms/img single")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    main(load_config(a.config, a.set))

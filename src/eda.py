"""Data exploration for the report: class balance and crop sizes."""
import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from .common import IMAGE_EXTENSIONS, load_config

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    cfg = load_config(ap.parse_args().config)
    d = cfg["data"]
    out = Path(cfg["output"]["results_dir"]) / "eda"
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for split in (d["train_dir"], d["val_dir"]):
        for cls_dir in sorted(p for p in (Path(d["root"]) / split).iterdir() if p.is_dir()):
            for f in cls_dir.iterdir():
                if f.suffix.lower() in IMAGE_EXTENSIONS:
                    w, h = Image.open(f).size
                    rows.append(dict(split=split, cls=cls_dir.name, w=w, h=h, size=math.sqrt(w * h)))
    df = pd.DataFrame(rows)

    counts = df.pivot_table(index="cls", columns="split", values="size", aggfunc="count").fillna(0).astype(int)
    counts.to_csv(out / "class_counts.csv")
    print(counts, "\n")
    counts.plot.bar(figsize=(8, 4), logy=True, title="Images per class (log scale)")
    plt.tight_layout()
    plt.savefig(out / "class_counts.png", dpi=150)

    stats = df.groupby("cls")["size"].describe(percentiles=[0.1, 0.5, 0.9]).round(1)
    stats.to_csv(out / "size_stats_by_class.csv")
    print(stats, "\n")
    print(df["size"].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(1))
    plt.figure(figsize=(8, 4))
    df["size"].clip(upper=300).hist(bins=60)
    plt.title("Crop size sqrt(w*h), px")
    plt.tight_layout()
    plt.savefig(out / "size_hist.png", dpi=150)

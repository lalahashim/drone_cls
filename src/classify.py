"""Classification tool: folder of images -> CSV (file, class, probability). CPU only, no retraining."""
import argparse
import time

import pandas as pd
import torch

from .common import list_images, load_config, load_ensemble, predict_members

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Classify every image in a folder.")
    ap.add_argument("--input", required=True, help="folder with images")
    ap.add_argument("--output", default=None, help="output CSV (default from config)")
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()

    cfg = load_config(a.config)
    d = cfg["data"]
    torch.set_num_threads(cfg["inference"]["num_threads"])
    members, classes = load_ensemble(cfg, "cpu")
    paths = list_images(a.input)

    t0 = time.perf_counter()
    P = predict_members(members, paths, d["image_size"], d["mean"], d["std"], cfg["inference"]["batch_size"], "cpu")
    elapsed = time.perf_counter() - t0
    probs = P.mean(axis=0)                                 # ensemble = average of probabilities
    idx = probs.argmax(1)

    df = pd.DataFrame({"file": [p.name for p in paths],
                       "class": [classes[i] for i in idx],
                       "probability": probs.max(1).round(4)})
    out = a.output or cfg["output"]["hidden_predictions"]
    df.to_csv(out, index=False)
    print(f"{len(df)} images -> {out} ({elapsed / max(1, len(df)) * 1000:.1f} ms/image)")

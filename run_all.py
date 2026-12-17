"""One command for training, evaluation and hidden-test predictions:  python run_all.py"""
import argparse
import subprocess
import sys

from src.common import load_config

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--only-train", action="store_true")
args = ap.parse_args()
cfg = load_config(args.config)

steps = [[sys.executable, "-m", "src.train", "--config", c] for c in cfg["train_configs"]]
if not args.only_train:
    steps += [
        [sys.executable, "-m", "src.evaluate", "--config", args.config],
        [sys.executable, "-m", "src.classify", "--config", args.config,
         "--input", f"{cfg['data']['root']}/{cfg['data']['hidden_dir']}",
         "--output", cfg["output"]["hidden_predictions"]],
    ]
for cmd in steps:
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

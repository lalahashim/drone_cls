"""Training: fine-tunes an ImageNet-pretrained backbone on train/ only; val/ picks the best epoch."""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, recall_score

from .common import build_model, load_config, pick_device, seed_everything
from .data import make_loaders


def get_probs(model, loader, device):
    model.eval()
    out = []
    with torch.no_grad():
        for x, _ in loader:
            out.append(torch.softmax(model(x.to(device)), 1).cpu())
    return torch.cat(out).numpy()


def run_experiment(cfg, resume=False):
    tc, name = cfg["train"], cfg["model"]["name"]
    seed_everything(cfg["seed"])
    device = pick_device("auto")
    print("device:", device)

    train_ds, val_ds, train_loader, val_loader = make_loaders(cfg)
    K, S = len(train_ds.classes), cfg["data"]["image_size"]
    y_val = np.array(val_ds.targets)

    # class weights: (N / (K * n_c)) ** power  (tempered inverse frequency)
    counts = np.bincount(train_ds.targets)
    w = (counts.sum() / (K * counts)) ** tc["weight_power"]
    class_w = torch.tensor(w, dtype=torch.float32).to(device)
    print("class counts:", dict(zip(train_ds.classes, counts.tolist())))

    model = build_model(name, K, cfg["model"]["dropout"]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_w, label_smoothing=tc["label_smoothing"])
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["epochs"])

    ckpt = Path(tc["checkpoint_path"])
    start_epoch, best_f1, bad, history = 0, -1.0, 0, []
    if resume and ckpt.exists():                       # continue after a Colab disconnect
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_epoch, best_f1, bad, history = ck["epoch"] + 1, ck["best_f1"], ck["bad"], ck["history"]
        print("resumed from epoch", start_epoch)
    for p in (Path(tc["best_path"]), ckpt):
        p.parent.mkdir(parents=True, exist_ok=True)
    log_path = Path("results") / f"train_log_{name}.csv"
    log_path.parent.mkdir(exist_ok=True)

    print(f"{name}, image size {S}, classes {train_ds.classes}")
    for epoch in range(start_epoch, tc["epochs"]):
        t0 = time.time()
        model.train()
        total, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
            n += len(y)
        sched.step()

        y_pred = get_probs(model, val_loader, device).argmax(1)
        acc = accuracy_score(y_val, y_pred)
        mf1 = f1_score(y_val, y_pred, average="macro")
        min_rec = recall_score(y_val, y_pred, average=None).min()
        history.append(dict(epoch=epoch + 1, train_loss=total / n, val_acc=acc, val_macro_f1=mf1,
                            val_min_recall=min_rec))
        pd.DataFrame(history).to_csv(log_path, index=False)
        print(f"epoch {epoch + 1}/{tc['epochs']} loss={total / n:.4f} acc={acc:.4f} "
              f"macroF1={mf1:.4f} minRecall={min_rec:.3f} ({time.time() - t0:.0f}s)", flush=True)

        if mf1 > best_f1:                              # best epoch = best validation macro-F1
            best_f1, bad = mf1, 0
            torch.save({"state_dict": model.state_dict(), "classes": train_ds.classes,
                        "model_name": name, "image_size": S}, tc["best_path"])
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "best_f1": best_f1, "bad": bad, "history": history}, ckpt)
        if bad >= tc["patience"]:                      # early stopping
            print("early stopping")
            break
    print("done, best macro-F1:", round(best_f1, 4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="e.g. configs/train_convnext.yaml")
    ap.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    ap.add_argument("--set", nargs="*", default=[], help="override values, e.g. data.root=/content/data")
    a = ap.parse_args()
    run_experiment(load_config(a.config, a.set), resume=a.resume)

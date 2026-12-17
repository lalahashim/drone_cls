# Drone crop classification (8 classes, VisDrone-based crops)

Ensemble of two ImageNet-pretrained CNNs (torchvision, ImageNet-1K weights), fine-tuned on `data/train`:
**ConvNeXt-Tiny + EfficientNet-B0**, input 128x128, final class probabilities = average of the two models.
`data/val` is used only for choosing the best epoch / model and for evaluation; `data/hidden_test` is used
only for the final predictions. No external drone data is used.

## Data layout
```
data/train/<class>/*.jpg    data/val/<class>/*.jpg    data/hidden_test/*.jpg
```
Classes: bicycle, bus, car, motorcycle, pedestrian, tricycle, truck, van.

## Setup
```
pip install -r requirements.txt
```

## One command: train both models + evaluate + hidden-test predictions
```
python run_all.py            # or: make all
```
Training takes roughly 30-60 min on a GPU (T4). Outputs: `models/*.pt`, `results/`, `hidden_test_predictions.csv`.
Without a GPU use the saved weights and run only the evaluation and prediction steps below.

## Separate steps
```
python -m src.eda      --config config.yaml                          # class balance, crop sizes
python -m src.train    --config configs/train_convnext.yaml [--resume]
python -m src.train    --config configs/train_effnet.yaml   [--resume]
python -m src.evaluate --config config.yaml                          # S1, S2, S3 + CPU timing
python -m src.classify --input <folder> --output predictions.csv      # classification tool
```
`classify` reads a folder of images and writes a CSV with columns `file,class,probability`.
It runs on CPU, loads the saved weights listed in `config.yaml` and does not retrain anything.

## Configuration
`config.yaml`: data paths, ensemble members, evaluation and inference settings, acceptance thresholds.
`configs/train_*.yaml`: training settings of each member (learning rate, epochs, class-weight power, ...).
Values can be overridden: `python -m src.train --config configs/train_effnet.yaml --set data.root=/content/data`.

## Results (`results/`)
`metrics.csv`, `confusion_matrix.png/.csv`, `ablation.csv` (each model alone vs ensemble),
`size_analysis.csv` (S2), `confused_pairs.csv`, `error_examples.png` and `error_examples/` (S3),
`summary.json` (acceptance criteria and CPU time), `train_log_*.csv`.

## Class imbalance
Class-weighted cross-entropy with tempered inverse-frequency weights `(N / (K * n_c)) ** 0.5`,
label smoothing 0.1, in-memory augmentation (flip, rotation, colour jitter), best epoch chosen by validation macro-F1.

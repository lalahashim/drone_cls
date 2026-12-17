"""Shared helpers: config, seeding, model factory, ensemble loading and inference."""
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from PIL import Image
from torchvision import models
from torchvision import transforms as T

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def load_config(path, overrides=None):
    """Read a YAML config; overrides look like ['data.root=/content/data']."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for item in overrides or []:
        key, value = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node[p]
        node[parts[-1]] = yaml.safe_load(value)
    return cfg


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(pref="auto"):
    if pref == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return pref


def list_images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def build_model(name, K, dropout, pretrained=True):
    """Load an ImageNet-pretrained backbone and replace its last layer with K outputs."""
    if name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.classifier[1].in_features, K))
    elif name == "convnext_tiny":
        m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
        m.classifier[2] = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.classifier[2].in_features, K))
    elif name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, K))
    elif name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, K))
    elif name == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, K)
    else:
        raise ValueError(f"Unknown model: {name}")
    return m


def eval_transform(size, mean, std):
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(mean, std)])


def load_ensemble(cfg, device="cpu"):
    """Build every ensemble member from its saved weights. Returns (list of models, class names)."""
    members, classes = [], None
    for m in cfg["ensemble"]["members"]:
        ck = torch.load(m["weights"], map_location=device)
        if classes is None:
            classes = ck["classes"]
        assert ck["classes"] == classes, "ensemble members were trained with different class lists"
        # dropout value does not matter at inference; it only has to give the same layer structure
        model = build_model(m["name"], len(classes), dropout=0.0, pretrained=False)
        model.load_state_dict(ck["state_dict"])
        members.append(model.to(device).eval())
    return members, classes


@torch.no_grad()
def predict_members(members, paths, size, mean, std, batch_size, device="cpu"):
    """Softmax probabilities of every member, shape (num_members, num_images, num_classes)."""
    tf = eval_transform(size, mean, std)
    chunks = []
    for i in range(0, len(paths), batch_size):
        x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + batch_size]]).to(device)
        chunks.append(torch.stack([torch.softmax(m(x), 1) for m in members]).cpu().numpy())
    return np.concatenate(chunks, axis=1)

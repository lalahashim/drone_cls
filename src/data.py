"""Training/validation datasets and loaders (all settings come from the config)."""
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision import transforms as T


def make_loaders(cfg):
    d, a = cfg["data"], cfg["augment"]
    S = d["image_size"]
    norm = T.Normalize(d["mean"], d["std"])
    # in-memory augmentation only (task rule 4.6); no vertical flip: upside-down cars are unrealistic
    train_tf = T.Compose([T.Resize((S, S)), T.RandomHorizontalFlip(), T.RandomRotation(a["rotate_deg"]),
                          T.ColorJitter(a["brightness"], a["contrast"], a["saturation"]),
                          T.ToTensor(), norm])
    val_tf = T.Compose([T.Resize((S, S)), T.ToTensor(), norm])
    train_ds = datasets.ImageFolder(f'{d["root"]}/train', transform=train_tf)
    val_ds = datasets.ImageFolder(f'{d["root"]}/val', transform=val_tf)
    assert train_ds.classes == val_ds.classes, "train/ and val/ must have the same class folders"
    train_loader = DataLoader(train_ds, batch_size=d["batch_size"], shuffle=True,
                              num_workers=d["num_workers"], drop_last=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=d["batch_size"], shuffle=False,   # no shuffle: keep image order
                            num_workers=d["num_workers"], pin_memory=True)
    return train_ds, val_ds, train_loader, val_loader

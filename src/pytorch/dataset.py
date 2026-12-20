import random
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def load_config(path="configs/pytorch/config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_transforms(size, train):
    norm = [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    if not train:
        return transforms.Compose([transforms.Resize((size, size))] + norm)
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomAffine(degrees=20, shear=10, scale=(0.9, 1.1)),
        transforms.ColorJitter(0.1, 0.1, 0.1, 0.02),
    ] + norm)


def build_loaders(cfg):
    d, t = cfg["data"], cfg["train"]
    size = d["image_size"]

    # Two views of the same folder: augmented for training, clean for validation.
    full_train = datasets.ImageFolder(d["root"], transform=get_transforms(size, True))
    full_eval = datasets.ImageFolder(d["root"], transform=get_transforms(size, False))

    targets = np.array(full_train.targets)
    idx = np.arange(len(targets))
    if d.get("max_samples"):
        rng = np.random.RandomState(d["seed"])
        idx = rng.choice(idx, size=min(d["max_samples"], len(idx)), replace=False)

    tr_idx, va_idx = train_test_split(
        idx, test_size=d["val_split"], stratify=targets[idx], random_state=d["seed"]
    )

    classes = full_train.classes
    counts = np.bincount(targets[tr_idx], minlength=len(classes))
    print("Train class counts:", dict(zip(classes, counts.tolist())))
    class_weights = torch.tensor(
        len(tr_idx) / (len(classes) * np.maximum(counts, 1)), dtype=torch.float32
    )
    if not t.get("use_class_weights", True):
        class_weights = torch.ones(len(classes))

    nw = d["num_workers"]
    common = dict(
        batch_size=t["batch_size"], num_workers=nw, pin_memory=True,
        persistent_workers=nw > 0,
    )
    train_loader = DataLoader(Subset(full_train, tr_idx), shuffle=True, drop_last=True, **common)
    val_loader = DataLoader(Subset(full_eval, va_idx), shuffle=False, **common)
    return train_loader, val_loader, class_weights, classes
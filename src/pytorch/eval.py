import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from src.pytorch.dataset import build_loaders
from src.pytorch.model import CNNTransformer


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps, probs = [], [], []
    for x, y in loader:
        logits = model(x.to(device, non_blocking=True))
        pr = torch.softmax(logits, dim=1).cpu().numpy()
        probs.append(pr)
        ps.append(pr.argmax(1))
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(probs)


def full_report(y_true, y_pred, probs, classes, out_dir, tag="val"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if len(np.unique(y_pred)) < len(classes):
        print("WARNING: model predicts only", np.unique(y_pred), "- it has collapsed to one class.")

    print(classification_report(y_true, y_pred, target_names=classes, digits=4, zero_division=0))
    if len(classes) == 2:
        print("ROC-AUC:", round(roc_auc_score(y_true, probs[:, 1]), 4))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(4, 3.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.tight_layout()
    plt.savefig(out_dir / f"confusion_matrix_{tag}.png", dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="pytorch/checkpoints/best.pt")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = ckpt["config"]
    _, val_loader, _, classes = build_loaders(cfg)
    model = CNNTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    y, p, pr = predict(model, val_loader, device)
    full_report(y, p, pr, classes, cfg["paths"]["outputs"])


if __name__ == "__main__":
    main()
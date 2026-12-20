import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from src.tensorflow.dataset import build_datasets, load_config
from src.tensorflow.model import build_model


def predict(model, ds):
    # Labels and predictions are collected in the same pass, so order always matches
    # (important because the dataset is shuffled).
    ys, ps, probs = [], [], []
    for x, y in ds:
        logits = model(x, training=False)
        pr = tf.nn.softmax(logits).numpy()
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
    ap.add_argument("--config", default="configs/tensorflow/config.yaml")
    ap.add_argument("--weights", default="tensoflow/checkpoints/best.weights.h5")
    args = ap.parse_args()

    cfg = load_config(args.config)
    _, val_ds, classes, _ = build_datasets(cfg)
    model = build_model(cfg)
    model.load_weights(args.weights)
    y, p, pr = predict(model, val_ds)
    full_report(y, p, pr, classes, cfg["paths"]["outputs"])


if __name__ == "__main__":
    main()
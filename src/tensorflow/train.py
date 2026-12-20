import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import keras

from src.tensorflow.dataset import build_datasets, load_config, set_seed
from src.tensorflow.eval import full_report, predict
from src.tensorflow.model import build_model


def main(config_path):
    cfg = load_config(config_path)
    t = cfg["train"]
    set_seed(cfg["data"]["seed"])

    train_ds, val_ds, classes, class_weight = build_datasets(cfg)
    model = build_model(cfg)
    model.summary()

    ckpt_dir = Path(cfg["paths"]["checkpoints"]); ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(cfg["paths"]["outputs"]); out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(classes, open(ckpt_dir / "classes.json", "w"))

    steps = int(train_ds.cardinality().numpy()) * t["epochs"]
    lr = keras.optimizers.schedules.CosineDecay(t["lr"], decay_steps=max(steps, 1))
    opt = keras.optimizers.AdamW(learning_rate=lr, weight_decay=t["weight_decay"], clipnorm=1.0)
    model.compile(
        optimizer=opt,
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            str(ckpt_dir / "best.weights.h5"), monitor="val_loss",
            save_best_only=True, save_weights_only=True),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=t["patience"], restore_best_weights=True),
        keras.callbacks.CSVLogger(str(out_dir / "log.csv")),
    ]
    hist = model.fit(train_ds, validation_data=val_ds, epochs=t["epochs"],
                     class_weight=class_weight, callbacks=callbacks)

    h = hist.history
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(h["loss"], label="train"); ax[0].plot(h["val_loss"], label="val")
    ax[0].set_title("Loss"); ax[0].legend()
    ax[1].plot(h["accuracy"], label="train"); ax[1].plot(h["val_accuracy"], label="val")
    ax[1].set_title("Accuracy"); ax[1].legend()
    plt.tight_layout(); plt.savefig(out_dir / "curves.png", dpi=150); plt.close()

    # Final report with best weights (restored by EarlyStopping)
    y, p, pr = predict(model, val_ds)
    full_report(y, p, pr, classes, out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tensorflow/config.yaml")
    main(ap.parse_args().config)
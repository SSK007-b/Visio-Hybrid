import os
import random

import numpy as np
import tensorflow as tf
import yaml
import keras
from keras import layers

AUTOTUNE = tf.data.AUTOTUNE


def load_config(path="configs/tensorflow/config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _class_weights(root, class_names):
    counts = []
    for c in class_names:
        n = sum(len(files) for _, _, files in os.walk(os.path.join(root, c)))
        counts.append(n)
    counts = np.array(counts, dtype=np.float64)
    total, k = counts.sum(), len(class_names)
    print("Class counts:", dict(zip(class_names, counts.astype(int).tolist())))
    return {i: float(total / (k * max(c, 1))) for i, c in enumerate(counts)}


def build_augmentation():
    return keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ], name="augmentation")


def build_datasets(cfg):
    d, t = cfg["data"], cfg["train"]
    size, bs = d["image_size"], t["batch_size"]

    # Same seed + same shuffle setting on both calls => consistent, disjoint split.
    common = dict(labels="inferred", label_mode="int", image_size=(size, size),
                  batch_size=bs, validation_split=d["val_split"], seed=d["seed"],
                  shuffle=True)
    train_ds = keras.utils.image_dataset_from_directory(d["root"], subset="training", **common)
    val_ds = keras.utils.image_dataset_from_directory(d["root"], subset="validation", **common)
    class_names = train_ds.class_names

    aug = build_augmentation()
    train_ds = train_ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=AUTOTUNE)

    if t.get("debug_batches"):
        train_ds = train_ds.take(t["debug_batches"])
        val_ds = val_ds.take(max(1, t["debug_batches"] // 4))

    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds = val_ds.prefetch(AUTOTUNE)

    cw = _class_weights(d["root"], class_names) if t.get("use_class_weights", True) else None
    return train_ds, val_ds, class_names, cw
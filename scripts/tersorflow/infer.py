import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import tensorflow as tf
import keras

from src.tensorflow.dataset import load_config
from src.tensorflow.model import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--config", default="configs/tensorflow/config.yaml")
    ap.add_argument("--weights", default="tensorflow/checkpoints/best.weights.h5")
    ap.add_argument("--classes", default="tensorflow/checkpoints/classes.json")
    args = ap.parse_args()

    cfg = load_config(args.config)
    classes = json.load(open(args.classes))
    size = cfg["data"]["image_size"]

    model = build_model(cfg)
    model.load_weights(args.weights)

    img = keras.utils.load_img(args.image, target_size=(size, size))
    x = np.expand_dims(keras.utils.img_to_array(img), 0)  # raw 0-255, model rescales
    probs = tf.nn.softmax(model(x, training=False))[0].numpy()

    for c, p in zip(classes, probs):
        print(f"{c}: {p:.4f}")
    print("Prediction:", classes[int(probs.argmax())])


if __name__ == "__main__":
    main()

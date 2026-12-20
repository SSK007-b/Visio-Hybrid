import keras
from keras import layers

from src.tensorflow.bridge import TokenBridge
from src.tensorflow.cnn import cnn_features
from src.tensorflow.transformer import transformer_head


def build_model(cfg):
    m, size = cfg["model"], cfg["data"]["image_size"]
    inputs = keras.Input(shape=(size, size, 3))          # raw 0-255 pixels
    x = layers.Rescaling(1.0 / 255)(inputs)
    x = cnn_features(x, m["cnn_channels"])
    x = TokenBridge(m["embed_dim"], m["dropout"])(x)
    outputs = transformer_head(
        x, m["embed_dim"], m["num_heads"], m["ff_dim"],
        m["num_blocks"], m["num_classes"], m["dropout"],
    )
    return keras.Model(inputs, outputs, name="cnn_transformer")
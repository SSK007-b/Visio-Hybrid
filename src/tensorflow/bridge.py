import tensorflow as tf
import keras
from keras import layers


class TokenBridge(layers.Layer):
    """(B, H, W, C) feature map -> (B, 1+H*W, D) tokens with CLS + positional embedding."""

    def __init__(self, embed_dim, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.proj = layers.Dense(embed_dim)
        self.drop = layers.Dropout(dropout)

    def build(self, input_shape):
        h, w = input_shape[1], input_shape[2]
        n = h * w
        self.cls = self.add_weight(shape=(1, 1, self.embed_dim), initializer="zeros", name="cls")
        self.pos = self.add_weight(
            shape=(1, n + 1, self.embed_dim),
            initializer=keras.initializers.RandomNormal(stddev=0.02), name="pos")
        super().build(input_shape)

    def call(self, x, training=False):
        b = tf.shape(x)[0]
        h, w, c = x.shape[1], x.shape[2], x.shape[3]
        x = tf.reshape(x, (b, h * w, c))
        x = self.proj(x)
        cls = tf.tile(self.cls, [b, 1, 1])
        x = tf.concat([cls, x], axis=1) + self.pos
        return self.drop(x, training=training)
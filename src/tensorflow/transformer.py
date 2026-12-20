from keras import layers


class EncoderBlock(layers.Layer):
    def __init__(self, dim, heads, ff_dim, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.n1 = layers.LayerNormalization(epsilon=1e-6)
        self.attn = layers.MultiHeadAttention(num_heads=heads, key_dim=dim // heads, dropout=dropout)
        self.n2 = layers.LayerNormalization(epsilon=1e-6)
        self.ffn1 = layers.Dense(ff_dim, activation="gelu")
        self.ffn2 = layers.Dense(dim)
        self.drop1 = layers.Dropout(dropout)
        self.drop2 = layers.Dropout(dropout)

    def call(self, x, training=False):
        h = self.n1(x)
        a = self.attn(h, h, training=training)
        x = x + self.drop1(a, training=training)
        h = self.ffn2(self.ffn1(self.n2(x)))
        return x + self.drop2(h, training=training)


def transformer_head(x, dim, heads, ff_dim, num_blocks, num_classes, dropout=0.1):
    for _ in range(num_blocks):
        x = EncoderBlock(dim, heads, ff_dim, dropout)(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = layers.Lambda(lambda t: t[:, 0])(x)        # CLS token
    return layers.Dense(num_classes)(x)            # logits
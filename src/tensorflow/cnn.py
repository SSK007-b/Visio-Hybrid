from keras import layers


def cnn_features(x, channels=(32, 64, 128, 128)):
    """4 conv stages. 50x50 input -> 5x5 feature map with default pooling."""
    assert len(channels) == 4, "cnn_channels must have 4 entries"
    pools = [
        layers.MaxPooling2D(2),
        layers.MaxPooling2D(3, strides=2),
        layers.MaxPooling2D(3, strides=2),
        None,
    ]
    for c, pool in zip(channels, pools):
        x = layers.Conv2D(c, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        if pool is not None:
            x = pool(x)
    return x   # (B, H, W, C)
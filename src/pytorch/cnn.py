import torch.nn as nn


class CNNBackbone(nn.Module):
    """4 conv stages. 50x50 input -> 5x5 feature map with default pooling."""

    def __init__(self, channels=(32, 64, 128, 128), in_ch=3):
        super().__init__()
        assert len(channels) == 4, "cnn_channels must have 4 entries"
        pools = [nn.MaxPool2d(2), nn.MaxPool2d(3, stride=2),
                 nn.MaxPool2d(3, stride=2), nn.Identity()]
        layers, prev = [], in_ch
        for c, pool in zip(channels, pools):
            layers += [
                nn.Conv2d(prev, c, 3, padding=1, bias=False),
                nn.BatchNorm2d(c),
                nn.ReLU(inplace=True),
                pool,
            ]
            prev = c
        self.net = nn.Sequential(*layers)
        self.out_channels = prev

    def forward(self, x):
        return self.net(x)  # (B, C, H, W)
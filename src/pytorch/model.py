import torch
import torch.nn as nn

from src.pytorch.bridge import TokenBridge
from src.pytorch.cnn import CNNBackbone
from src.pytorch.transformer import TransformerHead


class CNNTransformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        m, size = cfg["model"], cfg["data"]["image_size"]
        self.cnn = CNNBackbone(m["cnn_channels"])
        with torch.no_grad():
            f = self.cnn.eval()(torch.zeros(1, 3, size, size))
        num_tokens = f.shape[2] * f.shape[3]
        self.bridge = TokenBridge(self.cnn.out_channels, m["embed_dim"], num_tokens, m["dropout"])
        self.head = TransformerHead(
            m["embed_dim"], m["num_heads"], m["ff_dim"],
            m["num_blocks"], m["num_classes"], m["dropout"],
        )

    def forward(self, x):
        return self.head(self.bridge(self.cnn(x)))   # logits (B, num_classes)
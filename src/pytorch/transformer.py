import torch.nn as nn


class EncoderBlock(nn.Module):
    def __init__(self, dim, heads, ff_dim, dropout=0.1):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.n2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ff_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ff_dim, dim), nn.Dropout(dropout),
        )

    def forward(self, x):
        h = self.n1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + a
        return x + self.ffn(self.n2(x))


class TransformerHead(nn.Module):
    def __init__(self, dim, heads, ff_dim, num_blocks, num_classes, dropout=0.1):
        super().__init__()
        self.blocks = nn.Sequential(
            *[EncoderBlock(dim, heads, ff_dim, dropout) for _ in range(num_blocks)]
        )
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x):
        x = self.norm(self.blocks(x))
        return self.fc(x[:, 0])   # classify from CLS token -> logits
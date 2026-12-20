import torch
import torch.nn as nn


class TokenBridge(nn.Module):
    """(B, C, H, W) feature map -> (B, 1+H*W, D) tokens with CLS + positional embedding."""

    def __init__(self, in_ch, embed_dim, num_tokens, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(in_ch, embed_dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos = nn.Parameter(torch.zeros(1, num_tokens + 1, embed_dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)          # (B, N, C)
        x = self.proj(x)                          # (B, N, D)
        cls = self.cls.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos
        return self.drop(x)
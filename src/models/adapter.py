import math

import torch
import torch.nn as nn


class AdaptFormer(nn.Module):
    """AdaptFormer bottleneck adapter that runs in parallel to a transformer MLP.

    Down-projection, ReLU, up-projection, and a fixed output scale. The
    up-projection is zero-initialised, so the adapter starts as an identity
    mapping of the frozen backbone.
    """

    def __init__(self, dim, bottleneck_dim=64, dropout=0.0, scale=0.1):
        super().__init__()
        self.scale_out = scale

        self.down = nn.Linear(dim, bottleneck_dim)
        self.act = nn.ReLU()
        self.up = nn.Linear(bottleneck_dim, dim)
        self.dropout = nn.Dropout(p=dropout)

        with torch.no_grad():
            nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
            nn.init.zeros_(self.up.weight)
            nn.init.zeros_(self.down.bias)
            nn.init.zeros_(self.up.bias)

    def forward(self, x):
        h = self.down(x)
        h = self.act(h)
        h = self.dropout(h)
        h = self.up(h)
        return h * self.scale_out

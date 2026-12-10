import torch.nn as nn
from timm.layers import DropPath
from timm.models.vision_transformer import Attention, LayerScale, Mlp

from models.adapter import AdaptFormer


class Block(nn.Module):
    """ViT block with an optional adapter in parallel to the MLP."""

    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        use_ls=False,
        adapter_dim=64,
        train_adapter=False,
    ):
        super().__init__()

        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.ls1 = LayerScale(dim) if use_ls else nn.Identity()
        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=drop,
        )
        self.ls2 = LayerScale(dim) if use_ls else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.train_adapter = train_adapter
        if train_adapter:
            self.adapter = AdaptFormer(dim=dim, bottleneck_dim=adapter_dim)

    def forward(self, x):
        x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x))))

        mlp_out = self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        if self.train_adapter:
            mlp_out = mlp_out + self.adapter(x)
        return x + mlp_out

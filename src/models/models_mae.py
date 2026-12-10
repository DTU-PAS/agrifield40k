# --------------------------------------------------------
# References:
# MAE: https://github.com/facebookresearch/mae
# DINOv3: https://github.com/facebookresearch/dinov3
# --------------------------------------------------------

from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import PatchEmbed

from models.layers import Block
from utils.pos_embed import get_2d_sincos_pos_embed

TEACHER_DIM = 1024  # DINOv3 ViT-L/16 embedding size


class MaskedAutoencoderViT(nn.Module):
    """AgriMAE: an ImageNet MAE adapted to field images with adapters.

    The pretrained encoder and decoder stay frozen; only the adapters (and
    optionally the LayerNorms) are trained. Two objectives are supported:

    - "pixel": the standard MAE loss, mean squared error on the masked patches.
    - "feature": the decoder predicts the features of a frozen DINOv3 ViT-L/16
      for all tokens (CLS, visible and masked patches), with a cosine loss.
    """

    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        decoder_embed_dim=512,
        decoder_depth=8,
        decoder_num_heads=16,
        mlp_ratio=4.0,
        norm_layer=nn.LayerNorm,
        mask_ratio=0.75,
        adapter_dim=64,
        train_adapter=True,
        norm_pix_loss=False,
        objective="feature",
        teacher_weights=None,
    ):
        super().__init__()
        if objective not in ("pixel", "feature"):
            raise ValueError(f"objective must be 'pixel' or 'feature', got {objective}")
        self.objective = objective

        # Encoder
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + 1, embed_dim), requires_grad=False
        )
        self.blocks = nn.ModuleList(
            [
                Block(
                    embed_dim,
                    num_heads,
                    mlp_ratio,
                    qkv_bias=True,
                    norm_layer=norm_layer,
                    train_adapter=train_adapter,
                    adapter_dim=adapter_dim,
                )
                for _ in range(depth)
            ]
        )
        self.norm = norm_layer(embed_dim)

        # Decoder
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + 1, decoder_embed_dim), requires_grad=False
        )
        self.decoder_blocks = nn.ModuleList(
            [
                Block(
                    decoder_embed_dim,
                    decoder_num_heads,
                    mlp_ratio,
                    qkv_bias=True,
                    norm_layer=norm_layer,
                    train_adapter=train_adapter,
                    adapter_dim=adapter_dim,
                )
                for _ in range(decoder_depth)
            ]
        )
        self.decoder_norm = norm_layer(decoder_embed_dim)
        self.decoder_pred = nn.Linear(
            decoder_embed_dim, patch_size * patch_size * in_chans
        )

        self.mask_ratio = mask_ratio
        self.norm_pix_loss = norm_pix_loss

        if objective == "feature":
            # Feature prediction head and frozen DINOv3 teacher
            self.decoder_feat_pred = nn.Linear(decoder_embed_dim, TEACHER_DIM)
            if not teacher_weights:
                raise ValueError(
                    "The feature objective needs teacher_weights: the path of "
                    "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
                )
            self.teacher = torch.hub.load(
                "facebookresearch/dinov3", "dinov3_vitl16", weights=teacher_weights
            )
            for p in self.teacher.parameters():
                p.requires_grad = False
            self.teacher.eval()

        self.initialize_weights()

    def initialize_weights(self):
        grid_size = int(self.patch_embed.num_patches**0.5)

        pos_embed = get_2d_sincos_pos_embed(
            self.pos_embed.shape[-1], grid_size, cls_token=True
        )
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        decoder_pos_embed = get_2d_sincos_pos_embed(
            self.decoder_pos_embed.shape[-1], grid_size, cls_token=True
        )
        self.decoder_pos_embed.data.copy_(
            torch.from_numpy(decoder_pos_embed).float().unsqueeze(0)
        )

        torch.nn.init.xavier_uniform_(self.patch_embed.proj.weight)
        torch.nn.init.normal_(self.cls_token, std=0.02)
        torch.nn.init.normal_(self.mask_token, std=0.02)

    def random_masking(self, x):
        """Keep a random subset of patches, per sample.

        Returns the visible patches, the binary mask (0 = keep, 1 = remove)
        and the indices that restore the original patch order.
        """
        N, L, D = x.shape
        len_keep = int(L * (1 - self.mask_ratio))

        noise = torch.rand(N, L, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]

        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        mask = torch.ones((N, L), device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return x_masked, mask, ids_restore

    def forward_encoder(self, x):
        x = self.patch_embed(x)
        x = x + self.pos_embed[:, 1:, :]

        x, mask, ids_restore = self.random_masking(x)

        cls_tokens = self.cls_token + self.pos_embed[:, :1, :]
        cls_tokens = cls_tokens.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        return x, mask, ids_restore

    def forward_decoder(self, x, ids_restore):
        x = self.decoder_embed(x)

        # Append mask tokens and unshuffle back to the original patch order
        mask_tokens = self.mask_token.repeat(
            x.shape[0], ids_restore.shape[1] + 1 - x.shape[1], 1
        )
        x_ = torch.cat([x[:, 1:, :], mask_tokens], dim=1)
        x_ = torch.gather(
            x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2])
        )
        x = torch.cat([x[:, :1, :], x_], dim=1)

        x = x + self.decoder_pos_embed

        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)

        pixel_pred = self.decoder_pred(x)[:, 1:, :]  # drop CLS
        if self.objective == "feature":
            return pixel_pred, self.decoder_feat_pred(x)  # CLS + patches
        return pixel_pred, None

    def patchify(self, imgs):
        """(N, 3, H, W) -> (N, L, patch_size**2 * 3)"""
        p = self.patch_embed.patch_size[0]
        h = w = imgs.shape[2] // p

        x = imgs.reshape(imgs.shape[0], 3, h, p, w, p)
        x = torch.einsum("nchpwq->nhwpqc", x)
        return x.reshape(imgs.shape[0], h * w, p * p * 3)

    def unpatchify(self, x):
        """(N, L, patch_size**2 * 3) -> (N, 3, H, W)"""
        p = self.patch_embed.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(x.shape[0], h, w, p, p, 3)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(x.shape[0], 3, h * p, h * p)

    def loss_pixel_reconstruction(self, imgs, pixel_pred, mask):
        """MAE loss: mean squared error on the masked patches only."""
        target = self.patchify(imgs)
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1.0e-6) ** 0.5

        loss = ((pixel_pred - target) ** 2).mean(dim=-1)
        return (loss * mask).sum() / mask.sum()

    @torch.no_grad()
    def get_teacher_features(self, imgs):
        """DINOv3 CLS + patch tokens, shape (N, L + 1, TEACHER_DIM)."""
        out = self.teacher.forward_features(imgs)
        return torch.cat(
            [out["x_norm_clstoken"].unsqueeze(1), out["x_norm_patchtokens"]], dim=1
        )

    def loss_feature_reconstruction(self, feat_pred, teacher_feats):
        """Cosine distance over all tokens (visible and masked)."""
        feat_pred = F.normalize(feat_pred, dim=-1)
        teacher_feats = F.normalize(teacher_feats.detach(), dim=-1)
        loss = 2 - 2 * (feat_pred * teacher_feats).sum(dim=-1)
        return loss.mean()

    def forward(self, imgs):
        latent, mask, ids_restore = self.forward_encoder(imgs)
        pixel_pred, feat_pred = self.forward_decoder(latent, ids_restore)

        if self.objective == "feature":
            teacher_feats = self.get_teacher_features(imgs)
            loss = self.loss_feature_reconstruction(feat_pred, teacher_feats)
        else:
            loss = self.loss_pixel_reconstruction(imgs, pixel_pred, mask)
        return loss, pixel_pred, mask


def mae_vit_base_patch16_dec512d8b(**kwargs):
    return MaskedAutoencoderViT(
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        decoder_embed_dim=512,
        decoder_depth=8,
        decoder_num_heads=16,
        mlp_ratio=4,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )


def mae_vit_large_patch16_dec512d8b(**kwargs):
    return MaskedAutoencoderViT(
        patch_size=16,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        decoder_embed_dim=512,
        decoder_depth=8,
        decoder_num_heads=16,
        mlp_ratio=4,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )


mae_vit_base_patch16 = mae_vit_base_patch16_dec512d8b
mae_vit_large_patch16 = mae_vit_large_patch16_dec512d8b

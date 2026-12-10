import torch
import torchvision.utils as vutils

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def denorm(x):
    """Undo ImageNet normalisation."""
    return (x.cpu() * STD + MEAN).clamp(0, 1)


def reconstruct(samples, pred, mask, model):
    """Return the pixel reconstruction and the reconstruction pasted into the
    visible patches, both as normalised (N, 3, H, W) images."""
    if model.norm_pix_loss:
        target = model.patchify(samples)
        mean = target.mean(dim=-1, keepdim=True)
        var = target.var(dim=-1, keepdim=True)
        pred = pred * torch.sqrt(var + 1e-6) + mean

    reconstructed = model.unpatchify(pred)
    mask_img = model.unpatchify(
        mask.unsqueeze(-1).repeat(1, 1, model.patch_embed.patch_size[0] ** 2 * 3)
    )
    recon_visible = samples * (1 - mask_img) + reconstructed * mask_img
    return reconstructed, recon_visible, mask_img


@torch.no_grad()
def visualize_reconstruction(samples, pred, mask, model, n_show=10):
    """Image grid with rows: original, masked, reconstruction,
    reconstruction + visible patches."""
    reconstructed, recon_visible, mask_img = reconstruct(samples, pred, mask, model)
    masked = samples * (1 - mask_img)

    n_show = min(n_show, samples.shape[0])
    rows = [samples, masked, reconstructed, recon_visible]
    comparison = torch.cat([denorm(r[:n_show].float()) for r in rows], dim=0)
    return vutils.make_grid(comparison, nrow=n_show)

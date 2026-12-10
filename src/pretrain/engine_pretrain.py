# --------------------------------------------------------
# References:
# MAE: https://github.com/facebookresearch/mae
# --------------------------------------------------------

import math
import time

import torch
from torchmetrics.functional.image import (
    peak_signal_noise_ratio,
    structural_similarity_index_measure,
)

import utils.lr_sched as lr_sched
from utils.misc import AverageMeter
from utils.viz_utils import MEAN, STD, reconstruct, visualize_reconstruction

PRINT_FREQ = 20


def train_one_epoch(model, data_loader, optimizer, device, epoch, loss_scaler, args):
    model.train(True)
    start_time = time.time()
    loss_meter = AverageMeter()
    viz = None

    accum_iter = args.accum_iter
    optimizer.zero_grad()

    for step, (samples, _) in enumerate(data_loader):
        if step % accum_iter == 0:
            lr_sched.adjust_learning_rate(
                optimizer, step / len(data_loader) + epoch, args
            )

        samples = samples.to(device, non_blocking=True)

        with torch.amp.autocast("cuda"):
            loss, pred, mask = model(samples)

        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise ValueError(f"Loss is {loss_value}, stopping training")
        loss_meter.update(loss_value, n=samples.size(0))

        update_grad = (step + 1) % accum_iter == 0
        loss_scaler(
            loss / accum_iter,
            optimizer,
            clip_grad=args.clip_grad,
            parameters=model.parameters(),
            update_grad=update_grad,
        )
        if update_grad:
            optimizer.zero_grad()

        lr = optimizer.param_groups[0]["lr"]

        if args.use_wandb and (step + 1) % args.log_stats_freq == 0:
            viz = visualize_reconstruction(samples, pred, mask, model)

        if step % PRINT_FREQ == 0 or step == len(data_loader) - 1:
            print(
                f"Train epoch {epoch} [{step}/{len(data_loader)}] "
                f"loss: {loss_meter.avg:.4f} lr: {lr:.6f}"
            )

    print(f"Epoch {epoch} training time: {(time.time() - start_time) / 60:.2f} min")
    return {"loss": loss_meter.avg, "lr": lr, "viz": viz}


@torch.inference_mode()
def evaluate_one_epoch(model, data_loader, device, epoch, args):
    """Validation loss, plus PSNR and SSIM of the pixel reconstruction."""
    model.eval()
    start_time = time.time()
    loss_meter = AverageMeter()
    psnr_meter = AverageMeter()
    ssim_meter = AverageMeter()
    viz = None

    mean, std = MEAN.to(device), STD.to(device)

    for step, (samples, _) in enumerate(data_loader):
        samples = samples.to(device, non_blocking=True)

        with torch.amp.autocast("cuda"):
            loss, pred, mask = model(samples)
        n = samples.size(0)
        loss_meter.update(loss.item(), n=n)

        _, recon_visible, _ = reconstruct(samples, pred.float(), mask, model)
        orig_img = torch.clamp(samples * std + mean, 0, 1)
        recon_img = torch.clamp(recon_visible * std + mean, 0, 1)
        psnr = peak_signal_noise_ratio(recon_img, orig_img, data_range=1.0)
        ssim = structural_similarity_index_measure(recon_img, orig_img, data_range=1.0)
        psnr_meter.update(psnr.item(), n)
        ssim_meter.update(ssim.item(), n)

        if args.use_wandb and (step + 1) % 10 == 0:
            viz = visualize_reconstruction(samples, pred, mask, model)

        if step % PRINT_FREQ == 0 or step == len(data_loader) - 1:
            print(
                f"Val epoch {epoch} [{step}/{len(data_loader)}] "
                f"loss: {loss_meter.avg:.4f} "
                f"psnr: {psnr_meter.avg:.2f} ssim: {ssim_meter.avg:.4f}"
            )

    print(f"Epoch {epoch} validation time: {(time.time() - start_time) / 60:.2f} min")
    return {
        "loss": loss_meter.avg,
        "psnr": psnr_meter.avg,
        "ssim": ssim_meter.avg,
        "viz": viz,
    }

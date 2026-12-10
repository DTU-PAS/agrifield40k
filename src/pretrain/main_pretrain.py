import argparse
import datetime
import time

import torch

import utils.misc as misc
from models.model import build_model
from pretrain.dataset import build_data_loader
from pretrain.engine_pretrain import evaluate_one_epoch, train_one_epoch
from utils.misc import NativeScalerWithGradNormCount as NativeScaler
from utils.weight_decay import add_weight_decay


def get_args_parser():
    parser = argparse.ArgumentParser("AgriMAE pretraining")
    parser.add_argument("--config", default="", type=str, help="YAML config file")

    # Training
    parser.add_argument("--batch_size", default=128, type=int, help="Per GPU")
    parser.add_argument("--epochs", default=200, type=int)
    parser.add_argument(
        "--accum_iter", default=1, type=int, help="Gradient accumulation steps"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--resume", default="", help="Checkpoint to resume from")
    parser.add_argument("--start_epoch", default=0, type=int)
    parser.add_argument(
        "--save_interval", default=20, type=int, help="Save every N epochs"
    )
    parser.add_argument("--num_workers", default=8, type=int)
    parser.add_argument("--pin_mem", action="store_true")
    parser.add_argument("--no_pin_mem", action="store_false", dest="pin_mem")
    parser.set_defaults(pin_mem=True)

    # Model
    parser.add_argument("--model", default="mae_vit_base_patch16_dec512d8b")
    parser.add_argument("--input_size", default=224, type=int)
    parser.add_argument("--mask_ratio", default=0.75, type=float)
    parser.add_argument(
        "--objective",
        default="feature",
        choices=["pixel", "feature"],
        help="Reconstruct pixels (MAE) or DINOv3 features",
    )
    parser.add_argument(
        "--norm_pix_loss",
        action="store_true",
        help="Per-patch normalised pixel targets (keep off: the pixel head is frozen)",
    )
    parser.add_argument(
        "--checkpoint_path",
        default="",
        help="MAE checkpoint used to initialise the model",
    )
    parser.add_argument(
        "--teacher_weights",
        default="",
        help="DINOv3 ViT-L/16 weights, for the feature objective",
    )
    parser.add_argument("--adapter_dim", default=512, type=int)
    parser.add_argument("--train_adapter", action="store_true", default=True)
    parser.add_argument(
        "--no_train_adapter", action="store_false", dest="train_adapter"
    )
    parser.add_argument(
        "--train_norm",
        action="store_true",
        default=True,
        help="Also train the LayerNorm parameters",
    )
    parser.add_argument("--no_train_norm", action="store_false", dest="train_norm")

    # Optimizer
    parser.add_argument("--weight_decay", default=0.01, type=float)
    parser.add_argument("--lr", default=None, type=float, help="Absolute learning rate")
    parser.add_argument(
        "--blr",
        default=1e-3,
        type=float,
        help="Base lr, used when --lr is not set: lr = blr * batch_size / 256",
    )
    parser.add_argument("--min_lr", default=0.0, type=float)
    parser.add_argument("--warmup_epochs", default=5, type=int)
    parser.add_argument(
        "--clip_grad", default=None, type=float, help="Gradient norm clipping"
    )

    # Data
    parser.add_argument("--source", default="local", choices=["local", "huggingface"])
    parser.add_argument("--train_data_path", default="", help="Image folder")
    parser.add_argument("--val_data_path", default="", help="Image folder")
    parser.add_argument("--hf_repo_id", default="", help="Hugging Face dataset")
    parser.add_argument("--hf_train_split", default="train")
    parser.add_argument("--hf_val_split", default="validation")

    # Logging
    parser.add_argument("--output_dir", default="./output_dir")
    parser.add_argument(
        "--log_stats_freq",
        default=200,
        type=int,
        help="Log a training reconstruction to W&B every N iterations",
    )
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", default="agrimae")
    parser.add_argument("--wandb_entity", default=None)
    parser.add_argument("--wandb_logdir", default="./wandb")
    parser.add_argument("--wandb_run_name", default=None)

    return parser


def main():
    args = misc.parse_args_with_config(get_args_parser())

    device = torch.device(args.device)
    misc.set_seed(args.seed)

    if args.use_wandb:
        import wandb

        misc.init_wandb(args)

    data_loader_train, data_loader_val = build_data_loader(args)
    model = build_model(args, device)

    eff_batch_size = args.batch_size * args.accum_iter
    if args.lr is None:
        args.lr = args.blr * eff_batch_size / 256
    print(f"Learning rate: {args.lr:.2e}, effective batch size: {eff_batch_size}")

    # Only the trainable parameters are passed to the optimizer;
    param_groups = add_weight_decay(model, weight_decay=args.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    loss_scaler = NativeScaler()

    if args.resume:
        misc.load_model(args, model, optimizer, loss_scaler)

    if args.use_wandb:
        wandb.watch(model)

    best_val_loss = float("inf")
    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        train_stats = train_one_epoch(
            model, data_loader_train, optimizer, device, epoch, loss_scaler, args
        )
        log = {
            "loss/train": train_stats["loss"],
            "lr": train_stats["lr"],
            "epoch": epoch,
        }

        if data_loader_val is not None:
            val_stats = evaluate_one_epoch(model, data_loader_val, device, epoch, args)
            log.update(
                {
                    "loss/val": val_stats["loss"],
                    "metrics/psnr": val_stats["psnr"],
                    "metrics/ssim": val_stats["ssim"],
                }
            )

            if val_stats["loss"] < best_val_loss:
                best_val_loss = val_stats["loss"]
                print(f"New best model at epoch {epoch}: val loss {best_val_loss:.6f}")
                if args.output_dir:
                    misc.save_model(
                        args, epoch, model, optimizer, loss_scaler, name="best_model"
                    )

        if args.use_wandb:
            if train_stats["viz"] is not None:
                log["train/reconstruction"] = wandb.Image(train_stats["viz"])
            if data_loader_val is not None and val_stats["viz"] is not None:
                log["val/reconstruction"] = wandb.Image(val_stats["viz"])
            wandb.log(log, step=epoch)

        if args.output_dir and (
            epoch % args.save_interval == 0 or epoch + 1 == args.epochs
        ):
            misc.save_model(args, epoch, model, optimizer, loss_scaler)

    total_time = datetime.timedelta(seconds=int(time.time() - start_time))
    print(f"Total training time {total_time}")


if __name__ == "__main__":
    main()

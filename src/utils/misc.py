# --------------------------------------------------------
# References:
# MAE: https://github.com/facebookresearch/mae
# DeiT: https://github.com/facebookresearch/deit
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# --------------------------------------------------------

import math
import os
import random
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import yaml
from torch import inf


class AverageMeter:
    def __init__(self):
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.sum += val * n
        self.count += n

    @property
    def avg(self):
        return self.sum / max(1, self.count)


class NativeScalerWithGradNormCount:
    """AMP gradient scaler that also returns the gradient norm."""

    state_dict_key = "amp_scaler"

    def __init__(self):
        self._scaler = torch.amp.GradScaler("cuda")

    def __call__(
        self,
        loss,
        optimizer,
        clip_grad=None,
        parameters=None,
        create_graph=False,
        update_grad=True,
    ):
        self._scaler.scale(loss).backward(create_graph=create_graph)
        if not update_grad:
            return None

        self._scaler.unscale_(optimizer)
        if clip_grad:
            assert parameters is not None
            norm = torch.nn.utils.clip_grad_norm_(parameters, clip_grad)
        else:
            norm = get_grad_norm_(parameters)
        self._scaler.step(optimizer)
        self._scaler.update()
        return norm

    def state_dict(self):
        return self._scaler.state_dict()

    def load_state_dict(self, state_dict):
        self._scaler.load_state_dict(state_dict)


def get_grad_norm_(parameters, norm_type: float = 2.0) -> torch.Tensor:
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    parameters = [p for p in parameters if p.grad is not None]
    if len(parameters) == 0:
        return torch.tensor(0.0)

    norm_type = float(norm_type)
    device = parameters[0].grad.device
    if norm_type == inf:
        return max(p.grad.detach().abs().max().to(device) for p in parameters)
    return torch.norm(
        torch.stack(
            [torch.norm(p.grad.detach(), norm_type).to(device) for p in parameters]
        ),
        norm_type,
    )


def set_seed(seed):
    print(f"Setting random seed to {seed}")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    cudnn.benchmark = True


def init_wandb(args):
    import wandb

    wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        dir=args.wandb_logdir,
        name=args.wandb_run_name,
        config=vars(args),
    )


def print_model_stats(model):
    """Print total and trainable parameters, not counting the frozen teacher."""
    params = [p for n, p in model.named_parameters() if not n.startswith("teacher.")]
    total = sum(p.numel() for p in params)
    trainable = sum(p.numel() for p in params if p.requires_grad)
    print(f"Total parameters: {total / 1e6:.2f} M")
    print(
        f"Trainable parameters: {trainable / 1e6:.2f} M "
        f"({trainable / total * 100:.2f}%)"
    )


def parse_args_with_config(parser):
    """Parse arguments, using a YAML config (--config) as the defaults.

    Priority: command line > config file > argparse defaults. Sections in the
    YAML file (training, model, ...) are only for readability: all keys are
    flattened and must match a command line argument.
    """
    args = parser.parse_args()
    if not args.config:
        return args
    if not os.path.exists(args.config):
        raise FileNotFoundError(f"Config file not found: {args.config}")

    print(f"Loading configuration from {args.config}")
    with open(args.config) as f:
        yaml_config = yaml.safe_load(f) or {}

    flat = {}
    for key, value in yaml_config.items():
        if isinstance(value, dict):
            flat.update(value)
        else:
            flat[key] = value

    unknown = [key for key in flat if not hasattr(args, key)]
    if unknown:
        raise ValueError(f"Unknown keys in {args.config}: {unknown}")

    parser.set_defaults(**flat)
    return parser.parse_args()


def save_model(args, epoch, model, optimizer, loss_scaler, name=None):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    name = name or f"checkpoint-{epoch}"
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "scaler": loss_scaler.state_dict(),
            "args": args,
        },
        output_dir / f"{name}.pth",
    )


def load_model(args, model, optimizer, loss_scaler):
    """Resume model, optimizer and scaler state from args.resume."""
    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=False)
    print(f"Resumed checkpoint {args.resume}")

    if "optimizer" in checkpoint and "epoch" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
        args.start_epoch = checkpoint["epoch"] + 1
        if "scaler" in checkpoint:
            loss_scaler.load_state_dict(checkpoint["scaler"])
        print(f"Resuming training from epoch {args.start_epoch}")


def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    """Fill tensor with a truncated normal distribution N(mean, std) in [a, b].

    Method: https://people.sc.fsu.edu/~jburkardt/presentations/truncated_normal.pdf
    """

    def norm_cdf(x):
        return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        warnings.warn(
            "mean is more than 2 std from [a, b] in trunc_normal_. "
            "The distribution of values may be incorrect.",
            stacklevel=2,
        )

    with torch.no_grad():
        lo = norm_cdf((a - mean) / std)
        hi = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * lo - 1, 2 * hi - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.0))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor

import torch

from models import models_mae
from utils.misc import print_model_stats


def freeze_parameters(model, train_norm=True):
    for name, p in model.named_parameters():
        if "adapter" in name or "decoder_feat_pred" in name:
            p.requires_grad = True
        elif "norm" in name.lower() and "teacher" not in name:
            p.requires_grad = train_norm
        else:
            p.requires_grad = False


def get_model(
    model_name="mae_vit_base_patch16_dec512d8b",
    checkpoint_path=None,
    teacher_weights=None,
    adapter_dim=512,
    train_adapter=True,
    train_norm=True,
    norm_pix_loss=False,
    mask_ratio=0.75,
    objective="feature",
):
    """Build AgriMAE, load the MAE initialisation and freeze the backbone."""
    model = models_mae.__dict__[model_name](
        norm_pix_loss=norm_pix_loss,
        mask_ratio=mask_ratio,
        adapter_dim=adapter_dim,
        train_adapter=train_adapter,
        objective=objective,
        teacher_weights=teacher_weights,
    )

    if checkpoint_path:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("model", checkpoint)
        model.load_state_dict(state_dict, strict=False)
        print(f"Loaded weights from {checkpoint_path}")

    freeze_parameters(model, train_norm=train_norm)
    print_model_stats(model)
    return model


def build_model(args, device):
    model = get_model(
        model_name=args.model,
        checkpoint_path=args.checkpoint_path,
        teacher_weights=args.teacher_weights,
        adapter_dim=args.adapter_dim if args.train_adapter else 0,
        train_adapter=args.train_adapter,
        train_norm=args.train_norm,
        norm_pix_loss=args.norm_pix_loss,
        mask_ratio=args.mask_ratio,
        objective=args.objective,
    )
    return model.to(device)

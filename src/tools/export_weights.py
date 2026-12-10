"""Turn a training checkpoint into a small safetensors file for release.

Usage:
    python -m tools.export_weights CHECKPOINT.pth agrimae.safetensors
    python -m tools.export_weights CHECKPOINT.pth encoder.safetensors --encoder_only
"""

import argparse

import torch
from safetensors.torch import save_file

from models.models_vit import ENCODER_PREFIXES

DROP_PREFIXES = ("teacher.", "layer_heads.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="Training checkpoint (.pth)")
    parser.add_argument("output", help="Output file (.safetensors)")
    parser.add_argument(
        "--encoder_only",
        action="store_true",
        help="Keep only the encoder (no decoder, no feature head)",
    )
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model", checkpoint)
    train_args = checkpoint.get("args")

    keep = ENCODER_PREFIXES if args.encoder_only else None
    state_dict = {
        k: v.contiguous()
        for k, v in state_dict.items()
        if not k.startswith(DROP_PREFIXES) and (keep is None or k.startswith(keep))
    }

    # Model settings needed to rebuild the architecture, stored as metadata
    metadata = {"format": "pt", "encoder_only": str(args.encoder_only)}
    for key in ("model", "adapter_dim", "input_size", "objective"):
        if train_args is not None and hasattr(train_args, key):
            metadata[key] = str(getattr(train_args, key))

    save_file(state_dict, args.output, metadata=metadata)
    n_params = sum(v.numel() for v in state_dict.values())
    print(f"Saved {len(state_dict)} tensors ({n_params / 1e6:.1f} M) to {args.output}")
    print(f"Metadata: {metadata}")


if __name__ == "__main__":
    main()

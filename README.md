# AgriField-40K: Adapting Vision Models to Agriculture With Efficient Continual Pretraining

<p align="center">
  <a href="https://dtu-pas.github.io/agrifield40k/"><img src="https://img.shields.io/badge/🌐-Project%20Page-green" alt="Project Page"></a>
  <a href="https://arxiv.org/pdf/2608.07984"><img src="https://img.shields.io/badge/📄-Paper-b31b1b" alt="Paper"></a>
  <a href="https://huggingface.co/datasets/dtu-pcas/AgriField-40K"><img src="https://img.shields.io/badge/🤗-Dataset-yellow" alt="Dataset"></a>
  <a href="https://huggingface.co/dtu-pcas/AgriMAE"><img src="https://img.shields.io/badge/🤗-Weights-yellow" alt="Weights"></a>
</p>

<p align="center">
  <a href="https://scholar.google.com/citations?user=upyzrnkAAAAJ&hl=da&oi=ao">Vasileios Tzouras</a> ·
  <a href="https://scholar.google.com/citations?user=LVACmX4AAAAJ">Paraskevas Pegios</a> ·
  <a href="https://scholar.google.com/citations?user=YAx9230AAAAJ&hl=en">Lazaros Nalpantidis</a>
</p>

<p align="center">
  <em>CVPPA Workshop @ ECCV 2026 — Computer Vision in Plant Phenotyping and Agriculture</em>
</p>

---

Official repository for the paper *"AgriField-40K: Adapting Vision Models to Agriculture With
Efficient Continual Pretraining"* (CVPPA Workshop @ ECCV 2026), introducing **AgriField-40K**, a
field-centric agricultural dataset built from 17 public resources, and **AgriMAE**, a
parameter-efficient continual pretraining baseline for adapting natural-image MAEs to agriculture.

AgriMAE adapts an ImageNet-pretrained MAE to agricultural field images by continual pretraining on AgriField-40K. The MAE encoder and decoder stay frozen. Only small [AdaptFormer](https://github.com/ShoufaChen/AdaptFormer) adapters in each transformer block are trained: 14M of the 126M parameters of the ViT-B/16 MAE. Pretraining fits on a single consumer GPU.

Two pretraining objectives are supported:

| Objective | Target | Loss |
|---|---|---|
| `pixel` | Pixels of the masked patches (standard MAE) | Mean squared error |
| `feature` | Features of a frozen DINOv3 ViT-L/16 for all tokens | Cosine distance |

## Installation

```bash
git clone https://github.com/DTU-PAS/agrifield40k.git
cd agrifield40k
pip install -r requirements.txt
cd src
```

Tested with Python 3.11 and PyTorch 2.11. All commands and code below are run from the `src/` folder.

## Using the pretrained encoder

The ViT-B/16 encoder trained with the feature objective is on the [Hugging Face Hub](https://huggingface.co/dtu-pcas/AgriMAE).

```python
import torch
from models.models_vit import agrimae_vit_base

model = agrimae_vit_base().eval()  # downloads the weights from the Hub

# Images: 224x224 RGB, normalised with the ImageNet mean and std
images = torch.randn(2, 3, 224, 224)
with torch.no_grad():
    tokens = model.forward_features(images)  # (2, 197, 768): CLS + 14x14 patches
    pooled = model(images)  # (2, 768): CLS token
```

Pass `num_classes=N` to add a linear head, and `global_pool=True` to pool the patch tokens instead of using the CLS token. To load a checkpoint of your own, use `load_encoder(vit_base_patch16(adapter_dim=512), path)`.

## Pretraining

### 1. Checkpoints

Put these in `src/checkpoints/`:

- **MAE ViT-B/16 with its decoder**: `mae_visualize_vit_base.pth` from the [MAE repository](https://github.com/facebookresearch/mae). AgriMAE starts from this model. The decoder is needed, so the encoder-only MAE checkpoints do not work.
- **DINOv3 ViT-L/16** (`feature` objective only): `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`. Request access through the [DINOv3 repository](https://github.com/facebookresearch/dinov3). The model code is fetched with `torch.hub` the first time.

### 2. Data

AgriField-40K is on the [Hugging Face Hub](https://huggingface.co/datasets/dtu-pcas/AgriField-40K). Either:

- **Load it from the Hub** (simplest): in the config, set `source: "huggingface"` and `hf_repo_id: "dtu-pcas/AgriField-40K"`. The `train` and `validation` splits are used.
- **Use local image folders:** set `train_data_path` and `val_data_path`. Subfolders are searched recursively for `.jpg`, `.jpeg` and `.png` files, so you can also use your own images. The dataset card shows how to export AgriField-40K as image files.

### 3. Train

```bash
# Feature reconstruction (DINOv3 teacher)
python -m pretrain.main_pretrain --config configs/pretrain_vit_base_feature.yaml

# Pixel reconstruction (no teacher needed)
python -m pretrain.main_pretrain --config configs/pretrain_vit_base_feature.yaml --objective pixel --output_dir output_dir_pixel
```

Run the commands from the `src/` folder. Any config value can be overridden on the command line, for example `--batch_size 64 --output_dir runs/test`. Use `--resume <checkpoint>` to continue a run and `--use_wandb` to log to Weights & Biases.

The output directory receives `checkpoint-<epoch>.pth` every `save_interval` epochs, plus `best_model.pth` (lowest validation loss).

### 4. Export the weights

Training checkpoints also contain the optimizer state and, for the `feature` objective, the DINOv3 teacher. To get a small safetensors file with only the AgriMAE weights:

```bash
python -m tools.export_weights output_dir/checkpoint-199.pth agrimae_vit_base.safetensors
# Encoder only, for downstream use:
python -m tools.export_weights output_dir/checkpoint-199.pth agrimae_vit_base_encoder.safetensors --encoder_only
```

## Repository structure

```
docs/           project page
src/
├── configs/    pretraining config (feature objective; use --objective pixel for pixel reconstruction)
├── models/     AgriMAE (models_mae.py), AdaptFormer adapter, ViT encoder for downstream use
├── pretrain/   training entry point, training loop and datasets
├── tools/      weight export
└── utils/      learning rate schedule, position embeddings, helpers
```

## Acknowledgements

This code builds on [MAE](https://github.com/facebookresearch/mae), [DINOv3](https://github.com/facebookresearch/dinov3), [timm](https://github.com/huggingface/pytorch-image-models) and [AdaptFormer](https://github.com/ShoufaChen/AdaptFormer).

## License

The code is released under [CC BY-NC 4.0](LICENSE). Parts are adapted from [MAE](https://github.com/facebookresearch/mae), also CC BY-NC 4.0. The DINOv3 weights are under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). The AgriField-40K dataset is released under CC BY-SA 4.0.

## Citation

If you find this work useful, please cite:

```bibtex
@article{tzouras2026agrifield,
  title   = {AgriField-40K: Adapting Vision Models to Agriculture With Efficient Continual Pretraining},
  author  = {Tzouras, Vasileios and Pegios, Paraskevas and Nalpantidis, Lazaros},
  journal = {arXiv preprint arXiv:2608.07984},
  year    = {2026}
}
```

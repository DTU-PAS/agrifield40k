import os
import random
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


class ImageFolderDataset(Dataset):
    """All images found recursively under a folder. Labels are not used."""

    def __init__(self, data_path, transform=None):
        self.transform = transform
        self.image_files = sorted(
            str(p)
            for p in Path(data_path).rglob("*")
            if p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not self.image_files:
            raise FileNotFoundError(f"No images found in {data_path}")
        print(f"Found {len(self.image_files)} images in {data_path}")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        image = Image.open(self.image_files[idx]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, 0  # dummy label


class HFImageDataset(Dataset):
    """A Hugging Face dataset split with an 'image' column."""

    def __init__(self, repo_id, split, transform=None):
        from datasets import load_dataset

        self.data = load_dataset(repo_id, split=split)
        self.transform = transform
        print(f"Loaded {len(self.data)} images from {repo_id} [{split}]")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image = self.data[idx]["image"].convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, 0


def build_transforms(args, is_train=True):
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    if is_train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    args.input_size,
                    scale=(0.2, 1.0),
                    interpolation=InterpolationMode.BICUBIC,
                ),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(args.input_size),
            transforms.ToTensor(),
            normalize,
        ]
    )


def build_dataset(args, is_train=True):
    transform = build_transforms(args, is_train)

    if args.source == "huggingface":
        split = args.hf_train_split if is_train else args.hf_val_split
        if not split:
            return None
        return HFImageDataset(args.hf_repo_id, split, transform=transform)

    path = args.train_data_path if is_train else args.val_data_path
    if not path:
        return None
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Data folder not found: {path}")
    return ImageFolderDataset(path, transform=transform)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def build_data_loader(args):
    """Return the train and validation loaders (validation may be None)."""
    dataset_train = build_dataset(args, is_train=True)
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader_train = DataLoader(
        dataset_train,
        shuffle=True,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=generator,
    )

    dataset_val = build_dataset(args, is_train=False)
    loader_val = None
    if dataset_val is not None:
        loader_val = DataLoader(
            dataset_val,
            shuffle=False,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
            drop_last=False,
        )
    return loader_train, loader_val

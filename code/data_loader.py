"""Data loading: stratified splits, augmentations, optional weighted sampler for rare classes."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, transforms

from utils import compute_class_weights, read_species_csv, stratified_indices


def build_transforms(
    image_size: int,
    aug: dict[str, Any],
    train: bool,
) -> transforms.Compose:
    mean = aug["normalization"]["mean"]
    std = aug["normalization"]["std"]
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size),
                transforms.RandomRotation(aug.get("random_rotation", 15)),
                transforms.RandomHorizontalFlip(p=aug.get("horizontal_flip", 0.5)),
                transforms.ColorJitter(
                    brightness=aug["color_jitter"]["brightness"],
                    contrast=aug["color_jitter"]["contrast"],
                    saturation=aug["color_jitter"]["saturation"],
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.15)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


class BirdImageFolder(datasets.ImageFolder):
    """ImageFolder with 0-based class indices aligned to species CSV order (sorted folder names)."""


def load_label_mapping(species_csv: Path) -> dict[str, int]:
    rows = read_species_csv(species_csv)
    mapping: dict[str, int] = {}
    for row in rows:
        idx = int(row["#"]) - 1
        slug = row["Scientific_Name"].replace(" ", "_")
        mapping[slug] = idx
    return mapping


def make_dataloaders(
    config: dict[str, Any],
    images_root: Path,
    species_csv: Path,
    use_weighted_sampler: bool = True,
    num_workers: int = 2,
) -> tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    ds_cfg = config["dataset"]
    aug = config["augmentation"]
    num_classes = ds_cfg["num_classes"]
    image_size = ds_cfg["image_size"]

    train_tf = build_transforms(image_size, aug, train=True)
    eval_tf = build_transforms(image_size, aug, train=False)

    full_train = datasets.ImageFolder(str(images_root), transform=train_tf)
    full_eval = datasets.ImageFolder(str(images_root), transform=eval_tf)

    if len(full_train.classes) != num_classes:
        raise ValueError(
            f"Expected {num_classes} class folders under {images_root}, found {len(full_train.classes)}"
        )

    labels = [sample[1] for sample in full_train.samples]
    tr_idx, va_idx, te_idx = stratified_indices(
        labels,
        num_classes,
        ds_cfg["train_split"],
        ds_cfg["val_split"],
        seed=42,
    )

    train_set = Subset(full_train, tr_idx)
    val_set = Subset(full_eval, va_idx)
    test_set = Subset(full_eval, te_idx)

    train_labels = [labels[i] for i in tr_idx]
    rare_names = set(config.get("training", {}).get("rare_species_scientific", []))
    rows = read_species_csv(species_csv)
    sci_to_idx = {row["Scientific_Name"]: int(row["#"]) - 1 for row in rows}
    rare_idx = {sci_to_idx[s] for s in rare_names if s in sci_to_idx}

    sampler = None
    if use_weighted_sampler:
        weights = compute_class_weights(
            train_labels,
            num_classes,
            rare_idx=rare_idx,
            rare_mult=config.get("training", {}).get("rare_species_weight_multiplier", 2.0),
        )
        sample_weights = [weights[labels[i]].item() for i in tr_idx]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    batch_cnn = config["models"]["cnn"]["batch_size"]
    batch_r = config["models"]["resnet50"]["batch_size"]
    batch_v = config["models"]["vit"]["batch_size"]
    batch_size = min(batch_cnn, batch_r, batch_v)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    class_names = full_train.classes
    return train_loader, val_loader, test_loader, class_names


class CUBImageDataset(torch.utils.data.Dataset):
    """Minimal CUB-200-2011 dataset from images + image_class_labels.txt."""

    def __init__(self, cub_root: Path, split: str, transform: transforms.Compose) -> None:
        self.transform = transform
        images_file = cub_root / "images.txt"
        labels_file = cub_root / "image_class_labels.txt"
        split_file = cub_root / "train_test_split.txt"
        if not images_file.exists():
            raise FileNotFoundError(f"CUB dataset not found at {cub_root}")
        id_to_path: dict[int, str] = {}
        with open(images_file, encoding="utf-8") as f:
            for line in f:
                i, p = line.strip().split()
                id_to_path[int(i)] = p
        id_to_label: dict[int, int] = {}
        with open(labels_file, encoding="utf-8") as f:
            for line in f:
                i, c = line.strip().split()
                id_to_label[int(i)] = int(c) - 1
        self.samples: list[tuple[str, int]] = []
        want = 1 if split == "train" else 0
        with open(split_file, encoding="utf-8") as f:
            for line in f:
                i, is_train = line.strip().split()
                if int(is_train) != want:
                    continue
                idx = int(i)
                path = cub_root / "images" / id_to_path[idx]
                self.samples.append((str(path), id_to_label[idx]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        path, y = self.samples[i]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, y

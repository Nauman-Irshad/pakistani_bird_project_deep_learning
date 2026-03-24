"""Utilities: config loading, class weights, split helpers."""
from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_class_weights(
    labels: list[int],
    num_classes: int,
    rare_idx: set[int] | None = None,
    rare_mult: float = 2.0,
) -> torch.Tensor:
    counts = np.bincount(np.array(labels), minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    weights = 1.0 / counts
    if rare_idx:
        for i in rare_idx:
            if i < num_classes:
                weights[i] *= rare_mult
    weights = weights / weights.sum() * num_classes
    return torch.tensor(weights, dtype=torch.float32)


def stratified_indices(
    labels: list[int],
    num_classes: int,
    train_ratio: float,
    val_ratio: float,
    seed: int = 42,
) -> tuple[list[int], list[int], list[int]]:
    rng = random.Random(seed)
    by_class: dict[int, list[int]] = {c: [] for c in range(num_classes)}
    for idx, y in enumerate(labels):
        if y in by_class:
            by_class[y].append(idx)
    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []
    for c in range(num_classes):
        idxs = by_class[c]
        rng.shuffle(idxs)
        n = len(idxs)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        train_idx.extend(idxs[:n_train])
        val_idx.extend(idxs[n_train : n_train + n_val])
        test_idx.extend(idxs[n_train + n_val :])
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)
    return train_idx, val_idx, test_idx


def read_species_csv(csv_path: Path) -> list[dict[str, str]]:
    with open(csv_path, encoding="utf-8") as f:
        return list(csv.DictReader(f))

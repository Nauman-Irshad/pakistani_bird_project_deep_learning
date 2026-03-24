"""Evaluation: top-k, precision/recall/F1, confusion matrix, per-class acc, CUB cross-domain."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from data_loader import CUBImageDataset, build_transforms, make_dataloaders
from models import CustomCNN, ResNet50Bird, VisionTransformerBird
from utils import load_config


@torch.no_grad()
def collect_predictions(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys: list[int] = []
    ps: list[int] = []
    for x, y in tqdm(loader, desc="eval"):
        x = x.to(device)
        logits = model(x)
        pred = logits.argmax(dim=1).cpu().numpy()
        ys.extend(y.numpy().tolist())
        ps.extend(pred.tolist())
    return np.array(ys), np.array(ps)


def top_k_accuracy(y_true: np.ndarray, logits_or_probs: np.ndarray, k: int) -> float:
    if logits_or_probs.ndim == 1:
        return accuracy_score(y_true, logits_or_probs)
    idx = np.argsort(-logits_or_probs, axis=1)[:, :k]
    return np.mean([yt in idx[i] for i, yt in enumerate(y_true)])


def run_eval_pakistani(
    config_path: Path,
    weights_path: Path,
    model_name: str,
    device: torch.device,
) -> dict:
    cfg = load_config(config_path)
    root = Path(__file__).resolve().parent
    images_root = (root / cfg["dataset"]["path"] / "images").resolve()
    species_csv = (root / cfg["dataset"]["species_csv"]).resolve()

    _, _, test_loader, _ = make_dataloaders(cfg, images_root, species_csv, use_weighted_sampler=False)
    num_classes = cfg["dataset"]["num_classes"]

    if model_name == "cnn":
        model = CustomCNN(num_classes=num_classes)
    elif model_name == "resnet50":
        model = ResNet50Bird(num_classes=num_classes)
    else:
        model = VisionTransformerBird(num_classes=num_classes)

    ckpt = torch.load(weights_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.to(device)

    logits_list: list[np.ndarray] = []
    ys_list: list[int] = []
    model.eval()
    for x, y in tqdm(test_loader, desc="test"):
        x = x.to(device)
        logits = model(x).cpu().numpy()
        logits_list.append(logits)
        ys_list.extend(y.numpy().tolist())
    logits_all = np.concatenate(logits_list, axis=0)
    y_true = np.array(ys_list)
    y_pred = logits_all.argmax(axis=1)

    out = {
        "top1": float(accuracy_score(y_true, y_pred)),
        "top5": float(top_k_accuracy(y_true, logits_all, 5)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }

    cm = confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))
    results_dir = root.parent / "results" / "confusion_matrices"
    results_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm[:50, :50], cmap="Blues", square=False)
    plt.title(f"Confusion (first 50 classes) — {model_name}")
    plt.tight_layout()
    plt.savefig(results_dir / f"confusion_matrix_{model_name}.png", dpi=150)
    plt.close()

    per_class = []
    for c in range(num_classes):
        mask = y_true == c
        if mask.sum() == 0:
            acc_c = 0.0
        else:
            acc_c = float((y_pred[mask] == c).mean())
        per_class.append({"class_idx": c, "accuracy": acc_c})

    metrics_dir = root.parent / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with open(metrics_dir / "per_class_accuracy.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["class_idx", "accuracy"])
        w.writeheader()
        w.writerows(per_class)

    print(classification_report(y_true, y_pred, zero_division=0))
    return out


def run_cross_domain_cub(
    config_path: Path,
    weights_path: Path,
    model_name: str,
    device: torch.device,
    direction: str,
) -> float:
    """direction: 'cub_to_pk' = train CUB, test Pakistani (needs 200-way head); 'pk_to_cub' = train Pakistani, test CUB."""
    cfg = load_config(config_path)
    root = Path(__file__).resolve().parent
    cub_root = (root / cfg["dataset"]["cub_root"]).resolve()
    if not cub_root.exists():
        cub_root = (root.parent.parent / "data" / "CUB_200_2011").resolve()
    aug = cfg["augmentation"]
    image_size = cfg["dataset"]["image_size"]
    eval_tf = build_transforms(image_size, aug, train=False)

    if not cub_root.exists():
        print(f"CUB path not found: {cub_root}; skip cross-domain eval.")
        return float("nan")

    test_cub = CUBImageDataset(cub_root, split="test", transform=eval_tf)
    loader_cub = DataLoader(test_cub, batch_size=32, shuffle=False, num_workers=0)

    num_classes_pk = cfg["dataset"]["num_classes"]
    if model_name == "cnn":
        model = CustomCNN(num_classes=num_classes_pk)
    elif model_name == "resnet50":
        model = ResNet50Bird(num_classes=num_classes_pk)
    else:
        model = VisionTransformerBird(num_classes=num_classes_pk)

    ckpt = torch.load(weights_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.to(device)

    if direction == "pk_to_cub":
        ys, ps = collect_predictions(model, loader_cub, device)
        acc = accuracy_score(ys, ps) if len(ys) else float("nan")
        print(f"Pakistani-trained model on CUB test (261 vs 200 classes — random baseline): acc={acc:.4f}")
        return acc

    print("cub_to_pk requires a 200-class CUB-trained checkpoint mapped to Pakistani taxonomy; not automated here.")
    return float("nan")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--model", choices=("cnn", "resnet50", "vit"), default="resnet50")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cub", action="store_true", help="Run pk_to_cub cross test")
    args = parser.parse_args()

    device = torch.device(args.device)
    cfg_path = Path(__file__).resolve().parent / args.config
    w_path = Path(args.weights)

    run_eval_pakistani(cfg_path, w_path, args.model, device)
    if args.cub:
        run_cross_domain_cub(cfg_path, w_path, args.model, device, "pk_to_cub")


if __name__ == "__main__":
    main()

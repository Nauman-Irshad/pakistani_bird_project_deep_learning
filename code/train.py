"""Training loop: AMP, cosine LR, early stopping, TensorBoard, class-weighted CE."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import Subset
from tqdm import tqdm

from data_loader import make_dataloaders
from models import CustomCNN, ResNet50Bird, VisionTransformerBird
from model_paths import best_checkpoint_path, checkpoint_dir_for_model
from utils import compute_class_weights, load_config, read_species_csv


def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer,
    criterion,
    device: torch.device,
    scaler: GradScaler | None,
    use_amp: bool,
) -> float:
    model.train()
    total_loss = 0.0
    n = 0
    for x, y in tqdm(loader, desc="train", leave=False):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        if use_amp and scaler is not None:
            with autocast():
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * x.size(0)
        n += x.size(0)
    return total_loss / max(n, 1)


@torch.no_grad()
def evaluate(model: nn.Module, loader, criterion, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        n += x.size(0)
    return total_loss / max(n, 1), correct / max(n, 1e-8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--model", choices=("cnn", "resnet50", "vit"), default="resnet50")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(args.device)
    root = Path(__file__).resolve().parent
    images_root = (root / cfg["dataset"]["path"] / "images").resolve()
    species_csv = (root / cfg["dataset"]["species_csv"]).resolve()

    train_loader, val_loader, _, class_names = make_dataloaders(cfg, images_root, species_csv)
    num_classes = cfg["dataset"]["num_classes"]

    tr_subset = train_loader.dataset
    if isinstance(tr_subset, Subset):
        base = tr_subset.dataset
        labels_for_weight = [base.samples[i][1] for i in tr_subset.indices]
    else:
        labels_for_weight = [s[1] for s in tr_subset.samples]

    rows = read_species_csv(species_csv)
    sci_to_idx = {row["Scientific_Name"]: int(row["#"]) - 1 for row in rows}
    rare_idx = {
        sci_to_idx[s]
        for s in cfg.get("training", {}).get("rare_species_scientific", [])
        if s in sci_to_idx
    }

    weights = compute_class_weights(
        labels_for_weight,
        num_classes,
        rare_idx=rare_idx,
        rare_mult=cfg.get("training", {}).get("rare_species_weight_multiplier", 2.0),
    ).to(device)

    freeze_epochs = 0
    if args.model == "cnn":
        model = CustomCNN(num_classes=num_classes).to(device)
        mcfg = cfg["models"]["cnn"]
        epochs = mcfg["epochs"]
        lr = mcfg["learning_rate"]
    elif args.model == "resnet50":
        model = ResNet50Bird(num_classes=num_classes).to(device)
        mcfg = cfg["models"]["resnet50"]
        epochs = mcfg["epochs"]
        lr = mcfg["learning_rate"]
        freeze_epochs = mcfg.get("freeze_epochs", 20)
    else:
        model = VisionTransformerBird(num_classes=num_classes).to(device)
        mcfg = cfg["models"]["vit"]
        epochs = mcfg["epochs"]
        lr = mcfg["learning_rate"]

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = AdamW((p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    use_amp = cfg.get("training", {}).get("amp", True) and device.type == "cuda"
    scaler = GradScaler(enabled=use_amp)

    ckpt_root = Path(cfg["training"]["checkpoint_dir"])
    ckpt_dir = checkpoint_dir_for_model(ckpt_root, args.model)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(cfg["training"]["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))

    patience = cfg["training"].get("early_stopping_patience", 10)
    best_val = float("inf")
    stale = 0
    best_path = best_checkpoint_path(ckpt_root, args.model)

    for epoch in range(epochs):
        if args.model == "resnet50" and epoch == freeze_epochs:
            if isinstance(model, ResNet50Bird):
                model.unfreeze_last_stage()
                optimizer = AdamW(model.parameters(), lr=lr * 0.1, weight_decay=1e-4)
                scheduler = CosineAnnealingLR(optimizer, T_max=max(epochs - epoch, 1))

        tr_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler, use_amp)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        writer.add_scalar("loss/train", tr_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("acc/val", val_acc, epoch)
        print(f"Epoch {epoch+1}/{epochs}  train_loss={tr_loss:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            stale = 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "classes": class_names}, best_path)
        else:
            stale += 1
            if stale >= patience:
                print("Early stopping.")
                break

    writer.close()
    print(f"Best checkpoint: {best_path}")


if __name__ == "__main__":
    main()

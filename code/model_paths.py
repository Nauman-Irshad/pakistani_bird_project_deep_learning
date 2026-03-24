"""Standard paths for saved weights under models/checkpoints/."""
from __future__ import annotations

from pathlib import Path

# train.py --model name -> subdirectory under checkpoints/
ARCHIVE_FOLDER: dict[str, str] = {
    "cnn": "custom_cnn",
    "resnet50": "resnet50",
    "vit": "vit_base16",
}


def checkpoint_dir_for_model(checkpoint_root: Path, model_arg: str) -> Path:
    sub = ARCHIVE_FOLDER.get(model_arg, model_arg)
    return checkpoint_root / sub


def best_checkpoint_path(checkpoint_root: Path, model_arg: str) -> Path:
    return checkpoint_dir_for_model(checkpoint_root, model_arg) / "best.pth"


def find_resnet50_weights(project_models_dir: Path) -> Path | None:
    """Prefer new layout; fall back to legacy flat file."""
    candidates = [
        project_models_dir / "checkpoints" / "resnet50" / "best.pth",
        project_models_dir / "resnet50_best.pth",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None

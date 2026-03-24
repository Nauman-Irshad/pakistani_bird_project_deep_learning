"""Generate train.txt / val.txt / test.txt with stratified image paths (relative to images/)."""
from __future__ import annotations

import random
from pathlib import Path

from utils import load_config, stratified_indices


def main() -> None:
    cfg = load_config(Path(__file__).resolve().parent / "config.yaml")
    root = Path(__file__).resolve().parents[1]
    images_root = root / "dataset" / "images"
    split_dir = root / "dataset" / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)

    samples: list[tuple[str, int]] = []
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    for class_dir in sorted(images_root.iterdir()):
        if not class_dir.is_dir():
            continue
        try:
            cid = int(class_dir.name)
        except ValueError:
            continue
        for f in class_dir.iterdir():
            if f.suffix.lower() in exts:
                rel = f.relative_to(images_root).as_posix()
                samples.append((rel, cid))

    if not samples:
        for name in ("train.txt", "val.txt", "test.txt"):
            (split_dir / name).write_text("# add image paths relative to dataset/images\n", encoding="utf-8")
        print("No images found; wrote placeholder splits.")
        return

    labels = [s[1] for s in samples]
    num_classes = cfg["dataset"]["num_classes"]
    tr, va, te = stratified_indices(
        labels,
        num_classes,
        cfg["dataset"]["train_split"],
        cfg["dataset"]["val_split"],
        seed=42,
    )

    def write_list(path: Path, indices: list[int]) -> None:
        lines = [samples[i][0] for i in indices]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    write_list(split_dir / "train.txt", tr)
    write_list(split_dir / "val.txt", va)
    write_list(split_dir / "test.txt", te)
    print(f"Wrote splits: train={len(tr)} val={len(va)} test={len(te)}")


if __name__ == "__main__":
    main()

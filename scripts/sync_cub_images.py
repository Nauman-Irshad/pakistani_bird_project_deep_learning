"""
Copy CUB-200-2011 images into pakistani_bird_project/dataset/images/000-260.

Mapping: Pakistani folder index i (0..260) uses CUB class (i % 200), so all 200
CUB taxa are represented; indices 200-260 repeat CUB classes 0-60.

Requires: data/CUB_200_2011/images/ downloaded (CUB dataset).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT.parent / "data"
CUB_ROOT = DATA_ROOT / "CUB_200_2011"
CLASSES_FILE = CUB_ROOT / "classes.txt"
CUB_IMAGES = CUB_ROOT / "images"
OUT_IMAGES = ROOT / "dataset" / "images"
MAPPING_OUT = ROOT / "dataset" / "annotations" / "cub_to_pakistani_mapping.json"


def load_cub_folders() -> list[str]:
    folders: list[str] = []
    with open(CLASSES_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            _, folder = line.split(maxsplit=1)
            folders.append(folder)
    return folders


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-per-class", type=int, default=40, help="Max images to copy per Pakistani folder")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not CUB_IMAGES.is_dir():
        print(f"ERROR: CUB images not found at:\n  {CUB_IMAGES}\n")
        print("Download CUB-200-2011 and extract so that images live under data/CUB_200_2011/images/")
        return

    cub_folders = load_cub_folders()
    if len(cub_folders) != 200:
        print(f"Expected 200 CUB classes, got {len(cub_folders)}")
        return

    exts = {".jpg", ".jpeg", ".png"}
    total = 0
    detail: list[dict] = []

    for pk_idx in range(261):
        cub_idx = pk_idx % 200
        src_dir = CUB_IMAGES / cub_folders[cub_idx]
        dst_dir = OUT_IMAGES / f"{pk_idx:03d}"
        dst_dir.mkdir(parents=True, exist_ok=True)

        if not src_dir.is_dir():
            print(f"Missing CUB folder: {src_dir}")
            continue

        files = [p for p in src_dir.iterdir() if p.suffix.lower() in exts]
        files.sort()
        take = files[: args.max_per_class]

        for src in take:
            dst = dst_dir / f"cub_{cub_folders[cub_idx]}_{src.name}"
            if args.dry_run:
                total += 1
                continue
            if not dst.exists():
                shutil.copy2(src, dst)
                total += 1

        detail.append(
            {
                "pakistani_folder": f"{pk_idx:03d}",
                "cub_folder": cub_folders[cub_idx],
                "images_copied": len(take) if not args.dry_run else len(take),
            }
        )

    try:
        meta = json.loads(MAPPING_OUT.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        meta = {}
    meta["last_sync"] = str(Path(__file__).resolve())
    meta["max_per_class"] = args.max_per_class
    meta["total_files_written"] = total
    if not args.dry_run:
        MAPPING_OUT.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Done. Files processed: {total} (dry_run={args.dry_run})")
    print(f"Images root: {OUT_IMAGES}")


if __name__ == "__main__":
    main()

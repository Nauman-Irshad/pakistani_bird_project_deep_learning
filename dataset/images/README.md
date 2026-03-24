# Image folders `000`–`260`

Images are **not stored in Git** (too large). After cloning:

1. Download [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/) into `../data/CUB_200_2011/images/`.
2. Run from project root:

```bash
python scripts/sync_cub_images.py
```

This fills `000/` … `260/` with JPEGs mapped from CUB (`pakistani_index % 200`).

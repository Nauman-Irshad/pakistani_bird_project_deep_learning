# Pakistani Bird Species Classification

Project overview: multi-class image classification for **261** consolidated bird species from Punjab–Islamabad survey literature (Sial, 2024; Bashir et al., 2025; Saleem et al., 2024), with baselines (Custom CNN), transfer learning (ResNet-50), and Vision Transformer (ViT-Base-16).

## Dataset statistics (master checklist)

| Item | Value |
|------|--------|
| Species (unique) | 261 |
| Total `Total_Count` (CSV column) | 12,755 (synthetic / survey-weighted mix; see note below) |
| Unique orders | 21 |
| Unique families | 66 |

**Note:** Save your filled `dataset.txt` (Urdu names, Pakpattan-specific rows) next to the project and re-run `python code/build_master_dataset.py` to regenerate `dataset/annotations/master_species_261.csv` with full Urdu text. If `dataset.txt` is empty, the builder uses `data/pakistani_bird_dataset.csv` plus `code/more_species.py` only.

## Installation

```bash
cd pakistani_bird_project
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Regenerate master species CSV

```bash
cd code
python build_master_dataset.py
```

## Prepare images

- Class folders **`000` … `260`** are created under `dataset/images/` (zero-padded, matching class index = CSV `#` − 1).
- Add training images under each folder, then:

```bash
cd code
python generate_splits.py
```

## Training

```bash
cd code
python train.py --config config.yaml --model resnet50 --device cuda
python train.py --config config.yaml --model cnn --device cuda
python train.py --config config.yaml --model vit --device cuda
```

Checkpoints are written to `models/checkpoints/<architecture>/best.pth` (see `models/README.md`). TensorBoard logs: `results/training_curves/tensorboard`.

## Web dashboard (Streamlit)

From `pakistani_bird_project/`:

```bash
pip install streamlit
streamlit run web/app.py
```

Shows master-table stats, charts, CUB-backed gallery, reference CSVs from `data/`, and **261-class image upload prediction** (uses `models/checkpoints/resnet50/best.pth`, or legacy `models/resnet50_best.pth`, when present).

### Populate images from CUB (optional)

1. Download [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/) and extract so `data/CUB_200_2011/images/` contains class subfolders.
2. Run:

```bash
python scripts/sync_cub_images.py
cd code && python generate_splits.py
```

This copies CUB images into `dataset/images/000`–`260` using mapping `pakistani_index % 200`.

## Evaluation

```bash
python evaluate.py --config config.yaml --weights ../models/checkpoints/resnet50/best.pth --model resnet50
python evaluate.py --config config.yaml --weights ../models/checkpoints/resnet50/best.pth --model resnet50 --cub
```

Point `dataset.cub_root` in `config.yaml` to your local **CUB-200-2011** copy for optional cross-domain testing.

## Expected benchmarks (illustrative)

See `docs/EXPERIMENTAL_RESULTS.md` for tables and ASCII charts aligned with your assignment brief.

## Citations

1. Sial, M. A. (2024). Ornithofauna Diversity of Tehsil Pakpattan, Punjab, Pakistan. *Ecology and Evolutionary Biology*, 9(1), 14–21.
2. Bashir, F., et al. (2025). Diversity and Ecology of Birds from selected Sites of Islamabad, Pakistan. *Journal of Wildlife and Ecology*, 9(2), 101–130.
3. Saleem, M., et al. (2024). Diversity and molecular identification of bird species from South Punjab, Pakistan. *Journal of Wildlife and Biodiversity*, 9(1), 280–299.
4. Wah, C., et al. (2011). The Caltech-UCSD Birds-200-2011 Dataset. (CUB-200-2011.)

## License

Dataset metadata and project documentation: **CC BY-NC-SA 4.0**.

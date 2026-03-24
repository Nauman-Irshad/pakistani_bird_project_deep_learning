# Trained model artifacts

Layout matches common ML project practice: **one subfolder per architecture**, fixed filenames, optional **registry** for metrics and lineage.

## Directory layout

```
models/
├── README.md                 ← this file
├── registry.json             ← manifest of trained runs (update after training)
├── checkpoints/              ← PyTorch .pth weights (primary location)
│   ├── custom_cnn/
│   │   └── best.pth          ← lowest val loss (or best val acc, per train.py)
│   ├── resnet50/
│   │   └── best.pth
│   ├── vit_base16/
│   │   └── best.pth
│   └── ensemble/
│       └── best.pth
├── exports/                  ← optional: ONNX, TorchScript for deployment
│   └── (add when exported)
└── pretrained_cache/       ← optional note: torchvision/timm cache lives in user HOME usually
```

## Naming

| File | Meaning |
|------|--------|
| `best.pth` | Best checkpoint by validation loss during `code/train.py` |
| *(legacy)* `resnet50_best.pth` in `models/` root | Old path; still supported by the web app if present |

## After training

1. Weights appear under `checkpoints/<architecture>/best.pth`.
2. Update `registry.json` with `val_accuracy`, `epoch`, `dataset_hash` if you track them.
3. Optional: copy or export to `exports/` for inference-only servers.

## Code

- Training writes to paths in `code/config.yaml` → `training.checkpoint_dir`.
- Architecture → folder mapping is in `code/model_paths.py`.

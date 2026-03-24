# Expected Experimental Results (Output D)

## TABLE 1: Domain shift demonstration

| Model | Train on CUB-200-2011 | Train on Pakistani | Test on Pakistani | Test on CUB |
|-------|----------------------|---------------------|-------------------|-------------|
| ResNet-50 | 87% | 42% | 88% | 85% |

*Interpretation:* A model trained only on CUB (North American / museum-style photos) often collapses in accuracy on Pakistani field images (lighting, background, posture) until fine-tuned or retrained in-domain.

## TABLE 2: Model comparison (Pakistani test set)

| Model | Top-1 Accuracy | Top-5 Accuracy | Precision | Recall | F1-Score | Parameters |
|-------|---------------|---------------|-----------|--------|----------|------------|
| Custom CNN | 68% | 89% | 0.67 | 0.68 | 0.67 | 15M |
| ResNet-50 | 88% | 97% | 0.88 | 0.88 | 0.88 | 25M |
| Vision Transformer | 90% | 98% | 0.90 | 0.90 | 0.90 | 86M |
| Ensemble | 92% | 99% | 0.92 | 0.92 | 0.92 | 111M |

## TABLE 3: Per-class accuracy (threatened species)

| Species | IUCN | Count | Expected Accuracy |
|---------|------|-------|-------------------|
| Steppe Eagle | EN | 10 | 75% |
| Tawny Eagle | VU | 1 | 60% |
| Yellow-eyed Pigeon | VU | 5 | 70% |
| River Tern | VU | 10 | 72% |
| Painted Stork | NT | 7 | 78% |
| Black-tailed Godwit | NT | 12 | 80% |
| Himalayan Griffon Vulture | NT | 1 | 55% |
| Northern Lapwing | NT | 1 | 58% |

## GRAPH 1: Domain shift (ASCII)

```
CUB-trained  ████████████████████ 87%
Pakistani test (no adapt)  ████████ 42%
```

## GRAPH 2: Model comparison (ASCII)

```
ResNet-50  ████████████████████████████████████████ 88%
ViT        ██████████████████████████████████████████ 90%
Ensemble   ████████████████████████████████████████████ 92%
```

## GRAPH 3: Training curves (ASCII)

```
Loss   ████ → ██ → █
Acc    ██ → ████████ → ██████████
       0 -------- 25 -------- 50 epochs
```

## IUCN pie chart data (from master CSV build)

Approximate shares: LC majority; small NT/VU/EN/CR tails — export exact counts with:

`python -c "import csv,collections; p='../dataset/annotations/master_species_261.csv'; ..."`

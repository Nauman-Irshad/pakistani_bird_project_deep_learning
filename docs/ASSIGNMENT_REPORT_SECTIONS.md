# Assignment report sections (Output G — paste into PDF)

## 1. Header

- Serial Number: _______________
- Course: _______________
- Assignment: Pakistani Bird Species Classification / Deep Learning
- Date: _______________
- Name: _______________
- Student ID: _______________

## 2. Introduction

Pakistan hosts **780+** bird species across Himalayan, Indus plain, desert, and coastal ecosystems, yet deep learning benchmarks remain dominated by Western datasets. **CUB-200-2011** (Wah et al., 2011) offers fine-grained North American bird photos but induces **domain shift** when applied to South Asian field imagery (lighting, vegetation, urban clutter). This project consolidates recent Pakistani ornithological surveys and proposes a **261-class** checklist with reproducible training protocols and transfer-learning baselines.

## 3. Literature review

- **CUB-200-2011:** 200 species, attribute and part annotations; geographic bias toward North America.
- **Sial (2024), Pakpattan:** 41 species, 30 families, 12 orders, 1,884 individuals; Shannon–Wiener **3.4185**.
- **Bashir et al. (2025), Islamabad:** 230 species; 23 new Islamabad records; Shannon **5.16**, Simpson **0.9926**, evenness **0.7608**.
- **Saleem et al. (2024), South Punjab:** 33 species; COI barcoding (GenBank **OL468735–OL468807**); genetic divergence **0.154 ± 0.009**; Shannon **3.261**, Simpson **0.9562**.

## 4. Dataset creation protocol

See `docs/DATASET_CREATION_PROTOCOL.md` (transects, five Islamabad habitat strata, GPS hubs, expert two-reviewer labels, COCO boxes, 70/15/15 stratified splits).

## 5. Consolidated dataset statistics

Report **261** species; **~21** orders and **~66** families in the merged CSV; IUCN breakdown from `master_species_261.csv`; regional split Pakpattan / Islamabad / South Punjab / Combined; habitat counts Urban / Agri-Rural / Forest / Desert / Wetland.

## 6. Model architectures

- **Custom CNN:** four conv–pool stacks, dense 512→256, 261 logits.
- **ResNet-50:** ImageNet weights; frozen backbone then fine-tune **layer4** + custom head (512-D, dropout, batch norm).
- **ViT-Base-16:** 224 px, patch 16, 12 layers / 12 heads, 768-D, MLP 3072, 261-class head.
- **Ensemble:** average logits of multiple checkpoints.

## 7. Experimental results

Summarize domain-shift table, macro/weighted metrics, threatened-species per-class accuracy, confusion-matrix discussion (common co-occurring species).

## 8. Discussion

Address **domain adaptation** (fine-tuning, mixup, regional data collection), **conservation** (prioritize EN/VU/NT monitoring), **limitations** (class imbalance, night migrants under-sampled), **future work** (audio + image multimodal, citizen-science QA).

## 9. Conclusion

261-species consolidated checklist + reproducible PyTorch pipeline + transfer learning reduces the Pakistan–CUB domain gap when local imagery is included.

## 10. References

Sial (2024); Bashir et al. (2025); Saleem et al. (2024); Wah et al. (2011); Roberts (1991, 1992); Grimmett et al. (2008).

## 11. Appendices

- Appendix A: Full species list (`dataset/annotations/master_species_261.csv`).
- Appendix B: Field data form (date, site, GPS, weather, effort).
- Appendix C: Annotation guidelines (COCO boxes, attribute codes).
- Appendix D: `config.yaml` training hyper-parameters.

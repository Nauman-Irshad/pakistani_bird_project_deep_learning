# Dataset Creation Protocol (Output B)

## A. Data collection methods

- **Field surveys:** Line transects following Emlen (1971); point counts at fixed stations where transects were impractical.
- **Equipment:** 10×50 binoculars; DSLR with 300–600 mm telephoto lenses; **BirdNET** (acoustic ID) used as a screening aid, with all IDs confirmed visually or by expert review.
- **Survey schedule:** Weekly visits where possible; primary observation windows **sunrise–10:00** and **15:00–sunset** to cover peak activity for most passerines and raptors.
- **Pakpattan (Sial, 2024):** Ten survey sites along the Sutlej corridor and adjoining agriculture (see paper Table 1 for named villages / GPS clusters); centroid **30.35°N, 73.39°E** for regional reporting.
- **Islamabad (Bashir et al., 2025):** Five habitat strata: **urban/gardens**, **riverine/wetland (Rawal Lake margins)**, **scrub/grassland**, **pine/oak forest (Margalla Hills)**, **cliff/rocky outcrop** — GPS hubs **33.43°N, 73.04°E** (city centre) with site offsets per locality.
- **South Punjab (Saleem et al., 2024):** City-centroid GPS for **Multan, Bahawalpur, Bahawalnagar, Rahim Yar Khan, Dera Ghazi Khan, Rajanpur** as in molecular survey design; COI barcoding **GenBank OL468735–OL468807** for voucher specimens.

## B. Geographic coverage by ecological zone (target species richness)

| Zone | Example sites | Target richness |
|------|----------------|-----------------|
| Northern mountains | Margalla Hills, Murree | 80 |
| Indus plains | Pakpattan, Okara, Multan | 60 |
| Thar desert | Cholistan, Bahawalpur | 40 |
| Coastal wetlands | Karachi, Keti Bunder | 50 |
| Balochistan plateau | Quetta, Ziarat | 70 |

*Targets are planning figures for future systematic sampling; the current 261-species master list is literature-merged.*

## C. Annotation protocol

- **Species labels:** Verified by **two independent ornithologists**; disputed records flagged for third review.
- **Bounding boxes:** COCO format `[x_min, y_min, width, height]` in pixels, **normalized paths** in `bounding_boxes.json`.
- **Attributes:** Sex, age, pose, occlusion, lighting, background (controlled vocabulary).
- **Metadata:** GPS, date, time, habitat class, observer ID (`metadata.csv`).
- **Quality:** Inter-annotator agreement **> 0.90** on species ID; detection confidence **0.7–1.0** retained for training.

## D. Dataset splits

- **Stratified by species:** 70% train / 15% validation / 15% test.
- **Test set** is **held out** from all training and hyper-parameter tuning.

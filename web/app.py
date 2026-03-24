"""
Pakistani Bird Species — dashboard: stats, CUB-backed gallery, CSV exports, image prediction.
Run:  streamlit run web/app.py   (from pakistani_bird_project/)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

PROJECT = Path(__file__).resolve().parents[1]
CODE = PROJECT / "code"
DATA = PROJECT.parent / "data"
sys.path.insert(0, str(CODE))
from model_paths import find_resnet50_weights

MASTER_CSV = PROJECT / "dataset" / "annotations" / "master_species_261.csv"
SPECIES_LIST = PROJECT / "dataset" / "annotations" / "species_list.csv"
REF_CSV = PROJECT / "dataset" / "annotations" / "reference_pakistani_bird_dataset.csv"
MAPPING_JSON = PROJECT / "dataset" / "annotations" / "cub_to_pakistani_mapping.json"
IMAGES_ROOT = PROJECT / "dataset" / "images"
MODELS_DIR = PROJECT / "models"
RESULTS_DIR = PROJECT / "results"
CUB_DATA = DATA / "CUB_200_2011"


@st.cache_data
def load_master() -> pd.DataFrame:
    if MASTER_CSV.exists():
        return pd.read_csv(MASTER_CSV)
    return pd.DataFrame()


@st.cache_data
def load_reference_csv() -> pd.DataFrame | None:
    if REF_CSV.exists():
        return pd.read_csv(REF_CSV)
    alt = DATA / "pakistani_bird_dataset.csv"
    if alt.exists():
        return pd.read_csv(alt)
    return None


@st.cache_resource
def load_predictor():
    """ResNet50 261-way; uses checkpoint if present else ImageNet backbone + untrained head (demo)."""
    from models import ResNet50Bird

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet50Bird(num_classes=261, pretrained=True)
    ckpt = find_resnet50_weights(MODELS_DIR)
    mode = "demo (train train.py for real accuracy)"
    if ckpt is not None:
        try:
            state = torch.load(ckpt, map_location=device, weights_only=False)
        except TypeError:
            state = torch.load(ckpt, map_location=device)
        model.load_state_dict(state["model"])
        mode = f"trained checkpoint ({ckpt.name})"
    model.to(device)
    model.eval()
    tfm = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    return model, device, tfm, mode


def predict_image(pil_img: Image.Image, df: pd.DataFrame) -> list[tuple[str, float]]:
    model, device, tfm, _ = load_predictor()
    x = tfm(pil_img.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        prob = torch.softmax(logits, dim=1)[0].cpu()
    topk = torch.topk(prob, k=min(10, prob.numel()))
    out = []
    nums = df["#"].astype(int)
    for cls_idx, p in zip(topk.indices.tolist(), topk.values.tolist()):
        row = df[nums == cls_idx + 1]
        name = row["Common_Name_English"].iloc[0] if len(row) else f"class_{cls_idx}"
        sci = row["Scientific_Name"].iloc[0] if len(row) else ""
        label = f"{name} ({sci})" if sci else name
        out.append((label, float(p)))
    return out


def count_images() -> int:
    n = 0
    if not IMAGES_ROOT.exists():
        return 0
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        n += len(list(IMAGES_ROOT.rglob(ext)))
    return n


def gallery_paths(class_idx: int, limit: int = 12) -> list[Path]:
    folder = IMAGES_ROOT / f"{class_idx:03d}"
    if not folder.is_dir():
        return []
    paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        paths.extend(folder.glob(ext))
    return sorted(paths)[:limit]


st.set_page_config(
    page_title="Pakistani Birds — Dataset & Prediction",
    page_icon="🦅",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.sidebar.title("🦅 Pakistani Birds")
st.sidebar.markdown("**Project root:** `pakistani_bird_project/`")
st.sidebar.markdown("**Data hub:** `data/` (CUB + reference CSVs)")

page = st.sidebar.radio(
    "Navigate",
    [
        "Overview & charts",
        "261-species master table",
        "Reference data (data/)",
        "Image gallery (CUB → folders)",
        "Predict (upload image)",
        "Outputs & files",
    ],
)

df = load_master()
ref_df = load_reference_csv()

if page == "Overview & charts":
    st.title("Pakistani bird species — overview")
    if df.empty:
        st.error("Missing `dataset/annotations/master_species_261.csv`")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Species (rows)", len(df))
    c2.metric("Image files in dataset/", count_images())
    c3.metric("CUB metadata", "OK" if (CUB_DATA / "classes.txt").exists() else "missing")
    c4.metric("Trained model", "Found" if find_resnet50_weights(MODELS_DIR) else "Not yet")

    st.subheader("IUCN status")
    if "IUCN_Status" in df.columns:
        st.bar_chart(df["IUCN_Status"].value_counts())

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Habitat")
        st.bar_chart(df["Habitat"].value_counts())
    with col_b:
        st.subheader("Feeding habit")
        st.bar_chart(df["Feeding_Habit"].value_counts())

    st.subheader("Location (merged papers)")
    st.bar_chart(df["Location"].value_counts())

    st.caption(
        "CUB images are mapped into folders `000`–`260` for training volume (see mapping JSON). "
        "Run `python scripts/sync_cub_images.py` after placing CUB under `data/CUB_200_2011/images/`."
    )

elif page == "261-species master table":
    st.title("Master species list")
    st.dataframe(df, use_container_width=True, height=600)
    st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"), "master_species_261.csv", "text/csv")

elif page == "Reference data (data/)":
    st.title("External data folder `data/`")
    st.markdown(
        f"""
- **CUB-200-2011** (images): `{CUB_DATA / 'images'}`  
  Status: **{'present' if (CUB_DATA / 'images').is_dir() and any((CUB_DATA / 'images').iterdir()) else 'not installed — download CUB and extract here'}**
- **Reference checklist CSV** copy: `{REF_CSV}` (or source `{DATA / 'pakistani_bird_dataset.csv'}`)
        """
    )
    if ref_df is not None:
        st.subheader("Pakistani reference checklist (`pakistani_bird_dataset.csv`)")
        st.dataframe(ref_df, use_container_width=True, height=400)
        st.download_button(
            "Download reference CSV",
            ref_df.to_csv(index=False).encode("utf-8"),
            "pakistani_bird_dataset.csv",
            "text/csv",
        )
    else:
        st.info("Copy `data/pakistani_bird_dataset.csv` into `dataset/annotations/reference_pakistani_bird_dataset.csv` or keep it under `data/`.")

    if MAPPING_JSON.exists():
        with open(MAPPING_JSON, encoding="utf-8") as f:
            st.json(json.load(f))

elif page == "Image gallery (CUB → folders)":
    st.title("Class folders `dataset/images/000` … `260`")
    st.write(
        "Each folder corresponds to one row in `master_species_261.csv` (`#` − 1 = folder index). "
        "After `sync_cub_images.py`, images are copied from CUB using `pakistani_index % 200`."
    )
    idx = st.slider("Class index (0–260)", 0, 260, 0)
    if not df.empty:
        nums = df["#"].astype(int)
        row_df = df[nums == idx + 1]
        if len(row_df):
            row = row_df.iloc[0]
            st.markdown(
                f"**#{int(row['#'])}** — {row.get('Common_Name_English', '')} — *{row.get('Scientific_Name', '')}*"
            )
    paths = gallery_paths(idx)
    if not paths:
        st.warning(f"No images in `{IMAGES_ROOT / f'{idx:03d}'}`. Run sync script when CUB images are available.")
    else:
        cols = st.columns(4)
        for i, p in enumerate(paths[:12]):
            cols[i % 4].image(str(p), use_container_width=True, caption=p.name)

elif page == "Predict (upload image)":
    st.title("261-class prediction")
    _, _, _, mode = load_predictor()
    st.caption(f"Model mode: **{mode}**")
    if "demo" in mode.lower():
        st.warning(
            "Demo mode: no `checkpoints/resnet50/best.pth` (or legacy `resnet50_best.pth`) yet — predictions are **not** meaningful until you train. "
            "Run `python code/train.py --config code/config.yaml --model resnet50`."
        )

    up = st.file_uploader("Upload bird image", type=["jpg", "jpeg", "png", "webp"])
    if up and not df.empty:
        pil = Image.open(up)
        st.image(pil, width=400)
        try:
            top = predict_image(pil, df)
            st.subheader("Top predictions")
            for name, p in top:
                st.write(f"**{p*100:.2f}%** — {name}")
        except Exception as e:
            st.error(str(e))

elif page == "Outputs & files":
    st.title("Project outputs")
    st.markdown(
        """
| Output | Path |
|--------|------|
| Master CSV | `dataset/annotations/master_species_261.csv` |
| Splits | `dataset/splits/train.txt` … |
| Checkpoints | `models/checkpoints/resnet50/best.pth` (legacy: `models/resnet50_best.pth`) |
| TensorBoard | `results/training_curves/tensorboard` |
| Confusion PNG | `results/confusion_matrices/` (after `evaluate.py`) |
| Metrics CSV | `results/metrics/per_class_accuracy.csv` |
        """
    )
    p1 = RESULTS_DIR / "metrics" / "per_class_accuracy.csv"
    if p1.exists():
        st.subheader("Per-class accuracy (if evaluated)")
        st.dataframe(pd.read_csv(p1).head(50))
    cm = list((RESULTS_DIR / "confusion_matrices").glob("*.png")) if (RESULTS_DIR / "confusion_matrices").exists() else []
    if cm:
        st.subheader("Confusion matrix (sample)")
        st.image(str(cm[0]))

st.sidebar.markdown("---")
st.sidebar.markdown("### Quick commands")
st.sidebar.code("cd pakistani_bird_project\nstreamlit run web/app.py", language="bash")
st.sidebar.code("python scripts/sync_cub_images.py", language="bash")

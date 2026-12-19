"""A simple GUI for the project's three tasks. From the repo root:

    streamlit run app.py

Pick a CUB test image (or upload your own), pick a task, and see the result:
    Classification   top-k species + Grad-CAM (ConvNeXt, ResNet-18 or scratch CNN)
    Colorization     grayscale -> colour with the U-Net
    Captioning       a sentence describing the bird (needs checkpoints/caption_transformer.pt)
"""

import os
import random
import sys
from pathlib import Path

# The CUB test set is already in data/hf_cache: don't wait on the Hugging Face Hub.
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)                      # the dataset config's cache_dir is relative to the repo root
sys.path.insert(0, str(ROOT))
CKPT = ROOT / "checkpoints"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASSIFIERS = {"ConvNeXt-T": "convnext", "ResNet-18": "resnet18", "CNN from scratch": "scratch"}
CAPTIONER = CKPT / "caption_transformer.pt"


def first_existing(*names):
    paths = [CKPT / n for n in names]
    return next((p for p in paths if p.exists()), paths[0])


# The L1 U-Net is saved as colorization_unet.pt by training, or as the renamed _L1 copy.
COLORIZERS = {
    "L1": first_existing("colorization_unet.pt", "colorization_unet_L1.pt"),
    "L1 + GAN": CKPT / "colorization_unet_gan.pt",
}


# ---------------------------------------------------------------- cached loaders

@st.cache_resource(show_spinner="Loading the CUB test set...")
def load_test_set():
    from src.data.cub_data import get_datasets
    test = get_datasets()["test"]
    labels = test.with_format(None)["label"]
    names = [n.replace("_", " ") for n in test.features["label"].names]
    return test, labels, names


@st.cache_resource(show_spinner="Loading classifier...")
def load_classifier(model):
    from src.cli import default_weights, load_classifier
    return load_classifier(model, default_weights(model), DEVICE)


@st.cache_resource(show_spinner="Loading colorizer...")
def load_colorizer(path):
    from src.inference.colorize import load_colorizer
    return load_colorizer(path, DEVICE)


@st.cache_resource(show_spinner="Loading captioner...")
def load_captioner():
    from src.inference.caption import load_captioner
    return load_captioner(CAPTIONER, None, DEVICE)


# ---------------------------------------------------------------- tasks

def classify(image, model, top_k, true_label=None, class_names=None):
    from src.visualization.gradcam import GradCAM, denormalize

    clf = load_classifier(model)
    guesses = clf.predict(image, top_k=top_k)
    cam = GradCAM(clf.model, clf.gradcam_layer)
    try:
        x = clf.preprocess(image)
        heatmap, _ = cam(x.unsqueeze(0).to(clf.device))
    finally:
        cam.remove()

    left, right = st.columns(2)
    best = guesses[0]
    left.metric("Prediction", best["species"].replace("_", " "), f"{best['confidence']:.1%} confident")
    if true_label is not None:
        hit = best["label"] == true_label
        msg = f"True species: **{class_names[true_label]}**"
        (left.success if hit else left.error)(("✅ Correct. " if hit else "❌ Wrong. ") + msg)
    chart = pd.DataFrame(guesses)
    chart["species"] = chart["species"].str.replace("_", " ")
    left.bar_chart(chart.set_index("species")["confidence"], horizontal=True)

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(denormalize(x))
    ax.imshow(heatmap, cmap="jet", alpha=0.45)
    ax.set_title("Grad-CAM: where the model looked")
    ax.axis("off")
    right.pyplot(fig)
    plt.close(fig)


def colorize(image, weights):
    from src.inference.colorize import colorize as run

    model, size = load_colorizer(weights)
    for col, img, title in zip(st.columns(3), run(model, image, size),
                               ("Grayscale input", "Colorized", "Original")):
        col.image(img.clip(0, 1), caption=title, width="stretch")


def caption(image, beam, reference=None):
    from src.inference.caption import caption_images

    captioner, vocab, size = load_captioner()
    st.success(f"**{caption_images(captioner, vocab, [image], size, beam)[0]}**")
    if reference:
        with st.expander("Human reference captions"):
            st.markdown("\n".join(f"- {line.strip()}" for line in reference.splitlines() if line.strip()))


# ---------------------------------------------------------------- page

st.set_page_config(page_title="CUB-Bird-Vision", page_icon="🐦", layout="wide")
st.title("🐦 CUB-Bird-Vision")
st.caption(f"Running on {DEVICE.upper()}")

with st.sidebar:
    task = st.radio("Task", ["Classification", "Colorization", "Captioning"])
    if task == "Classification":
        model = CLASSIFIERS[st.selectbox("Model", list(CLASSIFIERS))]
        top_k = st.slider("Top-k", 1, 10, 5)
        from src.cli import default_weights
        needed = [default_weights(model)]
    elif task == "Colorization":
        weights = COLORIZERS[st.radio("Weights", list(COLORIZERS))]
        needed = [weights]
    else:
        beam = st.slider("Beam size (1 = greedy)", 1, 8, 3)
        needed = [CAPTIONER, CKPT / "convnext_tiny_448.pt"]

    st.divider()
    source = st.radio("Image source", ["Test set", "Upload"], horizontal=True)

image = true_label = reference = None
class_names = None

if source == "Test set":
    test, labels, class_names = load_test_set()
    with st.sidebar:
        species = st.selectbox("Species", ["All species"] + class_names,
                               on_change=lambda: st.session_state.update(pos=0))
        pool = (list(range(len(test))) if species == "All species"
                else [i for i, y in enumerate(labels) if y == class_names.index(species)])
        st.session_state.setdefault("pos", 0)
        st.session_state.pos = min(st.session_state.pos, len(pool) - 1)
        st.button("🎲 Random image", width="stretch",
                  on_click=lambda: st.session_state.update(pos=random.randrange(len(pool))))
        pos = st.number_input(f"Image (0 - {len(pool) - 1})", 0, len(pool) - 1, key="pos")
    idx = pool[pos]
    row = test[idx]
    image = row["image"].convert("RGB")
    true_label, reference = row["label"], row.get("description")
    st.subheader(f"Test image #{idx}: {class_names[true_label]}")
else:
    upload = st.file_uploader("Bird image", type=["jpg", "jpeg", "png"])
    if upload:
        image = Image.open(upload).convert("RGB")

missing = [p for p in needed if not p.exists()]

if missing:
    st.error("Missing trained weights: " + ", ".join(f"`{p.relative_to(ROOT)}`" for p in missing)
             + ". Download them from the team's Google Drive into `checkpoints/`.")
elif image is not None:
    st.image(image, width=300)
    try:
        if task == "Classification":
            classify(image, model, top_k, true_label, class_names)
        elif task == "Colorization":
            colorize(image, weights)
        else:
            caption(image, beam, reference)
    except Exception as e:  # noqa: BLE001 - show the error in the page
        st.exception(e)

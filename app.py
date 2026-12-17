"""A simple GUI for the project's three tasks. From the repo root:

    streamlit run app.py

Upload a bird image, pick a task, and see the result:
    Classification   top-k species + Grad-CAM (ConvNeXt, ResNet-18 or scratch CNN)
    Colorization     grayscale -> colour with the U-Net
    Captioning       a sentence describing the bird
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
CKPT = ROOT / "checkpoints"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASSIFIERS = {"ConvNeXt-T": "convnext", "ResNet-18": "resnet18", "CNN from scratch": "scratch"}
COLORIZERS = {"L1": "colorization_unet.pt", "L1 + GAN": "colorization_unet_gan.pt"}
CAPTIONER = "caption_transformer.pt"


@st.cache_resource(show_spinner="Loading classifier...")
def load_classifier(model):
    from src.cli import default_weights, load_classifier
    return load_classifier(model, default_weights(model), DEVICE)


@st.cache_resource(show_spinner="Loading colorizer...")
def load_colorizer(name):
    from src.inference.colorize import load_colorizer
    return load_colorizer(CKPT / name, DEVICE)


@st.cache_resource(show_spinner="Loading captioner...")
def load_captioner():
    from src.inference.caption import load_captioner
    return load_captioner(CKPT / CAPTIONER, None, DEVICE)


def classify(image, model, top_k):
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
    left.bar_chart(pd.DataFrame(guesses).set_index("species")["confidence"], horizontal=True)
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


def caption(image, beam):
    from src.inference.caption import caption_images

    captioner, vocab, size = load_captioner()
    st.success(f"**{caption_images(captioner, vocab, [image], size, beam)[0]}**")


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
        needed = [CKPT / weights]
    else:
        beam = st.slider("Beam size (1 = greedy)", 1, 8, 3)
        needed = [CKPT / CAPTIONER, CKPT / "convnext_tiny_448.pt"]

upload = st.file_uploader("Bird image", type=["jpg", "jpeg", "png"])
missing = [p for p in needed if not p.exists()]

if missing:
    st.error("Missing trained weights: " + ", ".join(f"`{p.relative_to(ROOT)}`" for p in missing)
             + ". Download them from the team's Google Drive into `checkpoints/`.")
elif upload:
    image = Image.open(upload).convert("RGB")
    st.image(image, width=300)
    try:
        if task == "Classification":
            classify(image, model, top_k)
        elif task == "Colorization":
            colorize(image, weights)
        else:
            caption(image, beam)
    except Exception as e:  # noqa: BLE001 - show the error in the page
        st.exception(e)

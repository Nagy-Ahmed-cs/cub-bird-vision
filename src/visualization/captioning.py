"""Figure: images with their generated caption and one human reference."""

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_caption_grid(images, generated, references, path, cols=3):
    """images: PIL images; generated: strings; references: one string per image (or None)."""
    rows = -(-len(images) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4.6 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, image, gen, ref in zip(axes.flat, images, generated, references):
        ax.imshow(image.convert("RGB"))
        text = "\n".join(textwrap.wrap(f"model: {gen}", 42))
        if ref:
            text += "\n" + "\n".join(textwrap.wrap(f"human: {ref}", 42))
        ax.set_title(text, fontsize=8, loc="left")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path

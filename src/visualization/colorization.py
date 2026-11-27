"""Figure: one row per image, one column per version (e.g. gray | colorized | truth)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_colorization_grid(rows, path, titles=("Grayscale input", "Colorized", "Ground truth")):
    """rows: list of tuples of RGB numpy images, one image per title."""
    cols = len(titles)
    fig, axes = plt.subplots(len(rows), cols, figsize=(3 * cols, 3 * len(rows)), squeeze=False)
    for r, images in enumerate(rows):
        for c, image in enumerate(images):
            axes[r, c].imshow(image.clip(0, 1))
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(titles[c])
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path

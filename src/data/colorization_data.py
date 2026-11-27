"""Grayscale -> colour pairs for Task 2.1 (colorization).

Every CUB image becomes one training pair in Lab colour space:

    L   1 x H x W   lightness (= the grayscale image), scaled to [0, 1]   -> model input
    ab  2 x H x W   the two colour channels, scaled to about [-1, 1]     -> target

The 8 CUB images that are already grayscale are skipped: they have no colour
to learn from.

    from src.data.colorization_data import get_colorization_datasets
    data = get_colorization_datasets(img_size=256)
    L, ab = data["train"][0]
"""

from pathlib import Path

import numpy as np
import torch
from skimage.color import lab2rgb, rgb2lab
from torch.utils.data import Dataset
from torchvision import transforms as T

from src.data.cub_data import get_datasets, load_config

REPO_ROOT = Path(__file__).resolve().parents[2]

L_SCALE = 100.0    # L is in [0, 100]
AB_SCALE = 110.0   # a and b stay within about [-110, 110] for real photos


# ---------------------------------------------------------------- Lab conversion

def rgb_to_lab(image):
    """PIL RGB image -> (L, ab) tensors, scaled for the model."""
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    lab = rgb2lab(rgb).astype(np.float32)          # H x W x 3
    lab = torch.from_numpy(lab).permute(2, 0, 1)   # 3 x H x W
    return lab[:1] / L_SCALE, lab[1:] / AB_SCALE


def lab_to_rgb(L, ab):
    """(L, ab) tensors of one image, in model scale -> RGB numpy image in [0, 1]."""
    L, ab = L.detach().float().cpu(), ab.detach().float().cpu()
    lab = torch.cat([L * L_SCALE, ab * AB_SCALE], dim=0)
    lab = lab.permute(1, 2, 0).numpy()
    return lab2rgb(lab)


# ---------------------------------------------------------------- transforms

def train_transform(img_size):
    # Geometric changes only. ColorJitter would change the target colours.
    return T.Compose([
        T.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
        T.RandomHorizontalFlip(),
    ])


def eval_transform(img_size):
    return T.Compose([
        T.Resize(img_size),
        T.CenterCrop(img_size),
    ])


# ---------------------------------------------------------------- dataset

class ColorizationDataset(Dataset):
    """Wraps a CUB split and returns (L, ab) pairs."""

    def __init__(self, cub_split, transform, skip_ids=()):
        self.cub = cub_split
        self.transform = transform
        skip_ids = set(skip_ids)
        # Only the "id" column is read here, so no image is decoded.
        self.rows = [row for row, image_id in enumerate(cub_split["id"])
                     if image_id not in skip_ids]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image = self.cub[self.rows[index]]["image"].convert("RGB")
        image = self.transform(image)
        return rgb_to_lab(image)


def get_colorization_datasets(img_size=256):
    """{"train", "val", "test"} colorization datasets (same splits as classification)."""
    cfg = load_config()
    cfg["dataset"]["cache_dir"] = str(REPO_ROOT / cfg["dataset"]["cache_dir"])
    cub = get_datasets(dedup="train", fix_grayscale=False, cfg=cfg)
    gray_ids = cfg["grayscale"]

    return {
        "train": ColorizationDataset(cub["train"], train_transform(img_size), gray_ids["train"]),
        "val":   ColorizationDataset(cub["val"],   eval_transform(img_size),  gray_ids["train"]),
        "test":  ColorizationDataset(cub["test"],  eval_transform(img_size),  gray_ids["test"]),
    }

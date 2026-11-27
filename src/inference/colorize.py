"""Colorize images with a trained U-Net.

    from src.inference.colorize import load_colorizer, colorize
    model, img_size = load_colorizer("checkpoints/colorization_unet.pt")
    gray, colorized, original = colorize(model, "bird.jpg", img_size)
"""

import torch
from PIL import Image

from src.data.colorization_data import eval_transform, lab_to_rgb, rgb_to_lab
from src.models.colorization_unet import ColorizationUNet


def load_colorizer(weights, device="cpu"):
    """A trained ColorizationUNet in eval mode, and the image size it was trained at."""
    checkpoint = torch.load(weights, map_location=device, weights_only=True)
    model = ColorizationUNet()   # random encoder: the checkpoint has all the weights
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), checkpoint.get("img_size", 256)


@torch.no_grad()
def colorize(model, image, img_size=256):
    """A path or PIL image -> (grayscale input, colorized, original) RGB numpy images.

    Works on colour photos (converted to gray first) and on gray photos.
    """
    device = next(model.parameters()).device
    image = image if isinstance(image, Image.Image) else Image.open(image)
    image = eval_transform(img_size)(image.convert("RGB"))

    L, ab = rgb_to_lab(image)
    pred_ab = model(L.unsqueeze(0).to(device))[0]

    gray = lab_to_rgb(L, torch.zeros_like(ab))   # L with no colour
    return gray, lab_to_rgb(L, pred_ab), lab_to_rgb(L, ab)

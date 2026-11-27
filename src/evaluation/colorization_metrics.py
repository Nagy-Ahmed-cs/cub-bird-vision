"""Colorization metrics, computed on the final RGB images (values in [0, 1]).

    PSNR  peak signal-to-noise ratio in dB, higher is better. 10 * log10(1 / MSE).
    MAE   mean absolute error per pixel and channel, on the 0-255 scale; lower is better.
    L1    the training loss: mean |predicted ab - true ab| in model scale.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

from src.data.colorization_data import lab_to_rgb


def psnr(pred_rgb, true_rgb):
    mse = np.mean((pred_rgb - true_rgb) ** 2)
    return 10 * math.log10(1.0 / max(mse, 1e-10))


def mae(pred_rgb, true_rgb):
    return np.mean(np.abs(pred_rgb - true_rgb)) * 255


@torch.no_grad()
def evaluate_colorization(model, loader, device):
    """Average L1, PSNR and MAE over a loader of (L, ab) batches."""
    model.eval()
    totals = {"l1": 0.0, "psnr": 0.0, "mae": 0.0}
    count = 0

    for L, ab in loader:
        L, ab = L.to(device), ab.to(device)
        pred_ab = model(L).float()

        for i in range(L.shape[0]):
            pred_rgb = lab_to_rgb(L[i], pred_ab[i])
            true_rgb = lab_to_rgb(L[i], ab[i])
            totals["l1"] += F.l1_loss(pred_ab[i], ab[i]).item()
            totals["psnr"] += psnr(pred_rgb, true_rgb)
            totals["mae"] += mae(pred_rgb, true_rgb)
            count += 1

    return {name: total / count for name, total in totals.items()}

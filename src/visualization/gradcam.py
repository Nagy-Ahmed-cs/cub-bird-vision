"""Grad-CAM: which image regions drove a prediction.

    cam = GradCAM(clf.model, clf.gradcam_layer)
    heatmap, label = cam(x)     # x: (1, 3, H, W); heatmap: (H, W) in [0, 1]
"""

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from src.data.transforms import MEAN, STD


class GradCAM:
    """Grad-CAM over the activations of `target_layer`."""

    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        self._handle = target_layer.register_forward_hook(self._save_activations)

    def remove(self):
        self._handle.remove()

    def _save_activations(self, module, inputs, output):
        self.activations = output
        output.register_hook(self._save_gradients)

    def _save_gradients(self, grad):
        self.gradients = grad

    def __call__(self, x, class_idx=None):
        """Heatmap for `class_idx` (default: the predicted class) and that class."""
        self.model.eval()
        x = x.detach().requires_grad_(True)   # works even if the layer is frozen
        with torch.enable_grad():
            logits = self.model(x)
            if class_idx is None:
                class_idx = logits.argmax(1).item()
            self.model.zero_grad(set_to_none=True)
            logits[0, class_idx].backward()

        # Channel weights = spatially averaged gradients.
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().float().cpu()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.numpy(), class_idx


def denormalize(x):
    """A normalized (3, H, W) tensor -> an (H, W, 3) image in [0, 1]."""
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    return (x.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def save_overlay(image, heatmap, path, title=None, alpha=0.45):
    """Save the image, and the heatmap over it, side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(image)
    axes[1].imshow(image)
    axes[1].imshow(heatmap, cmap="jet", alpha=alpha)
    for ax in axes:
        ax.axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)

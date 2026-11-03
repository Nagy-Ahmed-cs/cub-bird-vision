"""Training curves from the per-epoch CSV logs."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_history(csv_path, out_path=None):
    """Plot loss and accuracy per epoch; saves next to the CSV by default."""
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)
    # ResNet-18 logs (src/training/resnet18/train.py) use *_accuracy in %; ConvNeXt *_acc in 0-1.
    df = df.rename(columns={"train_accuracy": "train_acc", "val_accuracy": "val_acc"})
    for col in ("train_acc", "val_acc"):
        if col in df and df[col].max() > 1:
            df[col] = df[col] / 100

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))
    curves = (
        (ax_loss, "train_loss", "train"), (ax_loss, "val_loss", "val"),
        (ax_acc, "train_acc", "train"), (ax_acc, "val_acc", "val"),
        (ax_acc, "ema_val_acc", "val (EMA)"),
    )
    for ax, col, label in curves:
        if col in df:
            rows = df.dropna(subset=[col])   # epochs without validation are empty
            ax.plot(rows["epoch"], rows[col], marker=".", label=label)

    ax_loss.set(title="Loss", xlabel="epoch")
    ax_acc.set(title="Top-1 accuracy", xlabel="epoch")
    for ax in (ax_loss, ax_acc):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(csv_path.stem)
    fig.tight_layout()

    out_path = Path(out_path) if out_path else csv_path.with_suffix(".png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path

"""Colorization training curves for the final report (report/figures/colorization_curves.png).

    python -m src.visualization.colorization_curves

Reads the per-epoch CSV logs of the two Kaggle runs (L1 and L1 + GAN), the same
values that were logged to MLflow (notebooks/colorization_mlflow_kaggle.ipynb).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = REPO_ROOT / "outputs" / "colorization_curves"
OUT = REPO_ROOT / "report" / "figures" / "colorization_curves.png"
GRAYSCALE_TEST_PSNR = 22.61   # reference without colour (a = b = 0), test split

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"
RUNS = (("L1", "colorization_unet.csv", BLUE), ("L1 + GAN", "colorization_unet_gan.csv", ORANGE))


def main(out=OUT):
    logs = {name: (pd.read_csv(LOG_DIR / file), color) for name, file, color in RUNS}
    frozen = int(logs["L1"][0].encoder_frozen.sum())
    last = int(logs["L1"][0].epoch.max())

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    (ax_l1, ax_psnr), (ax_mae, ax_gan) = axes

    for name, (log, color) in logs.items():
        ax_l1.plot(log.epoch, log.val_l1, color=color, lw=2, label=f"{name}: val")
        ax_l1.plot(log.epoch, log.train_l1, color=color, lw=1.2, ls="--", alpha=0.8, label=f"{name}: train")
        ax_psnr.plot(log.epoch, log.val_psnr, color=color, lw=2, marker="o", ms=3.5, label=name)
        ax_mae.plot(log.epoch, log.val_mae, color=color, lw=2, marker="o", ms=3.5, label=name)

    best = logs["L1"][0].loc[logs["L1"][0].val_psnr.idxmax()]
    ax_psnr.plot(best.epoch, best.val_psnr, "o", ms=9, color=BLUE, mec="white", mew=2, zorder=3)
    ax_psnr.annotate(f"saved: epoch {int(best.epoch)} ({best.val_psnr:.2f} dB)", (best.epoch, best.val_psnr),
                     xytext=(10.5, 25.35), fontsize=8, color=INK,
                     arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkB=5))
    ax_psnr.axhline(GRAYSCALE_TEST_PSNR, color=INK2, ls=":", lw=1.2)
    ax_psnr.text(last + 0.3, GRAYSCALE_TEST_PSNR + 0.08, "grayscale reference (test) 22.61",
                 ha="right", fontsize=8, color=INK2)

    gan = logs["L1 + GAN"][0]
    ax_gan.plot(gan.epoch, gan.train_adv, color=ORANGE, lw=2, label="U-Net adversarial loss")
    ax_gan.plot(gan.epoch, gan.disc_loss, color=INK, lw=2, label="discriminator loss")
    ax_gan.axhline(0.693, color=INK2, ls=":", lw=1.2)
    ax_gan.text(1, 0.72, "ln 2 = 0.693: discriminator guessing", fontsize=8, color=INK2)

    titles = ["L1 loss on ab (val solid, train dashed)", "Val PSNR (dB)", "Val MAE (0-255)",
              "GAN run: adversarial vs. discriminator loss"]
    for ax, title in zip(axes.flat, titles):
        ax.axvspan(0.5, frozen + 0.5, color=INK2, alpha=0.08, lw=0)
        ax.set_title(title, color=INK)
        ax.set_xlabel("epoch")
        ax.set_xlim(0.5, last + 0.5)
        ax.set_xticks(range(2, last + 1, 2))
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.legend(fontsize=7.5, frameon=False)
    ax_l1.text(frozen / 2 + 0.5, ax_l1.get_ylim()[0] + 0.001, "encoder\nfrozen", ha="center", va="bottom",
               fontsize=7.5, color=INK2)
    ax_psnr.set_ylim(21.8, 25.6)
    ax_psnr.legend(fontsize=7.5, frameon=False, loc="lower right")
    ax_gan.set_ylim(0, 2.0)

    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print(f"saved {out}")


if __name__ == "__main__":
    main()

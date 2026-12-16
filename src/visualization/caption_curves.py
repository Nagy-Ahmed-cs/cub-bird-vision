"""Captioning training curves for the final report (report/figures/caption_training.png).

    python -m src.visualization.caption_curves

Run 2 (dropout 0.3 + flipped features, the reported model) is read from its
per-epoch CSV log. Run 1 (dropout 0.1, no flips) has no CSV: its values were
copied from the printed Kaggle log, which starts at epoch 3.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN2_CSV = REPO_ROOT / "outputs" / "transformer_512_csvs" / "caption_transformer.csv"
OUT = REPO_ROOT / "report" / "figures" / "caption_training.png"
BASELINE_BLEU4 = 57.90  # fixed caption on the validation set (Table tab:cap-human)

RUN1 = dict(epoch=list(range(3, 13)),
            train=[2.600, 2.525, 2.467, 2.412, 2.359, 2.306, 2.254, 2.200, 2.145, 2.092],
            val=[1.835, 1.796, 1.788, 1.777, 1.771, 1.780, 1.790, 1.814, 1.836, 1.873],
            bleu4=[57.07, 54.77, 58.01, 61.28, 52.43, 50.76, 51.39, 49.36, 49.49, 51.43],
            distinct=[39, 45, 43, 39, 49, 52, 57, 56, 57, 61])

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"


def load_run2(path=RUN2_CSV):
    df = pd.read_csv(path)
    return dict(epoch=df["epoch"].tolist(), train=df["train_loss"].tolist(),
                val=df["val_loss"].tolist(), bleu4=(df["val_bleu4"] * 100).tolist(),
                distinct=(df["val_distinct"] * 100).tolist())


def main(out=OUT):
    run2 = load_run2()
    runs = (("run 1: dropout 0.1, no flips", RUN1, BLUE),
            ("run 2: dropout 0.3 + flipped features", run2, ORANGE))
    last = max(run2["epoch"])

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))

    # ---- cross-entropy
    ax = axes[0]
    for i, (name, r, c) in enumerate(runs):
        ax.plot(r["epoch"], r["val"], color=c, lw=2)
        ax.plot(r["epoch"], r["train"], color=c, lw=1.2, ls="--", alpha=0.8)
        b = min(range(len(r["val"])), key=r["val"].__getitem__)
        best_epoch, best_val = r["epoch"][b], r["val"][b]
        ax.plot(best_epoch, best_val, "o", ms=8, color=c, mec="white", mew=2, zorder=3)
        ax.annotate(f"best: epoch {best_epoch} ({best_val:.3f})", (best_epoch, best_val),
                    xytext=(1.5, 1.65) if i == 0 else (last, 1.65), ha="left" if i == 0 else "right",
                    fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkB=5))
    ax.set_ylim(1.6, 2.7)
    ax.set_title("Cross-entropy (val solid, train dashed)", color=INK)

    # ---- BLEU-4
    ax = axes[1]
    for name, r, c in runs:
        ax.plot(r["epoch"], r["bleu4"], color=c, lw=2, marker="o", ms=4)
    ax.axhline(BASELINE_BLEU4, color=INK2, ls=":", lw=1.2)
    ax.text(last + 0.3, BASELINE_BLEU4 + 0.5, f"fixed-caption baseline {BASELINE_BLEU4:.1f}",
            ha="right", fontsize=8, color=INK2)
    ax.annotate("epoch 1: one template\nfor most birds", (1, run2["bleu4"][0]), xytext=(2.2, 66.5),
                fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_ylim(45, 70)
    ax.set_title("Val BLEU-4, greedy (%)", color=INK)

    # ---- distinct captions
    ax = axes[2]
    for name, r, c in runs:
        ax.plot(r["epoch"], r["distinct"], color=c, lw=2, marker="o", ms=4, label=name)
    ax.annotate(f"{run2['distinct'][0]:.0f}%", (1, run2["distinct"][0]), xytext=(1.6, 4),
                fontsize=8, color=INK)
    ax.set_ylim(0, 70)
    ax.set_title("Distinct val captions, greedy (%)", color=INK)
    ax.legend(fontsize=7, frameon=False, loc="lower right")

    for ax in axes:
        ax.axvspan(15.5, last + 0.5, color=INK2, alpha=0.07, lw=0)  # after run 2's best epoch
        ax.set_xlabel("epoch")
        ax.set_xlim(0.5, last + 0.5)
        ax.set_xticks(range(2, last + 1, 2))
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].text(last, 2.65, "early-stopping\npatience", ha="right", va="top", fontsize=7, color=INK2)

    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print(f"saved {out}")


if __name__ == "__main__":
    main()

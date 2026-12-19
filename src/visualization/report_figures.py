"""Figures for the Milestone 1 report (report/figures/). Run from the repo root:

    python -m src.visualization.report_figures            # every figure
    python -m src.visualization.report_figures --only eda aug

Groups:
    eda       class distribution, image statistics, captions, samples, data issues
    aug       augmentation examples (the real train transforms) and CutMix/MixUp
    schedule  learning-rate schedules of the scratch CNN and ConvNeXt
    results   training curves, test metrics, per-class and calibration, published
              results, ResNet-18 run, scratch tuning, Grad-CAM; read from outputs/comparison/ and
              outputs/experiments/

`eda` and `aug` need the dataset (downloaded to data/hf_cache on first use);
`results` only needs the exported comparison files.
"""

import argparse
import io
import json
import math
import re
import textwrap
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPARISON = REPO_ROOT / "outputs" / "comparison"
EXPERIMENTS = REPO_ROOT / "outputs" / "experiments"

# Validated categorical slots 1-3 (blue, orange, aqua): one fixed colour per model.
COLOR = {"scratch": "#2a78d6", "convnext": "#eb6834", "resnet18": "#1baf7a"}
LABEL = {"scratch": "Scratch CNN", "convnext": "ConvNeXt-T (transfer)",
         "resnet18": "ResNet-18 (transfer)"}
MODELS = ("scratch", "resnet18", "convnext")  # plotting order: weakest to strongest
INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
OUTLINE = "#104281"

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "font.size": 9,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK_2,
    "axes.titlesize": 10,
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "legend.frameon": False,
    "lines.linewidth": 2,
})


def save(fig, out_dir, name):
    path = Path(out_dir) / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {path.relative_to(REPO_ROOT)}")


def legend_above(ax, ncols=2, **kw):
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=ncols, fontsize=8, **kw)


# ============================================================
# EDA
# ============================================================

STOPWORDS = set(
    "a an and the this that these those is are was be has have had with its it of on in to "
    "at as by for from bird birds very some which while also or but than there their".split()
)


def split_captions(description):
    return [c.strip() for c in description.splitlines() if c.strip()]


def clean_caption(caption):
    caption = caption.lower()
    caption = re.sub(r"[^a-z0-9\s]", " ", caption)
    return re.sub(r"\s+", " ", caption).strip()


def load_rows():
    """Raw train/test rows with undecoded image bytes (fast to scan)."""
    from datasets import Image as HFImage

    from src.data.cub_data import load_raw

    train, test = load_raw()
    names = train.features["label"].names
    train = train.cast_column("image", HFImage(decode=False))
    test = test.cast_column("image", HFImage(decode=False))
    return train, test, names


def open_image(record):
    from PIL import Image

    return Image.open(io.BytesIO(record["bytes"]))


def fig_class_distribution(train, test, names, out_dir):
    tr = np.bincount(train["label"], minlength=len(names))
    te = np.bincount(test["label"], minlength=len(names))
    order = np.argsort(te, kind="stable")
    x = np.arange(len(names))

    # One panel per split, same y-scale, each sorted by its own counts.
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.6), sharey=True)
    for ax, counts, split, color in ((axes[0], tr, "Train", COLOR["scratch"]),
                                     (axes[1], te, "Test", COLOR["convnext"])):
        ax.bar(x, np.sort(counts, kind="stable"), width=0.8, color=color)
        ax.set_title(f"{split} split: {counts.sum():,} images, {counts.min()}–{counts.max()} per species",
                     loc="left")
        ax.set_xlim(-1, len(names))
        ax.set_ylim(0, 34)
        ax.set_xticks([])
        ax.set_ylabel("Images per species")
    axes[1].set_xlabel("200 species, sorted by number of images (fewest on the left)")
    fig.tight_layout(h_pad=1.5)
    save(fig, out_dir, "eda_class_distribution")
    return {"train_min": int(tr.min()), "train_max": int(tr.max()), "test_min": int(te.min()),
            "test_max": int(te.max()), "test_below_25": int((te < 25).sum()),
            "fewest_test": [(names[i], int(te[i])) for i in order[:5]]}


def fig_image_stats(train, test, out_dir):
    widths, heights, brightness, modes = [], [], [], Counter()
    for split in (train, test):
        for record in split["image"]:
            image = open_image(record)
            widths.append(image.width)
            heights.append(image.height)
            modes[image.mode] += 1
            gray = np.asarray(image.convert("L").reduce(4), dtype=np.float32)
            brightness.append(gray.mean())
    widths, heights, brightness = map(np.array, (widths, heights, brightness))
    aspect = widths / heights

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5))
    ax = axes[0]
    ax.scatter(widths, heights, s=3, alpha=0.15, color=COLOR["scratch"], linewidths=0)
    ax.set_xlabel("Width (px)")
    ax.set_ylabel("Height (px)")
    ax.set_title("Image size", loc="left")
    ax.grid(axis="both")

    ax = axes[1]
    ax.hist(aspect, bins=40, color=COLOR["scratch"], edgecolor="white", linewidth=0.5)
    ax.axvline(1, color=INK, linewidth=1, linestyle="--")
    ax.set_xlabel("Aspect ratio (width / height)")
    ax.set_ylabel("Images")
    ax.set_title("Aspect ratio", loc="left")

    ax = axes[2]
    ax.hist(brightness, bins=40, color=COLOR["scratch"], edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Mean gray level (0-255)")
    ax.set_title("Brightness", loc="left")
    fig.tight_layout()
    save(fig, out_dir, "eda_image_stats")
    return {
        "width_median": float(np.median(widths)), "height_median": float(np.median(heights)),
        "max_side": int(max(widths.max(), heights.max())), "min_side": int(min(widths.min(), heights.min())),
        "landscape_share": float((aspect > 1).mean()), "modes": dict(modes),
        "brightness_mean": float(brightness.mean()),
    }


def fig_captions(train, out_dir):
    captions = [c for d in train["description"] for c in split_captions(d)]
    raw_words = Counter(w for c in captions for w in c.lower().split())
    cleaned = [clean_caption(c) for c in captions]
    words = Counter(w for c in cleaned for w in c.split())
    lengths = np.array([len(c.split()) for c in cleaned])
    content = [(w, n) for w, n in words.most_common(200) if w not in STOPWORDS][:15]
    non_ascii = sum(any(ord(ch) > 127 for ch in c) for c in captions)

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8), gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axes[0]
    ax.hist(lengths, bins=np.arange(0, 51, 2), color=COLOR["scratch"], edgecolor="white", linewidth=0.5)
    p95 = np.percentile(lengths, 95)
    ax.axvline(p95, color=INK, linewidth=1, linestyle="--")
    ax.text(p95 + 1, ax.get_ylim()[1] * 0.9, f"95% of captions\n<= {p95:.0f} words", fontsize=7, color=INK_2)
    ax.set_xlabel("Words per caption (cleaned)")
    ax.set_ylabel("Captions")
    ax.set_title("Caption length", loc="left")

    ax = axes[1]
    labels, counts = zip(*content)
    y = np.arange(len(labels))[::-1]
    ax.barh(y, counts, color=COLOR["scratch"], height=0.7)
    ax.set_yticks(y, labels)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Occurrences in train captions")
    ax.set_title("Most frequent content words", loc="left")
    fig.tight_layout()
    save(fig, out_dir, "eda_captions")
    return {
        "captions": len(captions), "duplicate_captions": len(captions) - len(set(captions)),
        "vocab_raw": len(raw_words), "vocab_clean": len(words),
        "singletons_clean": sum(1 for n in words.values() if n == 1),
        "len_mean": float(lengths.mean()), "len_p95": float(p95), "len_max": int(lengths.max()),
        "non_ascii_captions": non_ascii,
        "top_words": [w for w, _ in content],
    }


def fig_samples(train, names, out_dir, n=8, seed=7):
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(train), size=n, replace=False)
    fig, axes = plt.subplots(2, n // 2, figsize=(7.4, 4.0))
    for ax, i in zip(axes.flat, picks):
        row = train[int(i)]
        image = open_image(row["image"]).convert("RGB")
        caption = split_captions(row["description"])[0]
        ax.imshow(image)
        ax.set_title(names[row["label"]], fontsize=8, color=INK)
        ax.set_xlabel("\n".join(textwrap.wrap(f'"{caption}"', 30)[:3]), fontsize=6.5, color=INK_2)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.tight_layout()
    save(fig, out_dir, "eda_samples")


def fig_data_issues(train, test, names, out_dir):
    from src.data.cub_data import load_config

    cfg = load_config()
    splits = {"train": train, "test": test}
    pairs = cfg["duplicates"]
    train_test = next(p for p in pairs if {p[0][0], p[1][0]} == {"train", "test"})
    train_train = next(p for p in pairs if p[0][0] == p[1][0] == "train")
    gray = [("train", cfg["grayscale"]["train"][0]), ("test", cfg["grayscale"]["test"][0])]

    panels = [(*train_test[0], "duplicate"), (*train_test[1], "duplicate"),
              (*train_train[0], "duplicate"), (*train_train[1], "duplicate"),
              (*gray[0], "grayscale"), (*gray[1], "grayscale")]
    fig, axes = plt.subplots(1, 6, figsize=(7.4, 1.9))
    for ax, (split, idx, kind) in zip(axes, panels):
        row = splits[split][idx]
        image = open_image(row["image"])
        mode = image.mode
        ax.imshow(image.convert("RGB"))
        ax.set_title(f"{split} #{idx}", fontsize=7.5, color=INK)
        detail = f"mode {mode}" if kind == "grayscale" else names[row["label"]]
        ax.set_xlabel("\n".join(textwrap.wrap(detail, 18)), fontsize=6.5, color=INK_2)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    for x, text in ((0.17, "train <-> test duplicate"), (0.5, "train <-> train duplicate"),
                    (0.83, "single-channel images")):
        fig.text(x, 1.0, text, ha="center", fontsize=8.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out_dir, "eda_data_issues")


# ============================================================
# AUGMENTATION
# ============================================================

def labeled_draw(image, size, crop_scale, photometric, erase, erase_scale):
    """One draw of a model's train transform, done step by step so the
    sampled parameters can be printed. Same steps and ranges as
    src/data/transforms.py. Returns the normalized tensor and a label."""
    import torch
    from torchvision import transforms as T
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as TF
    from torchvision.transforms.autoaugment import _apply_op

    full_area = image.width * image.height
    top, left, h, w = T.RandomResizedCrop.get_params(image, scale=crop_scale, ratio=(3 / 4, 4 / 3))
    image = TF.resized_crop(image, top, left, h, w, [size, size])
    lines = [f"crop {h * w / full_area:.0%}"]

    if torch.rand(1).item() < 0.5:
        image = TF.hflip(image)
        lines[0] += ", flip"

    if photometric == "trivialaugment":
        ta = T.TrivialAugmentWide()
        space = ta._augmentation_space(ta.num_magnitude_bins)
        op = list(space)[int(torch.randint(len(space), (1,)))]
        magnitudes, signed = space[op]
        magnitude = (float(magnitudes[int(torch.randint(len(magnitudes), (1,)))])
                     if magnitudes.ndim > 0 else 0.0)
        if signed and torch.randint(2, (1,)):
            magnitude = -magnitude
        image = _apply_op(image, op, magnitude, interpolation=InterpolationMode.NEAREST, fill=None)
        if op == "Identity" or magnitudes.ndim == 0:
            lines.append(op)
        elif op == "Solarize":
            lines.append(f"Solarize {magnitude:.0f}")
        else:
            lines.append(f"{op} {magnitude:+.2g}")
    elif photometric == "colorjitter":
        order, b, c, s, hue = T.ColorJitter.get_params((0.8, 1.2), (0.8, 1.2), (0.8, 1.2), (-0.05, 0.05))
        adjust = {0: (TF.adjust_brightness, b), 1: (TF.adjust_contrast, c),
                  2: (TF.adjust_saturation, s), 3: (TF.adjust_hue, hue)}
        for i in order.tolist():
            fn, value = adjust[i]
            image = fn(image, value)
        lines.append(f"B {b:.2f}  C {c:.2f}")
        lines.append(f"S {s:.2f}  H {hue:+.2f}")

    x = TF.normalize(TF.to_tensor(image), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    if erase:
        i, j, eh, ew, v = T.RandomErasing.get_params(x, scale=erase_scale, ratio=(0.3, 3.3), value=[0])
        x = TF.erase(x, i, j, eh, ew, v)
        lines.append(f"erase {eh * ew / (size * size):.0%}")
    return x, "\n".join(lines)


def fig_augmentation(train, names, out_dir, index=1200, draws=4, seed=3):
    import torch

    from src.data.transforms import scratch_eval_transforms
    from src.visualization.gradcam import denormalize

    torch.manual_seed(seed)
    image = open_image(train[index]["image"]).convert("RGB")
    other = open_image(train[index + 2500]["image"]).convert("RGB")
    # (title, size, crop scale, photometric op, RandomErasing scale). The last
    # draw of each row forces RandomErasing, which fires on only 10% / 15% of images.
    # ResNet-18's improved config uses the scratch transforms (augmentation: "scratch").
    rows = [
        ("Scratch CNN\n(224 px)", 224, (0.35, 1.0), "trivialaugment", (0.02, 0.33)),
        ("ResNet-18\n(224 px)", 224, (0.35, 1.0), "trivialaugment", (0.02, 0.33)),
        ("ConvNeXt\n(448 px)", 448, (0.6, 1.0), "colorjitter", (0.02, 0.15)),
    ]
    base = scratch_eval_transforms(224)

    fig, axes = plt.subplots(len(rows), draws + 3, figsize=(7.4, 4.0))
    for r, (title, size, scale, photometric, erase_scale) in enumerate(rows):
        axes[r, 0].imshow(denormalize(base(image)))
        axes[r, 0].set_xlabel("eval view", fontsize=6, color=INK_2)
        axes[r, 0].set_ylabel(title, fontsize=8, color=INK)
        for c in range(draws):
            x, label = labeled_draw(image, size, scale, photometric, c == draws - 1, erase_scale)
            axes[r, c + 1].imshow(denormalize(x))
            axes[r, c + 1].set_xlabel(label, fontsize=6, color=INK_2)

    # CutMix and MixUp as done batch-wise in scratch_train.mix_batch (lambda fixed
    # here). Only the scratch CNN mixes batches.
    a, b = base(image), base(other)
    lam = 0.6
    mixup = lam * a + (1 - lam) * b
    cut = a.clone()
    h = w = int(224 * math.sqrt(1 - lam))
    top, left = 40, 70
    cut[:, top:top + h, left:left + w] = b[:, top:top + h, left:left + w]
    axes[0, -2].imshow(denormalize(cut))
    axes[0, -2].set_xlabel(f"CutMix\n{1 - lam:.0%} box", fontsize=6, color=INK_2)
    axes[0, -1].imshow(denormalize(mixup))
    axes[0, -1].set_xlabel(f"MixUp\n{lam:.0%} / {1 - lam:.0%}", fontsize=6, color=INK_2)
    for r in range(1, len(rows)):
        axes[r, -2].set_axis_off()
        axes[r, -1].set_axis_off()
        axes[r, -2].text(1.0, 0.5, "no CutMix / MixUp", ha="center", va="center", fontsize=7,
                         color=MUTED, transform=axes[r, -2].transAxes, clip_on=False)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.subplots_adjust(left=0.06, right=0.995, top=0.99, bottom=0.08, wspace=0.06, hspace=0.42)
    save(fig, out_dir, "aug_examples")
    return {"species": names[train[index]["label"]], "other": names[train[index + 2500]["label"]]}


# ============================================================
# LEARNING-RATE SCHEDULES
# ============================================================

def warmup_cosine(step, warmup_steps, total_steps):
    """Same factor as lr_factor() in scratch_train.py and convnext_train.py."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def fig_schedules(out_dir, n_train=4977):
    from src.training.convnext import convnext_train as c
    from src.training.scratch import scratch_train as s

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6))

    steps = n_train // s.BATCH_SIZE
    total, warm = s.EPOCHS * steps, s.WARMUP_EPOCHS * steps
    peak = s.PEAK_LR_AT_64 * s.BATCH_SIZE / 64
    t = np.arange(total)
    lr = peak * np.array([warmup_cosine(i, warm, total) for i in t])
    ax = axes[0]
    ax.plot(t / steps, lr, color=COLOR["scratch"])
    ax.axvspan(0, s.WARMUP_EPOCHS, color=GRID, alpha=0.6, linewidth=0)
    ax.annotate(f"peak {peak:g} after a\n{s.WARMUP_EPOCHS}-epoch warmup", (s.WARMUP_EPOCHS, peak),
                xytext=(40, peak * 0.55), fontsize=7, color=INK_2,
                arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning rate")
    ax.set_title("Scratch CNN: SGD", loc="left")

    steps = n_train // c.BATCH_SIZE
    total, warm = c.EPOCHS * steps, c.WARMUP_EPOCHS * steps
    t = np.arange(total)
    factor = np.array([warmup_cosine(i, warm, total) for i in t])
    ax = axes[1]
    ax.plot(t / steps, c.HEAD_LR * factor, color=COLOR["convnext"], label=f"head (peak {c.HEAD_LR:g})")
    ax.plot(t / steps, c.BACKBONE_LR * factor, color=COLOR["convnext"], linestyle="--",
            label=f"backbone (peak {c.BACKBONE_LR:g})")
    ax.set_yscale("log")
    ax.set_ylim(1e-7, 1e-3)
    ax.set_xlabel("Epoch")
    ax.set_title("ConvNeXt: AdamW", loc="left")
    ax.legend(loc="lower center", fontsize=6.5)

    # ResNet-18 improved config. No drop_last, so the last partial batch is a step.
    cfg = json.loads((REPO_ROOT / "configs" / "fine_tune_all_plus.json").read_text())
    steps = math.ceil(n_train / cfg["batch_size"])
    total, warm = cfg["epochs"] * steps, cfg["warmup_epochs"] * steps
    t = np.arange(total)
    factor = np.array([warmup_cosine(i, warm, total) for i in t])
    ax = axes[2]
    ax.plot(t / steps, cfg["head_learning_rate"] * factor, color=COLOR["resnet18"],
            label=f"head (peak {cfg['head_learning_rate']:g})")
    ax.plot(t / steps, cfg["learning_rate"] * factor, color=COLOR["resnet18"], linestyle="--",
            label=f"backbone (peak {cfg['learning_rate']:g})")
    ax.set_yscale("log")
    ax.set_ylim(1e-7, 1e-2)
    ax.set_xlabel("Epoch")
    ax.set_title("ResNet-18: AdamW", loc="left")
    ax.legend(loc="lower center", fontsize=6.5)
    fig.tight_layout()
    save(fig, out_dir, "lr_schedules")


# ============================================================
# RESULTS
# ============================================================

def softmax(z):
    z = z.astype(np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def model_results(logits, labels, n_classes, n_bins=15):
    probs = softmax(logits)
    pred = probs.argmax(1)
    correct = pred == labels
    conf = probs.max(1)
    total = np.bincount(labels, minlength=n_classes)
    hits = np.bincount(labels[correct], minlength=n_classes)
    per_class = hits / np.maximum(total, 1)
    precision = hits / np.maximum(np.bincount(pred, minlength=n_classes), 1)
    f1 = np.where(precision + per_class > 0,
                  2 * precision * per_class / np.maximum(precision + per_class, 1e-12), 0)
    bins = np.clip(np.digitize(conf, np.linspace(0, 1, n_bins + 1)) - 1, 0, n_bins - 1)
    ece = sum(abs(correct[bins == b].mean() - conf[bins == b].mean()) * (bins == b).mean()
              for b in range(n_bins) if (bins == b).any())
    return {
        "pred": pred, "correct": correct, "conf": conf, "bins": bins, "n_bins": n_bins,
        "per_class": per_class, "top1": correct.mean(),
        "top5": (np.argsort(-probs, axis=1)[:, :5] == labels[:, None]).any(1).mean(),
        "mean_class_acc": per_class.mean(), "macro_f1": f1.mean(),
        "nll": -np.log(probs[np.arange(len(labels)), labels] + 1e-12).mean(), "ece": ece,
    }


def load_results():
    meta = json.loads((COMPARISON / "meta.json").read_text())
    pred = np.load(COMPARISON / "predictions.npz")
    names = meta["class_names"]
    labels = pred["labels"]
    logits = {k: (pred[f"{k}_logits"], pred[f"{k}_logits_tta"]) for k in ("scratch", "convnext")}
    resnet = COMPARISON / "resnet18_logits.npz"
    if resnet.exists():
        # Exported separately; it must cover the same test images in the same order.
        r = np.load(resnet)
        if not (np.array_equal(r["labels"], labels) and np.array_equal(r["ids"], pred["ids"])):
            raise ValueError("resnet18_logits.npz is not in the order of predictions.npz")
        logits["resnet18"] = (r["logits"], r["logits_tta"])
    keys = [k for k in MODELS if k in logits]
    results = {k: model_results(logits[k][0], labels, len(names)) for k in keys}
    tta = {k: model_results(logits[k][1], labels, len(names)) for k in keys}
    return meta, names, labels, results, tta


def read_curve(path, acc_col, scale):
    import pandas as pd

    df = pd.read_csv(path)
    acc = df[acc_col] / scale
    has_loss = {"train_loss", "val_loss"} <= set(df.columns)
    return df, acc, has_loss


def fig_training_curves(out_dir):
    """Val accuracy for the tuned scratch run, ConvNeXt and both ResNet-18 runs,
    and train/val loss for the runs whose log has them. The scratch and
    ResNet-18 logs store accuracy in percent."""
    curves = []  # (key, label, style, epoch, acc, train_loss, val_loss)
    convnext = COMPARISON / "convnext_tiny_448.csv"
    if convnext.exists():
        df, acc, has_loss = read_curve(convnext, "val_acc", 100)
        curves.append(("convnext", LABEL["convnext"], "-", df["epoch"], acc,
                       df["train_loss"] if has_loss else None, df["val_loss"] if has_loss else None))
    scratch = EXPERIMENTS / "scratch_tuned.csv"
    if scratch.exists():
        df, acc, has_loss = read_curve(scratch, "ema_val_accuracy", 100)
        curves.append(("scratch", "Scratch CNN, tuned run (EMA)", "-", df["epoch"], acc,
                       df["train_loss"] if has_loss else None, df["val_loss"] if has_loss else None))
    plus = EXPERIMENTS / "resnet18_plus.csv"
    if plus.exists():
        df, acc, has_loss = read_curve(plus, "ema_val_accuracy", 100)
        curves.append(("resnet18", "ResNet-18 fine-tuned (EMA)", "-", df["epoch"], acc,
                       df["train_loss"] if has_loss else None, df["val_loss"] if has_loss else None))
    feat = EXPERIMENTS / "transfer_learning.csv"
    if feat.exists():
        # Feature-extraction losses would crowd the right panel; accuracy only.
        df, acc, _ = read_curve(feat, "val_accuracy", 100)
        curves.append(("resnet18", "ResNet-18 feature extraction", ":", df["epoch"], acc, None, None))
    if not curves:
        return

    # 30 transfer epochs vs. 300 scratch epochs: one column each, linear axes.
    # Top row: validation accuracy (shared scale). Bottom row: train/val loss.
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.9), sharey="row",
                             gridspec_kw={"width_ratios": [1, 1], "height_ratios": [1.15, 1]})
    for k, label, style, epoch, acc, train_loss, val_loss in curves:
        col = 1 if k == "scratch" else 0
        ax = axes[0, col]
        ax.plot(epoch, acc, color=COLOR[k], linestyle=style, label=label)
        best = int(np.argmax(acc.to_numpy()))
        ax.scatter([epoch.iloc[best]], [acc.iloc[best]], s=18, color=COLOR[k], edgecolors="white", zorder=3)
        ax.annotate(f"{acc.iloc[best]:.1%}", (epoch.iloc[best], acc.iloc[best]),
                    xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7, color=INK_2)
        if train_loss is not None:
            ax = axes[1, col]
            ax.plot(epoch, train_loss, color=COLOR[k], label=f"{LABEL[k].split(' (')[0]} train")
            ax.plot(epoch, val_loss, color=COLOR[k], linestyle="--", label=f"{LABEL[k].split(' (')[0]} val")
    axes[0, 0].set_title("Transfer learning (30 epochs)", loc="left")
    axes[0, 1].set_title("Scratch CNN, tuned run (300 epochs)", loc="left")
    axes[0, 0].set_ylim(0, 1)
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[0, 0].set_ylabel("Validation accuracy")
    axes[1, 0].set_ylabel("Loss")
    axes[1, 0].set_ylim(bottom=0)
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    axes[0, 0].legend(loc="lower right", fontsize=7)
    axes[0, 1].legend(loc="lower right", fontsize=7)
    for ax in axes[1]:
        if ax.lines:
            ax.legend(loc="upper right", fontsize=7)
    axes[0, 0].set_xlim(0, 31)
    axes[1, 0].set_xlim(0, 31)
    axes[0, 1].set_xlim(0, 305)
    axes[1, 1].set_xlim(0, 305)
    fig.tight_layout()
    save(fig, out_dir, "training_curves")


def fig_resnet18(results, resnet_rows, out_dir):
    """Left: raw vs. EMA validation accuracy of the fine-tuned ResNet-18.
    Right: test metrics (no TTA), from feature extraction to ConvNeXt."""
    plus = EXPERIMENTS / "resnet18_plus.csv"
    if not plus.exists() or "ResNet-18 fine-tuned" not in resnet_rows:
        return
    import pandas as pd

    df = pd.read_csv(plus)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1, 1.25]})

    ax = axes[0]
    raw, ema = df["val_accuracy"] / 100, df["ema_val_accuracy"] / 100
    ax.plot(df["epoch"], raw, color=COLOR["resnet18"], linewidth=1.3, alpha=0.55, label="raw weights")
    ax.plot(df["epoch"], ema, color=COLOR["resnet18"], label="EMA weights (decay 0.999)")
    best = int(np.argmax(ema.to_numpy()))
    ax.scatter([df["epoch"].iloc[best]], [ema.iloc[best]], s=28, color=COLOR["resnet18"],
               edgecolors="white", zorder=3)
    ax.annotate(f"best {ema.iloc[best]:.1%}\n(epoch {df['epoch'].iloc[best]})",
                (df["epoch"].iloc[best], ema.iloc[best]), xytext=(4, -26), textcoords="offset points",
                fontsize=7, color=INK_2)
    ax.axvspan(0.5, 2.5, color=GRID, alpha=0.6, linewidth=0)
    ax.text(2.9, 0.93, "warmup", fontsize=6.5, color=MUTED)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy (flip TTA)")
    ax.set_title("ResNet-18 fine-tuned: raw vs. EMA", loc="left")
    ax.legend(loc="lower right", fontsize=7.5)

    ax = axes[1]
    ft = resnet_rows["ResNet-18 fine-tuned"]
    fe = resnet_rows.get("ResNet-18 feature extraction", {})
    models = [
        ("Scratch CNN", COLOR["scratch"], 1.0, {m: results["scratch"][m] for m in ("top1", "top5", "mean_class_acc")}),
        ("ResNet-18\nfeat. extr.", COLOR["resnet18"], 0.45, {"top1": fe.get("Top-1")}),
        ("ResNet-18\nfine-tuned", COLOR["resnet18"], 1.0,
         {"top1": ft["Top-1"], "top5": ft["Top-5"], "mean_class_acc": ft["Mean class acc"]}),
        ("ConvNeXt-T\n(448 px)", COLOR["convnext"], 1.0,
         {m: results["convnext"][m] for m in ("top1", "top5", "mean_class_acc")}),
    ]
    metrics = [("top1", "Top-1"), ("top5", "Top-5"), ("mean_class_acc", "Mean class acc.")]
    x = np.arange(len(metrics))
    width = 0.2
    for i, (name, color, alpha, values) in enumerate(models):
        for j, (m, _) in enumerate(metrics):
            v = values.get(m)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                continue
            pos = x[j] + (i - 1.5) * width
            ax.bar(pos, v, width - 0.02, color=color, alpha=alpha, label=name.replace("\n", " ") if j == 0 else None)
            ax.text(pos, v + 0.01, f"{v:.0%}", ha="center", fontsize=6, color=INK_2, rotation=90)
    ax.set_xticks(x, [n for _, n in metrics])
    ax.set_ylim(0.5, 1.08)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title("Test split (no TTA)", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7)
    fig.tight_layout()
    save(fig, out_dir, "resnet18_results")


def fig_scratch_tuning(results, tuned, out_dir):
    """Left: raw vs. EMA validation accuracy of the scratch CNN retrained with
    the grid-search winner. Right: test metrics (no TTA), old vs. tuned."""
    log = EXPERIMENTS / "scratch_tuned.csv"
    if not log.exists() or tuned is None:
        return
    import pandas as pd

    df = pd.read_csv(log)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1.25, 1]})

    ax = axes[0]
    raw, ema = df["val_accuracy"] / 100, df["ema_val_accuracy"] / 100
    ax.plot(df["epoch"], raw, color=COLOR["scratch"], linewidth=1.3, alpha=0.55, label="raw weights")
    ax.plot(df["epoch"], ema, color=COLOR["scratch"], label="EMA weights (decay 0.9995)")
    best = int(np.argmax(ema.to_numpy()))
    ax.scatter([df["epoch"].iloc[best]], [ema.iloc[best]], s=28, color=COLOR["scratch"],
               edgecolors="white", zorder=3)
    ax.annotate(f"best {ema.iloc[best]:.1%}\n(epoch {df['epoch'].iloc[best]})",
                (df["epoch"].iloc[best], ema.iloc[best]), xytext=(-40, 10), textcoords="offset points",
                fontsize=7, color=INK_2)
    ax.axvspan(0, 5, color=GRID, alpha=0.6, linewidth=0)
    ax.set_ylim(0, 0.85)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy (flip TTA)")
    ax.set_title("Tuned scratch CNN (peak LR 0.05, WD 1e-3)", loc="left")
    ax.legend(loc="lower right", fontsize=7.5)

    ax = axes[1]
    old = {m: results["scratch"][m] for m in ("top1", "top5", "mean_class_acc")}
    new = {"top1": tuned["Top-1"], "top5": tuned["Top-5"], "mean_class_acc": tuned["Mean class acc"]}
    metrics = [("top1", "Top-1"), ("top5", "Top-5"), ("mean_class_acc", "Mean class acc.")]
    x = np.arange(len(metrics))
    width = 0.36
    for i, (name, alpha, values) in enumerate(
            (("before (LR 0.025, WD 5e-4)", 0.45, old), ("after (LR 0.05, WD 1e-3)", 1.0, new))):
        pos = x + (i - 0.5) * width
        v = np.array([values[m] for m, _ in metrics])
        ax.bar(pos, v, width - 0.03, color=COLOR["scratch"], alpha=alpha, label=name)
        for px, pv in zip(pos, v):
            ax.text(px, pv + 0.008, f"{pv:.1%}", ha="center", fontsize=6.5, color=INK_2)
    ax.set_xticks(x, [n for _, n in metrics])
    ax.set_ylim(0.5, 1.0)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title(f"Test split (no TTA), NLL {results['scratch']['nll']:.2f} \u2192 {tuned['NLL']:.2f}",
                 loc="left")
    ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    save(fig, out_dir, "scratch_tuning")


def fig_metrics(results, out_dir):
    metrics = [("top1", "Top-1"), ("top5", "Top-5"), ("mean_class_acc", "Mean class acc."),
               ("macro_f1", "Macro F1")]
    x = np.arange(len(metrics))
    keys = [k for k in MODELS if k in results]
    width = 0.8 / len(keys)
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    for i, k in enumerate(keys):
        values = [results[k][m] for m, _ in metrics]
        pos = x + (i - (len(keys) - 1) / 2) * width
        bars = ax.bar(pos, values, width - 0.03, color=COLOR[k], label=LABEL[k])
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in values], padding=2, fontsize=6.5, color=INK_2)
    ax.set_xticks(x, [name for _, name in metrics])
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    legend_above(ax, ncols=len(keys))
    save(fig, out_dir, "bench_metrics")


def fig_per_class_calibration(results, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    ax = axes[0]
    s = results["scratch"]["per_class"]
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--")
    # One point per species and transfer model: x = scratch accuracy, y = transfer accuracy.
    for k in [k for k in MODELS if k != "scratch" and k in results]:
        t = results[k]["per_class"]
        name = LABEL[k].replace(" (transfer)", "")
        ax.scatter(s, t, s=12, color=COLOR[k], alpha=0.6, edgecolors="white", linewidths=0.4,
                   label=f"{name}: better on {(t > s).sum()}, worse on {(t < s).sum()}")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")
    ax.grid(axis="both")
    ax.set_xlabel(f"{LABEL['scratch']} per-class accuracy")
    ax.set_ylabel("Transfer model per-class accuracy")
    ax.set_title(f"Per species ({len(s)}), vs. the scratch CNN", loc="left")
    ax.legend(loc="lower right", fontsize=6.5, handletextpad=0.2)

    ax = axes[1]
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--")
    for k in [k for k in MODELS if k in results]:
        r = results[k]
        keep = [b for b in range(r["n_bins"]) if (r["bins"] == b).sum() >= 10]
        conf = [r["conf"][r["bins"] == b].mean() for b in keep]
        acc = [r["correct"][r["bins"] == b].mean() for b in keep]
        ax.plot(conf, acc, marker="o", markersize=5, color=COLOR[k], markeredgecolor="white",
                label=f"{LABEL[k]} (ECE {r['ece']:.3f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(axis="both")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title("Calibration (above the line = under-confident)", loc="left")
    ax.legend(loc="lower right", fontsize=7.5)
    fig.tight_layout()
    save(fig, out_dir, "bench_per_class_calibration")


# Reported top-1 on the official CUB-200-2011 test split (no part or box annotations).
PUBLISHED = [
    ("B-CNN, VGG [Lin et al. 2015]", 0.841),
    ("ResNet-50, 448 px [Yang et al. 2018]", 0.845),
    ("NTS-Net, ResNet-50 [Yang et al. 2018]", 0.875),
    ("WS-DAN, Inception-v3 [Hu et al. 2019]", 0.894),
    ("TransFG, ViT-B/16 [He et al. 2022]", 0.917),
]


def fig_published(results, out_dir, resnet_top1=None, resnet_note="224 px"):
    if "resnet18" in results:
        resnet_top1, resnet_note = results["resnet18"]["top1"], "224 px"
    rows = [(f"{LABEL['scratch']} (ours, 224 px)", results["scratch"]["top1"], COLOR["scratch"])]
    if resnet_top1 is not None:
        rows.append((f"{LABEL['resnet18']} (ours, {resnet_note})", resnet_top1, COLOR["resnet18"]))
    rows.append((f"{LABEL['convnext']} (ours, 448 px)", results["convnext"]["top1"], COLOR["convnext"]))
    rows += [(name, acc, "#c3c2b7") for name, acc in PUBLISHED]
    rows.sort(key=lambda r: r[1])

    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    y = np.arange(len(rows))
    ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.65)
    for i, (_, acc, _) in enumerate(rows):
        ax.text(acc + 0.005, i, f"{acc:.1%}", va="center", fontsize=7.5, color=INK_2)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=7.5)
    ax.set_xlim(0.5, 1.0)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Top-1 accuracy on the CUB-200-2011 test split (gray: published)")
    save(fig, out_dir, "bench_published")


def spotlight(ax, image, heat, floor=0.15, outline=0.5):
    """Fade unimportant regions toward white and outline the hottest region."""
    heat = heat.astype(np.float32)
    keep = (floor + (1 - floor) * heat)[..., None]
    ax.imshow((image / 255.0) * keep + (1 - keep))
    ax.contour(heat, levels=[outline], colors=OUTLINE, linewidths=1.4)


def fig_gradcam(names, out_dir, picks=None):
    cam = dict(np.load(COMPARISON / "gradcam.npz"))
    models = [("scratch", "Scratch CNN")]
    resnet = COMPARISON / "resnet18_gradcam.npz"
    if resnet.exists():
        extra = np.load(resnet)
        if not np.array_equal(extra["indices"], cam["indices"]):
            raise ValueError("resnet18_gradcam.npz covers other images than gradcam.npz")
        cam.update({k: extra[k] for k in extra.files if k.startswith("resnet18_")})
        models.append(("resnet18", "ResNet-18"))
    models.append(("convnext", "ConvNeXt"))
    categories = cam["categories"]
    if picks is None:
        picks = [int(np.flatnonzero(categories == c)[0])
                 for c in ("both_correct", "only_transfer_correct", "both_wrong")]

    def short(i):
        name = names[i]
        return name if len(name) <= 18 else name[:17] + "."

    cols = ["Image"] + [f"{title}:\n{which}" for _, title in models for which in ("predicted", "true class")]
    panels = [(k, which) for k, _ in models for which in ("pred", "true")]
    fig, axes = plt.subplots(len(picks), len(cols), figsize=(7.6, 1.45 * len(picks)), squeeze=False)
    for r, i in enumerate(picks):
        image, true = cam["images"][i], int(cam["labels"][i])
        axes[r, 0].imshow(image)
        axes[r, 0].set_xlabel(f"true: {short(true)}", fontsize=5.8, color=INK)
        for c, (k, which) in enumerate(panels, start=1):
            ax = axes[r, c]
            pred = int(cam[f"{k}_pred"][i])
            if which == "true" and pred == true:
                ax.set_axis_off()
                ax.text(0.5, 0.5, "same as\npredicted", ha="center", va="center", fontsize=6, color=MUTED,
                        transform=ax.transAxes)
                continue
            spotlight(ax, image, cam[f"{k}_cam_{which}"][i])
            if which == "pred":
                mark = "correct" if pred == true else "wrong"
                text = f"{short(pred)}\n{cam[f'{k}_pred_prob'][i]:.0%} ({mark})"
            else:
                text = f"{short(true)}\n{cam[f'{k}_true_prob'][i]:.0%}"
            ax.set_xlabel(text, fontsize=5.8, color=INK if which == "pred" else INK_2)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
    for c, title in enumerate(cols):
        axes[0, c].set_title(title, fontsize=6.5, color=INK)
    fig.tight_layout()
    save(fig, out_dir, "gradcam_samples")


# ============================================================
# MAIN
# ============================================================

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(REPO_ROOT / "report" / "figures"))
    parser.add_argument("--only", nargs="+", choices=("eda", "aug", "schedule", "results"))
    parser.add_argument("--gradcam-picks", nargs="+", type=int, help="rows of gradcam.npz to show")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    groups = set(args.only or ("eda", "aug", "schedule", "results"))
    stats = {}

    if groups & {"eda", "aug"}:
        train, test, names = load_rows()
        if "eda" in groups:
            stats["classes"] = fig_class_distribution(train, test, names, out)
            stats["images"] = fig_image_stats(train, test, out)
            stats["captions"] = fig_captions(train, out)
            fig_samples(train, names, out)
            fig_data_issues(train, test, names, out)
        if "aug" in groups:
            stats["augmentation"] = fig_augmentation(train, names, out)
    if "schedule" in groups:
        fig_schedules(out)
    if "results" in groups:
        meta, names, labels, results, tta = load_results()
        fig_training_curves(out)
        fig_metrics(results, out)
        fig_per_class_calibration(results, out)
        resnet_rows, tuned = {}, None
        summary = COMPARISON / "summary.csv"
        if summary.exists():
            import pandas as pd

            rows = pd.read_csv(summary).set_index("Model")
            resnet_rows = {m: rows.loc[m].to_dict() for m in rows.index if m.startswith("ResNet-18")}
            tuned = rows.loc["Scratch CNN (tuned)"].to_dict() if "Scratch CNN (tuned)" in rows.index else None
        # Prefer the fine-tuned run. Its test log only has the flip-TTA top-1.
        best = resnet_rows.get("ResNet-18 fine-tuned") or resnet_rows.get("ResNet-18 feature extraction")
        resnet, note = None, "224 px"
        if best is not None:
            resnet = best.get("Top-1")
            if resnet is None or math.isnan(resnet):
                resnet, note = best["Top-1 (flip TTA)"], "224 px, flip TTA"
        fig_published(results, out, resnet, note)
        fig_resnet18(results, resnet_rows, out)
        fig_scratch_tuning(results, tuned, out)
        fig_gradcam(names, out, args.gradcam_picks)
        stats["results"] = {k: {m: float(results[k][m]) for m in ("top1", "top5", "mean_class_acc",
                                                                  "macro_f1", "nll", "ece")}
                            for k in results}
        stats["results_tta_top1"] = {k: float(tta[k]["top1"]) for k in tta}
        stats["results_tta"] = {k: {m: float(tta[k][m]) for m in ("top1", "top5", "mean_class_acc")}
                                for k in tta}

    if stats:
        path = out / "stats.json"
        old = json.loads(path.read_text()) if path.exists() else {}
        path.write_text(json.dumps({**old, **stats}, indent=2, default=str))
        print(f"saved {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()

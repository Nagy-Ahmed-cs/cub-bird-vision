"""CUB data pipeline: dedup, grayscale fix, and a fixed train/val split.

Everything is driven by dataset_config.json, so nothing is re-scanned at train time.

    from src.data.cub_data import get_datasets
    ds = get_datasets(dedup="train", image_transform=my_tfms)
    ds["train"], ds["val"], ds["test"]

dedup modes:
    "none"        keep everything
    "train_test"  drop the train copy of every train<->test duplicate
    "train"       "train_test" + drop one copy of every train<->train duplicate
Test is never modified (test<->test duplicates are kept for benchmark parity).
"""

import json
import random
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "dataset_config.json"
DEDUP_MODES = ("none", "train_test", "train")


def load_config(path=CONFIG_PATH):
    with open(path) as f:
        return json.load(f)


def load_raw(cfg=None):
    cfg = cfg or load_config()
    d = cfg["dataset"]
    train = load_dataset(d["train"], split="train", cache_dir=d["cache_dir"])
    test = load_dataset(d["test"], split="test", cache_dir=d["cache_dir"])
    return train, test


# ---------------------------------------------------------------- dedup

def train_drop_ids(mode, cfg=None):
    """Train ids to drop for a dedup mode. Test ids are never returned.

    "none"        drop nothing; train is used as-is
    "train_test"  for each train<->test pair, drop the train copy so no test
                  image is seen during training (prevents leakage)
    "train"       everything "train_test" drops, plus for each train<->train
                  pair keep the lower id and drop the higher one
    test<->test pairs are ignored in every mode.
    """
    if mode not in DEDUP_MODES:
        raise ValueError(f"dedup must be one of {DEDUP_MODES}, got {mode!r}")
    cfg = cfg or load_config()
    drop = set()
    if mode == "none":
        # no dedup: nothing to drop
        return drop
    for (sa, ia), (sb, ib) in cfg["duplicates"]:
        splits = {sa, sb}
        if splits == {"train", "test"}:
            # "train_test" and "train": drop the train copy, keep the test one
            drop.add(ia if sa == "train" else ib)
        elif splits == {"train"} and mode == "train":
            # "train" only: keep the lower id, drop the other
            drop.add(max(ia, ib))
        # test<->test pairs fall through: test is never modified
    return drop


def _train_dup_ids(cfg):
    """Every train id that appears in any duplicate pair (train<->train or train<->test)."""
    return {i for pair in cfg["duplicates"] for s, i in pair if s == "train"}


# ---------------------------------------------------------------- grayscale

class ImageTransform:
    """Batch transform for `Dataset.with_transform`, run every time a row is read.

    Converts images whose id is in `gray_ids` to RGB (lookup by id, no
    per-image mode check), then applies `image_transform` (e.g. a torchvision
    Compose) if given. A class rather than a closure so DataLoader workers
    (spawn on macOS) can pickle it.
    """

    def __init__(self, gray_ids=(), image_transform=None):
        self.gray_ids = set(gray_ids)
        self.image_transform = image_transform

    def __call__(self, batch):
        images = []
        for img, i in zip(batch["image"], batch["id"]):
            if i in self.gray_ids:
                img = img.convert("RGB")
            if self.image_transform is not None:
                img = self.image_transform(img)
            images.append(img)
        batch["image"] = images
        return batch


def fix_channels(split, image_transform=None, cfg=None):
    """ImageTransform that fixes the grayscale ids listed in the config for `split`."""
    cfg = cfg or load_config()
    return ImageTransform(cfg["grayscale"][split], image_transform)


# ---------------------------------------------------------------- val split

def build_val_split(per_class=None, seed=None, cfg_path=CONFIG_PATH, overwrite=False):
    """Generate the val ids once and save them into the config.

    Takes exactly `per_class` images from every class. Train images that
    appear in any duplicate pair are never put in val, so both copies of a
    train<->train pair stay in train and val never holds a copy of a test
    image. Run this once and commit the config; everyone then reads the same
    ids instead of re-splitting.
    """
    cfg = load_config(cfg_path)
    vs = cfg["val_split"]
    if vs["ids"] and not overwrite:
        raise RuntimeError("val ids already exist in config; pass overwrite=True to regenerate")
    per_class = vs["per_class"] if per_class is None else per_class
    seed = vs["seed"] if seed is None else seed

    train, _ = load_raw(cfg)
    labels = train["label"]
    dup_ids = _train_dup_ids(cfg)

    by_label = defaultdict(list)
    for i, y in enumerate(labels):
        if i not in dup_ids:
            by_label[y].append(i)

    rng = random.Random(seed)
    val_ids = []
    for y in sorted(by_label):
        candidates = by_label[y]
        if len(candidates) < per_class:
            raise ValueError(f"class {y} has only {len(candidates)} non-duplicate images, need {per_class}")
        rng.shuffle(candidates)
        val_ids.extend(candidates[:per_class])

    cfg["val_split"] = dict(per_class=per_class, seed=seed, ids=sorted(val_ids))
    save_config(cfg, cfg_path)
    return cfg["val_split"]["ids"]


def save_config(cfg, path=CONFIG_PATH):
    """Write the config keeping each duplicate pair on one line and ids wrapped."""
    def ids(xs, indent):
        rows = [", ".join(map(str, xs[i:i + 20])) for i in range(0, len(xs), 20)]
        pad = " " * indent
        return "[\n" + ",\n".join(pad + "  " + r for r in rows) + "\n" + pad + "]" if xs else "[]"

    pairs = ",\n".join("    " + json.dumps(p) for p in cfg["duplicates"])
    g, vs = cfg["grayscale"], cfg["val_split"]
    text = (
        "{\n"
        f'  "dataset": {json.dumps(cfg["dataset"], indent=2).replace(chr(10), chr(10) + "  ")},\n\n'
        f'  "duplicates": [\n{pairs}\n  ],\n\n'
        '  "grayscale": {\n'
        f'    "train": {json.dumps(g["train"])},\n'
        f'    "test": {json.dumps(g["test"])}\n'
        "  },\n\n"
        '  "val_split": {\n'
        f'    "per_class": {vs["per_class"]},\n'
        f'    "seed": {vs["seed"]},\n'
        f'    "ids": {ids(vs["ids"], 4)}\n'
        "  }\n"
        "}\n"
    )
    json.loads(text)  # sanity check before overwriting
    with open(path, "w") as f:
        f.write(text)


def get_val_ids(cfg=None):
    cfg = cfg or load_config()
    ids = cfg["val_split"]["ids"]
    if not ids:
        raise RuntimeError("no val ids in config; run `python -m src.data.cub_data` once to build them")
    return set(ids)


# ---------------------------------------------------------------- pipeline

def get_datasets(dedup="train", fix_grayscale=True, image_transform=None,
                 eval_transform=None, cfg=None):
    """Return {"train", "val", "test"} HF datasets with the pipeline applied.

    `image_transform` is used for train, `eval_transform` (defaults to
    `image_transform`) for val/test. Filtering is done with `select`, which
    only stores an index mapping, so nothing is copied or re-decoded.
    """
    cfg = cfg or load_config()
    train, test = load_raw(cfg)

    drop = train_drop_ids(dedup, cfg)
    val_ids = get_val_ids(cfg)
    train_idx = [i for i in range(len(train)) if i not in drop and i not in val_ids]
    val_idx = [i for i in sorted(val_ids) if i not in drop]

    out = {"train": train.select(train_idx), "val": train.select(val_idx), "test": test}

    eval_transform = image_transform if eval_transform is None else eval_transform
    for name, tfm in (("train", image_transform), ("val", eval_transform), ("test", eval_transform)):
        split = "test" if name == "test" else "train"
        if fix_grayscale:
            out[name] = out[name].with_transform(fix_channels(split, tfm, cfg))
        elif tfm is not None:
            out[name] = out[name].with_transform(ImageTransform(image_transform=tfm))
    return out


if __name__ == "__main__":
    ids = build_val_split()
    print(f"saved {len(ids)} val ids to {CONFIG_PATH}")

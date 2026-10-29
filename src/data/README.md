# CUB Data Pipeline

One function gives you clean, ready-to-train CUB-200 splits:

```python
from src.data.cub_data import get_datasets

ds = get_datasets()
ds["train"], ds["val"], ds["test"]
```

Everyone on the team gets **the same train / val / test split**, with the
same duplicates removed and the same grayscale images fixed. Nothing is
re-scanned at train time; it is all read from
[`configs/dataset_config.json`](../../configs/dataset_config.json).

---

## Files

| File | What it is |
| --- | --- |
| `src/data/cub_data.py` | The pipeline code |
| `configs/dataset_config.json` | Dataset names, known duplicates, grayscale ids, and the fixed val split |

> Run everything from the **repository root** so `src.data...` imports work
> and the Hugging Face cache lands in `./data/hf_cache`.

---

## Quick start

### 1. Install

```bash
pip install datasets torch torchvision
```

### 2. Get the datasets with your transforms

```python
from torchvision import transforms as T
from src.data.cub_data import get_datasets

train_tfms = T.Compose([
    T.RandomResizedCrop(224),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
eval_tfms = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

ds = get_datasets(
    dedup="train",              # see "Dedup modes" below
    image_transform=train_tfms, # used for train
    eval_transform=eval_tfms,   # used for val and test
)
```

### 3. Wrap in a DataLoader

```python
from torch.utils.data import DataLoader

train_loader = DataLoader(ds["train"], batch_size=32, shuffle=True, num_workers=2)
val_loader   = DataLoader(ds["val"],   batch_size=32, num_workers=2)
test_loader  = DataLoader(ds["test"],  batch_size=32, num_workers=2)

for batch in train_loader:
    x, y = batch["image"], batch["label"]   # x: (B, 3, 224, 224), y: (B,)
    ...
```

Batches are **dicts**, so use `batch["image"]` and `batch["label"]`.

Number of classes:

```python
num_classes = len(ds["train"].features["label"].names)   # 200
```

---

## `get_datasets` options

| Argument | Default | Meaning |
| --- | --- | --- |
| `dedup` | `"train"` | Which duplicates to remove (see below) |
| `fix_grayscale` | `True` | Convert the known grayscale images to RGB |
| `image_transform` | `None` | Transform applied to train images |
| `eval_transform` | same as `image_transform` | Transform applied to val and test images |
| `cfg` | loaded from config | Pass a config dict to override the file |

Returns `{"train": ..., "val": ..., "test": ...}` as Hugging Face datasets.

---

## Dedup modes

| Mode | What is removed | When to use |
| --- | --- | --- |
| `"none"` | Nothing | Reproducing raw-dataset numbers |
| `"train_test"` | Train copies of images that also appear in test | Stops test leakage |
| `"train"` **(default)** | Everything above, plus one copy of each train-train duplicate | Recommended for training |

**The test split is never changed** in any mode, so results stay comparable
with the official benchmark.

---

## What the pipeline handles for you

- **Duplicates**: known duplicate images are listed in the config and removed
  according to `dedup`.
- **Grayscale images**: a few CUB images are single-channel. They are
  converted to RGB on the fly so every tensor is `(3, H, W)`.
- **Validation split**: a fixed **5 images per class (1000 total)**, seed `42`,
  taken from train. Duplicated images are never placed in val. Val images are
  never in train.

---

## Rebuilding the val split (rarely needed)

The val ids are already saved in the config, so **you do not need to do
this**. Only regenerate if the team agrees to change the split:

```python
from src.data.cub_data import build_val_split

build_val_split(per_class=5, seed=42, overwrite=True)
```

Then commit the updated `configs/dataset_config.json` so everyone uses it.

---

## Rules

- Never train or tune hyperparameters on `ds["test"]`.
- Use `ds["val"]` for model selection and early stopping.
- Use the same `dedup` mode when comparing models.

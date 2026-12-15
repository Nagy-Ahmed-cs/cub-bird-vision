"""Captions and cached ConvNeXt features for Task 2.2 (captioning).

The encoder is frozen, so every image's stage-4 feature map (196 x 768) is
computed once and saved to data/caption_features/. Training then only runs the
decoder, and an epoch over all ~54k (image, caption) pairs takes seconds of
data loading instead of re-running ConvNeXt at 448 px.

    from src.data.caption_data import load_captions, load_features, CaptionPairs
    captions = load_captions()               # {"train"|"val"|"test": {image id: [captions]}}
    features = load_features(("train",), "checkpoints/convnext_tiny_448.pt")
    pairs = CaptionPairs(features["train"]["ids"], captions["train"], vocab)

A split name ending in "_flip" ("train_flip") caches the features of the
horizontally flipped images, in the same order. Training picks the plain or
the flipped map at random for each pair: twice the visual inputs, at no
cost per epoch. A flip changes no caption word (CUB captions do not say left
or right), and the decoder's 2D positions see the flipped grid consistently.

Splits are the classification ones (`get_datasets(dedup="train")`): train
minus the val ids and the duplicate copies, the 1,000 val ids, and test.
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from tqdm.auto import tqdm

from src.data.captions import MAX_WORDS, MIN_WORDS, clean_caption, dedup, split_captions
from src.data.cub_data import get_datasets, load_config, load_raw
from src.data.transforms import convnext_eval_transforms

REPO_ROOT = Path(__file__).resolve().parents[2]
FEATURE_DIR = REPO_ROOT / "data" / "caption_features"
SPLITS = ("train", "val", "test")


def _config():
    cfg = load_config()
    cfg["dataset"]["cache_dir"] = str(REPO_ROOT / cfg["dataset"]["cache_dir"])
    return cfg


def caption_splits(cfg=None):
    """{"train", "val", "test"} CUB splits with no image transform attached."""
    return get_datasets(dedup="train", fix_grayscale=False, cfg=cfg or _config())


# ---------------------------------------------------------------- captions

def load_captions(cub=None, cfg=None):
    """Cleaned captions per image id, for every split.

    train: the training targets. A train<->train duplicate pair keeps one image
           (dedup="train"); it gets the captions of both copies. Repeated
           captions and captions shorter than MIN_WORDS are dropped.
    val / test: the references for BLEU / ROUGE-L. Cleaned the same way, but
           nothing is dropped and nothing is truncated.
    """
    cfg = cfg or _config()
    cub = cub or caption_splits(cfg)
    clean = lambda description: [clean_caption(c) for c in split_captions(description)]

    # Reading only the text columns: no image is decoded.
    out = {name: {i: clean(d) for i, d in zip(cub[name]["id"], cub[name]["description"])}
           for name in SPLITS}

    train = out["train"]
    raw_train, _ = load_raw(cfg)
    raw_text = dict(zip(raw_train["id"], raw_train["description"]))
    for (sa, ia), (sb, ib) in cfg["duplicates"]:
        if sa == sb == "train":
            keep, dropped = min(ia, ib), max(ia, ib)
            if keep in train and dropped not in train:
                train[keep] = train[keep] + clean(raw_text[dropped])

    out["train"] = {i: [c for c in dedup(cs) if len(c.split()) >= MIN_WORDS] for i, cs in train.items()}
    for name in ("val", "test"):
        out[name] = {i: [c for c in cs if c] for i, cs in out[name].items()}
    return out


# ---------------------------------------------------------------- features

class _Images(Dataset):
    def __init__(self, cub_split, transform):
        self.cub, self.transform = cub_split, transform

    def __len__(self):
        return len(self.cub)

    def __getitem__(self, index):
        # convert("RGB") also fixes the 8 grayscale CUB images.
        return self.transform(self.cub[index]["image"].convert("RGB"))


@torch.no_grad()
def extract_features(encoder, cub_split, img_size, device, batch_size=32, num_workers=4, flip=False):
    """ConvNeXt stage-4 features of every image of a split: N x 196 x 768, float16."""
    transform = convnext_eval_transforms(img_size)
    if flip:
        transform = T.Compose([transform, T.RandomHorizontalFlip(p=1.0)])
    loader = DataLoader(_Images(cub_split, transform), batch_size=batch_size, num_workers=num_workers)
    encoder = encoder.to(device).eval()
    chunks = []
    for x in tqdm(loader, desc="features", leave=False):
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            chunks.append(encoder(x.to(device)).half().cpu())
    return torch.cat(chunks)


def load_features(splits, encoder_weights, img_size=448, device=None, cache_dir=FEATURE_DIR,
                  batch_size=32, num_workers=4):
    """{split: {"ids": [...], "features": N x 196 x 768 tensor}}, from the cache or extracted.

    splits: "train", "val", "test", or one of them + "_flip" for the flipped images.
    A cache file is reused only if it was made with the same encoder file name
    and image size; otherwise it is rebuilt.
    """
    from src.models.caption_transformer import ConvNeXtFeatures

    device = torch.device(device) if device else _default_device()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = Path(encoder_weights).name
    cub, encoder, out = None, None, {}

    for split in splits:
        path = cache_dir / f"{split}_{img_size}.pt"
        if path.exists():
            data = torch.load(path, map_location="cpu", weights_only=True)
            if data["encoder"] == tag and data["img_size"] == img_size:
                out[split] = data
                print(f"{split}: {len(data['ids'])} cached feature maps <- {path}")
                continue
            print(f"{split}: cache {path} was made with {data['encoder']} @ {data['img_size']}px; rebuilding")

        cub = cub or caption_splits()
        encoder = encoder or ConvNeXtFeatures(encoder_weights)
        name, flip = split.removesuffix("_flip"), split.endswith("_flip")
        print(f"{split}: extracting features of {len(cub[name])} images on {device} ...")
        features = extract_features(encoder, cub[name], img_size, device, batch_size, num_workers, flip)
        data = {"ids": list(cub[name]["id"]), "features": features, "encoder": tag, "img_size": img_size}
        torch.save(data, path)
        print(f"{split}: saved {tuple(features.shape)} -> {path}")
        out[split] = data
    return out


def _default_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------- training pairs

class CaptionPairs(Dataset):
    """Every (image, caption) pair of a split.

    Returns (feature row, token ids): the row indexes the split's feature tensor,
    so the features stay in one tensor and are gathered per batch. Token ids are
    [<bos>, words..., <eos>, <pad>...], MAX_WORDS + 2 long.
    """

    def __init__(self, ids, captions, vocab, max_words=MAX_WORDS):
        row_of = {int(i): r for r, i in enumerate(ids)}
        pairs = [(row_of[int(i)], c) for i, cs in captions.items() for c in cs]
        self.rows = torch.tensor([r for r, _ in pairs])
        self.tokens = torch.full((len(pairs), max_words + 2), vocab.pad_id, dtype=torch.long)
        for k, (_, caption) in enumerate(pairs):
            ids_ = vocab.encode(caption, max_words)
            self.tokens[k, :len(ids_)] = torch.tensor(ids_)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index], self.tokens[index]

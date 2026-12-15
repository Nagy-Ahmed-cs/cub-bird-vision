"""Training loop for the caption decoder (src/models/caption_transformer.py).

The ConvNeXt encoder is frozen (Task 2.2), so its features are extracted once
and cached (src/data/caption_data.py); only the bridge and the decoder train.

    data      every (image, caption) pair of train: ~49k pairs per epoch. Each
              pair uses the features of the image or of its horizontal flip, at
              random: the cached features are otherwise the same every epoch,
              and the decoder (~18M parameters, 5k images) overfits after ~7
              epochs without it
    regular.  dropout 0.3 (was 0.1, which overfit), weight decay 0.05
    loss      cross-entropy at every position (teacher forcing), label smoothing
              0.1, <pad> positions ignored
    optimizer AdamW, linear warmup for one epoch, then cosine decay to 0
    val       per epoch: cross-entropy, and greedy captions scored with BLEU /
              ROUGE-L / CIDEr-D against the 10 val references of each image,
              plus the share of distinct captions
    saved     the epoch with the lowest val cross-entropy; training stops early
              after PATIENCE epochs without a lower one. Not BLEU or CIDEr: one
              fixed template sentence for every image already scores val BLEU-4
              57.9 and CIDEr 40.0, more than a held-out human caption scores
              against the other nine (24.5 and 24.8), so picking by either would
              reward collapsing to generic captions. Cross-entropy is measured
              on the image's own references, which a generic caption cannot fake.

The checkpoint holds the decoder weights, its config and the vocabulary; the
encoder stays in its own checkpoint. One CSV row per epoch is written next to it.
"""

import csv
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.caption_data import CaptionPairs, load_captions, load_features
from src.data.captions import MAX_WORDS, MIN_FREQ, Vocabulary
from src.evaluation.caption_metrics import caption_scores, format_scores
from src.inference.caption import captions_from_features
from src.models.caption_transformer import CaptionTransformer, count_parameters, grid_size
from src.training.convnext.convnext_train import grad_scaler

# ============================================================
# CONFIG
# ============================================================

IMG_SIZE        = 448     # the size the ConvNeXt classifier was trained at -> 14 x 14 grid
EPOCHS          = 30
BATCH_SIZE      = 64
LR              = 2e-4
WARMUP_EPOCHS   = 1
WEIGHT_DECAY    = 0.05
LABEL_SMOOTHING = 0.1
GRAD_CLIP       = 1.0
DROPOUT         = 0.3
D_MODEL         = 512     # decoder width; the feed-forward layer is 4x this
LAYERS          = 4
FLIP            = True    # also train on the features of the flipped images
PATIENCE        = 5       # epochs without a lower val loss before stopping
NUM_WORKERS     = 4       # only for the one-time feature extraction
SEED            = 42

REPO_ROOT       = Path(__file__).resolve().parents[3]
ENCODER_WEIGHTS = REPO_ROOT / "checkpoints" / "convnext_tiny_448.pt"
OUT_PATH        = REPO_ROOT / "checkpoints" / "caption_transformer.pt"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def caption_loss(logits, targets, pad_id, label_smoothing=0.0):
    return F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=pad_id,
                           label_smoothing=label_smoothing)


def warmup_cosine(warmup_steps, total_steps):
    """lr multiplier: 0 -> 1 linearly over warmup_steps, then cosine down to 0."""
    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + torch.cos(torch.tensor(progress * torch.pi)).item())
    return factor


def param_groups(model, weight_decay):
    """No weight decay on biases, norms, embeddings and position tables."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        skip = p.dim() < 2 or "embed" in name or "pos" in name
        (no_decay if skip else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


# ============================================================
# ONE EPOCH
# ============================================================

def run_epoch(model, loader, features, device, pad_id, optimizer=None, scheduler=None, scaler=None,
              label_smoothing=0.0, flipped=None):
    """Mean cross-entropy over the loader. Trains when an optimizer is given.

    flipped: features of the flipped images, row for row; each pair then takes
    the plain or the flipped map with equal chance.
    """
    training = optimizer is not None
    model.train(training)
    use_amp = device.type == "cuda"
    total, count = 0.0, 0

    for rows, tokens in loader:
        feats = features[rows]
        if flipped is not None:
            use_flip = torch.rand(len(rows)) < 0.5
            feats[use_flip] = flipped[rows[use_flip]]
        feats = feats.to(device, non_blocking=True)
        tokens = tokens.to(device, non_blocking=True)
        inputs, targets = tokens[:, :-1], tokens[:, 1:]   # <bos> w1 .. wn  ->  w1 .. wn <eos>

        with torch.set_grad_enabled(training), \
                torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(feats, inputs)
        loss = caption_loss(logits, targets, pad_id, label_smoothing if training else 0.0)

        if training:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

        total += loss.item() * len(rows)
        count += len(rows)
    return total / count


def score_split(model, split_features, references, vocab, device, beam_size=1):
    """Generate one caption per image of a split and score it against its references."""
    hyps = captions_from_features(model, split_features["features"], vocab, device, beam_size)
    refs = [references[int(i)] for i in split_features["ids"]]
    scores = caption_scores(hyps, refs)
    scores["distinct"] = len(set(hyps)) / len(hyps)
    return scores, hyps


# ============================================================
# TRAINING
# ============================================================

def train(epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR, min_freq=MIN_FREQ, img_size=IMG_SIZE,
          encoder_weights=ENCODER_WEIGHTS, out_path=OUT_PATH, num_workers=NUM_WORKERS,
          patience=PATIENCE, dropout=DROPOUT, d_model=D_MODEL, layers=LAYERS, flip=FLIP, device=None):
    device = torch.device(device) if device else get_device()
    torch.manual_seed(SEED)

    # ---- captions, vocabulary (train only), cached features
    captions = load_captions()
    vocab = Vocabulary.build([c for cs in captions["train"].values() for c in cs], min_freq)
    splits = ("train", "val") + (("train_flip",) if flip else ())
    feats = load_features(splits, encoder_weights, img_size, device, num_workers=num_workers)
    flipped = feats["train_flip"]["features"] if flip else None
    if flip:
        assert feats["train_flip"]["ids"] == feats["train"]["ids"]

    train_pairs = CaptionPairs(feats["train"]["ids"], captions["train"], vocab)
    val_pairs = CaptionPairs(feats["val"]["ids"], captions["val"], vocab)
    train_loader = DataLoader(train_pairs, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_pairs, batch_size=256)

    # ---- model
    n_cells, feature_dim = feats["train"]["features"].shape[1:]
    model = CaptionTransformer(len(vocab), feature_dim=feature_dim, grid=grid_size(n_cells),
                               d_model=d_model, layers=layers, ff_dim=4 * d_model,
                               dropout=dropout, max_len=MAX_WORDS + 2, pad_id=vocab.pad_id,
                               bos_id=vocab.bos_id, eos_id=vocab.eos_id).to(device)
    optimizer = torch.optim.AdamW(param_groups(model, WEIGHT_DECAY), lr=lr)
    steps = epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, warmup_cosine(WARMUP_EPOCHS * len(train_loader), steps))
    scaler = grad_scaler(enabled=device.type == "cuda")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path = out_path.with_suffix(".csv")
    print(f"Using {device} | vocab {len(vocab)} (min_freq {min_freq}) | "
          f"{len(feats['train']['ids'])} train images, {len(train_pairs)} pairs | "
          f"{len(feats['val']['ids'])} val images | decoder {count_parameters(model) / 1e6:.1f}M params "
          f"(d_model {d_model}, {layers} layers, dropout {dropout}) | flip {'on' if flip else 'off'}")

    # ---- epochs
    history, best, since_best = [], float("inf"), 0
    for epoch in range(1, epochs + 1):
        start = time.time()
        train_loss = run_epoch(model, train_loader, feats["train"]["features"], device, vocab.pad_id,
                               optimizer, scheduler, scaler, LABEL_SMOOTHING, flipped)
        val_loss = run_epoch(model, val_loader, feats["val"]["features"], device, vocab.pad_id)
        val, hyps = score_split(model, feats["val"], captions["val"], vocab, device)

        improved = val_loss < best
        if improved:
            best, since_best = val_loss, 0
            torch.save({"model_state_dict": model.state_dict(), "config": model.config,
                        "vocab": vocab.to_dict(), "img_size": img_size,
                        "encoder": Path(encoder_weights).name, "epoch": epoch,
                        "val_loss": val_loss, "val_scores": val}, out_path)
        else:
            since_best += 1

        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
               **{f"val_{k}": v for k, v in val.items()},
               "lr": scheduler.get_last_lr()[0], "seconds": time.time() - start}
        history.append(row)
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            writer.writeheader()
            writer.writerows(history)

        print(f"epoch {epoch:2d}/{epochs} | train {train_loss:.3f} | val {val_loss:.3f} | "
              f"{format_scores(val)} | distinct {val['distinct']:.0%} | "
              f"{row['seconds']:.0f}s{'  (saved)' if improved else ''}", flush=True)
        print(f"    e.g. {hyps[0]!r}", flush=True)
        if since_best >= patience:
            print(f"No lower val loss for {patience} epochs; stopping.")
            break

    print(f"Saved -> {out_path}  (lowest val loss: {best:.3f})")
    return history

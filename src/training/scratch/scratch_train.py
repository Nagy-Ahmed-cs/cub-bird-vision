"""Training loop for the CNN trained from scratch (src/models/scratch_cnn.py).

SGD + Nesterov with warmup and cosine decay, CutMix/MixUp with label
smoothing, and an EMA of the weights. Used through
src/classifiers/scratch.py (ScratchCUBClassifier.train).
"""

import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.evaluation.metrics import evaluate


# ============================================================
# CONFIG  (the knobs that matter most)
# ============================================================

EPOCHS          = 300           # from scratch on ~5k images needs long training
WARMUP_EPOCHS   = 5
BATCH_SIZE      = 32            # same speed as 64 on an M1, and ~1GB less memory
PEAK_LR_AT_64   = 0.1           # cosine-decayed to 0. Scaled linearly with batch size
                                # (0.05 at batch 32: best in the grid search)
WEIGHT_DECAY    = 1e-3          # small datasets want stronger decay (grid search best)
LABEL_SMOOTHING = 0.1
MIX_PROB        = 0.8           # share of batches that get CutMix or MixUp
CUTMIX_ALPHA    = 1.0
MIXUP_ALPHA     = 0.2
EMA_DECAY       = 0.9995        # 0.999 at batch 64; same horizon in epochs at batch 32
DROPOUT         = 0.3
IMG_SIZE        = 224           # 320-384 usually helps fine-grained birds (~2-3x slower)
LAYERS          = (2, 2, 2, 2)  # blocks per stage; (3, 4, 6, 3) = ResNet-34 depth
EVAL_EVERY      = 5             # plus every epoch during the last 10
EVAL_BATCH_SIZE = 64
NUM_WORKERS     = 4
SEED            = 42
NUM_CLASSES     = 200

REPO_ROOT    = Path(__file__).resolve().parents[3]
OUT_PATH     = REPO_ROOT / "checkpoints" / "cub_resnet.pth"       # EMA weights (use these)
OUT_PATH_RAW = REPO_ROOT / "checkpoints" / "cub_resnet_raw.pth"   # non-averaged weights


# ============================================================
# HELPERS
# ============================================================

class ModelEMA:
    """Exponential moving average of the weights and BN buffers."""

    def __init__(self, model, decay):
        self.decay = decay
        self.updates = 0
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        # Ramp the decay up so the average isn't anchored to random init.
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))

        ema_state = self.module.state_dict()
        for name, value in model.state_dict().items():
            if value.dtype.is_floating_point:
                ema_state[name].mul_(d).add_(value.detach(), alpha=1 - d)
            else:
                ema_state[name].copy_(value)


def mix_batch(x, y):
    """Applies CutMix or MixUp to a batch.

    Returns the (possibly mixed) images and soft targets that already
    include label smoothing.
    """
    targets = F.one_hot(y, NUM_CLASSES).float()
    targets = targets * (1 - LABEL_SMOOTHING) + LABEL_SMOOTHING / NUM_CLASSES

    if np.random.rand() > MIX_PROB:
        return x, targets

    perm = torch.randperm(x.size(0), device=x.device)

    if np.random.rand() < 0.5:
        # CutMix: paste a random box from another image in the batch.
        lam = np.random.beta(CUTMIX_ALPHA, CUTMIX_ALPHA)
        H, W = x.shape[2], x.shape[3]
        cut_h = int(H * math.sqrt(1 - lam))
        cut_w = int(W * math.sqrt(1 - lam))
        cy, cx = np.random.randint(H), np.random.randint(W)

        top, bottom = max(cy - cut_h // 2, 0), min(cy + cut_h // 2, H)
        left, right = max(cx - cut_w // 2, 0), min(cx + cut_w // 2, W)

        x = x.clone()
        x[:, :, top:bottom, left:right] = x[perm, :, top:bottom, left:right]

        # Correct lambda for the clipped box area.
        lam = 1 - (bottom - top) * (right - left) / (H * W)
    else:
        # MixUp: blend two images.
        lam = float(np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA))
        x = lam * x + (1 - lam) * x[perm]

    targets = lam * targets + (1 - lam) * targets[perm]
    return x, targets


# ============================================================
# TRAINING
# ============================================================

def train(model, train_loader, val_loader, device, epochs=EPOCHS,
          batch_size=BATCH_SIZE, peak_lr=None, out_path=OUT_PATH,
          out_path_raw=OUT_PATH_RAW, weight_decay=WEIGHT_DECAY):
    """Train `model`, keeping the EMA weights in it when done.

    Both checkpoints are rewritten at every evaluation, so an interrupted
    run keeps its latest weights. Returns one dict of metrics per epoch.
    """
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    ema = ModelEMA(model, EMA_DECAY)

    # No weight decay on BatchNorm parameters and biases.
    decay_params, no_decay_params = [], []
    for p in model.parameters():
        (no_decay_params if p.ndim <= 1 else decay_params).append(p)

    if peak_lr is None:
        peak_lr = PEAK_LR_AT_64 * batch_size / 64

    optimizer = torch.optim.SGD(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=peak_lr,
        momentum=0.9,
        nesterov=True,
    )

    steps_per_epoch = len(train_loader)
    total_steps = epochs * steps_per_epoch
    warmup_steps = WARMUP_EPOCHS * steps_per_epoch

    def lr_factor(step):
        # Linear warmup, then cosine decay to zero (stepped every batch).
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"Using {device} | Params: {n_params:.1f}M | "
        f"{len(train_loader.dataset)} train / {len(val_loader.dataset)} val images | "
        f"{steps_per_epoch} steps/epoch | {epochs} epochs",
        flush=True
    )

    def save_checkpoints():
        for path, net in ((out_path, ema.module), (out_path_raw, model)):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(net.state_dict(), path)

    history = []
    best_ema_acc = 0.0

    # ====================================================
    # EPOCH LOOP
    # ====================================================

    for epoch in range(epochs):
        t0 = time.time()

        model.train()

        loss_sum, correct, count = 0.0, 0, 0

        for batch in train_loader:
            x = batch["image"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True).long()

            x_mixed, targets = mix_batch(x, y)

            # Plain float32: autocast is no faster on MPS.
            logits = model(x_mixed)
            loss = F.cross_entropy(logits, targets)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()

            ema.update(model)

            loss_sum += loss.item() * x.size(0)
            # Against the un-mixed labels, so this reads low on purpose.
            correct += (logits.argmax(1) == y).sum().item()
            count += x.size(0)

        row = {
            "epoch": epoch + 1,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": loss_sum / count,
            "train_acc": correct / count,
        }

        # ------------------------------------------------
        # VALIDATION
        # ------------------------------------------------

        is_eval_epoch = (
            (epoch + 1) % EVAL_EVERY == 0 or epoch >= epochs - 10
        )

        msg = (
            f"Epoch {epoch + 1}/{epochs} | "
            f"LR: {row['lr']:.4f} | "
            f"Train Loss: {row['train_loss']:.4f} | "
            f"Train Acc*: {row['train_acc']:.2%}"
        )

        if is_eval_epoch:
            val = evaluate(model, val_loader, device, tta=True)
            ema_val = evaluate(ema.module, val_loader, device, tta=True)
            best_ema_acc = max(best_ema_acc, ema_val["top1"])
            save_checkpoints()

            row.update(
                val_loss=val["loss"],
                val_acc=val["top1"],
                ema_val_acc=ema_val["top1"],
            )
            msg += (
                f" | Val Loss: {val['loss']:.4f} | Val Acc: {val['top1']:.2%}"
                f" | EMA Val Acc: {ema_val['top1']:.2%}"
            )

        history.append(row)
        print(f"{msg} | {time.time() - t0:.0f}s", flush=True)

    # ----------------------------------------------------
    # SAVE CHECKPOINTS ONCE MORE, KEEP THE EMA WEIGHTS
    # ----------------------------------------------------

    save_checkpoints()
    print(f"Best EMA val acc seen: {best_ema_acc:.2%}")
    print(f"Saved {out_path} (EMA) and {out_path_raw}")

    model.load_state_dict(ema.module.state_dict())
    model.eval()

    return history

"""Training loop for fine-tuning ConvNeXt (src/models/convnext.py).

AdamW with separate head/backbone learning rates, warmup and cosine decay,
label smoothing and fp16 on CUDA. Used through src/classifiers/convnext.py
(ConvNeXtCUBClassifier.train).

Training modes:
    feature_extraction    train only the classification head
    fine_tune_last_stage  train the last ConvNeXt stage and the head
    fine_tune_all         train the whole network
    two_stage             head only for `head_only_epochs`, then the whole
                          network starting from that trained head
"""

import contextlib
import csv
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from src.evaluation.metrics import evaluate


# ============================================================
# CONFIG  (the settings used for the Kaggle run)
# ============================================================

MODEL_NAME          = "convnext_tiny.fb_in22k_ft_in1k"   # ImageNet-22k pretrained, 1k fine-tuned
IMG_SIZE            = 448           # fine-grained birds need the detail; 4x the cost of 224
EPOCHS              = 30
HEAD_ONLY_EPOCHS    = 3             # first phase of "two_stage"
WARMUP_EPOCHS       = 2             # linear warmup, then cosine decay to 0 (per step)
BATCH_SIZE          = 16            # fits a 16 GB T4 at 448 with AMP
HEAD_LR             = 5e-4          # new 200-class head
BACKBONE_LR         = 5e-5          # pretrained layers
TWO_STAGE_HEAD_LR   = 1.5e-4        # head in phase 2 of "two_stage": already trained
WEIGHT_DECAY        = 0.05          # standard for ConvNeXt with AdamW
DROP_PATH           = 0.1           # stochastic depth
LABEL_SMOOTHING     = 0.1
CROP_SCALE          = (0.6, 1.0)
EVAL_BATCH_SIZE     = 32
NUM_WORKERS         = 4
LOG_EVERY           = 20            # batches between progress lines
SEED                = 42
NUM_CLASSES         = 200

MODES = ("feature_extraction", "fine_tune_last_stage", "fine_tune_all", "two_stage")

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_PATH  = REPO_ROOT / "checkpoints" / "convnext_tiny_448.pt"   # best-on-val weights


# ============================================================
# HELPERS
# ============================================================

def set_trainable(model, part):
    """Freeze everything except `part`: "head", "last_stage" or "all".

    The head (final norm + linear layer) is always trainable.
    """
    for p in model.parameters():
        p.requires_grad = part == "all"
    if part == "last_stage":
        for p in model.stages[-1].parameters():
            p.requires_grad = True
    for p in model.head.parameters():
        p.requires_grad = True


def phases_for(mode, epochs, head_only_epochs, head_lr=HEAD_LR):
    """The (trainable part, epochs, head lr) phases a mode trains in."""
    if mode == "feature_extraction":
        return [("head", epochs, head_lr)]
    if mode == "fine_tune_last_stage":
        return [("last_stage", epochs, head_lr)]
    if mode == "fine_tune_all":
        return [("all", epochs, head_lr)]
    if mode == "two_stage":
        # Phase 2 keeps the default ratio between the two head learning rates.
        return [("head", head_only_epochs, head_lr),
                ("all", epochs, head_lr * TWO_STAGE_HEAD_LR / HEAD_LR)]
    raise ValueError(f"mode must be one of {MODES}, got {mode!r}")


def param_groups(model, head_lr, backbone_lr, weight_decay=WEIGHT_DECAY):
    """AdamW groups for the trainable parameters: the head and the backbone get
    their own learning rates, and norms and biases get no weight decay."""
    head_ids = {id(p) for p in model.head.parameters()}
    groups = {}
    for p in model.parameters():
        if not p.requires_grad:
            continue
        lr = head_lr if id(p) in head_ids else backbone_lr
        wd = 0.0 if p.ndim <= 1 else weight_decay
        groups.setdefault((lr, wd), []).append(p)
    return [{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()]


def train_mode(model):
    """model.train(), but fully frozen blocks stay in eval mode so stochastic
    depth doesn't randomly drop blocks that aren't being trained."""
    model.train()
    for m in model.modules():
        params = list(m.parameters())
        if params and not any(p.requires_grad for p in params):
            m.eval()


def soft_cross_entropy(logits, y):
    """Cross-entropy against label-smoothed one-hot targets."""
    targets = F.one_hot(y, NUM_CLASSES).float()
    targets = targets * (1 - LABEL_SMOOTHING) + LABEL_SMOOTHING / NUM_CLASSES
    return torch.sum(-targets * F.log_softmax(logits.float(), dim=1), dim=1).mean()


def autocast(device):
    """fp16 mixed precision on CUDA; plain float32 elsewhere (MPS and CPU)."""
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def to_input(x, device):
    x = x.to(device, non_blocking=True)
    if device.type == "cuda":
        x = x.contiguous(memory_format=torch.channels_last)
    return x


def grad_scaler(enabled):
    """A CUDA GradScaler (a no-op when disabled), on old and new PyTorch."""
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


# ============================================================
# TRAINING
# ============================================================

def train(model, train_loader, val_loader, device, mode="fine_tune_all",
          epochs=EPOCHS, head_only_epochs=HEAD_ONLY_EPOCHS, out_path=OUT_PATH,
          checkpoint_info=None, head_lr=HEAD_LR, backbone_lr=BACKBONE_LR,
          weight_decay=WEIGHT_DECAY):
    """Train `model` in `mode`, keeping the best-on-val weights in it when done.

    The checkpoint is rewritten whenever validation accuracy improves and the
    CSV log (next to it) after every epoch, so an interrupted run keeps both.
    `checkpoint_info` (model name, image size, mode) is saved with the weights.
    Returns one dict of metrics per epoch.
    """
    phases = phases_for(mode, epochs, head_only_epochs, head_lr)
    use_amp = device.type == "cuda"
    checkpoint_info = checkpoint_info or {}

    random.seed(SEED)
    torch.manual_seed(SEED)

    out_path = Path(out_path)
    csv_path = out_path.with_suffix(".csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"Using {device} | {checkpoint_info.get('model_name')} @ "
        f"{checkpoint_info.get('img_size')}px | "
        f"Params: {n_params:.1f}M | mode: {mode} | "
        f"{len(train_loader.dataset)} train / {len(val_loader.dataset)} val images | "
        f"{len(train_loader)} steps/epoch",
        flush=True
    )

    def save(**extra):
        torch.save({"model_state_dict": model.state_dict(), **checkpoint_info, **extra},
                   out_path)

    history = []
    best_acc = -1.0
    start = time.time()

    for phase, (part, phase_epochs, head_lr) in enumerate(phases, 1):
        set_trainable(model, part)
        optimizer = torch.optim.AdamW(param_groups(model, head_lr, backbone_lr, weight_decay))
        scaler = grad_scaler(use_amp)

        steps_per_epoch = len(train_loader)
        total_steps = phase_epochs * steps_per_epoch
        warmup_steps = min(WARMUP_EPOCHS, phase_epochs) * steps_per_epoch

        def lr_factor(step):
            # Linear warmup, then cosine decay to zero (stepped every batch).
            if step < warmup_steps:
                return (step + 1) / warmup_steps
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            f"\n----- phase {phase}/{len(phases)}: train {part} | "
            f"{phase_epochs} epochs | head lr {head_lr} | "
            f"backbone lr {backbone_lr if part != 'head' else '-'} | "
            f"trainable {n_trainable / 1e6:.1f}M -----",
            flush=True
        )

        # ================================================
        # EPOCH LOOP
        # ================================================

        for epoch in range(phase_epochs):
            t0 = time.time()
            train_mode(model)
            loss_sum, count = 0.0, 0

            for step, batch in enumerate(train_loader, 1):
                x = to_input(batch["image"], device)
                y = batch["label"].to(device, non_blocking=True).long()

                optimizer.zero_grad(set_to_none=True)
                with autocast(device):
                    logits = model(x)
                loss = soft_cross_entropy(logits, y)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                loss_sum += loss.item() * x.size(0)
                count += x.size(0)

                if LOG_EVERY and step % LOG_EVERY == 0:
                    print(
                        f"  batch {step}/{steps_per_epoch} | "
                        f"loss {loss.item():.4f} | {time.time() - t0:.0f}s",
                        flush=True
                    )

            # --------------------------------------------
            # VALIDATION
            # --------------------------------------------

            val = evaluate(model, val_loader, device, amp=True)
            row = {
                "phase": phase,
                "part": part,
                "epoch": len(history) + 1,
                "lr": max(g["lr"] for g in optimizer.param_groups),
                "train_loss": loss_sum / count,
                "val_loss": val["loss"],
                "val_acc": val["top1"],
                "epoch_seconds": round(time.time() - t0, 1),
            }
            history.append(row)

            msg = (
                f"Epoch {epoch + 1}/{phase_epochs} | "
                f"LR: {row['lr']:.2e} | "
                f"Train Loss: {row['train_loss']:.4f} | "
                f"Val Loss: {val['loss']:.4f} | "
                f"Val Acc: {val['top1']:.2%} | "
                f"{row['epoch_seconds']:.0f}s"
            )
            if val["top1"] > best_acc:
                best_acc = val["top1"]
                save(epoch=row["epoch"], val_accuracy=best_acc)
                msg += "  *best*"
            print(msg, flush=True)

            with csv_path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(history[0]))
                writer.writeheader()
                writer.writerows(history)

    # ----------------------------------------------------
    # KEEP THE BEST-ON-VAL WEIGHTS
    # ----------------------------------------------------

    set_trainable(model, "all")
    best = torch.load(out_path, map_location=device, weights_only=True)
    model.load_state_dict(best["model_state_dict"])
    model.eval()
    minutes = (time.time() - start) / 60
    print(f"\nBest val acc: {best_acc:.2%} | {minutes:.1f} min")
    print(f"Saved {out_path} and {csv_path}")

    return history

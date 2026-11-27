"""Training loop for the colorization U-Net (src/models/colorization_unet.py).

    Phase 1 (first FREEZE_EPOCHS): the encoder is frozen; only the new layers learn.
    Phase 2 (the rest):            everything learns; the encoder with a 10x smaller lr.

Two losses, chosen with `loss`:

    "l1"   L1 between predicted and true ab.
    "gan"  L1 + GAN_WEIGHT * adversarial loss (Pix2Pix). A PatchGAN discriminator
           (src/models/patch_discriminator.py) learns to tell real colours from
           predicted ones, and the U-Net learns to fool it, which pushes it toward
           vivid, realistic colours instead of safe, dull averages.

Saved checkpoint:
    "l1"   the epoch with the best validation PSNR.
    "gan"  the last epoch. PSNR rewards dull colours, so picking by PSNR would
           undo what the GAN is for.
One CSV row per epoch is written next to the checkpoint.
"""

import csv
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.colorization_data import get_colorization_datasets
from src.evaluation.colorization_metrics import evaluate_colorization
from src.models.colorization_unet import ColorizationUNet
from src.models.patch_discriminator import PatchDiscriminator
from src.training.convnext.convnext_train import grad_scaler

# ============================================================
# CONFIG
# ============================================================

IMG_SIZE        = 256     # must be a multiple of 32
EPOCHS          = 20
FREEZE_EPOCHS   = 3       # phase 1 length
BATCH_SIZE      = 32
DECODER_LR      = 1e-4
ENCODER_LR      = 1e-5    # pretrained layers: small steps
WEIGHT_DECAY    = 1e-4
NUM_WORKERS     = 4
SEED            = 42

LOSSES          = ("l1", "gan")
GAN_WEIGHT      = 0.01    # Pix2Pix uses L1 x 100 + GAN x 1; the same ratio
DISC_LR         = 2e-4    # discriminator: Adam, as in Pix2Pix

REPO_ROOT       = Path(__file__).resolve().parents[3]
ENCODER_WEIGHTS = REPO_ROOT / "checkpoints" / "convnext_tiny_448.pt"
OUT_PATHS       = {"l1":  REPO_ROOT / "checkpoints" / "colorization_unet.pt",
                   "gan": REPO_ROOT / "checkpoints" / "colorization_unet_gan.pt"}


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def gan_loss(scores, real):
    """Binary cross-entropy: every patch score should say "real" (1) or "fake" (0)."""
    target = torch.ones_like(scores) if real else torch.zeros_like(scores)
    return F.binary_cross_entropy_with_logits(scores.float(), target)


# ============================================================
# ONE EPOCH
# ============================================================

def train_one_epoch(model, loader, optimizer, scaler, device, encoder_frozen,
                    disc=None, disc_optimizer=None, disc_scaler=None, gan_weight=GAN_WEIGHT):
    """One pass over the training set. With `disc` (the discriminator) it trains
    as a GAN, otherwise with L1 only. Returns the average losses."""
    model.train()
    if encoder_frozen:
        model.encoder.eval()   # also turns off drop path in the frozen encoder
    if disc is not None:
        disc.train()

    use_amp = device.type == "cuda"
    totals = {"l1": 0.0, "adv": 0.0, "disc": 0.0}
    for L, ab in loader:
        L, ab = L.to(device), ab.to(device)

        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            pred_ab = model(L)
        l1 = F.l1_loss(pred_ab.float(), ab)
        loss = l1

        if disc is not None:
            # 1. Discriminator step: real pairs -> "real", predicted pairs -> "fake".
            #    detach(): this step must not change the U-Net.
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                real_scores = disc(L, ab)
                fake_scores = disc(L, pred_ab.detach())
            disc_loss = (gan_loss(real_scores, True) + gan_loss(fake_scores, False)) / 2

            disc_optimizer.zero_grad()
            disc_scaler.scale(disc_loss).backward()
            disc_scaler.step(disc_optimizer)
            disc_scaler.update()

            # 2. The U-Net is rewarded when the discriminator calls its colours "real".
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                fooled_scores = disc(L, pred_ab)
            adv = gan_loss(fooled_scores, True)
            loss = l1 + gan_weight * adv

            totals["adv"] += adv.item()
            totals["disc"] += disc_loss.item()

        # U-Net step. (Gradients that reach the discriminator here are cleared
        # by its zero_grad() before its next step.)
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        totals["l1"] += l1.item()

    return {name: total / len(loader) for name, total in totals.items()}


# ============================================================
# TRAINING
# ============================================================

def train(loss="l1", epochs=EPOCHS, freeze_epochs=FREEZE_EPOCHS, batch_size=BATCH_SIZE,
          img_size=IMG_SIZE, num_workers=NUM_WORKERS, encoder_weights=ENCODER_WEIGHTS,
          gan_weight=GAN_WEIGHT, out_path=None, device=None):
    if loss not in LOSSES:
        raise ValueError(f"loss must be one of {LOSSES}, got {loss!r}")
    use_gan = loss == "gan"
    device = torch.device(device) if device else get_device()
    torch.manual_seed(SEED)

    # ---- data
    data = get_colorization_datasets(img_size)
    train_loader = DataLoader(data["train"], batch_size=batch_size, shuffle=True,
                              drop_last=True, num_workers=num_workers)
    val_loader = DataLoader(data["val"], batch_size=batch_size, num_workers=num_workers)

    # ---- U-Net and its optimizer
    model = ColorizationUNet(encoder_weights).to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": ENCODER_LR},
        {"params": model.decoder_parameters(), "lr": DECODER_LR},
    ], weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = grad_scaler(enabled=device.type == "cuda")

    # ---- discriminator (GAN only)
    disc = disc_optimizer = disc_scaler = None
    if use_gan:
        disc = PatchDiscriminator().to(device)
        disc_optimizer = torch.optim.Adam(disc.parameters(), lr=DISC_LR, betas=(0.5, 0.999))
        disc_scaler = grad_scaler(enabled=device.type == "cuda")

    out_path = Path(out_path or OUT_PATHS[loss])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path = out_path.with_suffix(".csv")
    print(f"Using {device} | loss: {loss} | {len(data['train'])} train / "
          f"{len(data['val'])} val images | {img_size}px | encoder: {encoder_weights}")

    # ---- epochs
    history = []
    best_psnr = float("-inf")
    for epoch in range(1, epochs + 1):
        start = time.time()
        frozen = epoch <= freeze_epochs
        model.freeze_encoder(frozen)

        losses = train_one_epoch(model, train_loader, optimizer, scaler, device, frozen,
                                 disc, disc_optimizer, disc_scaler, gan_weight)
        val = evaluate_colorization(model, val_loader, device)
        scheduler.step()

        row = {"epoch": epoch, "loss": loss, "encoder_frozen": frozen,
               "train_l1": losses["l1"], "train_adv": losses["adv"], "disc_loss": losses["disc"],
               "val_l1": val["l1"], "val_psnr": val["psnr"], "val_mae": val["mae"],
               "seconds": time.time() - start}
        history.append(row)

        # l1: keep the best-PSNR epoch.  gan: keep the latest epoch.
        save = use_gan or val["psnr"] > best_psnr
        best_psnr = max(best_psnr, val["psnr"])
        if save:
            torch.save({"model_state_dict": model.state_dict(), "img_size": img_size,
                        "loss": loss, "epoch": epoch, "val_psnr": val["psnr"]}, out_path)

        gan_info = f"adv {losses['adv']:.3f} | disc {losses['disc']:.3f} | " if use_gan else ""
        print(f"epoch {epoch:2d}/{epochs} | {'frozen' if frozen else 'full  '} | "
              f"train L1 {losses['l1']:.4f} | {gan_info}val L1 {val['l1']:.4f} | "
              f"PSNR {val['psnr']:.2f} dB | MAE {val['mae']:.2f} | "
              f"{row['seconds']:.0f}s{'  (saved)' if save else ''}", flush=True)

        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            writer.writeheader()
            writer.writerows(history)

    print(f"Saved -> {out_path}  (best val PSNR during training: {best_psnr:.2f} dB)")
    return history

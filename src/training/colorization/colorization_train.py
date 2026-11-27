"""Training loop for the colorization U-Net (src/models/colorization_unet.py).

    Phase 1 (first FREEZE_EPOCHS): the encoder is frozen; only the new layers learn.
    Phase 2 (the rest):            everything learns; the encoder with a 10x smaller lr.

Loss: L1 between predicted and true ab. The weights with the best validation
PSNR are saved to OUT_PATH, and one CSV row per epoch next to it.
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

REPO_ROOT       = Path(__file__).resolve().parents[3]
ENCODER_WEIGHTS = REPO_ROOT / "checkpoints" / "convnext_tiny_448.pt"
OUT_PATH        = REPO_ROOT / "checkpoints" / "colorization_unet.pt"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_one_epoch(model, loader, optimizer, scaler, device, encoder_frozen):
    model.train()
    if encoder_frozen:
        model.encoder.eval()   # also turns off drop path in the frozen encoder

    use_amp = device.type == "cuda"
    total_loss = 0.0
    for L, ab in loader:
        L, ab = L.to(device), ab.to(device)

        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            pred_ab = model(L)
        loss = F.l1_loss(pred_ab.float(), ab)

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()

    return total_loss / len(loader)


def train(epochs=EPOCHS, freeze_epochs=FREEZE_EPOCHS, batch_size=BATCH_SIZE,
          img_size=IMG_SIZE, num_workers=NUM_WORKERS, encoder_weights=ENCODER_WEIGHTS,
          out_path=OUT_PATH, device=None):
    device = torch.device(device) if device else get_device()
    torch.manual_seed(SEED)

    # ---- data
    data = get_colorization_datasets(img_size)
    train_loader = DataLoader(data["train"], batch_size=batch_size, shuffle=True,
                              drop_last=True, num_workers=num_workers)
    val_loader = DataLoader(data["val"], batch_size=batch_size, num_workers=num_workers)

    # ---- model and optimizer
    model = ColorizationUNet(encoder_weights).to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": ENCODER_LR},
        {"params": model.decoder_parameters(), "lr": DECODER_LR},
    ], weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = grad_scaler(enabled=device.type == "cuda")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path = out_path.with_suffix(".csv")
    print(f"Using {device} | {len(data['train'])} train / {len(data['val'])} val images "
          f"| {img_size}px | encoder: {encoder_weights}")

    # ---- epochs
    history = []
    best_psnr = float("-inf")
    for epoch in range(1, epochs + 1):
        start = time.time()
        frozen = epoch <= freeze_epochs
        model.freeze_encoder(frozen)

        train_l1 = train_one_epoch(model, train_loader, optimizer, scaler, device, frozen)
        val = evaluate_colorization(model, val_loader, device)
        scheduler.step()

        row = {"epoch": epoch, "encoder_frozen": frozen, "train_l1": train_l1,
               "val_l1": val["l1"], "val_psnr": val["psnr"], "val_mae": val["mae"],
               "seconds": time.time() - start}
        history.append(row)

        saved = ""
        if val["psnr"] > best_psnr:
            best_psnr = val["psnr"]
            torch.save({"model_state_dict": model.state_dict(), "img_size": img_size,
                        "epoch": epoch, "val_psnr": best_psnr}, out_path)
            saved = "  (saved)"

        print(f"epoch {epoch:2d}/{epochs} | {'frozen' if frozen else 'full  '} | "
              f"train L1 {train_l1:.4f} | val L1 {val['l1']:.4f} | "
              f"PSNR {val['psnr']:.2f} dB | MAE {val['mae']:.2f} | "
              f"{row['seconds']:.0f}s{saved}", flush=True)

        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            writer.writeheader()
            writer.writerows(history)

    print(f"Best val PSNR {best_psnr:.2f} dB -> {out_path}")
    return history

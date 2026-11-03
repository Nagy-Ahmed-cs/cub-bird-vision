import csv
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.training.scratch.scratch_train import ModelEMA


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_amp: bool = True,
    scheduler=None,
    ema: ModelEMA | None = None,
) -> dict:
    """Train the model for one epoch."""

    model.train()

    # Keep BatchNorm statistics fixed for fully frozen layers.
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            if not any(p.requires_grad for p in module.parameters()):
                module.eval()

    use_amp = use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    total_loss = 0.0
    correct = 0
    total = 0

    for batch in loader:
        if isinstance(batch, dict):
            images = batch["image"]
            labels = batch["label"]
        else:
            images, labels = batch

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).long()

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            enabled=use_amp,
        ):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        if scheduler is not None:
            scheduler.step()
        if ema is not None:
            ema.update(model)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += batch_size

    if total == 0:
        raise ValueError("Training DataLoader is empty.")

    return {
        "loss": total_loss / total,
        "accuracy": 100.0 * correct / total,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    tta: bool = False,
) -> dict:
    """Evaluate the model without updating its parameters."""

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for batch in loader:
        if isinstance(batch, dict):
            images = batch["image"]
            labels = batch["label"]
        else:
            images, labels = batch

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).long()

        outputs = model(images)
        if tta:
            outputs = (outputs + model(torch.flip(images, dims=[3]))) / 2
        loss = criterion(outputs, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += batch_size

    if total == 0:
        raise ValueError("Validation DataLoader is empty.")

    return {
        "loss": total_loss / total,
        "accuracy": 100.0 * correct / total,
    }


def build_optimizer(
    model: nn.Module,
    learning_rate: float,
    weight_decay: float,
    head_learning_rate: float | None = None,
) -> torch.optim.Optimizer:
    trainable = [
        (name, p) for name, p in model.named_parameters() if p.requires_grad
    ]

    if not trainable:
        raise ValueError("The model has no trainable parameters.")

    if head_learning_rate is None:
        groups = [{"params": [p for _, p in trainable], "lr": learning_rate}]
    else:
        head = [p for name, p in trainable if name.startswith("fc.")]
        backbone = [p for name, p in trainable if not name.startswith("fc.")]
        groups = [{"params": head, "lr": head_learning_rate}]
        if backbone:
            groups.append({"params": backbone, "lr": learning_rate})

    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    lr_schedule: str,
    epochs: int,
    warmup_epochs: int,
    steps_per_epoch: int,
):
    if lr_schedule == "constant":
        return None
    if lr_schedule != "cosine":
        raise ValueError(f"Unsupported lr_schedule: {lr_schedule}")

    total_steps = epochs * steps_per_epoch
    warmup_steps = warmup_epochs * steps_per_epoch

    def lr_factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    learning_rate: float,
    device: torch.device,
    checkpoint_path: str = "checkpoints/best_model.pt",
    use_amp: bool = True,
    weight_decay: float = 0.0001,
    experiment_name: str = "transfer_learning",
    config: dict | None = None,
    results_dir: str = "outputs/experiments",
    head_learning_rate: float | None = None,
    lr_schedule: str = "constant",
    warmup_epochs: int = 0,
    label_smoothing: float = 0.0,
    ema_decay: float | None = None,
    tta: bool = False,
) -> list[dict]:
    """Train, evaluate, log every epoch, and save the best checkpoint."""

    if epochs < 1:
        raise ValueError("epochs must be at least 1.")

    model = model.to(device)
    config = config or {}

    optimizer = build_optimizer(
        model, learning_rate, weight_decay, head_learning_rate
    )
    scheduler = build_scheduler(
        optimizer, lr_schedule, epochs, warmup_epochs, len(train_loader)
    )
    ema = ModelEMA(model, ema_decay) if ema_decay else None

    train_criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    criterion = nn.CrossEntropyLoss()

    checkpoint = Path(checkpoint_path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)
    csv_path = results_path / f"{experiment_name}.csv"

    fields = [
        "experiment_name",
        "epoch",
        "model",
        "training_mode",
        "learning_rate",
        "weight_decay",
        "batch_size",
        "lr",
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
        "ema_val_loss",
        "ema_val_accuracy",
        "epoch_seconds",
        "elapsed_seconds",
    ]

    best_accuracy = -1.0
    history = []
    start_time = time.perf_counter()

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for epoch in range(1, epochs + 1):
            epoch_start = time.perf_counter()

            train_metrics = train_one_epoch(
                model,
                train_loader,
                train_criterion,
                optimizer,
                device,
                use_amp,
                scheduler,
                ema,
            )

            val_metrics = evaluate(
                model,
                val_loader,
                criterion,
                device,
                tta,
            )
            ema_metrics = (
                evaluate(ema.module, val_loader, criterion, device, tta)
                if ema is not None else None
            )

            # CUDA operations are asynchronous; synchronize for timing.
            if device.type == "cuda":
                torch.cuda.synchronize()

            epoch_seconds = time.perf_counter() - epoch_start
            elapsed_seconds = time.perf_counter() - start_time

            record = {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
            }
            if ema_metrics is not None:
                record["ema_val_loss"] = ema_metrics["loss"]
                record["ema_val_accuracy"] = ema_metrics["accuracy"]
            history.append(record)

            row = {
                "experiment_name": experiment_name,
                **record,
                "model": config.get("model", "resnet18"),
                "training_mode": config.get(
                    "training_mode", "unspecified"
                ),
                "learning_rate": learning_rate,
                "weight_decay": weight_decay,
                "batch_size": config.get("batch_size", ""),
                "lr": optimizer.param_groups[0]["lr"],
                "epoch_seconds": round(epoch_seconds, 2),
                "elapsed_seconds": round(elapsed_seconds, 2),
            }

            writer.writerow(row)
            file.flush()

            message = (
                f"Epoch {epoch}/{epochs} | "
                f"Train Loss: {record['train_loss']:.4f} | "
                f"Train Acc: {record['train_accuracy']:.2f}% | "
                f"Val Loss: {record['val_loss']:.4f} | "
                f"Val Acc: {record['val_accuracy']:.2f}%"
            )
            if ema_metrics is not None:
                message += (
                    f" | EMA Val Loss: {ema_metrics['loss']:.4f} | "
                    f"EMA Val Acc: {ema_metrics['accuracy']:.2f}%"
                )
            print(f"{message} | Time: {epoch_seconds:.1f}s")

            use_ema = (
                ema_metrics is not None
                and ema_metrics["accuracy"] >= val_metrics["accuracy"]
            )
            epoch_accuracy = (
                ema_metrics["accuracy"] if use_ema else val_metrics["accuracy"]
            )

            if epoch_accuracy > best_accuracy:
                best_accuracy = epoch_accuracy
                weights = ema.module if use_ema else model

                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": weights.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_accuracy": best_accuracy,
                        "weights": "ema" if use_ema else "raw",
                        "history": history,
                        "config": config,
                    },
                    checkpoint,
                )

                print(
                    f"  Saved best checkpoint ({'EMA' if use_ema else 'raw'} "
                    f"weights, {best_accuracy:.2f}%): {checkpoint}"
                )

    print(f"Experiment results saved to: {csv_path}")
    return history

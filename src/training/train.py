
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_amp: bool = True,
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
) -> list[dict]:
    """Train, evaluate, log every epoch, and save the best checkpoint."""

    if epochs < 1:
        raise ValueError("epochs must be at least 1.")

    model = model.to(device)
    config = config or {}

    trainable_parameters = [
        p for p in model.parameters() if p.requires_grad
    ]

    if not trainable_parameters:
        raise ValueError("The model has no trainable parameters.")

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=learning_rate,
        weight_decay=weight_decay,
    )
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
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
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
                criterion,
                optimizer,
                device,
                use_amp,
            )

            val_metrics = evaluate(
                model,
                val_loader,
                criterion,
                device,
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
                "epoch_seconds": round(epoch_seconds, 2),
                "elapsed_seconds": round(elapsed_seconds, 2),
            }

            writer.writerow(row)
            file.flush()

            print(
                f"Epoch {epoch}/{epochs} | "
                f"Train Loss: {record['train_loss']:.4f} | "
                f"Train Acc: {record['train_accuracy']:.2f}% | "
                f"Val Loss: {record['val_loss']:.4f} | "
                f"Val Acc: {record['val_accuracy']:.2f}% | "
                f"Time: {epoch_seconds:.1f}s"
            )

            if val_metrics["accuracy"] > best_accuracy:
                best_accuracy = val_metrics["accuracy"]

                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_accuracy": best_accuracy,
                        "history": history,
                        "config": config,
                    },
                    checkpoint,
                )

                print(f"  Saved best checkpoint: {checkpoint}")

    print(f"Experiment results saved to: {csv_path}")
    return history

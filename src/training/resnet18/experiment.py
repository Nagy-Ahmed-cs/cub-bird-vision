
import csv
import json
from pathlib import Path


def load_config(config_path: str) -> dict:
    """Load experiment settings from a JSON file."""
    path = Path(config_path)

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_history_csv(
    history: list[dict],
    output_path: str,
    experiment_name: str,
    config: dict,
) -> None:
    """Save epoch metrics and experiment settings to a CSV file."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "experiment_name",
        "epoch",
        "model",
        "training_mode",
        "learning_rate",
        "batch_size",
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
    ]

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for record in history:
            writer.writerow({
                "experiment_name": experiment_name,
                "epoch": record["epoch"],
                "model": config["model"],
                "training_mode": config["training_mode"],
                "learning_rate": config["learning_rate"],
                "batch_size": config["batch_size"],
                "train_loss": record["train_loss"],
                "train_accuracy": record["train_accuracy"],
                "val_loss": record["val_loss"],
                "val_accuracy": record["val_accuracy"],
            })

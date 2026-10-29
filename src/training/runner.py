
import random

import torch

from src.models.transfer_learning import build_resnet18
from src.training.experiment import load_config
from src.training.train import fit


def set_seed(seed: int) -> None:
    """Set random seeds for reproducible experiments."""
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model_from_config(config: dict) -> torch.nn.Module:
    """Build a model using the supplied experiment configuration."""
    return build_resnet18(
        num_classes=config["num_classes"],
        pretrained=config["pretrained"],
        training_mode=config["training_mode"],
    )


def run_experiment(
    config_path: str,
    train_loader,
    val_loader,
    experiment_name: str = "transfer_learning",
) -> list[dict]:
    """Load configuration and run one training experiment."""
    config = load_config(config_path)
    set_seed(config.get("seed", 42))

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}")
    print(f"Experiment: {experiment_name}")
    print(f"Configuration: {config}")

    model = build_model_from_config(config)

    history = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=config["epochs"],
        learning_rate=config["learning_rate"],
        weight_decay=config.get("weight_decay", 0.0001),
        device=device,
        checkpoint_path=(
            f"{config['checkpoint_dir']}/{experiment_name}.pt"
        ),
        use_amp=config.get("use_amp", True),
        experiment_name=experiment_name,
        config=config,
        results_dir=config["results_dir"],
    )

    return history

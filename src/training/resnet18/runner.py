
import random

import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T

from src.models.transfer_learning import build_resnet18
from src.training.resnet18.experiment import load_config
from src.training.resnet18.train import fit


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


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


def build_dataloaders(config: dict):
    from src.data.cub_data import get_datasets

    # باقي كود بناء الـ DataLoader
    """Build train and validation loaders from the configured CUB dataset."""
    size = config["image_size"]

    augmentation = config.get("augmentation", "default")
    if augmentation == "scratch":
        from src.data.transforms import scratch_train_transforms

        train_transform = scratch_train_transforms(size)
    elif augmentation == "default":
        train_transform = T.Compose([
            T.RandomResizedCrop(size),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    else:
        raise ValueError(f"Unsupported augmentation: {augmentation}")

    eval_transform = T.Compose([
        T.Resize(round(size * 256 / 224)),
        T.CenterCrop(size),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    datasets = get_datasets(
        dedup="train",
        fix_grayscale=True,
        image_transform=train_transform,
        eval_transform=eval_transform,
    )

    use_cuda = torch.cuda.is_available()
    workers = config.get("num_workers", 2)

    train_loader = DataLoader(
        datasets["train"],
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=workers,
        pin_memory=use_cuda,
    )

    val_loader = DataLoader(
        datasets["val"],
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=workers,
        pin_memory=use_cuda,
    )

    print(
        f"Dataset sizes — train: {len(datasets['train'])}, "
        f"validation: {len(datasets['val'])}"
    )

    return train_loader, val_loader


def run_experiment(
    config_path: str,
    train_loader,
    val_loader,
    experiment_name: str = "transfer_learning",
    overrides: dict | None = None,
) -> list[dict]:
    """Run one experiment using supplied data loaders."""
    config = {**load_config(config_path), **(overrides or {})}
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
        head_learning_rate=config.get("head_learning_rate"),
        lr_schedule=config.get("lr_schedule", "constant"),
        warmup_epochs=config.get("warmup_epochs", 0),
        label_smoothing=config.get("label_smoothing", 0.0),
        ema_decay=config.get("ema_decay"),
        tta=config.get("tta", False),
    )

    return history


def run_configured_experiment(
    config_path: str = "configs/transfer_learning.json",
    experiment_name: str = "transfer_learning",
    overrides: dict | None = None,
) -> list[dict]:
    """Build the real dataset loaders and run an experiment.

    overrides replaces config values, e.g. {"epochs": 30}.
    """
    config = {**load_config(config_path), **(overrides or {})}
    set_seed(config.get("seed", 42))

    train_loader, val_loader = build_dataloaders(config)

    return run_experiment(
        config_path=config_path,
        train_loader=train_loader,
        val_loader=val_loader,
        experiment_name=experiment_name,
        overrides=overrides,
    )


if __name__ == "__main__":
    run_configured_experiment()

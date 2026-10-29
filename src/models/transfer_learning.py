
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def build_resnet18(
    num_classes: int = 200,
    pretrained: bool = True,
    training_mode: str = "feature_extraction",
) -> nn.Module:
    """
    Build a ResNet18 model for bird species classification.

    training_mode:
        - feature_extraction: train the final classification layer only.
        - fine_tune_layer4: train layer4 and the classification layer.
        - fine_tune_all: train the entire network.
    """
    if training_mode not in {
        "feature_extraction",
        "fine_tune_layer4",
        "fine_tune_all",
    }:
        raise ValueError(f"Unsupported training mode: {training_mode}")

    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)

    # Freeze the backbone initially.
    for param in model.parameters():
        param.requires_grad = False

    # Replace the original 1000-class ImageNet head with our 200-class head.
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    # Fine-tuning options.
    if training_mode == "fine_tune_layer4":
        for param in model.layer4.parameters():
            param.requires_grad = True

    elif training_mode == "fine_tune_all":
        for param in model.parameters():
            param.requires_grad = True

    return model

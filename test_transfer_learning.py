
import torch
from src.models.transfer_learning import build_resnet18

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

for mode in [
    "feature_extraction",
    "fine_tune_layer4",
    "fine_tune_all",
]:
    model = build_resnet18(
        num_classes=200,
        pretrained=True,
        training_mode=mode,
    ).to(device)

    trainable = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    model.eval()
    images = torch.randn(2, 3, 224, 224, device=device)

    with torch.no_grad():
        output = model(images)

    print(
        f"{mode}: output={tuple(output.shape)}, "
        f"trainable={trainable:,}"
    )

    del model, images, output

if device.type == "cuda":
    torch.cuda.empty_cache()

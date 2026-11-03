
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.transfer_learning import build_resnet18
from src.training.resnet18.train import fit

# Small synthetic dataset: this is only a pipeline test.
images = torch.randn(8, 3, 224, 224)
labels = torch.randint(0, 200, (8,))

dataset = TensorDataset(images, labels)
loader = DataLoader(dataset, batch_size=2)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

model = build_resnet18(
    num_classes=200,
    pretrained=False,
    training_mode="feature_extraction",
)

history = fit(
    model=model,
    train_loader=loader,
    val_loader=loader,
    epochs=1,
    learning_rate=0.001,
    device=device,
    checkpoint_path="checkpoints/test_model.pt",
)

print("History:", history)
print("Pipeline test completed.")

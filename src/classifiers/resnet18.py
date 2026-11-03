"""ResNet-18 transfer learning: the team's baseline, behind the same interface
as the other classifiers.

Training runs the team's code unchanged (src/training/resnet18/runner.py ->
src/training/resnet18/train.py); this class adds loading a checkpoint saved by it,
evaluating on a split, and predicting.

    from src.classifiers.resnet18 import ResNet18Classifier

    ResNet18Classifier().train("configs/transfer_learning.json", "transfer_learning")

    clf = ResNet18Classifier(weights="checkpoints/transfer_learning.pt")
    clf.predict("bird.jpg", top_k=3)
    clf.evaluate("test")
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset_builder
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms as T

from src.data.cub_data import get_datasets, load_config
from src.evaluation.metrics import evaluate
from src.models.transfer_learning import build_resnet18
from src.training.resnet18.runner import IMAGENET_MEAN, IMAGENET_STD, run_configured_experiment

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = "configs/transfer_learning.json"
EVAL_BATCH_SIZE = 32


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def dataset_config():
    """The dataset config with an absolute cache_dir, so any working
    directory (e.g. a notebook) finds the same cached data."""
    cfg = load_config()
    cfg["dataset"]["cache_dir"] = str(REPO_ROOT / cfg["dataset"]["cache_dir"])
    return cfg


def eval_transforms(size):
    """The eval transform from src/training/resnet18/runner.py."""
    return T.Compose([
        T.Resize(round(size * 256 / 224)),
        T.CenterCrop(size),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class ResNet18Classifier:
    """Train ResNet-18 with the team's runner, or load a checkpoint saved by
    src/training/resnet18/train.py:fit and predict species."""

    def __init__(self, weights=None, device=None):
        self.device = torch.device(device) if device else get_device()
        self.model = None
        self.config = {}
        self._class_names = None
        if weights is not None:
            self.load(weights)

    @property
    def gradcam_layer(self):
        return self.model.layer4

    @property
    def img_size(self):
        return self.config.get("image_size", 224)

    def train(self, config_path=DEFAULT_CONFIG, experiment_name="transfer_learning", **overrides):
        """Run the team's experiment; saves {checkpoint_dir}/{experiment_name}.pt.

        Keyword overrides (epochs, batch_size, num_workers, ...) replace config values.
        """
        return run_configured_experiment(config_path, experiment_name, overrides)

    def load(self, path):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.config = checkpoint.get("config") or {}

        self.model = build_resnet18(
            num_classes=self.config.get("num_classes", 200),
            pretrained=False,
            training_mode=self.config.get("training_mode", "feature_extraction"),
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def _check_ready(self):
        if self.model is None:
            raise RuntimeError("No weights: pass weights=<path>.")

    @property
    def class_names(self):
        if self._class_names is None:
            d = dataset_config()["dataset"]
            builder = load_dataset_builder(d["train"], cache_dir=d["cache_dir"])
            self._class_names = builder.info.features["label"].names
        return self._class_names

    def evaluate(self, split="test", tta=False, batch_size=EVAL_BATCH_SIZE, num_workers=2):
        """Metrics on a dataset split ("train", "val" or "test"), in fp32 like
        the team's evaluate()."""
        self._check_ready()
        tfms = eval_transforms(self.img_size)
        dataset = get_datasets(
            dedup="train", image_transform=tfms, eval_transform=tfms, cfg=dataset_config(),
        )[split]
        loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers,
                            pin_memory=self.device.type == "cuda",
                            persistent_workers=num_workers > 0)
        return evaluate(self.model, loader, self.device, tta=tta)

    def preprocess(self, image):
        """A path or PIL image -> the normalized eval tensor."""
        image = image if isinstance(image, Image.Image) else Image.open(image)
        return eval_transforms(self.img_size)(image.convert("RGB"))

    @torch.inference_mode()
    def predict(self, images, top_k=1):
        """Predict species for a path or PIL image, or a list of them.

        Returns the top_k guesses as a list of
        {"label": int, "species": str, "confidence": float} dicts, best first.
        For a list of images, returns one such list per image.
        """
        self._check_ready()
        self.model.eval()

        single = not isinstance(images, (list, tuple))
        items = [images] if single else images
        tensors = [self.preprocess(item) for item in items]

        results = []
        for i in range(0, len(tensors), EVAL_BATCH_SIZE):
            x = torch.stack(tensors[i:i + EVAL_BATCH_SIZE]).to(self.device)
            probs, labels = F.softmax(self.model(x), dim=1).topk(top_k, dim=1)
            for image_probs, image_labels in zip(probs.tolist(), labels.tolist()):
                results.append([
                    {
                        "label": label,
                        "species": self.class_names[label],
                        "confidence": prob,
                    }
                    for prob, label in zip(image_probs, image_labels)
                ])

        return results[0] if single else results

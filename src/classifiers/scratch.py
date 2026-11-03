"""The CNN trained from scratch: train it, or plug in weights and predict.

Run everything from the repo root:

    from src.classifiers.scratch import ScratchCUBClassifier

    clf = ScratchCUBClassifier()
    clf.train(epochs=300)                # saves to checkpoints/ as it goes

    clf = ScratchCUBClassifier(weights="checkpoints/cub_resnet_raw.pth")
    clf.predict("bird.jpg", top_k=3)     # [{"label", "species", "confidence"}, ...]
    clf.evaluate("test")                 # {"loss", "top1", "top5", ...}

Model: src/models/scratch_cnn.py. Training loop: src/training/scratch/scratch_train.py.
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset_builder
from PIL import Image
from torch.utils.data import DataLoader

from src.data.cub_data import get_datasets, load_config
from src.data.transforms import scratch_eval_transforms, scratch_train_transforms
from src.evaluation.metrics import evaluate
from src.models.scratch_cnn import CUBResNet
from src.training.scratch import scratch_train
from src.training.scratch.scratch_train import (
    BATCH_SIZE, DROPOUT, EPOCHS, EVAL_BATCH_SIZE, IMG_SIZE, LAYERS, NUM_CLASSES,
    NUM_WORKERS, OUT_PATH, OUT_PATH_RAW, SEED, WEIGHT_DECAY,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_TFMS = scratch_train_transforms(IMG_SIZE)
EVAL_TFMS = scratch_eval_transforms(IMG_SIZE)


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def dataset_config():
    """The dataset config with an absolute cache_dir, so any working
    directory (e.g. a notebook) finds the same cached data."""
    cfg = load_config()
    cfg["dataset"]["cache_dir"] = str(REPO_ROOT / cfg["dataset"]["cache_dir"])
    return cfg


class ScratchCUBClassifier:
    """Train the CNN, or plug in ready weights, and predict bird species.

    `weights` is a path to a saved state_dict. train() starts from those
    weights if given, otherwise from random init. `device` defaults to MPS.
    """

    def __init__(self, weights=None, device=None):
        self.device = torch.device(device) if device else get_device()

        torch.manual_seed(SEED)
        self.model = CUBResNet(
            num_classes=NUM_CLASSES, layers=LAYERS, dropout=DROPOUT
        ).to(self.device)

        self.ready = False
        self._class_names = None

        if weights is not None:
            self.load(weights)

    @property
    def gradcam_layer(self):
        return self.model.stage4

    def load(self, path):
        """Load a state_dict from `path` into the model."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        state_dict = torch.load(path, map_location=self.device, weights_only=True)

        # Handle checkpoints saved from DistributedDataParallel
        state_dict = {
            key.removeprefix("module."): value
            for key, value in state_dict.items()
        }

        self.model.load_state_dict(state_dict)
        self.model.eval()
        self.ready = True

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)

    @property
    def class_names(self):
        if self._class_names is None:
            d = dataset_config()["dataset"]
            builder = load_dataset_builder(d["train"], cache_dir=d["cache_dir"])
            self._class_names = builder.info.features["label"].names
        return self._class_names

    def _datasets(self):
        return get_datasets(
            dedup="train",
            image_transform=TRAIN_TFMS,
            eval_transform=EVAL_TFMS,
            cfg=dataset_config(),
        )

    def _loader(self, dataset, batch_size, num_workers, train=False):
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=train,
            drop_last=train,
            num_workers=num_workers,
            pin_memory=self.device.type == "cuda",
            persistent_workers=num_workers > 0,
        )

    def _check_ready(self):
        if not self.ready:
            raise RuntimeError(
                "No weights: pass weights=<path> or call train() first."
            )

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    def train(self, epochs=EPOCHS, batch_size=BATCH_SIZE, peak_lr=None,
              num_workers=NUM_WORKERS, out_path=OUT_PATH,
              out_path_raw=OUT_PATH_RAW, weight_decay=WEIGHT_DECAY):
        """Train (see src/training/scratch/scratch_train.py), keeping the EMA weights.

        Returns one dict of metrics per epoch.
        """
        ds = self._datasets()
        train_loader = self._loader(
            ds["train"], batch_size, num_workers, train=True
        )
        val_loader = self._loader(ds["val"], EVAL_BATCH_SIZE, num_workers)

        history = scratch_train.train(
            self.model, train_loader, val_loader, self.device,
            epochs=epochs, batch_size=batch_size, peak_lr=peak_lr,
            out_path=out_path, out_path_raw=out_path_raw, weight_decay=weight_decay,
        )
        self.ready = True
        return history

    # --------------------------------------------------------
    # INFERENCE
    # --------------------------------------------------------

    def evaluate(self, split="test", tta=False, batch_size=EVAL_BATCH_SIZE,
                 num_workers=2):
        """Metrics on a dataset split ("train", "val" or "test")."""
        self._check_ready()
        dataset = self._datasets()[split]
        loader = self._loader(dataset, batch_size, num_workers)
        return evaluate(self.model, loader, self.device, tta=tta)

    def preprocess(self, image):
        """A path or PIL image -> the normalized eval tensor."""
        image = image if isinstance(image, Image.Image) else Image.open(image)
        return EVAL_TFMS(image.convert("RGB"))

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

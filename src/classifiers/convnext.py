"""ConvNeXt-Tiny (ImageNet-22k pretrained) fine-tuned on CUB-200.

Run everything from the repo root:

    from src.classifiers.convnext import ConvNeXtCUBClassifier

    clf = ConvNeXtCUBClassifier()
    clf.train(mode="fine_tune_all", epochs=30)   # saves to checkpoints/ as it goes

    clf = ConvNeXtCUBClassifier(weights="checkpoints/convnext_tiny_448.pt")
    clf.predict("bird.jpg", top_k=3)     # [{"label", "species", "confidence"}, ...]
    clf.evaluate("test", tta=True)       # {"loss", "top1", "top5", ...}

Model: src/models/convnext.py. Training loop and modes: src/training/convnext/convnext_train.py.
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset_builder
from PIL import Image
from torch.utils.data import DataLoader

from src.data.cub_data import get_datasets, load_config
from src.data.transforms import convnext_eval_transforms, convnext_train_transforms
from src.evaluation.metrics import evaluate
from src.models.convnext import build_convnext
from src.training.convnext import convnext_train
from src.training.convnext.convnext_train import (
    BACKBONE_LR, BATCH_SIZE, CROP_SCALE, DROP_PATH, EPOCHS, EVAL_BATCH_SIZE, HEAD_LR,
    HEAD_ONLY_EPOCHS, IMG_SIZE, MODEL_NAME, NUM_CLASSES, NUM_WORKERS, OUT_PATH, SEED,
    WEIGHT_DECAY, to_input,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def get_device():
    # CUDA first: this model is meant to train on a GPU. MPS works for evaluation.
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


class ConvNeXtCUBClassifier:
    """Fine-tune ConvNeXt on CUB, or plug in trained weights, and predict species.

    `weights` is a checkpoint saved by save() (or the Kaggle notebook). Its
    model name and image size override the arguments, so a checkpoint is
    always rebuilt and evaluated the way it was trained. Without weights the
    model starts from the pretrained ImageNet weights.
    """

    def __init__(self, weights=None, device=None, model_name=MODEL_NAME,
                 img_size=IMG_SIZE):
        self.device = torch.device(device) if device else get_device()
        self.model_name = model_name
        self.img_size = img_size
        self.mode = None

        checkpoint = self._read_checkpoint(weights) if weights is not None else None
        if checkpoint is not None:
            self.model_name = checkpoint.get("model_name", model_name)
            self.img_size = checkpoint.get("img_size", img_size)
            self.mode = checkpoint.get("mode")

        torch.manual_seed(SEED)
        # No need to download the ImageNet weights when loading trained ones.
        self.model = build_convnext(
            self.model_name, NUM_CLASSES, DROP_PATH, pretrained=checkpoint is None,
        ).to(self.device)
        if self.device.type == "cuda":
            self.model = self.model.to(memory_format=torch.channels_last)

        self.ready = False
        self._class_names = None

        if checkpoint is not None:
            self._load_state(checkpoint["model_state_dict"])

    @property
    def gradcam_layer(self):
        return self.model.stages[-1]

    def _read_checkpoint(self, path):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        # A bare state_dict has no metadata: wrap it so both formats load.
        if "model_state_dict" not in checkpoint:
            checkpoint = {"model_state_dict": checkpoint}
        return checkpoint

    def _load_state(self, state_dict):
        # Handle checkpoints saved from DataParallel / DistributedDataParallel
        state_dict = {
            key.removeprefix("module."): value
            for key, value in state_dict.items()
        }
        self.model.load_state_dict(state_dict)
        self.model.eval()
        self.ready = True

    def load(self, path):
        """Load weights from `path` into the current model."""
        self._load_state(self._read_checkpoint(path)["model_state_dict"])

    def _checkpoint_info(self):
        return {"model_name": self.model_name, "img_size": self.img_size, "mode": self.mode}

    def save(self, path, **extra):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            **self._checkpoint_info(),
            **extra,
        }, path)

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
            image_transform=convnext_train_transforms(self.img_size, CROP_SCALE),
            eval_transform=convnext_eval_transforms(self.img_size),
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

    def train(self, mode="fine_tune_all", epochs=EPOCHS,
              head_only_epochs=HEAD_ONLY_EPOCHS, batch_size=BATCH_SIZE,
              num_workers=NUM_WORKERS, out_path=OUT_PATH, head_lr=HEAD_LR,
              backbone_lr=BACKBONE_LR, weight_decay=WEIGHT_DECAY):
        """Train in `mode` (see src/training/convnext/convnext_train.py), keeping the
        best-on-val weights. Returns one dict of metrics per epoch.
        """
        convnext_train.phases_for(mode, epochs, head_only_epochs)   # fail fast on a bad mode
        self.mode = mode

        ds = self._datasets()
        train_loader = self._loader(
            ds["train"], batch_size, num_workers, train=True
        )
        val_loader = self._loader(ds["val"], EVAL_BATCH_SIZE, num_workers)

        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        history = convnext_train.train(
            self.model, train_loader, val_loader, self.device,
            mode=mode, epochs=epochs, head_only_epochs=head_only_epochs,
            out_path=out_path, checkpoint_info=self._checkpoint_info(),
            head_lr=head_lr, backbone_lr=backbone_lr, weight_decay=weight_decay,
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
        return evaluate(self.model, loader, self.device, tta=tta, amp=True)

    def preprocess(self, image):
        """A path or PIL image -> the normalized eval tensor."""
        image = image if isinstance(image, Image.Image) else Image.open(image)
        return convnext_eval_transforms(self.img_size)(image.convert("RGB"))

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
            x = to_input(torch.stack(tensors[i:i + EVAL_BATCH_SIZE]), self.device)
            probs, labels = F.softmax(self.model(x).float(), dim=1).topk(top_k, dim=1)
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

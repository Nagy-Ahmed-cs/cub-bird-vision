# CUB-Bird-Vision

A multimodal deep learning project using the CUB-200-2011 dataset
for bird species classification, image colorization, and image
captioning.

## Project Goals

- Classify bird species from images.
- Explore image colorization using deep learning.
- Generate natural-language captions for bird images.
- Compare a CNN trained from scratch with transfer learning.
- Track experiments, tune hyperparameters, and explain predictions.

## Dataset

The project specification recommends CUB-200-2011 with captions,
available through Hugging Face:

- Training split: `Multimodal-Fatima/CUB_train`
- Test split: `Multimodal-Fatima/CUB_test`

The dataset contains 200 bird species. Coordinate dataset loading,
label mapping, preprocessing, and the validation split with the
team's data-pipeline owner before training.

Never use the test split to fit the model or select hyperparameters.

## Technologies

- Python
- PyTorch and torchvision
- Matplotlib
- Hugging Face Datasets
- An experiment-tracking tool to be selected by the team

## Environment Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install project dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

If `requirements.txt` is not yet available, install dependencies
only after confirming the team's chosen versions and tracking tool.

To verify PyTorch and CUDA:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not available')"
```

## Project Structure

```text
cub-bird-vision/
├── configs/                     # dataset settings + ResNet-18 experiment settings
├── notebooks/                   # experiments only (EDA, scratch vs. transfer)
├── src/
│   ├── data/
│   │   ├── cub_data.py          # CUB loading, dedup, grayscale fix, fixed val split
│   │   └── transforms.py        # scratch CNN and ConvNeXt transforms
│   ├── models/                  # network definitions only
│   │   ├── scratch_cnn.py       #   CUBResNet, trained from scratch
│   │   ├── convnext.py          #   ConvNeXt from timm
│   │   └── transfer_learning.py #   ResNet-18
│   ├── training/                # one training loop per model
│   │   ├── scratch/                     #   scratch_train.py: SGD, CutMix/MixUp, EMA; search.py
│   │   ├── convnext/                    #   convnext_train.py: AdamW, head/backbone LRs, modes; search.py
│   │   ├── hparam_search.py             #   grid/random search shared by scratch and convnext
│   │   └── resnet18/                    #   ResNet-18 + grid/random search
│   │       └── train.py, runner.py, experiment.py, search.py
│   ├── classifiers/             # what the CLI uses: train / load / evaluate / predict
│   │   ├── scratch.py           #   ScratchCUBClassifier
│   │   ├── convnext.py          #   ConvNeXtCUBClassifier
│   │   └── resnet18.py          #   ResNet18Classifier
│   ├── evaluation/metrics.py    # top-1, top-5, per-class accuracy, report
│   ├── visualization/           # training curves, Grad-CAM
│   └── cli.py                   # command line entry point
├── checkpoints/                 # trained weights (not committed)
├── outputs/                     # figures and logs
├── requirements.txt
└── README.md
```

## Training and Inference

Run everything from the repository root. Trained weights go in
`checkpoints/` (download them from the team's Google Drive):

| Model | Weights |
| --- | --- |
| CNN from scratch | `checkpoints/cub_resnet.pth` (EMA) or `checkpoints/cub_resnet_raw.pth` |
| ConvNeXt-T | `checkpoints/convnext_tiny_448.pt` |
| ResNet-18 | `checkpoints/transfer_learning.pt` |

```bash
# Train
python -m src.cli train --model scratch --epochs 300
python -m src.cli train --model convnext --mode fine_tune_all --epochs 30
python -m src.cli train --model resnet18 --config configs/transfer_learning.json
# ResNet-18 with the scratch CNN's recipe (warmup + cosine, head LR 10x backbone,
# label smoothing, EMA, flip TTA on val, scratch augmentation): 77.4% test top-1
python -m src.cli train --model resnet18 --config configs/fine_tune_all_plus.json --name resnet18_plus

# Grid or random hyperparameter search. The best trial is copied to the
# model's default checkpoint (the old one is kept, renamed with a timestamp);
# pass --no-promote to skip that.
python -m src.cli search --model resnet18 --config configs/transfer_learning.json --method grid
python -m src.cli search --model resnet18 --method random --max-trials 3
python -m src.cli search --model convnext --method grid --epochs 5
python -m src.cli search --model scratch --method random --max-trials 3 --epochs 30

# Evaluate on the test split (top-1, top-5, mean class accuracy, hardest classes)
python -m src.cli evaluate --model convnext --tta

# Predict, and explain with Grad-CAM (heatmaps saved to outputs/gradcam/)
python -m src.cli predict --model convnext --image path/to/bird.jpg --top-k 3
python -m src.cli predict-random --model convnext --count 5   # random test images vs. true labels
python -m src.cli gradcam --model convnext --image path/to/bird.jpg

# Plot training curves from a CSV log
python -m src.cli plot --csv checkpoints/convnext_tiny_448.csv

# Colorization (Task 2.1): U-Net whose encoder is the trained ConvNeXt
# (needs checkpoints/convnext_tiny_448.pt; saves checkpoints/colorization_unet.pt + .csv log)
python -m src.cli train --task colorization --epochs 20 --freeze-epochs 3
python -m src.cli train --task colorization --epochs 20 --freeze-epochs 3 --loss gan   # L1 + PatchGAN -> checkpoints/colorization_unet_gan.pt
python -m src.cli evaluate --task colorization --split test          # L1, PSNR, MAE
python -m src.cli predict --task colorization --image path/to/bird.jpg   # -> outputs/colorization/
python -m src.cli predict-random --task colorization --count 6           # gray | colorized | truth grid

# Captioning (Task 2.2): frozen ConvNeXt (14x14 stage-4 grid) + 4-layer Transformer decoder.
# The first run caches the ConvNeXt features in data/caption_features/ (~3.5 GB fp16);
# caption cleaning and vocabulary: src/data/captions.py, flaws they fix: notebooks/caption_audit.ipynb
python -m src.cli train --task captioning --epochs 30            # -> checkpoints/caption_transformer.pt + .csv log
python -m src.cli evaluate --task captioning --split test        # BLEU-1..4, ROUGE-L, CIDEr, vs. a fixed-caption baseline
python -m src.cli predict --task captioning --image path/to/bird.jpg --beam-size 3
python -m src.cli predict-random --task captioning --count 6     # -> outputs/captioning/test_random.png
# Benchmark: BLIP (pretrained, zero-shot) on the same test split with the same metrics
python -m src.cli benchmark --task captioning --model blip-base --split test
python -m src.cli benchmark --task captioning --model blip-base --split test --prompt "this bird has"
```

`--model` is `scratch`, `convnext` or `resnet18`. `--weights` overrides the
default checkpoint, and `--device` the default device. ConvNeXt modes:
`feature_extraction`, `fine_tune_last_stage`, `fine_tune_all`, `two_stage`.

## Experiment Reproducibility

Record configurations, random seeds, validation metrics, training
duration, and checkpoint references for every experiment. Use the
same data split and metrics when comparing models.

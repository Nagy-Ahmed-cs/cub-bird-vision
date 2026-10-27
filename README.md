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

The structure below is the planned organization; files will be
added incrementally as implementation progresses.

```text
cub-bird-vision/
├── configs/                  # Experiment configurations
├── notebooks/                # Exploration and experiments only
├── src/
│   ├── data/                 # Dataset loading and transforms
│   ├── models/               # CNN and pretrained encoders
│   ├── training/              # Training and tuning routines
│   ├── evaluation/            # Metrics and model comparison
│   ├── visualization/         # Curves and Grad-CAM
│   └── cli.py                 # Training and inference entry point
├── outputs/                  # Local outputs; not committed
├── TRANSFER_LEARNING_PLAN.txt
├── requirements.txt
└── README.md
```

## Milestone 1: Classification and Encoder Training

The first milestone covers EDA, classification, and encoder training.

Planned classification work:

1. Train a CNN from scratch as a baseline (team task).
2. Train a pretrained model using transfer learning.
3. Compare feature extraction and fine-tuning.
4. Perform both Grid Search and Random Search on a selected
   hyperparameter subset and compare their results.
5. Track experiments and visualize training/validation curves.
6. Use Grad-CAM to explain correct and incorrect predictions.
7. Evaluate using multiple classification metrics.

The transfer-learning implementation and exact commands will be
documented here as the code becomes available.

## Training and Inference

The final project must provide a Python command-line interface.
The exact commands will be added after the CLI and configuration
files have been implemented. Do not treat planned commands as
working commands until they have been tested.

## Experiment Reproducibility

Record configurations, random seeds, validation metrics, training
duration, and checkpoint references for every experiment. Use the
same data split and metrics when comparing models.

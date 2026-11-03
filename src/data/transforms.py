"""Image transforms for the scratch CNN and ConvNeXt.

(ResNet-18 builds its own in src/training/resnet18/runner.py.)
"""

from torchvision import transforms as T

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


# ============================================================
# SCRATCH CNN
# ============================================================

def scratch_train_transforms(img_size):
    return T.Compose([
        T.RandomResizedCrop(img_size, scale=(0.35, 1.0)),
        T.RandomHorizontalFlip(),
        T.TrivialAugmentWide(),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
        T.RandomErasing(p=0.1),
    ])


def scratch_eval_transforms(img_size):
    return T.Compose([
        T.Resize(int(img_size / 0.875)),   # 256 for 224
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


# ============================================================
# CONVNEXT
# ============================================================

def convnext_train_transforms(img_size, crop_scale=(0.6, 1.0)):
    return T.Compose([
        T.RandomResizedCrop(img_size, scale=crop_scale),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
        T.RandomErasing(p=0.15, scale=(0.02, 0.15)),
    ])


def convnext_eval_transforms(img_size):
    return T.Compose([
        T.Resize(round(img_size * 256 / 224)),   # 512 for 448
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])

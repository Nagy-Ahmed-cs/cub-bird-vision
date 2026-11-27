"""U-Net for colorization (Task 2.1), with our CUB-trained ConvNeXt-T as the encoder.

Input: L (1 x H x W). Output: ab (2 x H x W) in [-1, 1]. H and W must be
multiples of 32. Shapes for a 256 x 256 input:

    encoder (ConvNeXt-T)              decoder (new)
    stage 1   96 x 64 x 64  --------> up3   96 x 64 x 64
    stage 2  192 x 32 x 32  --------> up2  192 x 32 x 32
    stage 3  384 x 16 x 16  --------> up1  384 x 16 x 16
    stage 4  768 x  8 x  8  (bottleneck, feeds up1)

    L branch (new)
    full_res  32 x 256 x 256 -------> up5   32 x 256 x 256 -> head -> ab
    half_res  64 x 128 x 128 -------> up4   64 x 128 x 128

The arrows are the skip connections: each up block upsamples what comes from
below and concatenates the encoder features of the same size.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.transforms import MEAN, STD
from src.models.convnext import build_convnext

CONVNEXT_NAME = "convnext_tiny.fb_in22k_ft_in1k"


class ConvNeXtEncoder(nn.Module):
    """ConvNeXt-T without its classification head. Returns the output of each stage.

    weights: path to our CUB classifier checkpoint (checkpoints/convnext_tiny_448.pt).
             None builds the same network with random weights, which is what we
             want when a full U-Net checkpoint is loaded right after.
    """

    def __init__(self, weights=None):
        super().__init__()
        model_name, state_dict = CONVNEXT_NAME, None
        if weights is not None:
            checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
            model_name = checkpoint.get("model_name", CONVNEXT_NAME)
            state_dict = checkpoint.get("model_state_dict", checkpoint)
            state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}

        convnext = build_convnext(model_name, num_classes=200, drop_path=0.1, pretrained=False)
        if state_dict is not None:
            convnext.load_state_dict(state_dict)

        # Keep the stem and the 4 stages. The head (pool, norm, linear) is dropped.
        self.stem = convnext.stem
        self.stages = convnext.stages

        # The same normalization the classifier was trained with.
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, L):
        x = L.repeat(1, 3, 1, 1)           # 1 channel -> 3 identical channels (gray RGB)
        x = (x - self.mean) / self.std     # ImageNet normalization
        x = self.stem(x)

        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features                    # sizes H/4, H/8, H/16, H/32


def conv_bn_relu(in_channels, out_channels, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class UpBlock(nn.Module):
    """Upsample x2, concatenate the skip features, then two 3x3 conv-BN-ReLU."""

    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.convs = nn.Sequential(
            conv_bn_relu(in_channels + skip_channels, out_channels),
            conv_bn_relu(out_channels, out_channels),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.convs(x)


class ColorizationUNet(nn.Module):

    def __init__(self, encoder_weights=None):
        super().__init__()
        self.encoder = ConvNeXtEncoder(encoder_weights)

        # The encoder's stem jumps straight to H/4, so these two small layers
        # give the last up blocks sharp, full-resolution edges from L.
        self.full_res = conv_bn_relu(1, 32)              # 32 @ H
        self.half_res = conv_bn_relu(32, 64, stride=2)   # 64 @ H/2

        self.up1 = UpBlock(768, 384, 384)   # -> H/16
        self.up2 = UpBlock(384, 192, 192)   # -> H/8
        self.up3 = UpBlock(192, 96, 96)     # -> H/4
        self.up4 = UpBlock(96, 64, 64)      # -> H/2
        self.up5 = UpBlock(64, 32, 32)      # -> H
        self.head = nn.Conv2d(32, 2, kernel_size=1)

    def forward(self, L):
        stage1, stage2, stage3, stage4 = self.encoder(L)
        full = self.full_res(L)
        half = self.half_res(full)

        x = self.up1(stage4, stage3)
        x = self.up2(x, stage2)
        x = self.up3(x, stage1)
        x = self.up4(x, half)
        x = self.up5(x, full)
        return torch.tanh(self.head(x))     # ab, in [-1, 1]

    def decoder_parameters(self):
        """Every parameter that is not part of the encoder (all trained from scratch)."""
        return [p for name, p in self.named_parameters() if not name.startswith("encoder.")]

    def freeze_encoder(self, frozen):
        for p in self.encoder.parameters():
            p.requires_grad = not frozen

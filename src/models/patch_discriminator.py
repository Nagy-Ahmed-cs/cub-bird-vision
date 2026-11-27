"""PatchGAN discriminator for the GAN colorization loss (Isola et al., Pix2Pix, CVPR 2017).

Input: the grayscale L and a colouring ab, stacked into 3 x H x W.
Output: a grid of real/fake scores (logits), one per image patch. For a
256 x 256 input the grid is 30 x 30, and each score looks at a 70 x 70 patch.

Judging patches instead of the whole image makes it focus on local colour
and texture ("do these feathers look real?"), and it stays small and fast.
"""

import torch
import torch.nn as nn


def down(in_channels, out_channels, stride=2, norm=True):
    layers = [nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=stride, padding=1,
                        bias=not norm)]
    if norm:
        layers.append(nn.BatchNorm2d(out_channels))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return nn.Sequential(*layers)


class PatchDiscriminator(nn.Module):

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            down(3, 64, norm=False),          # 64  x 128 x 128
            down(64, 128),                    # 128 x  64 x  64
            down(128, 256),                   # 256 x  32 x  32
            down(256, 512, stride=1),         # 512 x  31 x  31
            nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1),   # 1 x 30 x 30 scores
        )

    def forward(self, L, ab):
        return self.net(torch.cat([L, ab], dim=1))

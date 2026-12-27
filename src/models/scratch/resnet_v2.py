"""
Pre-activation ResNet-18 / ResNet-34 ("ResNet v2", He et al., 2016) - trained from scratch.
Official improved version of ResNet by the same authors.

Paper
-----
    He, Zhang, Ren, Sun: Identity Mappings in Deep Residual Networks (2016)
    https://arxiv.org/abs/1603.05027

What changes compared to ResNet v1 (resnet.py)
----------------------------------------------
    v1 block:  conv -> BN -> ReLU -> conv -> BN -> (+ x) -> ReLU
    v2 block:  BN -> ReLU -> conv -> BN -> ReLU -> conv -> (+ x)       ("pre-activation")

    In v2 nothing comes after the "+ x", so the shortcut is a clean identity path through the
    whole network. The paper shows this helps mostly for very deep networks
    (ImageNet top-1 error: ResNet-200 21.8% -> 20.7%, ResNet-152 only 21.3% -> 21.1%).
    For our ResNet-18 the effect is unknown -> we test it as an experiment (v1 vs v2).

Architecture
------------
    Same stages, channels and number of blocks as resnet.py. Because the blocks end without
    BN/ReLU, one extra BN -> ReLU is added after the last stage, before GAP (as in the paper).

    preact_resnet18: ~11.2M parameters, preact_resnet34: ~21.3M parameters (with 21 outputs)

Usage
-----
    from src.models.resnet_v2 import preact_resnet18, preact_resnet34

    model = preact_resnet18()
    logits = model(images)             # images: [B, 3, H, W] -> logits: [B, 21]

    For Grad-CAM: use model.stage4.

Quick check:  python -m src.models.resnet_v2
"""

import torch.nn as nn

from src.models.common import NUM_CLASSES, IN_CHANNELS, quick_check
from src.models.scratch.resnet import STAGE_CHANNELS, BLOCKS_RESNET18, BLOCKS_RESNET34


class PreActBasicBlock(nn.Module):
    """BN -> ReLU -> conv 3x3 -> BN -> ReLU -> conv 3x3 -> (+ shortcut)"""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.relu = nn.ReLU()

        # 1x1 conv only when the shape changes (no BN here: the next block starts with BN)
        self.changes_shape = (stride != 1 or in_channels != out_channels)
        if self.changes_shape:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)

    def forward(self, x):
        out = self.bn1(x)
        out = self.relu(out)

        if self.changes_shape:
            identity = self.shortcut(out)   # 1x1 conv after the first BN -> ReLU (as in the paper's code)
        else:
            identity = x                    # clean identity path

        out = self.conv1(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv2(out)

        out = out + identity         # nothing after the addition
        return out


class PreActResNet(nn.Module):

    def __init__(self, blocks_per_stage, num_classes=NUM_CLASSES):
        super().__init__()
        # stem (same as v1)
        self.conv1 = nn.Conv2d(IN_CHANNELS, STAGE_CHANNELS[0], kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(STAGE_CHANNELS[0])
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.stage1 = self.make_stage(STAGE_CHANNELS[0], STAGE_CHANNELS[0], blocks_per_stage[0], first_stride=1)
        self.stage2 = self.make_stage(STAGE_CHANNELS[0], STAGE_CHANNELS[1], blocks_per_stage[1], first_stride=2)
        self.stage3 = self.make_stage(STAGE_CHANNELS[1], STAGE_CHANNELS[2], blocks_per_stage[2], first_stride=2)
        self.stage4 = self.make_stage(STAGE_CHANNELS[2], STAGE_CHANNELS[3], blocks_per_stage[3], first_stride=2)

        self.bn_final = nn.BatchNorm2d(STAGE_CHANNELS[3])   # extra BN -> ReLU before GAP
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(STAGE_CHANNELS[3], num_classes)

    def make_stage(self, in_channels, out_channels, n_blocks, first_stride):
        blocks = []
        blocks.append(PreActBasicBlock(in_channels, out_channels, stride=first_stride))
        for i in range(n_blocks - 1):
            blocks.append(PreActBasicBlock(out_channels, out_channels, stride=1))
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)          # [B, 64, 56, 56]

        x = self.stage1(x)           # [B, 64, 56, 56]
        x = self.stage2(x)           # [B, 128, 28, 28]
        x = self.stage3(x)           # [B, 256, 14, 14]
        x = self.stage4(x)           # [B, 512, 7, 7]

        x = self.bn_final(x)
        x = self.relu(x)

        x = self.gap(x)              # [B, 512, 1, 1]
        x = x.view(x.shape[0], -1)   # [B, 512]
        x = self.fc(x)               # [B, 21]
        return x


def preact_resnet18(num_classes=NUM_CLASSES):
    return PreActResNet(BLOCKS_RESNET18, num_classes)


def preact_resnet34(num_classes=NUM_CLASSES):
    return PreActResNet(BLOCKS_RESNET34, num_classes)


if __name__ == "__main__":
    quick_check(preact_resnet18())
    quick_check(preact_resnet34())
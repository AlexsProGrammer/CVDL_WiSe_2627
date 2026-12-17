"""
ResNet-18 / ResNet-34 (He et al., 2015) - CNN with skip connections, trained from scratch.

Original paper
--------------
    He, Zhang, Ren, Sun: Deep Residual Learning for Image Recognition (2015)
    https://arxiv.org/abs/1512.03385

Main idea
---------
    Very deep plain CNNs train worse than shallow ones. ResNet adds a "shortcut":
        output = ReLU( F(x) + x )
    The layers only have to learn the difference F(x) to the input, and the gradient can flow
    directly through the "+ x". This makes deep networks trainable.
    BatchNorm after every conv, and Global Average Pooling (GAP) instead of big FC layers.

Architecture
------------
    input [B, 3, 224, 224]
    stem:    conv 7x7, 64, stride 2 -> BN -> ReLU -> maxpool 3x3/2   -> [B, 64, 56, 56]
    stage 1: BasicBlocks, 64 channels                               -> [B, 64, 56, 56]
    stage 2: BasicBlocks, 128 channels, first block stride 2        -> [B, 128, 28, 28]
    stage 3: BasicBlocks, 256 channels, first block stride 2        -> [B, 256, 14, 14]
    stage 4: BasicBlocks, 512 channels, first block stride 2        -> [B, 512, 7, 7]
    GAP -> [B, 512] -> FC -> [B, 21]

    BasicBlock:  conv 3x3 -> BN -> ReLU -> conv 3x3 -> BN -> (+ shortcut) -> ReLU
    Number of blocks per stage:  ResNet-18: [2, 2, 2, 2]   ResNet-34: [3, 4, 6, 3]

    ResNet-18: ~11.2M parameters, ResNet-34: ~21.3M parameters (with 21 outputs)

Our changes compared to the paper
---------------------------------
    - 21 outputs instead of 1000
    - otherwise the same as the paper (option B shortcuts: 1x1 conv when the shape changes)

Usage
-----
    from src.models.resnet import resnet18, resnet34

    model = resnet18()                 # or resnet34()
    logits = model(images)             # images: [B, 3, H, W] -> logits: [B, 21]

    For Grad-CAM: use model.stage4 (the last conv stage).

Quick check:  python -m src.models.resnet
"""

import torch.nn as nn

from src.models.common import NUM_CLASSES, IN_CHANNELS, quick_check

# ---------------------------------------------------------------------------
# Parameters (all from the paper)
# ---------------------------------------------------------------------------
STAGE_CHANNELS = [64, 128, 256, 512]
BLOCKS_RESNET18 = [2, 2, 2, 2]
BLOCKS_RESNET34 = [3, 4, 6, 3]


class BasicBlock(nn.Module):
    """conv 3x3 -> BN -> ReLU -> conv 3x3 -> BN -> (+ shortcut) -> ReLU"""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        # (bias=False because BatchNorm right after the conv has its own bias)

        # If the block changes the size (stride 2) or the number of channels,
        # x cannot be added directly -> a 1x1 conv brings x to the right shape.
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()   # just returns x

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + identity         # the skip connection
        out = self.relu(out)
        return out


class ResNet(nn.Module):

    def __init__(self, blocks_per_stage, num_classes=NUM_CLASSES):
        super().__init__()
        # stem
        self.conv1 = nn.Conv2d(IN_CHANNELS, STAGE_CHANNELS[0], kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(STAGE_CHANNELS[0])
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # 4 stages; stage 1 keeps the size, stages 2-4 halve it in their first block
        self.stage1 = self.make_stage(STAGE_CHANNELS[0], STAGE_CHANNELS[0], blocks_per_stage[0], first_stride=1)
        self.stage2 = self.make_stage(STAGE_CHANNELS[0], STAGE_CHANNELS[1], blocks_per_stage[1], first_stride=2)
        self.stage3 = self.make_stage(STAGE_CHANNELS[1], STAGE_CHANNELS[2], blocks_per_stage[2], first_stride=2)
        self.stage4 = self.make_stage(STAGE_CHANNELS[2], STAGE_CHANNELS[3], blocks_per_stage[3], first_stride=2)

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(STAGE_CHANNELS[3], num_classes)

    def make_stage(self, in_channels, out_channels, n_blocks, first_stride):
        blocks = []
        blocks.append(BasicBlock(in_channels, out_channels, stride=first_stride))
        for i in range(n_blocks - 1):
            blocks.append(BasicBlock(out_channels, out_channels, stride=1))
        return nn.Sequential(*blocks)   # runs the blocks one after another

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)          # [B, 64, 56, 56]

        x = self.stage1(x)           # [B, 64, 56, 56]
        x = self.stage2(x)           # [B, 128, 28, 28]
        x = self.stage3(x)           # [B, 256, 14, 14]
        x = self.stage4(x)           # [B, 512, 7, 7]

        x = self.gap(x)              # [B, 512, 1, 1]
        x = x.view(x.shape[0], -1)   # [B, 512]
        x = self.fc(x)               # [B, 21]
        return x


def resnet18(num_classes=NUM_CLASSES):
    return ResNet(BLOCKS_RESNET18, num_classes)


def resnet34(num_classes=NUM_CLASSES):
    return ResNet(BLOCKS_RESNET34, num_classes)


if __name__ == "__main__":
    quick_check(resnet18())
    quick_check(resnet34())
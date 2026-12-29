"""
ConvNeXt (Liu et al., 2022) - a "modernized" ResNet that borrows design ideas from Vision Transformers,
trained from scratch.

Original paper
--------------
    Liu, Mao, Wu, Feichtenhofer, Darrell, Xie: A ConvNet for the 2020s (CVPR 2022)
    https://arxiv.org/abs/2201.03545

Reference code
--------------
    Official PyTorch code (MIT license, Copyright (c) Meta Platforms, Inc. and affiliates):
    https://github.com/facebookresearch/ConvNeXt/blob/main/models/convnext.py
    Our version follows it closely, but without the timm library and written step by step.

Main idea
---------
    The authors start from ResNet-50 and change it step by step (Figure 2 of the paper):
        - stage ratio 3:3:9:3 instead of 3:4:6:3
        - "patchify" stem: one 4x4 conv with stride 4 (like the patches of a Vision Transformer)
        - depthwise conv (ResNeXt idea) + inverted bottleneck (hidden layer 4x wider)
        - large 7x7 kernels (like the 7x7 attention windows of Swin Transformer)
        - GELU instead of ReLU, LayerNorm instead of BatchNorm, fewer norms and activations
        - separate downsampling layers between the stages
    Result: a pure CNN that is as good as Swin Transformer on ImageNet.

Architecture
------------
    input [B, 3, 224, 224]
    stem:      conv 4x4, stride 4 -> LayerNorm                       -> [B, C1, 56, 56]
    stage 1:   ConvNeXt blocks, C1 channels                          -> [B, C1, 56, 56]
    down 2:    LayerNorm -> conv 2x2, stride 2                       -> [B, C2, 28, 28]
    stage 2:   ConvNeXt blocks, C2 channels                          -> [B, C2, 28, 28]
    down 3:    LayerNorm -> conv 2x2, stride 2                       -> [B, C3, 14, 14]
    stage 3:   ConvNeXt blocks, C3 channels                          -> [B, C3, 14, 14]
    down 4:    LayerNorm -> conv 2x2, stride 2                       -> [B, C4, 7, 7]
    stage 4:   ConvNeXt blocks, C4 channels                          -> [B, C4, 7, 7]
    GAP -> LayerNorm -> FC                                           -> [B, 21]

    ConvNeXt block:
        depthwise conv 7x7 -> LayerNorm -> 1x1 conv (C -> 4C) -> GELU -> 1x1 conv (4C -> C)
        -> layer scale (multiply by a learned small number per channel) -> (+ x)

    Sizes:
        convnext_tiny  (paper):           channels [96, 192, 384, 768], blocks [3, 3, 9, 3]   ~27.8M parameters
        convnext_atto  (ConvNeXt V2 paper, Woo et al. 2023, smallest size):
                                          channels [40, 80, 160, 320],  blocks [2, 2, 6, 2]   ~3.4M parameters

Why two sizes
-------------
    ConvNeXt-T was trained on 1.28M ImageNet images for 300 epochs with heavy augmentation.
    Our dataset is much smaller, so the 28M-parameter Tiny model will probably overfit.
    Atto keeps exactly the same block design, only fewer channels and blocks, so it is a
    fair "same architecture, smaller size" comparison. We try both and compare.

Our changes compared to the paper
---------------------------------
    - 21 outputs instead of 1000
    - no timm library: LayerNorm, stochastic depth and weight init written by hand
    - otherwise the same as the official code

Usage
-----
    from src.models.convnext import convnext_tiny, convnext_atto

    model = convnext_atto()            # or convnext_tiny()
    logits = model(images)             # images: [B, 3, H, W] -> logits: [B, 21]

    For Grad-CAM: use model.stages[3] (the last stage).

Quick check:  python -m src.models.convnext
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.common import NUM_CLASSES, IN_CHANNELS, quick_check

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
CHANNELS_TINY = [96, 192, 384, 768]     # ConvNeXt-T, Section 3 of the paper
BLOCKS_TINY = [3, 3, 9, 3]
CHANNELS_ATTO = [40, 80, 160, 320]      # ConvNeXt-Atto, ConvNeXt V2 paper (Woo et al. 2023)
BLOCKS_ATTO = [2, 2, 6, 2]

KERNEL_SIZE = 7             # large depthwise kernel (Section 2.5 of the paper)
EXPANSION = 4               # inverted bottleneck: hidden layer is 4x wider (Section 2.4)
STEM_PATCH = 4              # "patchify" stem: 4x4 conv, stride 4 (Section 2.2)
LN_EPS = 1e-6               # as in the official code
LAYER_SCALE_INIT = 1e-6     # every block starts with an almost-zero contribution -> stable training from scratch
DROP_PATH_RATE = 0.1        # stochastic depth for ConvNeXt-T on ImageNet-1K (Appendix A.1 of the paper)
INIT_STD = 0.02             # weights start from a truncated normal distribution with std 0.02 (official code)


def drop_path(x, drop_rate, training):
    """
    Stochastic depth: during training, for every image in the batch, the residual branch is
    dropped with probability drop_rate. Kept outputs are divided by (1 - drop_rate).
    At test time nothing is dropped.
    """
    if not training or drop_rate == 0.0:
        return x
    keep_prob = 1.0 - drop_rate
    random_tensor = torch.rand(x.shape[0], 1, 1, 1, device=x.device)
    keep_mask = (random_tensor < keep_prob).float()
    return x / keep_prob * keep_mask


class LayerNormChannelsFirst(nn.Module):
    """
    LayerNorm for feature maps of shape [B, C, H, W].
    nn.LayerNorm normalizes the LAST dimension, but here the channels are dimension 1,
    so we compute mean and variance over the channels by hand (same as the official code).
    """

    def __init__(self, channels, eps=LN_EPS):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)                     # [B, 1, H, W]
        var = ((x - mean) ** 2).mean(dim=1, keepdim=True)      # [B, 1, H, W]
        x = (x - mean) / torch.sqrt(var + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x


class ConvNeXtBlock(nn.Module):
    """
    dwconv 7x7 -> LayerNorm -> Linear (C -> 4C) -> GELU -> Linear (4C -> C) -> layer scale -> (+ x)

    The two 1x1 convs are written as nn.Linear on a [B, H, W, C] tensor (same maths, a bit faster,
    as in the official code). That is why we permute the dimensions in forward().
    """

    def __init__(self, channels, drop_rate):
        super().__init__()
        self.drop_rate = drop_rate
        self.dwconv = nn.Conv2d(channels, channels, kernel_size=KERNEL_SIZE, padding=KERNEL_SIZE // 2,
                                groups=channels)       # depthwise: every channel has its own 7x7 filter
        self.norm = nn.LayerNorm(channels, eps=LN_EPS)  # works on the last dim = channels after permute
        self.pwconv1 = nn.Linear(channels, EXPANSION * channels)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(EXPANSION * channels, channels)
        self.gamma = nn.Parameter(LAYER_SCALE_INIT * torch.ones(channels))   # layer scale

    def forward(self, x):
        identity = x

        out = self.dwconv(x)
        out = out.permute(0, 2, 3, 1)    # [B, C, H, W] -> [B, H, W, C]
        out = self.norm(out)
        out = self.pwconv1(out)          # [B, H, W, 4C]
        out = self.act(out)
        out = self.pwconv2(out)          # [B, H, W, C]
        out = self.gamma * out
        out = out.permute(0, 3, 1, 2)    # [B, H, W, C] -> [B, C, H, W]

        out = drop_path(out, self.drop_rate, self.training)
        out = out + identity             # the skip connection
        return out


class ConvNeXt(nn.Module):

    def __init__(self, channels, blocks_per_stage, num_classes=NUM_CLASSES, drop_path_rate=DROP_PATH_RATE):
        super().__init__()

        # stem + 3 downsampling layers (one before every stage)
        self.downsample_layers = nn.ModuleList()
        stem = nn.Sequential(
            nn.Conv2d(IN_CHANNELS, channels[0], kernel_size=STEM_PATCH, stride=STEM_PATCH),
            LayerNormChannelsFirst(channels[0]),
        )
        self.downsample_layers.append(stem)
        for i in range(3):
            downsample = nn.Sequential(
                LayerNormChannelsFirst(channels[i]),
                nn.Conv2d(channels[i], channels[i + 1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample)

        # drop rate grows linearly from 0 (first block) to drop_path_rate (last block)
        total_blocks = sum(blocks_per_stage)
        block_index = 0

        # 4 stages
        self.stages = nn.ModuleList()
        for i in range(4):
            blocks = []
            for j in range(blocks_per_stage[i]):
                if total_blocks > 1:
                    drop_rate = drop_path_rate * block_index / (total_blocks - 1)
                else:
                    drop_rate = 0.0
                blocks.append(ConvNeXtBlock(channels[i], drop_rate))
                block_index += 1
            self.stages.append(nn.Sequential(*blocks))

        self.norm = nn.LayerNorm(channels[-1], eps=LN_EPS)   # final norm after GAP
        self.fc = nn.Linear(channels[-1], num_classes)

        self.init_weights()

    def init_weights(self):
        """Truncated normal (std 0.02) for all conv and linear weights, zeros for biases (official code)."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=INIT_STD)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
        # after the loop: [B, C4, 7, 7]

        x = x.mean(dim=[2, 3])       # global average pooling -> [B, C4]
        x = self.norm(x)
        x = self.fc(x)               # [B, 21]
        return x


def convnext_tiny(num_classes=NUM_CLASSES):
    return ConvNeXt(CHANNELS_TINY, BLOCKS_TINY, num_classes)


def convnext_atto(num_classes=NUM_CLASSES):
    return ConvNeXt(CHANNELS_ATTO, BLOCKS_ATTO, num_classes)


if __name__ == "__main__":
    quick_check(convnext_atto())
    quick_check(convnext_tiny())

"""
EfficientNet-B0 (Tan & Le, 2019) - mobile-size CNN found by architecture search, trained from scratch.

Original paper
--------------
    Tan, Le: EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks (ICML 2019)
    https://arxiv.org/abs/1905.11946

Reference code
--------------
    Official TensorFlow code (Apache 2.0 license):
    https://github.com/tensorflow/tpu/tree/master/models/official/efficientnet
    The block table and all settings below are taken from efficientnet_builder.py and
    efficientnet_model.py there, and rewritten by us in plain PyTorch.

Main idea
---------
    1. Compound scaling: instead of making a network only deeper (ResNet-18 -> 34) or only
       wider, scale depth, width and input resolution together with fixed ratios
       (depth = 1.2^phi, width = 1.1^phi, resolution = 1.15^phi). B0 is the base network (phi = 0),
       B1..B7 are the scaled-up versions. We use B0, because its input size 224 matches our pipeline.
    2. The building block is MBConv (Mobile Inverted Bottleneck, from MobileNetV2) + Squeeze-and-Excitation:
           1x1 conv "expand" (channels x6) -> BN -> SiLU
           kxk depthwise conv (every channel filtered on its own) -> BN -> SiLU
           Squeeze-and-Excitation (the block learns a weight 0..1 for every channel)
           1x1 conv "project" back to few channels -> BN          (no activation here)
           (+ x) if input and output have the same shape
    Depthwise convs are very cheap, so the network is accurate with few parameters.

Architecture (Table 1 of the paper)
-----------------------------------
    input [B, 3, 224, 224]
    stem:    conv 3x3, 32, stride 2 -> BN -> SiLU                    -> [B, 32, 112, 112]
    stage 1: 1x MBConv1, k3x3,  16 channels                          -> [B, 16, 112, 112]
    stage 2: 2x MBConv6, k3x3,  24 channels, first block stride 2    -> [B, 24, 56, 56]
    stage 3: 2x MBConv6, k5x5,  40 channels, first block stride 2    -> [B, 40, 28, 28]
    stage 4: 3x MBConv6, k3x3,  80 channels, first block stride 2    -> [B, 80, 14, 14]
    stage 5: 3x MBConv6, k5x5, 112 channels                          -> [B, 112, 14, 14]
    stage 6: 4x MBConv6, k5x5, 192 channels, first block stride 2    -> [B, 192, 7, 7]
    stage 7: 1x MBConv6, k3x3, 320 channels                          -> [B, 320, 7, 7]
    head:    conv 1x1, 1280 -> BN -> SiLU -> GAP -> dropout -> FC    -> [B, 21]

    (MBConv1 / MBConv6 = expand ratio 1 / 6)

    ~4.0M parameters with 21 outputs (5.3M in the paper with 1000 outputs).

Our changes compared to the paper
---------------------------------
    - 21 outputs instead of 1000
    - otherwise the same as the official code (SiLU = "swish", stochastic depth, dropout 0.2)

Usage
-----
    from src.models.efficientnet import efficientnet_b0

    model = efficientnet_b0()
    logits = model(images)             # images: [B, 3, H, W] -> logits: [B, 21]

    For Grad-CAM: use model.head_conv (the last conv layer).

Quick check:  python -m src.models.efficientnet
"""

import torch
import torch.nn as nn

from src.models.common import NUM_CLASSES, IN_CHANNELS, quick_check

# ---------------------------------------------------------------------------
# Parameters (all from the official code, efficientnet_builder.py)
# ---------------------------------------------------------------------------
STEM_CHANNELS = 32
HEAD_CHANNELS = 1280

# One row per stage: (number of blocks, kernel size, stride of the first block, expand ratio, output channels)
STAGES_B0 = [
    (1, 3, 1, 1, 16),
    (2, 3, 2, 6, 24),
    (2, 5, 2, 6, 40),
    (3, 3, 2, 6, 80),
    (3, 5, 1, 6, 112),
    (4, 5, 2, 6, 192),
    (1, 3, 1, 6, 320),
]

SE_RATIO = 0.25            # squeeze-and-excitation: squeeze to 25% of the block INPUT channels
DROPOUT_RATE = 0.2         # dropout before the last FC layer (B0)
DROP_CONNECT_RATE = 0.2    # stochastic depth: the last block is skipped 20% of the time in training,
                           # earlier blocks less often (rate grows linearly with the block number)
BN_MOMENTUM = 0.01         # TF uses momentum 0.99 = PyTorch momentum 0.01 (PyTorch counts it the other way round)
BN_EPS = 1e-3              # as in the official code


def drop_connect(x, drop_rate, training):
    """
    Stochastic depth: during training, for every image in the batch, the whole residual branch
    is dropped with probability drop_rate (then only the shortcut "+ x" is left).
    The kept outputs are divided by (1 - drop_rate), so the average output stays the same.
    At test time nothing is dropped.
    """
    if not training or drop_rate == 0.0:
        return x
    keep_prob = 1.0 - drop_rate
    # one random number per image: shape [B, 1, 1, 1]
    random_tensor = torch.rand(x.shape[0], 1, 1, 1, device=x.device)
    keep_mask = (random_tensor < keep_prob).float()   # 1 = keep, 0 = drop
    return x / keep_prob * keep_mask


class SqueezeExcitation(nn.Module):
    """
    Squeeze-and-Excitation (Hu et al., 2018):
        GAP -> [B, C, 1, 1] -> 1x1 conv (C -> reduced) -> SiLU -> 1x1 conv (reduced -> C) -> sigmoid
    The result is one weight between 0 and 1 per channel; the feature map is multiplied by it.
    """

    def __init__(self, channels, reduced_channels):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.reduce = nn.Conv2d(channels, reduced_channels, kernel_size=1)
        self.act = nn.SiLU()
        self.expand = nn.Conv2d(reduced_channels, channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        weights = self.gap(x)
        weights = self.reduce(weights)
        weights = self.act(weights)
        weights = self.expand(weights)
        weights = self.sigmoid(weights)    # [B, C, 1, 1], values in (0, 1)
        return x * weights


class MBConvBlock(nn.Module):
    """
    expand 1x1 -> BN -> SiLU -> depthwise kxk -> BN -> SiLU -> SE -> project 1x1 -> BN -> (+ x)
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride, expand_ratio, drop_rate):
        super().__init__()
        self.drop_rate = drop_rate
        hidden_channels = in_channels * expand_ratio

        # 1. expand (skipped for MBConv1, because then hidden = in)
        if expand_ratio != 1:
            self.expand_conv = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False)
            self.expand_bn = nn.BatchNorm2d(hidden_channels, momentum=BN_MOMENTUM, eps=BN_EPS)
        else:
            self.expand_conv = None

        # 2. depthwise conv: groups=hidden_channels -> every channel has its own kxk filter
        #    padding = kernel_size // 2 keeps the size (stride 1) or halves it (stride 2)
        self.depthwise_conv = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=kernel_size,
                                        stride=stride, padding=kernel_size // 2,
                                        groups=hidden_channels, bias=False)
        self.depthwise_bn = nn.BatchNorm2d(hidden_channels, momentum=BN_MOMENTUM, eps=BN_EPS)

        # 3. squeeze-and-excitation (reduced size is computed from the block INPUT channels, as in the official code)
        reduced_channels = max(1, int(in_channels * SE_RATIO))
        self.se = SqueezeExcitation(hidden_channels, reduced_channels)

        # 4. project back to out_channels (no activation: "linear bottleneck")
        self.project_conv = nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False)
        self.project_bn = nn.BatchNorm2d(out_channels, momentum=BN_MOMENTUM, eps=BN_EPS)

        self.act = nn.SiLU()

        # skip connection only if the shape does not change
        self.use_skip = (stride == 1 and in_channels == out_channels)

    def forward(self, x):
        out = x
        if self.expand_conv is not None:
            out = self.expand_conv(out)
            out = self.expand_bn(out)
            out = self.act(out)

        out = self.depthwise_conv(out)
        out = self.depthwise_bn(out)
        out = self.act(out)

        out = self.se(out)

        out = self.project_conv(out)
        out = self.project_bn(out)

        if self.use_skip:
            out = drop_connect(out, self.drop_rate, self.training)
            out = out + x            # the skip connection
        return out


class EfficientNet(nn.Module):

    def __init__(self, stages, num_classes=NUM_CLASSES):
        super().__init__()
        # stem
        self.stem_conv = nn.Conv2d(IN_CHANNELS, STEM_CHANNELS, kernel_size=3, stride=2, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(STEM_CHANNELS, momentum=BN_MOMENTUM, eps=BN_EPS)
        self.act = nn.SiLU()

        # count all blocks first, because the drop rate grows with the block number
        total_blocks = 0
        for stage in stages:
            total_blocks += stage[0]

        # build all MBConv blocks, stage by stage
        blocks = []
        in_channels = STEM_CHANNELS
        block_index = 0
        for n_blocks, kernel_size, first_stride, expand_ratio, out_channels in stages:
            for i in range(n_blocks):
                if i == 0:
                    stride = first_stride      # only the first block of a stage changes the size
                else:
                    stride = 1
                drop_rate = DROP_CONNECT_RATE * block_index / total_blocks
                blocks.append(MBConvBlock(in_channels, out_channels, kernel_size, stride, expand_ratio, drop_rate))
                in_channels = out_channels
                block_index += 1
        self.blocks = nn.Sequential(*blocks)

        # head
        self.head_conv = nn.Conv2d(in_channels, HEAD_CHANNELS, kernel_size=1, bias=False)
        self.head_bn = nn.BatchNorm2d(HEAD_CHANNELS, momentum=BN_MOMENTUM, eps=BN_EPS)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(DROPOUT_RATE)
        self.fc = nn.Linear(HEAD_CHANNELS, num_classes)

    def forward(self, x):
        x = self.stem_conv(x)
        x = self.stem_bn(x)
        x = self.act(x)              # [B, 32, 112, 112]

        x = self.blocks(x)           # [B, 320, 7, 7]

        x = self.head_conv(x)
        x = self.head_bn(x)
        x = self.act(x)              # [B, 1280, 7, 7]

        x = self.gap(x)              # [B, 1280, 1, 1]
        x = x.view(x.shape[0], -1)   # [B, 1280]
        x = self.dropout(x)
        x = self.fc(x)               # [B, 21]
        return x


def efficientnet_b0(num_classes=NUM_CLASSES):
    return EfficientNet(STAGES_B0, num_classes)


if __name__ == "__main__":
    quick_check(efficientnet_b0())

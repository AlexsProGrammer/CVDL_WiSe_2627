"""
AlexNet (Krizhevsky, Sutskever, Hinton, 2012) - the CNN that won ImageNet 2012.
Implemented as in the original 2012 paper.

Original paper
--------------
    Krizhevsky, Sutskever, Hinton: ImageNet Classification with Deep Convolutional Neural Networks (NeurIPS 2012)
    https://proceedings.neurips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf

What was new compared to LeNet
------------------------------
    - ReLU instead of tanh (trains much faster)
    - overlapping max pooling (3x3 windows, stride 2)
    - local response normalization (LRN) after conv1 and conv2
    - dropout in the first two fully connected layers (against overfitting)
    - much deeper and wider: 5 conv layers, 2 FC layers with 4096 units

Architecture (Section 3.5 and Figure 2 of the paper)
----------------------------------------------------
    input [B, 3, 224, 224]
    conv1 11x11, 96,  stride 4  -> ReLU -> LRN -> maxpool 3x3/2   -> [B, 96, 27, 27]
    conv2 5x5,   256, 2 groups  -> ReLU -> LRN -> maxpool 3x3/2   -> [B, 256, 13, 13]
    conv3 3x3,   384            -> ReLU                           -> [B, 384, 13, 13]
    conv4 3x3,   384, 2 groups  -> ReLU                           -> [B, 384, 13, 13]
    conv5 3x3,   256, 2 groups  -> ReLU -> maxpool 3x3/2          -> [B, 256, 6, 6]
    flatten -> [B, 9216]
    dropout -> FC 4096 -> ReLU -> dropout -> FC 4096 -> ReLU -> FC 21

    ~57M parameters (with 1000 outputs: 60,965,224 - the well-known AlexNet number),
    about 96% of them in the 3 FC layers.

    "2 groups": in 2012 the network was split over 2 GPUs. conv2, conv4 and conv5 only see the
    channels from their own GPU. groups=2 does exactly this on one GPU, so the network is the same.

Our changes compared to the paper
---------------------------------
    - 21 outputs instead of 1000
    - padding=2 in conv1, so a 224x224 input gives 55x55 like in the paper
      (the paper says 224, but the numbers only work out with 227 or with padding)
    - AdaptiveAvgPool2d((6, 6)) before flatten, so other input sizes also work (no effect for 224x224)

Later single-GPU variant (NOT used here)
----------------------------------------
    Krizhevsky: One weird trick for parallelizing convolutional neural networks (2014)
    https://arxiv.org/abs/1404.5997
    One "tower" instead of two, 64/192/384/384/256 filters. The paper is about training faster on
    several GPUs; its top-1 error (42.3%) is slightly worse than the 2012 single model (40.7%).
    (torchvision's alexnet is close to this variant, but uses 64/192/384/256/256 filters.)

Usage
-----
    from src.models.alexnet import AlexNet

    model = AlexNet()
    logits = model(images)             # images: [B, 3, H, W] -> logits: [B, 21]

Quick check:  python -m src.models.alexnet
"""

import torch.nn as nn

from src.models.common import NUM_CLASSES, IN_CHANNELS, quick_check

# ---------------------------------------------------------------------------
# Parameters (all from the 2012 paper)
# ---------------------------------------------------------------------------
CONV_CHANNELS = [96, 256, 384, 384, 256]
N_GROUPS = 2            # the 2 GPUs of the paper
FC_SIZE = 4096
DROPOUT = 0.5
FEATURE_MAP_SIZE = 6    # size of the last feature map for a 224x224 input

# Local response normalization, Section 3.3: k = 2, n = 5, alpha = 1e-4, beta = 0.75
# PyTorch divides alpha by n internally, so we pass alpha * n to get the paper's formula.
LRN_SIZE = 5
LRN_ALPHA = 1e-4 * LRN_SIZE
LRN_BETA = 0.75
LRN_K = 2.0


class AlexNet(nn.Module):

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.conv1 = nn.Conv2d(IN_CHANNELS, CONV_CHANNELS[0], kernel_size=11, stride=4, padding=2)
        self.conv2 = nn.Conv2d(CONV_CHANNELS[0], CONV_CHANNELS[1], kernel_size=5, padding=2, groups=N_GROUPS)
        self.conv3 = nn.Conv2d(CONV_CHANNELS[1], CONV_CHANNELS[2], kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(CONV_CHANNELS[2], CONV_CHANNELS[3], kernel_size=3, padding=1, groups=N_GROUPS)
        self.conv5 = nn.Conv2d(CONV_CHANNELS[3], CONV_CHANNELS[4], kernel_size=3, padding=1, groups=N_GROUPS)

        self.relu = nn.ReLU()
        self.lrn = nn.LocalResponseNorm(size=LRN_SIZE, alpha=LRN_ALPHA, beta=LRN_BETA, k=LRN_K)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2)   # overlapping pooling

        self.avgpool = nn.AdaptiveAvgPool2d((FEATURE_MAP_SIZE, FEATURE_MAP_SIZE))
        flat_size = CONV_CHANNELS[4] * FEATURE_MAP_SIZE * FEATURE_MAP_SIZE   # 256 * 6 * 6 = 9216

        self.dropout = nn.Dropout(DROPOUT)
        self.fc1 = nn.Linear(flat_size, FC_SIZE)
        self.fc2 = nn.Linear(FC_SIZE, FC_SIZE)
        self.fc3 = nn.Linear(FC_SIZE, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.lrn(x)
        x = self.pool(x)             # [B, 96, 27, 27]

        x = self.conv2(x)
        x = self.relu(x)
        x = self.lrn(x)
        x = self.pool(x)             # [B, 256, 13, 13]

        x = self.conv3(x)
        x = self.relu(x)             # [B, 384, 13, 13]

        x = self.conv4(x)
        x = self.relu(x)             # [B, 384, 13, 13]

        x = self.conv5(x)
        x = self.relu(x)
        x = self.pool(x)             # [B, 256, 6, 6]

        x = self.avgpool(x)
        x = x.view(x.shape[0], -1)   # [B, 9216]

        x = self.dropout(x)
        x = self.fc1(x)
        x = self.relu(x)

        x = self.dropout(x)
        x = self.fc2(x)
        x = self.relu(x)

        x = self.fc3(x)              # [B, 21]
        return x


if __name__ == "__main__":
    quick_check(AlexNet())
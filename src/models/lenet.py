"""
LeNet-5 (LeCun et al., 1998) - the first successful CNN.

Original paper
--------------
    LeCun, Bottou, Bengio, Haffner: Gradient-Based Learning Applied to Document Recognition (1998)
    http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf

Architecture (as in the paper)
------------------------------
    C1: conv 5x5, 6 filters, no padding  -> tanh
    S2: average pooling 2x2
    C3: conv 5x5, 16 filters             -> tanh
    S4: average pooling 2x2
    F5: fully connected 120              -> tanh
    F6: fully connected 84               -> tanh
    output: fully connected

    Shapes for our input:
    input [B, 3, 224, 224]
    C1 -> [B, 6, 220, 220]   S2 -> [B, 6, 110, 110]
    C3 -> [B, 16, 106, 106]  S4 -> [B, 16, 53, 53]
    flatten -> [B, 44944] -> F5 [B, 120] -> F6 [B, 84] -> output [B, 21]

    ~5.4M parameters (most of them in F5, because our images are much bigger than 32x32).

Our changes compared to the paper
---------------------------------
    - 3 input channels (RGB) instead of 1 (grayscale)
    - 21 outputs instead of 10 digits
    - input 224x224 instead of 32x32 -> the flatten layer gets bigger
    - C3 is connected to all 6 channels of S2 (the paper used a hand-designed partial connection table)
    - plain Linear output layer instead of the paper's RBF output units
    We keep tanh and average pooling like in the paper, so the step to AlexNet (ReLU + max pooling)
    is a clear, separate change.

Usage
-----
    from src.models.lenet import LeNet5

    model = LeNet5()                   # or LeNet5(image_size=128)
    logits = model(images)             # images: [B, 3, image_size, image_size] -> logits: [B, 21]

Quick check:  python -m src.models.lenet
"""

import torch.nn as nn

from src.models.common import NUM_CLASSES, IN_CHANNELS, IMAGE_SIZE, quick_check

# ---------------------------------------------------------------------------
# Parameters (all from the paper)
# ---------------------------------------------------------------------------
CONV_CHANNELS = [6, 16]
KERNEL_SIZE = 5
FC_SIZES = [120, 84]


class LeNet5(nn.Module):

    def __init__(self, num_classes=NUM_CLASSES, image_size=IMAGE_SIZE):
        super().__init__()
        self.conv1 = nn.Conv2d(IN_CHANNELS, CONV_CHANNELS[0], kernel_size=KERNEL_SIZE)   # no padding
        self.conv2 = nn.Conv2d(CONV_CHANNELS[0], CONV_CHANNELS[1], kernel_size=KERNEL_SIZE)
        self.pool = nn.AvgPool2d(kernel_size=2)
        self.tanh = nn.Tanh()

        # size after each conv without padding: size - (kernel - 1); after each pool: size // 2
        size = image_size
        size = (size - (KERNEL_SIZE - 1)) // 2   # after conv1 + pool: 224 -> 220 -> 110
        size = (size - (KERNEL_SIZE - 1)) // 2   # after conv2 + pool: 110 -> 106 -> 53
        flat_size = CONV_CHANNELS[1] * size * size   # 16 * 53 * 53 = 44944

        self.fc1 = nn.Linear(flat_size, FC_SIZES[0])
        self.fc2 = nn.Linear(FC_SIZES[0], FC_SIZES[1])
        self.fc3 = nn.Linear(FC_SIZES[1], num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.tanh(x)
        x = self.pool(x)             # [B, 6, 110, 110]

        x = self.conv2(x)
        x = self.tanh(x)
        x = self.pool(x)             # [B, 16, 53, 53]

        x = x.view(x.shape[0], -1)   # [B, 44944]

        x = self.fc1(x)
        x = self.tanh(x)
        x = self.fc2(x)
        x = self.tanh(x)
        x = self.fc3(x)              # [B, 21]
        return x


if __name__ == "__main__":
    quick_check(LeNet5())
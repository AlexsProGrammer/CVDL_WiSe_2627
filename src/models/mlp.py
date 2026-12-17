"""
MLP (fully connected network) - the simplest baseline, no convolutions at all.

Idea
----
Every pixel value is one input number. The image is flattened into one long vector
and goes through fully connected layers. The network does not know which pixels are
neighbours, so it has to learn everything from scratch -> needs very many parameters.
We use it to show WHY convolutions are needed.

Architecture
------------
    input [B, 3, 224, 224]
    flatten            -> [B, 150528]     (3 * 224 * 224)
    Linear -> ReLU     -> [B, 256]
    Linear -> ReLU     -> [B, 128]
    Linear             -> [B, 21]         (raw scores, no softmax)

    ~38.6M parameters, almost all of them in the first layer (150528 * 256).

Usage
-----
    from src.models.mlp import MLP

    model = MLP()                      # or MLP(image_size=128) if the pipeline uses 128x128
    logits = model(images)             # images: [B, 3, image_size, image_size] -> logits: [B, 21]

Quick check:  python -m src.models.mlp
"""

import torch.nn as nn

from src.models.common import NUM_CLASSES, IN_CHANNELS, IMAGE_SIZE, quick_check

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
HIDDEN_SIZES = [256, 128]   # tunable: kept small on purpose, the first layer is already huge


class MLP(nn.Module):

    def __init__(self, num_classes=NUM_CLASSES, image_size=IMAGE_SIZE):
        super().__init__()
        input_size = IN_CHANNELS * image_size * image_size   # 3 * 224 * 224 = 150528

        self.fc1 = nn.Linear(input_size, HIDDEN_SIZES[0])
        self.fc2 = nn.Linear(HIDDEN_SIZES[0], HIDDEN_SIZES[1])
        self.fc3 = nn.Linear(HIDDEN_SIZES[1], num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.view(x.shape[0], -1)   # [B, 3, 224, 224] -> [B, 150528]

        x = self.fc1(x)
        x = self.relu(x)

        x = self.fc2(x)
        x = self.relu(x)

        x = self.fc3(x)              # no activation on the last layer
        return x


if __name__ == "__main__":
    quick_check(MLP())
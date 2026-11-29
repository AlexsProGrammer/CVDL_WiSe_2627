"""
Shared settings for all classifier models.

Usage
-----
    from src.models.common import NUM_CLASSES, REJECT_INDEX, IMAGE_SIZE, to_official_labels

Label mapping
-------------
    official label  0..19  -> index 0..19  (breeds, same order as CLASSES in inference.py)
    official label  -1     -> index 20     (REJECT_INDEX), because CrossEntropyLoss needs labels >= 0
"""

import torch

NUM_CLASSES = 21                 # 20 breeds + 1 reject class
REJECT_INDEX = NUM_CLASSES - 1   # index 20 = reject class (official label -1)
IN_CHANNELS = 3                  # RGB images
IMAGE_SIZE = 224                 # input size used by AlexNet and ResNet in their papers (has to match the data pipeline)


def to_training_labels(official_labels):
    """official labels (-1, 0..19) -> training labels (0..20)"""
    labels = official_labels.clone()
    labels[labels == -1] = REJECT_INDEX
    return labels


def to_official_labels(logits):
    """model output [B, 21] -> official labels (-1, 0..19)"""
    pred = logits.argmax(dim=1)
    pred[pred == REJECT_INDEX] = -1
    return pred


def count_parameters(model):
    n_params = 0
    for p in model.parameters():
        n_params += p.numel()
    return n_params


def quick_check(model, image_size=IMAGE_SIZE, batch_size=4):
    """Runs random 'fake images' through the model and prints output shape + number of parameters."""
    x = torch.randn(batch_size, IN_CHANNELS, image_size, image_size)
    model.eval()
    with torch.no_grad():
        out = model(x)
    print(f"{model.__class__.__name__:10s} input {tuple(x.shape)} -> output {tuple(out.shape)}   "
          f"params {count_parameters(model):,}")
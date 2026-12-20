import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):

    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()

        self.gamma = gamma

        if alpha is not None:
            alpha = torch.as_tensor(alpha, dtype=torch.float32)

        self.register_buffer("alpha", alpha)

    def forward(self, logits, targets):

        # Cross Entropy for each image
        ce_loss = F.cross_entropy(
            logits,
            targets,
            reduction="none"
        )

        # Probability of the true class
        pt = torch.exp(-ce_loss)

        # Focal Loss
        focal_loss = (1 - pt) ** self.gamma * ce_loss

        # Optional class weighting
        if self.alpha is not None:
            focal_loss = self.alpha[targets] * focal_loss

        return focal_loss.mean()
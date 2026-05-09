"""
models/losses.py
Focal Loss with Label Smoothing for multi-label ophthalmic classification.

References (equations):
    (19) L_focal(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    (20) y_smooth = y * (1 - eps) + eps / n_classes
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLossWithLabelSmoothing(nn.Module):
    """
    Multi-label focal loss with label smoothing.

    Down-weights easy examples and focuses training on hard, misclassified
    ones. Label smoothing prevents overconfident predictions.

    Args:
        gamma (float): Focusing parameter. Default: 2.0.
        alpha (float): Class weighting factor for imbalance. Default: 0.25.
        smoothing (float): Label smoothing epsilon. Default: 0.1.
        reduction (str): 'mean' or 'sum'. Default: 'mean'.

    Input:
        preds  (Tensor): Predicted probabilities after sigmoid, (N, C) ∈ [0,1].
        targets (Tensor): Ground-truth binary labels, (N, C) ∈ {0, 1}.

    Output:
        Scalar loss.

    Example:
        >>> criterion = FocalLossWithLabelSmoothing()
        >>> preds = torch.sigmoid(torch.randn(4, 9))
        >>> targets = torch.randint(0, 2, (4, 9)).float()
        >>> loss = criterion(preds, targets)
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float = 0.25,
        smoothing: float = 0.1,
        reduction: str = 'mean'
    ):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.smoothing = smoothing
        self.reduction = reduction

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        n_classes = targets.shape[-1]

        # Label smoothing (eq. 20)
        targets_smooth = targets * (1.0 - self.smoothing) + \
                         self.smoothing / n_classes

        # Clamp predictions for numerical stability
        preds = preds.clamp(min=1e-7, max=1.0 - 1e-7)

        # Binary cross-entropy per element
        bce = -(targets_smooth * torch.log(preds) +
                (1.0 - targets_smooth) * torch.log(1.0 - preds))

        # Focal modulation: (1 - p_t)^gamma
        p_t = preds * targets + (1.0 - preds) * (1.0 - targets)
        focal_weight = (1.0 - p_t) ** self.gamma

        # Alpha weighting
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)

        loss = alpha_t * focal_weight * bce   # (N, C)

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss

"""
models/dan.py
Domain-Adaptive Normalization (DAN) Layer for FedOptiVision.

Each federated node maintains its own DAN parameters (gamma, beta) locally.
These are NOT included in federated aggregation — they capture site-specific
distributional properties such as retinal camera model differences, image
preprocessing pipeline variations, and patient demographic characteristics.

Reference:
    FedOptiVision: Privacy-Preserving Federated Continual Learning for
    Multimodal Ophthalmic Diagnosis. The Visual Computer, 2025.

Equation (6):
    z_k^m = gamma_k^m ⊙ BN(e_m(x)) + beta_k^m
"""

import torch
import torch.nn as nn


class DomainAdaptiveNormalization(nn.Module):
    """
    Learnable affine transformation applied on top of global BatchNorm.

    Parameters are maintained locally at each federated node and are
    excluded from FedAvg aggregation. They adapt the shared encoder's
    output distribution to site-specific imaging characteristics.

    Args:
        num_features (int): Number of features (embedding dimension).
        eps (float): Epsilon for numerical stability in BatchNorm.
        momentum (float): Momentum for BatchNorm running statistics.

    Shape:
        - Input:  (N, C) or (N, C, H, W)
        - Output: same shape as input

    Example:
        >>> dan = DomainAdaptiveNormalization(1280)
        >>> x = torch.randn(8, 1280)
        >>> out = dan(x)
        >>> out.shape
        torch.Size([8, 1280])
    """

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1):
        super().__init__()
        self.num_features = num_features

        # Global BatchNorm (shared parameters ARE aggregated federally)
        self.bn = nn.BatchNorm1d(num_features, eps=eps, momentum=momentum,
                                  affine=False)  # no affine — DAN handles it

        # Site-specific learnable scale and shift (NOT aggregated)
        # Initialized to identity transformation: scale=1, shift=0
        self.gamma = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply BN followed by site-specific affine transformation.

        Args:
            x (torch.Tensor): Input tensor of shape (N, C).

        Returns:
            torch.Tensor: Domain-normalized output of shape (N, C).
        """
        if x.dim() == 4:
            # Spatial input (N, C, H, W) — apply BN then reshape for affine
            n, c, h, w = x.shape
            x_flat = x.view(n, c, -1).mean(dim=-1)   # global average pool
            x_bn = self.bn(x_flat)
            out = self.gamma * x_bn + self.beta
            return out
        else:
            # Feature vector input (N, C)
            x_bn = self.bn(x)
            out = self.gamma * x_bn + self.beta
            return out

    def get_local_params(self) -> dict:
        """
        Return the site-specific DAN parameters (gamma, beta).
        These should NOT be sent to the aggregation server.

        Returns:
            dict: {'gamma': Tensor, 'beta': Tensor}
        """
        return {
            'gamma': self.gamma.detach().clone(),
            'beta': self.beta.detach().clone()
        }

    def load_local_params(self, params: dict):
        """
        Restore site-specific DAN parameters after a federated round.

        Args:
            params (dict): {'gamma': Tensor, 'beta': Tensor}
        """
        with torch.no_grad():
            self.gamma.copy_(params['gamma'])
            self.beta.copy_(params['beta'])

    def reset_to_identity(self):
        """Reset DAN parameters to identity transformation."""
        with torch.no_grad():
            self.gamma.fill_(1.0)
            self.beta.fill_(0.0)

    def extra_repr(self) -> str:
        return f'num_features={self.num_features}'

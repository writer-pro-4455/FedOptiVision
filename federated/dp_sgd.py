"""
federated/dp_sgd.py
Differential Privacy SGD (DP-SGD) gradient sanitization for FedOptiVision.

Implements per-sample gradient clipping and Gaussian noise injection
using the Opacus library. Supports modality-specific clipping norms
for the three encoder branches (fundus, OCT, slit-lamp).

Privacy accounting uses the Rényi Differential Privacy (RDP) accountant
via Opacus, providing tight cumulative epsilon-delta guarantees.

Reference (equations):
    (3) g_k^t = (1/|B|) * [sum_{i in B} clip(grad L(theta_k; x_i), C)
                             + N(0, sigma^2 C^2 I)]
    (4) epsilon = f(sigma, C, q, T_k)
    (5) q = |B| / |D_k|
"""

import torch
from opacus import PrivacyEngine
from opacus.accountants import RDPAccountant
from opacus.utils.batch_memory_manager import BatchMemoryManager
from typing import Dict, Optional


class DPSGDManager:
    """
    Manages DP-SGD training with Opacus for a local federated node.

    Wraps the model, optimizer, and dataloader with Opacus privacy engine,
    applying per-sample gradient clipping and Gaussian noise injection.
    Tracks the cumulative privacy budget using the RDP accountant.

    Args:
        model (nn.Module): Local FedOptiVision model.
        optimizer (torch.optim.Optimizer): Local optimizer (e.g. AdamW).
        dataloader: Local training DataLoader.
        noise_multiplier (float): Sigma for Gaussian noise. Default: 1.1.
        max_grad_norm (float): Global gradient clipping norm. Default: 1.0.
        target_delta (float): Delta for (eps, delta)-DP. Default: 1e-5.
        max_physical_batch_size (int): Max batch size in memory. Default: 16.

    Example:
        >>> dp_manager = DPSGDManager(model, optimizer, dataloader,
        ...                           noise_multiplier=1.1, max_grad_norm=1.0)
        >>> dp_model, dp_optimizer, dp_loader = dp_manager.make_private()
        >>> eps = dp_manager.get_epsilon()
    """

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        dataloader: torch.utils.data.DataLoader,
        noise_multiplier: float = 1.1,
        max_grad_norm: float = 1.0,
        target_delta: float = 1e-5,
        max_physical_batch_size: int = 16
    ):
        self.noise_multiplier = noise_multiplier
        self.max_grad_norm = max_grad_norm
        self.target_delta = target_delta
        self.max_physical_batch_size = max_physical_batch_size

        self.privacy_engine = PrivacyEngine(accountant='rdp')

        self.dp_model, self.dp_optimizer, self.dp_loader = \
            self.privacy_engine.make_private(
                module=model,
                optimizer=optimizer,
                data_loader=dataloader,
                noise_multiplier=noise_multiplier,
                max_grad_norm=max_grad_norm,
                poisson_sampling=True
            )

    def make_private(self):
        """
        Return the DP-wrapped model, optimizer, and dataloader.

        Returns:
            Tuple: (dp_model, dp_optimizer, dp_dataloader)
        """
        return self.dp_model, self.dp_optimizer, self.dp_loader

    def get_epsilon(self) -> float:
        """
        Query the current cumulative privacy budget (epsilon).

        Returns:
            float: Current epsilon value (lower = more private).
        """
        return self.privacy_engine.get_epsilon(delta=self.target_delta)

    def get_privacy_spent(self) -> Dict[str, float]:
        """
        Return both epsilon and delta of the current privacy budget.

        Returns:
            dict: {'epsilon': float, 'delta': float}
        """
        eps = self.privacy_engine.get_epsilon(delta=self.target_delta)
        return {'epsilon': eps, 'delta': self.target_delta}

    def batch_memory_manager(self):
        """
        Context manager for large logical batches split into physical batches.
        Useful when logical batch size > GPU memory allows.

        Usage:
            with dp_manager.batch_memory_manager() as memory_manager:
                for batch in memory_manager:
                    ...
        """
        return BatchMemoryManager(
            data_loader=self.dp_loader,
            max_physical_batch_size=self.max_physical_batch_size,
            optimizer=self.dp_optimizer
        )


def clip_and_noise_gradients(
    model: torch.nn.Module,
    clipping_norms: Dict[str, float],
    noise_multiplier: float,
    device: str = 'cpu'
):
    """
    Manual per-module gradient clipping and Gaussian noise injection.
    Used when Opacus is not available or for custom modality-specific norms.

    Modality-specific clipping:
        fundus encoder   → clipping_norms['fundus']
        OCT encoder      → clipping_norms['oct']
        slit-lamp encoder → clipping_norms['slitlamp']
        all others       → clipping_norms.get('default', 1.0)

    Args:
        model: FedOptiVision model with gradients computed.
        clipping_norms: Dict mapping module prefix to clipping norm.
        noise_multiplier: Gaussian noise scale factor (sigma).
        device: Device for noise tensors.
    """
    for name, param in model.named_parameters():
        if param.grad is None:
            continue

        # Determine clipping norm for this parameter
        if 'fundus_encoder' in name:
            C = clipping_norms.get('fundus', 1.0)
        elif 'oct_encoder' in name:
            C = clipping_norms.get('oct', 0.8)
        elif 'slitlamp_encoder' in name:
            C = clipping_norms.get('slitlamp', 1.0)
        else:
            C = clipping_norms.get('default', 1.0)

        # Clip gradient
        grad_norm = param.grad.norm(2)
        clip_coeff = min(1.0, C / (grad_norm + 1e-6))
        param.grad.mul_(clip_coeff)

        # Add calibrated Gaussian noise: N(0, sigma^2 * C^2 * I)
        noise = torch.normal(
            mean=0.0,
            std=noise_multiplier * C,
            size=param.grad.shape,
            device=param.grad.device
        )
        param.grad.add_(noise)

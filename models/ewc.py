"""
models/ewc.py
Elastic Weight Consolidation (EWC) for Federated Continual Learning.

EWC adds a regularization term to the local training loss that selectively
penalises changes to parameters important for previously learned tasks.
Parameter importance is quantified by the diagonal of the Fisher information
matrix, estimated privately at each local node on a representative subset
of prior-task data.

In the federated setting:
  - EWC parameters (Fisher values, reference weights) are kept LOCAL only.
  - They are NEVER transmitted to the aggregation server.
  - After each federated round, local EWC anchors are updated to align
    with the new global model to prevent anchor drift.

References (equations):
    (17) L_total(theta) = L_new(theta) + (lambda/2) * sum_j F_j (theta_j - theta_j*)^2
    (18) F_j = (1/|D_prior|) sum_{x in D_prior} (d/d theta_j log p(y|x,theta))^2
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy
from typing import Optional


class EWC:
    """
    Elastic Weight Consolidation regularizer for a local federated node.

    Usage:
        1. After training on task t, call `compute_fisher(model, dataloader)`.
        2. When training on task t+1, call `ewc_loss(model)` and add to
           the main task loss: L_total = L_new + ewc.ewc_loss(model).
        3. After each federated aggregation round, call
           `update_reference(model)` to align anchors with global model.

    Args:
        model (nn.Module): The FedOptiVision model.
        lambda_ (float): EWC consolidation strength. Default: 5000.
        device (str): Computation device. Default: 'cpu'.

    Example:
        >>> ewc = EWC(model, lambda_=5000)
        >>> ewc.compute_fisher(model, prior_dataloader, device='cuda')
        >>> loss = criterion(outputs, labels) + ewc.ewc_loss(model)
        >>> loss.backward()
    """

    def __init__(self, model: nn.Module, lambda_: float = 5000.0,
                 device: str = 'cpu'):
        self.lambda_ = lambda_
        self.device = device

        # theta*: reference parameters (optimal after prior tasks)
        self.reference_params: dict = {}
        # F_j: diagonal Fisher information matrix values
        self.fisher_diag: dict = {}

        # Initialise reference from current model state
        self._store_reference(model)

    def _store_reference(self, model: nn.Module):
        """Store a copy of current model parameters as the EWC reference."""
        self.reference_params = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.reference_params[name] = param.data.clone().to(self.device)

    def compute_fisher(
        self,
        model: nn.Module,
        dataloader: torch.utils.data.DataLoader,
        device: Optional[str] = None,
        sample_size: int = 200
    ):
        """
        Estimate the diagonal Fisher information matrix on prior-task data.
        Computation is done locally and privately at each federated node.

        Args:
            model (nn.Module): Local model after training on prior tasks.
            dataloader: DataLoader for prior-task data subset (D_prior).
            device (str): Override device for computation.
            sample_size (int): Max samples to use for Fisher estimation.
        """
        device = device or self.device
        model.eval()

        # Initialise Fisher accumulator to zero
        fisher_accum = {
            name: torch.zeros_like(param.data, device=device)
            for name, param in model.named_parameters()
            if param.requires_grad
        }

        n_samples = 0
        for batch in dataloader:
            if n_samples >= sample_size:
                break

            inputs, labels = batch
            # Support multimodal inputs: dict of modality tensors
            if isinstance(inputs, dict):
                inputs = {k: v.to(device) for k, v in inputs.items()}
            else:
                inputs = inputs.to(device)
            labels = labels.to(device)

            model.zero_grad()
            outputs = model(inputs) if not isinstance(inputs, dict) \
                else model(**inputs)

            # Use log-likelihood gradient (diagonal Fisher approximation)
            log_probs = torch.log(outputs + 1e-8)
            # For multi-label: sum log-probs of ground-truth positive classes
            loss = F.binary_cross_entropy(outputs, labels.float(),
                                          reduction='sum')
            loss.backward()

            for name, param in model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    fisher_accum[name] += param.grad.data.pow(2)

            batch_size = labels.shape[0]
            n_samples += batch_size

        # Normalise by number of samples (eq. 18)
        for name in fisher_accum:
            fisher_accum[name] /= max(n_samples, 1)

        self.fisher_diag = fisher_accum
        # Update reference parameters to current model state
        self._store_reference(model)

        model.train()

    def ewc_loss(self, model: nn.Module) -> torch.Tensor:
        """
        Compute the EWC regularization penalty term.

        L_ewc = (lambda/2) * sum_j F_j * (theta_j - theta_j*)^2

        Args:
            model (nn.Module): Current local model being trained.

        Returns:
            torch.Tensor: Scalar EWC loss term.
        """
        if not self.fisher_diag:
            return torch.tensor(0.0, requires_grad=True)

        loss = torch.tensor(0.0, device=self.device, requires_grad=False)
        for name, param in model.named_parameters():
            if name in self.fisher_diag and name in self.reference_params:
                fisher = self.fisher_diag[name].to(param.device)
                ref = self.reference_params[name].to(param.device)
                penalty = fisher * (param - ref).pow(2)
                loss = loss + penalty.sum()

        return (self.lambda_ / 2.0) * loss

    def update_reference(self, model: nn.Module):
        """
        Align EWC anchor parameters to the new global model received after
        federated aggregation. Must be called after each global model update.

        Args:
            model (nn.Module): Model updated with new global parameters.
        """
        self._store_reference(model)

    def state_dict(self) -> dict:
        """Serialise EWC state for checkpointing (local node only)."""
        return {
            'lambda_': self.lambda_,
            'reference_params': self.reference_params,
            'fisher_diag': self.fisher_diag
        }

    def load_state_dict(self, state: dict):
        """Restore EWC state from checkpoint."""
        self.lambda_ = state['lambda_']
        self.reference_params = state['reference_params']
        self.fisher_diag = state['fisher_diag']

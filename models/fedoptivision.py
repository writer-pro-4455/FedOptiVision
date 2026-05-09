"""
models/fedoptivision.py
Full FedOptiVision Model — integrates all components.

Combines:
  - FundusEncoder (EfficientNet-V2 + DAN)
  - OCTEncoder (ViT + DAN)
  - SlitLampEncoder (ResNet-18 + BiLSTM + DAN)
  - AttentionFusion module
  - MetaClassifier with sigmoid multi-label output

DAN parameters are excluded from federated aggregation (get_federated_params).
All other parameters are shared via FedAvg.
"""

import torch
import torch.nn as nn
from typing import Optional, Dict

from models.encoders import FundusEncoder, OCTEncoder, SlitLampEncoder
from models.fusion import AttentionFusion, MetaClassifier


class FedOptiVision(nn.Module):
    """
    Unified FedOptiVision multimodal ophthalmic diagnosis model.

    Supports partial modality input — any combination of fundus / OCT /
    slit-lamp images can be provided; missing modalities are gracefully
    handled by the attention fusion module.

    Args:
        num_classes (int): Number of disease classes. Default: 9.
        fundus_dim (int): Fundus encoder output dim. Default: 1280.
        oct_dim (int): OCT encoder output dim. Default: 768.
        slitlamp_dim (int): Slit-lamp encoder output dim. Default: 1024.
        fusion_dim (int): Shared latent space dim. Default: 512.
        pretrained (bool): Use pretrained encoder weights. Default: True.

    Forward Args:
        fundus (Tensor, optional): (N, 3, 512, 512)
        oct (Tensor, optional):    (N, 1, 224, 224)
        slitlamp (Tensor, optional): (N, T, 3, H, W)

    Returns:
        dict:
            'logits':  (N, num_classes) — sigmoid probabilities
            'alphas':  (N, M) — attention weights for M present modalities
            'embeddings': dict of per-modality embedding tensors

    Example:
        >>> model = FedOptiVision(num_classes=9)
        >>> fundus = torch.randn(2, 3, 512, 512)
        >>> oct    = torch.randn(2, 1, 224, 224)
        >>> out = model(fundus=fundus, oct=oct)
        >>> out['logits'].shape
        torch.Size([2, 9])
    """

    def __init__(
        self,
        num_classes: int = 9,
        fundus_dim: int = 1280,
        oct_dim: int = 768,
        slitlamp_dim: int = 1024,
        fusion_dim: int = 512,
        pretrained: bool = True
    ):
        super().__init__()
        self.num_classes = num_classes

        # Modality encoders
        self.fundus_encoder = FundusEncoder(fundus_dim, pretrained)
        self.oct_encoder = OCTEncoder(oct_dim, pretrained)
        self.slitlamp_encoder = SlitLampEncoder(slitlamp_dim,
                                                 pretrained=pretrained)

        # Attention fusion
        self.fusion = AttentionFusion(
            fundus_dim=fundus_dim,
            oct_dim=oct_dim,
            slitlamp_dim=slitlamp_dim,
            fusion_dim=fusion_dim
        )

        # Meta-classifier
        self.classifier = MetaClassifier(
            fusion_dim=fusion_dim,
            num_classes=num_classes
        )

    def forward(
        self,
        fundus: Optional[torch.Tensor] = None,
        oct: Optional[torch.Tensor] = None,
        slitlamp: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:

        embeddings = {}

        v_f = self.fundus_encoder(fundus) if fundus is not None else None
        v_o = self.oct_encoder(oct) if oct is not None else None
        v_s = self.slitlamp_encoder(slitlamp) if slitlamp is not None else None

        if v_f is not None: embeddings['fundus'] = v_f
        if v_o is not None: embeddings['oct'] = v_o
        if v_s is not None: embeddings['slitlamp'] = v_s

        V_fused, alphas = self.fusion(v_f, v_o, v_s)
        logits = self.classifier(V_fused)

        return {
            'logits': logits,
            'alphas': alphas,
            'embeddings': embeddings,
            'fused': V_fused
        }

    def get_federated_params(self) -> Dict[str, torch.Tensor]:
        """
        Return model parameters to be sent to the aggregation server.
        DAN gamma/beta parameters are excluded (site-specific, local only).
        """
        exclude_keys = {'gamma', 'beta'}
        return {
            name: param.data.clone()
            for name, param in self.named_parameters()
            if param.requires_grad and
            not any(name.endswith(f'dan.{k}') for k in exclude_keys)
        }

    def load_federated_params(self, params: Dict[str, torch.Tensor]):
        """
        Load aggregated global parameters while preserving local DAN params.

        Args:
            params: Dict of parameter name → tensor from aggregation server.
        """
        current_state = self.state_dict()
        for name, param in params.items():
            if name in current_state:
                current_state[name].copy_(param)
        # DAN params remain unchanged (already in current_state untouched)
        self.load_state_dict(current_state)

    def expand_classes(self, num_new_classes: int):
        """
        Expand the output classifier for incremental disease class addition.

        Args:
            num_new_classes (int): Number of new disease classes to add.
        """
        self.classifier.expand_output(num_new_classes)
        self.num_classes += num_new_classes

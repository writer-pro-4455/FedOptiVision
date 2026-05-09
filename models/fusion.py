"""
models/fusion.py
Attention-Weighted Late Fusion Module and Meta-Classifier for FedOptiVision.

Projects modality-specific embeddings into a shared latent space, computes
learned attention weights per modality, performs weighted fusion, and
produces multi-label disease predictions via a sigmoid-activated classifier.

References (equations):
    (12) v_i' = W_i * v_i + b_i,   i ∈ {f, o, s},  v_i' ∈ R^512
    (13) phi_i = w^T ReLU(W_att v_i' + b_att)
    (14) alpha_i = softmax(phi_i)
    (15) V_fused = sum_i alpha_i * v_i',  V_fused ∈ R^512
    (16) y = sigma(C(V_fused)),  y ∈ [0,1]^n
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class AttentionFusion(nn.Module):
    """
    Learns scalar attention weights per modality and computes a
    weighted average of projected modality embeddings.

    Args:
        fundus_dim (int): Fundus embedding dimension. Default: 1280.
        oct_dim (int): OCT embedding dimension. Default: 768.
        slitlamp_dim (int): Slit-lamp embedding dimension. Default: 1024.
        fusion_dim (int): Shared latent space dimension. Default: 512.
        attention_hidden (int): Hidden dim of attention scoring network. Default: 256.

    Input:
        v_f: Fundus embedding,    (N, fundus_dim)   — None if modality absent
        v_o: OCT embedding,       (N, oct_dim)       — None if modality absent
        v_s: Slit-lamp embedding, (N, slitlamp_dim)  — None if modality absent

    Output:
        V_fused: Fused representation, (N, fusion_dim)
        alphas:  Attention weights,    (N, num_present_modalities)

    Example:
        >>> fusion = AttentionFusion()
        >>> v_f = torch.randn(4, 1280)
        >>> v_o = torch.randn(4, 768)
        >>> v_s = torch.randn(4, 1024)
        >>> fused, alphas = fusion(v_f, v_o, v_s)
        >>> fused.shape
        torch.Size([4, 512])
    """

    def __init__(
        self,
        fundus_dim: int = 1280,
        oct_dim: int = 768,
        slitlamp_dim: int = 1024,
        fusion_dim: int = 512,
        attention_hidden: int = 256
    ):
        super().__init__()
        self.fusion_dim = fusion_dim

        # Per-modality projection layers: v_i -> R^fusion_dim
        self.proj_fundus = nn.Linear(fundus_dim, fusion_dim)
        self.proj_oct = nn.Linear(oct_dim, fusion_dim)
        self.proj_slitlamp = nn.Linear(slitlamp_dim, fusion_dim)

        # Shared attention scoring network (applied per modality)
        self.att_hidden = nn.Linear(fusion_dim, attention_hidden)
        self.att_score = nn.Linear(attention_hidden, 1)

    def _project(
        self,
        v_f: Optional[torch.Tensor],
        v_o: Optional[torch.Tensor],
        v_s: Optional[torch.Tensor]
    ):
        """Project available embeddings; skip missing modalities."""
        projected = []
        if v_f is not None:
            projected.append(self.proj_fundus(v_f))
        if v_o is not None:
            projected.append(self.proj_oct(v_o))
        if v_s is not None:
            projected.append(self.proj_slitlamp(v_s))
        return projected  # list of (N, fusion_dim) tensors

    def forward(
        self,
        v_f: Optional[torch.Tensor] = None,
        v_o: Optional[torch.Tensor] = None,
        v_s: Optional[torch.Tensor] = None
    ):
        """
        Args:
            v_f: Fundus embedding (N, fundus_dim) or None.
            v_o: OCT embedding (N, oct_dim) or None.
            v_s: Slit-lamp embedding (N, slitlamp_dim) or None.

        Returns:
            V_fused (Tensor): (N, fusion_dim)
            alphas (Tensor):  (N, M) attention weights for M present modalities
        """
        projected = self._project(v_f, v_o, v_s)
        assert len(projected) > 0, "At least one modality must be provided."

        # Stack: (M, N, fusion_dim) → compute attention scores
        stacked = torch.stack(projected, dim=1)    # (N, M, fusion_dim)
        N, M, D = stacked.shape

        # Attention: score each modality embedding
        flat = stacked.view(N * M, D)
        scores = self.att_score(F.relu(self.att_hidden(flat)))  # (N*M, 1)
        scores = scores.view(N, M)                               # (N, M)
        alphas = F.softmax(scores, dim=1)                        # (N, M)

        # Weighted sum
        alphas_exp = alphas.unsqueeze(-1)          # (N, M, 1)
        V_fused = (alphas_exp * stacked).sum(dim=1)  # (N, fusion_dim)

        return V_fused, alphas


class MetaClassifier(nn.Module):
    """
    Two-hidden-layer multi-label classifier with sigmoid output.

    Architecture: 512 → 256 (ReLU, dropout 0.4)
                       → 128 (ReLU, dropout 0.3)
                       → n_classes (Sigmoid)

    Args:
        fusion_dim (int): Input size. Default: 512.
        num_classes (int): Number of disease classes. Default: 9.
        hidden_dims (list): Hidden layer sizes. Default: [256, 128].
        dropout_rates (list): Dropout rates per hidden layer. Default: [0.4, 0.3].

    Input:
        V_fused: Fused representation, (N, fusion_dim).

    Output:
        y: Class probability predictions, (N, num_classes) ∈ [0, 1].

    Example:
        >>> clf = MetaClassifier(num_classes=9)
        >>> x = torch.randn(4, 512)
        >>> clf(x).shape
        torch.Size([4, 9])
    """

    def __init__(
        self,
        fusion_dim: int = 512,
        num_classes: int = 9,
        hidden_dims: list = None,
        dropout_rates: list = None
    ):
        super().__init__()
        hidden_dims = hidden_dims or [256, 128]
        dropout_rates = dropout_rates or [0.4, 0.3]

        layers = []
        in_dim = fusion_dim
        for h_dim, drop in zip(hidden_dims, dropout_rates):
            layers += [
                nn.Linear(in_dim, h_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=drop)
            ]
            in_dim = h_dim

        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x))

    def expand_output(self, num_new_classes: int):
        """
        Expand the output layer to accommodate new disease classes
        during continual learning rounds.

        Args:
            num_new_classes (int): Number of new classes to add.
        """
        old_layer = self.net[-1]
        old_out = old_layer.out_features
        new_out = old_out + num_new_classes

        new_layer = nn.Linear(old_layer.in_features, new_out)
        # Copy existing weights; initialise new neurons with small random values
        with torch.no_grad():
            new_layer.weight[:old_out] = old_layer.weight
            new_layer.bias[:old_out] = old_layer.bias
            nn.init.xavier_uniform_(new_layer.weight[old_out:])
            nn.init.zeros_(new_layer.bias[old_out:])

        self.net[-1] = new_layer

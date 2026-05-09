"""
models/encoders.py
Modality-specific encoder architectures for FedOptiVision.

Three encoders process different ophthalmic imaging modalities:
  1. FundusEncoder     — EfficientNet-V2 for fundus photographs
  2. OCTEncoder        — Vision Transformer for OCT B-scans
  3. SlitLampEncoder   — CNN (ResNet-18) + BiLSTM for slit-lamp video sequences

Each encoder is augmented with a Domain-Adaptive Normalization (DAN) layer
at its output. DAN parameters are maintained locally and excluded from
federated aggregation.

References (equations):
    (7)  v_f = DAN_k^f(GAP(F_f(x_f))),  v_f ∈ R^1280
    (8)  v_o = DAN_k^o(Proj(CLS(F_o(Z_o)))), v_o ∈ R^768
    (10) v_s = DAN_k^s(h_T),  v_s ∈ R^1024
    (11) h_T = BiLSTM({F_s(x_t)}_{t=1}^T)
"""

import torch
import torch.nn as nn
import timm
from einops import rearrange

from models.dan import DomainAdaptiveNormalization


# ─────────────────────────────────────────────────────────────────────────────
# 1. Fundus Encoder — EfficientNet-V2
# ─────────────────────────────────────────────────────────────────────────────

class FundusEncoder(nn.Module):
    """
    Fundus photograph encoder using EfficientNet-V2-S as backbone.

    Applies compound-scaled MBConv blocks with squeeze-and-excitation and
    fused-MBConv layers, followed by global average pooling and a DAN layer.

    Args:
        embedding_dim (int): Output embedding size. Default: 1280.
        pretrained (bool): Load ImageNet-pretrained weights. Default: True.

    Input:
        x (Tensor): Fundus image batch, shape (N, 3, 512, 512).

    Output:
        Tensor: Embedding vectors, shape (N, embedding_dim).

    Example:
        >>> enc = FundusEncoder()
        >>> x = torch.randn(4, 3, 512, 512)
        >>> enc(x).shape
        torch.Size([4, 1280])
    """

    def __init__(self, embedding_dim: int = 1280, pretrained: bool = True):
        super().__init__()
        self.embedding_dim = embedding_dim

        # Load EfficientNet-V2-S backbone; remove classification head
        self.backbone = timm.create_model(
            'efficientnetv2_s',
            pretrained=pretrained,
            num_classes=0,          # removes classifier → outputs feature map
            global_pool='avg'       # global average pooling
        )

        # Adapt output dim if backbone differs
        backbone_dim = self.backbone.num_features
        if backbone_dim != embedding_dim:
            self.proj = nn.Linear(backbone_dim, embedding_dim)
        else:
            self.proj = nn.Identity()

        # Domain-Adaptive Normalization (local, not aggregated)
        self.dan = DomainAdaptiveNormalization(embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)          # (N, backbone_dim)
        features = self.proj(features)       # (N, embedding_dim)
        return self.dan(features)            # (N, embedding_dim)

    def get_federated_params(self) -> dict:
        """Return params to be federated (excludes DAN)."""
        state = self.state_dict()
        return {k: v for k, v in state.items()
                if not k.startswith('dan.gamma') and not k.startswith('dan.beta')}


# ─────────────────────────────────────────────────────────────────────────────
# 2. OCT Encoder — Vision Transformer
# ─────────────────────────────────────────────────────────────────────────────

class OCTEncoder(nn.Module):
    """
    OCT B-scan encoder using a Vision Transformer (ViT-Base/16).

    Divides each B-scan into 16×16 non-overlapping patches, encodes via
    learnable linear projection + positional encodings, and processes with
    stacked multi-head self-attention. The [CLS] token representation is
    projected to the output embedding, followed by a DAN layer.

    Args:
        embedding_dim (int): Output embedding size. Default: 768.
        pretrained (bool): Load pretrained weights. Default: True.

    Input:
        x (Tensor): OCT B-scan batch. Shape (N, 1, 224, 224).
                    Single-channel inputs are replicated to 3 channels internally.

    Output:
        Tensor: Embedding vectors, shape (N, embedding_dim).

    Example:
        >>> enc = OCTEncoder()
        >>> x = torch.randn(4, 1, 224, 224)
        >>> enc(x).shape
        torch.Size([4, 768])
    """

    def __init__(self, embedding_dim: int = 768, pretrained: bool = True):
        super().__init__()
        self.embedding_dim = embedding_dim

        # ViT-Base/16: patch_size=16, embed_dim=768, depth=12, num_heads=12
        self.backbone = timm.create_model(
            'vit_base_patch16_224',
            pretrained=pretrained,
            num_classes=0,          # removes classification head
            in_chans=3              # replicate grayscale to 3ch below
        )

        backbone_dim = self.backbone.num_features   # 768 for ViT-Base
        if backbone_dim != embedding_dim:
            self.proj = nn.Linear(backbone_dim, embedding_dim)
        else:
            self.proj = nn.Identity()

        # Domain-Adaptive Normalization (local, not aggregated)
        self.dan = DomainAdaptiveNormalization(embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Replicate single-channel OCT to 3 channels for ViT
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)            # (N, 3, 224, 224)
        cls_token = self.backbone(x)             # (N, 768) — CLS token output
        features = self.proj(cls_token)          # (N, embedding_dim)
        return self.dan(features)

    def get_federated_params(self) -> dict:
        state = self.state_dict()
        return {k: v for k, v in state.items()
                if not k.startswith('dan.gamma') and not k.startswith('dan.beta')}


# ─────────────────────────────────────────────────────────────────────────────
# 3. Slit-Lamp Encoder — ResNet-18 + BiLSTM
# ─────────────────────────────────────────────────────────────────────────────

class SlitLampEncoder(nn.Module):
    """
    Slit-lamp video sequence encoder using ResNet-18 + Bidirectional LSTM.

    A ResNet-18 CNN encodes per-frame spatial features. A bidirectional LSTM
    learns temporal dynamics across the sequence. The final hidden state
    (concatenation of forward and backward) serves as the sequence embedding,
    followed by a DAN layer.

    Args:
        embedding_dim (int): Output embedding size. Default: 1024.
        lstm_hidden (int): LSTM hidden units per direction. Default: 512.
        lstm_layers (int): Number of stacked LSTM layers. Default: 2.
        pretrained (bool): Load pretrained ResNet-18 weights. Default: True.

    Input:
        x (Tensor): Slit-lamp video batch, shape (N, T, 3, H, W).
                    T = sequence length (default 16 frames).

    Output:
        Tensor: Embedding vectors, shape (N, embedding_dim).

    Example:
        >>> enc = SlitLampEncoder()
        >>> x = torch.randn(2, 16, 3, 512, 512)
        >>> enc(x).shape
        torch.Size([2, 1024])
    """

    def __init__(
        self,
        embedding_dim: int = 1024,
        lstm_hidden: int = 512,
        lstm_layers: int = 2,
        pretrained: bool = True
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.lstm_hidden = lstm_hidden

        # ResNet-18 frame encoder (remove final FC layer)
        resnet = timm.create_model('resnet18', pretrained=pretrained,
                                    num_classes=0, global_pool='avg')
        self.frame_encoder = resnet
        frame_dim = resnet.num_features   # 512 for ResNet-18

        # Bidirectional LSTM for temporal modeling
        self.lstm = nn.LSTM(
            input_size=frame_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.3 if lstm_layers > 1 else 0.0
        )

        # Project BiLSTM output (2 * lstm_hidden) → embedding_dim
        self.proj = nn.Linear(2 * lstm_hidden, embedding_dim)

        # Domain-Adaptive Normalization (local, not aggregated)
        self.dan = DomainAdaptiveNormalization(embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, T, C, H, W) — batch of video sequences.
        Returns:
            Tensor: (N, embedding_dim)
        """
        N, T, C, H, W = x.shape

        # Encode each frame independently
        frames = rearrange(x, 'n t c h w -> (n t) c h w')
        frame_feats = self.frame_encoder(frames)          # (N*T, frame_dim)
        frame_feats = rearrange(frame_feats, '(n t) d -> n t d', n=N, t=T)

        # LSTM over temporal sequence
        lstm_out, (h_n, _) = self.lstm(frame_feats)
        # h_n: (num_layers * 2, N, lstm_hidden)
        # Take last layer's forward + backward hidden states
        h_forward = h_n[-2]   # (N, lstm_hidden)
        h_backward = h_n[-1]  # (N, lstm_hidden)
        h_T = torch.cat([h_forward, h_backward], dim=-1)  # (N, 2*lstm_hidden)

        features = self.proj(h_T)     # (N, embedding_dim)
        return self.dan(features)

    def get_federated_params(self) -> dict:
        state = self.state_dict()
        return {k: v for k, v in state.items()
                if not k.startswith('dan.gamma') and not k.startswith('dan.beta')}

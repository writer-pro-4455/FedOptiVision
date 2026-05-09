"""
scripts/explainability.py
Grad-CAM and SHAP-based explainability for FedOptiVision.

Both modules operate exclusively at local nodes on locally held data
and are never transmitted to the aggregation server.

  - GradCAM: class-specific spatial heatmaps for fundus/slit-lamp encoders.
  - SHAPExplainer: perturbation-based patch attribution for OCT / fused vectors.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# Grad-CAM
# ─────────────────────────────────────────────────────────────────────────────

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for convolutional encoders.

    Registers forward/backward hooks on the target convolutional layer,
    computes channel-weighted feature maps, and upsamples to input resolution.

    Args:
        model (nn.Module): FedOptiVision model.
        target_layer (nn.Module): The convolutional layer to visualize.

    Example:
        >>> gradcam = GradCAM(model, model.fundus_encoder.backbone.layer4[-1])
        >>> heatmap = gradcam(fundus_img, class_idx=0)
        >>> heatmap.shape
        (512, 512)
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients: Optional[torch.Tensor] = None
        self.activations: Optional[torch.Tensor] = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def __call__(
        self,
        fundus: torch.Tensor,
        class_idx: int,
        input_size: tuple = (512, 512)
    ) -> np.ndarray:
        """
        Generate Grad-CAM heatmap for a given class.

        Args:
            fundus (Tensor): Input fundus image, (1, 3, H, W).
            class_idx (int): Disease class index to visualize.
            input_size (tuple): Output heatmap spatial size.

        Returns:
            np.ndarray: Normalized heatmap, shape (H, W), values in [0, 1].
        """
        self.model.eval()
        fundus.requires_grad_(True)

        output = self.model(fundus=fundus)
        score = output['logits'][0, class_idx]

        self.model.zero_grad()
        score.backward()

        # Global average pool of gradients over spatial dims
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, H', W')
        cam = F.relu(cam)

        # Upsample to input resolution
        cam = F.interpolate(cam, size=input_size, mode='bilinear',
                            align_corners=False)
        cam = cam.squeeze().cpu().numpy()

        # Normalize to [0, 1]
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)

        return cam

    def overlay(
        self,
        image: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.4
    ) -> np.ndarray:
        """
        Overlay Grad-CAM heatmap on original image.

        Args:
            image (np.ndarray): Original image (H, W, 3), uint8.
            heatmap (np.ndarray): Normalized heatmap (H, W).
            alpha (float): Heatmap opacity. Default: 0.4.

        Returns:
            np.ndarray: Blended image (H, W, 3).
        """
        import cv2
        heatmap_uint8 = (heatmap * 255).astype(np.uint8)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        blended = (1 - alpha) * image + alpha * heatmap_rgb
        return np.clip(blended, 0, 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# SHAP
# ─────────────────────────────────────────────────────────────────────────────

class SHAPExplainer:
    """
    Perturbation-based SHAP attribution for image patch contributions.

    Estimates Shapley values by masking image patches and measuring
    the change in model output, providing model-agnostic feature attribution.

    Args:
        model (nn.Module): FedOptiVision model.
        patch_size (int): Size of each square patch in pixels. Default: 32.
        n_perturbations (int): Number of random mask samples. Default: 50.
        baseline (str): Baseline strategy: 'zeros' or 'mean'. Default: 'zeros'.

    Example:
        >>> explainer = SHAPExplainer(model, patch_size=32, n_perturbations=50)
        >>> attributions = explainer(fundus_img, class_idx=0)
        >>> attributions.shape   # (num_patches_h, num_patches_w)
    """

    def __init__(
        self,
        model: torch.nn.Module,
        patch_size: int = 32,
        n_perturbations: int = 50,
        baseline: str = 'zeros'
    ):
        self.model = model
        self.patch_size = patch_size
        self.n_perturbations = n_perturbations
        self.baseline = baseline

    def _get_patches(self, h: int, w: int) -> list:
        """Return list of (row_start, row_end, col_start, col_end) patch coords."""
        patches = []
        for r in range(0, h, self.patch_size):
            for c in range(0, w, self.patch_size):
                patches.append((r, min(r+self.patch_size, h),
                                 c, min(c+self.patch_size, w)))
        return patches

    @torch.no_grad()
    def __call__(
        self,
        fundus: torch.Tensor,
        class_idx: int
    ) -> np.ndarray:
        """
        Compute patch-level SHAP attributions via perturbation sampling.

        Args:
            fundus (Tensor): Input image, (1, 3, H, W).
            class_idx (int): Disease class index.

        Returns:
            np.ndarray: Attribution map, shape (num_patches_h, num_patches_w).
        """
        self.model.eval()
        device = fundus.device
        _, C, H, W = fundus.shape
        patches = self._get_patches(H, W)
        n_patches = len(patches)

        # Baseline image
        if self.baseline == 'zeros':
            baseline = torch.zeros_like(fundus)
        else:
            baseline = fundus.mean(dim=(2, 3), keepdim=True).expand_as(fundus)

        # Original prediction
        orig_score = self.model(fundus=fundus)['logits'][0, class_idx].item()

        attributions = np.zeros(n_patches)

        for _ in range(self.n_perturbations):
            # Random binary mask over patches
            mask_flags = np.random.randint(0, 2, size=n_patches)

            # Build masked image
            masked = fundus.clone()
            for i, (r0, r1, c0, c1) in enumerate(patches):
                if mask_flags[i] == 0:
                    masked[:, :, r0:r1, c0:c1] = baseline[:, :, r0:r1, c0:c1]

            masked_score = self.model(fundus=masked)['logits'][0, class_idx].item()
            delta = masked_score - orig_score

            # Attribute delta to unmasked patches (present in this sample)
            for i in range(n_patches):
                if mask_flags[i] == 1:
                    attributions[i] += delta

        attributions /= self.n_perturbations

        # Reshape to 2D patch grid
        n_rows = len(range(0, H, self.patch_size))
        n_cols = len(range(0, W, self.patch_size))
        return attributions.reshape(n_rows, n_cols)

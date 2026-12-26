"""Frozen lightweight pretrained visual backbones for 8GB VRAM Latent World Model.

Supported backbones (all strictly frozen, 0 trainable parameters):
  - dinov2_small       : facebook/dinov2-small  (22.06M params, feat_dim=384)
  - resnet18           : torchvision ResNet-18  (11.18M params, feat_dim=512)
  - mobilenet_v3_small : torchvision MobileNetV3-Small (1.52M params, feat_dim=576)

Input tensor shape : (B, 3, H, W) uint8 [0..255] or float32 [0..1]
Output tensor shape: (B, feat_dim) float32
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

DATA_ROOT = Path(os.environ.get("UNITREE_DATA_ROOT", "/home/violet/WorkSpace/Data/Embodied_AI/Unitree_G1"))
DEFAULT_DINOV2_DIR = DATA_ROOT / "pretrained_models" / "dinov2-small"
DEFAULT_TORCH_CACHE = DATA_ROOT / "pretrained_models" / "torch_cache"

BACKBONE_DIMS: dict[str, int] = {
    "dinov2_small": 1920,        # 5-region Spatial Pyramid: [CLS, Left, Center, Right, Lower-Near] (5 x 384)
    "resnet18": 512,
    "mobilenet_v3_small": 576,
}


class FrozenVisionBackbone(nn.Module):
    """Frozen visual encoder mapping RGB frames (B, 3, H, W) -> (B, D_v)."""

    def __init__(
        self,
        backbone_name: str = "dinov2_small",
        image_size: int = 128,
        dinov2_dir: str | Path | None = None,
        torch_cache_dir: str | Path | None = None,
    ) -> None:
        super().__init__()
        if backbone_name not in BACKBONE_DIMS:
            raise ValueError(f"Unsupported vision backbone: {backbone_name}. Choose from {list(BACKBONE_DIMS)}")

        self.backbone_name = backbone_name
        self.image_size = int(image_size)
        self.feat_dim = BACKBONE_DIMS[backbone_name]

        # Standard ImageNet mean/std buffers: shape (1, 3, 1, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1))

        if backbone_name == "dinov2_small":
            from transformers import AutoModel

            model_dir = Path(dinov2_dir) if dinov2_dir is not None else DEFAULT_DINOV2_DIR
            self.net = AutoModel.from_pretrained(str(model_dir), local_files_only=True)
            # DINOv2 uses 14x14 patches; 126x126 is nearest clean multiple of 14 to 128x128
            self.effective_size = (self.image_size // 14) * 14
            if self.effective_size < 56:
                self.effective_size = 126
        elif backbone_name == "resnet18":
            import torchvision.models as tv

            cache = Path(torch_cache_dir) if torch_cache_dir is not None else DEFAULT_TORCH_CACHE
            os.environ["TORCH_HOME"] = str(cache)
            torch.hub.set_dir(str(cache))
            base = tv.resnet18(weights=tv.ResNet18_Weights.DEFAULT)
            self.net = nn.Sequential(*list(base.children())[:-1], nn.Flatten(1))
            self.effective_size = self.image_size
        elif backbone_name == "mobilenet_v3_small":
            import torchvision.models as tv

            cache = Path(torch_cache_dir) if torch_cache_dir is not None else DEFAULT_TORCH_CACHE
            os.environ["TORCH_HOME"] = str(cache)
            torch.hub.set_dir(str(cache))
            base = tv.mobilenet_v3_small(weights=tv.MobileNet_V3_Small_Weights.DEFAULT)
            self.net = nn.Sequential(base.features, base.avgpool, nn.Flatten(1))
            self.effective_size = self.image_size

        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True):  # pragma: no cover - always kept in eval mode
        return super().train(False)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            rgb: (B, 3, H, W) uint8 in [0, 255] or float in [0, 1]
        Returns:
            feat: (B, feat_dim) float32
        """
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError(f"Expected rgb shape (B, 3, H, W), got {tuple(rgb.shape)}")
        in_dtype = self.mean.dtype
        x = rgb.to(device=self.mean.device, dtype=in_dtype)
        if rgb.dtype == torch.uint8 or x.max() > 1.5:
            x = x / 255.0
        if x.shape[-2] != self.effective_size or x.shape[-1] != self.effective_size:
            x = F.interpolate(
                x,
                size=(self.effective_size, self.effective_size),
                mode="bilinear",
                align_corners=False,
            )
        x = (x - self.mean) / self.std

        if self.backbone_name == "dinov2_small":
            out = self.net(pixel_values=x)
            cls_tok = out.last_hidden_state[:, 0, :]  # (B, 384)
            patches = out.last_hidden_state[:, 1:, :]  # (B, G*G, 384)
            B, N_p, C = patches.shape
            G = int(round(N_p ** 0.5))
            grid = patches.view(B, G, G, C)  # (B, H_grid, W_grid, 384)
            w1 = max(1, G // 3)
            w2 = max(w1 + 1, (2 * G) // 3)
            h_low = max(1, G // 2)
            # 5-region spatial pyramid preserves Left/Center/Right steering & Lower-Near obstacle cues!
            left_feat = grid[:, :, :w1, :].mean(dim=(1, 2))
            center_feat = grid[:, :, w1:w2, :].mean(dim=(1, 2))
            right_feat = grid[:, :, w2:, :].mean(dim=(1, 2))
            lower_feat = grid[:, h_low:, :, :].mean(dim=(1, 2))
            feat = torch.cat([cls_tok, left_feat, center_feat, right_feat, lower_feat], dim=-1)  # (B, 1920)
        else:
            feat = self.net(x)
        return feat.to(dtype=in_dtype)

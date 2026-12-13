"""Residual Anti-Aliased Dynamic Channel Filter (DCF-Res) for 3D PET Reconstruction.

Root-cause diagnosis from v2 (Composite L1+3D-SSIM+3D-Sobel + EMA + Cosine 80 ep) ablation:
  - PlainSampler (Base / Base+HAM) uses Conv3d(stride=1) + trilinear resize with NO ReLU and NO
    multiplicative 0.5x sigmoid damping, preserving signed high-frequency PET residual features
    (Base v2 = 33.329 dB, Base+HAM v2 = 33.422 dB / TTA 33.523 dB).
  - Original DCFDownsample/DCFUpsample applies stride=2 conv + hard ReLU + pure multiplicative
    `x * sigmoid(fc(GAP(x)))`, which clips negative signed features and attenuates gradients by
    ~0.5^6 across 6 cascaded down/up stages under high-frequency SSIM/Sobel supervision
    (Base+DCF v2 = 33.122 dB, Base+HAM+DCF v2 = 33.092 dB).

Fix (DCF-Res, +1 scalar parameter per stage, identical convolutional/MLP capacity):
  1. Anti-aliased Conv3d(stride=1) + trilinear down/up sampling (no strided-conv aliasing).
  2. Keep the transport feature map signed (no destructive hard ReLU clipping on the main path).
  3. Residual dynamic channel recalibration:
       y = h * (1 + gamma * (2 * sigmoid(FC(GAP(h))) - 1))
     where gamma is initialized to 0.0 so DCF-Res starts strictly at identity-matched PlainSampler
     transport and smoothly learns channel-selective amplification (>1) and noise suppression (<1).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualDynamicChannel3D(nn.Module):
    """Signed residual dynamic channel filter around identity (1.0)."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Global average pooling over (D, H, W)
        y = x.mean(dim=(2, 3, 4))
        w = self.fc(y).view(x.shape[0], x.shape[1], 1, 1, 1)
        # Centered in [-1, 1], scaled by learnable gamma (starts at 0 -> exact identity)
        scale = 1.0 + self.gamma * (2.0 * w - 1.0)
        return x * scale


class DCFResDownsample(nn.Module):
    """Anti-aliased Conv3d + trilinear 0.5x + residual dynamic channel recalibration."""

    def __init__(self, in_ch: int, out_ch: int, reduction: int = 4):
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.mod = ResidualDynamicChannel3D(out_ch, reduction=reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        h = F.interpolate(h, scale_factor=0.5, mode="trilinear", align_corners=False)
        return self.mod(h)


class DCFResUpsample(nn.Module):
    """Trilinear 2x + Conv3d + residual dynamic channel recalibration."""

    def __init__(self, in_ch: int, out_ch: int, reduction: int = 4):
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.mod = ResidualDynamicChannel3D(out_ch, reduction=reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.interpolate(x, scale_factor=2.0, mode="trilinear", align_corners=False)
        h = self.conv(h)
        return self.mod(h)


def upgrade_model_dcf_to_res(model: nn.Module) -> int:
    """In-place upgrade of every DCFDownsample / DCFUpsample module in SpachTransformer to DCF-Res.

    Copies existing conv weights when shapes match so initialization stays matched to Base/HAM.
    Returns number of replaced modules.
    """
    replaced = 0
    for name, module in list(model.named_modules()):
        cls = module.__class__.__name__
        if cls not in ("DCFDownsample", "DCFUpsample"):
            continue
        in_ch = module.conv.in_channels
        out_ch = module.conv.out_channels
        new_mod = DCFResDownsample(in_ch, out_ch) if cls == "DCFDownsample" else DCFResUpsample(in_ch, out_ch)
        with torch.no_grad():
            if new_mod.conv.weight.shape == module.conv.weight.shape:
                new_mod.conv.weight.copy_(module.conv.weight)
        # Set on parent
        parts = name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], new_mod)
        replaced += 1
    if replaced == 0:
        raise ValueError("No DCFDownsample/DCFUpsample modules found to upgrade to DCF-Res")
    return replaced

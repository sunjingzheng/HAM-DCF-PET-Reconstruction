"""Composite volumetric losses for high-fidelity 3D PET reconstruction.

Designed to address two observed bottlenecks in L1-only HAM-DCF training:
  1. Lower 3D whole-volume SSIM vs. strong 3D U-Net (0.9586 vs. 0.9627)
  2. Mild under-recovery on top-5% cortical hotspots (RC 0.8976 vs. 0.9234)

Loss = L1_weighted(pred, gt) + lambda_ssim * (1 - SSIM3D(pred, gt)) + lambda_grad * L1(Sobel3D(pred), Sobel3D(gt))
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from pet_baselines_ext import Sobel3D


def _gaussian_1d(win_size: int = 7, sigma: float = 1.5, device=None, dtype=None) -> torch.Tensor:
    coords = torch.arange(win_size, device=device, dtype=dtype) - win_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    return g / g.sum()


class SSIM3DLoss(nn.Module):
    """Differentiable 3D windowed SSIM loss matching data_range=1.0, win_size=7."""

    def __init__(self, win_size: int = 7, sigma: float = 1.5, data_range: float = 1.0):
        super().__init__()
        self.win_size = win_size
        self.pad = win_size // 2
        self.c1 = (0.01 * data_range) ** 2
        self.c2 = (0.03 * data_range) ** 2
        g1 = _gaussian_1d(win_size, sigma, dtype=torch.float32)
        g3 = torch.einsum("i,j,k->ijk", g1, g1, g1)
        self.register_buffer("window", g3.unsqueeze(0).unsqueeze(0))  # (1, 1, w, w, w)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Force full float32 (disable autocast so F.conv3d is never downcast to fp16)
        with torch.amp.autocast(device_type=pred.device.type, enabled=False):
            p = pred.float()
            t = target.float()
            w = self.window.to(device=p.device, dtype=torch.float32)
            mu_p = F.conv3d(p, w, padding=self.pad)
            mu_t = F.conv3d(t, w, padding=self.pad)
            mu_p2 = mu_p * mu_p
            mu_t2 = mu_t * mu_t
            mu_pt = mu_p * mu_t
            sig_p2 = (F.conv3d(p * p, w, padding=self.pad) - mu_p2).clamp(min=0.0)
            sig_t2 = (F.conv3d(t * t, w, padding=self.pad) - mu_t2).clamp(min=0.0)
            sig_pt = F.conv3d(p * t, w, padding=self.pad) - mu_pt
            num = (2.0 * mu_pt + self.c1) * (2.0 * sig_pt + self.c2)
            den = (mu_p2 + mu_t2 + self.c1) * (sig_p2 + sig_t2 + self.c2)
            ssim_map = num / den.clamp(min=1e-6)
            return 1.0 - ssim_map.mean()


class PETCompositeLoss(nn.Module):
    """Uptake-weighted L1 + 3D SSIM + 3D Sobel gradient preservation loss."""

    def __init__(
        self,
        lambda_ssim: float = 0.15,
        lambda_grad: float = 0.05,
        hotspot_alpha: float = 0.5,
    ):
        super().__init__()
        self.lambda_ssim = lambda_ssim
        self.lambda_grad = lambda_grad
        self.hotspot_alpha = hotspot_alpha
        self.ssim3d = SSIM3DLoss(win_size=7, sigma=1.5, data_range=1.0)
        self.sobel = Sobel3D()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=pred.device.type, enabled=False):
            p = pred.float()
            t = target.float()
            if self.hotspot_alpha > 0:
                weights = 1.0 + self.hotspot_alpha * t.clamp(min=0.0, max=1.0)
                l1 = (weights * (p - t).abs()).mean()
            else:
                l1 = F.l1_loss(p, t)
            loss = l1
            if self.lambda_ssim > 0:
                loss = loss + self.lambda_ssim * self.ssim3d(p, t)
            if self.lambda_grad > 0:
                gp = self.sobel.gradients(p)
                gt = self.sobel.gradients(t)
                loss = loss + self.lambda_grad * F.l1_loss(gp, gt)
            return loss

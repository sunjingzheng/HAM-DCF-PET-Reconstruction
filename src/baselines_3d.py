"""Unified-protocol 3D CNN baselines for ultra-low-dose PET reconstruction."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.skip = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        h = F.silu(self.gn1(self.conv1(x)), inplace=True)
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x), inplace=True)


class UNet3D(nn.Module):
    """Standard 3D Residual U-Net for volumetric PET denoising with global residual."""
    def __init__(self, in_ch: int = 1, out_ch: int = 1, base: int = 32):
        super().__init__()
        self.enc1 = ResBlock3D(in_ch, base)
        self.down1 = nn.Conv3d(base, base * 2, 3, stride=2, padding=1)
        self.enc2 = ResBlock3D(base * 2, base * 2)
        self.down2 = nn.Conv3d(base * 2, base * 4, 3, stride=2, padding=1)
        self.enc3 = ResBlock3D(base * 4, base * 4)
        self.down3 = nn.Conv3d(base * 4, base * 8, 3, stride=2, padding=1)
        self.bottleneck = ResBlock3D(base * 8, base * 8)

        self.up3 = nn.Conv3d(base * 8, base * 4, 3, padding=1)
        self.dec3 = ResBlock3D(base * 8, base * 4)
        self.up2 = nn.Conv3d(base * 4, base * 2, 3, padding=1)
        self.dec2 = ResBlock3D(base * 4, base * 2)
        self.up1 = nn.Conv3d(base * 2, base, 3, padding=1)
        self.dec1 = ResBlock3D(base * 2, base)
        self.out_conv = nn.Conv3d(base, out_ch, 3, padding=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        b = self.bottleneck(self.down3(e3))

        d3 = self.up3(F.interpolate(b, size=e3.shape[2:], mode="trilinear", align_corners=False))
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self.up2(F.interpolate(d3, size=e2.shape[2:], mode="trilinear", align_corners=False))
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(F.interpolate(d2, size=e1.shape[2:], mode="trilinear", align_corners=False))
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return x + self.out_conv(d1)


class Sobel3D(nn.Module):
    """Fixed 3D Sobel edge-enhancement filters (3 directional gradients + magnitude)."""
    def __init__(self):
        super().__init__()
        k1 = torch.tensor([1.0, 2.0, 1.0])
        kd = torch.tensor([-1.0, 0.0, 1.0])
        kz = torch.einsum("i,j,k->ijk", kd, k1, k1) / 16.0
        ky = torch.einsum("i,j,k->ijk", k1, kd, k1) / 16.0
        kx = torch.einsum("i,j,k->ijk", k1, k1, kd) / 16.0
        weight = torch.stack([kz, ky, kx], dim=0).unsqueeze(1)  # (3, 1, 3, 3, 3)
        self.register_buffer("weight", weight)

    def forward(self, x):
        grads = F.conv3d(x, self.weight.to(dtype=x.dtype, device=x.device), padding=1)
        mag = torch.sqrt((grads * grads).sum(dim=1, keepdim=True) + 1e-8)
        return torch.cat([x, grads, mag], dim=1)


class EDCNN3D(nn.Module):
    """3D Edge Enhancement-based Densely Connected Network (Liang et al., 2020) with global residual."""
    def __init__(self, in_ch: int = 1, out_ch: int = 1, growth: int = 24, n_layers: int = 8):
        super().__init__()
        self.sobel = Sobel3D()
        edge_ch = in_ch * 5  # raw + 3 grads + mag
        self.pointwise = nn.ModuleList()
        self.spatial = nn.ModuleList()
        ch = edge_ch
        for i in range(n_layers):
            if i == 0:
                self.pointwise.append(nn.Identity())
                self.spatial.append(nn.Conv3d(ch, growth, 3, padding=1))
            else:
                self.pointwise.append(nn.Conv3d(ch, growth, 1))
                self.spatial.append(nn.Conv3d(growth, growth, 3, padding=1))
            ch += growth
        self.out_p = nn.Conv3d(ch, growth, 1)
        self.out_s = nn.Conv3d(growth, out_ch, 3, padding=1)

    def forward(self, x):
        feats = [self.sobel(x)]
        for i, (pw, sp) in enumerate(zip(self.pointwise, self.spatial)):
            cat = torch.cat(feats, dim=1)
            h = F.leaky_relu(pw(cat), 0.1, inplace=True) if i > 0 else cat
            h = F.leaky_relu(sp(h), 0.1, inplace=True)
            feats.append(h)
        h = F.leaky_relu(self.out_p(torch.cat(feats, dim=1)), 0.1, inplace=True)
        return x + self.out_s(h)


def build_baseline(name: str):
    if name == "unet3d":
        return UNet3D(in_ch=1, out_ch=1, base=32)
    if name == "edcnn3d":
        return EDCNN3D(in_ch=1, out_ch=1, growth=24, n_layers=8)
    raise ValueError(f"Unknown baseline: {name}")

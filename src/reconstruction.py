"""Volumetric HAM-DCF reconstruction, revised Eqs.41–55 and Figure4."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .blocks import ChannelNorm3d, DCF, HAM3d


class MergePatches3d(nn.Module):
    """All eight disjoint voxel offsets, 8C→2C, spatial resolution halved."""
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels * 8)
        self.project = nn.Linear(channels * 8, channels * 2, bias=False)

    def forward(self, x):
        if any(size % 2 for size in x.shape[2:]):
            raise ValueError('Patch merging requires even spatial dimensions')
        blocks = [x[:, :, a::2, b::2, c::2] for a in range(2) for b in range(2) for c in range(2)]
        x = torch.cat(blocks, 1).movedim(1, -1)
        return self.project(self.norm(x)).movedim(-1, 1)


class SpatialSwinBranch(nn.Module):
    """Eq.48: patch4, stage1, merge, stage2. MONAI1.3.0 shifted-window blocks."""
    def __init__(self, base, depths=(4, 8), heads=(4, 8), window=(8, 8, 4),
                 drop_path=.3, activation_checkpoint=True):
        super().__init__()
        from monai.networks.nets.swin_unetr import BasicLayer
        self.embed = nn.Conv3d(1, 4 * base, 4, stride=4)
        self.embed_norm = ChannelNorm3d(4 * base)
        self.merge = MergePatches3d(4 * base)
        rates = torch.linspace(0, drop_path, sum(depths)).tolist()
        self.stage1 = BasicLayer(dim=4 * base, depth=depths[0], num_heads=heads[0],
            window_size=window, drop_path=rates[:depths[0]], qkv_bias=False,
            downsample=None, use_checkpoint=activation_checkpoint)
        self.stage2 = BasicLayer(dim=8 * base, depth=depths[1], num_heads=heads[1],
            window_size=window, drop_path=rates[depths[0]:], qkv_bias=False,
            downsample=None, use_checkpoint=activation_checkpoint)

    def forward(self, x):
        s1 = self.stage1(self.embed_norm(self.embed(x)))
        return s1, self.stage2(self.merge(s1))


class HAMDCFReconstruction(nn.Module):
    """Concatenate *before* decoder HAM, without unmentioned1x1 reductions.

    Unspecified decoder widths are explicit: Up outputs4C,2C,C; HAM widths
    after concatenation are12C,4C,2C. This is a documented reconstruction
    choice, not a claim about the unavailable historical checkpoint.
    """
    def __init__(self, base=16, backend='cuda', swin_depths=(4, 8), window=(8, 8, 4),
                 activation_checkpoint=True, drop_path=.3):
        super().__init__()
        self.activation_checkpoint = activation_checkpoint
        self.embed = nn.Conv3d(1, base, 3, padding=1, bias=False)
        self.encoder = nn.ModuleList([HAM3d(base * 2 ** i, 2 ** i, backend) for i in range(4)])
        self.down = nn.ModuleList([DCF(base * 2 ** i, base * 2 ** (i + 1), 3, 'down') for i in range(3)])
        self.swin = SpatialSwinBranch(base, swin_depths, (4, 8), window, drop_path, activation_checkpoint)
        self.up3, self.up2, self.up1 = [DCF(i * base, o * base, 3, 'up') for i, o in [(16, 4), (12, 2), (4, 1)]]
        self.decoder3 = HAM3d(12 * base, 4, backend)
        self.decoder2 = HAM3d(4 * base, 2, backend)
        self.decoder1 = HAM3d(2 * base, 1, backend)
        self.refinement = nn.ModuleList([HAM3d(2 * base, 1, backend) for _ in range(3)])
        self.output = nn.Conv3d(2 * base, 1, 3, padding=1, bias=False)

    def block(self, layer, x):
        if self.training and self.activation_checkpoint:
            return checkpoint(layer, x, use_reentrant=False, preserve_rng_state=True)
        return layer(x)

    def forward(self, x):
        if x.ndim != 5 or x.shape[1] != 1 or any(n % 8 for n in x.shape[2:]):
            raise ValueError('Expected [batch,1,H,W,D], spatial sizes divisible by8')
        z, enc = self.embed(x), []
        for i, block in enumerate(self.encoder):
            z = self.block(block, z)
            enc.append(z)
            if i < 3:
                z = self.down[i](z)
        s1, s2 = self.swin(x)
        latent = torch.cat([enc[3], s2], 1)
        z = self.block(self.decoder3, torch.cat([self.up3(latent), enc[2], s1], 1))
        z = self.block(self.decoder2, torch.cat([self.up2(z), enc[1]], 1))
        z = self.block(self.decoder1, torch.cat([self.up1(z), enc[0]], 1))
        for block in self.refinement:
            z = self.block(block, z)
        return x + self.output(z)

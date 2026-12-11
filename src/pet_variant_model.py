"""Model factories for matched PET reconstruction backbones."""
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parent
LEGACY_SOURCE = ROOT.parent / 'pet_legacy50_pair_20261108/legacy_source/Transformer'
MODES = {'mamba': ('mamba', False), 'mamba_dcf': ('mamba', True), 'ham_dcf': ('ham', True)}


class PlainSampler(nn.Module):
    """Use the archive's plain 3D convolution and interpolation operator."""

    def __init__(self, incoming, outgoing, scale):
        super().__init__()
        self.conv = nn.Conv3d(incoming, outgoing, 3, padding=1, bias=False)
        self.scale = scale

    def forward(self, x):
        return F.interpolate(self.conv(x), scale_factor=self.scale, mode='trilinear',
                             align_corners=False)


class MambaChannelBlock(nn.Module):
    """Keep the canonical channel block's Mamba and feed-forward layers."""

    def __init__(self, block):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = block.norm1, block.norm2, block.norm3
        self.mamba, self.gdfn, self.gcfn = block.mamba, block.gdfn, block.gcfn

    def forward(self, x):
        z = self.norm1(x)
        m = self.mamba(z.flatten(2).transpose(1, 2)).transpose(1, 2).reshape_as(x)
        x = x + m
        x = x + self.gdfn(self.norm2(x))
        return x + self.gcfn(self.norm3(x))


class SpatialFeedForwardBlock(nn.Module):
    """Retain the spatial block's original token MLP, skipping its attention residual."""

    def __init__(self, block):
        super().__init__()
        self.norm2, self.mlp, self.drop_path = block.norm2, block.mlp, block.drop_path
        self.use_checkpoint = getattr(block, 'use_checkpoint', False)

    def feed_forward(self, x):
        return self.drop_path(self.mlp(self.norm2(x)))

    def forward(self, x, mask_matrix=None):
        if self.use_checkpoint and self.training:
            from torch.utils.checkpoint import checkpoint

            return x + checkpoint(self.feed_forward, x, use_reentrant=False)
        return x + self.feed_forward(x)


def disable_window_attention(stages):
    for stage in stages:
        stage.blocks = nn.ModuleList(SpatialFeedForwardBlock(block) for block in stage.blocks)


def rebuilt_variant(variant, **options):
    from hamdcf.reconstruction import HAMDCFReconstruction

    model = HAMDCFReconstruction(**options)
    channel, dcf = MODES[variant]
    base = options.get('base', 16)
    if channel == 'mamba':
        model.encoder = nn.ModuleList(MambaChannelBlock(block) for block in model.encoder)
        model.decoder3 = MambaChannelBlock(model.decoder3)
        model.decoder2 = MambaChannelBlock(model.decoder2)
        model.decoder1 = MambaChannelBlock(model.decoder1)
        model.refinement = nn.ModuleList(MambaChannelBlock(block) for block in model.refinement)
        disable_window_attention((model.swin.stage1, model.swin.stage2))
    if not dcf:
        model.down = nn.ModuleList(PlainSampler(base * 2 ** i, base * 2 ** (i + 1), .5)
                                   for i in range(3))
        model.up3, model.up2, model.up1 = [PlainSampler(i * base, o * base, 2.)
                                         for i, o in ((16, 4), (12, 2), (4, 1))]
    return model


def legacy_variant(variant, **options):
    sys.path.insert(0, str(LEGACY_SOURCE))
    from model import SpachTransformer as source

    if Path(source.__file__).resolve().parent != LEGACY_SOURCE / 'model':
        raise ImportError('Unexpected archived Spach Transformer source')
    if source.VARIANTS[variant] != MODES[variant]:
        raise ValueError('The archived Spach variant flags changed')
    model = source.SpachTransformer(variant=variant, **options)
    if MODES[variant][0] == 'mamba':
        disable_window_attention(model.swin.layers)
    return model


def verify_mamba_ablation(family, model):
    """Verify attention is absent while spatial patch processing is retained."""
    if family == 'rebuilt':
        blocks = [*model.encoder, model.decoder3, model.decoder2, model.decoder1, *model.refinement]
        if not all(isinstance(block, MambaChannelBlock) for block in blocks):
            raise ValueError('Rebuilt channel branch still contains HAM blocks')
        stages = (model.swin.stage1, model.swin.stage2)
    else:
        mixers = [layer for layer in model.modules() if hasattr(layer, 'use_attn')]
        expected = any(layer.__class__.__name__ == 'HybridAttentionMamba' for layer in mixers)
        if not expected or any(layer.use_attn for layer in mixers):
            raise ValueError('Legacy channel branch still contains HAM attention')
        stages = model.swin.layers
    if not all(stage.blocks and all(isinstance(block, SpatialFeedForwardBlock) for block in stage.blocks)
               for stage in stages):
        raise ValueError('Spatial stage still contains an attention block')
    if {'MDTA', 'Attention', 'WindowAttention'} & {type(layer).__name__ for layer in model.modules()}:
        raise ValueError('Unexpected self-attention module remaining after structural ablation')


def build_model(config):
    if config['task'] != 'reconstruction':
        raise ValueError('PET structural ablation requires reconstruction')
    family, variant = config['family'], config['variant']
    return {'rebuilt': rebuilt_variant, 'legacy': legacy_variant}[family](variant, **config['model'])


def canonical_key(key, family):
    if family != 'legacy':
        return key
    return key.replace('.attn.attn.', '.attn.').replace('.body.0.weight', '.conv.weight')


def initialize_matched(config, model):
    """Match all corresponding parameter tensors from a fresh untrained full model."""
    family = config['family']
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config['seed'])
        template = build_model({**config, 'variant': 'ham_dcf'})
    reference = {}
    for name, value in template.state_dict().items():
        key = canonical_key(name, family)
        if key in reference:
            raise ValueError(f'Ambiguous full-model tensor for {key}')
        reference[key] = value
    initialized, unmatched = {}, []
    for name, value in model.state_dict().items():
        match = reference.get(canonical_key(name, family))
        if match is None or match.shape != value.shape:
            unmatched.append(name)
        else:
            initialized[name] = match
    if unmatched:
        raise ValueError(f'Variant tensors have no matching fresh initialization: {unmatched}')
    model.load_state_dict(initialized, strict=True)
    return len(initialized)

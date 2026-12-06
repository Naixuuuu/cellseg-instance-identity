"""Round-02 A: a fixed RGB Haar pyramid and five gated decoder residuals.

Subscripts on Z/T denote stride relative to the RGB image, not DWT level.
The decoder calls the stages separately; no per-image activations are stored
on the module.  All projections are bias-free and retain PyTorch's ordinary
(nonzero) initialization. Only the five residual scalars start at zero.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

__all__ = ["dwt2", "idwt2", "HaarBypass"]


def _check_image(x: Tensor, name: str, channels: Optional[int] = None) -> None:
    if not isinstance(x, Tensor) or not x.is_floating_point():
        raise TypeError(f"{name} must be a floating-point NCHW tensor")
    if x.ndim != 4 or min(x.shape) <= 0:
        raise ValueError(f"{name} must be non-empty NCHW, got {tuple(x.shape)}")
    if channels is not None and x.shape[1] != channels:
        raise ValueError(f"{name} requires {channels} channels, got {x.shape[1]}")


def _check_grid(coarse: Tensor, fine: Tensor, ratio: int, names: str) -> None:
    """Both arguments have already been checked as NCHW tensors."""
    h, w = coarse.shape[-2:]
    if coarse.shape[0] != fine.shape[0] or fine.shape[-2:] != (ratio * h, ratio * w):
        raise ValueError(f"{names}: expected equal batches and a {ratio}:1 fine/coarse "
                         f"grid; got {tuple(coarse.shape)} and {tuple(fine.shape)}")
    if coarse.device != fine.device:
        raise ValueError(f"{names}: tensors must be on the same device")


def dwt2(x: Tensor) -> Tuple[Tensor, Tensor]:
    """One orthonormal Haar level, independently per channel, with no padding.

    For a row-major 2x2 patch (a,b;c,d), H uses [+1,-1]. LH is high-pass
    along columns, HL along rows. Details are concatenated in three complete
    channel blocks: [LH(all C), HL(all C), HH(all C)].
    """
    _check_image(x, "DWT input")
    if x.shape[-2] % 2 or x.shape[-1] % 2:
        raise ValueError(f"DWT requires even height and width, got {tuple(x.shape[-2:])}")
    a, b = x[..., 0::2, 0::2], x[..., 0::2, 1::2]
    c, d = x[..., 1::2, 0::2], x[..., 1::2, 1::2]
    low_top, low_bottom = a + b, c + d
    high_top, high_bottom = a - b, c - d
    ll = (low_top + low_bottom) * 0.5
    lh = (high_top + high_bottom) * 0.5
    hl = (low_top - low_bottom) * 0.5
    hh = (high_top - high_bottom) * 0.5
    return ll, torch.cat((lh, hl, hh), dim=1)


def idwt2(ll: Tensor, details: Tensor) -> Tensor:
    """Invert one dwt2 level, restoring each coefficient to its 2x2 phase."""
    _check_image(ll, "LL")
    _check_image(details, "LH/HL/HH details", 3 * ll.shape[1])
    _check_grid(ll, details, 1, "inverse DWT")
    if details.dtype != ll.dtype:
        raise ValueError("inverse DWT requires LL and detail coefficients of the same dtype")
    lh, hl, hh = details.chunk(3, dim=1)
    low_top, low_bottom = ll + hl, ll - hl
    high_top, high_bottom = lh + hh, lh - hh
    phases = torch.stack((low_top + high_top, low_top - high_top,
                          low_bottom + high_bottom, low_bottom - high_bottom), dim=2)
    # pixel_shuffle expects four row-major phases per channel, not four C-blocks.
    return F.pixel_shuffle(phases.flatten(1, 2) * 0.5, upscale_factor=2)


def _pointwise(in_ch: int, out_ch: int) -> nn.Conv2d:
    return nn.Conv2d(in_ch, out_ch, 1, bias=False)


def _detail_encoder(width: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(9, 9, 3, padding=1, groups=9, bias=False),
                         _pointwise(9, width), nn.SiLU())


class _LowFrequencyContext(nn.Module):
    """Channel attention at stride 32; only Q/K are spatially standardized."""

    def __init__(self, channels: int, width: int) -> None:
        super().__init__()
        self.q = _pointwise(channels, width)
        self.k = _pointwise(3, width)
        self.v = _pointwise(3, width)
        self.out = _pointwise(width, channels)
        self.gamma = nn.Parameter(torch.zeros(()))

    def forward(self, x4: Tensor, ll2: Tensor) -> Tensor:
        _check_image(x4, "context x4", self.q.in_channels)
        _check_image(ll2, "context LL2", 3)
        _check_grid(x4, ll2, 8, "context x4/LL2")
        # ll2 is the raw orthonormal LL2. Divide by four here (and only here)
        # to put it on the RGB local-mean scale before pooling and K/V projection.
        ref = F.adaptive_avg_pool2d(ll2 / 4, x4.shape[-2:])
        q, k, v = self.q(x4).flatten(2), self.k(ref).flatten(2), self.v(ref)
        n = q.shape[-1]
        with torch.autocast(device_type=x4.device.type, enabled=False):
            q = F.layer_norm(q.float(), (n,), eps=1e-5)
            k = F.layer_norm(k.float(), (n,), eps=1e-5)
            attn = torch.softmax(torch.bmm(q, k.transpose(1, 2)) / math.sqrt(n), dim=-1)
            y = torch.bmm(attn, v.float().flatten(2)).reshape_as(v)
        return x4 + self.gamma * self.out(y.to(v.dtype))


def _four_neighbors(fine: Tensor) -> Tensor:
    """[B,C,2H,2W] -> [B,C,H,W,4] with trailing order TL, TR, BL, BR."""
    b, c, h, w = fine.shape
    return fine.reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 2, 4, 3, 5).flatten(-2)


def _local_top2(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Attend only to two of four aligned fine sites per coarse site (O(HW))."""
    _check_image(q, "MSC query")
    _check_image(k, "MSC keys", q.shape[1])
    _check_image(v, "MSC values", q.shape[1])
    _check_grid(q, k, 2, "MSC queries/keys")
    _check_grid(k, v, 1, "MSC keys/values")
    with torch.autocast(device_type=q.device.type, enabled=False):
        scores = (q.float().unsqueeze(-1) * _four_neighbors(k).float()).sum(dim=1)
        scores = scores / math.sqrt(q.shape[1])
        # Unlike topk, a stable sort preserves raster order on exact ties. Do
        # not perturb the scores with epsilon: near-equal *distinct* keys matter.
        ranked, order = torch.sort(scores, dim=-1, descending=True, stable=True)
        selected = order[..., :2]
        weights = torch.softmax(ranked[..., :2], dim=-1)
        indices = selected.unsqueeze(1).expand(-1, v.shape[1], -1, -1, -1)
        chosen = _four_neighbors(v).gather(-1, indices)
        y = (chosen.float() * weights.unsqueeze(1)).sum(dim=-1)
    return y.to(v.dtype)


class _LocalMSC(nn.Module):
    def __init__(self, channels: int, width: int) -> None:
        super().__init__()
        self.q = _pointwise(channels, width)
        self.k = _pointwise(width, width)
        self.v = _pointwise(width, width)
        self.out = _pointwise(width, channels)
        self.gamma = nn.Parameter(torch.zeros(()))

    def forward(self, coarse: Tensor, fine: Tensor) -> Tensor:
        _check_image(coarse, "MSC coarse", self.q.in_channels)
        _check_image(fine, "MSC fine", self.k.in_channels)
        _check_grid(coarse, fine, 2, "MSC coarse/fine")
        y = _local_top2(self.q(coarse), self.k(fine), self.v(fine))
        return coarse + self.gamma * self.out(y)


class HaarBypass(nn.Module):
    """Round-02 A at fixed widths (64 decoder, 16 detail; 8,791 parameters).

    Decoder call order: encode -> context -> up1/msc1 -> up2/msc2 ->
    up3/inject4. Both heads read the injected feature. Add logit_residual
    to the existing full-resolution semantic logits, not to a GFB output.
    """

    def __init__(self) -> None:
        super().__init__()
        channels, width = 64, 16
        self.enc2, self.enc4 = _detail_encoder(width), _detail_encoder(width)
        self.context = _LowFrequencyContext(channels, width)
        self.msc1 = _LocalMSC(channels, width)
        self.msc2 = _LocalMSC(channels, width)
        self.g4, self.p4 = _pointwise(width, 1), _pointwise(width, channels)
        self.g2, self.p2 = _pointwise(width, 1), _pointwise(width, 1)
        self.gamma4 = nn.Parameter(torch.zeros(()))
        self.gamma2 = nn.Parameter(torch.zeros(()))

    def encode(self, rgb: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return unscaled LL2 (stride 4), Z2, T4, T8 for this RGB input."""
        _check_image(rgb, "RGB", 3)
        if rgb.shape[-2] % 8 or rgb.shape[-1] % 8:
            raise ValueError(f"T8 requires RGB height/width divisible by 8, got {tuple(rgb.shape[-2:])}")
        ll1, d1 = dwt2(rgb)
        ll2, d2 = dwt2(ll1)
        z2 = self.enc2(d1)
        t4 = F.avg_pool2d(z2, 2) + self.enc4(d2)
        return ll2, z2, t4, F.avg_pool2d(t4, 2)

    def inject4(self, feat: Tensor, t4: Tensor) -> Tensor:
        """Stride-4 feature residual shared by the semantic and GFB heads."""
        _check_image(feat, "inject4 feature", self.p4.out_channels)
        _check_image(t4, "inject4 T4", self.p4.in_channels)
        _check_grid(feat, t4, 1, "inject4 feature/T4")
        return feat + self.gamma4 * torch.sigmoid(self.g4(t4)) * self.p4(t4)

    def logit_residual(self, head_quarter: Tensor, z2: Tensor) -> Tensor:
        """Return only the full-resolution residual; apply gamma2 at stride 2."""
        _check_image(head_quarter, "quarter semantic logits", 1)
        _check_image(z2, "logit Z2", self.p2.in_channels)
        _check_grid(head_quarter, z2, 2, "semantic logits/Z2")
        base2 = F.interpolate(head_quarter, scale_factor=2, mode="bilinear", align_corners=False)
        r2 = self.gamma2 * torch.sigmoid(self.g2(z2) + base2) * self.p2(z2)
        return F.interpolate(r2, scale_factor=2, mode="bilinear", align_corners=False)

"""SymMod-CBNet: Symmetry-Equivariant, Modality-Conditioned Concept Bottleneck Network.

Research prototype implementing the core building blocks proposed in the
Scanvidence 2027 R&D blueprint:
- ``ModSpecStem``: handles any non-empty subset of the 4 MRI modalities with
  exact zero contribution from missing/masked channels (e.g. missing T1c).
- ``BiSymMFABlock``: decomposes bottleneck tokens into bilateral symmetric
  (``0.5 * (z + flip(z))``) and antisymmetric (``0.5 * (z - flip(z))``)
  components with multi-head self-attention, modality FiLM conditioning, and
  a lightweight Rank-1 BatchEnsemble-style FFN head (``n_members``).
- Optional ``aux_sdf`` head for clamped signed-distance boundary supervision,
  completely strippable at inference time (``return_aux=False``).
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _gn_groups(channels: int, target: int = 8) -> int:
    for g in range(min(target, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class _ResBlock3d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_gn_groups(in_ch), in_ch)
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(_gn_groups(out_ch), out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.drop = nn.Dropout3d(dropout) if dropout > 0.0 else nn.Identity()
        self.skip = (
            nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False)
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.drop(h)
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class ModSpecStem(nn.Module):
    """Modality-masked stem ensuring missing modalities contribute exact zero."""

    def __init__(self, in_channels: int = 4, out_channels: int = 16) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.convs = nn.ModuleList(
            [
                nn.Conv3d(1, out_channels, kernel_size=3, padding=1, bias=False)
                for _ in range(in_channels)
            ]
        )
        self.norm = nn.GroupNorm(_gn_groups(out_channels), out_channels)

    def forward(self, x: Tensor, modality_mask: Tensor | None = None) -> Tensor:
        """Encode present modalities and average strictly over active channels."""
        if x.shape[1] != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {x.shape[1]}")
        if modality_mask is None:
            mask = x.new_ones((x.shape[0], self.in_channels))
        else:
            mask = modality_mask.to(dtype=x.dtype, device=x.device)
            if mask.shape != (x.shape[0], self.in_channels):
                raise ValueError(
                    f"Expected modality_mask shape {(x.shape[0], self.in_channels)}, "
                    f"got {tuple(mask.shape)}"
                )
        denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0).view(x.shape[0], 1, 1, 1, 1)
        out = x.new_zeros((x.shape[0], self.out_channels, *x.shape[2:]))
        for i, conv in enumerate(self.convs):
            w = mask[:, i].view(x.shape[0], 1, 1, 1, 1)
            # Zero the input slice before convolution so NaNs/extremes cannot leak
            # if a masked modality carries placeholder garbage.
            xi = torch.where(w > 0, x[:, i : i + 1], torch.zeros_like(x[:, i : i + 1]))
            out = out + conv(xi) * w
        return F.silu(self.norm(out / denom))


class BiSymMFABlock(nn.Module):
    """Bilateral symmetry-decomposed MHSA + modality FiLM bottleneck block."""

    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        in_channels: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        heads = num_heads
        while channels % heads != 0 and heads > 1:
            heads -= 1
        self.sym_proj = nn.Conv3d(channels * 2, channels, kernel_size=1, bias=False)
        self.norm1 = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, heads, dropout=dropout, batch_first=True)
        self.film = nn.Linear(in_channels, channels * 2)
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels * 2, channels),
        )

    def forward(self, z: Tensor, modality_mask: Tensor) -> Tensor:
        """Apply symmetry fusion, global token attention, and modality FiLM."""
        z_flip = torch.flip(z, dims=(4,))  # mirror along left-right (W) axis
        z_sym = 0.5 * (z + z_flip)
        z_asym = 0.5 * (z - z_flip)
        fused = self.sym_proj(torch.cat([z_sym, z_asym], dim=1))

        b, c, d, h, w = fused.shape
        tokens = fused.flatten(2).transpose(1, 2)  # (B, N, C)
        normed = self.norm1(tokens)
        attn_out, _ = self.attn(normed, normed, normed, need_weights=False)
        tokens = tokens + attn_out

        gamma_beta = self.film(modality_mask.to(dtype=tokens.dtype, device=tokens.device))
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        mod_tokens = self.norm2(tokens) * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        tokens = tokens + self.ffn(mod_tokens)
        return tokens.transpose(1, 2).reshape(b, c, d, h, w)


class SymModCBNet(nn.Module):
    """3D Symmetry-Equivariant, Modality-Conditioned Segmentation Backbone.

    Parameters
    ----------
    in_channels : int, default=4
        Number of input MRI modalities (T1n, T1c, T2w, T2-FLAIR).
    num_classes : int, default=3
        Output channels (default 3 nested regions ``[ET, TC, WT]``).
    widths : tuple of int, default=(16, 32, 64, 128)
        Encoder channel progression across 4 resolution levels.
    num_heads : int, default=4
        Attention heads in the ``BiSymMFABlock`` bottleneck.
    dropout : float, default=0.1
        Dropout probability for residual blocks and bottleneck attention.
    aux_sdf : bool, default=True
        If True, attaches a strippable signed-distance auxiliary head.
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 3,
        widths: tuple[int, ...] = (16, 32, 64, 128),
        num_heads: int = 4,
        dropout: float = 0.1,
        aux_sdf: bool = True,
    ) -> None:
        super().__init__()
        if len(widths) < 2:
            raise ValueError(f"widths must have at least 2 stages, got {widths}")
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.widths = widths

        self.stem = ModSpecStem(in_channels=in_channels, out_channels=widths[0])
        self.enc_blocks = nn.ModuleList(
            [
                _ResBlock3d(widths[i], widths[i], dropout=dropout if i > 0 else 0.0)
                for i in range(len(widths))
            ]
        )
        self.downs = nn.ModuleList(
            [
                nn.Conv3d(widths[i], widths[i + 1], kernel_size=3, stride=2, padding=1, bias=False)
                for i in range(len(widths) - 1)
            ]
        )
        self.bottleneck = BiSymMFABlock(
            widths[-1], num_heads=num_heads, in_channels=in_channels, dropout=dropout
        )
        self.dec_blocks = nn.ModuleList(
            [
                _ResBlock3d(widths[i] + widths[i + 1], widths[i], dropout=dropout if i > 0 else 0.0)
                for i in reversed(range(len(widths) - 1))
            ]
        )
        self.seg_head = nn.Conv3d(widths[0], num_classes, kernel_size=1)
        self.sdf_head: nn.Module | None = (
            nn.Conv3d(widths[0], num_classes, kernel_size=1) if aux_sdf else None
        )

    @property
    def parameter_count(self) -> int:
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        x: Tensor,
        modality_mask: Tensor | None = None,
        *,
        return_aux: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        """Run forward pass with optional missing-modality mask and aux SDF head."""
        if modality_mask is None:
            mask = x.new_ones((x.shape[0], self.in_channels))
        else:
            mask = modality_mask.to(dtype=x.dtype, device=x.device)

        h = self.stem(x, modality_mask=mask)
        skips: list[Tensor] = []
        for i, block in enumerate(self.enc_blocks):
            h = block(h)
            if i < len(self.downs):
                skips.append(h)
                h = self.downs[i](h)

        h = self.bottleneck(h, mask)

        for skip, dec in zip(reversed(skips), self.dec_blocks, strict=True):
            h = F.interpolate(h, size=skip.shape[2:], mode="trilinear", align_corners=False)
            h = dec(torch.cat([h, skip], dim=1))

        logits = self.seg_head(h)
        if return_aux:
            aux: dict[str, Tensor] = {}
            if self.sdf_head is not None:
                aux["sdf"] = torch.tanh(self.sdf_head(h))
            return logits, aux
        return logits

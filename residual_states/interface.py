"""Reference PyTorch implementation of Reading and Writing Residual States for DiTs.

This module provides a minimal, self-contained implementation of the multi-stream
residual interface introduced in:
    "Reading and Writing Residual States for Diffusion Transformers" (ICLR 2027)

Equations referenced below correspond directly to Section 3 of the paper:
  - Direction-calibrated reader (Section 3.2, Eq. 1-2, 5; Table 3)
  - Radial / tangent update decomposition (Section 3.3, Eq. 6)
  - Zero-initialized noise-conditioned tangent writer (Section 3.3, Eq. 3, 7-8; Table 4)

All parameter names, shapes, and initialization order in ``ResidualStateInterface``
and ``UpdateGeometry`` match ``GatedResidual`` bit-for-bit, so trained checkpoints
from ``paired_official``, ``latent_official``, and ``lakonlab`` load interchangeably
with ``strict=True``.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def calibrate_read_geometry(
    mixed: torch.Tensor,
    normed_streams: torch.Tensor,
    mode: str = "direction",
    eps: float = 1e-6,
) -> torch.Tensor:
    """Decouple read direction from read magnitude (Section 3.2, Eq. 5; Table 3).

    Args:
        mixed: Adaptive stream mixture ``m_l`` of shape ``(..., D)``.
        normed_streams: Normalized stream states ``x_hat`` of shape ``(..., K, D)``.
        mode: One of ``'direction'`` (Ours, Eq. 5), ``'full'`` (uncalibrated Readx2),
            or ``'amplitude'`` (magnitude-only control in Table 3).
        eps: Numerical floor for RMS division.
    """
    if mode == "full":
        return mixed
    reference = normed_streams.mean(dim=-2).float()
    value = mixed.float()
    ref_rms = reference.square().mean(dim=-1, keepdim=True).clamp_min(eps**2).sqrt()
    rms = value.square().mean(dim=-1, keepdim=True).clamp_min(eps**2).sqrt()
    if mode == "direction":
        out = value * (ref_rms / rms.clamp_min(eps))
    elif mode == "amplitude":
        out = reference * (rms / ref_rms.clamp_min(eps))
    else:
        raise ValueError(f"Unsupported read geometry mode: {mode!r}")
    return out.to(dtype=mixed.dtype)


def decompose_radial_tangent(
    state: torch.Tensor,
    update: torch.Tensor,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Orthogonal decomposition of a branch update relative to stream state (Eq. 6).

    Given stream state ``x_k`` and branch update ``u_k``, returns ``(u_parallel, u_perp)``
    computed in FP32 such that ``u_k = u_parallel + u_perp`` and ``<u_perp, x_k> = 0``.
    """
    h = state.float()
    u = update.float()
    denom = h.square().sum(dim=-1, keepdim=True).clamp_min(eps)
    radial = h * ((h * u).sum(dim=-1, keepdim=True) / denom)
    tangent = u - radial
    return radial, tangent


class UpdateGeometry(nn.Module):
    """Zero-initialized noise-conditioned geometric update modulator (Eq. 7-8).

    Computes bounded per-sample modulation from the diffusion timestep embedding:
        ``delta(t) = 0.25 * tanh(<RMSNorm(t), control> + bias)``

    At initialization ``control = 0`` and ``bias = 0``, so ``delta(t) = 0`` and every
    branch update reduces identically to ``u_k``.

    Supported ``component`` modes (Table 4 & Finding 5):
      - ``'tangent'`` (Ours, Eq. 8): ``u_k + delta(t) * u_{k,perp}``
      - ``'radial'``: ``u_k + delta(t) * u_{k,parallel}``
      - ``'full'``: ``u_k + delta(t) * u_k``
      - ``'norm_tangent'`` (Finding 5): tangent modulation + post-modulation L2 norm match
      - ``'radial_tangent'`` (Finding 5): dual controllers for radial and tangent components
    """

    VALID_COMPONENTS = ("tangent", "radial", "full", "norm_tangent", "radial_tangent")

    def __init__(self, width: int, component: str = "tangent") -> None:
        super().__init__()
        if component not in self.VALID_COMPONENTS:
            raise ValueError(
                f"Unsupported update geometry component {component!r}; "
                f"expected one of {self.VALID_COMPONENTS}"
            )
        self.component = component
        out_dim = 2 if component == "radial_tangent" else 1
        self.control = nn.Parameter(torch.zeros(out_dim, width))
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def coefficient(self, time_embedding: torch.Tensor) -> torch.Tensor:
        if time_embedding is None:
            raise ValueError("UpdateGeometry requires timestep-only conditioning `time_embedding`.")
        t = F.rms_norm(time_embedding.float(), (time_embedding.shape[-1],))
        pre = F.linear(t, self.control.float(), self.bias.float())
        return 0.25 * torch.tanh(pre)

    def forward(
        self,
        state: torch.Tensor,
        update: torch.Tensor,
        time_embedding: torch.Tensor,
    ) -> torch.Tensor:
        u = update.float()
        delta = self.coefficient(time_embedding)
        while delta.ndim < u.ndim:
            delta = delta.unsqueeze(1)

        if self.component == "full":
            return (u + delta * u).to(dtype=update.dtype)

        radial, tangent = decompose_radial_tangent(state, update)
        if self.component == "radial":
            return (u + delta * radial).to(dtype=update.dtype)
        if self.component == "tangent":
            return (u + delta * tangent).to(dtype=update.dtype)

        v = u + delta[..., :1] * tangent
        if self.component == "radial_tangent":
            v = v + delta[..., 1:] * radial
        else:  # norm_tangent
            scale = (
                (u.square().sum(dim=-1, keepdim=True) + 1e-12)
                / (v.square().sum(dim=-1, keepdim=True) + 1e-12)
            ).sqrt()
            v = v * scale
        return v.to(dtype=update.dtype)


class StaticTangentWriter(UpdateGeometry):
    """One learned scalar per sublayer without noise conditioning (Table 4)."""

    def __init__(self) -> None:
        nn.Module.__init__(self)
        self.component = "tangent"
        self.bias = nn.Parameter(torch.zeros(1))

    def coefficient(self, time_embedding: torch.Tensor) -> torch.Tensor:
        batch = 1 if time_embedding is None else time_embedding.shape[0]
        return (0.25 * torch.tanh(self.bias.float())).reshape(1, 1).expand(batch, 1)


class NoiseConditionedTangentWriter(UpdateGeometry):
    """Convenience alias for the default zero-initialized noise-conditioned tangent writer."""

    def __init__(self, width: int) -> None:
        super().__init__(width=width, component="tangent")


class ResidualStateInterface(nn.Module):
    """Multi-stream residual reader + writer interface around a single sublayer.

    Stores ``K`` parallel width-``D`` residual streams flattened along the channel
    dimension as ``(..., K * D)`` while exposing a normal width-``D`` view to the
    wrapped Attention or MLP sublayer:

      1. ``view, cache = interface.mix(streams)``          # Calibrated read (Eq. 1-2, 5)
      2. ``sublayer_out = sublayer(modulate(view))``       # Unchanged width-D sublayer
      3. ``streams = interface.combine(gated_out, cache, diffusion_cond=t_emb)``  # Tangent write (Eq. 3, 6-8)
    """

    def __init__(
        self,
        hidden_size: int,
        num_branches: int = 2,
        bottleneck_dim: Optional[int] = 24,
        eps: float = 1e-6,
        use_combine: bool = True,
        read_multiplier: float = 2.0,
        read_mode: str = "dynamic",
        write_mode: str = "dynamic",
        read_geometry: str = "direction",
        writer_geometry: Optional[str] = "tangent",
        static_writer: bool = False,
    ) -> None:
        super().__init__()
        if num_branches < 2:
            raise ValueError(f"ResidualStateInterface requires num_branches >= 2, got {num_branches}.")
        if bottleneck_dim is None:
            bottleneck_dim = max(1, hidden_size // 8)
        if bottleneck_dim <= 0:
            raise ValueError(f"bottleneck_dim must be > 0, got {bottleneck_dim}.")
        if read_multiplier <= 0:
            raise ValueError(f"read_multiplier must be > 0, got {read_multiplier}.")
        if read_mode not in {"dynamic", "static"}:
            raise ValueError(f"read_mode must be 'dynamic' or 'static', got {read_mode!r}.")
        if write_mode not in {"dynamic", "shared", "static"}:
            raise ValueError(f"write_mode must be 'dynamic', 'shared', or 'static', got {write_mode!r}.")
        if not use_combine and write_mode != "dynamic":
            raise ValueError(f"Read-only ResidualStateInterface cannot set write_mode={write_mode!r}.")

        self.hidden_size = int(hidden_size)
        self.num_branches = int(num_branches)
        self.bottleneck_dim = int(bottleneck_dim)
        self.eps = float(eps)
        self.use_combine = bool(use_combine)
        self.read_multiplier = float(read_multiplier)
        self.read_mode = read_mode
        self.write_mode = write_mode
        self.read_geometry = read_geometry
        self.flat_hidden_size = self.num_branches * self.hidden_size

        self.norm_weight = nn.Parameter(torch.ones(self.num_branches, self.hidden_size))
        self.input_mix_weight_down = nn.Linear(self.flat_hidden_size, self.bottleneck_dim, bias=False)
        self.input_mix_weight_up = nn.Linear(self.bottleneck_dim, self.flat_hidden_size, bias=False)
        if self.use_combine:
            self.block_inject_weight = nn.Linear(self.flat_hidden_size, self.num_branches, bias=False)

        if self.use_combine and writer_geometry is not None:
            self.update_geometry: Optional[UpdateGeometry] = (
                StaticTangentWriter()
                if static_writer
                else UpdateGeometry(self.hidden_size, writer_geometry)
            )
        else:
            self.update_geometry = None

    def reset_parameters_xavier(self) -> None:
        """Apply official DiT/JiT Xavier-uniform initialization to gate projections."""
        for child in self.modules():
            if isinstance(child, nn.Linear):
                nn.init.xavier_uniform_(child.weight)

    def expand(self, x: torch.Tensor) -> torch.Tensor:
        """Tile a normal-width embedding ``(..., D)`` into ``K`` identical streams ``(..., K*D)``."""
        if x.shape[-1] != self.hidden_size:
            raise ValueError(f"Expected hidden size {self.hidden_size}, got {x.shape[-1]}.")
        return (
            x.unsqueeze(-2)
            .expand(*x.shape[:-1], self.num_branches, self.hidden_size)
            .reshape(*x.shape[:-1], self.flat_hidden_size)
        )

    def _normalize(self, residual: torch.Tensor) -> torch.Tensor:
        if residual.shape[-1] != self.flat_hidden_size:
            raise ValueError(f"Expected widened size {self.flat_hidden_size}, got {residual.shape[-1]}.")
        branches = residual.unflatten(-1, (self.num_branches, self.hidden_size))
        normalized = branches.float() * torch.rsqrt(
            branches.float().square().mean(dim=-1, keepdim=True) + self.eps
        )
        normalized = normalized.to(residual.dtype) * self.norm_weight.to(residual.dtype)
        return normalized.flatten(-2)

    def mix(self, residual: torch.Tensor):
        """Read a single width-``D`` sublayer view and return ``(view, write_cache)``."""
        normalized = self._normalize(residual)
        hidden = F.silu(self.input_mix_weight_down(normalized) / self.num_branches)
        gate = self.read_multiplier * torch.sigmoid(
            self.input_mix_weight_up(hidden)
        ).unflatten(-1, (self.num_branches, self.hidden_size))
        if self.read_mode == "static":
            gate = gate * 0.0 + (0.5 * self.read_multiplier)

        normed_streams = normalized.unflatten(-1, (self.num_branches, self.hidden_size))
        mixed = (gate * normed_streams).mean(dim=-2)
        mixed = calibrate_read_geometry(
            mixed, normed_streams, mode=self.read_geometry, eps=self.eps
        )
        return mixed.to(residual.dtype), (residual, normalized)

    def combine(
        self,
        block_output: torch.Tensor,
        residual_cache,
        diffusion_cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Inject a width-``D`` sublayer output into every residual stream."""
        if not self.use_combine:
            raise RuntimeError("combine() called on a read-only ResidualStateInterface.")
        if block_output.shape[-1] != self.hidden_size:
            raise ValueError(f"Expected block output size {self.hidden_size}, got {block_output.shape[-1]}.")

        residual, normalized = residual_cache[:2]
        logits = self.block_inject_weight(normalized) / self.num_branches
        injection = 2.0 * torch.sigmoid(logits)
        if self.write_mode == "shared":
            injection = injection.mean(dim=-1, keepdim=True).expand_as(injection)
        elif self.write_mode == "static":
            injection = injection * 0.0 + 1.0

        branches = residual.unflatten(-1, (self.num_branches, self.hidden_size))
        update = block_output.unsqueeze(-2) * injection.unsqueeze(-1)
        if self.update_geometry is not None:
            update = self.update_geometry(branches, update, diffusion_cond)
        return (branches + update).flatten(-2).to(residual.dtype)


class DirectionCalibratedReader(ResidualStateInterface):
    """Read-only direction-calibrated multi-stream reader (used before FinalLayer)."""

    def __init__(
        self,
        hidden_size: int,
        num_branches: int = 2,
        bottleneck_dim: Optional[int] = 24,
        read_multiplier: float = 2.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__(
            hidden_size=hidden_size,
            num_branches=num_branches,
            bottleneck_dim=bottleneck_dim,
            eps=eps,
            use_combine=False,
            read_multiplier=read_multiplier,
            read_geometry="direction",
            writer_geometry=None,
        )


class ResidualStateBlockWrapper(nn.Module):
    """Drop-in wrapper upgrading any standard DiT block (attn + mlp + adaLN_modulation)."""

    def __init__(
        self,
        block: nn.Module,
        hidden_size: int,
        num_branches: int = 2,
        bottleneck_dim: int = 24,
    ) -> None:
        super().__init__()
        self.block = block
        if hasattr(block, "norm1"):
            block.norm1 = nn.Identity()
        if hasattr(block, "norm2"):
            block.norm2 = nn.Identity()

        self.readers = nn.ModuleList(
            [
                ResidualStateInterface(
                    hidden_size=hidden_size,
                    num_branches=num_branches,
                    bottleneck_dim=bottleneck_dim,
                    read_geometry="direction",
                    writer_geometry="tangent",
                )
                for _ in range(2)
            ]
        )
        for reader in self.readers:
            reader.reset_parameters_xavier()

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        time_cond: Optional[torch.Tensor] = None,
        **attn_kwargs,
    ) -> torch.Tensor:
        t_emb = cond if time_cond is None else time_cond
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.block.adaLN_modulation(cond).chunk(6, dim=-1)
        )
        attn_if, mlp_if = self.readers

        h, cache = attn_if.mix(x)
        h = h * (1.0 + scale_msa[:, None]) + shift_msa[:, None]
        h = self.block.attn(h, **attn_kwargs)
        x = attn_if.combine(h * gate_msa[:, None], cache, diffusion_cond=t_emb)

        h, cache = mlp_if.mix(x)
        h = h * (1.0 + scale_mlp[:, None]) + shift_mlp[:, None]
        h = self.block.mlp(h)
        return mlp_if.combine(h * gate_mlp[:, None], cache, diffusion_cond=t_emb)

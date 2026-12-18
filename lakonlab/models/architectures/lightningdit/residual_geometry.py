"""Geometric residual read calibration and noise-conditioned write modulation."""

import torch
from torch import nn
from torch.nn import functional as F


class UpdateGeometry(nn.Module):
    """Noise-conditioned update geometry modulator (Section 3.3, Eq. 7-8; Table 4).

    Computes ``delta(t) = 0.25 * tanh(<RMSNorm(t), control> + bias)`` from the
    timestep-only embedding ``t``. Zero-initialized ``control`` and ``bias`` make
    ``delta(t) == 0`` at step 0, preserving exact identity update semantics.

    Supported ``component`` modes:
      - ``'tangent'`` (Ours): modulate the component orthogonal to each stream state
      - ``'radial'``: modulate the component parallel to each stream state
      - ``'full'``: modulate the entire branch update uniformly
      - ``'norm_tangent'`` (Finding 5): tangent modulation with post-update L2 norm match
      - ``'radial_tangent'`` (Finding 5): dual controllers for radial and tangent parts
    """

    VALID_COMPONENTS = ('tangent', 'radial', 'full', 'norm_tangent', 'radial_tangent')

    def __init__(self, width: int, component: str = 'tangent'):
        super().__init__()
        if component not in self.VALID_COMPONENTS:
            raise ValueError(
                f'Unsupported UpdateGeometry component {component!r}; '
                f'expected one of {self.VALID_COMPONENTS}.'
            )
        self.component = component
        out_dim = 2 if component == 'radial_tangent' else 1
        self.control = nn.Parameter(torch.zeros(out_dim, width))
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def coefficient(self, time_embedding: torch.Tensor) -> torch.Tensor:
        if time_embedding is None:
            raise ValueError('UpdateGeometry requires timestep-only conditioning.')
        t = F.rms_norm(time_embedding.float(), (time_embedding.shape[-1],))
        pre = F.linear(t, self.control.float(), self.bias.float())
        return 0.25 * torch.tanh(pre)

    def forward(
        self,
        state: torch.Tensor,
        update: torch.Tensor,
        time_embedding: torch.Tensor,
    ) -> torch.Tensor:
        h, u = state.float(), update.float()
        delta = self.coefficient(time_embedding)
        if self.component == 'full':
            return (u + delta[:, None, None, :] * u).to(update.dtype)

        radial = h * (
            (h * u).sum(-1, keepdim=True)
            / h.square().sum(-1, keepdim=True).clamp_min(1e-12)
        )
        tangent = u - radial

        if self.component == 'radial':
            return (u + delta[:, None, None, :] * radial).to(update.dtype)
        if self.component == 'tangent':
            return (u + delta[:, None, None, :] * tangent).to(update.dtype)

        v = u + delta[:, None, None, :1] * tangent
        if self.component == 'radial_tangent':
            v = v + delta[:, None, None, 1:] * radial
        else:  # norm_tangent
            scale = (
                (u.square().sum(-1, keepdim=True) + 1e-12)
                / (v.square().sum(-1, keepdim=True) + 1e-12)
            ).sqrt()
            v = v * scale
        return v.to(update.dtype)


class StaticTangentGeometry(UpdateGeometry):
    """Learned static scalar tangent modulator without timestep conditioning (Table 4)."""

    def __init__(self):
        nn.Module.__init__(self)
        self.component = 'tangent'
        self.bias = nn.Parameter(torch.zeros(1))

    def coefficient(self, time_embedding: torch.Tensor) -> torch.Tensor:
        return (
            (0.25 * torch.tanh(self.bias.float()))
            .reshape(1, 1)
            .expand(time_embedding.shape[0], 1)
        )


def configure_geometry(
    model,
    reader: str = 'full',
    update: str = None,
    static_update: bool = False,
):
    """Attach reader calibration and writer geometry to a JiT backbone."""
    if not model.use_gated_residual:
        if reader != 'full' or update != 'tangent' or static_update or model.gradient_checkpointing:
            raise ValueError('Single-stream geometry supports only dynamic tangent without checkpointing.')
        for block in model.blocks:
            block.single_attn_geometry = UpdateGeometry(model.hidden_size, 'tangent')
            block.single_mlp_geometry = UpdateGeometry(model.hidden_size, 'tangent')
        return

    if reader not in ('full', 'direction', 'amplitude'):
        raise ValueError(f'Unsupported reader geometry: {reader!r}.')
    if static_update and update != 'tangent':
        raise ValueError('Static update control is supported only for tangent writer.')
    if model.gradient_checkpointing:
        raise ValueError('Residual geometry configuration requires checkpointing=False.')

    for block in model.blocks:
        for mixer in (block.attn_gated_residual, block.mlp_gated_residual):
            mixer.read_geometry = reader
            if update is not None:
                mixer.update_geometry = (
                    StaticTangentGeometry()
                    if static_update
                    else UpdateGeometry(model.hidden_size, update)
                )
    model.final_gated_residual.read_geometry = reader

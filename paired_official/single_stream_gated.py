"""Single-stream (K=1) Gated Residual with Direction Calibration & Tangent Writing (Reviewer iX9b Q5).

Exact num_branches=1 specialization of lakonlab GatedResidual:
  1. Per-site RMSNorm with learnable gain gamma in R^D:
       z = RMSNorm(h) * gamma
  2. Bottlenecked elementwise sigmoid read gate (D -> k -> D, zero-bias Linears, Xavier init):
       g = s * sigmoid(W_up(SiLU(W_down(z))))
       r_raw = g * z
  3. Direction calibration (read_geometry == "direction"):
       r_dir = r_raw * (RMS(z) / max(RMS(r_raw), eps))
     Preserves the channel-wise direction selected by g while restoring exact pre-gate RMS(z).
  4. Dynamic scalar write gate + noise-conditioned state-orthogonal tangent writer:
       a = 2 * sigmoid(w_inj(z))         (initialized to 1.0 via Xavier zero-mean logits)
       u_1 = a * u_sub
       u_tilde = u_1 + delta_l(t) * P_{h}^perp(u_1)
       h' = h + u_tilde
"""
import torch
from torch import nn
import torch.nn.functional as F
from .upstream import gr_modules


class SingleStreamGatedResidual(nn.Module):
    """Exact K=1 counterpart of lakonlab GatedResidual."""

    def __init__(
        self,
        hidden_size: int,
        bottleneck_dim: int = 24,
        eps: float = 1e-6,
        use_combine: bool = True,
        read_multiplier: float = 2.0,
        read_geometry: str = "direction",
        use_tangent_writer: bool = True,
        use_write_gate: bool = True,
    ):
        super().__init__()
        if read_geometry not in ("full", "direction", "amplitude"):
            raise ValueError(f"Unsupported read_geometry: {read_geometry!r}")
        _, geometry_mod = gr_modules()

        self.hidden_size = hidden_size
        self.num_branches = 1
        self.bottleneck_dim = bottleneck_dim
        self.eps = eps
        self.use_combine = use_combine
        self.read_multiplier = float(read_multiplier)
        self.read_geometry = read_geometry
        self.use_write_gate = use_write_gate

        self.norm_weight = nn.Parameter(torch.ones(1, hidden_size))
        self.input_mix_weight_down = nn.Linear(hidden_size, bottleneck_dim, bias=False)
        self.input_mix_weight_up = nn.Linear(bottleneck_dim, hidden_size, bias=False)
        if use_combine and use_write_gate:
            self.block_inject_weight = nn.Linear(hidden_size, 1, bias=False)
        else:
            self.block_inject_weight = None

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)

        self.update_geometry = (
            geometry_mod.UpdateGeometry(hidden_size, "tangent")
            if (use_combine and use_tangent_writer)
            else None
        )

    def expand(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.hidden_size:
            raise ValueError(f"Expected hidden_size {self.hidden_size}, got {x.shape[-1]}")
        return x

    def _normalize(self, residual: torch.Tensor) -> torch.Tensor:
        normed = residual.float() * torch.rsqrt(
            residual.float().square().mean(dim=-1, keepdim=True) + self.eps
        )
        return normed.to(residual.dtype) * self.norm_weight.squeeze(0).to(residual.dtype)

    def mix(self, residual: torch.Tensor):
        normalized = self._normalize(residual)
        hidden = F.silu(self.input_mix_weight_down(normalized))
        gate = self.read_multiplier * torch.sigmoid(self.input_mix_weight_up(hidden))
        mixed = gate * normalized

        if self.read_geometry != "full":
            ref = normalized.float()
            val = mixed.float()
            ref_rms = ref.square().mean(dim=-1, keepdim=True).clamp_min(self.eps ** 2).sqrt()
            val_rms = val.square().mean(dim=-1, keepdim=True).clamp_min(self.eps ** 2).sqrt()
            if self.read_geometry == "direction":
                mixed = val * (ref_rms / val_rms.clamp_min(self.eps))
            elif self.read_geometry == "amplitude":
                mixed = ref * (val_rms / ref_rms.clamp_min(self.eps))

        return mixed.to(residual.dtype), (residual, normalized)

    def combine(self, block_output: torch.Tensor, residual_cache, diffusion_cond=None) -> torch.Tensor:
        if not self.use_combine:
            raise RuntimeError("combine() called on read-only SingleStreamGatedResidual")
        residual, normalized = residual_cache
        if self.block_inject_weight is not None:
            injection = 2.0 * torch.sigmoid(self.block_inject_weight(normalized))
            update = block_output * injection
        else:
            update = block_output

        if self.update_geometry is not None:
            update_4d = self.update_geometry(
                residual.unsqueeze(-2), update.unsqueeze(-2), diffusion_cond
            )
            update = update_4d.squeeze(-2)

        return (residual + update).to(residual.dtype)


class SingleStreamGatedBlock(nn.Module):
    """Wraps one JiT or SiT block with K=1 SingleStreamGatedResidual at attn & mlp sites."""

    def __init__(self, block: nn.Module, width: int, family: str, gr_rank: int = 24):
        super().__init__()
        self.block = block
        self.family = family
        self.readers = nn.ModuleList([
            SingleStreamGatedResidual(width, bottleneck_dim=gr_rank, use_combine=True),
            SingleStreamGatedResidual(width, bottleneck_dim=gr_rank, use_combine=True),
        ])
        block.norm1 = nn.Identity()
        block.norm2 = nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor, time: torch.Tensor, rope=None) -> torch.Tensor:
        sa, sca, ga, sm, scm, gm = self.block.adaLN_modulation(cond).chunk(6, dim=-1)
        read_a, read_m = self.readers

        val, cache = read_a.mix(x)
        val = val * (1.0 + sca[:, None]) + sa[:, None]
        val = self.block.attn(val, rope=rope) if self.family == "jit" else self.block.attn(val)
        x = read_a.combine(val * ga[:, None], cache, diffusion_cond=time)

        val, cache = read_m.mix(x)
        val = val * (1.0 + scm[:, None]) + sm[:, None]
        val = self.block.mlp(val)
        return read_m.combine(val * gm[:, None], cache, diffusion_cond=time)


class SingleStreamGatedAdapter(nn.Module):
    """Drop-in K=1 counterpart of paired_official.models.E8Adapter."""

    def __init__(self, backbone: nn.Module, family: str = "jit", gr_rank: int = 24):
        super().__init__()
        self.backbone = backbone
        self.family = family
        self.num_branches = 1
        width = backbone.pos_embed.shape[-1]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1731)
            self.blocks = nn.ModuleList([
                SingleStreamGatedBlock(blk, width, family, gr_rank=gr_rank)
                for blk in backbone.blocks
            ])
            backbone.blocks = nn.ModuleList()
            self.final_reader = SingleStreamGatedResidual(
                width, bottleneck_dim=gr_rank, use_combine=False
            )
        backbone.final_layer.norm_final = nn.Identity()

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor, **kwargs):
        base = self.backbone
        time = base.t_embedder(t)
        label = base.y_embedder(y) if self.family == "jit" else base.y_embedder(y, self.training)
        cond = time + label
        x = base.x_embedder(x) + base.pos_embed

        for index, block in enumerate(self.blocks):
            rope = None
            if self.family == "jit":
                if index == base.in_context_start:
                    context = label[:, None].repeat(1, base.in_context_len, 1) + base.in_context_posemb
                    x = torch.cat([context, x], dim=1)
                rope = base.feat_rope if index < base.in_context_start else base.feat_rope_incontext
            x = block(x, cond, time, rope)

        if self.family == "jit":
            x = x[:, base.in_context_len:]
        x, _ = self.final_reader.mix(x)
        x = base.final_layer(x, cond)
        if self.family == "jit":
            return base.unpatchify(x, base.patch_size)
        return base.unpatchify(x)

"""Core Transformer building blocks and multi-stream GatedResidual interface."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def broadcat(tensors, dim=-1):
    num_tensors = len(tensors)
    shape_lens = set(len(t.shape) for t in tensors)
    assert len(shape_lens) == 1, 'tensors must all have the same number of dimensions'
    shape_len = list(shape_lens)[0]
    dim = (dim + shape_len) if dim < 0 else dim
    dims = list(zip(*[list(t.shape) for t in tensors]))
    expandable_dims = [(i, val) for i, val in enumerate(dims) if i != dim]
    assert all(len(set(t[1])) <= 2 for t in expandable_dims), (
        'invalid dimensions for broadcastable concatenation'
    )
    max_dims = [(t[0], max(t[1])) for t in expandable_dims]
    expanded_dims = [(t[0], (t[1],) * num_tensors) for t in max_dims]
    expanded_dims.insert(dim, (dim, dims[dim]))
    expandable_shapes = list(zip(*[t[1] for t in expanded_dims]))
    tensors = [t[0].expand(*t[1]) for t in zip(tensors, expandable_shapes)]
    return torch.cat(tensors, dim=dim)


def rotate_half(x):
    x = x.reshape(*x.shape[:-1], -1, 2)
    x1, x2 = x.unbind(dim=-1)
    x = torch.stack((-x2, x1), dim=-1)
    return x.reshape(*x.shape[:-2], -1)


class LabelEmbeddingMod(nn.Module):
    """Class label embedding table with optional classifier-free null token."""

    def __init__(self, num_classes, hidden_size, dropout_prob=0.0, use_cfg_embedding=True):
        super().__init__()
        if dropout_prob > 0 and not use_cfg_embedding:
            raise ValueError('dropout_prob > 0 requires use_cfg_embedding=True.')
        self.embedding_table = nn.Embedding(num_classes + int(use_cfg_embedding), hidden_size)
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob

    def token_drop(self, labels, force_drop_ids=None):
        if force_drop_ids is None:
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        return torch.where(drop_ids, self.num_classes, labels)

    def forward(self, labels, force_drop_ids=None):
        if (self.training and self.dropout_prob > 0) or (force_drop_ids is not None):
            labels = self.token_drop(labels, force_drop_ids)
        return self.embedding_table(labels)


class VisionRotaryEmbeddingFast(nn.Module):
    def __init__(
        self,
        dim,
        pt_seq_len=16,
        ft_seq_len=None,
        custom_freqs=None,
        freqs_for='lang',
        theta=10000,
        max_freq=10,
        num_freqs=1,
    ):
        super().__init__()
        if custom_freqs is not None:
            freqs = custom_freqs
        elif freqs_for == 'lang':
            freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[:(dim // 2)].float() / dim))
        elif freqs_for == 'pixel':
            freqs = torch.linspace(1.0, max_freq / 2, dim // 2) * math.pi
        elif freqs_for == 'constant':
            freqs = torch.ones(num_freqs).float()
        else:
            raise ValueError(f'unknown modality {freqs_for}')

        if ft_seq_len is None:
            ft_seq_len = pt_seq_len
        t = torch.arange(ft_seq_len) / ft_seq_len * pt_seq_len
        freqs = torch.einsum('..., f -> ... f', t, freqs)
        freqs = freqs.repeat_interleave(2, dim=-1)
        freqs = broadcat((freqs[:, None, :], freqs[None, :, :]), dim=-1)

        freqs_cos = freqs.cos().view(-1, freqs.shape[-1])
        freqs_sin = freqs.sin().view(-1, freqs.shape[-1])
        self.register_buffer('freqs_cos', freqs_cos)
        self.register_buffer('freqs_sin', freqs_sin)

    def forward(self, t):
        _, _, token_length, _ = t.shape
        base_length, _ = self.freqs_cos.shape
        repeat_factor = token_length // base_length
        freqs_cos = self.freqs_cos
        freqs_sin = self.freqs_sin
        if repeat_factor != 1:
            freqs_cos = freqs_cos.repeat_interleave(repeat_factor, dim=0)
            freqs_sin = freqs_sin.repeat_interleave(repeat_factor, dim=0)
        return t * freqs_cos + rotate_half(t) * freqs_sin


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight


class GatedResidual(nn.Module):
    """Multi-stream residual reader and writer around a single sublayer.

    Stores ``K = num_branches`` parallel residual streams flattened along the
    last dimension as ``[..., K * hidden_size]``:
      - ``mix(residual)`` reads a normal width-``D`` sublayer input with optional
        RMS direction calibration (``read_geometry='direction'``, Eq. 5).
      - ``combine(block_output, cache, diffusion_cond)`` writes the width-``D``
        sublayer output into each branch with optional geometric modulation
        (``update_geometry``, Eq. 8).
    """

    def __init__(
        self,
        hidden_size,
        num_branches=2,
        bottleneck_dim=None,
        eps=1e-6,
        use_combine=True,
        read_multiplier=1.0,
        read_mode='dynamic',
        write_mode='dynamic',
    ):
        super().__init__()
        if num_branches < 2:
            raise ValueError(f'GatedResidual requires num_branches >= 2, got {num_branches}.')
        if bottleneck_dim is None:
            bottleneck_dim = max(1, hidden_size // 8)
        if bottleneck_dim <= 0:
            raise ValueError(f'GatedResidual requires bottleneck_dim > 0, got {bottleneck_dim}.')
        if read_multiplier <= 0:
            raise ValueError(f'GatedResidual requires read_multiplier > 0, got {read_multiplier}.')
        if read_mode not in {'dynamic', 'static'}:
            raise ValueError(f"GatedResidual read_mode must be 'dynamic' or 'static', got {read_mode!r}.")
        if write_mode not in {'dynamic', 'shared', 'static'}:
            raise ValueError(
                f"GatedResidual write_mode must be 'dynamic', 'shared', or 'static', got {write_mode!r}."
            )
        if not use_combine and write_mode != 'dynamic':
            raise ValueError(
                f'A read-only GatedResidual does not accept write_mode={write_mode!r}.'
            )

        self.hidden_size = hidden_size
        self.num_branches = num_branches
        self.bottleneck_dim = bottleneck_dim
        self.eps = eps
        self.use_combine = use_combine
        self.read_multiplier = float(read_multiplier)
        self.read_mode = read_mode
        self.write_mode = write_mode
        self.read_geometry = 'full'
        self.update_geometry = None
        self.flat_hidden_size = num_branches * hidden_size

        self.norm_weight = nn.Parameter(torch.ones(num_branches, hidden_size))
        self.input_mix_weight_down = nn.Linear(self.flat_hidden_size, bottleneck_dim, bias=False)
        self.input_mix_weight_up = nn.Linear(bottleneck_dim, self.flat_hidden_size, bias=False)
        if use_combine:
            self.block_inject_weight = nn.Linear(self.flat_hidden_size, num_branches, bias=False)

    def expand(self, x):
        """Tile a normal-width state into ``num_branches`` identical streams."""
        if x.shape[-1] != self.hidden_size:
            raise ValueError(
                f'GatedResidual.expand expected hidden size {self.hidden_size}, got {x.shape[-1]}.'
            )
        return (
            x.unsqueeze(-2)
            .expand(*x.shape[:-1], self.num_branches, self.hidden_size)
            .reshape(*x.shape[:-1], self.flat_hidden_size)
        )

    def _normalize(self, residual):
        if residual.shape[-1] != self.flat_hidden_size:
            raise ValueError(
                f'GatedResidual expected widened hidden size {self.flat_hidden_size}, got {residual.shape[-1]}.'
            )
        branches = residual.unflatten(-1, (self.num_branches, self.hidden_size))
        normalized = branches.float() * torch.rsqrt(
            branches.float().square().mean(dim=-1, keepdim=True) + self.eps
        )
        normalized = normalized.to(residual.dtype) * self.norm_weight.to(residual.dtype)
        return normalized.flatten(-2)

    def mix(self, residual):
        """Return the normal-width calibrated read and its write-side cache."""
        normalized = self._normalize(residual)
        gate = F.silu(self.input_mix_weight_down(normalized) / self.num_branches)
        gate = self.read_multiplier * torch.sigmoid(
            self.input_mix_weight_up(gate)
        ).unflatten(-1, (self.num_branches, self.hidden_size))

        if self.read_mode == 'static':
            # Keep the dynamic projections in the autograd graph so parameter-matched
            # ablations preserve identical initialization order and DDP buckets.
            gate = gate * 0.0 + (0.5 * self.read_multiplier)

        normed_branches = normalized.unflatten(-1, (self.num_branches, self.hidden_size))
        mixed = (gate * normed_branches).mean(dim=-2)

        if self.read_geometry != 'full':
            reference = normed_branches.mean(-2).float()
            value = mixed.float()
            ref_rms = reference.square().mean(-1, keepdim=True).clamp_min(self.eps**2).sqrt()
            rms = value.square().mean(-1, keepdim=True).clamp_min(self.eps**2).sqrt()
            if self.read_geometry == 'direction':
                mixed = value * (ref_rms / rms.clamp_min(self.eps))
            elif self.read_geometry == 'amplitude':
                mixed = reference * (rms / ref_rms.clamp_min(self.eps))
            else:
                raise ValueError(f'Unsupported read_geometry: {self.read_geometry!r}')
        return mixed.to(residual.dtype), (residual, normalized)

    def combine(self, block_output, residual_cache, diffusion_cond=None):
        """Inject a normal-width sublayer output into every residual stream."""
        if not self.use_combine:
            raise RuntimeError('GatedResidual.combine called on a read-only mixer.')
        if block_output.shape[-1] != self.hidden_size:
            raise ValueError(
                f'GatedResidual.combine expected block output size {self.hidden_size}, got {block_output.shape[-1]}.'
            )

        joint = len(residual_cache) == 3
        residual, normalized = residual_cache[:2]
        logits = normalized if joint else self.block_inject_weight(normalized) / self.num_branches

        injection = 2.0 * torch.sigmoid(logits)
        if self.write_mode == 'shared':
            injection = injection.mean(dim=-1, keepdim=True).expand_as(injection)
        elif self.write_mode == 'static':
            injection = injection * 0.0 + 1.0

        branches = residual.unflatten(-1, (self.num_branches, self.hidden_size))
        update = block_output.unsqueeze(-2) * injection.unsqueeze(-1)
        if self.update_geometry is not None:
            update = self.update_geometry(branches, update, diffusion_cond)
        return (branches + update).flatten(-2).to(residual.dtype)


class SwiGLUFFN(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        bias=True,
        drop=0.0,
        use_fused_swiglu_dropout=False,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.w12 = nn.Linear(in_features, 2 * hidden_features, bias=bias)
        self.w3 = nn.Linear(hidden_features, out_features, bias=bias)
        self.ffn_dropout = nn.Dropout(drop)
        self.use_fused_swiglu_dropout = use_fused_swiglu_dropout

    def forward(self, x):
        x12 = self.w12(x)
        if self.use_fused_swiglu_dropout:
            from lakonlab.ops.jit_global_fusions import fused_swiglu_dropout

            hidden = fused_swiglu_dropout(
                x12, p=self.ffn_dropout.p, training=self.training
            )
        else:
            x1, x2 = x12.chunk(2, dim=-1)
            hidden = self.ffn_dropout(F.silu(x1) * x2)
        return self.w3(hidden)


class Attention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qk_norm=False,
        attn_drop=0.0,
        proj_drop=0.0,
        norm_layer=nn.LayerNorm,
        fused_attn=True,
        upcast_attn=False,
        use_rmsnorm=False,
        attention_type='global',
        use_fused_qkv_qknorm_rope=False,
    ):
        super().__init__()
        if attention_type != 'global':
            raise ValueError(f"Only attention_type='global' is supported, got {attention_type!r}.")
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.fused_attn = fused_attn
        self.upcast_attn = upcast_attn
        self.use_fused_qkv_qknorm_rope = use_fused_qkv_qknorm_rope
        if use_rmsnorm:
            norm_layer = RMSNorm
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, rope=None, cond=None):
        del cond  # Unused in global self-attention; kept for uniform call signature.
        batch, seq_len, channels = x.shape
        qkv = self.qkv(x).reshape(batch, seq_len, 3, self.num_heads, self.head_dim)

        rope_applied = False
        base_rope = getattr(rope, 'base_rope', None)
        prefix_tokens = getattr(rope, 'num_prefix_tokens', None)
        can_fuse_qkv = (
            self.use_fused_qkv_qknorm_rope
            and not self.upcast_attn
            and isinstance(self.q_norm, RMSNorm)
            and isinstance(self.k_norm, RMSNorm)
            and base_rope is not None
            and prefix_tokens is not None
            and base_rope.freqs_cos.shape[0] == seq_len - prefix_tokens
        )
        if can_fuse_qkv:
            from lakonlab.ops.jit_global_fusions import fused_qkv_qknorm_rope

            q, k, v = fused_qkv_qknorm_rope(
                qkv,
                self.q_norm.weight,
                self.k_norm.weight,
                base_rope.freqs_cos,
                base_rope.freqs_sin,
                prefix_tokens=prefix_tokens,
                eps=self.q_norm.eps,
            )
            rope_applied = True
        else:
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        if not rope_applied:
            q, k = self.q_norm(q), self.k_norm(k)
            if rope is not None:
                q = rope(q)
                k = rope(k)

        dropout_p = self.attn_drop.p if self.training else 0.0
        if self.upcast_attn:
            with torch.autocast(device_type='cuda', dtype=torch.float32, enabled=False):
                if self.fused_attn:
                    x = F.scaled_dot_product_attention(
                        q.float(), k.float(), v.float(), dropout_p=dropout_p
                    ).to(v.dtype)
                else:
                    attn = ((q.float() @ k.float().transpose(-2, -1)) * self.scale).softmax(dim=-1)
                    x = (self.attn_drop(attn) @ v.float()).to(v.dtype)
        else:
            if self.fused_attn:
                x = F.scaled_dot_product_attention(
                    q.to(v.dtype), k.to(v.dtype), v, dropout_p=dropout_p
                )
            else:
                attn = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
                x = self.attn_drop(attn) @ v

        x = x.transpose(1, 2).reshape(batch, seq_len, channels)
        return self.proj_drop(self.proj(x))


def modulate(x, shift, scale):
    if x.dim() == shift.dim() + 1:
        shift = shift.unsqueeze(1)
        scale = scale.unsqueeze(1)
    return x * (1 + scale) + shift


class LightningDiTBlock(nn.Module):
    def __init__(
        self,
        hidden_size,
        num_heads,
        mlp_ratio=4.0,
        use_qknorm=False,
        use_swiglu=False,
        use_rmsnorm=False,
        wo_shift=False,
        use_fused_swiglu_dropout=False,
        gated_residual_num_branches=1,
        gated_residual_bottleneck_dim=None,
        gated_residual_read_multiplier=1.0,
        gated_residual_attn_read_mode='dynamic',
        gated_residual_attn_write_mode='dynamic',
        gated_residual_mlp_read_mode='dynamic',
        gated_residual_mlp_write_mode='dynamic',
        residual_prenorm_scale=1.0,
        **block_kwargs,
    ):
        super().__init__()
        if gated_residual_num_branches < 1:
            raise ValueError(
                f'gated_residual_num_branches must be >= 1, got {gated_residual_num_branches}.'
            )
        if residual_prenorm_scale <= 0:
            raise ValueError(
                f'residual_prenorm_scale must be > 0, got {residual_prenorm_scale}.'
            )

        self.use_gated_residual = gated_residual_num_branches > 1
        self.residual_prenorm_scale = float(residual_prenorm_scale)

        if self.use_gated_residual:
            self.norm1 = nn.Identity()
            self.norm2 = nn.Identity()
            self.attn_gated_residual = GatedResidual(
                hidden_size,
                num_branches=gated_residual_num_branches,
                bottleneck_dim=gated_residual_bottleneck_dim,
                read_multiplier=gated_residual_read_multiplier,
                read_mode=gated_residual_attn_read_mode,
                write_mode=gated_residual_attn_write_mode,
            )
            self.mlp_gated_residual = GatedResidual(
                hidden_size,
                num_branches=gated_residual_num_branches,
                bottleneck_dim=gated_residual_bottleneck_dim,
                read_multiplier=gated_residual_read_multiplier,
                read_mode=gated_residual_mlp_read_mode,
                write_mode=gated_residual_mlp_write_mode,
            )
        elif not use_rmsnorm:
            self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
            self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        else:
            self.norm1 = RMSNorm(hidden_size)
            self.norm2 = RMSNorm(hidden_size)

        self.attn = Attention(
            hidden_size,
            num_heads=num_heads,
            qkv_bias=True,
            qk_norm=use_qknorm,
            use_rmsnorm=use_rmsnorm,
            **block_kwargs,
        )

        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        mlp_drop = block_kwargs.get('proj_drop', 0.0)
        if not use_swiglu:
            raise NotImplementedError('LightningDiTBlock requires use_swiglu=True.')
        self.mlp = SwiGLUFFN(
            hidden_size,
            int(2 / 3 * mlp_hidden_dim),
            drop=mlp_drop,
            use_fused_swiglu_dropout=use_fused_swiglu_dropout,
        )

        out_mult = 4 if wo_shift else 6
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, out_mult * hidden_size, bias=True),
        )
        self.wo_shift = wo_shift

    def forward(self, x, c, feat_rope=None, diffusion_cond=None):
        if self.wo_shift:
            scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(4, dim=1)
            shift_msa = shift_mlp = 0.0
        else:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                self.adaLN_modulation(c).chunk(6, dim=1)
            )

        if self.use_gated_residual:
            attn_input, attn_cache = self.attn_gated_residual.mix(x)
            attn_output = gate_msa.unsqueeze(1) * self.attn(
                modulate(attn_input, shift_msa, scale_msa), rope=feat_rope, cond=c
            )
            x = self.attn_gated_residual.combine(attn_output, attn_cache, diffusion_cond)

            mlp_input, mlp_cache = self.mlp_gated_residual.mix(x)
            mlp_output = gate_mlp.unsqueeze(1) * self.mlp(
                modulate(mlp_input, shift_mlp, scale_mlp)
            )
            x = self.mlp_gated_residual.combine(mlp_output, mlp_cache, diffusion_cond)
        elif hasattr(self, 'single_attn_geometry'):
            if diffusion_cond is None:
                raise ValueError('Single-stream tangent writer requires timestep-only conditioning.')
            u = gate_msa.unsqueeze(1) * self.attn(
                modulate(self.residual_prenorm_scale * self.norm1(x), shift_msa, scale_msa),
                rope=feat_rope,
                cond=c,
            )
            x = x + self.single_attn_geometry(
                x.unsqueeze(2), u.unsqueeze(2), diffusion_cond
            ).squeeze(2)
            u = gate_mlp.unsqueeze(1) * self.mlp(
                modulate(self.residual_prenorm_scale * self.norm2(x), shift_mlp, scale_mlp)
            )
            x = x + self.single_mlp_geometry(
                x.unsqueeze(2), u.unsqueeze(2), diffusion_cond
            ).squeeze(2)
        else:
            attn_input = self.residual_prenorm_scale * self.norm1(x)
            x = x + gate_msa.unsqueeze(1) * self.attn(
                modulate(attn_input, shift_msa, scale_msa), rope=feat_rope, cond=c
            )
            mlp_input = self.residual_prenorm_scale * self.norm2(x)
            x = x + gate_mlp.unsqueeze(1) * self.mlp(
                modulate(mlp_input, shift_mlp, scale_mlp)
            )
        return x


def ddt_modulate(x, shift, scale):
    _, len_x, _ = x.shape
    _, len_mod, _ = shift.shape
    if len_x % len_mod != 0:
        raise ValueError(f'L_x ({len_x}) must be divisible by L ({len_mod})')
    repeat_factor = len_x // len_mod
    if repeat_factor != 1:
        shift = shift.repeat_interleave(repeat_factor, dim=1)
        scale = scale.repeat_interleave(repeat_factor, dim=1)
    return x * (1 + scale) + shift


def ddt_gate(x, gate):
    _, len_x, _ = x.shape
    _, len_gate, _ = gate.shape
    if len_x % len_gate != 0:
        raise ValueError(f'L_x ({len_x}) must be divisible by L ({len_gate})')
    repeat_factor = len_x // len_gate
    if repeat_factor != 1:
        gate = gate.repeat_interleave(repeat_factor, dim=1)
    return x * gate


class LightningDDTBlock(LightningDiTBlock):
    def forward(self, x, c, feat_rope=None):
        if len(c.shape) < len(x.shape):
            c = c.unsqueeze(1)
        if self.wo_shift:
            scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(4, dim=-1)
            shift_msa = shift_mlp = 0.0
        else:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                self.adaLN_modulation(c).chunk(6, dim=-1)
            )
        x = x + ddt_gate(
            self.attn(ddt_modulate(self.norm1(x), shift_msa, scale_msa), rope=feat_rope, cond=c),
            gate_msa,
        )
        x = x + ddt_gate(
            self.mlp(ddt_modulate(self.norm2(x), shift_mlp, scale_mlp)),
            gate_mlp,
        )
        return x


class FinalLayer(nn.Module):
    def __init__(self, hidden_size, patch_size, out_channels, use_rmsnorm=False):
        super().__init__()
        if not use_rmsnorm:
            self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        else:
            self.norm_final = RMSNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )

    def forward(self, x, c, pre_normalized=False):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        if not pre_normalized:
            x = self.norm_final(x)
        x = modulate(x, shift, scale)
        return self.linear(x)


class DDTFinalLayer(FinalLayer):
    def forward(self, x, c):
        if len(c.shape) < len(x.shape):
            c = c.unsqueeze(1)
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = ddt_modulate(self.norm_final(x), shift, scale)
        return self.linear(x)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )

    @property
    def dtype(self):
        return next(self.mlp.parameters()).dtype

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device)
            / half
        )
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size).to(self.dtype)
        return self.mlp(t_freq)

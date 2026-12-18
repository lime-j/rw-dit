"""JiT pixel-space Diffusion Transformer with multi-stream residual state interfaces."""

import torch
import torch.nn as nn

from .modules import (
    FinalLayer,
    GatedResidual,
    LabelEmbeddingMod,
    LightningDiTBlock,
    TimestepEmbedder,
    VisionRotaryEmbeddingFast,
    rotate_half,
)

try:
    from ...builder import MODULES
except ImportError:  # Allows standalone PyTorch import without mmcv installed.
    class _IdentityRegistry:
        @staticmethod
        def register_module():
            return lambda cls: cls

    MODULES = _IdentityRegistry()


def _constant_init(module: nn.Module, val: float = 0.0) -> None:
    if hasattr(module, 'weight') and module.weight is not None:
        nn.init.constant_(module.weight, val)
    if hasattr(module, 'bias') and module.bias is not None:
        nn.init.constant_(module.bias, val)


def _xavier_uniform_init(module: nn.Module) -> None:
    if hasattr(module, 'weight') and module.weight is not None:
        nn.init.xavier_uniform_(module.weight)
    if hasattr(module, 'bias') and module.bias is not None:
        nn.init.constant_(module.bias, 0.0)


def _get_2d_sincos_pos_embed(embed_dim: int, grid_size: int) -> torch.Tensor:
    """2D sinusoidal positional embedding matching official JiT / diffusers."""
    assert embed_dim % 4 == 0, f'embed_dim must be divisible by 4, got {embed_dim}'
    half_dim = embed_dim // 2
    omega = torch.arange(half_dim // 2, dtype=torch.float64) / (half_dim / 2.0)
    omega = 1.0 / (10000.0**omega)

    coords = torch.arange(grid_size, dtype=torch.float64)
    grid_h, grid_w = torch.meshgrid(coords, coords, indexing='xy')

    def _encode_1d(pos: torch.Tensor) -> torch.Tensor:
        out = pos.reshape(-1, 1) * omega.unsqueeze(0)
        return torch.cat([torch.sin(out), torch.cos(out)], dim=1)

    pos_embed = torch.cat([_encode_1d(grid_h), _encode_1d(grid_w)], dim=1)
    return pos_embed.to(dtype=torch.float32)


class BottleneckPatchEmbed(nn.Module):
    def __init__(
        self,
        img_size=256,
        patch_size=16,
        in_chans=3,
        pca_dim=128,
        embed_dim=768,
        bias=True,
    ):
        super().__init__()
        self.img_size = (img_size, img_size)
        self.patch_size = (patch_size, patch_size)
        grid_size = img_size // patch_size
        self.num_patches = grid_size**2

        self.proj1 = nn.Conv2d(
            in_chans, pca_dim, kernel_size=patch_size, stride=patch_size, bias=False
        )
        self.proj2 = nn.Conv2d(pca_dim, embed_dim, kernel_size=1, stride=1, bias=bias)

        pos_embed = _get_2d_sincos_pos_embed(embed_dim, grid_size)
        self.register_buffer('pos_embed', pos_embed.unsqueeze(0))

    def forward(self, x):
        _, _, height, width = x.shape
        if (height, width) != self.img_size:
            raise ValueError(
                f'Input image size {(height, width)} does not match model image size {self.img_size}.'
            )
        latent = self.proj2(self.proj1(x)).flatten(2).transpose(1, 2)
        return (latent + self.pos_embed).to(latent.dtype)


class JiTVisionRotaryEmbedding(nn.Module):
    def __init__(self, dim, pt_seq_len=16, ft_seq_len=None, num_prefix_tokens=0):
        super().__init__()
        self.num_prefix_tokens = num_prefix_tokens
        self.base_rope = VisionRotaryEmbeddingFast(
            dim=dim, pt_seq_len=pt_seq_len, ft_seq_len=ft_seq_len
        )

    def forward(self, x):
        token_length = x.shape[-2]
        base_length, dim = self.base_rope.freqs_cos.shape
        image_token_length = token_length - self.num_prefix_tokens
        if image_token_length <= 0 or image_token_length % base_length != 0:
            raise ValueError(
                f'Unexpected token length {token_length} for base rope length {base_length} '
                f'with {self.num_prefix_tokens} prefix tokens.'
            )

        repeat_factor = image_token_length // base_length
        freqs_cos = self.base_rope.freqs_cos
        freqs_sin = self.base_rope.freqs_sin
        if repeat_factor != 1:
            freqs_cos = freqs_cos.repeat_interleave(repeat_factor, dim=0)
            freqs_sin = freqs_sin.repeat_interleave(repeat_factor, dim=0)

        if self.num_prefix_tokens > 0:
            prefix_cos = torch.ones(
                self.num_prefix_tokens, dim, dtype=freqs_cos.dtype, device=freqs_cos.device
            )
            prefix_sin = torch.zeros(
                self.num_prefix_tokens, dim, dtype=freqs_sin.dtype, device=freqs_sin.device
            )
            freqs_cos = torch.cat([prefix_cos, freqs_cos], dim=0)
            freqs_sin = torch.cat([prefix_sin, freqs_sin], dim=0)

        return x * freqs_cos + rotate_half(x) * freqs_sin


class _JiT(nn.Module):
    _cache_storage = dict()

    def __init__(
        self,
        input_size=256,
        patch_size=16,
        in_channels=3,
        hidden_size=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        num_classes=1000,
        bottleneck_dim=128,
        in_context_len=32,
        in_context_start=4,
        attn_dropout=0.0,
        proj_dropout=0.0,
        upcast_attention=False,
        fused_attention=True,
        checkpointing=False,
        attention_type='global',
        gated_residual_num_branches=1,
        gated_residual_bottleneck_dim=None,
        gated_residual_read_multiplier=1.0,
        gated_residual_attn_read_mode='dynamic',
        gated_residual_attn_write_mode='dynamic',
        gated_residual_mlp_read_mode='dynamic',
        gated_residual_mlp_write_mode='dynamic',
        gated_residual_final_read_mode='dynamic',
        residual_geometry=None,
        residual_prenorm_scale=1.0,
        use_fused_global_fusions=False,
    ):
        super().__init__()
        if attention_type != 'global':
            raise ValueError(f"Only attention_type='global' is supported, got {attention_type!r}.")
        if gated_residual_num_branches < 1:
            raise ValueError(
                f'gated_residual_num_branches must be >= 1, got {gated_residual_num_branches}.'
            )

        self.bottleneck_dim = bottleneck_dim
        self.in_context_len = in_context_len
        self.in_context_start = in_context_start
        self.upcast_attention = upcast_attention
        self.fused_attention = fused_attention
        self.input_size = input_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.hidden_size = hidden_size
        self.depth = depth
        self.num_heads = num_heads
        self.num_classes = num_classes

        self.gated_residual_num_branches = gated_residual_num_branches
        self.use_gated_residual = gated_residual_num_branches > 1
        self.gated_residual_bottleneck_dim = (
            gated_residual_bottleneck_dim
            if gated_residual_bottleneck_dim is not None
            else max(1, hidden_size // 8)
        )
        self.gated_residual_read_multiplier = float(gated_residual_read_multiplier)
        self.gated_residual_attn_read_mode = gated_residual_attn_read_mode
        self.gated_residual_attn_write_mode = gated_residual_attn_write_mode
        self.gated_residual_mlp_read_mode = gated_residual_mlp_read_mode
        self.gated_residual_mlp_write_mode = gated_residual_mlp_write_mode
        self.gated_residual_final_read_mode = gated_residual_final_read_mode
        self.residual_prenorm_scale = float(residual_prenorm_scale)

        self.t_embedder = TimestepEmbedder(self.hidden_size)
        self.y_embedder = LabelEmbeddingMod(
            self.num_classes,
            self.hidden_size,
            dropout_prob=0.0,
            use_cfg_embedding=True,
        )
        self.x_embedder = BottleneckPatchEmbed(
            img_size=self.input_size,
            patch_size=self.patch_size,
            in_chans=self.in_channels,
            pca_dim=self.bottleneck_dim,
            embed_dim=self.hidden_size,
            bias=True,
        )
        if self.in_context_len > 0:
            self.in_context_posemb = nn.Parameter(
                torch.zeros(1, self.in_context_len, self.hidden_size)
            )
            nn.init.normal_(self.in_context_posemb, std=0.02)
        else:
            self.in_context_posemb = None

        head_dim = self.hidden_size // self.num_heads
        rope_dim = head_dim // 2
        feat_seq_len = self.input_size // self.patch_size
        self.feat_rope = JiTVisionRotaryEmbedding(
            dim=rope_dim, pt_seq_len=feat_seq_len, num_prefix_tokens=0
        )
        self.feat_rope_incontext = JiTVisionRotaryEmbedding(
            dim=rope_dim,
            pt_seq_len=feat_seq_len,
            num_prefix_tokens=self.in_context_len,
        )

        self.blocks = nn.ModuleList(
            [
                LightningDiTBlock(
                    self.hidden_size,
                    self.num_heads,
                    mlp_ratio=mlp_ratio,
                    use_qknorm=True,
                    use_swiglu=True,
                    use_rmsnorm=True,
                    wo_shift=False,
                    attn_drop=attn_dropout
                    if (self.depth // 4 <= block_id < (self.depth // 4) * 3)
                    else 0.0,
                    proj_drop=proj_dropout
                    if (self.depth // 4 <= block_id < (self.depth // 4) * 3)
                    else 0.0,
                    upcast_attn=self.upcast_attention,
                    fused_attn=self.fused_attention,
                    use_fused_qkv_qknorm_rope=use_fused_global_fusions,
                    use_fused_swiglu_dropout=use_fused_global_fusions,
                    gated_residual_num_branches=self.gated_residual_num_branches,
                    gated_residual_bottleneck_dim=self.gated_residual_bottleneck_dim,
                    gated_residual_read_multiplier=self.gated_residual_read_multiplier,
                    gated_residual_attn_read_mode=self.gated_residual_attn_read_mode,
                    gated_residual_attn_write_mode=self.gated_residual_attn_write_mode,
                    gated_residual_mlp_read_mode=self.gated_residual_mlp_read_mode,
                    gated_residual_mlp_write_mode=self.gated_residual_mlp_write_mode,
                    residual_prenorm_scale=self.residual_prenorm_scale,
                )
                for block_id in range(self.depth)
            ]
        )

        self.final_layer = FinalLayer(
            self.hidden_size, self.patch_size, self.out_channels, use_rmsnorm=True
        )
        if self.use_gated_residual:
            self.final_layer.norm_final = nn.Identity()
            self.final_gated_residual = GatedResidual(
                self.hidden_size,
                num_branches=self.gated_residual_num_branches,
                bottleneck_dim=self.gated_residual_bottleneck_dim,
                use_combine=False,
                read_multiplier=self.gated_residual_read_multiplier,
                read_mode=self.gated_residual_final_read_mode,
            )
        else:
            self.final_gated_residual = None

        self.gradient_checkpointing = checkpointing
        if residual_geometry is not None:
            from .residual_geometry import configure_geometry

            configure_geometry(self, **residual_geometry)

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    def get_cache_hidden_states(self):
        return self._cache_storage['x']

    def clear_cache(self):
        self._cache_storage.clear()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                _xavier_uniform_init(m)

        proj1_weight = self.x_embedder.proj1.weight.data
        nn.init.xavier_uniform_(proj1_weight.view(proj1_weight.shape[0], -1))
        proj2_weight = self.x_embedder.proj2.weight.data
        nn.init.xavier_uniform_(proj2_weight.view(proj2_weight.shape[0], -1))
        nn.init.zeros_(self.x_embedder.proj2.bias)

        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        for block in self.blocks:
            _constant_init(block.adaLN_modulation[-1], val=0.0)

        _constant_init(self.final_layer.adaLN_modulation[-1], val=0.0)
        _constant_init(self.final_layer.linear, val=0.0)

    def _apply_blocks(
        self,
        x,
        cond,
        label_emb,
        diffusion_cond=None,
        cache_mode=None,
        cache_config=None,
    ):
        start_block = 0
        if cache_mode is not None:
            cache_after_block = cache_config['cache_after_block']
            if cache_mode == 'load':
                start_block = cache_after_block + 1

        if self.use_gated_residual:
            if cache_mode is not None:
                raise NotImplementedError('JiT gated residual does not support feature caching.')
            x = self.final_gated_residual.expand(x)

        for block_id in range(start_block, len(self.blocks)):
            block = self.blocks[block_id]
            if self.in_context_len > 0 and block_id == self.in_context_start:
                in_context_tokens = (
                    label_emb.unsqueeze(1).expand(-1, self.in_context_len, -1)
                    + self.in_context_posemb
                )
                if self.use_gated_residual:
                    in_context_tokens = self.final_gated_residual.expand(in_context_tokens)
                x = torch.cat([in_context_tokens, x], dim=1)

            rope = (
                self.feat_rope
                if block_id < self.in_context_start
                else self.feat_rope_incontext
            )

            if torch.is_grad_enabled() and self.gradient_checkpointing:
                x = torch.utils.checkpoint.checkpoint(
                    block, x, cond, rope, diffusion_cond, use_reentrant=False
                )
            else:
                x = block(x, cond, rope, diffusion_cond)

            if cache_mode == 'save' and block_id == cache_after_block:
                self._cache_storage['x'] = x
                self._cache_storage['label_emb'] = label_emb
                self._cache_storage['cond'] = cond

        return x

    def forward(
        self,
        x,
        timestep,
        class_labels=None,
        cache_mode=None,
        cache_config=None,
        unpatchify_output=True,
    ):
        bs, _, h, w = x.size()
        height, width = h // self.patch_size, w // self.patch_size

        if cache_mode == 'load':
            x = self._cache_storage.pop('x')[-bs:]
            label_emb = self._cache_storage.pop('label_emb')[-bs:]
            cond = self._cache_storage.pop('cond')[-bs:]
            timestep_emb = None
        else:
            x = self.x_embedder(x)
            timestep_emb = self.t_embedder(timestep)
            label_emb = self.y_embedder(class_labels)
            cond = timestep_emb + label_emb

        x = self._apply_blocks(
            x,
            cond,
            label_emb,
            diffusion_cond=timestep_emb,
            cache_mode=cache_mode,
            cache_config=cache_config,
        )
        if self.in_context_len > 0:
            x = x[:, self.in_context_len:]

        if self.use_gated_residual:
            x, _ = self.final_gated_residual.mix(x)

        output = self.final_layer(x, cond, pre_normalized=self.use_gated_residual)
        if unpatchify_output:
            output = (
                output.reshape(
                    bs, height, width, self.patch_size, self.patch_size, self.out_channels
                )
                .permute(0, 5, 1, 3, 2, 4)
                .reshape(
                    bs, self.out_channels, height * self.patch_size, width * self.patch_size
                )
            )
        return output


@MODULES.register_module()
class JiT(_JiT):
    def __init__(
        self,
        *args,
        freeze=False,
        freeze_exclude=(),
        pretrained=None,
        torch_dtype='float32',
        compile_forward=False,
        compile_kwargs=None,
        autocast_dtype=None,
        freeze_exclude_fp32=True,
        freeze_exclude_autocast_dtype=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if compile_kwargs is None:
            compile_kwargs = dict(mode='reduce-overhead', fullgraph=True, dynamic=False)

        self.init_weights(pretrained)

        if autocast_dtype is not None:
            assert torch_dtype == 'float32'
        self.autocast_dtype = autocast_dtype

        if torch_dtype is not None:
            self.to(getattr(torch, torch_dtype))

        self.freeze = freeze
        if self.freeze:
            from ..utils import flex_freeze

            flex_freeze(
                self,
                exclude_keys=list(freeze_exclude),
                exclude_fp32=freeze_exclude_fp32,
                exclude_autocast_dtype=freeze_exclude_autocast_dtype,
            )

        self._compiled_forward = None
        if compile_forward:
            self._compiled_forward = torch.compile(self._forward_impl, **compile_kwargs)

    def init_weights(self, pretrained=None):
        if pretrained is not None:
            from lakonlab.runner.checkpoint import _load_cached_checkpoint, load_full_state_dict
            from lakonlab.utils import get_root_logger

            logger = get_root_logger()
            state_dict = _load_cached_checkpoint(pretrained, map_location='cpu', logger=logger)
            load_full_state_dict(self, state_dict, logger=logger)
        else:
            super().init_weights()

    def _forward_impl(self, *args, **kwargs):
        return super().forward(*args, **kwargs)

    def forward(self, x, timestep, class_labels=None, **kwargs):
        dtype = getattr(torch, self.autocast_dtype) if self.autocast_dtype is not None else x.dtype
        with torch.autocast(
            device_type='cuda',
            enabled=self.autocast_dtype is not None,
            dtype=dtype if self.autocast_dtype is not None else None,
        ):
            if self._compiled_forward is not None:
                return self._compiled_forward(x.to(dtype), timestep, class_labels=class_labels, **kwargs)
            return self._forward_impl(x.to(dtype), timestep, class_labels=class_labels, **kwargs)

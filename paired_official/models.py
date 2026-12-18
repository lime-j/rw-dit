"""Official JiT and SiT+REPA backbones wrapped with multi-stream residual interfaces."""

from types import SimpleNamespace

import torch
from torch import nn

from .recipes import is_jit, recipe, resolve_variant_name
from .upstream import gr_modules, jit_modules, repa_module


def _cute_inference_batch_ready(reader, batch: int) -> bool:
    if batch == 128:
        return True
    return (
        batch in (256, 512, 1024, 2048, 4096)
        and getattr(reader, 'e8_inference_fp32_delta', False)
        and getattr(reader, 'e8_inference_reader', 'native') == 'lut'
        and getattr(reader, 'e8_inference_tail', False)
    )


def _cute_inference_ready(reader, x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> bool:
    return (
        getattr(reader, 'e8_inference_no_logits', False)
        and x.is_cuda
        and x.dtype == torch.float32
        and x.ndim == 3
        and _cute_inference_batch_ready(reader, x.shape[0])
        and x.shape[1] in (256, 288)
        and x.shape[-1] == 1536
        and torch.is_autocast_enabled('cuda')
        and torch.get_autocast_dtype('cuda') == torch.bfloat16
        and scale.dtype == torch.bfloat16
        and shift.dtype == torch.bfloat16
    )


class JiTSystem(jit_modules()[1].Denoiser):
    def forward(self, x, labels, t=None):
        if t is None:
            return super().forward(x, labels)
        return self.net(x, t, labels)


class E8Block(nn.Module):
    """Official Transformer block wrapped with K-stream residual reader/writer interfaces."""

    def __init__(
        self,
        block: nn.Module,
        width: int,
        family: str,
        num_branches: int = 2,
        gr_rank: int = 24,
        *,
        read_multiplier: float = 2.0,
        read_geometry: str = 'direction',
        writer: str = 'tangent',
    ):
        super().__init__()
        self.block = block
        self.family = family
        gr, geometry = gr_modules()

        self.readers = nn.ModuleList()
        for _ in range(2):
            reader = gr.GatedResidual(
                width,
                num_branches=num_branches,
                bottleneck_dim=gr_rank,
                read_multiplier=read_multiplier,
            )
            for child in reader.modules():
                if isinstance(child, nn.Linear):
                    nn.init.xavier_uniform_(child.weight)
            reader.read_geometry = read_geometry
            reader.update_geometry = (
                geometry.UpdateGeometry(width, 'tangent') if writer == 'tangent' else None
            )
            self.readers.append(reader)

        # Per-stream RMSNorm inside GatedResidual replaces single-stream block pre-norms.
        block.norm1 = nn.Identity()
        block.norm2 = nn.Identity()

    @staticmethod
    def _modulated_read(reader, x, scale, shift):
        backend = getattr(reader, 'e8_kernel_backend', 'reference')
        if backend == 'multistream_native_v47':
            from lakonlab.ops.e8_multistream_v47 import read

            return read(reader, x, scale, shift)

        if backend == 'pipelined_native_inplace' and x.is_cuda and x.dtype == torch.float32:
            if _cute_inference_ready(reader, x, scale, shift):
                from lakonlab.ops.e8_native_inference_lut_v48 import (
                    native_initial_inference_lut as initial_read_fn,
                )

                scale, shift = scale.contiguous(), shift.contiguous()
            else:
                from lakonlab.ops.e8_inference_reader_v4 import (
                    native_inference_initial_read as initial_read_fn,
                )

            value, control = initial_read_fn(
                x,
                reader.norm_weight,
                reader.input_mix_weight_down.weight,
                reader.input_mix_weight_up.weight,
                reader.block_inject_weight.weight,
                scale,
                shift,
                reader.read_multiplier,
                reader.eps,
            )
            return value, (x, control, True)

        if backend == 'pipelined_native' and x.is_cuda and x.dtype == torch.float32:
            from lakonlab.ops.e8_modulated_reader import e8_modulated_read_control

            value, control, carrier = e8_modulated_read_control(
                x,
                reader.norm_weight,
                reader.input_mix_weight_down.weight,
                reader.input_mix_weight_up.weight,
                reader.block_inject_weight.weight,
                scale,
                shift,
                reader.read_multiplier,
                1,
                reader.eps,
                projection=True,
                carry=True,
                tiled=True,
                native_math=True,
                recompute_input=getattr(reader, 'e8_recompute_projection_input', False),
                no_saved_logits=getattr(reader, 'e8_no_saved_logits', False),
                cute_strategy=getattr(reader, 'e8_cute_strategy', ''),
            )
            return value, (carrier, control, True)

        value, cache = reader.mix(x)
        return value * (1.0 + scale[:, None]) + shift[:, None], cache

    @staticmethod
    def _write_then_read(pending, reader, scale, shift):
        backend = getattr(reader, 'e8_kernel_backend', 'reference')
        if backend == 'pipelined_native_inplace':
            pending = (pending[0], pending[1].detach(), *pending[2:])
            options = dict(
                internal_disposable=True,
                reuse_branch_output=True,
                native_math=True,
            )
            native_delta = getattr(reader, 'e8_inference_fp32_delta', False)
            if (
                _cute_inference_ready(reader, pending[0], scale, shift)
                and all(z.dtype == torch.bfloat16 for z in pending[1:4])
                and (
                    pending[4].dtype == torch.bfloat16
                    or (native_delta and pending[4].dtype == torch.float32)
                )
            ):
                from lakonlab.ops.e8_native_inference_lut_v48 import (
                    native_gated_inference_lut_inplace as operation,
                )

                options['reader_lut'] = True
                options['reader_rcp'] = False
                pending = (*pending[:2], *(z.contiguous() for z in pending[2:]))
                scale, shift = scale.contiguous(), shift.contiguous()
            else:
                from lakonlab.ops.e8_inference_inplace_v4 import (
                    e8_gated_inference_write_read_inplace as operation,
                )
        else:
            from lakonlab.ops.e8_write_read_gated_v3 import (
                e8_gated_write_modulated_read_joint as operation,
            )

            options = dict(
                tiled=True,
                native_math=True,
                recompute_input=getattr(reader, 'e8_recompute_projection_input', False),
                cute_backward=getattr(reader, 'e8_cute_backward', False),
                no_saved_logits=getattr(reader, 'e8_no_saved_logits', False),
                cute_write_project=False,
                cute_strategy=getattr(reader, 'e8_cute_strategy', ''),
            )

        carrier, value, control = operation(
            *pending,
            reader.norm_weight,
            reader.input_mix_weight_down.weight,
            reader.input_mix_weight_up.weight,
            reader.block_inject_weight.weight,
            scale,
            shift,
            reader.read_multiplier,
            reader.eps,
            projection=True,
            **options,
        )
        return value, (carrier, control, True)

    @staticmethod
    def flush_write(x, native_math=False, selective_writer_backward=False):
        if isinstance(x, tuple):
            from lakonlab.ops.e8_gated_writer_v3 import e8_gated_write

            return e8_gated_write(
                *x,
                row_tile=8,
                native_math=native_math,
                strided_backward=selective_writer_backward,
            )
        return x

    def forward(self, x, cond, time, rope=None):
        sa, sca, ga, sm, scm, gm = self.block.adaLN_modulation(cond).chunk(6, dim=-1)
        attn_reader, mlp_reader = self.readers
        backend = getattr(attn_reader, 'e8_kernel_backend', 'reference')

        if backend == 'multistream_native_v47':
            from lakonlab.ops.e8_multistream_v47 import write

            value, cache = self._modulated_read(attn_reader, x, sca, sa)
            value = self.block.attn(value, rope=rope) if self.family == 'jit' else self.block.attn(value)
            x = write(attn_reader, value * ga[:, None], cache, time)
            value, cache = self._modulated_read(mlp_reader, x, scm, sm)
            return write(mlp_reader, self.block.mlp(value) * gm[:, None], cache, time)

        carrier = x[0] if isinstance(x, tuple) else x
        if (
            backend in ('pipelined_native', 'pipelined_native_inplace')
            and carrier.is_cuda
            and carrier.dtype == torch.float32
        ):
            value, cache = (
                self._write_then_read(x, attn_reader, sca, sa)
                if isinstance(x, tuple)
                else self._modulated_read(attn_reader, x, sca, sa)
            )
            value = self.block.attn(value, rope=rope) if self.family == 'jit' else self.block.attn(value)
            pending = (
                cache[0],
                value,
                ga,
                cache[1],
                attn_reader.update_geometry.coefficient(time),
            )
            value, cache = self._write_then_read(pending, mlp_reader, scm, sm)
            value = self.block.mlp(value)
            return (
                cache[0],
                value,
                gm,
                cache[1],
                mlp_reader.update_geometry.coefficient(time),
            )

        value, cache = self._modulated_read(attn_reader, x, sca, sa)
        value = self.block.attn(value, rope=rope) if self.family == 'jit' else self.block.attn(value)
        x = attn_reader.combine(value * ga[:, None], cache, diffusion_cond=time)

        value, cache = self._modulated_read(mlp_reader, x, scm, sm)
        return mlp_reader.combine(self.block.mlp(value) * gm[:, None], cache, diffusion_cond=time)


class E8Adapter(nn.Module):
    """Backbone-level multi-stream residual adapter for JiT and SiT+REPA."""

    def __init__(
        self,
        backbone: nn.Module,
        family: str,
        num_branches: int = 2,
        gr_rank: int = 24,
        *,
        read_multiplier: float = 2.0,
        read_geometry: str = 'direction',
        writer: str = 'tangent',
    ):
        super().__init__()
        self.backbone = backbone
        self.family = family
        self.num_branches = num_branches
        width = backbone.pos_embed.shape[-1]
        gr, _ = gr_modules()

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1731)
            self.blocks = nn.ModuleList(
                [
                    E8Block(
                        block,
                        width,
                        family,
                        num_branches,
                        gr_rank,
                        read_multiplier=read_multiplier,
                        read_geometry=read_geometry,
                        writer=writer,
                    )
                    for block in backbone.blocks
                ]
            )
            backbone.blocks = nn.ModuleList()
            self.final_reader = gr.GatedResidual(
                width,
                num_branches=num_branches,
                bottleneck_dim=gr_rank,
                read_multiplier=read_multiplier,
                use_combine=False,
            )
            for child in self.final_reader.modules():
                if isinstance(child, nn.Linear):
                    nn.init.xavier_uniform_(child.weight)
            self.final_reader.read_geometry = read_geometry

        backbone.final_layer.norm_final = nn.Identity()

    @staticmethod
    def repa_readout(x: torch.Tensor, num_branches: int = 2) -> torch.Tensor:
        return x.unflatten(-1, (num_branches, x.shape[-1] // num_branches)).mean(-2)

    def _final_read(self, x: torch.Tensor) -> torch.Tensor:
        reader = self.final_reader
        backend = getattr(reader, 'e8_kernel_backend', 'reference')
        if backend == 'multistream_native_v47':
            from lakonlab.ops.e8_multistream_v47 import read

            return read(reader, x)[0]
        if (
            backend in ('pipelined_native', 'pipelined_native_inplace')
            and x.is_cuda
            and x.dtype == torch.float32
        ):
            from lakonlab.ops.e8_final_reader_v3 import final_read

            return final_read(
                x,
                reader.norm_weight,
                reader.input_mix_weight_down.weight,
                reader.input_mix_weight_up.weight,
                reader.read_multiplier,
                reader.eps,
                native_math=True,
                cute_strategy=getattr(reader, 'e8_cute_strategy', ''),
            )
        return reader.mix(x)[0]

    def forward(self, x, t, y, **kwargs):
        del kwargs
        base = self.backbone
        time = base.t_embedder(t)
        label = base.y_embedder(y) if self.family == 'jit' else base.y_embedder(y, self.training)
        cond = time + label
        x = base.x_embedder(x) + base.pos_embed
        x = self.final_reader.expand(x)

        backend = getattr(self.final_reader, 'e8_kernel_backend', 'reference')
        if backend == 'pipelined_native_inplace':
            from lakonlab.ops.e8_inference_inplace_v4 import (
                prepare_disposable_inference_carrier,
            )

            x = prepare_disposable_inference_carrier(x)

        zs = None
        native_math = backend in ('pipelined_native', 'pipelined_native_inplace')
        selective_writer_backward = getattr(
            self.final_reader, 'e8_selective_writer_backward', False
        )

        for index, block in enumerate(self.blocks):
            rope = None
            if self.family == 'jit':
                if index == base.in_context_start:
                    x = E8Block.flush_write(
                        x,
                        native_math=native_math,
                        selective_writer_backward=selective_writer_backward,
                    )
                    context = label[:, None].repeat(1, base.in_context_len, 1) + base.in_context_posemb
                    x = torch.cat([self.final_reader.expand(context), x], dim=1)
                rope = (
                    base.feat_rope
                    if index < base.in_context_start
                    else base.feat_rope_incontext
                )

            x = block(x, cond, time, rope)
            if self.family == 'repa' and index + 1 == base.encoder_depth:
                x = E8Block.flush_write(
                    x,
                    native_math=native_math,
                    selective_writer_backward=selective_writer_backward,
                )
                read = self.repa_readout(x, self.num_branches)
                n, tokens, d = read.shape
                zs = [p(read.reshape(-1, d)).reshape(n, tokens, -1) for p in base.projectors]

        if (
            self.family == 'jit'
            and isinstance(x, tuple)
            and len(x) == 5
            and backend == 'pipelined_native_inplace'
        ):
            reader = self.final_reader
            tail_options = {}
            if (
                getattr(reader, 'e8_inference_tail', False)
                and x[0].ndim == 3
                and _cute_inference_batch_ready(reader, x[0].shape[0])
                and x[0].shape[1:] == (288, 1536)
                and x[0].is_cuda
                and x[0].dtype == torch.float32
                and base.in_context_len == 32
                and torch.is_autocast_enabled('cuda')
                and torch.get_autocast_dtype('cuda') == torch.bfloat16
                and all(z.dtype == torch.bfloat16 for z in x[1:4])
                and x[4].dtype in (torch.float32, torch.bfloat16)
            ):
                from lakonlab.ops.e8_inference_tail_no_logits_v49 import (
                    native_inference_tail_no_logits as tail_read_fn,
                )

                tail_options['use_lut'] = True
            else:
                from lakonlab.ops.e8_inference_tail_v4 import (
                    native_inference_tail_read as tail_read_fn,
                )

            x = tail_read_fn(
                *x,
                reader.norm_weight,
                reader.input_mix_weight_down.weight,
                reader.input_mix_weight_up.weight,
                crop=base.in_context_len,
                mult=reader.read_multiplier,
                eps=reader.eps,
                **tail_options,
            )
        else:
            if (
                getattr(self.final_reader, 'e8_crop_writer_tail', False)
                and native_math
                and self.family == 'jit'
                and base.in_context_len == 32
                and isinstance(x, tuple)
                and len(x) == 5
                and x[0].shape == (128, 288, 1536)
                and x[0].is_cuda
                and x[0].dtype == torch.float32
                and x[1].shape == (128, 288, 768)
                and x[2].shape == (128, 768)
                and x[3].shape == (128, 288, 2)
                and x[4].shape == (128, 1)
                and all(z.device == x[0].device and z.dtype == torch.bfloat16 for z in x[1:])
            ):
                from lakonlab.ops.e8_native_writer_crop_v46 import native_gated_write_crop

                x = native_gated_write_crop(*x, crop=base.in_context_len, row_tile=8)
            else:
                x = E8Block.flush_write(
                    x,
                    native_math=native_math,
                    selective_writer_backward=selective_writer_backward,
                )
                if self.family == 'jit':
                    x = x[:, base.in_context_len:]
            x = self._final_read(x)

        x = base.final_layer(x, cond)
        if self.family == 'jit':
            return base.unpatchify(x, base.patch_size)
        return base.unpatchify(x), zs


def build_model(family: str, variant: str, *, tiny: bool = False, seed: int = 0, depth: int = None):
    canonical_variant = resolve_variant_name(variant)
    cfg = recipe(family, canonical_variant, depth=depth)
    if tiny and depth is not None:
        raise ValueError('Tiny and production depth override are mutually exclusive.')

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        if is_jit(family):
            modelmod, denmod = jit_modules()
            args = SimpleNamespace(
                model=cfg['model'],
                img_size=16 if tiny else 256,
                class_num=1000,
                attn_dropout=0.0,
                proj_dropout=0.0 if tiny else cfg['proj_dropout'],
                label_drop_prob=0.1,
                P_mean=-0.8,
                P_std=0.8,
                t_eps=0.05,
                noise_scale=1.0,
                ema_decay1=0.9999,
                ema_decay2=0.9996,
                sampling_method='heun',
                num_sampling_steps=50,
                cfg=cfg['monitor_cfg'],
                interval_min=0.1,
                interval_max=1.0,
            )
            factory = denmod.JiT_models[args.model]
            if tiny:
                denmod.JiT_models[args.model] = lambda **kw: modelmod.JiT(
                    depth=3,
                    hidden_size=64,
                    num_heads=4,
                    bottleneck_dim=16,
                    patch_size=4,
                    in_context_len=4,
                    in_context_start=1,
                    **kw,
                )
            elif depth is not None:
                denmod.JiT_models[args.model] = lambda **kw: modelmod.JiT(
                    depth=cfg['depth'],
                    hidden_size=cfg['hidden_size'],
                    num_heads=cfg['num_heads'],
                    bottleneck_dim=cfg['bottleneck_dim'],
                    patch_size=16,
                    in_context_len=cfg['in_context_len'],
                    in_context_start=cfg['in_context_start'],
                    **kw,
                )
            try:
                model = JiTSystem(args)
            finally:
                denmod.JiT_models[args.model] = factory

            if canonical_variant == 'k1-gated-e8':
                from .single_stream_gated import SingleStreamGatedAdapter

                model.net = SingleStreamGatedAdapter(model.net, 'jit', gr_rank=cfg['gr_rank'])
            elif cfg['branches'] > 1:
                model.net = E8Adapter(
                    model.net,
                    'jit',
                    cfg['branches'],
                    cfg['gr_rank'],
                    read_multiplier=cfg['read_multiplier'],
                    read_geometry=cfg['reader'],
                    writer=cfg['writer'],
                )
        else:
            module = repa_module('models/sit')
            opts = dict(
                input_size=8 if tiny else 32,
                patch_size=2,
                in_channels=4,
                hidden_size=64 if tiny else 1152,
                decoder_hidden_size=64 if tiny else 1152,
                depth=3 if tiny else 28,
                num_heads=4 if tiny else 16,
                encoder_depth=2 if tiny else 8,
                z_dims=[768],
                projector_dim=2048,
                class_dropout_prob=0.1,
                num_classes=1000,
                use_cfg=True,
                fused_attn=True,
                qk_norm=False,
            )
            model = module.SiT(**opts)
            if cfg['branches'] > 1:
                model = E8Adapter(
                    model,
                    family,
                    cfg['branches'],
                    cfg['gr_rank'],
                    read_multiplier=cfg['read_multiplier'],
                    read_geometry=cfg['reader'],
                    writer=cfg['writer'],
                )
    return model


def compile_blocks(model, family: str, variant: str, *, deterministic_reductions: bool = False):
    canonical_variant = resolve_variant_name(variant)
    torch._dynamo.config.optimize_ddp = False
    torch._dynamo.config.cache_size_limit = 256
    net = model.net if is_jit(family) else model
    if canonical_variant == 'baseline' and is_jit(family):
        for block in net.blocks:
            if hasattr(block.forward, '__wrapped__'):
                block.forward = block.forward.__wrapped__.__get__(block, type(block))
    for block in net.blocks:
        if deterministic_reductions:
            options = {
                **torch._inductor.list_mode_options('max-autotune-no-cudagraphs'),
                'deterministic': True,
            }
            block.compile(options=options, fullgraph=True, dynamic=False)
        else:
            block.compile(mode='max-autotune-no-cudagraphs', fullgraph=True, dynamic=False)

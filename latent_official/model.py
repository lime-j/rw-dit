"""Official backbone and an opt-in adapter for the existing two-stream method."""
import torch
from torch import nn
from .recipes import recipe, resolve_variant_name
from .upstream import gr_modules, model_module, transport_module


class ResidualAdapter(nn.Module):
    def __init__(self, backbone, family, variant, rank=24, gate_seed=1731):
        super().__init__()
        variant = resolve_variant_name(variant)
        if variant not in ("gr-s1", "dual", "e4", "e8"):
            raise ValueError(variant)
        self.backbone, self.family, self.variant = backbone, family, variant
        self.in_channels = backbone.in_channels
        width = backbone.pos_embed.shape[-1]
        gr, geometry = gr_modules()
        read_mult = 1. if variant == "gr-s1" else 2.
        self.readers = nn.ModuleList()
        # No backbone RNG shift across baseline / gr-s1 / dual / E4 / E8.
        with torch.random.fork_rng(devices=[]):
            # manual_seed() also changes already-initialized CUDA generators.
            # Parameters are created on CPU, so seed only that generator.
            torch.random.default_generator.manual_seed(gate_seed)
            for index in range(2 * len(backbone.blocks) + 1):
                writer = index < 2 * len(backbone.blocks)
                mixer = gr.GatedResidual(width, num_branches=2, bottleneck_dim=rank,
                                        read_multiplier=read_mult, use_combine=writer)
                for child in mixer.modules():
                    if isinstance(child, nn.Linear):
                        nn.init.xavier_uniform_(child.weight)
                mixer.read_geometry = "direction" if variant == "e8" else "full"
                if writer and variant in ("e4", "e8"):
                    mixer.update_geometry = geometry.UpdateGeometry(width, "tangent")
                self.readers.append(mixer)
        # GR already supplies branch-wise RMS normalization. Retaining the
        # upstream pre-norm here would change the method through double norm.
        # For SiT, this normalization replacement is an explicit method change.
        for block in backbone.blocks:
            block.norm1 = nn.Identity()
            block.norm2 = nn.Identity()
        backbone.final_layer.norm_final = nn.Identity()

    def forward(self, x, t, y):
        base = self.backbone
        x = base.x_embedder(x) + base.pos_embed
        time = base.t_embedder(t)
        cond = time + base.y_embedder(y, self.training)
        x = self.readers[-1].expand(x)
        for index, block in enumerate(base.blocks):
            shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = block.adaLN_modulation(cond).chunk(6, 1)
            read_a, read_m = self.readers[2 * index:2 * index + 2]
            value, cache = read_a.mix(x)
            value = value * (1 + scale_a[:, None]) + shift_a[:, None]
            value = (block.attn(value, rope=base.feat_rope) if self.family == "lightning"
                     else block.attn(value))
            x = read_a.combine(value * gate_a[:, None], cache, diffusion_cond=time)
            value, cache = read_m.mix(x)
            value = value * (1 + scale_m[:, None]) + shift_m[:, None]
            x = read_m.combine(block.mlp(value) * gate_m[:, None], cache, diffusion_cond=time)
        x, _ = self.readers[-1].mix(x)
        x = base.unpatchify(base.final_layer(x, cond))
        return x.chunk(2, dim=1)[0] if base.learn_sigma else x

    def forward_with_cfg(self, x, t, y, cfg_scale, **kwargs):
        # Preserve upstream first-three-channel guidance and interval semantics.
        return type(self.backbone).forward_with_cfg(self, x, t, y, cfg_scale, **kwargs)


def build_model(family, variant="baseline", *, tiny=False, seed=0):
    variant = resolve_variant_name(variant)
    cfg = recipe(family, variant)
    module = model_module(family)
    cls = module.SiT if family == "sit" else module.LightningDiT
    args = {k: cfg[k] for k in ("input_size", "patch_size", "in_channels", "hidden_size",
                                "depth", "num_heads", "learn_sigma", "num_classes", "class_dropout_prob")}
    if tiny:
        args.update(hidden_size=64, depth=2, num_heads=4)
    if family == "lightning":
        args.update(use_qknorm=False, use_swiglu=True, use_rope=True, use_rmsnorm=True,
                    wo_shift=False, use_checkpoint=False)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = cls(**args)
    if variant != "baseline":
        model = ResidualAdapter(model, family, variant, rank=cfg["gr_rank"])
    return model


def build_transport(family):
    return transport_module(family).create_transport(**recipe(family)["transport"])


def training_loss(transport, model, latents, labels, *, mixed_precision=False):
    def model_fn(x, t, **kwargs):
        # Match Accelerate's autocast-forward + convert_outputs_to_fp32 wrapper.
        # Noise construction, target, loss, optimizer, EMA and DDP remain FP32.
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=mixed_precision):
            output = model(x, t, **kwargs)
        return output.float()
    terms = transport.training_losses(model_fn, latents, {"y": labels})
    loss = terms["loss"].mean()
    if "cos_loss" in terms:
        loss = loss + terms["cos_loss"].mean()
    return loss, {k: v.mean() for k, v in terms.items() if k in ("loss", "cos_loss")}


def build_sampler(family):
    return transport_module(family).Sampler(build_transport(family)).sample_ode(**recipe(family)["sampler"])

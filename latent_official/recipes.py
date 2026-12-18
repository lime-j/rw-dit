"""Official latent DiT recipes for SiT-XL/2 and LightningDiT-XL/1."""

from copy import deepcopy

VARIANTS = ('baseline', 'gr-s1', 'dual', 'e4', 'e8')

VARIANT_ALIASES = {
    'ours': 'e8',
    'gr': 'gr-s1',
    'read2': 'dual',
    'tangent-only': 'e4',
}

ALL_VARIANTS = VARIANTS + tuple(VARIANT_ALIASES.keys())

RECIPES = {
    'sit': dict(
        model='SiT-XL/2',
        input_size=32,
        patch_size=2,
        in_channels=4,
        hidden_size=1152,
        depth=28,
        num_heads=16,
        learn_sigma=True,
        global_batch_size=256,
        lr=1e-4,
        betas=(0.9, 0.999),
        weight_decay=0.0,
        ema=0.9999,
        max_steps=400000,
        vae='sd-vae-ft-ema',
        posterior_policy='fresh',
        latent_scale=0.18215,
        transport=dict(path_type='Linear', prediction='velocity', loss_weight=None),
        sampler=dict(sampling_method='dopri5', num_steps=250, atol=1e-6, rtol=1e-3),
        cfg=1.0,
    ),
    'lightning': dict(
        model='LightningDiT-XL/1',
        input_size=16,
        patch_size=1,
        in_channels=32,
        hidden_size=1152,
        depth=28,
        num_heads=16,
        learn_sigma=False,
        global_batch_size=1024,
        lr=2e-4,
        betas=(0.9, 0.95),
        weight_decay=0.0,
        ema=0.9999,
        max_steps=80000,
        vae='vavae-imagenet256-f16d32-dinov2',
        posterior_policy='fixed_image_flip',
        latent_scale=1.0,
        transport=dict(
            path_type='Linear',
            prediction='velocity',
            loss_weight=None,
            use_cosine_loss=True,
            use_lognorm=True,
        ),
        sampler=dict(
            sampling_method='euler',
            num_steps=250,
            atol=1e-6,
            rtol=1e-3,
            timestep_shift=0.3,
        ),
        cfg=10.0,
        cfg_interval_start=0.11,
    ),
}


def resolve_variant_name(variant: str) -> str:
    if variant in VARIANTS:
        return variant
    if variant in VARIANT_ALIASES:
        return VARIANT_ALIASES[variant]
    raise ValueError(
        f'Unknown variant {variant!r}; expected one of {VARIANTS} '
        f'(or paper aliases {tuple(VARIANT_ALIASES)}).'
    )


def recipe(family: str, variant: str = 'baseline'):
    canonical = resolve_variant_name(variant)
    result = deepcopy(RECIPES[family])
    result.update(
        family=family,
        variant=canonical,
        image_size=256,
        num_classes=1000,
        class_dropout_prob=0.1,
        gradient_checkpointing=False,
        precision='fp32_tf32' if family == 'sit' else 'bf16_autocast_fp32_state',
        gr_branches=2,
        gr_rank=24,
        read_multiplier=1.0 if canonical == 'gr-s1' else 2.0,
    )
    return result

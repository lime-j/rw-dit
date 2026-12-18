"""Official scientific recipes for JiT-B/16, JiT-H/16, and SiT-XL/2 + REPA."""

from copy import deepcopy

from lakonlab.ops.e8_backend import resolve_backend_name

JIT_COMMIT = 'cbc743a2ada5e9762697da2c83f8c4f8379e8c17'
REPA_COMMIT = '67f714503e3892f993844aab088ffc5791c92613'

VARIANTS = (
    'baseline',
    'gr-s1',
    'read2',
    'k1-gated-e8',
    'e8',
    'e8-4stream',
    'e8-6stream',
    'e8-8stream',
    'e8-r64',
    'e8-4stream-r64',
)

VARIANT_ALIASES = {
    'ours': 'e8',
    'ours-r64': 'e8-r64',
    'ours-k4': 'e8-4stream',
    'ours-k6': 'e8-6stream',
    'ours-k8': 'e8-8stream',
    'ours-k4-r64': 'e8-4stream-r64',
    'gr': 'gr-s1',
    'k1-gated': 'k1-gated-e8',
}

ALL_VARIANTS = VARIANTS + tuple(VARIANT_ALIASES.keys())

RECIPES = {
    'jit': dict(
        model='JiT-H/16',
        image_size=256,
        hidden_size=1280,
        depth=32,
        num_heads=16,
        bottleneck_dim=256,
        in_context_len=32,
        in_context_start=10,
        global_batch=1024,
        epochs=200,
        steps_per_epoch=1251,
        max_steps=250200,
        lr=2e-4,
        betas=[0.9, 0.95],
        weight_decay=0.0,
        warmup_steps=6255,
        precision='bf16',
        grad_clip=None,
        ema=0.9999,
        P_mean=-0.8,
        P_std=0.8,
        noise_scale=1.0,
        t_eps=0.05,
        label_drop=0.1,
        proj_dropout=0.2,
        dropout_blocks=[8, 24],
        sampler='official_heun',
        sampling_steps=50,
        guidance_interval=[0.1, 1.0],
        monitor_cfg=2.2,
        final_cfg=[1.0, 2.2, 2.3],
        flip=True,
        source_commit=JIT_COMMIT,
    ),
    'repa': dict(
        model='SiT-XL/2',
        image_size=256,
        hidden_size=1152,
        depth=28,
        num_heads=16,
        global_batch=256,
        epochs=80,
        steps_per_epoch=5004,
        max_steps=400320,
        lr=1e-4,
        betas=[0.9, 0.999],
        weight_decay=0.0,
        warmup_steps=0,
        precision='fp16',
        grad_clip=1.0,
        ema=0.9999,
        vae='stabilityai/sd-vae-ft-mse',
        latent_scale=0.18215,
        teacher='dinov2-vit-b',
        encoder_depth=8,
        projector_dim=2048,
        projection_dim=768,
        proj_coeff=0.5,
        path_type='linear',
        prediction='v',
        weighting='uniform',
        qk_norm=False,
        label_drop=0.1,
        legacy=False,
        sampler='official_euler_maruyama',
        sampling_steps=250,
        guidance_interval=[0.0, 0.7],
        monitor_cfg=1.8,
        final_cfg=[1.0, 1.8],
        flip=False,
        source_commit=REPA_COMMIT,
    ),
}

RECIPES['jit-b'] = dict(
    deepcopy(RECIPES['jit']),
    model='JiT-B/16',
    hidden_size=768,
    depth=12,
    num_heads=12,
    bottleneck_dim=128,
    in_context_start=4,
    proj_dropout=0.0,
    dropout_blocks=[],
    monitor_cfg=2.3,
    final_cfg=[1.0, 2.3],
)


def is_jit(family: str) -> bool:
    return family in ('jit', 'jit-b')


def resolve_variant_name(variant: str) -> str:
    if variant in VARIANTS:
        return variant
    if variant in VARIANT_ALIASES:
        return VARIANT_ALIASES[variant]
    raise ValueError(
        f'Unknown variant {variant!r}; expected one of {VARIANTS} '
        f'(or paper aliases {tuple(VARIANT_ALIASES)}).'
    )


def recipe(
    family: str,
    variant: str,
    *,
    depth: int = None,
    e8_backend: str = 'reference',
    epochs: int = None,
):
    variant = resolve_variant_name(variant)
    canonical_backend = resolve_backend_name(e8_backend)

    if (
        family not in RECIPES
        or (family == 'repa' and variant not in ('baseline', 'e8', 'e8-r64'))
        or (variant == 'e8-r64' and family not in ('jit', 'repa'))
        or (variant == 'e8-4stream-r64' and family != 'jit')
        or (
            variant in ('gr-s1', 'read2', 'k1-gated-e8', 'e8-6stream', 'e8-8stream')
            and family != 'jit-b'
        )
    ):
        raise ValueError((family, variant))

    branches = {
        'baseline': 1,
        'k1-gated-e8': 1,
        'gr-s1': 2,
        'read2': 2,
        'e8': 2,
        'e8-4stream': 4,
        'e8-6stream': 6,
        'e8-8stream': 8,
        'e8-r64': 2,
        'e8-4stream-r64': 4,
    }[variant]

    value = deepcopy(RECIPES[family])
    if epochs is not None:
        if family != 'repa' or variant != 'e8-r64' or epochs not in (80, 160, 200, 320, 400):
            raise ValueError(
                'Target epochs override is restricted to REPA e8-r64 continuation (80/160/200/320/400).'
            )
        value.update(epochs=epochs, max_steps=epochs * value['steps_per_epoch'])

    if depth is not None:
        if family != 'jit-b' or depth not in (12, 18, 24):
            raise ValueError('Depth override is restricted to JiT-B width at 12/18/24 blocks.')
        value.update(depth=depth, depth_override=depth)

    if canonical_backend != 'reference':
        supported = family == 'jit-b' and (
            (variant == 'e8' and canonical_backend in ('fused_train', 'fused_inference'))
            or (
                variant in ('e8-4stream', 'e8-6stream', 'e8-8stream')
                and canonical_backend == 'fused_multistream'
            )
        )
        if not supported:
            raise ValueError(
                'Fused backends require JiT-B/r24: K=2 uses fused_train/fused_inference; '
                'K in {4,6,8} uses fused_multistream.'
            )
        value['e8_backend'] = canonical_backend

    if variant == 'gr-s1':
        reader, writer, read_mult = 'full', 'official', 1.0
    elif variant == 'read2':
        reader, writer, read_mult = 'full', 'official', 2.0
    elif variant == 'k1-gated-e8':
        reader, writer, read_mult = 'direction', 'tangent', 2.0
    else:
        reader = 'direction' if branches > 1 else 'official'
        writer = 'tangent' if branches > 1 else 'official'
        read_mult = 2.0

    if family == 'jit-b' and variant in ('gr-s1', 'read2', 'k1-gated-e8'):
        value['final_cfg'] = [1.0, 2.3, 3.0]

    value.update(
        family=family,
        variant=variant,
        seed=0,
        gradient_checkpointing=False,
        communication_dtype='float32',
        branches=branches,
        gr_rank=64 if variant in ('e8-r64', 'e8-4stream-r64') else 24,
        reader=reader,
        writer=writer,
        read_multiplier=read_mult,
        repa_readout='post_block8_raw_branch_mean' if family == 'repa' and branches > 1 else None,
    )
    return value

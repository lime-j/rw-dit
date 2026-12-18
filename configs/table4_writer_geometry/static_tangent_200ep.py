"""Table 4: Static learned scalar tangent writer without noise conditioning (200 epochs)."""

_base_ = '../_base_/jit_b16_imagenet256.py'

name = 'table4_static_tangent_200ep'
work_dir = f'work_dirs/{name}'
epochs = 200
total_iters = 1251 * epochs

model = dict(
    diffusion=dict(
        denoising=dict(
            gated_residual_num_branches=2,
            gated_residual_bottleneck_dim=24,
            gated_residual_read_multiplier=2.0,
            residual_geometry=dict(reader='full', update='tangent', static_update=True),
        ),
    ),
)

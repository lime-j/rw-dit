"""Table 5: Single-stream state with noise-conditioned tangent writer only (200 epochs)."""

_base_ = '../_base_/jit_b16_imagenet256.py'

name = 'table5_single_state_tangent_200ep'
work_dir = f'work_dirs/{name}'
epochs = 200
total_iters = 1251 * epochs

model = dict(
    diffusion=dict(
        denoising=dict(
            gated_residual_num_branches=1,
            residual_geometry=dict(reader='full', update='tangent'),
        ),
    ),
)

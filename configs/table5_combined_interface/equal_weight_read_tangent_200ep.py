"""Table 5: Two-stream state with fixed equal-weight read and dynamic tangent writer (200 epochs)."""

_base_ = '../_base_/jit_b16_imagenet256.py'

name = 'table5_equal_weight_read_tangent_200ep'
work_dir = f'work_dirs/{name}'
epochs = 200
total_iters = 1251 * epochs

model = dict(
    diffusion=dict(
        denoising=dict(
            gated_residual_num_branches=2,
            gated_residual_bottleneck_dim=24,
            gated_residual_read_multiplier=2.0,
            gated_residual_attn_read_mode='static',
            gated_residual_mlp_read_mode='static',
            gated_residual_final_read_mode='static',
            gated_residual_attn_write_mode='dynamic',
            gated_residual_mlp_write_mode='dynamic',
            residual_geometry=dict(reader='full', update='tangent'),
        ),
    ),
)

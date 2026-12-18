"""Table 2: Dynamic multi-stream routing around MLP sublayers only (80 epochs)."""

_base_ = '../_base_/jit_b16_imagenet256.py'

name = 'table2_mlp_only_80ep'
work_dir = f'work_dirs/{name}'

model = dict(
    diffusion=dict(
        denoising=dict(
            gated_residual_num_branches=2,
            gated_residual_bottleneck_dim=24,
            gated_residual_read_multiplier=1.0,
            gated_residual_attn_read_mode='static',
            gated_residual_attn_write_mode='static',
        ),
    ),
)

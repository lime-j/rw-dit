"""Table 2: Dynamic multi-stream routing around Attention sublayers only (80 epochs)."""

_base_ = '../_base_/jit_b16_imagenet256.py'

name = 'table2_attention_only_80ep'
work_dir = f'work_dirs/{name}'

model = dict(
    diffusion=dict(
        denoising=dict(
            gated_residual_num_branches=2,
            gated_residual_bottleneck_dim=24,
            gated_residual_read_multiplier=1.0,
            gated_residual_mlp_read_mode='static',
            gated_residual_mlp_write_mode='static',
        ),
    ),
)

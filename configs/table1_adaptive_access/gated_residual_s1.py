"""Table 1: Vanilla Gated Residual (K=2, r=24, read_multiplier=1.0) with dynamic read & write (80 epochs)."""

_base_ = '../_base_/jit_b16_imagenet256.py'

name = 'table1_gated_residual_s1_80ep'
work_dir = f'work_dirs/{name}'

model = dict(
    diffusion=dict(
        denoising=dict(
            gated_residual_num_branches=2,
            gated_residual_bottleneck_dim=24,
            gated_residual_read_multiplier=1.0,
        ),
    ),
)

"""Table 3: Uncalibrated Read x2 (unit initial gate scale s=2.0, no RMS calibration, 80 epochs)."""

_base_ = '../_base_/jit_b16_imagenet256.py'

name = 'table3_uncalibrated_read_x2_80ep'
work_dir = f'work_dirs/{name}'

model = dict(
    diffusion=dict(
        denoising=dict(
            gated_residual_num_branches=2,
            gated_residual_bottleneck_dim=24,
            gated_residual_read_multiplier=2.0,
            residual_geometry=dict(reader='full'),
        ),
    ),
)

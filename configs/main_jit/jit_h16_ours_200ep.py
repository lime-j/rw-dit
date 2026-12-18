"""Table 6: JiT-H/16 + Ours (K=2, r=24) trained for 200 epochs on ImageNet-256 (32 GPUs x 32 = 1024)."""

_base_ = '../_base_/jit_b16_imagenet256.py'

name = 'jit_h16_ours_200ep'
work_dir = f'work_dirs/{name}'
epochs = 200
total_iters = 1251 * epochs

model = dict(
    diffusion=dict(
        denoising=dict(
            hidden_size=1280,
            depth=32,
            num_heads=16,
            bottleneck_dim=256,
            in_context_start=10,
            proj_dropout=0.2,
            compile_forward=False,
            gated_residual_num_branches=2,
            gated_residual_bottleneck_dim=24,
            gated_residual_read_multiplier=2.0,
            residual_geometry=dict(reader='direction', update='tangent'),
        ),
    ),
)

data = dict(
    workers_per_gpu=8,
    prefetch_factor=4,
    train_dataloader=dict(samples_per_gpu=32),
)

ddp_kwargs = dict(
    find_unused_parameters=False,
    static_graph=True,
    gradient_as_bucket_view=True,
    bucket_cap_mb=128,
)

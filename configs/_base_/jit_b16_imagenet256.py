"""Base JiT-B/16 ImageNet-256 training and evaluation configuration (8x GPU, global batch 1024)."""

import os as _os

name = 'jit_b16_imagenet256_base'
work_dir = f'work_dirs/{name}'

imagenet_root = _os.environ.get('IMAGENET_DIR', './data/imagenet')
reference_root = _os.environ.get('ADM_REF_DIR', './data/references')

steps_per_epoch = 1251
warmup_epochs = 5
epochs = 80
total_iters = steps_per_epoch * epochs
save_interval = steps_per_epoch * 2
must_save_interval = steps_per_epoch * 20
eval_interval = steps_per_epoch * 20

model = dict(
    type='LatentDiffusionClassImage',
    vae=dict(type='RGBColorEncoder'),
    diffusion=dict(
        type='GaussianFlow',
        flip_model_timesteps=True,
        denoising=dict(
            type='JiT',
            input_size=256,
            patch_size=16,
            in_channels=3,
            hidden_size=768,
            depth=12,
            num_heads=12,
            bottleneck_dim=128,
            in_context_len=32,
            in_context_start=4,
            num_classes=1000,
            attn_dropout=0.0,
            proj_dropout=0.0,
            attention_type='global',
            torch_dtype='float32',
            autocast_dtype='bfloat16',
            upcast_attention=False,
            fused_attention=True,
            compile_forward=True,
            compile_kwargs=dict(
                mode='max-autotune-no-cudagraphs',
                fullgraph=True,
                dynamic=False,
            ),
            checkpointing=False,
        ),
        flow_loss=dict(
            type='DiffusionMSELoss',
            data_info=dict(pred='u_t_pred', target='u_t'),
            rescale_mode='constant',
            rescale_cfg=dict(scale=2.0),
        ),
        num_timesteps=1,
        timestep_sampler=dict(
            type='ContinuousTimeStepSampler',
            shift=1.0,
            logit_normal_enable=True,
            logit_normal_mean=0.8,
            logit_normal_std=0.8,
        ),
        denoising_mean_mode='X0',
        sigma_min=0.05,
    ),
    diffusion_use_ema=True,
)

train_cfg = dict(prob_class=0.9, log_interval=10)
test_cfg = dict()

optimizer = dict(
    diffusion=dict(
        type='AdamW',
        lr=2e-4,
        betas=(0.9, 0.95),
        weight_decay=0.0,
        fused=True,
    ),
)

data = dict(
    workers_per_gpu=8,
    train=dict(
        type='HuggingFaceImageNet',
        data_root=imagenet_root,
        split='train',
        negative_label=1000,
        image_size=256,
        batch_threads=2,
    ),
    train_dataloader=dict(samples_per_gpu=128),
    val=dict(
        type='HuggingFaceImageNet',
        data_root=imagenet_root,
        split='validation',
        random_flip=False,
        negative_label=1000,
        image_size=256,
        latent_size=(3, 256, 256),
        test_label_repeat=50,
        test_label_sampling='equal',
        test_mode=True,
        num_test_images=50000,
    ),
    val_dataloader=dict(samples_per_gpu=64),
    test_dataloader=dict(samples_per_gpu=64),
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=4,
    multiprocessing_context='fork',
)

lr_config = dict(
    policy='fixed',
    warmup='linear',
    warmup_iters=steps_per_epoch * warmup_epochs,
    warmup_ratio=1e-8,
    by_epoch=False,
)

checkpoint_config = dict(
    type='CheckpointHook',
    interval=save_interval,
    must_save_interval=must_save_interval,
    by_epoch=False,
    max_keep_ckpts=2,
    out_dir='work_dirs/checkpoints',
)

evaluation = [
    dict(
        type='GenerativeEvalHook',
        data='val',
        prefix='heun_g2.3(0-0.88)_step50',
        interval=eval_interval,
        feed_batch_size=32,
        sample_kwargs=dict(
            test_cfg_override=dict(
                sampler='FlowHeunODE',
                guidance_scale=2.3,
                guidance_interval=[0, 0.88],
                num_timesteps=50,
            ),
        ),
        metrics=[
            dict(
                type='InceptionMetrics',
                num_images=50000,
                is_shuffle=True,
                is_shuffle_seed=0,
                reference_pkl=f'{reference_root}/imagenet256_inception_adm.pkl',
                inception_args=dict(
                    type='StyleGAN',
                    inception_path=f'{reference_root}/inception-2015-12-05.pt',
                ),
            ),
        ],
        save_best_ckpt=False,
    ),
]

log_config = dict(
    interval=100,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='TensorboardLoggerHook'),
    ],
)

custom_hooks = [
    dict(
        type='ExponentialMovingAverageHook',
        module_keys=('diffusion_ema',),
        interp_mode='lerp',
        interval=1,
        start_iter=0,
        momentum_policy='fixed',
        interp_cfg=dict(momentum=0.9999),
        priority='VERY_HIGH',
    ),
]

runner = dict(
    type='DynamicIterBasedRunner',
    is_dynamic_ddp=False,
    pass_training_status=True,
    ckpt_trainable_only=True,
    ckpt_fp16=False,
    ckpt_fp16_ema=False,
    ckpt_bf16_optim=False,
    gc_interval=1000,
)

dist_params = dict(backend='nccl')
log_level = 'INFO'
load_from = None
resume_from = None
workflow = [('train', save_interval)]
module_wrapper = 'ddp'
ddp_kwargs = dict(
    find_unused_parameters=False,
    static_graph=True,
    gradient_as_bucket_view=True,
)
cudnn_benchmark = True
mp_start_method = 'fork'

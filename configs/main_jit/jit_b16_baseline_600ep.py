"""Table 6: JiT-B/16 single-stream baseline trained for 600 epochs on ImageNet-256."""

_base_ = '../_base_/jit_b16_imagenet256.py'

name = 'jit_b16_baseline_600ep'
work_dir = f'work_dirs/{name}'
epochs = 600
total_iters = 1251 * epochs
data = dict(workers_per_gpu=12, prefetch_factor=4)

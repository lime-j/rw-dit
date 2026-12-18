"""Table 6: JiT-B/16 + Ours (K=2, r=24) trained for 600 epochs on ImageNet-256."""

_base_ = '../table5_combined_interface/full_ours_80ep.py'

name = 'jit_b16_ours_600ep'
work_dir = f'work_dirs/{name}'
epochs = 600
total_iters = 1251 * epochs
data = dict(workers_per_gpu=12, prefetch_factor=4)

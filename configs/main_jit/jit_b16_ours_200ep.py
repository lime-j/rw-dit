"""Table 6 / Table 5: JiT-B/16 + Ours (K=2, r=24) trained for 200 epochs on ImageNet-256."""

_base_ = '../table5_combined_interface/full_ours_80ep.py'

name = 'jit_b16_ours_200ep'
work_dir = f'work_dirs/{name}'
epochs = 200
total_iters = 1251 * epochs

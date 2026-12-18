"""Table 5: Matched single-stream JiT-B/16 baseline (200 epochs)."""

_base_ = '../_base_/jit_b16_imagenet256.py'

name = 'table5_single_stream_baseline_200ep'
work_dir = f'work_dirs/{name}'
epochs = 200
total_iters = 1251 * epochs

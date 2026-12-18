"""Table 1: Single-stream JiT-B/16 baseline (80 epochs)."""

_base_ = '../_base_/jit_b16_imagenet256.py'

name = 'table1_baseline_80ep'
work_dir = f'work_dirs/{name}'

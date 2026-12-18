"""Table 3: Vanilla GR reader with initial gate scale 0.5 (s=1.0, 80 epochs)."""

_base_ = '../table1_adaptive_access/gated_residual_s1.py'

name = 'table3_gr_s1_80ep'
work_dir = f'work_dirs/{name}'

"""Table 2: Dynamic multi-stream routing around both Attention and MLP sublayers (80 epochs)."""

_base_ = '../table1_adaptive_access/gated_residual_s1.py'

name = 'table2_attention_and_mlp_80ep'
work_dir = f'work_dirs/{name}'

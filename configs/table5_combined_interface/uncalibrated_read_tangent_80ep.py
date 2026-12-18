"""Table 5: Two-stream uncalibrated Read x2 + noise-conditioned tangent writer (80 epochs)."""

_base_ = '../table4_writer_geometry/noise_conditioned_tangent_80ep.py'

name = 'table5_uncalibrated_read_tangent_80ep'
work_dir = f'work_dirs/{name}'

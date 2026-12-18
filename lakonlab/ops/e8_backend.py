"""Execution backend configuration for multi-stream residual state interfaces.

Supports the four execution backends evaluated in Tables 8-9 and Appendix C-D:
  - ``'reference'``: Portable PyTorch reference implementation (default).
  - ``'fused_train'``: Two-stream fused CuTe/Triton training backend (Table 8, K=2).
  - ``'fused_multistream'``: Fused multi-stream Triton training backend (Table 8, K in {2,4,6,8}).
  - ``'fused_inference'``: In-place fused CuTe/Triton inference backend (Table 9, Algorithms 1-3).

Legacy internal names (``'pipelined_native_cute_joint_lut_tail'``,
``'multistream_native_v47'``, ``'pipelined_native_cute_inplace_fp32_delta_lut_tail'``)
are accepted as aliases for backward compatibility.
"""

CANONICAL_BACKENDS = (
    'reference',
    'fused_train',
    'fused_multistream',
    'fused_inference',
)

BACKEND_ALIASES = {
    'pipelined_native_cute_joint_lut_tail': 'fused_train',
    'multistream_native_v47': 'fused_multistream',
    'pipelined_native_cute_inplace_fp32_delta_lut_tail': 'fused_inference',
}

BACKENDS = CANONICAL_BACKENDS + tuple(BACKEND_ALIASES.keys())


def resolve_backend_name(backend: str) -> str:
    """Normalize a canonical or legacy backend name."""
    if backend in CANONICAL_BACKENDS:
        return backend
    if backend in BACKEND_ALIASES:
        return BACKEND_ALIASES[backend]
    raise ValueError(
        f'Unknown residual execution backend: {backend!r}; '
        f'expected one of {CANONICAL_BACKENDS} (or legacy aliases {tuple(BACKEND_ALIASES)}).'
    )


def configure_e8_backend(model, backend: str = 'reference'):
    """Configure fused execution attributes on all GatedResidual modules in ``model``.

    Never alters parameter values, shapes, or ``state_dict`` keys. Call before
    ``torch.compile`` / ``DistributedDataParallel`` wrapping.
    """
    canonical = resolve_backend_name(backend)
    readers = [m for m in model.modules() if type(m).__name__ == 'GatedResidual']
    if not readers:
        raise ValueError('No GatedResidual modules found in model.')

    allowed_streams = (2, 4, 6, 8) if canonical in ('reference', 'fused_multistream') else (2,)
    for m in readers:
        if (
            m.num_branches not in allowed_streams
            or m.read_geometry != 'direction'
            or m.read_mode != 'dynamic'
            or m.write_mode != 'dynamic'
            or (
                m.use_combine
                and (m.update_geometry is None or m.update_geometry.component != 'tangent')
            )
        ):
            raise ValueError(
                f'Backend {canonical!r} requires K in {allowed_streams}, dynamic direction '
                'reader, and dynamic tangent writer.'
            )
        if canonical == 'fused_multistream' and (m.hidden_size != 768 or m.bottleneck_dim != 24):
            raise ValueError("Backend 'fused_multistream' requires width 768 and rank 24.")
        if canonical in ('fused_train', 'fused_inference') and m.use_combine:
            if m.input_mix_weight_down.out_features != 24:
                raise ValueError(f'Backend {canonical!r} requires bottleneck rank 24.')

    kernel_backend = {
        'reference': 'reference',
        'fused_train': 'pipelined_native',
        'fused_multistream': 'multistream_native_v47',
        'fused_inference': 'pipelined_native_inplace',
    }[canonical]

    is_train = canonical == 'fused_train'
    is_infer = canonical == 'fused_inference'

    for m in readers:
        m.e8_kernel_backend = kernel_backend
        m.e8_recompute_projection_input = False
        m.e8_cute_backward = is_train
        m.e8_no_saved_logits = is_train
        m.e8_cute_write_project = False
        m.e8_cute_strategy = 'joint_lut_tail_v46' if is_train else ''
        m.e8_selective_writer_backward = is_train
        m.e8_crop_writer_tail = is_train
        m.e8_inference_no_logits = is_infer
        m.e8_inference_fp32_delta = is_infer
        m.e8_inference_reader = 'lut' if is_infer else 'native'
        m.e8_inference_tail = is_infer
        m.e8_inference_followup = ''

    return dict(
        backend=canonical,
        requested_backend=backend,
        readers=len(readers),
        fused_readers=sum(m.use_combine for m in readers) if canonical != 'reference' else 0,
    )

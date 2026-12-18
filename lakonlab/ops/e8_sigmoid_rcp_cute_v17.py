"""Standalone BF16 sigmoid reciprocal probe; no production imports.

The fast helper is valid only for BF16 input and BF16-rounded sigmoid output.
It must not replace an FP32 sigmoid used inside a SiLU expression.
"""
import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import llvm
import cuda.bindings.driver as cuda

from .e8_reader_cute_v4 import _add
from .e8_native_reader_cute_backward_v5 import _div
from .e8_native_joint_backward_gv_reuse_v14 import _sigmoid_bf16


@dsl_user_op
def _rcp_approx(value, *, loc=None, ip=None):
    return cutlass.Float32(llvm.inline_asm(
        cutlass.Float32.mlir_type,
        [cutlass.Float32(value).ir_value(loc=loc, ip=ip)],
        'rcp.approx.ftz.f32 $0, $1;', '=f,f', has_side_effects=False,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc, ip=ip))


@cute.jit
def sigmoid_bf16_rcp(value):
    """Candidate: same exp/add, reciprocal approximate except subnormal range."""
    denominator = _add(1., cute.math.exp(-cutlass.Float32(value)))
    result = _rcp_approx(denominator)
    # Above 2**126 the true reciprocal can be subnormal in FP32. Approximate
    # reciprocal has FTZ semantics, while the native BF16 result can be nonzero.
    if denominator > cutlass.Float32(2. ** 126):
        result = _div(1., denominator)
    return cutlass.Float32(cutlass.BFloat16(result))


class SigmoidProbe:
    def __init__(self, mode):
        self.mode = mode

    @cute.jit
    def __call__(self, x: cute.Tensor, out: cute.Tensor,
                 count: cutlass.Constexpr, stream: cuda.CUstream):
        self.kernel(x, out, count).launch(
            grid=((count + 2047) // 2048, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, x: cute.Tensor, out: cute.Tensor, count: cutlass.Constexpr):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        for j in cutlass.range_constexpr(8):
            index = block * 2048 + tid + j * 256
            if index < count:
                value = x[index]
                if cutlass.const_expr(self.mode == 0):
                    result = _sigmoid_bf16(value)
                elif cutlass.const_expr(self.mode == 1):
                    denominator = _add(1., cute.math.exp(-cutlass.Float32(value)))
                    result = cutlass.Float32(cutlass.BFloat16(_rcp_approx(denominator)))
                else:
                    result = sigmoid_bf16_rcp(value)
                out[index] = cutlass.BFloat16(result)


_compiled = {}


def sigmoid_probe(x, mode=2, out=None):
    """Modes: 0=frozen RN, 1=unguarded diagnostic, 2=guarded candidate."""
    if not x.is_cuda or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError('contiguous CUDA BF16 input required')
    if mode not in (0, 1, 2):
        raise ValueError('invalid probe mode')
    if out is None:
        out = torch.empty_like(x)
    if out.shape != x.shape or out.dtype != x.dtype or out.device != x.device or not out.is_contiguous():
        raise ValueError('matching contiguous output required')
    views = [from_dlpack(v.detach().view(-1), assumed_align=16) for v in (x, out)]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    key = (x.device.index, x.numel(), mode)
    if key not in _compiled:
        _compiled[key] = cute.compile(SigmoidProbe(mode), *views, x.numel(), stream)
    _compiled[key](*views, stream)
    return out

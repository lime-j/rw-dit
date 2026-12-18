"""Standalone exact-arithmetic probe; never imported by a model/backend.

The word helpers accept two BF16 encodings packed in raw Int32 bits and return
raw packed bits. Only immediate BF16-rounding operations are eligible. FP32
residual, calibration, SiLU and RMS operations must not use these helpers.
"""
import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import llvm
import cuda.bindings.driver as cuda
from .e8_reader_cute_v4 import _mul, _add


@dsl_user_op
def mul_bf16x2_rn(a, b, *, loc=None, ip=None):
    return cutlass.Int32(llvm.inline_asm(
        cutlass.Int32.mlir_type,
        [cutlass.Int32(a).ir_value(loc=loc, ip=ip),
         cutlass.Int32(b).ir_value(loc=loc, ip=ip)],
        'mul.rn.bf16x2 $0, $1, $2;', '=r,r,r', has_side_effects=False,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def sub_bf16x2_rn(a, b, *, loc=None, ip=None):
    return cutlass.Int32(llvm.inline_asm(
        cutlass.Int32.mlir_type,
        [cutlass.Int32(a).ir_value(loc=loc, ip=ip),
         cutlass.Int32(b).ir_value(loc=loc, ip=ip)],
        'sub.rn.bf16x2 $0, $1, $2;', '=r,r,r', has_side_effects=False,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@cute.jit
def sigmoid_tail_bf16x2_rn(grad, sigmoid):
    """Matches BF16 ((grad * 2) * (1 - sigmoid)) * sigmoid, stage by stage."""
    grad = mul_bf16x2_rn(grad, cutlass.Int32(0x40004000))
    complement = sub_bf16x2_rn(cutlass.Int32(0x3f803f80), sigmoid)
    grad = mul_bf16x2_rn(grad, complement)
    return mul_bf16x2_rn(grad, sigmoid)


class ArithmeticProbe:
    def __init__(self, operation, packed):
        self.operation, self.packed = operation, packed

    @cute.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, out: cute.Tensor,
                 count: cutlass.Constexpr, stream: cuda.CUstream):
        self.kernel(a, b, out, count).launch(
            grid=((count + 2047) // 2048, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, a: cute.Tensor, b: cute.Tensor, out: cute.Tensor,
               count: cutlass.Constexpr):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.packed):
            aw = cute.recast_tensor(a, cutlass.Int32)
            bw = cute.recast_tensor(b, cutlass.Int32)
            ow = cute.recast_tensor(out, cutlass.Int32)
            for j in cutlass.range_constexpr(4):
                k = block * 1024 + tid + j * 256
                if k < count // 2:
                    if cutlass.const_expr(self.operation == 'mul'):
                        v = mul_bf16x2_rn(aw[k], bw[k])
                    elif cutlass.const_expr(self.operation == 'one_sub'):
                        v = sub_bf16x2_rn(cutlass.Int32(0x3f803f80), aw[k])
                    else:
                        v = sigmoid_tail_bf16x2_rn(aw[k], bw[k])
                    ow[k] = v
        else:
            for j in cutlass.range_constexpr(8):
                k = block * 2048 + tid + j * 256
                if k < count:
                    av = cutlass.Float32(a[k])
                    if cutlass.const_expr(self.operation == 'mul'):
                        v = cutlass.BFloat16(_mul(av, cutlass.Float32(b[k])))
                    elif cutlass.const_expr(self.operation == 'one_sub'):
                        v = cutlass.BFloat16(_add(1., -av))
                    else:
                        bv = cutlass.Float32(b[k])
                        g = cutlass.Float32(cutlass.BFloat16(_mul(av, 2.)))
                        om = cutlass.Float32(cutlass.BFloat16(_add(1., -bv)))
                        g = cutlass.Float32(cutlass.BFloat16(_mul(g, om)))
                        v = cutlass.BFloat16(_mul(g, bv))
                    out[k] = v


_compiled = {}


def arithmetic_probe(a, b=None, operation='mul', packed=True, out=None):
    if b is None:
        b = a
    if operation not in ('mul', 'one_sub', 'sigmoid_tail'):
        raise ValueError('unknown operation')
    if not a.is_cuda or a.dtype != torch.bfloat16 or not a.is_contiguous() or a.numel() % 2:
        raise ValueError('even contiguous CUDA BF16 operands required')
    if b.shape != a.shape or b.dtype != a.dtype or b.device != a.device or not b.is_contiguous():
        raise ValueError('matching operands required')
    if out is None:
        out = torch.empty_like(a)
    if out.shape != a.shape or out.dtype != a.dtype or out.device != a.device or not out.is_contiguous():
        raise ValueError('matching contiguous output required')
    views = [from_dlpack(t.detach().view(-1), assumed_align=16) for t in (a, b, out)]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    key = (a.device.index, a.numel(), operation, packed)
    if key not in _compiled:
        _compiled[key] = cute.compile(ArithmeticProbe(operation, packed), *views, a.numel(), stream)
    _compiled[key](*views, stream)
    return out

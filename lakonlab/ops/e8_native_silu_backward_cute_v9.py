"""Isolated native BF16 SiLU-backward then divide-by-two CuTe helper probe.

Not imported by any shared backend. Correctness is established only by the
accompanying ATen comparison report, including the intermediate BF16 boundary.
"""
import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import llvm
import cuda.bindings.driver as cuda
from .e8_reader_cute_v4 import _mul,_add
from .e8_native_reader_cute_backward_v5 import _div


@dsl_user_op
def _fma(a,b,c,*,loc=None,ip=None):
    return cutlass.Float32(llvm.inline_asm(cutlass.Float32.mlir_type,
        [cutlass.Float32(v).ir_value(loc=loc,ip=ip) for v in (a,b,c)],
        'fma.rn.f32 $0, $1, $2, $3;', '=f,f,f,f',has_side_effects=False,
        is_align_stack=False,asm_dialect=llvm.AsmDialect.AD_ATT,loc=loc,ip=ip))


@cute.jit
def native_silu_backward_bf16(grad,pre):
    """ATen scalar opmath candidate, returning its mandatory BF16 boundary."""
    x=cutlass.Float32(pre);g=cutlass.Float32(grad)
    sigmoid=_div(1.,_add(1.,cute.math.exp(-x)))
    derivative=_fma(x,_add(1.,-sigmoid),1.)
    return cutlass.BFloat16(_mul(_mul(g,sigmoid),derivative))


@cute.jit
def native_silu_backward_half_bf16(grad,pre):
    """Return BF16(0.5 * FP32(BF16(native SiLU backward)))."""
    stage=native_silu_backward_bf16(grad,pre)
    return cutlass.BFloat16(_mul(cutlass.Float32(stage),.5))


class SiluHalf:
    @cute.jit
    def __call__(self,grad:cute.Tensor,pre:cute.Tensor,stage:cute.Tensor,out:cute.Tensor,
                 count:cutlass.Constexpr,write_stage:cutlass.Constexpr,stream:cuda.CUstream):
        self.kernel(grad,pre,stage,out,count,write_stage).launch(grid=((count+255)//256,1,1),block=(256,1,1),stream=stream)

    @cute.kernel
    def kernel(self,grad:cute.Tensor,pre:cute.Tensor,stage:cute.Tensor,out:cute.Tensor,count:cutlass.Constexpr,write_stage:cutlass.Constexpr):
        tid,_,_=cute.arch.thread_idx();block,_,_=cute.arch.block_idx();i=block*256+tid
        if i<count:
            out[i]=native_silu_backward_half_bf16(grad[i],pre[i])
            if cutlass.const_expr(write_stage):stage[i]=native_silu_backward_bf16(grad[i],pre[i])


_compiled={}


def native_silu_backward_half(grad,pre):
    """Diagnostic wrapper returning (ATen-stage BF16, post-divide BF16)."""
    return _run(grad,pre,True)


def native_silu_backward_half_only(grad,pre):
    """Production-shaped probe: one output, no intermediate global BF16 store."""
    return _run(grad,pre,False)[1]


def _run(grad,pre,write_stage):
    if grad.shape!=pre.shape or grad.dtype!=torch.bfloat16 or pre.dtype!=torch.bfloat16:
        raise ValueError('matching native BF16 GH/pre tensors required')
    if not grad.is_cuda or grad.device!=pre.device:raise ValueError('same CUDA device required')
    grad,pre=grad.contiguous(),pre.contiguous();out=torch.empty_like(grad)
    stage=torch.empty_like(grad) if write_stage else pre
    views=[from_dlpack(z.detach().view(-1),assumed_align=16) for z in (grad,pre,stage,out)]
    stream=cuda.CUstream(torch.cuda.current_stream().cuda_stream);key=(grad.device.index,grad.numel(),write_stage)
    if key not in _compiled:_compiled[key]=cute.compile(SiluHalf(),*views,grad.numel(),write_stage,stream)
    _compiled[key](*views,stream)
    return stage,out

"""D768 native-order FP32 RMS statistics and E8 projection input casts.

Forward cache primitive for an enclosing E8 custom autograd.Function. Returns
only the normalized projection input and native FP32 inverse RMS. It registers
no separate backward and changes neither the model nor its precision policy.
"""
import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice
from .e8_write_readnorm import _native_sum


@triton.jit
def _native_norm_input(X,W,NC,I,N:tl.constexpr,D:tl.constexpr,EPS:tl.constexpr,C:tl.constexpr):
    rb=tl.program_id(0);branch=rb%2;c=tl.arange(0,C)
    x=tl.load(X+rb*D+c,c<D,0).to(tl.float32)
    w=tl.load(W+branch*D+c,c<D,0).to(tl.float32)
    square=libdevice.mul_rn(x,x)
    mean=libdevice.mul_rn(_native_sum(square,D,N),1./D)
    inv=tl.rsqrt(libdevice.add_rn(mean,EPS))
    normalized=libdevice.mul_rn(libdevice.mul_rn(x,inv),w)
    tl.store(NC+rb*D+c,normalized,c<D)
    tl.store(I+rb,inv)


@torch.library.triton_op('lakonlab::e8_native_norm_input_v4',mutates_args={})
def native_norm_input(x:torch.Tensor,gain:torch.Tensor,eps:float=1e-6,
                      low_precision:bool=True)->tuple[torch.Tensor,torch.Tensor]:
    """Return (NC, inverse_rms) for FP32 x[...,1536], gain[2,768].

    NC has x's shape, BF16 when low_precision is true and FP32 otherwise.
    Inverse RMS is a flat FP32 array of length two times the number of rows.
    Both arrays are output caches; consumers choose their existing VJP.
    """
    if not x.is_cuda or x.ndim<2 or x.shape[-1]!=1536 or gain.shape!=(2,768):
        raise ValueError('requires CUDA FP32 carrier [...,1536] and gain[2,768]')
    if x.dtype!=torch.float32 or gain.dtype!=torch.float32:
        raise ValueError('carrier and gain must remain FP32')
    x,gain=x.contiguous(),gain.contiguous()
    rows=x.numel()//768
    nc=torch.empty_like(x,dtype=torch.bfloat16 if low_precision else torch.float32)
    inv=x.new_empty((rows,))
    torch.library.wrap_triton(_native_norm_input)[(rows,)](
        x,gain,nc,inv,rows,768,eps,1024,num_warps=4,enable_fp_fusion=False)
    return nc,inv

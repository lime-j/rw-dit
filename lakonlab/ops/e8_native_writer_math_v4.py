"""Forward-only native-rounding E8 writer experiment for D768.

These wrappers intentionally have no autograd registration. A caller must retain
its existing writer VJP. Explicit scalar round-to-nearest arithmetic preserves
PyTorch's materialized FP32 intermediates before BF16 tangent-update rounding.
"""
import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice
from .e8_write_readnorm import _native_sum


@triton.jit
def _forward(H,U,G,L,A,W,Y,Z,I,D:tl.constexpr,T:tl.constexpr,N:tl.constexpr,
             EPS:tl.constexpr,C:tl.constexpr,MUL:tl.constexpr,UPD:tl.constexpr,
             GATED:tl.constexpr,NORM:tl.constexpr):
    rb=tl.program_id(0);row=rb//2;branch=rb%2;c=tl.arange(0,C)
    h=tl.load(H+rb*D+c,c<D,0).to(tl.float32)
    u=tl.load(U+row*D+c,c<D,0).to(tl.float32)
    if GATED:
        gate=tl.load(G+(row//T)*D+c,c<D,0).to(tl.float32)
        u=libdevice.mul_rn(u,gate).to(MUL).to(tl.float32)
    l=tl.load(L+rb)
    s=tl.sigmoid(l.to(tl.float32)).to(l.dtype).to(tl.float32)
    alpha=libdevice.mul_rn(2.,s).to(l.dtype).to(tl.float32)
    v=libdevice.mul_rn(u,alpha).to(UPD).to(tl.float32)
    delta=tl.load(A+row//T).to(tl.float32)
    denom=tl.maximum(_native_sum(libdevice.mul_rn(h,h),D,N*2),1.e-12)
    dot=_native_sum(libdevice.mul_rn(h,v),D,N*2)
    radial=libdevice.mul_rn(h,tl.div_rn(dot,denom))
    part=libdevice.sub_rn(v,radial)
    update=libdevice.add_rn(v,libdevice.mul_rn(delta,part)).to(UPD).to(tl.float32)
    y=libdevice.add_rn(h,update)
    tl.store(Y+rb*D+c,y,c<D)
    if NORM:
        mean=libdevice.mul_rn(_native_sum(libdevice.mul_rn(y,y),D,N*2),1./D)
        inv=tl.rsqrt(libdevice.add_rn(mean,EPS))
        gain=tl.load(W+branch*D+c,c<D,0).to(tl.float32)
        nc=libdevice.mul_rn(libdevice.mul_rn(y,inv),gain)
        tl.store(Z+rb*D+c,nc,c<D)
        tl.store(I+rb,inv)


def _validate(h,u,l,delta):
    if h.ndim!=3 or u.shape!=(*h.shape[:-1],768) or h.shape[-1]!=1536:
        raise ValueError('requires h[B,T,1536], update[B,T,768]')
    if not h.is_cuda or h.dtype!=torch.float32:
        raise ValueError('requires CUDA FP32 carrier')
    if l.shape!=(*h.shape[:-1],2) or delta.shape!=(h.shape[0],1):
        raise ValueError('requires logits[B,T,2], delta[B,1]')
    if any(v.dtype not in (torch.float32,torch.bfloat16) for v in (u,l,delta)):
        raise ValueError('only FP32/BF16 update and controls are supported')


def _run(h,u,gate,l,delta,gain,eps,low_precision,gated,norm):
    _validate(h,u,l,delta)
    if gated and gate.shape!=(h.shape[0],768):
        raise ValueError('requires gate[B,768]')
    if norm and (gain.shape!=(2,768) or gain.dtype!=torch.float32):
        raise ValueError('requires FP32 gain[2,768]')
    h,u,gate,l,delta,gain=(v.contiguous() for v in (h,u,gate,l,delta,gain))
    rows=u.numel()//768
    y=torch.empty_like(h)
    nc=torch.empty_like(h,dtype=torch.bfloat16 if low_precision else torch.float32) if norm else y
    inv=torch.empty(rows*2,device=h.device,dtype=torch.float32) if norm else y
    mul=torch.promote_types(u.dtype,gate.dtype) if gated else u.dtype
    upd=torch.promote_types(mul,l.dtype)
    types={torch.float32:tl.float32,torch.bfloat16:tl.bfloat16}
    torch.library.wrap_triton(_forward)[(rows*2,)](
        h,u,gate,l,delta,gain,y,nc,inv,768,u.shape[-2],rows,eps,1024,
        types[mul],types[upd],gated,norm,num_warps=4,enable_fp_fusion=False)
    return y,nc,inv


@torch.library.triton_op('lakonlab::e8_native_write_projection_input_v4',mutates_args={})
def native_write_projection_input(h:torch.Tensor,u:torch.Tensor,l:torch.Tensor,
        delta:torch.Tensor,gain:torch.Tensor,eps:float=1e-6,low_precision:bool=True
        )->tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
    """Return FP32 carrier, projection input, and flattened native inverse RMS."""
    return _run(h,u,u,l,delta,gain,eps,low_precision,False,True)


@torch.library.triton_op('lakonlab::e8_native_gated_write_projection_input_v4',mutates_args={})
def native_gated_write_projection_input(h:torch.Tensor,value:torch.Tensor,gate:torch.Tensor,
        l:torch.Tensor,delta:torch.Tensor,gain:torch.Tensor,eps:float=1e-6,
        low_precision:bool=True)->tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
    """Forward for a gated writer followed immediately by a projected reader."""
    return _run(h,value,gate,l,delta,gain,eps,low_precision,True,True)


@torch.library.triton_op('lakonlab::e8_native_gated_write_v4',mutates_args={})
def native_gated_write(h:torch.Tensor,value:torch.Tensor,gate:torch.Tensor,
        l:torch.Tensor,delta:torch.Tensor)->torch.Tensor:
    """Forward-only gated flush writer; no normalization or extra outputs."""
    return _run(h,value,gate,l,delta,h,0.,False,True,False)[0]

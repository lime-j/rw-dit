"""Experimental native writer forward saving two scalar statistics per branch."""
import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice
from .e8_write_readnorm import _native_sum
from .e8_native_writer_math_v4 import _validate

@triton.jit
def _forward(H,U,G,L,A,W,Y,Z,I,STATS,D:tl.constexpr,T:tl.constexpr,N:tl.constexpr,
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
    hh=_native_sum(libdevice.mul_rn(h,h),D,N*2)
    denom=tl.maximum(hh,1.e-12)
    dot=_native_sum(libdevice.mul_rn(h,v),D,N*2)
    ratio=tl.div_rn(dot,denom)
    tl.store(STATS+rb,hh)
    tl.store(STATS+N*2+rb,ratio)
    radial=libdevice.mul_rn(h,ratio)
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


@torch.library.triton_op('lakonlab::e8_native_gated_write_cached_v5',mutates_args={})
def native_gated_write_cached(h:torch.Tensor,value:torch.Tensor,gate:torch.Tensor,
        logits:torch.Tensor,delta:torch.Tensor,gain:torch.Tensor,eps:float=1e-6,
        low_precision:bool=True)->tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    _validate(h,value,logits,delta)
    if gain.shape!=(2,768) or gain.dtype!=torch.float32 or gate.shape!=(h.shape[0],768):
        raise ValueError('requires FP32 gain[2,768] and gate[B,768]')
    h,value,gate,logits,delta,gain=(x.contiguous() for x in (h,value,gate,logits,delta,gain))
    b,t,_=h.shape;n=b*t
    y=torch.empty_like(h)
    nc=torch.empty_like(h,dtype=torch.bfloat16 if low_precision else torch.float32)
    inv=h.new_empty((n*2,));stats=h.new_empty((2,n*2))
    types={torch.float32:tl.float32,torch.bfloat16:tl.bfloat16}
    mul=torch.promote_types(value.dtype,gate.dtype);upd=torch.promote_types(mul,logits.dtype)
    torch.library.wrap_triton(_forward)[(n*2,)](h,value,gate,logits,delta,gain,y,nc,inv,stats,
        768,t,n,eps,1024,types[mul],types[upd],True,True,num_warps=4,enable_fp_fusion=False)
    return y,nc,inv,stats

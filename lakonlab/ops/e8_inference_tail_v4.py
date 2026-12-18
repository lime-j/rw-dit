"""Inference-only pending E8 write, existing context crop and final RMS input.

Only the image-token rows consumed by the original final reader are written.
This removes the intermediate full-context carrier and its contiguous copy.
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice
from .e8_write_readnorm import _native_sum
from .e8_gated_writer_v3 import _types
from .e8_native_reader_math_v4 import native_read_forward


@triton.jit
def _write_crop_norm(H,V,G,L,A,W,Y,NC,I,T:tl.constexpr,OUT_T:tl.constexpr,
                     N:tl.constexpr,CROP:tl.constexpr,EPS:tl.constexpr,
                     MUL:tl.constexpr,UPD:tl.constexpr):
    rb=tl.program_id(0);row=rb//2;branch=rb%2;c=tl.arange(0,1024)
    srcrow=(row//OUT_T)*T+row%OUT_T+CROP;srcrb=srcrow*2+branch
    h=tl.load(H+srcrb*768+c,c<768,0).to(tl.float32)
    value=tl.load(V+srcrow*768+c,c<768,0).to(tl.float32)
    gate=tl.load(G+(row//OUT_T)*768+c,c<768,0).to(tl.float32)
    u=libdevice.mul_rn(value,gate).to(MUL).to(tl.float32)
    logits=tl.load(L+srcrb)
    sig=tl.sigmoid(logits.to(tl.float32)).to(logits.dtype).to(tl.float32)
    alpha=libdevice.mul_rn(2.,sig).to(logits.dtype).to(tl.float32)
    v=libdevice.mul_rn(u,alpha).to(UPD).to(tl.float32)
    delta=tl.load(A+row//OUT_T).to(tl.float32)
    denom=tl.maximum(_native_sum(libdevice.mul_rn(h,h),768,N*2),1.e-12)
    dot=_native_sum(libdevice.mul_rn(h,v),768,N*2)
    radial=libdevice.mul_rn(h,tl.div_rn(dot,denom))
    part=libdevice.sub_rn(v,radial)
    update=libdevice.add_rn(v,libdevice.mul_rn(delta,part)).to(UPD).to(tl.float32)
    y=libdevice.add_rn(h,update)
    mean=libdevice.mul_rn(_native_sum(libdevice.mul_rn(y,y),768,(N//T)*OUT_T*2),1./768)
    inv=tl.rsqrt(libdevice.add_rn(mean,EPS))
    gain=tl.load(W+branch*768+c,c<768,0).to(tl.float32)
    norm=libdevice.mul_rn(libdevice.mul_rn(y,inv),gain)
    tl.store(Y+rb*768+c,y,c<768)
    tl.store(NC+rb*768+c,norm,c<768)
    tl.store(I+rb,inv)


@torch.library.custom_op('lakonlab::e8_inference_tail_read_v4',mutates_args=())
def _tail(h:torch.Tensor,value:torch.Tensor,gate:torch.Tensor,logits:torch.Tensor,
          delta:torch.Tensor,gain:torch.Tensor,down:torch.Tensor,up:torch.Tensor,
          crop:int,mult:float,eps:float,low_precision:bool)->torch.Tensor:
    dtype=torch.bfloat16 if low_precision else torch.float32
    with torch.autocast('cuda',enabled=False):
        b,t,_=h.shape;out_t=t-crop
        y=h.new_empty((b,out_t,1536));nc=y.new_empty(y.shape,dtype=dtype)
        inv=h.new_empty((b*out_t*2,))
        mul,upd=_types(value,gate,logits)
        _write_crop_norm[(b*out_t*2,)](
            h,value,gate,logits,delta,gain,y,nc,inv,t,out_t,b*t,crop,eps,mul,upd,
            num_warps=4,enable_fp_fusion=False)
        hidden=F.silu(F.linear(nc,down.to(dtype))/2)
        read_logits=F.linear(hidden,up.to(dtype))
        return native_read_forward(y,gain,inv,read_logits,mult,eps)


@_tail.register_fake
def _fake(h,value,gate,logits,delta,gain,down,up,crop,mult,eps,low_precision):
    return h.new_empty((h.shape[0],h.shape[1]-crop,768))


def native_inference_tail_read(h,value,gate,logits,delta,gain,down,up,
                               crop=0,mult=2.,eps=1e-6):
    if torch.is_grad_enabled():
        raise RuntimeError('native E8 tail fusion requires no_grad')
    if not h.is_cuda or h.dtype!=torch.float32 or h.ndim!=3 or h.shape[-1]!=1536:
        raise ValueError('requires CUDA FP32 h[B,T,1536]')
    if not 0<=crop<h.shape[1] or gain.shape!=(2,768) or value.shape!=(*h.shape[:-1],768):
        raise ValueError('invalid crop, gain or branch output shape')
    dtype=torch.get_autocast_dtype('cuda') if torch.is_autocast_enabled('cuda') else h.dtype
    if dtype not in (torch.float32,torch.bfloat16):
        raise ValueError('only FP32/BF16 projections are supported')
    h,value,gate,logits,delta,gain=(x.contiguous() for x in (h,value,gate,logits,delta,gain))
    return _tail(h,value,gate,logits,delta,gain,down,up,crop,mult,eps,dtype==torch.bfloat16)

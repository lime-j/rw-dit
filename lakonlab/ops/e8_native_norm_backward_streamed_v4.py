"""Bounded fused DX/exact gain reduction candidate; not model dispatch.

Each CTA owns one native reduction thread's D768 output slice and streams
rows in the original four-accumulator order, emitting DX on the same pass.
"""
import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice
from .e8_write_readnorm import _native_sum
from .e8_native_norm_backward_fast_v4 import native_reduce_config


@triton.jit
def _stream_row(X,W,I,G,A,CARRIER,DX,row,branch,c,
                N:tl.constexpr,ADD_DOWN:tl.constexpr,ADD_CARRIER:tl.constexpr):
    rb=row*2+branch;off=rb*768+c;mask=(row<N)&(c<768)
    x=tl.load(X+off,mask,0).to(tl.float32)
    w=tl.load(W+branch*768+c,c<768,0).to(tl.float32)
    g=tl.load(G+off,mask,0).to(tl.float32)
    if ADD_DOWN:g=libdevice.add_rn(g,tl.load(A+off,mask,0).to(tl.float32))
    inv=tl.load(I+rb,row<N,0).to(tl.float32)
    dg=libdevice.mul_rn(g,libdevice.mul_rn(x,inv))
    gw=libdevice.mul_rn(g,w)
    dot=_native_sum(libdevice.mul_rn(gw,x),768,N*2)
    direct=libdevice.mul_rn(gw,inv)
    inv3=libdevice.mul_rn(libdevice.mul_rn(inv,inv),inv)
    scale=libdevice.mul_rn(libdevice.mul_rn(libdevice.mul_rn(dot,-.5),inv3),1./768)
    dx=libdevice.add_rn(direct,libdevice.mul_rn(scale,libdevice.mul_rn(x,2.)))
    if ADD_CARRIER:dx=libdevice.add_rn(dx,tl.load(CARRIER+off,mask,0).to(tl.float32))
    tl.store(DX+off,dx,mask)
    return dg


@triton.jit
def _stream(X,W,I,G,A,CARRIER,DX,P,N:tl.constexpr,CTAS:tl.constexpr,
            ADD_DOWN:tl.constexpr,ADD_CARRIER:tl.constexpr,C:tl.constexpr):
    split=tl.program_id(0);y=tl.program_id(1);branch=tl.program_id(2)
    c=tl.arange(0,C);row=split*4+y;step:tl.constexpr=4*CTAS
    p0=tl.full((C,),0.,tl.float32);p1=tl.full((C,),0.,tl.float32)
    p2=tl.full((C,),0.,tl.float32);p3=tl.full((C,),0.,tl.float32)
    for i in tl.range(0,triton.cdiv(N,step*4),loop_unroll_factor=1):
        r=row+i*step*4
        v0=_stream_row(X,W,I,G,A,CARRIER,DX,r,branch,c,N,ADD_DOWN,ADD_CARRIER)
        p0=libdevice.add_rn(p0,v0)
        v1=_stream_row(X,W,I,G,A,CARRIER,DX,r+step,branch,c,N,ADD_DOWN,ADD_CARRIER)
        p1=libdevice.add_rn(p1,v1)
        v2=_stream_row(X,W,I,G,A,CARRIER,DX,r+2*step,branch,c,N,ADD_DOWN,ADD_CARRIER)
        p2=libdevice.add_rn(p2,v2)
        v3=_stream_row(X,W,I,G,A,CARRIER,DX,r+3*step,branch,c,N,ADD_DOWN,ADD_CARRIER)
        p3=libdevice.add_rn(p3,v3)
    total=libdevice.add_rn(libdevice.add_rn(libdevice.add_rn(p0,p1),p2),p3)
    tl.store(P+(split*4+y)*1536+branch*768+c,total,c<768)


@triton.jit
def _stream_finish(P,DW,CTAS:tl.constexpr,C:tl.constexpr):
    c=tl.program_id(0)*C+tl.arange(0,C);y=tl.arange(0,4)
    val=tl.full((4,C),0.,tl.float32)
    for i in tl.range(0,triton.cdiv(CTAS,4),loop_unroll_factor=1):
        r=y+i*4;off=r[:,None]*4*1536+c[None,:]
        mask=(r[:,None]<CTAS)&(c[None,:]<1536)
        p0=tl.load(P+off,mask,0);p1=tl.load(P+off+1536,mask,0)
        p2=tl.load(P+off+3072,mask,0);p3=tl.load(P+off+4608,mask,0)
        partial=libdevice.add_rn(libdevice.add_rn(p0,p2),libdevice.add_rn(p1,p3))
        val=libdevice.add_rn(val,partial)
    total=tl.sum(val,0)
    tl.store(DW+c,total,c<1536)


@torch.library.triton_op('lakonlab::e8_native_norm_backward_streamed_v4',mutates_args={})
def native_norm_backward_streamed(x:torch.Tensor,gain:torch.Tensor,inv:torch.Tensor,
                                  gn:torch.Tensor,carrier:torch.Tensor|None=None,
                                  da:torch.Tensor|None=None
                                  )->tuple[torch.Tensor,torch.Tensor]:
    if not x.is_cuda or x.shape[-1]!=1536 or gain.shape!=(2,768):
        raise ValueError('requires CUDA carrier [...,1536], gain[2,768]')
    if any(v.dtype!=torch.float32 for v in (x,gain,inv,gn)):
        raise ValueError('carrier, gain, inverse RMS and GN must remain FP32')
    if gn.shape!=x.shape or inv.numel()!=x.numel()//768:
        raise ValueError('GN/inverse RMS shape mismatch')
    if carrier is not None and (carrier.shape!=x.shape or carrier.dtype!=torch.float32):
        raise ValueError('optional carrier adjoint must match FP32 x')
    if da is not None and (da.shape!=x.shape or da.dtype not in (torch.bfloat16,torch.float32)):
        raise ValueError('separately rounded DA must match x shape')
    rows=x.numel()//1536
    if rows not in (32768,36864):raise ValueError('bounded actual-shape candidate only')
    x,gain,inv,gn=(v.contiguous() for v in (x,gain,inv,gn))
    if carrier is not None:carrier=carrier.contiguous()
    if da is not None:da=da.contiguous()
    ctas=native_reduce_config(rows,x.device.index)['ctas']
    dx=torch.empty_like(x);dw=torch.empty_like(gain);partial=x.new_empty((ctas,4,1536))
    torch.library.wrap_triton(_stream)[(ctas,4,2)](
        x,gain,inv,gn,da if da is not None else x,
        carrier if carrier is not None else x,dx,partial,rows,ctas,
        da is not None,carrier is not None,1024,num_warps=4,enable_fp_fusion=False)
    torch.library.wrap_triton(_stream_finish)[(12,)](
        partial,dw,ctas,128,num_warps=4,enable_fp_fusion=False)
    return dx,dw

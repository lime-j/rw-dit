"""Standalone native direction-prefix VJP with one-row streaming CTAs.

Each CTA processes four or eight token rows sequentially, preserving the 1D
native width reduction tree and the ((DB+DR)+DM) gradient accumulation order.
No production backend imports this bounded experiment.
"""
import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice
from .e8_write_readnorm import _native_sum


@triton.jit
def _streamed(X,W,I,L,S,G,DB,DN,DL,DS,DH,T:tl.constexpr,P:tl.constexpr,N:tl.constexpr,
              ROWS:tl.constexpr,MULT:tl.constexpr,EPS:tl.constexpr):
    block=tl.program_id(0);batch=tl.program_id(1);c=tl.arange(0,1024)
    w0=tl.load(W+c,c<768,0);w1=tl.load(W+768+c,c<768,0)
    scale=tl.load(S+batch*768+c,c<768,0)
    factor=libdevice.add_rn(1.,scale.to(tl.float32)).to(scale.dtype).to(tl.float32)
    ds=tl.full((1024,),0.,tl.float32);dh=tl.full((1024,),0.,tl.float32)
    for index in tl.range(0,ROWS,loop_unroll_factor=1):
        token=block*ROWS+index;row=batch*T+token
        mask=(token<T)&(c<768);off=row*1536+c
        n0=libdevice.mul_rn(libdevice.mul_rn(tl.load(X+off,mask,0),tl.load(I+row*2,token<T,0)),w0)
        n1=libdevice.mul_rn(libdevice.mul_rn(tl.load(X+off+768,mask,0),tl.load(I+row*2+1,token<T,0)),w1)
        l0=tl.load(L+off,mask,0);l1=tl.load(L+off+768,mask,0)
        if l0.dtype==tl.float32:
            s0=tl.div_rn(1.,libdevice.add_rn(1.,libdevice.exp(-l0)))
            s1=tl.div_rn(1.,libdevice.add_rn(1.,libdevice.exp(-l1)))
        else:
            s0=tl.sigmoid(l0.to(tl.float32)).to(l0.dtype).to(tl.float32)
            s1=tl.sigmoid(l1.to(tl.float32)).to(l1.dtype).to(tl.float32)
        a0=libdevice.mul_rn(MULT,s0).to(l0.dtype).to(tl.float32)
        a1=libdevice.mul_rn(MULT,s1).to(l1.dtype).to(tl.float32)
        m=libdevice.mul_rn(.5,libdevice.add_rn(libdevice.mul_rn(a0,n0),libdevice.mul_rn(a1,n1)))
        r=libdevice.mul_rn(.5,libdevice.add_rn(n0,n1))
        mm=libdevice.mul_rn(_native_sum(libdevice.mul_rn(m,m),768,N),1./768)
        rr=libdevice.mul_rn(_native_sum(libdevice.mul_rn(r,r),768,N),1./768)
        am=libdevice.sqrt_rn(tl.maximum(mm,EPS*EPS));ar=libdevice.sqrt_rn(tl.maximum(rr,EPS*EPS))
        denom=tl.maximum(am,EPS);ratio=tl.div_rn(ar,denom)
        original_g=tl.load(G+row*768+c,mask,0).to(tl.float32)
        g=libdevice.mul_rn(original_g,factor)
        dot=_native_sum(libdevice.mul_rn(g,m),768,N)
        gm_direct=libdevice.mul_rn(g,ratio)
        grad_am=libdevice.mul_rn(-dot,tl.div_rn(ratio,denom))
        grad_am=tl.where(am>=EPS,grad_am,0.)
        grad_ar=tl.div_rn(dot,denom)
        grad_rr=tl.div_rn(grad_ar,libdevice.mul_rn(ar,2.))
        grad_mm=tl.div_rn(grad_am,libdevice.mul_rn(am,2.))
        grad_rr=tl.where(rr>=EPS*EPS,grad_rr,0.)
        grad_mm=tl.where(mm>=EPS*EPS,grad_mm,0.)
        gr=libdevice.mul_rn(libdevice.mul_rn(grad_rr,1./768),libdevice.mul_rn(r,2.))
        gm=libdevice.add_rn(gm_direct,libdevice.mul_rn(libdevice.mul_rn(grad_mm,1./768),libdevice.mul_rn(m,2.)))
        gm_half=libdevice.mul_rn(gm,.5);gr_half=libdevice.mul_rn(gr,.5)
        dr0=libdevice.add_rn(tl.load(DB+off,mask,0).to(tl.float32),gr_half)
        dr1=libdevice.add_rn(tl.load(DB+off+768,mask,0).to(tl.float32),gr_half)
        dn0=libdevice.add_rn(dr0,libdevice.mul_rn(gm_half,a0))
        dn1=libdevice.add_rn(dr1,libdevice.mul_rn(gm_half,a1))
        tl.store(DN+off,dn0,mask);tl.store(DN+off+768,dn1,mask)
        ds0=libdevice.mul_rn(gm_half,n0).to(l0.dtype).to(tl.float32)
        ds1=libdevice.mul_rn(gm_half,n1).to(l1.dtype).to(tl.float32)
        ds0=libdevice.mul_rn(ds0,MULT).to(l0.dtype).to(tl.float32)
        ds1=libdevice.mul_rn(ds1,MULT).to(l1.dtype).to(tl.float32)
        om0=libdevice.sub_rn(1.,s0).to(l0.dtype).to(tl.float32)
        om1=libdevice.sub_rn(1.,s1).to(l1.dtype).to(tl.float32)
        dl0=libdevice.mul_rn(libdevice.mul_rn(ds0,om0).to(l0.dtype).to(tl.float32),s0)
        dl1=libdevice.mul_rn(libdevice.mul_rn(ds1,om1).to(l1.dtype).to(tl.float32),s1)
        tl.store(DL+off,dl0,mask);tl.store(DL+off+768,dl1,mask)
        read=libdevice.mul_rn(m,ratio)
        ds=libdevice.add_rn(ds,libdevice.mul_rn(original_g,read))
        dh=libdevice.add_rn(dh,original_g)
    partial=(batch*P+block)*768+c
    tl.store(DS+partial,ds,c<768);tl.store(DH+partial,dh,c<768)


@torch.library.triton_op('lakonlab::e8_native_direction_backward_streamed_v4',mutates_args={})
def native_direction_backward_streamed(x:torch.Tensor,gain:torch.Tensor,inv:torch.Tensor,
        logits:torch.Tensor,scale:torch.Tensor,g:torch.Tensor,db:torch.Tensor,
        mult:float=2.,eps:float=1e-6,rows:int=4
        )->tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    """DNpre/DL preserve native math; only token modulation sums regroup."""
    if x.ndim!=3 or x.shape[-1]!=1536 or gain.shape!=(2,768) or db.shape!=x.shape:
        raise ValueError('requires two D768 streams and matching DB')
    if db.dtype!=logits.dtype or db.dtype not in (torch.bfloat16,torch.float32):
        raise ValueError('DB must match FP32/BF16 logits dtype')
    if any(v.dtype!=torch.float32 for v in (x,gain,inv)):
        raise ValueError('carrier, gain, inverse RMS must remain FP32')
    if rows not in (4,8):raise ValueError('only bounded layouts 4/8 rows are supported')
    x,gain,inv,logits,scale,g,db=(z.contiguous() for z in (x,gain,inv,logits,scale,g,db))
    b,t,_=x.shape;parts=triton.cdiv(t,rows)
    dn=torch.empty_like(x);dl=torch.empty_like(logits)
    ds=x.new_empty((b,parts,768));dh=torch.empty_like(ds)
    torch.library.wrap_triton(_streamed)[(parts,b)](
        x,gain,inv,logits,scale,g,db,dn,dl,ds,dh,t,parts,b*t,rows,mult,eps,
        num_warps=4,enable_fp_fusion=False)
    return dn,dl,ds.sum(1).to(scale.dtype),dh.sum(1).to(scale.dtype)
